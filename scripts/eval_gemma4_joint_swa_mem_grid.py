from __future__ import annotations

import argparse
import json
import math
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from analyze_swa_qk_noinfo import DEFAULT_WINDOWS, parse_meta, parse_windows, select_segments
from eval_qwen36_memory_cosine import choose_prefix_mean_q_logit
from train_one_head_kv_mlp_memory import load_head_matrix_limited


def parse_int_list(text: str) -> list[int]:
    out: list[int] = []
    for item in text.split(","):
        item = item.strip()
        if item:
            out.append(int(item))
    return out


def load_head(
    events: list[dict],
    *,
    layer: int,
    name: str,
    head: int,
    ctx: int,
    dim: int,
    n_heads: int,
    chunk: int,
    device: torch.device,
) -> torch.Tensor:
    segments = select_segments(events, layer=layer, name=name, dim=dim, n_heads=n_heads, chunk=chunk)
    if not segments:
        raise RuntimeError(f"missing trace tensor name={name} layer={layer}")
    arr = load_head_matrix_limited(segments, head, ctx, dim)
    return torch.from_numpy(arr).to(device=device, dtype=torch.float32)


def attn(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float) -> torch.Tensor:
    logits = (k @ q) * scale
    weights = torch.softmax(logits.float(), dim=0)
    return v.T @ weights


def attn_swa_mem(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    t: int,
    window: int,
    mem_idx: torch.Tensor,
    scale: float,
) -> tuple[torch.Tensor, float, int]:
    start = max(0, t - window + 1)
    local_k = k[start : t + 1]
    local_v = v[start : t + 1]

    if mem_idx.numel() > 0:
        mem_idx_t = mem_idx[mem_idx < start]
    else:
        mem_idx_t = mem_idx

    if mem_idx_t.numel() == 0:
        return attn(q, local_k, local_v, scale), 0.0, 0

    mem_k = k[mem_idx_t]
    mem_v = v[mem_idx_t]
    z_local = local_k @ q
    z_mem = mem_k @ q
    weights = torch.softmax(torch.cat([z_local, z_mem], dim=0).float() * scale, dim=0)
    vals = torch.cat([local_v, mem_v], dim=0)
    return vals.T @ weights, float(weights[z_local.numel() :].sum().item()), int(mem_idx_t.numel())


def cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(F.cosine_similarity(a[None, :], b[None, :], dim=-1).item())


def mean_summary(rows: list[dict]) -> dict:
    if not rows:
        return {"samples": 0}
    keys = sorted(rows[0])
    out = {"samples": len(rows)}
    for key in keys:
        vals = np.asarray([r[key] for r in rows], dtype=np.float64)
        out[f"{key}_mean"] = float(vals.mean())
        out[f"{key}_p50"] = float(np.quantile(vals, 0.50))
        out[f"{key}_p90"] = float(np.quantile(vals, 0.90))
    return out


def dp_select(
    option_by_head: dict[str, list[dict]],
    *,
    budgets: list[float],
    ctx: int,
    full_head_count: int,
    total_head_count: int,
) -> list[dict]:
    heads = sorted(option_by_head, key=lambda s: tuple(map(int, s.split(":"))))
    out: list[dict] = []
    for keep_budget in budgets:
        token_budget = int(round(keep_budget * total_head_count * ctx - full_head_count * ctx))
        token_budget = max(token_budget, 0)
        # Costs are multiples of 1024, so DP in 1024-token units is exact for this grid.
        unit = 1024
        max_units = token_budget // unit
        dp: list[tuple[float, float, list[tuple[str, dict]]] | None] = [None] * (max_units + 1)
        dp[0] = (0.0, 0.0, [])
        for head in heads:
            ndp: list[tuple[float, float, list[tuple[str, dict]]] | None] = [None] * (max_units + 1)
            for used, state in enumerate(dp):
                if state is None:
                    continue
                cos_sum, mse_sum, path = state
                for opt in option_by_head[head]:
                    cost_units = int(round(opt["cost_tokens"] / unit))
                    new_used = used + cost_units
                    if new_used > max_units:
                        continue
                    cand = (cos_sum + opt["cos"], mse_sum + opt["mse"], path + [(head, opt)])
                    cur = ndp[new_used]
                    if cur is None or cand[0] > cur[0] or (abs(cand[0] - cur[0]) < 1e-12 and cand[1] < cur[1]):
                        ndp[new_used] = cand
            dp = ndp

        best_idx = None
        best_state = None
        for used, state in enumerate(dp):
            if state is None:
                continue
            if best_state is None or state[0] > best_state[0] or (abs(state[0] - best_state[0]) < 1e-12 and state[1] < best_state[1]):
                best_idx = used
                best_state = state
        if best_state is None or best_idx is None:
            raise RuntimeError(f"no DP state for keep_budget={keep_budget}")
        cos_sum, mse_sum, path = best_state
        counts: dict[str, int] = defaultdict(int)
        selected = {}
        for head, opt in path:
            counts[f"W{int(opt['window'])}_T{int(opt['topk'])}"] += 1
            selected[head] = {"window": int(opt["window"]), "topk": int(opt["topk"])}
        nonfull = len(heads)
        used_tokens = best_idx * unit
        keep = (full_head_count * ctx + used_tokens) / (total_head_count * ctx)
        out.append({
            "target_keep_budget": keep_budget,
            "actual_keep": keep,
            "used_nonfull_token_units": used_tokens,
            "nonfull_cos_mean": cos_sum / max(nonfull, 1),
            "overall_cos_mean": (full_head_count + cos_sum) / total_head_count,
            "nonfull_mse_mean": mse_sum / max(nonfull, 1),
            "counts": dict(sorted(counts.items())),
            "selected": selected,
        })
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--qk-trace-dir", required=True)
    ap.add_argument("--v-trace-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--windows-by-layer", default=DEFAULT_WINDOWS)
    ap.add_argument("--window-options", default="1024,2048,4096,8192")
    ap.add_argument("--topk-options", default="0,64,128,256")
    ap.add_argument("--budget-keeps", default="0.30,0.334,0.36,0.40")
    ap.add_argument("--ctx", type=int, default=131072)
    ap.add_argument("--chunk", type=int, default=0)
    ap.add_argument("--train-end", type=int, default=98304)
    ap.add_argument("--eval-start", type=int, default=98304)
    ap.add_argument("--samples-per-qhead", type=int, default=16)
    ap.add_argument("--mem-chunk-size", type=int, default=1024)
    ap.add_argument("--head-dim", type=int, default=512)
    ap.add_argument("--n-q-heads", type=int, default=32)
    ap.add_argument("--n-kv-heads", type=int, default=4)
    ap.add_argument("--q-name", default="Qcur_pos")
    ap.add_argument("--k-name", default="Kcur_pos")
    ap.add_argument("--v-name", default="Vcur_normed")
    ap.add_argument("--attention-scale", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=20260609)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    qk_events = parse_meta(Path(args.qk_trace_dir))
    v_events = parse_meta(Path(args.v_trace_dir))
    windows_by_layer = parse_windows(args.windows_by_layer)
    window_options = parse_int_list(args.window_options)
    topk_options = parse_int_list(args.topk_options)
    budget_keeps = [float(x) for x in args.budget_keeps.split(",") if x.strip()]
    scale = args.attention_scale if args.attention_scale > 0 else 1.0 / math.sqrt(args.head_dim)
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    n_rep = args.n_q_heads // args.n_kv_heads
    rng = np.random.default_rng(args.seed)

    option_rows: list[dict] = []
    option_by_head: dict[str, list[dict]] = defaultdict(list)
    full_heads = []
    total_heads = len(windows_by_layer) * args.n_kv_heads
    t_start = time.time()

    for layer in sorted(windows_by_layer):
        for kvh, old_window in enumerate(windows_by_layer[layer]):
            if old_window == 0:
                full_heads.append({"layer": layer, "kv_head": kvh})
                continue

            k = load_head(qk_events, layer=layer, name=args.k_name, head=kvh, ctx=args.ctx, dim=args.head_dim, n_heads=args.n_kv_heads, chunk=args.chunk, device=device)
            v = load_head(v_events, layer=layer, name=args.v_name, head=kvh, ctx=args.ctx, dim=args.head_dim, n_heads=args.n_kv_heads, chunk=args.chunk, device=device)
            qhead_ids = list(range(kvh * n_rep, (kvh + 1) * n_rep))
            q_by_head = [
                load_head(qk_events, layer=layer, name=args.q_name, head=qh, ctx=args.ctx, dim=args.head_dim, n_heads=args.n_q_heads, chunk=args.chunk, device=device)
                for qh in qhead_ids
            ]

            mem_indices = {}
            for topk in sorted(set(topk_options)):
                if topk <= 0:
                    mem_indices[topk] = torch.empty(0, dtype=torch.long, device=device)
                else:
                    idx_np = choose_prefix_mean_q_logit(
                        q_by_head,
                        k,
                        min(args.train_end, args.ctx),
                        args.mem_chunk_size,
                        topk,
                        scale,
                    )
                    mem_indices[topk] = torch.as_tensor(idx_np, dtype=torch.long, device=device)

            eval_candidates = np.arange(args.eval_start, args.ctx, dtype=np.int64)
            take = min(args.samples_per_qhead, eval_candidates.size)
            positions_by_qh = {
                qh: np.sort(rng.choice(eval_candidates, size=take, replace=False))
                for qh in qhead_ids
            }

            acc: dict[tuple[int, int], list[dict]] = defaultdict(list)
            with torch.no_grad():
                for qh, q in zip(qhead_ids, q_by_head):
                    for pos in positions_by_qh[qh]:
                        t = int(pos)
                        q_t = q[t]
                        full = attn(q_t, k[: t + 1], v[: t + 1], scale)
                        for window in window_options:
                            for topk in topk_options:
                                cand, mem_mass, mem_used = attn_swa_mem(q_t, k, v, t, window, mem_indices[topk], scale)
                                acc[(window, topk)].append({
                                    "cos": cosine(cand, full),
                                    "mse": float(torch.mean((cand - full) ** 2).item()),
                                    "mem_attention_mass": mem_mass,
                                    "mem_slots_used": mem_used,
                                })

            head_key = f"{layer}:{kvh}"
            for (window, topk), rows in sorted(acc.items()):
                summary = mean_summary(rows)
                cost_tokens = int(window + mem_indices[topk].numel())
                opt = {
                    "layer": layer,
                    "kv_head": kvh,
                    "head": head_key,
                    "window": window,
                    "topk": topk,
                    "cost_tokens": cost_tokens,
                    "mem_slots_total": int(mem_indices[topk].numel()),
                    "cos": summary["cos_mean"],
                    "mse": summary["mse_mean"],
                    "mem_attention_mass": summary["mem_attention_mass_mean"],
                    "mem_slots_used": summary["mem_slots_used_mean"],
                    "samples": summary["samples"],
                }
                option_rows.append(opt)
                option_by_head[head_key].append(opt)

            print(json.dumps({
                "progress": "kv_done",
                "layer": layer,
                "kv_head": kvh,
                "elapsed_sec": time.time() - t_start,
                "options": len(acc),
            }), flush=True)

            del k, v, q_by_head, mem_indices
            if device.type == "cuda":
                torch.cuda.empty_cache()

    dp = dp_select(
        option_by_head,
        budgets=budget_keeps,
        ctx=args.ctx,
        full_head_count=len(full_heads),
        total_head_count=total_heads,
    )

    summary = {
        "scope": {
            "question": "Jointly allocate SWA window and prefix-mean-q important-token topk per non-full layer-kv head.",
            "candidate_graph": "per non-full head choose (W,T): softmax(attention_scale * q [K_last_W; K_mem_topT]^T)[V_last_W; V_mem_topT]",
            "qk_trace_dir": args.qk_trace_dir,
            "v_trace_dir": args.v_trace_dir,
            "ctx": args.ctx,
            "train_end": args.train_end,
            "eval_start": args.eval_start,
            "samples_per_qhead": args.samples_per_qhead,
            "attention_scale": scale,
            "window_options": window_options,
            "topk_options": topk_options,
            "mem_chunk_size": args.mem_chunk_size,
            "full_heads": full_heads,
            "full_head_count": len(full_heads),
            "total_head_count": total_heads,
            "device": str(device),
            "seed": args.seed,
        },
        "dp": dp,
        "options": option_rows,
        "elapsed_sec": time.time() - t_start,
    }
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({"out": str(out_path), "dp": dp, "elapsed_sec": summary["elapsed_sec"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
