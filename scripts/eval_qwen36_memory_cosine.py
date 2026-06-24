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
from train_one_head_kv_mlp_memory import choose_chunk_avg_logit, load_head_matrix_limited


def load_head(
    events: list[dict],
    trace_dir: Path,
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
    del trace_dir
    segments = select_segments(events, layer=layer, name=name, dim=dim, n_heads=n_heads, chunk=chunk)
    if not segments:
        raise RuntimeError(f"missing {name} segments for layer={layer}")
    arr = load_head_matrix_limited(segments, head, ctx, dim)
    return torch.from_numpy(arr).to(device=device, dtype=torch.float32)


def attn(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float) -> torch.Tensor:
    logits = (k @ q) * scale
    weights = torch.softmax(logits.float(), dim=0)
    return v.T @ weights


def _avg_causal_logit_scores(
    q_by_head: list[torch.Tensor],
    k: torch.Tensor,
    start: int,
    end: int,
    samples_per_qhead: int,
    scale: float,
    rng: np.random.Generator,
) -> torch.Tensor:
    n = end - start
    score_sum = torch.zeros(n, device=k.device, dtype=torch.float32)
    score_count = torch.zeros(n, device=k.device, dtype=torch.float32)
    sample_n = min(samples_per_qhead, n)
    rel_positions = np.sort(rng.choice(np.arange(n, dtype=np.int64), size=sample_n, replace=False))
    rel_t = torch.as_tensor(rel_positions, device=k.device)
    k_chunk = k[start:end]
    key_rel = torch.arange(n, device=k.device)
    for q in q_by_head:
        q_sample = q[start + rel_t.to(device=q.device)]
        logits = (q_sample @ k_chunk.T) * scale
        q_rel = rel_t[:, None]
        mask = key_rel[None, :] <= q_rel
        logits = logits.masked_fill(~mask, 0.0)
        score_sum += logits.sum(dim=0)
        score_count += mask.sum(dim=0).float()
    return score_sum / torch.clamp(score_count, min=1.0)


def choose_weighted_overlap_avg_logit(
    q_by_head: list[torch.Tensor],
    k: torch.Tensor,
    train_end: int,
    chunk_size: int,
    stride: int,
    topk_per_chunk: int,
    samples_per_qhead: int,
    scale: float,
    seed: int,
    later_weight: float,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    train_end = min(train_end, k.shape[0])
    if train_end <= 0:
        return np.empty(0, dtype=np.int64)
    score_sum = torch.zeros(train_end, device=k.device, dtype=torch.float32)
    weight_sum = torch.zeros(train_end, device=k.device, dtype=torch.float32)
    cover_count = torch.zeros(train_end, device=k.device, dtype=torch.int32)

    for start in range(0, train_end, stride):
        end = min(train_end, start + chunk_size)
        if end <= start:
            continue
        scores = _avg_causal_logit_scores(
            q_by_head, k, start, end, samples_per_qhead, scale, rng
        )
        prior_cover = cover_count[start:end]
        weights = torch.where(
            prior_cover > 0,
            torch.full_like(scores, float(later_weight)),
            torch.ones_like(scores),
        )
        score_sum[start:end] += scores * weights
        weight_sum[start:end] += weights
        cover_count[start:end] += 1

    combined = score_sum / torch.clamp(weight_sum, min=1.0)
    selected: list[np.ndarray] = []
    for start in range(0, train_end, chunk_size):
        end = min(train_end, start + chunk_size)
        n = end - start
        if n <= 0:
            continue
        k_take = min(topk_per_chunk, n)
        top = torch.topk(combined[start:end], k=k_take, largest=True).indices.detach().cpu().numpy()
        selected.append((top + start).astype(np.int64))
    if not selected:
        return np.empty(0, dtype=np.int64)
    out = np.concatenate(selected, axis=0)
    _, first_idx = np.unique(out, return_index=True)
    return out[np.sort(first_idx)]


def _topk_per_plain_chunk(scores: torch.Tensor, train_end: int, chunk_size: int, topk_per_chunk: int) -> np.ndarray:
    selected: list[np.ndarray] = []
    for start in range(0, train_end, chunk_size):
        end = min(train_end, start + chunk_size)
        n = end - start
        if n <= 0:
            continue
        k_take = min(topk_per_chunk, n)
        top = torch.topk(scores[start:end], k=k_take, largest=True).indices.detach().cpu().numpy()
        selected.append((top + start).astype(np.int64))
    if not selected:
        return np.empty(0, dtype=np.int64)
    out = np.concatenate(selected, axis=0)
    _, first_idx = np.unique(out, return_index=True)
    return out[np.sort(first_idx)]


def choose_global_mean_q_logit(
    q_by_head: list[torch.Tensor],
    k: torch.Tensor,
    train_end: int,
    chunk_size: int,
    topk_per_chunk: int,
    samples_per_qhead: int,
    scale: float,
    seed: int,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    train_end = min(train_end, k.shape[0])
    if train_end <= 0:
        return np.empty(0, dtype=np.int64)
    q_mean = torch.zeros(k.shape[1], device=k.device, dtype=torch.float32)
    if samples_per_qhead <= 0 or samples_per_qhead >= train_end:
        pos_t = None
    else:
        sample_n = min(samples_per_qhead, train_end)
        positions = np.sort(rng.choice(np.arange(train_end, dtype=np.int64), size=sample_n, replace=False))
        pos_t = torch.as_tensor(positions, device=k.device)
    for q in q_by_head:
        q_mean += q[:train_end].mean(dim=0) if pos_t is None else q[pos_t.to(device=q.device)].mean(dim=0)
    q_mean /= max(len(q_by_head), 1)
    scores = (k[:train_end] @ q_mean) * scale
    return _topk_per_plain_chunk(scores, train_end, chunk_size, topk_per_chunk)


def choose_future_mean_q_logit(
    q_by_head: list[torch.Tensor],
    k: torch.Tensor,
    train_end: int,
    chunk_size: int,
    topk_per_chunk: int,
    scale: float,
) -> np.ndarray:
    train_end = min(train_end, k.shape[0])
    if train_end <= 0:
        return np.empty(0, dtype=np.int64)
    suffix_sum = torch.zeros((train_end, k.shape[1]), device=k.device, dtype=torch.float32)
    for q in q_by_head:
        q_train = q[:train_end].to(dtype=torch.float32)
        suffix_sum += torch.flip(torch.cumsum(torch.flip(q_train, dims=(0,)), dim=0), dims=(0,))
    counts = torch.arange(train_end, 0, -1, device=k.device, dtype=torch.float32) * max(len(q_by_head), 1)
    q_future_mean = suffix_sum / counts[:, None]
    scores = (k[:train_end] * q_future_mean).sum(dim=1) * scale
    del suffix_sum, q_future_mean
    return _topk_per_plain_chunk(scores, train_end, chunk_size, topk_per_chunk)


def choose_prefix_mean_q_logit(
    q_by_head: list[torch.Tensor],
    k: torch.Tensor,
    train_end: int,
    chunk_size: int,
    topk_per_chunk: int,
    scale: float,
) -> np.ndarray:
    train_end = min(train_end, k.shape[0])
    if train_end <= 0:
        return np.empty(0, dtype=np.int64)

    selected: list[np.ndarray] = []
    q_sum = torch.zeros(k.shape[1], device=k.device, dtype=torch.float32)
    q_count = 0
    for start in range(0, train_end, chunk_size):
        end = min(train_end, start + chunk_size)
        if end <= start:
            continue
        for q in q_by_head:
            q_sum += q[start:end].to(dtype=torch.float32).sum(dim=0)
        q_count += (end - start) * max(len(q_by_head), 1)
        q_mean = q_sum / max(q_count, 1)
        scores = (k[start:end] @ q_mean) * scale
        k_take = min(topk_per_chunk, end - start)
        top = torch.topk(scores, k=k_take, largest=True).indices.detach().cpu().numpy()
        selected.append((top + start).astype(np.int64))

    if not selected:
        return np.empty(0, dtype=np.int64)
    out = np.concatenate(selected, axis=0)
    _, first_idx = np.unique(out, return_index=True)
    return out[np.sort(first_idx)]


def choose_ema_mean_q_logit(
    q_by_head: list[torch.Tensor],
    k: torch.Tensor,
    train_end: int,
    chunk_size: int,
    topk_per_chunk: int,
    scale: float,
    beta: float,
) -> np.ndarray:
    train_end = min(train_end, k.shape[0])
    if train_end <= 0:
        return np.empty(0, dtype=np.int64)

    selected: list[np.ndarray] = []
    q_state = torch.zeros(k.shape[1], device=k.device, dtype=torch.float32)
    initialized = False
    beta = min(max(float(beta), 0.0), 1.0)
    for start in range(0, train_end, chunk_size):
        end = min(train_end, start + chunk_size)
        if end <= start:
            continue
        q_chunk_mean = torch.zeros(k.shape[1], device=k.device, dtype=torch.float32)
        for q in q_by_head:
            q_chunk_mean += q[start:end].to(dtype=torch.float32).mean(dim=0)
        q_chunk_mean /= max(len(q_by_head), 1)
        if not initialized:
            q_state = q_chunk_mean
            initialized = True
        else:
            q_state = beta * q_state + (1.0 - beta) * q_chunk_mean

        scores = (k[start:end] @ q_state) * scale
        k_take = min(topk_per_chunk, end - start)
        top = torch.topk(scores, k=k_take, largest=True).indices.detach().cpu().numpy()
        selected.append((top + start).astype(np.int64))

    if not selected:
        return np.empty(0, dtype=np.int64)
    out = np.concatenate(selected, axis=0)
    _, first_idx = np.unique(out, return_index=True)
    return out[np.sort(first_idx)]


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
        keep = mem_idx < start
        mem_idx_t = mem_idx[keep]
    else:
        mem_idx_t = mem_idx

    if mem_idx_t.numel() == 0:
        out = attn(q, local_k, local_v, scale)
        return out, 0.0, 0

    mem_k = k[mem_idx_t]
    mem_v = v[mem_idx_t]
    z_local = local_k @ q
    z_mem = mem_k @ q
    z = torch.cat([z_local, z_mem], dim=0) * scale
    weights = torch.softmax(z.float(), dim=0)
    vals = torch.cat([local_v, mem_v], dim=0)
    out = vals.T @ weights
    mem_mass = float(weights[z_local.numel():].sum().item())
    return out, mem_mass, int(mem_idx_t.numel())


def fake_quant_dequant_q4_0_rows(x: torch.Tensor, block_size: int = 32) -> torch.Tensor:
    if x.shape[-1] % block_size != 0:
        raise RuntimeError(f"q4_0 fake quant requires dim divisible by {block_size}, got {x.shape[-1]}")
    xb = x.to(dtype=torch.float32).reshape(*x.shape[:-1], x.shape[-1] // block_size, block_size)
    abs_x = xb.abs()
    max_idx = abs_x.argmax(dim=-1, keepdim=True)
    max_signed = torch.gather(xb, dim=-1, index=max_idx)
    d = (max_signed / -8.0).to(dtype=torch.float16).to(dtype=torch.float32)
    inv_d = torch.where(d != 0.0, 1.0 / d, torch.zeros_like(d))
    q = torch.floor(xb * inv_d + 8.5).clamp_(0.0, 15.0)
    dq = (q - 8.0) * d
    return dq.reshape_as(x).contiguous()


def attn_swa_outside_q4(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    k_q4: torch.Tensor,
    v_q4: torch.Tensor,
    t: int,
    window: int,
    scale: float,
) -> tuple[torch.Tensor, float, int]:
    start = max(0, t - window + 1)
    local_k = k[start : t + 1]
    local_v = v[start : t + 1]
    if start <= 0:
        out = attn(q, local_k, local_v, scale)
        return out, 0.0, 0

    old_k = k_q4[:start]
    old_v = v_q4[:start]
    z_old = old_k @ q
    z_local = local_k @ q
    weights = torch.softmax(torch.cat([z_old, z_local], dim=0).float() * scale, dim=0)
    vals = torch.cat([old_v, local_v], dim=0)
    out = vals.T @ weights
    return out, float(weights[:start].sum().item()), int(start)


def merge_kv_by_key_attention(
    k_mem: torch.Tensor,
    v_mem: torch.Tensor,
    k_cur: torch.Tensor,
    v_cur: torch.Tensor,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor, dict]:
    w, dim = k_cur.shape
    causal = torch.triu(torch.ones((w, w), device=k_cur.device, dtype=torch.bool), diagonal=1)
    k_cat = torch.cat([k_mem, k_cur], dim=0)
    v_cat = torch.cat([v_mem, v_cur], dim=0)
    logits = (k_cur @ k_cat.T) * scale
    logits[:, w:].masked_fill_(causal, -torch.inf)
    weights = torch.softmax(logits.float(), dim=-1)
    next_k = weights @ k_cat
    next_v = weights @ v_cat
    mem_mass = weights[:, :w].sum(dim=-1)
    entropy = -(weights * torch.clamp(weights, min=1e-30).log()).sum(dim=-1)
    return next_k.reshape(w, dim), next_v.reshape(w, dim), {
        "merge_old_mem_mass_mean": float(mem_mass.mean().item()),
        "merge_old_mem_mass_p50": float(torch.quantile(mem_mass, 0.50).item()),
        "merge_entropy_mean": float(entropy.mean().item()),
        "merge_entropy_p50": float(torch.quantile(entropy, 0.50).item()),
    }


def build_keymerge_memory_states(
    k: torch.Tensor,
    v: torch.Tensor,
    window: int,
    scale: float,
) -> tuple[list[tuple[torch.Tensor, torch.Tensor] | None], dict]:
    if k.shape[0] % window != 0:
        raise RuntimeError(f"keymerge_recurrent requires ctx divisible by candidate window, got ctx={k.shape[0]} window={window}")
    n_chunks = k.shape[0] // window
    states: list[tuple[torch.Tensor, torch.Tensor] | None] = [None] * n_chunks
    if n_chunks <= 1:
        return states, {"chunks": n_chunks}

    k_mem = k[:window].clone()
    v_mem = v[:window].clone()
    merge_rows = []
    with torch.no_grad():
        for ci in range(1, n_chunks):
            states[ci] = (k_mem, v_mem)
            s = ci * window
            e = s + window
            next_k, next_v, stats = merge_kv_by_key_attention(k_mem, v_mem, k[s:e], v[s:e], scale)
            merge_rows.append(stats)
            k_mem, v_mem = next_k, next_v

    out = {"chunks": n_chunks, "memory_slots_per_chunk": window}
    if merge_rows:
        for key in merge_rows[0]:
            out[key] = float(np.mean([r[key] for r in merge_rows]))
    return states, out


def attn_swa_keymerge(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    t: int,
    window: int,
    states: list[tuple[torch.Tensor, torch.Tensor] | None],
    scale: float,
) -> tuple[torch.Tensor, float, int]:
    chunk_idx = t // window
    chunk_start = chunk_idx * window
    local_k = k[chunk_start : t + 1]
    local_v = v[chunk_start : t + 1]
    state = states[chunk_idx] if chunk_idx < len(states) else None
    if state is None:
        out = attn(q, local_k, local_v, scale)
        return out, 0.0, 0

    k_mem, v_mem = state
    z_mem = k_mem @ q
    z_local = local_k @ q
    weights = torch.softmax(torch.cat([z_mem, z_local], dim=0).float() * scale, dim=0)
    vals = torch.cat([v_mem, local_v], dim=0)
    out = vals.T @ weights
    return out, float(weights[:window].sum().item()), window


def cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(F.cosine_similarity(a[None, :], b[None, :], dim=-1).item())


def summarize(rows: list[dict]) -> dict:
    out = {"samples": len(rows)}
    if not rows:
        return out
    keys = sorted(rows[0].keys())
    for key in keys:
        vals = np.asarray([r[key] for r in rows], dtype=np.float64)
        out[f"{key}_mean"] = float(vals.mean())
        out[f"{key}_p10"] = float(np.quantile(vals, 0.10))
        out[f"{key}_p50"] = float(np.quantile(vals, 0.50))
        out[f"{key}_p90"] = float(np.quantile(vals, 0.90))
    out["candidate_minus_baseline_cos_mean"] = out["candidate_cos_mean"] - out["baseline_cos_mean"]
    out["candidate_minus_baseline_mse_mean"] = out["candidate_mse_mean"] - out["baseline_mse_mean"]
    return out


def apply_headwise_alpha(rows: list[dict], dim: int) -> dict[str, dict]:
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        groups[f"{int(row['layer'])}:{int(row['kv_head'])}"].append(row)

    alpha_by_head: dict[str, dict] = {}
    for key, group in groups.items():
        dot_sum = sum(float(r["candidate_dot_full"]) for r in group)
        cand_norm2_sum = sum(float(r["candidate_norm2"]) for r in group)
        alpha = dot_sum / max(cand_norm2_sum, 1e-12)
        alpha_by_head[key] = {
            "alpha": alpha,
            "samples": len(group),
            "candidate_norm_ratio_mean": float(np.mean([r["candidate_norm_ratio"] for r in group])),
        }
        for row in group:
            cand_norm2 = float(row["candidate_norm2"])
            full_norm2 = float(row["full_norm2"])
            dot = float(row["candidate_dot_full"])
            row["head_alpha"] = alpha
            row["candidate_scaled_mse"] = float((alpha * alpha * cand_norm2 - 2.0 * alpha * dot + full_norm2) / dim)
    return alpha_by_head


def parse_head_set(text: str) -> set[tuple[int, int]]:
    out: set[tuple[int, int]] = set()
    if not text:
        return out
    for item in text.split(","):
        item = item.strip()
        if not item:
            continue
        layer_s, kvh_s = item.split(":", 1)
        out.add((int(layer_s), int(kvh_s)))
    return out


def parse_layer_set(text: str) -> set[int] | None:
    if not text:
        return None
    out: set[int] = set()
    for item in text.split(","):
        item = item.strip()
        if item:
            out.add(int(item))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--qk-trace-dir", required=True)
    ap.add_argument("--v-trace-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--windows-by-layer", default=DEFAULT_WINDOWS)
    ap.add_argument("--layers", default="")
    ap.add_argument("--ctx", type=int, default=131072)
    ap.add_argument("--chunk", type=int, default=0)
    ap.add_argument("--head-dim", type=int, default=256)
    ap.add_argument("--n-q-heads", type=int, default=24)
    ap.add_argument("--n-kv-heads", type=int, default=4)
    ap.add_argument("--attention-scale", type=float, default=0.0)
    ap.add_argument("--q-name", default="Qcur")
    ap.add_argument("--k-name", default="Kcur")
    ap.add_argument("--v-name", default="Vcur")
    ap.add_argument("--candidate-window", type=int, default=8192)
    ap.add_argument("--candidate-window-from-baseline", action="store_true")
    ap.add_argument("--hard-heads", default="")
    ap.add_argument("--hard-candidate-window", type=int, default=0)
    ap.add_argument("--easy-candidate-window", type=int, default=0)
    ap.add_argument("--train-end", type=int, default=98304)
    ap.add_argument("--eval-start", type=int, default=98304)
    ap.add_argument("--samples-per-qhead", type=int, default=16)
    ap.add_argument(
        "--mem-selection",
        choices=[
            "chunk_avg_logit",
            "weighted_overlap_avg_logit",
            "global_mean_q_logit",
            "future_mean_q_logit",
            "prefix_mean_q_logit",
            "ema_mean_q_logit",
            "keymerge_recurrent",
            "outside_q4_all",
        ],
        default="chunk_avg_logit",
    )
    ap.add_argument("--q4-block-size", type=int, default=32)
    ap.add_argument("--mem-chunk-size", type=int, default=1536)
    ap.add_argument("--mem-stride", type=int, default=0)
    ap.add_argument("--mem-topk-per-chunk", type=int, default=64)
    ap.add_argument("--hard-mem-topk-per-chunk", type=int, default=0)
    ap.add_argument("--easy-mem-topk-per-chunk", type=int, default=0)
    ap.add_argument("--mem-overlap-later-weight", type=float, default=2.0)
    ap.add_argument("--mem-score-samples-per-qhead", type=int, default=256)
    ap.add_argument("--mem-ema-beta", type=float, default=0.95)
    ap.add_argument("--seed", type=int, default=20260609)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    qk_dir = Path(args.qk_trace_dir)
    v_dir = Path(args.v_trace_dir)
    qk_events = parse_meta(qk_dir)
    v_events = parse_meta(v_dir)
    windows = parse_windows(args.windows_by_layer)
    layer_filter = parse_layer_set(args.layers)
    hard_heads = parse_head_set(args.hard_heads)
    n_rep = args.n_q_heads // args.n_kv_heads
    scale = args.attention_scale if args.attention_scale > 0.0 else 1.0 / math.sqrt(args.head_dim)
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    rng = np.random.default_rng(args.seed)

    rows: list[dict] = []
    by_layer: dict[str, list[dict]] = defaultdict(list)
    by_layer_kv: dict[str, list[dict]] = defaultdict(list)
    keymerge_by_layer_kv: dict[str, dict] = {}
    full_heads = []
    t0 = time.time()

    for layer in sorted(windows):
        if layer_filter is not None and layer not in layer_filter:
            continue
        for kvh, baseline_window in enumerate(windows[layer]):
            if baseline_window == 0:
                full_heads.append({"layer": layer, "kv_head": kvh})
                continue
            is_hard_head = (layer, kvh) in hard_heads
            candidate_window = (
                baseline_window if args.candidate_window_from_baseline
                else args.hard_candidate_window if is_hard_head and args.hard_candidate_window > 0
                else args.easy_candidate_window if (not is_hard_head) and args.easy_candidate_window > 0
                else args.candidate_window
            )
            mem_topk_per_chunk = (
                args.hard_mem_topk_per_chunk if is_hard_head and args.hard_mem_topk_per_chunk > 0
                else args.easy_mem_topk_per_chunk if (not is_hard_head) and args.easy_mem_topk_per_chunk > 0
                else args.mem_topk_per_chunk
            )

            k = load_head(
                qk_events, qk_dir,
                layer=layer, name=args.k_name, head=kvh, ctx=args.ctx, dim=args.head_dim,
                n_heads=args.n_kv_heads, chunk=args.chunk, device=device,
            )
            v = load_head(
                v_events, v_dir,
                layer=layer, name=args.v_name, head=kvh, ctx=args.ctx, dim=args.head_dim,
                n_heads=args.n_kv_heads, chunk=args.chunk, device=device,
            )

            q_by_head = []
            qhead_ids = list(range(kvh * n_rep, (kvh + 1) * n_rep))
            for qh in qhead_ids:
                q_by_head.append(load_head(
                    qk_events, qk_dir,
                    layer=layer, name=args.q_name, head=qh, ctx=args.ctx, dim=args.head_dim,
                    n_heads=args.n_q_heads, chunk=args.chunk, device=device,
                ))

            keymerge_states = None
            keymerge_stats: dict = {}
            k_q4 = None
            v_q4 = None
            if args.mem_selection == "keymerge_recurrent":
                mem_idx_np = np.empty(0, dtype=np.int64)
                keymerge_states, keymerge_stats = build_keymerge_memory_states(
                    k,
                    v,
                    candidate_window,
                    scale,
                )
                keymerge_by_layer_kv[f"{layer}:{kvh}"] = keymerge_stats
            elif args.mem_selection == "outside_q4_all":
                mem_idx_np = np.empty(0, dtype=np.int64)
                k_q4 = fake_quant_dequant_q4_0_rows(k, args.q4_block_size)
                v_q4 = fake_quant_dequant_q4_0_rows(v, args.q4_block_size)
            elif args.mem_selection == "weighted_overlap_avg_logit":
                mem_idx_np = choose_weighted_overlap_avg_logit(
                    q_by_head,
                    k,
                    min(args.train_end, args.ctx),
                    args.mem_chunk_size,
                    args.mem_stride if args.mem_stride > 0 else max(1, args.mem_chunk_size // 2),
                    mem_topk_per_chunk,
                    args.mem_score_samples_per_qhead,
                    scale,
                    args.seed + layer * 17 + kvh,
                    args.mem_overlap_later_weight,
                )
            elif args.mem_selection == "global_mean_q_logit":
                mem_idx_np = choose_global_mean_q_logit(
                    q_by_head,
                    k,
                    min(args.train_end, args.ctx),
                    args.mem_chunk_size,
                    mem_topk_per_chunk,
                    args.mem_score_samples_per_qhead,
                    scale,
                    args.seed + layer * 17 + kvh,
                )
            elif args.mem_selection == "future_mean_q_logit":
                mem_idx_np = choose_future_mean_q_logit(
                    q_by_head,
                    k,
                    min(args.train_end, args.ctx),
                    args.mem_chunk_size,
                    mem_topk_per_chunk,
                    scale,
                )
            elif args.mem_selection == "prefix_mean_q_logit":
                mem_idx_np = choose_prefix_mean_q_logit(
                    q_by_head,
                    k,
                    min(args.train_end, args.ctx),
                    args.mem_chunk_size,
                    mem_topk_per_chunk,
                    scale,
                )
            elif args.mem_selection == "ema_mean_q_logit":
                mem_idx_np = choose_ema_mean_q_logit(
                    q_by_head,
                    k,
                    min(args.train_end, args.ctx),
                    args.mem_chunk_size,
                    mem_topk_per_chunk,
                    scale,
                    args.mem_ema_beta,
                )
            else:
                mem_idx_np = choose_chunk_avg_logit(
                    q_by_head,
                    k,
                    min(args.train_end, args.ctx),
                    args.mem_chunk_size,
                    mem_topk_per_chunk,
                    args.mem_score_samples_per_qhead,
                    scale,
                    args.seed + layer * 17 + kvh,
                    args.mem_stride if args.mem_stride > 0 else None,
                )
            mem_idx = torch.as_tensor(mem_idx_np, dtype=torch.long, device=device)

            eval_candidates = np.arange(args.eval_start, args.ctx, dtype=np.int64)
            take = min(args.samples_per_qhead, eval_candidates.size)
            positions_by_qh = {
                qh: np.sort(rng.choice(eval_candidates, size=take, replace=False))
                for qh in qhead_ids
            }

            with torch.no_grad():
                for qh, q in zip(qhead_ids, q_by_head):
                    for t0_pos in positions_by_qh[qh]:
                        t = int(t0_pos)
                        q_t = q[t]
                        full = attn(q_t, k[: t + 1], v[: t + 1], scale)

                        b_start = max(0, t - baseline_window + 1)
                        baseline = attn(q_t, k[b_start : t + 1], v[b_start : t + 1], scale)

                        if args.mem_selection == "keymerge_recurrent":
                            candidate, mem_mass, mem_used = attn_swa_keymerge(
                                q_t, k, v, t, candidate_window, keymerge_states, scale
                            )
                        elif args.mem_selection == "outside_q4_all":
                            if k_q4 is None or v_q4 is None:
                                raise RuntimeError("outside_q4_all missing quantized K/V")
                            candidate, mem_mass, mem_used = attn_swa_outside_q4(
                                q_t, k, v, k_q4, v_q4, t, candidate_window, scale
                            )
                        else:
                            candidate, mem_mass, mem_used = attn_swa_mem(
                                q_t, k, v, t, candidate_window, mem_idx, scale
                            )
                        candidate_norm2 = float(torch.dot(candidate, candidate).item())
                        full_norm2 = float(torch.dot(full, full).item())
                        candidate_dot_full = float(torch.dot(candidate, full).item())

                        row = {
                            "layer": layer,
                            "kv_head": kvh,
                            "q_head": qh,
                            "pos": t,
                            "baseline_window": baseline_window,
                            "candidate_window": candidate_window,
                            "is_hard_head": int(is_hard_head),
                            "mem_topk_per_chunk": mem_topk_per_chunk,
                            "mem_slots_total": int(args.train_end if args.mem_selection == "outside_q4_all" else candidate_window if args.mem_selection == "keymerge_recurrent" else mem_idx.numel()),
                            "mem_slots_used": mem_used,
                            "mem_attention_mass": mem_mass,
                            "baseline_cos": cosine(baseline, full),
                            "candidate_cos": cosine(candidate, full),
                            "baseline_mse": float(torch.mean((baseline - full) ** 2).item()),
                            "candidate_mse": float(torch.mean((candidate - full) ** 2).item()),
                            "candidate_norm2": candidate_norm2,
                            "full_norm2": full_norm2,
                            "candidate_dot_full": candidate_dot_full,
                            "candidate_norm_ratio": float(math.sqrt(candidate_norm2 / max(full_norm2, 1e-12))),
                        }
                        rows.append(row)
                        by_layer[str(layer)].append(row)
                        by_layer_kv[f"{layer}:{kvh}"].append(row)

            del k, v, q_by_head, keymerge_states, k_q4, v_q4
            if device.type == "cuda":
                torch.cuda.empty_cache()

            print(json.dumps({
                "progress": "kv_done",
                "layer": layer,
                "kv_head": kvh,
                "elapsed_sec": time.time() - t0,
                "rows": len(rows),
                "mem_slots": int(args.train_end if args.mem_selection == "outside_q4_all" else candidate_window if args.mem_selection == "keymerge_recurrent" else mem_idx.numel()),
                "keymerge_memory_slots_per_chunk": keymerge_stats.get("memory_slots_per_chunk"),
                "candidate_window": candidate_window,
                "mem_topk_per_chunk": mem_topk_per_chunk,
                "is_hard_head": is_hard_head,
            }), flush=True)

    alpha_by_layer_kv = apply_headwise_alpha(rows, args.head_dim)

    summary = {
        "scope": {
            "question": "Compare allocated per-head SWA without memory against 16-full + rest 8k SWA plus important-token memory at 128k.",
            "target": "full attention for each evaluated layer/kv/q head",
            "baseline_graph": "allocated: full heads use full; non-full heads use their calibrated per-head SWA window and no memory",
            "candidate_graph": "for top-token selections: full heads use full; all other heads use softmax(attention_scale * q [K_local; K_mem]^T) [V_local; V_mem]. For keymerge_recurrent: non-full heads use M0=true KV chunk0; chunk i attends [M_{i-1}; current_chunk_prefix]; M_i=softmax(attention_scale * K_i [Kmem_{i-1}; K_i]^T) applied to K and V. For outside_q4_all: non-full heads use softmax(attention_scale * q [K_old_q4; K_local_f16]^T) [V_old_q4; V_local_f16], with old tokens before the local window retained and fake-dequantized as GGML Q4_0.",
            "memory_selection": args.mem_selection,
            "qk_trace_dir": str(qk_dir),
            "v_trace_dir": str(v_dir),
            "ctx": args.ctx,
            "q_name": args.q_name,
            "k_name": args.k_name,
            "v_name": args.v_name,
            "attention_scale": scale,
            "layers": sorted(layer_filter) if layer_filter is not None else None,
            "train_end": args.train_end,
            "eval_start": args.eval_start,
            "samples_per_qhead": args.samples_per_qhead,
            "candidate_window": args.candidate_window,
            "candidate_window_from_baseline": args.candidate_window_from_baseline,
            "hard_heads": [{"layer": layer, "kv_head": kvh} for layer, kvh in sorted(hard_heads)],
            "hard_candidate_window": args.hard_candidate_window,
            "easy_candidate_window": args.easy_candidate_window,
            "mem_chunk_size": args.mem_chunk_size,
            "mem_stride": args.mem_stride if args.mem_stride > 0 else (max(1, args.mem_chunk_size // 2) if args.mem_selection == "weighted_overlap_avg_logit" else args.mem_chunk_size),
            "mem_topk_per_chunk": args.mem_topk_per_chunk,
            "hard_mem_topk_per_chunk": args.hard_mem_topk_per_chunk,
            "easy_mem_topk_per_chunk": args.easy_mem_topk_per_chunk,
            "mem_overlap_later_weight": args.mem_overlap_later_weight if args.mem_selection == "weighted_overlap_avg_logit" else None,
            "mem_score_samples_per_qhead": args.mem_score_samples_per_qhead,
            "mem_ema_beta": args.mem_ema_beta if args.mem_selection == "ema_mean_q_logit" else None,
            "q4_block_size": args.q4_block_size if args.mem_selection == "outside_q4_all" else None,
            "seed": args.seed,
            "device": str(device),
            "full_heads": full_heads,
            "full_head_count": len(full_heads),
        },
        "overall_nonfull": summarize(rows),
        "by_layer": {k: summarize(v) for k, v in sorted(by_layer.items(), key=lambda x: int(x[0]))},
        "by_layer_kv": {k: summarize(v) for k, v in sorted(by_layer_kv.items(), key=lambda x: (int(x[0].split(":")[0]), int(x[0].split(":")[1])))},
        "alpha_by_layer_kv": alpha_by_layer_kv,
        "keymerge_by_layer_kv": keymerge_by_layer_kv,
        "rows": rows,
    }

    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({
        "out": str(out_path),
        "overall_nonfull": summary["overall_nonfull"],
        "full_head_count": len(full_heads),
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
