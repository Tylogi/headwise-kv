from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from analyze_swa_qk_noinfo import DEFAULT_WINDOWS, parse_meta, parse_windows, sample_positions, select_segments


def choose_kpp(keys: np.ndarray, m: int, seed: int, pool: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = keys.shape[0]
    pool_idx = np.sort(rng.choice(n, size=min(pool, n), replace=False))
    x = keys[pool_idx].astype(np.float32)
    x = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
    chosen = [int(rng.integers(0, x.shape[0]))]
    dist2 = np.full(x.shape[0], np.inf, dtype=np.float32)
    for _ in range(1, m):
        d = 1.0 - np.clip(x @ x[chosen[-1]], -1.0, 1.0)
        dist2 = np.minimum(dist2, d * d)
        prob = dist2 / max(float(dist2.sum()), 1e-12)
        chosen.append(int(rng.choice(x.shape[0], p=prob)))
    return pool_idx[np.asarray(chosen, dtype=np.int64)]


def choose_top_vnorm(values: np.ndarray, m: int) -> np.ndarray:
    scores = np.linalg.norm(values.astype(np.float32), axis=1)
    if m >= scores.size:
        return np.argsort(-scores).astype(np.int64)
    idx = np.argpartition(-scores, kth=m - 1)[:m]
    return idx[np.argsort(-scores[idx])].astype(np.int64)


def choose_first(n: int, m: int) -> np.ndarray:
    return np.arange(min(n, m), dtype=np.int64)


def choose_chunk_avg_logit(
    q_by_head: list[torch.Tensor],
    k: torch.Tensor,
    train_end: int,
    chunk_size: int,
    topk_per_chunk: int,
    samples_per_qhead: int,
    scale: float,
    seed: int,
    stride: int | None = None,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    selected: list[np.ndarray] = []
    stride = stride or chunk_size
    for start in range(0, train_end, stride):
        end = min(train_end, start + chunk_size)
        n = end - start
        if n <= 0:
            continue
        score_sum = torch.zeros(n, device=k.device, dtype=torch.float32)
        score_count = torch.zeros(n, device=k.device, dtype=torch.float32)
        sample_n = min(samples_per_qhead, n)
        rel_positions = np.sort(rng.choice(np.arange(n, dtype=np.int64), size=sample_n, replace=False))
        k_chunk = k[start:end]
        key_rel = torch.arange(n, device=k.device)
        for q in q_by_head:
            q_sample = q[start + torch.as_tensor(rel_positions, device=q.device)]
            logits = (q_sample @ k_chunk.T) * scale
            q_rel = torch.as_tensor(rel_positions, device=k.device)[:, None]
            mask = key_rel[None, :] <= q_rel
            logits = logits.masked_fill(~mask, 0.0)
            score_sum += logits.sum(dim=0)
            score_count += mask.sum(dim=0).float()
        scores = score_sum / torch.clamp(score_count, min=1.0)
        k_take = min(topk_per_chunk, n)
        top = torch.topk(scores, k=k_take, largest=True).indices.detach().cpu().numpy()
        selected.append((top + start).astype(np.int64))
    if not selected:
        return np.empty(0, dtype=np.int64)
    out = np.concatenate(selected, axis=0)
    _, first_idx = np.unique(out, return_index=True)
    return out[np.sort(first_idx)]


def load_head_matrix_limited(segments: list[dict], head: int, ctx: int, dim: int) -> np.ndarray:
    out = np.empty((ctx, dim), dtype=np.float32)
    pos = 0
    for ev in segments:
        if pos >= ctx:
            break
        ne = [int(x) for x in ev["ne"]]
        n_tok = min(ne[2], ctx - pos)
        n_heads = ne[1]
        rows = ne[2] * n_heads
        raw = np.memmap(
            ev["file"],
            dtype=np.float32,
            mode="r",
            offset=int(ev["offset_bytes"]),
            shape=(rows, dim),
        )
        view = raw.reshape(ne[2], n_heads, dim)
        out[pos : pos + n_tok] = view[:n_tok, head, :]
        pos += n_tok
    if pos != ctx:
        raise RuntimeError(f"trace token count mismatch: loaded={pos}, expected={ctx}")
    return out


def load_qkv(qk_dir: Path, v_dir: Path, layer: int, kvh: int, qh: int, ctx: int, dim: int, n_q: int, n_kv: int, chunk: int, device: torch.device):
    qk_events = parse_meta(qk_dir)
    v_events = parse_meta(v_dir)
    q_segments = select_segments(qk_events, layer=layer, name="Qcur", dim=dim, n_heads=n_q, chunk=chunk)
    k_segments = select_segments(qk_events, layer=layer, name="Kcur", dim=dim, n_heads=n_kv, chunk=chunk)
    v_segments = select_segments(v_events, layer=layer, name="Vcur", dim=dim, n_heads=n_kv, chunk=chunk)
    if not q_segments or not k_segments or not v_segments:
        raise RuntimeError(f"missing Q/K/V segments for layer={layer}")
    q_np = load_head_matrix_limited(q_segments, qh, ctx, dim)
    k_np = load_head_matrix_limited(k_segments, kvh, ctx, dim)
    v_np = load_head_matrix_limited(v_segments, kvh, ctx, dim)
    q = torch.from_numpy(q_np).to(device=device, dtype=torch.float32)
    k = torch.from_numpy(k_np).to(device=device, dtype=torch.float32)
    v = torch.from_numpy(v_np).to(device=device, dtype=torch.float32)
    return q, k, v, k_np, v_np


def attn(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float) -> torch.Tensor:
    z = (k @ q) * scale
    w = torch.softmax(z.float(), dim=0)
    return v.T @ w


def combined_swa_mem(q: torch.Tensor, k_swa: torch.Tensor, v_swa: torch.Tensor, mem_k: torch.Tensor, mem_v: torch.Tensor, scale: float) -> torch.Tensor:
    z_swa = k_swa @ q
    z_mem = mem_k @ q
    z = torch.cat([z_swa, z_mem], dim=0) * scale
    w = torch.softmax(z.float(), dim=0)
    vals = torch.cat([v_swa, mem_v], dim=0)
    return vals.T @ w


def combined_swa_mem_with_mass(q: torch.Tensor, k_swa: torch.Tensor, v_swa: torch.Tensor, mem_k: torch.Tensor, mem_v: torch.Tensor, scale: float) -> tuple[torch.Tensor, float]:
    z_swa = k_swa @ q
    z_mem = mem_k @ q
    z = torch.cat([z_swa, z_mem], dim=0) * scale
    w = torch.softmax(z.float(), dim=0)
    vals = torch.cat([v_swa, mem_v], dim=0)
    mem_mass = torch.sum(w[z_swa.numel():])
    return vals.T @ w, float(mem_mass.item())


def cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(F.cosine_similarity(a[None, :], b[None, :], dim=-1).item())


def eval_qhead(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mem_k: torch.Tensor, mem_v: torch.Tensor, positions: np.ndarray, window: int, scale: float) -> dict:
    rows = []
    with torch.no_grad():
        for t0 in positions:
            t = int(t0)
            full = attn(q[t], k[: t + 1], v[: t + 1], scale)
            start = max(0, t - window + 1)
            swa = attn(q[t], k[start : t + 1], v[start : t + 1], scale)
            mem_only = attn(q[t], mem_k, mem_v, scale)
            cand, mem_mass = combined_swa_mem_with_mass(q[t], k[start : t + 1], v[start : t + 1], mem_k, mem_v, scale)
            rows.append({
                "full_norm": float(torch.linalg.vector_norm(full).item()),
                "swa_cos": cosine(swa, full),
                "mem_only_cos": cosine(mem_only, full),
                "swa_mem_cos": cosine(cand, full),
                "mem_attention_mass": mem_mass,
                "swa_mse": float(torch.mean((swa - full) ** 2).item()),
                "mem_only_mse": float(torch.mean((mem_only - full) ** 2).item()),
                "swa_mem_mse": float(torch.mean((cand - full) ** 2).item()),
            })
    return summarize_rows(rows)


def summarize_rows(rows: list[dict]) -> dict:
    out = {"samples": len(rows)}
    if not rows:
        return out
    for key in rows[0]:
        arr = np.asarray([r[key] for r in rows], dtype=np.float64)
        out[f"{key}_mean"] = float(arr.mean())
        out[f"{key}_p50"] = float(np.quantile(arr, 0.50))
        out[f"{key}_p10"] = float(np.quantile(arr, 0.10))
        out[f"{key}_p90"] = float(np.quantile(arr, 0.90))
    out["swa_mem_minus_swa_cos_mean"] = out["swa_mem_cos_mean"] - out["swa_cos_mean"]
    out["swa_mem_minus_swa_mse_mean"] = out["swa_mem_mse_mean"] - out["swa_mse_mean"]
    return out


def train_memory(k_train: torch.Tensor, v_train: torch.Tensor, init_idx: np.ndarray, steps: int, batch: int, lr: float, scale: float, seed: int, log_every: int) -> tuple[torch.Tensor, torch.Tensor, list[dict]]:
    torch.manual_seed(seed)
    mem_k = torch.nn.Parameter(k_train[torch.as_tensor(init_idx, device=k_train.device)].detach().clone())
    mem_v = torch.nn.Parameter(v_train[torch.as_tensor(init_idx, device=v_train.device)].detach().clone())
    opt = torch.optim.AdamW([mem_k, mem_v], lr=lr, weight_decay=0.0)
    hist = []
    n = k_train.shape[0]
    t0 = time.time()
    for step in range(steps + 1):
        idx = torch.randint(0, n, (batch,), device=k_train.device)
        x = k_train[idx]
        y = v_train[idx]
        logits = (x @ mem_k.T) * scale
        pred = torch.softmax(logits.float(), dim=-1) @ mem_v
        loss = torch.mean((pred - y) ** 2)
        if step > 0:
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        if step == 0 or step % log_every == 0 or step == steps:
            rec = {"step": step, "loss": float(loss.item()), "elapsed_sec": time.time() - t0}
            hist.append(rec)
            print(json.dumps(rec), flush=True)
    return mem_k.detach(), mem_v.detach(), hist


def precompute_full_targets(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    positions: np.ndarray,
    scale: float,
    chunk: int,
) -> torch.Tensor:
    outs = []
    with torch.no_grad():
        for i in range(0, len(positions), chunk):
            block_pos = positions[i : i + chunk]
            block = []
            for t0 in block_pos:
                t = int(t0)
                block.append(attn(q[t], k[: t + 1], v[: t + 1], scale))
            outs.append(torch.stack(block, dim=0))
    return torch.cat(outs, dim=0)


def train_q_to_o_memory(
    q_train: torch.Tensor,
    y_train: torch.Tensor,
    init_k: torch.Tensor,
    init_v: torch.Tensor,
    steps: int,
    batch: int,
    lr: float,
    scale: float,
    seed: int,
    log_every: int,
) -> tuple[torch.Tensor, torch.Tensor, list[dict]]:
    torch.manual_seed(seed)
    mem_k = torch.nn.Parameter(init_k.detach().clone())
    mem_v = torch.nn.Parameter(init_v.detach().clone())
    opt = torch.optim.AdamW([mem_k, mem_v], lr=lr, weight_decay=0.0)
    hist = []
    n = q_train.shape[0]
    t0 = time.time()
    for step in range(steps + 1):
        idx = torch.randint(0, n, (batch,), device=q_train.device)
        x = q_train[idx]
        y = y_train[idx]
        logits = (x @ mem_k.T) * scale
        pred = torch.softmax(logits.float(), dim=-1) @ mem_v
        loss = torch.mean((pred - y) ** 2)
        if step > 0:
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        if step == 0 or step % log_every == 0 or step == steps:
            pred_cos = F.cosine_similarity(pred, y, dim=-1).mean()
            rec = {"step": step, "loss": float(loss.item()), "cos": float(pred_cos.item()), "elapsed_sec": time.time() - t0}
            hist.append(rec)
            print(json.dumps(rec), flush=True)
    return mem_k.detach(), mem_v.detach(), hist


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--qk-trace-dir", default=r"D:\qwen36_swa_noinfo_stats\qwen36_qk_noinfo_ctx64k_20260609-132233")
    ap.add_argument("--v-trace-dir", default=r"D:\qwen36_swa_noinfo_stats\qwen36_vpool_vtrace_ctx64k_20260609-134527")
    ap.add_argument("--out-dir", default=r"D:\qwen36_kv_mlp_memory_one_head")
    ap.add_argument("--windows-by-layer", default=DEFAULT_WINDOWS)
    ap.add_argument("--layer", type=int, default=39)
    ap.add_argument("--kv-head", type=int, default=0)
    ap.add_argument("--window-override", type=int, default=0)
    ap.add_argument("--ctx", type=int, default=65536)
    ap.add_argument("--chunk", type=int, default=0)
    ap.add_argument("--head-dim", type=int, default=256)
    ap.add_argument("--n-q-heads", type=int, default=24)
    ap.add_argument("--n-kv-heads", type=int, default=4)
    ap.add_argument("--mem-slots", type=int, default=64)
    ap.add_argument("--init-method", choices=["first", "top_vnorm", "kpp", "chunk_avg_logit"], default="top_vnorm")
    ap.add_argument("--init-pool", type=int, default=8192)
    ap.add_argument("--init-chunk-size", type=int, default=1536)
    ap.add_argument("--init-stride", type=int, default=0)
    ap.add_argument("--init-topk-per-chunk", type=int, default=64)
    ap.add_argument("--init-score-samples-per-qhead", type=int, default=256)
    ap.add_argument("--train-end", type=int, default=49152)
    ap.add_argument("--eval-start", type=int, default=49152)
    ap.add_argument("--eval-samples-per-qhead", type=int, default=128)
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--objective", choices=["k_to_v", "q_to_full_o"], default="k_to_v")
    ap.add_argument("--train-samples-per-qhead", type=int, default=1024)
    ap.add_argument("--target-chunk", type=int, default=32)
    ap.add_argument("--seed", type=int, default=20260609)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--log-every", type=int, default=50)
    args = ap.parse_args()

    windows = parse_windows(args.windows_by_layer)
    window = args.window_override if args.window_override > 0 else windows[args.layer][args.kv_head]
    if window == 0:
        raise RuntimeError("selected head is full; choose a non-full head")
    n_rep = args.n_q_heads // args.n_kv_heads
    qheads = list(range(args.kv_head * n_rep, (args.kv_head + 1) * n_rep))
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    scale = 1.0 / math.sqrt(args.head_dim)

    q0, k, v, k_np, _ = load_qkv(Path(args.qk_trace_dir), Path(args.v_trace_dir), args.layer, args.kv_head, qheads[0], args.ctx, args.head_dim, args.n_q_heads, args.n_kv_heads, args.chunk, device)
    del q0
    train_end = min(args.train_end, args.ctx)
    if args.init_method == "first":
        init_idx = choose_first(train_end, args.mem_slots)
        init_desc = "first K actual KV pairs from train prefix"
    elif args.init_method == "top_vnorm":
        v_train_np = v[:train_end].detach().cpu().numpy()
        init_idx = choose_top_vnorm(v_train_np, args.mem_slots)
        init_desc = "top-K actual KV pairs by ||V_i|| over train prefix"
    else:
        if args.init_method == "kpp":
            init_idx = choose_kpp(k_np[:train_end], args.mem_slots, args.seed, args.init_pool)
            init_desc = "kmeans++-style diverse actual KV pairs from train prefix"
        else:
            q_for_score = []
            for qh in qheads:
                q, _, _, _, _ = load_qkv(Path(args.qk_trace_dir), Path(args.v_trace_dir), args.layer, args.kv_head, qh, args.ctx, args.head_dim, args.n_q_heads, args.n_kv_heads, args.chunk, device)
                q_for_score.append(q)
            init_idx = choose_chunk_avg_logit(
                q_for_score,
                k,
                train_end,
                args.init_chunk_size,
                args.init_topk_per_chunk,
                args.init_score_samples_per_qhead,
                scale,
                args.seed,
                args.init_stride if args.init_stride > 0 else None,
            )
            if init_idx.size > args.mem_slots:
                init_idx = init_idx[:args.mem_slots]
            init_desc = f"per-chunk top average causal QK logit, chunk={args.init_chunk_size}, topk={args.init_topk_per_chunk}"
    out_dir = Path(args.out_dir) / f"layer{args.layer:02d}_kv{args.kv_head}_m{args.mem_slots}_{time.strftime('%Y%m%d-%H%M%S')}"
    out_dir.mkdir(parents=True, exist_ok=True)

    eval_rng = np.random.default_rng(args.seed + 1)
    eval_positions = np.sort(eval_rng.choice(np.arange(args.eval_start, args.ctx, dtype=np.int64), size=min(args.eval_samples_per_qhead, args.ctx - args.eval_start), replace=False))

    init_mem_k = k[torch.as_tensor(init_idx, device=device)]
    init_mem_v = v[torch.as_tensor(init_idx, device=device)]
    init_rows = {}
    for qh in qheads:
        q, _, _, _, _ = load_qkv(Path(args.qk_trace_dir), Path(args.v_trace_dir), args.layer, args.kv_head, qh, args.ctx, args.head_dim, args.n_q_heads, args.n_kv_heads, args.chunk, device)
        init_rows[str(qh)] = eval_qhead(q, k, v, init_mem_k, init_mem_v, eval_positions, window, scale)
        del q

    if args.objective == "k_to_v":
        mem_k, mem_v, train_history = train_memory(k[:train_end], v[:train_end], init_idx, args.steps, args.batch, args.lr, scale, args.seed, args.log_every)
        train_tokens_or_samples = train_end
        train_objective_text = "MSE(softmax(k_i K_mem^T/sqrt(d)) V_mem, v_i)"
    else:
        train_rng = np.random.default_rng(args.seed + 2)
        train_start = max(window, 1)
        if train_start >= train_end:
            train_start = 1
        candidates = np.arange(train_start, train_end, dtype=np.int64)
        train_positions = np.sort(train_rng.choice(
            candidates,
            size=min(args.train_samples_per_qhead, candidates.size),
            replace=False,
        ))
        q_parts = []
        y_parts = []
        for qh in qheads:
            q, _, _, _, _ = load_qkv(Path(args.qk_trace_dir), Path(args.v_trace_dir), args.layer, args.kv_head, qh, args.ctx, args.head_dim, args.n_q_heads, args.n_kv_heads, args.chunk, device)
            y = precompute_full_targets(q, k, v, train_positions, scale, args.target_chunk)
            q_parts.append(q[torch.as_tensor(train_positions, device=device)])
            y_parts.append(y)
            del q
        q_train = torch.cat(q_parts, dim=0)
        y_train = torch.cat(y_parts, dim=0)
        mem_k, mem_v, train_history = train_q_to_o_memory(q_train, y_train, init_mem_k, init_mem_v, args.steps, args.batch, args.lr, scale, args.seed, args.log_every)
        train_tokens_or_samples = int(q_train.shape[0])
        train_objective_text = "MSE(softmax(q_t K_mem^T/sqrt(d)) V_mem, full_attention(q_t,K_prefix,V_prefix))"

    trained_rows = {}
    for qh in qheads:
        q, _, _, _, _ = load_qkv(Path(args.qk_trace_dir), Path(args.v_trace_dir), args.layer, args.kv_head, qh, args.ctx, args.head_dim, args.n_q_heads, args.n_kv_heads, args.chunk, device)
        trained_rows[str(qh)] = eval_qhead(q, k, v, mem_k, mem_v, eval_positions, window, scale)
        del q

    def mean_group(group: dict[str, dict]) -> dict:
        keys = [k for k in next(iter(group.values())) if k != "samples"]
        out = {"qheads": qheads, "samples_per_qhead": int(eval_positions.size), "total_samples": int(eval_positions.size * len(qheads))}
        for key in keys:
            out[key] = float(np.mean([group[str(qh)][key] for qh in qheads]))
        return out

    result = {
        "scope": {
            "question": "One-head KV-MLP memory: train f(k)=v, then compare SWA+memory against full attention on long-context held-out positions.",
            "candidate_graph": "candidate(q)=softmax([qK_swa^T, qK_mem^T]/sqrt(d)) [V_swa; V_mem]",
            "training_objective": train_objective_text,
            "qk_trace_dir": str(Path(args.qk_trace_dir)),
            "v_trace_dir": str(Path(args.v_trace_dir)),
            "layer": args.layer,
            "kv_head": args.kv_head,
            "qheads": qheads,
            "window": window,
            "window_override": args.window_override if args.window_override > 0 else None,
            "ctx": args.ctx,
            "train_tokens": train_end,
            "train_samples": train_tokens_or_samples,
            "objective": args.objective,
            "train_samples_per_qhead": args.train_samples_per_qhead if args.objective == "q_to_full_o" else None,
            "eval_start": args.eval_start,
            "eval_samples_per_qhead": int(eval_positions.size),
            "mem_slots": args.mem_slots,
            "init": init_desc,
            "init_method": args.init_method,
            "init_chunk_size": args.init_chunk_size if args.init_method == "chunk_avg_logit" else None,
            "init_stride": args.init_stride if args.init_method == "chunk_avg_logit" else None,
            "init_topk_per_chunk": args.init_topk_per_chunk if args.init_method == "chunk_avg_logit" else None,
            "init_score_samples_per_qhead": args.init_score_samples_per_qhead if args.init_method == "chunk_avg_logit" else None,
            "init_indices": init_idx.tolist(),
            "steps": args.steps,
            "batch": args.batch,
            "lr": args.lr,
            "seed": args.seed,
            "device": str(device),
        },
        "init_eval_by_qhead": init_rows,
        "init_eval_mean": mean_group(init_rows),
        "train_history": train_history,
        "trained_eval_by_qhead": trained_rows,
        "trained_eval_mean": mean_group(trained_rows),
    }
    out_path = out_dir / "summary.json"
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    torch.save({"mem_k": mem_k.cpu(), "mem_v": mem_v.cpu(), "init_idx": init_idx}, out_dir / "memory.pt")
    print(json.dumps({"out": str(out_path), "init_eval_mean": result["init_eval_mean"], "trained_eval_mean": result["trained_eval_mean"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
