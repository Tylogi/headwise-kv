from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from eval_layer3_postffn_reinject import cosine_stats, load_heads, parse_meta, select_segments
from eval_layer3_recurrent_window import attn_one


def merge_kv_by_key_attention(
    k_mem: torch.Tensor,
    v_mem: torch.Tensor,
    k_cur: torch.Tensor,
    v_cur: torch.Tensor,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor, dict]:
    w, n_kv, d = k_cur.shape
    next_k = torch.empty_like(k_cur)
    next_v = torch.empty_like(v_cur)
    causal = torch.triu(torch.ones((w, w), device=k_cur.device, dtype=torch.bool), diagonal=1)
    masses = []
    entropies = []
    for kvh in range(n_kv):
        k_cat = torch.cat([k_mem[:, kvh], k_cur[:, kvh]], dim=0)
        v_cat = torch.cat([v_mem[:, kvh], v_cur[:, kvh]], dim=0)
        logits = (k_cur[:, kvh] @ k_cat.T) * scale
        logits[:, w:].masked_fill_(causal, -torch.inf)
        weights = torch.softmax(logits.float(), dim=-1)
        next_k[:, kvh] = weights @ k_cat
        next_v[:, kvh] = weights @ v_cat
        mem_mass = weights[:, :w].sum(dim=-1)
        entropy = -(weights * torch.clamp(weights, min=1e-30).log()).sum(dim=-1)
        masses.append(mem_mass.detach())
        entropies.append(entropy.detach())
    mass_t = torch.cat(masses)
    ent_t = torch.cat(entropies)
    return next_k, next_v, {
        "merge_old_mem_mass_mean": float(mass_t.mean().item()),
        "merge_old_mem_mass_p10": float(torch.quantile(mass_t, 0.10).item()),
        "merge_old_mem_mass_p50": float(torch.quantile(mass_t, 0.50).item()),
        "merge_old_mem_mass_p90": float(torch.quantile(mass_t, 0.90).item()),
        "merge_entropy_mean": float(ent_t.mean().item()),
        "merge_entropy_p50": float(torch.quantile(ent_t, 0.50).item()),
    }


def eval_chunk(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    k_mem: torch.Tensor,
    v_mem: torch.Tensor,
    *,
    chunk_start: int,
    window: int,
    samples_per_qhead: int,
    seed: int,
    scale: float,
) -> dict:
    rng = np.random.default_rng(seed)
    n_q_heads = q.shape[1]
    n_kv_heads = k.shape[1]
    n_rep = n_q_heads // n_kv_heads
    positions = np.arange(chunk_start, chunk_start + window, dtype=np.int64)
    take = min(samples_per_qhead, window)
    full_outs = []
    swa_outs = []
    cand_outs = []
    mem_masses = []
    mem_used_counts = []
    for qh in range(n_q_heads):
        kvh = qh // n_rep
        sampled = np.sort(rng.choice(positions, size=take, replace=False))
        for pos in sampled:
            t = int(pos)
            local = t - chunk_start
            q_t = q[t, qh]
            full = attn_one(q_t, k[: t + 1, kvh], v[: t + 1, kvh], scale)
            s = max(0, t - window + 1)
            swa = attn_one(q_t, k[s : t + 1, kvh], v[s : t + 1, kvh], scale)

            k_cat = torch.cat([k_mem[:, kvh], k[chunk_start : t + 1, kvh]], dim=0)
            v_cat = torch.cat([v_mem[:, kvh], v[chunk_start : t + 1, kvh]], dim=0)
            logits = (k_cat @ q_t) * scale
            weights = torch.softmax(logits.float(), dim=0)
            cand = v_cat.T @ weights
            mem_masses.append(float(weights[:window].sum().item()))
            mem_used_counts.append(window)
            full_outs.append(full)
            swa_outs.append(swa)
            cand_outs.append(cand)
    full_t = torch.stack(full_outs)
    return {
        "swa_vs_full": cosine_stats(torch.stack(swa_outs), full_t),
        "keymerge_memory_vs_full": cosine_stats(torch.stack(cand_outs), full_t),
        "q_memory_mass_mean": float(np.mean(mem_masses)),
        "q_memory_mass_p50": float(np.quantile(mem_masses, 0.50)),
        "q_memory_slots_used_mean": float(np.mean(mem_used_counts)),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ctx", type=int, default=65536)
    ap.add_argument("--window", type=int, default=8192)
    ap.add_argument("--layer", type=int, default=3)
    ap.add_argument("--n-q-heads", type=int, default=24)
    ap.add_argument("--n-kv-heads", type=int, default=4)
    ap.add_argument("--head-dim", type=int, default=256)
    ap.add_argument("--samples-per-qhead", type=int, default=64)
    ap.add_argument("--seed", type=int, default=20260612)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    t0 = time.time()
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    trace_dir = Path(args.trace_dir)
    events = parse_meta(trace_dir)
    q = torch.from_numpy(load_heads(select_segments(events, "Qcur", args.head_dim, args.n_q_heads, args.layer), args.ctx, args.n_q_heads, args.head_dim)).to(device)
    k = torch.from_numpy(load_heads(select_segments(events, "Kcur", args.head_dim, args.n_kv_heads, args.layer), args.ctx, args.n_kv_heads, args.head_dim)).to(device)
    v = torch.from_numpy(load_heads(select_segments(events, "Vcur", args.head_dim, args.n_kv_heads, args.layer), args.ctx, args.n_kv_heads, args.head_dim)).to(device)

    w = args.window
    if args.ctx % w != 0:
        raise RuntimeError("--ctx must be divisible by --window")
    n_chunks = args.ctx // w
    scale = 1.0 / math.sqrt(args.head_dim)
    k_mem = k[:w].clone()
    v_mem = v[:w].clone()
    chunks = []
    with torch.no_grad():
        for ci in range(1, n_chunks):
            s = ci * w
            e = s + w
            metrics = eval_chunk(
                q, k, v, k_mem, v_mem,
                chunk_start=s,
                window=w,
                samples_per_qhead=args.samples_per_qhead,
                seed=args.seed + ci,
                scale=scale,
            )
            next_k, next_v, merge_stats = merge_kv_by_key_attention(k_mem, v_mem, k[s:e], v[s:e], scale)
            k_mem, v_mem = next_k, next_v
            row = {
                "chunk": ci,
                "token_start": s,
                "token_end": e,
                "metrics": metrics,
                "merge": merge_stats,
            }
            chunks.append(row)
            print(json.dumps({"progress": "chunk_done", **row}), flush=True)

    swa_cos = [c["metrics"]["swa_vs_full"]["cos_mean"] for c in chunks]
    cand_cos = [c["metrics"]["keymerge_memory_vs_full"]["cos_mean"] for c in chunks]
    summary = {
        "scope": {
            "question": "Key-merge recurrent memory: merge previous memory KV and current true KV into one-window memory using K-attention, then use memory with true SWA/current prefix for QKV attention.",
            "graph": "M0=true KV chunk0. For chunk i>=1, Q attention uses [M_{i-1}; true current prefix]. Then M_i is formed by softmax(K_i [Kmem_{i-1};K_i_prefix]^T/sqrt(d)) applied to K-values for Kmem and V-values for Vmem.",
            "trace_dir": str(trace_dir),
            "ctx": args.ctx,
            "window": w,
            "layer": args.layer,
            "samples_per_qhead": args.samples_per_qhead,
            "device": str(device),
        },
        "overall": {
            "chunks_evaluated": len(chunks),
            "swa_vs_full_cos_mean_by_chunk_mean": float(np.mean(swa_cos)),
            "keymerge_memory_vs_full_cos_mean_by_chunk_mean": float(np.mean(cand_cos)),
            "keymerge_minus_swa_cos_mean_by_chunk_mean": float(np.mean(cand_cos) - np.mean(swa_cos)),
        },
        "chunks": chunks,
        "elapsed_sec": time.time() - t0,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({"out": str(out_path), "overall": summary["overall"], "elapsed_sec": summary["elapsed_sec"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
