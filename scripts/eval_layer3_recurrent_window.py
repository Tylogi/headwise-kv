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
from gguf import GGUFReader, dequantize

from eval_layer3_postffn_reinject import (
    cosine_stats,
    field_scalar,
    load_2d,
    load_heads,
    parse_meta,
    rms_norm_torch,
    rope_neox,
    select_segments,
    tensor_by_name,
)


def silu(x: torch.Tensor) -> torch.Tensor:
    return x * torch.sigmoid(x)


def load_weight(reader: GGUFReader, name: str, device: torch.device) -> torch.Tensor:
    t = tensor_by_name(reader, name)
    arr = dequantize(t.data, t.tensor_type).astype(np.float32, copy=False)
    return torch.from_numpy(arr).to(device=device)


def project_state_kv(
    state: torch.Tensor,
    positions: torch.Tensor,
    w_attn_norm: torch.Tensor,
    w_k: torch.Tensor,
    w_v: torch.Tensor,
    w_k_norm: torch.Tensor,
    eps: float,
    n_kv_heads: int,
    head_dim: int,
    n_rot: int,
    rope_base: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    x = rms_norm_torch(state, w_attn_norm, eps)
    k_raw = (x @ w_k.T).reshape(state.shape[0], n_kv_heads, head_dim)
    v = (x @ w_v.T).reshape(state.shape[0], n_kv_heads, head_dim)
    k_norm = rms_norm_torch(k_raw, w_k_norm, eps)
    k = rope_neox(k_norm, positions, n_rot, rope_base)
    return k, v


def attention_chunk(
    q_chunk: torch.Tensor,
    k_mem: torch.Tensor,
    v_mem: torch.Tensor,
    k_cur: torch.Tensor,
    v_cur: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    w, n_q_heads, d = q_chunk.shape
    n_kv_heads = k_cur.shape[1]
    n_rep = n_q_heads // n_kv_heads
    preo = torch.empty((w, n_q_heads, d), device=q_chunk.device, dtype=torch.float32)
    causal = torch.triu(torch.ones((w, w), device=q_chunk.device, dtype=torch.bool), diagonal=1)
    for kvh in range(n_kv_heads):
        k_cat = torch.cat([k_mem[:, kvh], k_cur[:, kvh]], dim=0)
        v_cat = torch.cat([v_mem[:, kvh], v_cur[:, kvh]], dim=0)
        for r in range(n_rep):
            qh = kvh * n_rep + r
            logits = (q_chunk[:, qh] @ k_cat.T) * scale
            logits[:, w:].masked_fill_(causal, -torch.inf)
            weights = torch.softmax(logits.float(), dim=-1)
            preo[:, qh] = weights @ v_cat
    return preo


def attn_one(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float) -> torch.Tensor:
    weights = torch.softmax((k @ q) * scale, dim=0)
    return v.T @ weights


def eval_sample_metrics(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    candidate_preo: torch.Tensor,
    *,
    chunk_start: int,
    window: int,
    samples_per_qhead: int,
    seed: int,
    scale: float,
) -> dict:
    rng = np.random.default_rng(seed)
    w, n_q_heads, _ = candidate_preo.shape
    n_kv_heads = k.shape[1]
    n_rep = n_q_heads // n_kv_heads
    positions = np.arange(chunk_start, chunk_start + w, dtype=np.int64)
    take = min(samples_per_qhead, w)
    full_outs = []
    swa_outs = []
    cand_outs = []
    rows = []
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
            cand = candidate_preo[local, qh]
            full_outs.append(full)
            swa_outs.append(swa)
            cand_outs.append(cand)
            rows.append({"q_head": qh, "kv_head": kvh, "pos": t})
    full_t = torch.stack(full_outs)
    return {
        "swa_vs_full": cosine_stats(torch.stack(swa_outs), full_t),
        "recurrent_vs_full": cosine_stats(torch.stack(cand_outs), full_t),
        "rows": rows,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace-dir", required=True)
    ap.add_argument("--model", default=r"E:\HeadWiseKV\models\Qwen3.6-27B-Q4_K_M.gguf")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ctx", type=int, default=32768)
    ap.add_argument("--window", type=int, default=8192)
    ap.add_argument("--layer", type=int, default=3)
    ap.add_argument("--n-q-heads", type=int, default=24)
    ap.add_argument("--n-kv-heads", type=int, default=4)
    ap.add_argument("--head-dim", type=int, default=256)
    ap.add_argument("--samples-per-qhead", type=int, default=128)
    ap.add_argument("--seed", type=int, default=20260612)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    t0 = time.time()
    trace_dir = Path(args.trace_dir)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")

    events = parse_meta(trace_dir)
    q_np = load_heads(select_segments(events, "Qcur", args.head_dim, args.n_q_heads, args.layer), args.ctx, args.n_q_heads, args.head_dim)
    k_np = load_heads(select_segments(events, "Kcur", args.head_dim, args.n_kv_heads, args.layer), args.ctx, args.n_kv_heads, args.head_dim)
    v_np = load_heads(select_segments(events, "Vcur", args.head_dim, args.n_kv_heads, args.layer), args.ctx, args.n_kv_heads, args.head_dim)
    attn_norm_np = load_2d(select_segments(events, "attn_norm", 5120, 512, args.layer), args.ctx, 5120)
    attn_output_np = load_2d(select_segments(events, "attn_output", 5120, 512, args.layer), args.ctx, 5120)
    attn_residual_np = load_2d(select_segments(events, "attn_residual", 5120, 512, args.layer), args.ctx, 5120)
    l_out_np = load_2d(select_segments(events, "l_out", 5120, 512, args.layer), args.ctx, 5120)

    reader = GGUFReader(args.model)
    eps = float(field_scalar(reader, "qwen35.attention.layer_norm_rms_epsilon", 1e-6))
    rope_base = float(field_scalar(reader, "qwen35.rope.freq_base", 10000000.0))
    n_rot = int(field_scalar(reader, "qwen35.rope.dimension_count", 64))

    w_attn_norm = torch.from_numpy(tensor_by_name(reader, f"blk.{args.layer}.attn_norm.weight").data.astype(np.float32)).to(device)
    w_post_norm = torch.from_numpy(tensor_by_name(reader, f"blk.{args.layer}.post_attention_norm.weight").data.astype(np.float32)).to(device)
    w_k_norm = torch.from_numpy(tensor_by_name(reader, f"blk.{args.layer}.attn_k_norm.weight").data.astype(np.float32)).to(device)
    w_k = load_weight(reader, f"blk.{args.layer}.attn_k.weight", device)
    w_v = load_weight(reader, f"blk.{args.layer}.attn_v.weight", device)
    w_q = load_weight(reader, f"blk.{args.layer}.attn_q.weight", device)
    w_o = load_weight(reader, f"blk.{args.layer}.attn_output.weight", device)
    w_up = load_weight(reader, f"blk.{args.layer}.ffn_up.weight", device)
    w_gate = load_weight(reader, f"blk.{args.layer}.ffn_gate.weight", device)
    w_down = load_weight(reader, f"blk.{args.layer}.ffn_down.weight", device)

    q = torch.from_numpy(q_np).to(device)
    k = torch.from_numpy(k_np).to(device)
    v = torch.from_numpy(v_np).to(device)
    scale = 1.0 / math.sqrt(args.head_dim)
    w = args.window
    n_chunks = args.ctx // w
    if args.ctx % w != 0:
        raise RuntimeError("--ctx must be divisible by --window")
    if n_chunks < 2:
        raise RuntimeError("need at least two chunks")

    # Initialize with the true first chunk output; after this, state is purely recurrent.
    state = torch.from_numpy(l_out_np[:w]).to(device)
    chunk_results = []
    all_preo_cand = []
    all_preo_full = []
    all_lout_cand = []
    all_lout_true = []

    with torch.no_grad():
        for ci in range(1, n_chunks):
            s = ci * w
            e = s + w
            prev_positions = torch.arange(s - w, s, device=device, dtype=torch.long)
            k_mem, v_mem = project_state_kv(
                state, prev_positions, w_attn_norm, w_k, w_v, w_k_norm,
                eps, args.n_kv_heads, args.head_dim, n_rot, rope_base,
            )
            q_chunk = q[s:e]
            k_cur = k[s:e]
            v_cur = v[s:e]
            preo = attention_chunk(q_chunk, k_mem, v_mem, k_cur, v_cur, scale)

            attn_norm_chunk = torch.from_numpy(attn_norm_np[s:e]).to(device)
            q_full = attn_norm_chunk @ w_q.T
            gate = torch.sigmoid(q_full[:, args.n_q_heads * args.head_dim:])
            gated = preo.reshape(w, args.n_q_heads * args.head_dim) * gate
            attn_out = gated @ w_o.T

            true_attn_residual = torch.from_numpy(attn_residual_np[s:e]).to(device)
            true_attn_output = torch.from_numpy(attn_output_np[s:e]).to(device)
            inp_sa = true_attn_residual - true_attn_output
            ffn_residual = inp_sa + attn_out
            ffn_norm = rms_norm_torch(ffn_residual, w_post_norm, eps)
            ffn_hidden = silu(ffn_norm @ w_gate.T) * (ffn_norm @ w_up.T)
            ffn_out = ffn_hidden @ w_down.T
            state = ffn_residual + ffn_out

            true_lout = torch.from_numpy(l_out_np[s:e]).to(device)
            sample = eval_sample_metrics(
                q, k, v, preo,
                chunk_start=s,
                window=w,
                samples_per_qhead=args.samples_per_qhead,
                seed=args.seed + ci,
                scale=scale,
            )
            lout_cos = F.cosine_similarity(state, true_lout, dim=-1)
            chunk_result = {
                "chunk": ci,
                "token_start": s,
                "token_end": e,
                "preo_metrics": {k_: v_ for k_, v_ in sample.items() if k_ != "rows"},
                "lout_vs_true": {
                    "cos_mean": float(lout_cos.mean().item()),
                    "cos_p10": float(torch.quantile(lout_cos, 0.10).item()),
                    "cos_p50": float(torch.quantile(lout_cos, 0.50).item()),
                    "cos_p90": float(torch.quantile(lout_cos, 0.90).item()),
                    "mse_mean": float(torch.mean((state - true_lout) ** 2).item()),
                    "samples": int(w),
                },
            }
            chunk_results.append(chunk_result)
            all_lout_cand.append(state.detach().cpu())
            all_lout_true.append(true_lout.detach().cpu())
            print(json.dumps({"progress": "chunk_done", **chunk_result}), flush=True)

    lout_c = torch.cat(all_lout_cand, dim=0)
    lout_t = torch.cat(all_lout_true, dim=0)
    lout_summary = cosine_stats(lout_c, lout_t)
    recurrent_cos = [c["preo_metrics"]["recurrent_vs_full"]["cos_mean"] for c in chunk_results]
    swa_cos = [c["preo_metrics"]["swa_vs_full"]["cos_mean"] for c in chunk_results]
    summary = {
        "scope": {
            "question": "Layer3 recurrent window state: previous chunk candidate l_out is fed back through layer3 KV projection as the synthetic previous window.",
            "graph": "S_1=true l_out chunk0. For chunk i>=1: K_mem,V_mem=KV(attn_norm(S_i)) at previous chunk positions; attention_i=Attn(Q_true_i,[K_mem,V_mem;K_true_i_prefix,V_true_i_prefix]); l_out_i is recomputed through gate, W_o, residual, post-attn RMSNorm, SwiGLU FFN; S_{i+1}=candidate l_out_i.",
            "trace_dir": str(trace_dir),
            "model": str(Path(args.model)),
            "ctx": args.ctx,
            "window": w,
            "layer": args.layer,
            "samples_per_qhead": args.samples_per_qhead,
            "device": str(device),
        },
        "overall": {
            "chunks_evaluated": len(chunk_results),
            "swa_vs_full_cos_mean_by_chunk_mean": float(np.mean(swa_cos)),
            "recurrent_vs_full_cos_mean_by_chunk_mean": float(np.mean(recurrent_cos)),
            "recurrent_minus_swa_cos_mean_by_chunk_mean": float(np.mean(recurrent_cos) - np.mean(swa_cos)),
            "lout_vs_true": lout_summary,
        },
        "chunks": chunk_results,
        "elapsed_sec": time.time() - t0,
    }
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({"out": str(out_path), "overall": summary["overall"], "elapsed_sec": summary["elapsed_sec"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
