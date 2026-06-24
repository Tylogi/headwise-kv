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


def parse_meta(trace_dir: Path) -> list[dict]:
    events: list[dict] = []
    offsets: dict[str, int] = defaultdict(int)
    with (trace_dir / "trace_meta.jsonl").open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            ev = json.loads(line)
            if ev.get("event") == "tensor":
                path = str(Path(ev["file"]))
                ev["offset_bytes"] = offsets[path]
                ne = [int(x) for x in ev["ne"]]
                offsets[path] += int(np.prod(ne)) * 4
            events.append(ev)
    return events


def select_segments(events: list[dict], name: str, shape0: int, shape1: int, layer: int = 3) -> list[dict]:
    out = []
    for ev in events:
        if ev.get("event") != "tensor" or int(ev["layer"]) != layer or ev["name"] != name:
            continue
        ne = [int(x) for x in ev["ne"]]
        if ne[0] == shape0 and ne[1] == shape1:
            out.append(ev)
    out.sort(key=lambda x: int(x["batch"]))
    return out


def load_2d(segments: list[dict], ctx: int, dim: int) -> np.ndarray:
    if not segments:
        raise RuntimeError("no matching 2D trace segments found")
    out = np.empty((ctx, dim), dtype=np.float32)
    pos = 0
    for ev in segments:
        ne = [int(x) for x in ev["ne"]]
        n_tok = ne[1]
        raw = np.memmap(ev["file"], dtype=np.float32, mode="r", offset=int(ev["offset_bytes"]), shape=(n_tok, dim))
        out[pos : pos + n_tok] = raw
        pos += n_tok
    if pos != ctx:
        raise RuntimeError(f"loaded {pos} tokens, expected {ctx}")
    return out


def load_heads(segments: list[dict], ctx: int, n_heads: int, dim: int) -> np.ndarray:
    if not segments:
        raise RuntimeError("no matching head trace segments found")
    out = np.empty((ctx, n_heads, dim), dtype=np.float32)
    pos = 0
    for ev in segments:
        ne = [int(x) for x in ev["ne"]]
        n_tok = ne[2]
        rows = n_tok * n_heads
        raw = np.memmap(ev["file"], dtype=np.float32, mode="r", offset=int(ev["offset_bytes"]), shape=(rows, dim))
        out[pos : pos + n_tok] = raw.reshape(n_tok, n_heads, dim)
        pos += n_tok
    if pos != ctx:
        raise RuntimeError(f"loaded {pos} tokens, expected {ctx}")
    return out


def tensor_by_name(reader: GGUFReader, name: str):
    for tensor in reader.tensors:
        if tensor.name == name:
            return tensor
    raise KeyError(name)


def field_scalar(reader: GGUFReader, name: str, default: float | int) -> float | int:
    field = reader.fields.get(name)
    if field is None:
        return default
    part = field.parts[-1]
    return part.tolist()[0]


def rms_norm_np(x: np.ndarray, weight: np.ndarray, eps: float) -> np.ndarray:
    y = x.astype(np.float32, copy=False)
    inv = 1.0 / np.sqrt(np.mean(y * y, axis=-1, keepdims=True) + eps)
    return (y * inv * weight.astype(np.float32)).astype(np.float32)


def rms_norm_torch(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    return x * torch.rsqrt(torch.mean(x * x, dim=-1, keepdim=True) + eps) * weight


def rope_neox(x: torch.Tensor, positions: torch.Tensor, n_rot: int, base: float) -> torch.Tensor:
    y = x.clone()
    half = n_rot // 2
    freq = base ** (-torch.arange(0, half, device=x.device, dtype=torch.float32) / half)
    angles = positions.to(torch.float32)[:, None] * freq[None, :]
    cos = torch.cos(angles)[:, None, :]
    sin = torch.sin(angles)[:, None, :]
    a = y[..., :half].clone()
    b = y[..., half:n_rot].clone()
    y[..., :half] = a * cos - b * sin
    y[..., half:n_rot] = b * cos + a * sin
    return y


def rope_interleaved(x: torch.Tensor, positions: torch.Tensor, n_rot: int, base: float) -> torch.Tensor:
    y = x.clone()
    freq = base ** (-torch.arange(0, n_rot, 2, device=x.device, dtype=torch.float32) / n_rot)
    angles = positions.to(torch.float32)[:, None] * freq[None, :]
    cos = torch.cos(angles)[:, None, :]
    sin = torch.sin(angles)[:, None, :]
    a = y[..., 0:n_rot:2].clone()
    b = y[..., 1:n_rot:2].clone()
    y[..., 0:n_rot:2] = a * cos - b * sin
    y[..., 1:n_rot:2] = b * cos + a * sin
    return y


def cosine_stats(pred: torch.Tensor, target: torch.Tensor) -> dict[str, float]:
    cos = F.cosine_similarity(pred, target, dim=-1)
    mse = torch.mean((pred - target) ** 2, dim=-1)
    return {
        "cos_mean": float(cos.mean().item()),
        "cos_p10": float(torch.quantile(cos, 0.10).item()),
        "cos_p50": float(torch.quantile(cos, 0.50).item()),
        "cos_p90": float(torch.quantile(cos, 0.90).item()),
        "mse_mean": float(mse.mean().item()),
        "samples": int(pred.shape[0]),
    }


def grouped_cosine_stats(pred: torch.Tensor, target: torch.Tensor, rows: list[dict], key: str) -> dict[str, dict[str, float]]:
    groups: dict[int, list[int]] = defaultdict(list)
    for idx, row in enumerate(rows):
        groups[int(row[key])].append(idx)
    out: dict[str, dict[str, float]] = {}
    for group_id, indices in sorted(groups.items()):
        ix = torch.tensor(indices, device=pred.device, dtype=torch.long)
        out[str(group_id)] = cosine_stats(pred.index_select(0, ix), target.index_select(0, ix))
    return out


def attn_batch(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float) -> torch.Tensor:
    logits = (q[None, :] @ k.T).squeeze(0) * scale
    weights = torch.softmax(logits.float(), dim=0)
    return v.T @ weights


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace-dir", required=True)
    ap.add_argument("--model", default=r"E:\HeadWiseKV\models\Qwen3.6-27B-Q4_K_M.gguf")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ctx", type=int, default=16384)
    ap.add_argument("--window", type=int, default=8192)
    ap.add_argument("--layer", type=int, default=3)
    ap.add_argument("--n-q-heads", type=int, default=24)
    ap.add_argument("--n-kv-heads", type=int, default=4)
    ap.add_argument("--head-dim", type=int, default=256)
    ap.add_argument("--samples-per-qhead", type=int, default=128)
    ap.add_argument("--seed", type=int, default=20260612)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--reinject-source", choices=["l_out", "post_ffn", "ffn_inp", "attn_residual", "attn_norm"], default="l_out")
    ap.add_argument(
        "--candidate-mode",
        choices=["prefix_current", "strict_swa_replace", "swa_plus_old_synth", "swa_plus_all_synth", "swa_plus_true_topk_old"],
        default="prefix_current",
    )
    ap.add_argument("--topk-old", type=int, default=128)
    ap.add_argument("--topk-score", choices=["global_mean_q"], default="global_mean_q")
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
    k_normed_np = load_heads(select_segments(events, "Kcur_normed", args.head_dim, args.n_kv_heads, args.layer), args.ctx, args.n_kv_heads, args.head_dim)
    attn_norm_np = load_2d(select_segments(events, "attn_norm", 5120, 512, args.layer), args.ctx, 5120)
    if args.reinject_source == "attn_norm":
        source_np = attn_norm_np
    else:
        source_np = load_2d(select_segments(events, args.reinject_source, 5120, 512, args.layer), args.ctx, 5120)

    reader = GGUFReader(args.model)
    eps = float(field_scalar(reader, "qwen35.attention.layer_norm_rms_epsilon", 1e-6))
    rope_base = float(field_scalar(reader, "qwen35.rope.freq_base", 10000000.0))
    n_rot = int(field_scalar(reader, "qwen35.rope.dimension_count", 64))
    w_attn_norm = tensor_by_name(reader, f"blk.{args.layer}.attn_norm.weight").data.astype(np.float32)
    w_k_norm = tensor_by_name(reader, f"blk.{args.layer}.attn_k_norm.weight").data.astype(np.float32)
    w_k = dequantize(tensor_by_name(reader, f"blk.{args.layer}.attn_k.weight").data, tensor_by_name(reader, f"blk.{args.layer}.attn_k.weight").tensor_type)
    w_v = dequantize(tensor_by_name(reader, f"blk.{args.layer}.attn_v.weight").data, tensor_by_name(reader, f"blk.{args.layer}.attn_v.weight").tensor_type)

    # Validate projection orientation on the dumped true layer input.
    x_probe = torch.from_numpy(attn_norm_np[:1024]).to(device=device)
    wk_t = torch.from_numpy(w_k).to(device=device)
    wv_t = torch.from_numpy(w_v).to(device=device)
    k_raw_probe = (x_probe @ wk_t.T).reshape(1024, args.n_kv_heads, args.head_dim)
    v_probe = (x_probe @ wv_t.T).reshape(1024, args.n_kv_heads, args.head_dim)
    k_norm_w_t = torch.from_numpy(w_k_norm).to(device=device)
    k_norm_probe = rms_norm_torch(k_raw_probe, k_norm_w_t, eps)
    pos_probe = torch.arange(1024, device=device)
    k_rope_neox = rope_neox(k_norm_probe, pos_probe, n_rot, rope_base)
    k_rope_int = rope_interleaved(k_norm_probe, pos_probe, n_rot, rope_base)
    k_ref = torch.from_numpy(k_np[:1024]).to(device=device)
    v_ref = torch.from_numpy(v_np[:1024]).to(device=device)
    k_norm_ref = torch.from_numpy(k_normed_np[:1024]).to(device=device)
    rope_neox_cos = float(F.cosine_similarity(k_rope_neox.reshape(1024, -1), k_ref.reshape(1024, -1), dim=-1).mean().item())
    rope_int_cos = float(F.cosine_similarity(k_rope_int.reshape(1024, -1), k_ref.reshape(1024, -1), dim=-1).mean().item())
    rope_mode = "neox" if rope_neox_cos >= rope_int_cos else "interleaved"
    validation = {
        "v_projection_cos_mean_1024": float(F.cosine_similarity(v_probe.reshape(1024, -1), v_ref.reshape(1024, -1), dim=-1).mean().item()),
        "k_norm_projection_cos_mean_1024": float(F.cosine_similarity(k_norm_probe.reshape(1024, -1), k_norm_ref.reshape(1024, -1), dim=-1).mean().item()),
        "k_rope_neox_cos_mean_1024": rope_neox_cos,
        "k_rope_interleaved_cos_mean_1024": rope_int_cos,
        "selected_rope_mode": rope_mode,
    }

    w = args.window
    if args.ctx < 2 * w:
        raise RuntimeError("--ctx must be at least 2*--window")

    if args.reinject_source == "attn_norm":
        x_syn_np = source_np[:w].astype(np.float32, copy=False)
    else:
        x_syn_np = rms_norm_np(source_np[:w], w_attn_norm, eps)
    x_syn = torch.from_numpy(x_syn_np).to(device=device)
    k_syn_raw = (x_syn @ wk_t.T).reshape(w, args.n_kv_heads, args.head_dim)
    v_syn = (x_syn @ wv_t.T).reshape(w, args.n_kv_heads, args.head_dim)
    k_syn_norm = rms_norm_torch(k_syn_raw, k_norm_w_t, eps)
    pos_syn = torch.arange(w, device=device)
    k_syn = rope_neox(k_syn_norm, pos_syn, n_rot, rope_base) if rope_mode == "neox" else rope_interleaved(k_syn_norm, pos_syn, n_rot, rope_base)

    q = torch.from_numpy(q_np).to(device=device)
    k = torch.from_numpy(k_np).to(device=device)
    v = torch.from_numpy(v_np).to(device=device)
    scale = 1.0 / math.sqrt(args.head_dim)
    n_rep = args.n_q_heads // args.n_kv_heads
    topk_old_indices: list[torch.Tensor] = []
    if args.candidate_mode == "swa_plus_true_topk_old":
        for kvh in range(args.n_kv_heads):
            q_group = q[w : 2 * w, kvh * n_rep : (kvh + 1) * n_rep].reshape(-1, args.head_dim)
            q_mean = q_group.mean(dim=0)
            scores = k[:w, kvh] @ q_mean
            topk = min(max(args.topk_old, 0), w)
            idx = torch.topk(scores, k=topk, largest=True, sorted=False).indices
            topk_old_indices.append(torch.sort(idx).values)
    rng = np.random.default_rng(args.seed)
    eval_positions = np.arange(w, 2 * w, dtype=np.int64)
    take = min(args.samples_per_qhead, eval_positions.size)

    full_outs = []
    chunk_local_outs = []
    sliding_swa_outs = []
    reinject_outs = []
    rows = []
    with torch.no_grad():
        for qh in range(args.n_q_heads):
            kvh = qh // n_rep
            positions = np.sort(rng.choice(eval_positions, size=take, replace=False))
            for t in positions:
                ti = int(t)
                q_t = q[ti, qh]
                full = attn_batch(q_t, k[: ti + 1, kvh], v[: ti + 1, kvh], scale)
                chunk_local = attn_batch(q_t, k[w : ti + 1, kvh], v[w : ti + 1, kvh], scale)
                swa_start = max(0, ti - w + 1)
                sliding = attn_batch(q_t, k[swa_start : ti + 1, kvh], v[swa_start : ti + 1, kvh], scale)
                if args.candidate_mode == "prefix_current":
                    k_cat = torch.cat([k_syn[:, kvh], k[w : ti + 1, kvh]], dim=0)
                    v_cat = torch.cat([v_syn[:, kvh], v[w : ti + 1, kvh]], dim=0)
                elif args.candidate_mode == "strict_swa_replace":
                    # Same token span as sliding-SWA, but replace the previous-chunk part with synthetic KV.
                    parts_k = []
                    parts_v = []
                    if swa_start < w:
                        parts_k.append(k_syn[swa_start:w, kvh])
                        parts_v.append(v_syn[swa_start:w, kvh])
                    if ti + 1 > w:
                        parts_k.append(k[w : ti + 1, kvh])
                        parts_v.append(v[w : ti + 1, kvh])
                    k_cat = torch.cat(parts_k, dim=0)
                    v_cat = torch.cat(parts_v, dim=0)
                elif args.candidate_mode == "swa_plus_old_synth":
                    # Preserve true sliding-SWA and add synthetic KV only for positions outside the SWA window.
                    parts_k = []
                    parts_v = []
                    if swa_start > 0:
                        parts_k.append(k_syn[:swa_start, kvh])
                        parts_v.append(v_syn[:swa_start, kvh])
                    parts_k.append(k[swa_start : ti + 1, kvh])
                    parts_v.append(v[swa_start : ti + 1, kvh])
                    k_cat = torch.cat(parts_k, dim=0)
                    v_cat = torch.cat(parts_v, dim=0)
                elif args.candidate_mode == "swa_plus_true_topk_old":
                    # Preserve true sliding-SWA and add selected true KV only before the SWA start.
                    idx = topk_old_indices[kvh]
                    idx = idx[idx < swa_start]
                    parts_k = []
                    parts_v = []
                    if idx.numel() > 0:
                        parts_k.append(k.index_select(0, idx)[:, kvh])
                        parts_v.append(v.index_select(0, idx)[:, kvh])
                    parts_k.append(k[swa_start : ti + 1, kvh])
                    parts_v.append(v[swa_start : ti + 1, kvh])
                    k_cat = torch.cat(parts_k, dim=0)
                    v_cat = torch.cat(parts_v, dim=0)
                else:
                    # Literal two-window concatenation: synthetic previous chunk plus true sliding-SWA.
                    k_cat = torch.cat([k_syn[:, kvh], k[swa_start : ti + 1, kvh]], dim=0)
                    v_cat = torch.cat([v_syn[:, kvh], v[swa_start : ti + 1, kvh]], dim=0)
                reinject = attn_batch(q_t, k_cat, v_cat, scale)
                full_outs.append(full)
                chunk_local_outs.append(chunk_local)
                sliding_swa_outs.append(sliding)
                reinject_outs.append(reinject)
                rows.append({"q_head": qh, "kv_head": kvh, "pos": ti})

    full_t = torch.stack(full_outs)
    chunk_local_t = torch.stack(chunk_local_outs)
    sliding_swa_t = torch.stack(sliding_swa_outs)
    reinject_t = torch.stack(reinject_outs)
    result = {
        "scope": {
            "question": f"Layer-3 static reinjection from {args.reinject_source}: project previous chunk source through the same layer K/V projections and use it as a synthetic previous-window KV block.",
            "graph": "target=full attention over true K/V[0:t]; chunk_local=true K/V[W:t]; sliding_swa=true K/V[t-W+1:t]. candidate_mode=prefix_current uses synthetic[0:W]+true[W:t]; strict_swa_replace uses synthetic for the previous-chunk slice inside the SWA span plus true current suffix; swa_plus_old_synth preserves true SWA and adds synthetic KV only before the SWA start; swa_plus_true_topk_old preserves true SWA and adds top-k selected true old KV before the SWA start; swa_plus_all_synth concatenates synthetic[0:W]+true sliding-SWA and may duplicate positions.",
            "reinject_source": args.reinject_source,
            "candidate_mode": args.candidate_mode,
            "topk_old": args.topk_old,
            "topk_score": args.topk_score if args.candidate_mode == "swa_plus_true_topk_old" else None,
            "trace_dir": str(trace_dir),
            "model": str(Path(args.model)),
            "layer": args.layer,
            "ctx": args.ctx,
            "window": w,
            "samples_per_qhead": args.samples_per_qhead,
            "seed": args.seed,
            "device": str(device),
            "eps": eps,
            "rope_base": rope_base,
            "n_rot": n_rot,
        },
        "validation": validation,
        "metrics": {
            "chunk_local_vs_full": cosine_stats(chunk_local_t, full_t),
            "sliding_swa_vs_full": cosine_stats(sliding_swa_t, full_t),
            f"{args.reinject_source}_{args.candidate_mode}_vs_full": cosine_stats(reinject_t, full_t),
        },
        "metrics_by_kv_head": {
            "chunk_local_vs_full": grouped_cosine_stats(chunk_local_t, full_t, rows, "kv_head"),
            "sliding_swa_vs_full": grouped_cosine_stats(sliding_swa_t, full_t, rows, "kv_head"),
            f"{args.reinject_source}_{args.candidate_mode}_vs_full": grouped_cosine_stats(reinject_t, full_t, rows, "kv_head"),
        },
        "elapsed_sec": time.time() - t0,
        "rows": rows,
    }
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({"out": str(out_path), "validation": validation, "metrics": result["metrics"], "elapsed_sec": result["elapsed_sec"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
