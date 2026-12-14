#!/usr/bin/env python3
"""Sequential, prefix-conditioned head-wise KV calibration for Qwen3.5-9B Q4_K_M.

Runtime is used ONLY to dump data. Per layer under calibration:

  1. build a plain deploy env:
       - current layer:           full history at every KV head
       - layers below (decided):  their chosen deployment windows
       - layers above (later):    8192                   (irrelevant to this layer)
  2. run llama-gdn-trace once, dumping full Kcur/Vcur/Qcur/attn_pregate for the
     current layer. Because the current layer runs at full ctx, its attn_pregate
     is the all-full reference.
  3. offline: for each KV head, slice K/V by each candidate window and recompute
     attention at the sampled query positions; compare to the all-full reference.
  4. pick the smallest window meeting the fidelity floor for each head, freeze
     those choices, and move to the next layer.

No calib branch, no headwise cache routing, no weights, no sampling in C++.
K/V/Q/O are dumped in full; Q and O are subsampled offline.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import shlex
import subprocess
from decimal import Decimal
from pathlib import Path

import numpy as np

MODEL_FAMILY = "Qwen3.5"
MODEL_NAME = "Qwen3.5-9B"
MODEL_VARIANT = "Qwen3.5-9B-Q4_K_M"
QUANTIZATION = "Q4_K_M"
FULL_LAYERS = (3, 7, 11, 15, 19, 23, 27, 31)
N_KV_HEADS = 4
SWA_CANDIDATES = [8192, 16384, 32768]  # 0 denotes full in deployment output

# Qwen3.5-9B: n_q_heads = 16, n_kv_heads = 4 -> n_rep = 4, head_dim = 256.
N_Q_HEADS = 16
HEAD_DIM = 256
COS_EPS = 1e-12
CALIBRATOR_SCHEMA = "qwen35-9b-q4km-seqcalib-v1"
DEFAULT_OUT_ROOT = Path(__file__).resolve().parents[1] / "runs/qwen35_9b_q4km_seqcalib"
ENV_FILENAME_PREFIX = "qwen35_9b_q4_k_m_seqcalib"
TAU_DECIMAL_PLACES = 3


def model_metadata() -> dict:
    """Return the explicit model shape recorded in every calibration state."""
    return {
        "model_family": MODEL_FAMILY,
        "model_name": MODEL_NAME,
        "model_variant": MODEL_VARIANT,
        "quantization": QUANTIZATION,
        "full_attention_layers": list(FULL_LAYERS),
        "n_full_attention_layers": len(FULL_LAYERS),
        "n_kv_heads": N_KV_HEADS,
        "n_q_heads": N_Q_HEADS,
        "head_dim": HEAD_DIM,
        "calibrator_schema": CALIBRATOR_SCHEMA,
    }


def tau_tag(tau: float) -> str:
    """Encode a three-decimal tau deterministically (for example, 0.995 -> t0995)."""
    value = Decimal(str(tau))
    if not value.is_finite() or not Decimal("0") < value <= Decimal("1"):
        raise ValueError("tau must be finite and in (0, 1]")
    scale = Decimal(10) ** TAU_DECIMAL_PLACES
    scaled = value * scale
    if scaled != scaled.to_integral_value():
        raise ValueError(f"tau must have at most {TAU_DECIMAL_PLACES} decimal places")
    return f"t{int(scaled):0{TAU_DECIMAL_PLACES + 1}d}"


def resolve_out_dir(*, out_dir: str | Path = "", out_root: str | Path = "", tau: float) -> Path:
    """Resolve one run directory; root-based runs are isolated by tau."""
    if out_dir and out_root:
        raise ValueError("use only one of --out-dir and --out-root")
    if out_dir:
        return Path(out_dir)
    root = Path(out_root or DEFAULT_OUT_ROOT)
    return root / tau_tag(tau)


def output_env_filename(tau: float) -> str:
    return f"{ENV_FILENAME_PREFIX}_{tau_tag(tau)}.env"


def file_identity(path: str, explicit_id: str = "") -> str:
    if explicit_id:
        return explicit_id
    resolved = Path(path).resolve()
    stat = resolved.stat()
    return f"path={resolved}|size={stat.st_size}|mtime_ns={stat.st_mtime_ns}"


def file_sha256(path: str) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_windows_by_layer_env(chosen: dict[int, list[int]], *, calib_layer: int) -> str:
    parts = []
    for layer in FULL_LAYERS:
        if layer == calib_layer:
            wins = [0] * N_KV_HEADS
        elif layer in chosen:
            wins = chosen[layer]
        elif layer < calib_layer:
            wins = [0] * N_KV_HEADS
        else:
            wins = [8192] * N_KV_HEADS
        parts.append(f"{layer}:" + ",".join(str(w) for w in wins))
    return ";".join(parts)


def run_block_trace(
    *,
    gdn_binary,
    model,
    text_file,
    ctx,
    layer,
    chosen,
    out_dir,
    ngl,
    batch,
    ubatch,
    cache_type_k,
    cache_type_v,
) -> Path:
    trace_dir = out_dir / f"block_layer{layer}"
    if trace_dir.exists():
        for p in trace_dir.glob("*"):
            p.unlink()
    trace_dir.mkdir(parents=True, exist_ok=True)
    # delete OTHER layers' dump dirs to bound disk usage. Each layer dumps ~8 GB
    # of f32 tensors; without this they accumulate across 8 layers and
    # fill the disk. Previous layers are already fully captured in chosen.json /
    # block_results.json, so their raw dumps are no longer needed.
    for d in out_dir.glob("block_layer*"):
        if d != trace_dir and d.is_dir():
            for p in d.glob("*"):
                p.unlink()
            d.rmdir()

    env = {
        **os.environ,
        "QWEN35_GDN_TRACE_DIR": str(trace_dir),
        "QWEN35_GDN_TRACE_LAYERS": str(layer),
        "QWEN35_GDN_TRACE_NAMES": "Qcur,Kcur,Vcur,attn_pregate_full",
        "QWEN35_PER_KV_WINDOWS_BY_LAYER": build_windows_by_layer_env(chosen, calib_layer=layer),
    }
    for k in (
        "QWEN35_CALIB_KV_WINDOWS",
        "QWEN35_CALIB_KV_LAYERS",
        "QWEN35_PER_KV_WINDOWS",
        "QWEN35_PER_KV_HEADWISE",
        "QWEN35_GDN_TRACE_SAMPLE_SPEC",
    ):
        env.pop(k, None)

    cmd = [
        str(gdn_binary),
        "-m",
        str(model),
        "-f",
        str(text_file),
        "-c",
        str(ctx),
        "-b",
        str(batch),
        "--chunks",
        "1",
        "-ub",
        str(ubatch),
        "-ngl",
        str(ngl),
        "-fa",
        "on",
        "-ctk",
        cache_type_k,
        "-ctv",
        cache_type_v,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env)
    (trace_dir / "run.log").write_text((proc.stdout or "") + (proc.stderr or ""), encoding="utf-8")
    combined = (proc.stdout or "") + (proc.stderr or "")
    if proc.returncode != 0 or "chunk=0 done" not in combined:
        raise RuntimeError(
            f"gdn-trace failed for layer {layer} (exit {proc.returncode}):\n{combined[-1500:]}"
        )
    return trace_dir


def parse_trace_meta(trace_dir: Path) -> list[dict]:
    events = []
    for line in (trace_dir / "trace_meta.jsonl").read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            events.append(json.loads(line))
    return events


def load_full_tensor(meta: list[dict], layer: int, name: str) -> np.ndarray:
    """Load a fully-dumped tensor across all batches -> [ctx, dim_flat].

    All (chunk,layer,name) events append to ONE file in cb order; each event is
    one ubatch slice. A name may be cb()'d multiple times per ubatch (e.g. Kcur
    as raw projection then as post-reshape). Both carry the same values, so we
    just read every event in order and concatenate -- the duplicates are
    harmless because they repeat the same ubatch's data... EXCEPT they would
    double the rows. So we dedupe by keeping, per ubatch position, one event.

    In practice: pick events by a stable signature. For Qcur the canonical
    shape is [head_dim, n_q_heads, n_tok, 1]; for Kcur/Vcur post-reshape it is
    [head_dim, n_kv_heads, n_tok, 1]; for attn_pregate_full [dim, n_tok, 1, 1].
    We keep the LAST distinct (ne) shape seen and read all events of that shape
    in file order.
    """
    matches = [
        e
        for e in meta
        if e.get("event") == "tensor" and int(e.get("layer", -1)) == layer and e.get("name") == name
    ]
    if not matches:
        raise RuntimeError(f"no dump for layer {layer} name {name}")

    # group by ne signature. Kcur/Vcur are cb()'d twice per ubatch: once as the
    # raw projection [dim, n_tok, 1, 1] and once post-reshape+norm+RoPE
    # [head_dim, n_kv_heads, n_tok, 1]. We must use the post-RoPE reshape form,
    # so prefer the shape with more dimensions active (ne[1] > 1 and ne[2] > 1).
    from collections import Counter

    shape_counts = Counter(tuple(e["ne"]) for e in matches)
    # prefer a 3D-active shape (post-reshape) if present, else the most common
    reshaped = [s for s in shape_counts if len(s) == 4 and s[3] == 1 and s[2] > 1 and s[1] > 1]
    target_ne = reshaped[0] if reshaped else shape_counts.most_common(1)[0][0]

    # all events of this name append to ONE file in cb order. Some names are
    # cb'd with multiple shapes per ubatch (e.g. Kcur raw-projection then
    # post-reshape); both shapes occupy rows in the same file. Walk ALL events
    # in order, accumulating the row offset; read a slice only at events whose
    # ne matches the target shape (the post-transform one we want).
    def _ne_dim_tok(ne):
        ne = list(ne)
        if len(ne) == 4 and ne[3] == 1 and ne[2] > 1 and ne[1] > 1:
            return ne[0] * ne[1], ne[2]
        if len(ne) == 4 and ne[3] == 1 and ne[2] == 1:
            return ne[0], ne[1]
        return ne[0], int(np.prod(ne[1:]))

    rows = []
    row_off = 0  # rows accumulated in the shared file
    for e in matches:
        d, nt = _ne_dim_tok(e["ne"])
        if tuple(e["ne"]) == target_ne:
            arr = np.fromfile(
                e["file"], dtype=np.float32, offset=row_off * d * 4, count=d * nt
            ).reshape(nt, d)
            rows.append(arr)
        row_off += nt
    return np.concatenate(rows, axis=0)


def softmax(x: np.ndarray) -> np.ndarray:
    x = x - x.max(axis=-1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=-1, keepdims=True)


def attn_one_pos(q_row: np.ndarray, k: np.ndarray, v: np.ndarray, scale: float) -> np.ndarray:
    """Causal attention at position t (q_row is the query for that single pos).
    k,v are [t+1, dim] (all keys/values up to and including t)."""
    logits = k @ q_row * scale
    w = softmax(logits)
    return w @ v


def cosine_eval(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Paper-aligned cosine with an explicit near-zero convention."""
    dot = np.sum(u * v, axis=-1)
    norm_u = np.linalg.norm(u, axis=-1)
    norm_v = np.linalg.norm(v, axis=-1)
    zero_u = norm_u <= COS_EPS
    zero_v = norm_v <= COS_EPS
    both_zero = zero_u & zero_v
    exactly_one_zero = zero_u ^ zero_v
    out = np.empty_like(dot, dtype=np.float64)
    out[both_zero] = 1.0
    out[exactly_one_zero] = 0.0
    nonzero = ~(zero_u | zero_v)
    out[nonzero] = dot[nonzero] / (norm_u[nonzero] * norm_v[nonzero])
    return out


def select_windows_for_layer(
    q_full: np.ndarray,
    k_full: np.ndarray,
    v_full: np.ndarray,
    pregate_full: np.ndarray,
    positions: list[int],
    tau: float,
    min_reference_cos: float = 0.99,
) -> dict:
    """q_full: [ctx, n_q_heads, head_dim]; k_full/v_full: [ctx, n_kv_heads, head_dim];
    pregate_full: [ctx, n_q_heads, head_dim] (the all-full reference output).
    For each kv head, try each candidate window at the sampled positions.

    Selection policy (per head, via a quality floor): enumerate candidates in
    increasing storage cost and pick the first whose mean cosine reaches
    ``tau``. This does not assume that cosine is mathematically
    monotone in window length. If no finite candidate is feasible, keep full
    history (0).
    """
    scale = 1.0 / np.sqrt(HEAD_DIM)
    n_rep = N_Q_HEADS // N_KV_HEADS

    # reference per query head at sampled positions: full attention output
    ref = pregate_full[positions]  # [n_pos, n_q_heads, head_dim]

    # Validate tensor loading, head mapping, and attention scale by reconstructing
    # a small full-window subset before any candidate decision is accepted.
    n_check = min(2, len(positions))
    k0 = np.ascontiguousarray(k_full[:, 0, :])
    v0 = np.ascontiguousarray(v_full[:, 0, :])
    check = np.empty((n_check, n_rep, HEAD_DIM), dtype=np.float32)
    for i, t in enumerate(positions[:n_check]):
        for qh in range(n_rep):
            check[i, qh] = attn_one_pos(q_full[t, qh], k0[: t + 1], v0[: t + 1], scale)
    check_ref = ref[:n_check, :n_rep, :]
    check_cos = float(np.mean(cosine_eval(check, check_ref)))
    print(f"  [full-reference self-check cosine = {check_cos:.5f}]", flush=True)
    if check_cos < min_reference_cos:
        raise RuntimeError(
            f"full-reference reconstruction failed: {check_cos:.6f} < {min_reference_cos:.6f}"
        )

    chosen_windows: list[int] = []
    per_head: dict[str, dict] = {}
    for kvh in range(N_KV_HEADS):
        # ascontiguousarray: k_full[:, kvh, :] is a strided (non-contiguous) view;
        # without this copy, every downstream windowed slice + matmul triggers an
        # implicit copy, making the offline sweep ~10x slower (minutes/layer).
        k_h = np.ascontiguousarray(k_full[:, kvh, :])  # [ctx, head_dim]
        v_h = np.ascontiguousarray(v_full[:, kvh, :])  # [ctx, head_dim]
        q_heads = list(range(kvh * n_rep, (kvh + 1) * n_rep))

        # all-full reference for this kv group at sampled positions
        ref_group = ref[:, q_heads, :]  # [n_pos, n_rep, head_dim]

        cand_stats: dict[str, dict] = {}
        for w in SWA_CANDIDATES:
            outs = np.empty_like(ref_group)
            for i, t in enumerate(positions):
                start = max(0, t - w + 1)
                k_win = k_h[start : t + 1]
                v_win = v_h[start : t + 1]
                for j, qh in enumerate(q_heads):
                    outs[i, j] = attn_one_pos(q_full[t, qh], k_win, v_win, scale)
            cos = cosine_eval(outs, ref_group)
            mean_cos = float(np.mean(cos))
            cand_stats[str(w)] = {
                "mean_cos": mean_cos,
                "meets_threshold": bool(mean_cos >= tau),
                "p10_cos": float(np.quantile(cos, 0.10)),
                "p50_cos": float(np.quantile(cos, 0.50)),
                "p90_cos": float(np.quantile(cos, 0.90)),
                "min_cos": float(np.min(cos)),
            }
        # Threshold policy: smallest window whose mean cosine reaches tau.
        best_w = 0
        for w in sorted(SWA_CANDIDATES):
            if cand_stats[str(w)]["mean_cos"] >= tau:
                best_w = w
                break
        chosen_windows.append(best_w)
        per_head[str(kvh)] = {"chosen_window": best_w, "candidates": cand_stats}
    return {
        "chosen_windows": chosen_windows,
        "per_head": per_head,
        "positions": positions,
        "n_positions": len(positions),
        "policy": "smallest_window_mean_cos_ge_threshold_else_full",
        "tau": tau,
    }


def compute_retention(chosen: dict[int, list[int]], ctx_ref: int) -> float:
    """Compute deployed KV cells divided by an all-full reference."""
    if ctx_ref <= 0:
        raise ValueError("ctx_ref must be positive")
    for layer, windows in chosen.items():
        if layer not in FULL_LAYERS:
            raise ValueError(f"layer {layer} is not a Qwen3.5-9B full-attention layer")
        if len(windows) != N_KV_HEADS:
            raise ValueError(f"layer {layer} must define {N_KV_HEADS} KV-head windows")
        if any(window < 0 for window in windows):
            raise ValueError(f"layer {layer} has a negative KV window")
    total_cells = sum(
        (ctx_ref if window == 0 else min(window, ctx_ref))
        for windows in chosen.values()
        for window in windows
    )
    total_full = ctx_ref * N_KV_HEADS * len(chosen)
    return total_cells / total_full if total_full else 0.0


def render_env_file(chosen: dict[int, list[int]], ctx_ref: int, tau: float) -> str:
    by_layer = ";".join(
        f"{layer}:" + ",".join(str(w) for w in chosen[layer]) for layer in sorted(chosen)
    )
    retention = compute_retention(chosen, ctx_ref)
    return (
        f"# {MODEL_VARIANT} sequential prefix-conditioned head-wise KV allocation\n"
        f"# calibrator_schema = {CALIBRATOR_SCHEMA}\n"
        f"# full_attention_layers = {','.join(str(layer) for layer in FULL_LAYERS)}\n"
        f"# calibration ctx = {ctx_ref}\n"
        f"# selection = smallest window with mean_cos >= tau={tau} (else full)\n"
        f"QWEN35_PER_KV_HEADWISE=1\n"
        f"QWEN35_PER_KV_WINDOWS_BY_LAYER={shlex.quote(by_layer)}\n"
        f"# actual_retention = {retention:.8f}\n"
    )


def gen_positions(ctx: int, n_positions: int, eval_start: int, seed: int) -> list[int]:
    if ctx <= 0 or n_positions <= 0:
        raise ValueError("ctx and n_positions must be positive")
    if not 0 <= eval_start < ctx:
        raise ValueError(
            f"eval_start must satisfy 0 <= eval_start < ctx, got {eval_start} >= {ctx}"
        )
    rng = random.Random(seed)
    cand = list(range(eval_start, ctx))
    return sorted(cand) if len(cand) <= n_positions else sorted(rng.sample(cand, n_positions))


def reshape_dump(arr: np.ndarray, n_heads: int) -> np.ndarray:
    """[ctx, n_heads*head_dim] -> [ctx, n_heads, head_dim]."""
    return arr.reshape(arr.shape[0], n_heads, HEAD_DIM)


def main() -> None:
    ap = argparse.ArgumentParser(
        description=f"Sequential head-wise KV calibration for {MODEL_VARIANT}"
    )
    ap.add_argument("--model", required=True)
    ap.add_argument(
        "--model-id",
        default="",
        help="stable model hash or release id; defaults to path/size/mtime identity",
    )
    ap.add_argument(
        "--text", required=True, help="non-repeated calibration text long enough for --ctx"
    )
    ap.add_argument("--gdn-binary", required=True)
    output_group = ap.add_mutually_exclusive_group()
    output_group.add_argument(
        "--out-dir",
        default="",
        help="explicit directory for this single run (caller is responsible for isolation)",
    )
    output_group.add_argument(
        "--out-root",
        default="",
        help=f"campaign root; the run is placed under <root>/{tau_tag(0.990)} "
        f"(default root: {DEFAULT_OUT_ROOT})",
    )
    ap.add_argument("--ctx", type=int, default=131072)
    ap.add_argument("--batch", type=int, default=8192)
    ap.add_argument("--ubatch", type=int, default=512)
    ap.add_argument("--ngl", type=int, default=999)
    ap.add_argument("--cache-type-k", default="f16")
    ap.add_argument("--cache-type-v", default="f16")
    ap.add_argument("--n-positions", type=int, default=256)
    ap.add_argument("--eval-start", type=int, default=98304)
    ap.add_argument(
        "--tau",
        "--cos-threshold",
        dest="tau",
        type=float,
        default=0.99,
        help="local fidelity floor: pick the smallest window with mean_cos >= tau",
    )
    ap.add_argument(
        "--min-reference-cos",
        type=float,
        default=0.99,
        help="abort if offline full-window reconstruction falls below this cosine",
    )
    ap.add_argument("--layers", default=",".join(str(layer) for layer in FULL_LAYERS))
    ap.add_argument("--seed", type=int, default=20260708)
    ap.add_argument("--resume-from", default="")
    args = ap.parse_args()

    layers = [int(x) for x in args.layers.split(",") if x.strip()]
    if not layers or layers != sorted(set(layers)):
        raise ValueError("--layers must contain unique layer ids in forward order")
    unknown_layers = sorted(set(layers) - set(FULL_LAYERS))
    if unknown_layers:
        raise ValueError(
            f"--layers contains non-full-attention Qwen3.5-9B layers: {unknown_layers}"
        )
    if not 0.0 < args.tau <= 1.0:
        raise ValueError("--tau must be in (0, 1]")
    if not 0.0 < args.min_reference_cos <= 1.0:
        raise ValueError("--min-reference-cos must be in (0, 1]")
    if args.batch <= 0 or args.ubatch <= 0 or args.ubatch > args.batch:
        raise ValueError("--batch/--ubatch must satisfy 0 < ubatch <= batch")
    out_dir = resolve_out_dir(out_dir=args.out_dir, out_root=args.out_root, tau=args.tau)
    out_dir.mkdir(parents=True, exist_ok=True)
    positions = gen_positions(args.ctx, args.n_positions, args.eval_start, args.seed)
    model_id = file_identity(args.model, args.model_id)
    calibration_text_sha256 = file_sha256(args.text)
    trace_binary_id = file_identity(args.gdn_binary)

    chosen: dict[int, list[int]] = {}
    if args.resume_from:
        prev = json.loads(Path(args.resume_from).read_text(encoding="utf-8"))
        chosen = {int(k): list(v) for k, v in prev["chosen"].items()}
        print(f"resumed with {len(chosen)} layers chosen")

    block_results = []
    for k, layer in enumerate(layers):
        print(
            f"\n=== block {k}/{len(layers)}: layer {layer} (chosen: {sorted(chosen)}) ===",
            flush=True,
        )
        trace_dir = run_block_trace(
            gdn_binary=args.gdn_binary,
            model=args.model,
            text_file=args.text,
            ctx=args.ctx,
            layer=layer,
            chosen=chosen,
            out_dir=out_dir,
            ngl=args.ngl,
            batch=args.batch,
            ubatch=args.ubatch,
            cache_type_k=args.cache_type_k,
            cache_type_v=args.cache_type_v,
        )

        meta = parse_trace_meta(trace_dir)
        q_full = reshape_dump(load_full_tensor(meta, layer, "Qcur"), N_Q_HEADS)
        k_full = reshape_dump(load_full_tensor(meta, layer, "Kcur"), N_KV_HEADS)
        v_full = reshape_dump(load_full_tensor(meta, layer, "Vcur"), N_KV_HEADS)
        pregate_full = reshape_dump(load_full_tensor(meta, layer, "attn_pregate_full"), N_Q_HEADS)

        sel = select_windows_for_layer(
            q_full, k_full, v_full, pregate_full, positions, args.tau, args.min_reference_cos
        )
        chosen[layer] = sel["chosen_windows"]

        state = {
            "chosen": {str(lv): chosen[lv] for lv in sorted(chosen)},
            "positions": positions,
            "ctx": args.ctx,
            "batch": args.batch,
            "ubatch": args.ubatch,
            "complete": all(lv in chosen for lv in layers),
            "requested_layers": layers,
            **model_metadata(),
            "model_id": model_id,
            "calibration_text_sha256": calibration_text_sha256,
            "trace_binary_id": trace_binary_id,
            "policy": "smallest_window_mean_cos_ge_threshold_else_full",
            "tau": args.tau,
            "candidate_windows": SWA_CANDIDATES,
            "seed": args.seed,
            "eval_start": args.eval_start,
            "cache_type_k": args.cache_type_k,
            "cache_type_v": args.cache_type_v,
            "min_reference_cos": args.min_reference_cos,
            "output_env_filename": output_env_filename(args.tau),
        }
        (out_dir / "chosen.json").write_text(json.dumps(state, indent=2), encoding="utf-8")
        block_results.append({"layer": layer, **sel})
        (out_dir / "block_results.json").write_text(
            json.dumps(block_results, indent=2), encoding="utf-8"
        )
        print(f"layer {layer}: chosen = {sel['chosen_windows']}", flush=True)

        del q_full, k_full, v_full, pregate_full

    env_path = out_dir / output_env_filename(args.tau)
    env_path.write_text(render_env_file(chosen, args.ctx, args.tau), encoding="utf-8")
    print(f"\nwrote {env_path}")


if __name__ == "__main__":
    main()
