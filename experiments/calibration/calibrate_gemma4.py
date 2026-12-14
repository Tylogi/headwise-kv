#!/usr/bin/env python3
"""Calibrate the global KV heads of Gemma 4 31B in forward order.

Each trace uses the chosen windows for earlier layers. At the current layer,
compare candidate windows with the full-history pre-gate attention output
using the same sampled queries and post-transform keys and values.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import shlex
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

MODEL_PRESETS = {
    "gemma4-31b": {
        "slug": "gemma4_31b",
        "expert_count": None,
        "expert_used_count": None,
        "expert_feed_forward_length": None,
        "block_count": 60,
        "full_layers": [5, 11, 17, 23, 29, 35, 41, 47, 53, 59],
        "n_q_heads": 32,
        "n_kv_heads": 4,
        "head_dim": 512,
    },
}
DEFAULT_SWA_CANDIDATES = [8192, 16384, 32768]
TRACE_NAMES = "Qcur_pos,Kcur_pos,Vcur_normed,attn_pregate_full"
COS_EPS = 1e-12
CALIBRATOR_SCHEMA = "gemma4-seqcalib-v3"


def file_identity(path, explicit_id=""):
    if explicit_id:
        return explicit_id
    resolved = Path(path).resolve()
    stat = resolved.stat()
    return f"path={resolved}|size={stat.st_size}|mtime_ns={stat.st_mtime_ns}"


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_positive_int_csv(value, option_name):
    parsed = [int(item) for item in value.split(",") if item.strip()]
    if not parsed or any(item <= 0 for item in parsed):
        raise ValueError(f"{option_name} must contain positive integers")
    if parsed != sorted(set(parsed)):
        raise ValueError(f"{option_name} must contain unique values in ascending order")
    return parsed


def write_json_atomic(path, payload):
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_path, path)


def validate_model_metadata(
    metadata_path, preset_name, model_sha256, model_size_bytes, requested_ctx
):
    metadata_path = Path(metadata_path)
    document = json.loads(metadata_path.read_text(encoding="utf-8"))
    if document.get("schema") != "headwisekv-gguf-metadata-v1":
        raise RuntimeError(f"unsupported metadata schema in {metadata_path}")
    artifact = document.get("artifact", {})
    gguf = document.get("gguf", {})
    preset = MODEL_PRESETS[preset_name]
    expected = {
        "artifact.sha256": (artifact.get("sha256"), model_sha256),
        "artifact.size_bytes": (artifact.get("size_bytes"), model_size_bytes),
        "architecture": (gguf.get("architecture"), "gemma4"),
        "quantization_version": (gguf.get("quantization_version"), 2),
        "block_count": (gguf.get("block_count"), preset["block_count"]),
        "attention_head_count": (gguf.get("attention_head_count"), preset["n_q_heads"]),
        "attention_key_length": (gguf.get("attention_key_length"), preset["head_dim"]),
        "attention_value_length": (gguf.get("attention_value_length"), preset["head_dim"]),
        "attention_sliding_window": (gguf.get("attention_sliding_window"), 1024),
        "attention_key_length_swa": (gguf.get("attention_key_length_swa"), 256),
        "attention_value_length_swa": (gguf.get("attention_value_length_swa"), 256),
        "expert_count": (gguf.get("expert_count"), preset["expert_count"]),
        "expert_used_count": (gguf.get("expert_used_count"), preset["expert_used_count"]),
        "expert_feed_forward_length": (
            gguf.get("expert_feed_forward_length"),
            preset["expert_feed_forward_length"],
        ),
    }
    mismatches = [
        f"{name}: got {actual!r}, expected {wanted!r}"
        for name, (actual, wanted) in expected.items()
        if actual != wanted
    ]
    block_count = gguf.get("block_count")
    pattern = gguf.get("attention_sliding_window_pattern")
    kv_by_layer = gguf.get("attention_head_count_kv_by_layer")
    if not isinstance(pattern, list) or len(pattern) != block_count:
        mismatches.append(
            f"sliding pattern length: got "
            f"{None if not isinstance(pattern, list) else len(pattern)}, "
            f"expected {block_count}"
        )
    else:
        if any(type(is_swa) is not bool for is_swa in pattern):
            mismatches.append("sliding pattern must contain only JSON booleans")
        full_layers = [layer for layer, is_swa in enumerate(pattern) if not is_swa]
        if full_layers != preset["full_layers"]:
            mismatches.append(f"full layers: got {full_layers}, expected {preset['full_layers']}")
    if not isinstance(kv_by_layer, list) or len(kv_by_layer) != block_count:
        mismatches.append(
            f"KV-head array length: got "
            f"{None if not isinstance(kv_by_layer, list) else len(kv_by_layer)}, "
            f"expected {block_count}"
        )
    else:
        global_kv = [kv_by_layer[layer] for layer in preset["full_layers"]]
        expected_global_kv = [preset["n_kv_heads"]] * len(preset["full_layers"])
        if global_kv != expected_global_kv:
            mismatches.append(
                f"full-layer KV heads: got {global_kv}, expected {expected_global_kv}"
            )
    if not isinstance(gguf.get("context_length"), int) or gguf["context_length"] < requested_ctx:
        mismatches.append(
            f"context_length: got {gguf.get('context_length')!r}, need >= {requested_ctx}"
        )
    if mismatches:
        raise RuntimeError(
            f"GGUF metadata does not match preset {preset_name}:\n- " + "\n- ".join(mismatches)
        )
    return document, file_sha256(metadata_path)


def build_windows_by_layer_env(chosen, calib_layer, ctx, full_layers, n_kv_heads, future_window):
    parts = []
    for layer in full_layers:
        if layer == calib_layer:
            wins = [ctx] * n_kv_heads
        elif layer in chosen:
            wins = [ctx if w == 0 else w for w in chosen[layer]]
        elif layer < calib_layer:
            wins = [ctx] * n_kv_heads
        else:
            wins = [future_window] * n_kv_heads
        parts.append(f"{layer}:" + ",".join(str(w) for w in wins))
    return ";".join(parts)


def build_trace_env(
    base_env, trace_dir, layer, chosen, ctx, full_layers, n_kv_heads, future_window
):
    env = dict(base_env)
    # Fail closed against a shell that previously sourced another experiment.
    # QWEN35_* can affect the shared ISWA cache even for a Gemma model, while
    # LLAMA_ARG_* and GGML_* may override device placement, cache sizing, or
    # callback synchronization.
    for name in list(env):
        if (
            name.startswith("GEMMA4_")
            or name.startswith("QWEN35_")
            or name.startswith("LLAMA_ARG_")
            or name.startswith("GGML_")
        ):
            env.pop(name)
    env.update(
        {
            "QWEN35_GDN_TRACE_DIR": str(trace_dir),
            "QWEN35_GDN_TRACE_LAYERS": str(layer),
            "QWEN35_GDN_TRACE_NAMES": TRACE_NAMES,
            "GEMMA4_FULL_KV_WINDOWS_BY_LAYER": build_windows_by_layer_env(
                chosen, layer, ctx, full_layers, n_kv_heads, future_window
            ),
        }
    )
    return env


def run_block_trace(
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
    full_layers,
    n_kv_heads,
    future_window,
):
    trace_dir = out_dir / f"block_layer{layer}"
    if trace_dir.exists():
        for p in trace_dir.glob("*"):
            p.unlink()
    trace_dir.mkdir(parents=True, exist_ok=True)
    for d in out_dir.glob("block_layer*"):
        if d != trace_dir and d.is_dir():
            for p in d.glob("*"):
                p.unlink()
            d.rmdir()
    env = build_trace_env(
        os.environ, trace_dir, layer, chosen, ctx, full_layers, n_kv_heads, future_window
    )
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
        "-ub",
        str(ubatch),
        "--chunks",
        "1",
        "--no-warmup",
        "-ngl",
        str(ngl),
        "-fa",
        "on",
        "-sm",
        "none",
        "-mg",
        "0",
        "--fit",
        "off",
        "-lv",
        "3",
        "-ctk",
        cache_type_k,
        "-ctv",
        cache_type_v,
    ]
    write_json_atomic(
        trace_dir / "trace_invocation.json",
        {
            "command": cmd,
            "cuda_visible_devices": env.get("CUDA_VISIBLE_DEVICES", ""),
            "trace_dir": env["QWEN35_GDN_TRACE_DIR"],
            "trace_layers": env["QWEN35_GDN_TRACE_LAYERS"],
            "trace_names": env["QWEN35_GDN_TRACE_NAMES"],
            "gemma4_windows_by_layer": env["GEMMA4_FULL_KV_WINDOWS_BY_LAYER"],
        },
    )
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env)
    (trace_dir / "run.log").write_text((proc.stdout or "") + (proc.stderr or ""), encoding="utf-8")
    combined = (proc.stdout or "") + (proc.stderr or "")
    if proc.returncode != 0 or "chunk=0 done" not in combined:
        raise RuntimeError(
            f"gdn-trace failed layer {layer} (exit {proc.returncode}):\n{combined[-1500:]}"
        )
    return trace_dir


def parse_trace_meta(trace_dir):
    events = []
    for line in (trace_dir / "trace_meta.jsonl").read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            events.append(json.loads(line))
    return events


def load_3d(events, layer, name):
    """Load a post-reshape tensor [head_dim, n_heads, n_tokens] dumped per ubatch.
    ggml column-major ne=[hd, nh, nt]; read flat -> reshape [nt, nh, hd]; concat ubatches."""
    matches = [
        e
        for e in events
        if e.get("event") == "tensor" and int(e.get("layer", -1)) == layer and e.get("name") == name
    ]
    if not matches:
        raise RuntimeError(f"no dump for layer {layer} name {name}")
    hd, nh = int(matches[0]["ne"][0]), int(matches[0]["ne"][1])
    files = {event["file"] for event in matches}
    if len(files) != 1:
        raise RuntimeError(f"{name} events span multiple files: {files}")
    total_tokens = 0
    for e in matches:
        e_ne = e["ne"]
        if len(e_ne) < 4 or int(e_ne[3]) != 1:
            raise RuntimeError(f"unexpected {name} shape {e_ne}")
        d, h, nt = int(e_ne[0]), int(e_ne[1]), int(e_ne[2])
        if d != hd or h != nh or nt <= 0:
            raise RuntimeError(f"inconsistent {name} shape {(d, h, nt)} vs head shape {(hd, nh)}")
        total_tokens += nt
    rows = np.empty((total_tokens, nh, hd), dtype=np.float32)
    token_off = 0
    elem_off = 0
    for e in matches:
        d, h, nt = (int(e["ne"][0]), int(e["ne"][1]), int(e["ne"][2]))
        cnt = d * h * nt
        arr = np.fromfile(e["file"], dtype=np.float32, offset=elem_off * 4, count=cnt)
        if arr.size != cnt:
            raise RuntimeError(
                f"truncated {name} trace at event offset {elem_off}: "
                f"read {arr.size}, expected {cnt}"
            )
        rows[token_off : token_off + nt] = arr.reshape(nt, h, d)
        token_off += nt
        elem_off += cnt
    return rows, hd, nh  # [ctx, nh, hd]


def load_pregate_full(events, layer, n_q_heads, head_dim):
    """Load the concatenated all-full reference as [tokens, n_q_heads*head_dim].

    The runtime may coalesce consecutive KV heads that use the same window,
    then concatenates the resulting groups along dimension 0. Either way, the
    aggregate order is canonical Q-head order. One event is emitted for every
    physical ubatch.
    """
    matches = [
        e
        for e in events
        if e.get("event") == "tensor"
        and int(e.get("layer", -1)) == layer
        and e.get("name") == "attn_pregate_full"
    ]
    if not matches:
        raise RuntimeError(f"no pregate dump for layer {layer}")
    expected_dim = n_q_heads * head_dim
    dims = {int(event["ne"][0]) for event in matches}
    files = {event["file"] for event in matches}
    if dims != {expected_dim} or len(files) != 1:
        raise RuntimeError(f"pregate trace changes dim/file: dims={dims} files={files}")
    for event in matches:
        ne = event.get("ne", [])
        if len(ne) < 4 or int(ne[1]) <= 0 or int(ne[2]) != 1 or int(ne[3]) != 1:
            raise RuntimeError(f"unexpected pregate shape: {ne}")
    total_tokens = sum(int(event["ne"][1]) for event in matches)
    output = np.empty((total_tokens, expected_dim), dtype=np.float32)
    token_off = 0
    elem_off = 0
    for event in matches:
        nt = int(event["ne"][1])
        count = expected_dim * nt
        arr = np.fromfile(event["file"], dtype=np.float32, offset=elem_off * 4, count=count)
        if arr.size != count:
            raise RuntimeError(
                f"truncated pregate trace at event offset {elem_off}: "
                f"read {arr.size}, expected {count}"
            )
        output[token_off : token_off + nt] = arr.reshape(nt, expected_dim)
        elem_off += count
        token_off += nt
    return output  # [ctx, n_q*hd]


def softmax(x):
    x = x - x.max(axis=-1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=-1, keepdims=True)


def cosine_eval(u, v):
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


def select_windows(
    q_full,
    k_full,
    v_full,
    pregate_full,
    positions,
    tau,
    n_kv_heads,
    n_q_heads,
    head_dim,
    candidates,
    min_reference_cos=0.99,
):
    scale = 1.0  # Gemma4: f_attention_scale=1.0 (QK already rms-normed, no 1/sqrt(d))
    n_rep = n_q_heads // n_kv_heads
    ref = pregate_full[positions]
    # Reconstruct every KV head, not only kvh0. Besides validating the scale,
    # this catches an incorrect aggregate Q-head/KV-group ordering assumption.
    self_cos_by_kv = {}
    n_self_positions = min(8, len(positions))
    for kvh in range(n_kv_heads):
        k_h = np.ascontiguousarray(k_full[:, kvh, :])
        v_h = np.ascontiguousarray(v_full[:, kvh, :])
        q_heads = list(range(kvh * n_rep, (kvh + 1) * n_rep))
        reconstructed = np.empty((n_self_positions, n_rep, head_dim))
        for i, t in enumerate(positions[:n_self_positions]):
            reconstructed[i] = np.stack(
                [softmax(k_h[: t + 1] @ q_full[t, qh] * scale) @ v_h[: t + 1] for qh in q_heads]
            )
        reference = ref[:n_self_positions, q_heads, :]
        self_cos = float(np.mean(cosine_eval(reconstructed, reference)))
        self_cos_by_kv[str(kvh)] = self_cos
        print(
            f"  [self-check kvh{kvh} full-window cosine = {self_cos:.5f}] (should be ~1.0)",
            flush=True,
        )
        if self_cos < min_reference_cos:
            raise RuntimeError(
                f"full-reference reconstruction failed for kvh{kvh}: "
                f"{self_cos:.6f} < {min_reference_cos:.6f}"
            )
    chosen_windows = []
    per_head = {}
    for kvh in range(n_kv_heads):
        k_h = np.ascontiguousarray(k_full[:, kvh, :])
        v_h = np.ascontiguousarray(v_full[:, kvh, :])
        q_heads = list(range(kvh * n_rep, (kvh + 1) * n_rep))
        ref_group = ref[:, q_heads, :]
        cand = {}
        for w in candidates:
            outs = np.empty_like(ref_group)
            for i, t in enumerate(positions):
                start = max(0, t - w + 1)
                kw, vw = k_h[start : t + 1], v_h[start : t + 1]
                for j, qh in enumerate(q_heads):
                    outs[i, j] = softmax(kw @ q_full[t, qh] * scale) @ vw
            cos = cosine_eval(outs, ref_group)
            mean_cos = float(np.mean(cos))
            cand[str(w)] = {
                "mean_cos": mean_cos,
                "min_cos": float(np.min(cos)),
                "p10_cos": float(np.percentile(cos, 10)),
                "p50_cos": float(np.percentile(cos, 50)),
                "p90_cos": float(np.percentile(cos, 90)),
                "meets_threshold": bool(mean_cos >= tau),
            }
        best_w = 0
        for w in candidates:
            if cand[str(w)]["mean_cos"] >= tau:
                best_w = w
                break
        chosen_windows.append(best_w)
        per_head[str(kvh)] = {"chosen_window": best_w, "candidates": cand}
    return chosen_windows, per_head, self_cos_by_kv


def render_env(chosen, ctx_ref, tau, n_kv_heads, preset_name):
    by_layer = ";".join(
        f"{layer}:" + ",".join(str(w) for w in chosen[layer]) for layer in sorted(chosen)
    )
    total_cells = sum(
        (ctx_ref if w == 0 else min(w, ctx_ref)) for layer in chosen for w in chosen[layer]
    )
    total_full = ctx_ref * n_kv_heads * len(chosen)
    ret = total_cells / total_full if total_full else 0.0
    return (
        f"# Gemma4 sequential prefix-conditioned head-wise KV allocation ({preset_name})\n"
        f"# calibration ctx = {ctx_ref}\n# selection = smallest window mean_cos >= tau={tau} (else full)\n"
        f"GEMMA4_FULL_KV_HEADWISE=1\n"
        f"GEMMA4_FULL_KV_WINDOWS_BY_LAYER={shlex.quote(by_layer)}\n# actual_retention = {ret:.8f}\n"
    )


def gen_positions(ctx, n, eval_start, seed):
    if ctx <= 0 or n <= 0:
        raise ValueError("ctx and n_positions must be positive")
    if not 0 <= eval_start < ctx:
        raise ValueError(
            f"eval_start must satisfy 0 <= eval_start < ctx, got {eval_start} >= {ctx}"
        )
    rng = random.Random(seed)
    cand = list(range(eval_start, ctx))
    return sorted(cand) if len(cand) <= n else sorted(rng.sample(cand, n))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--preset",
        required=True,
        choices=sorted(MODEL_PRESETS),
        help="fail-closed Gemma 4 architecture preset",
    )
    ap.add_argument("--model", required=True)
    ap.add_argument(
        "--model-id",
        default="",
        help="stable model hash or release id; defaults to path/size/mtime identity",
    )
    ap.add_argument(
        "--model-sha256",
        required=True,
        help="expected GGUF SHA-256; the script recomputes and verifies it",
    )
    ap.add_argument(
        "--metadata-json",
        required=True,
        help="pinned GGUF metadata manifest validated against the preset",
    )
    ap.add_argument("--text", required=True)
    ap.add_argument(
        "--calibration-token-count",
        required=True,
        type=int,
        help="exact token count from this GGUF tokenizer, including BOS",
    )
    ap.add_argument("--gdn-binary", required=True)
    ap.add_argument(
        "--runtime-id",
        required=True,
        help="runtime source commit/snapshot identity recorded in the fingerprint",
    )
    ap.add_argument(
        "--gpu-id", required=True, help="exact physical GPU UUID; must equal CUDA_VISIBLE_DEVICES"
    )
    ap.add_argument("--gpu-driver", default="", help="driver version recorded for provenance")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--ctx", type=int, default=131072)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--ubatch", type=int, default=64)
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
        help="local fidelity floor",
    )
    ap.add_argument(
        "--min-reference-cos",
        type=float,
        default=0.99,
        help="abort if offline full-window reconstruction falls below this cosine",
    )
    ap.add_argument(
        "--layers",
        default="",
        help="comma-separated full-attention layers; defaults to every layer in the preset",
    )
    ap.add_argument(
        "--candidate-windows", default=",".join(str(window) for window in DEFAULT_SWA_CANDIDATES)
    )
    ap.add_argument(
        "--future-window",
        type=int,
        default=0,
        help="conditioning window for not-yet-calibrated full layers; default is the smallest candidate",
    )
    ap.add_argument(
        "--env-name", default="", help="deploy env filename; defaults to <preset>_seqcalib.env"
    )
    ap.add_argument("--seed", type=int, default=20260726)
    ap.add_argument(
        "--resume",
        action="store_true",
        help="resume a compatible prefix from chosen.json instead of restarting",
    )
    args = ap.parse_args()

    preset = MODEL_PRESETS[args.preset]
    full_layers = preset["full_layers"]
    n_kv_heads = preset["n_kv_heads"]
    n_q_heads = preset["n_q_heads"]
    head_dim = preset["head_dim"]
    layers = parse_positive_int_csv(args.layers, "--layers") if args.layers else list(full_layers)
    candidates = parse_positive_int_csv(args.candidate_windows, "--candidate-windows")
    future_window = args.future_window or candidates[0]
    if not layers or layers != sorted(set(layers)):
        raise ValueError("--layers must contain unique layer ids in forward order")
    if any(layer not in full_layers for layer in layers):
        raise ValueError(f"--layers must be a subset of preset full layers {full_layers}")
    if future_window <= 0:
        raise ValueError("--future-window must be positive")
    if future_window not in candidates:
        raise ValueError("--future-window must be one of --candidate-windows")
    if args.ctx <= max(candidates):
        raise ValueError("--ctx must be larger than every candidate window")
    if args.calibration_token_count < args.ctx:
        raise ValueError(
            f"calibration text has {args.calibration_token_count} tokens, fewer than ctx={args.ctx}"
        )
    if args.batch <= 0 or args.ubatch <= 0 or args.ubatch > args.batch:
        raise ValueError("require batch > 0 and 0 < ubatch <= batch")
    if n_q_heads % n_kv_heads:
        raise ValueError("preset n_q_heads must be divisible by n_kv_heads")
    if not 0.0 < args.tau <= 1.0:
        raise ValueError("--tau must be in (0, 1]")
    if not 0.0 < args.min_reference_cos <= 1.0:
        raise ValueError("--min-reference-cos must be in (0, 1]")
    expected_model_sha256 = args.model_sha256.lower()
    if not re.fullmatch(r"[0-9a-f]{64}", expected_model_sha256):
        raise ValueError("--model-sha256 must be exactly 64 lowercase/uppercase hex digits")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != args.gpu_id:
        raise RuntimeError(
            "CUDA_VISIBLE_DEVICES must equal the exact --gpu-id UUID for a single-device run"
        )
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    state_path = out_dir / "chosen.json"
    checkpoint_path = out_dir / "checkpoint.json"
    if (state_path.exists() or checkpoint_path.exists()) and not args.resume:
        raise FileExistsError(
            f"a checkpoint already exists in {out_dir}; use a new output directory or pass --resume"
        )
    positions = gen_positions(args.ctx, args.n_positions, args.eval_start, args.seed)
    model_id = file_identity(args.model, args.model_id)
    actual_model_sha256 = file_sha256(args.model)
    if actual_model_sha256 != expected_model_sha256:
        raise RuntimeError(
            f"GGUF SHA-256 mismatch: got {actual_model_sha256}, expected {expected_model_sha256}"
        )
    metadata_document, metadata_sha256 = validate_model_metadata(
        args.metadata_json,
        args.preset,
        actual_model_sha256,
        Path(args.model).stat().st_size,
        args.ctx,
    )
    calibration_text_sha256 = file_sha256(args.text)
    trace_binary_id = file_identity(args.gdn_binary)
    trace_binary_sha256 = file_sha256(args.gdn_binary)
    calibrator_sha256 = file_sha256(Path(__file__).resolve())
    run_config = {
        "preset": args.preset,
        "block_count": preset["block_count"],
        "requested_layers": layers,
        "full_layers": full_layers,
        "n_kv_heads": n_kv_heads,
        "n_q_heads": n_q_heads,
        "head_dim": head_dim,
        "ctx": args.ctx,
        "batch": args.batch,
        "ubatch": args.ubatch,
        "ngl": args.ngl,
        "model_id": model_id,
        "model_sha256": actual_model_sha256,
        "model_metadata_sha256": metadata_sha256,
        "model_metadata_artifact": metadata_document["artifact"],
        "model_metadata_gguf": metadata_document["gguf"],
        "calibration_text_sha256": calibration_text_sha256,
        "calibration_token_count": args.calibration_token_count,
        "calibrator_sha256": calibrator_sha256,
        "trace_binary_id": trace_binary_id,
        "trace_binary_sha256": trace_binary_sha256,
        "runtime_id": args.runtime_id,
        "gpu_id": args.gpu_id,
        "gpu_driver": args.gpu_driver,
        "tau": args.tau,
        "candidate_windows": candidates,
        "future_window": future_window,
        "seed": args.seed,
        "eval_start": args.eval_start,
        "n_positions": args.n_positions,
        "cache_type_k": args.cache_type_k,
        "cache_type_v": args.cache_type_v,
        "min_reference_cos": args.min_reference_cos,
    }
    config_fingerprint = hashlib.sha256(
        json.dumps(run_config, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    manifest = {
        "calibrator_schema": CALIBRATOR_SCHEMA,
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "running",
        "argv": sys.argv,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "hostname": os.uname().nodename,
        "python_version": sys.version,
        "numpy_version": np.__version__,
        "config_fingerprint": config_fingerprint,
        **run_config,
    }
    chosen = {}
    block_results = []
    if args.resume and checkpoint_path.exists():
        checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        previous = checkpoint["state"]
        block_results = checkpoint["block_results"]
    elif args.resume and state_path.exists():
        previous = json.loads(state_path.read_text(encoding="utf-8"))
        results_path = out_dir / "block_results.json"
        if not results_path.exists():
            raise RuntimeError("legacy resume requires both chosen.json and block_results.json")
        block_results = json.loads(results_path.read_text(encoding="utf-8"))
    else:
        previous = None
    if previous is not None:
        if previous.get("config_fingerprint") != config_fingerprint:
            raise RuntimeError(
                "refusing incompatible resume: config_fingerprint differs from chosen.json"
            )
        chosen = {int(layer): windows for layer, windows in previous["chosen"].items()}
        completed_layers = [layer for layer in layers if layer in chosen]
        if completed_layers != layers[: len(completed_layers)] or set(chosen) != set(
            completed_layers
        ):
            raise RuntimeError("resume state is not a contiguous forward-order prefix")
        result_layers = [int(result["layer"]) for result in block_results]
        if result_layers != completed_layers:
            raise RuntimeError(
                f"resume evidence layers {result_layers} differ from chosen prefix {completed_layers}"
            )
        for result in block_results:
            layer = int(result["layer"])
            if result.get("chosen") != chosen[layer]:
                raise RuntimeError(f"resume chosen mismatch for layer {layer}")
        # Repair stale/missing compatibility projections from the canonical
        # transaction before continuing.
        write_json_atomic(state_path, previous)
        write_json_atomic(out_dir / "block_results.json", block_results)
        print(f"resuming completed layers: {completed_layers}", flush=True)
    write_json_atomic(out_dir / "run_manifest.json", manifest)
    for k, layer in enumerate(layers):
        if layer in chosen:
            continue
        print(
            f"\n=== block {k}/{len(layers)}: layer {layer} (chosen: {sorted(chosen)}) ===",
            flush=True,
        )
        trace_dir = run_block_trace(
            args.gdn_binary,
            args.model,
            args.text,
            args.ctx,
            layer,
            chosen,
            out_dir,
            args.ngl,
            args.batch,
            args.ubatch,
            args.cache_type_k,
            args.cache_type_v,
            full_layers,
            n_kv_heads,
            future_window,
        )
        events = parse_trace_meta(trace_dir)
        q_full, qhd, qnh = load_3d(events, layer, "Qcur_pos")
        k_full, khd, knh = load_3d(events, layer, "Kcur_pos")
        v_full, vhd, vnh = load_3d(events, layer, "Vcur_normed")
        if qhd != head_dim or khd != head_dim or vhd != head_dim:
            raise RuntimeError(f"head_dim mismatch q{qhd} k{khd} v{vhd} vs preset {head_dim}")
        if qnh != n_q_heads or knh != n_kv_heads or vnh != n_kv_heads:
            raise RuntimeError(
                f"head mismatch q{qnh} k{knh} v{vnh} vs preset q{n_q_heads} kv{n_kv_heads}"
            )
        ctx = q_full.shape[0]
        if ctx != args.ctx or k_full.shape[0] != ctx or v_full.shape[0] != ctx:
            raise RuntimeError(
                f"trace token count mismatch q={ctx} k={k_full.shape[0]} "
                f"v={v_full.shape[0]} expected={args.ctx}"
            )
        pregate = load_pregate_full(events, layer, n_q_heads, head_dim)
        pregate_full = pregate.reshape(ctx, n_q_heads, head_dim)
        cw, ph, self_cos_by_kv = select_windows(
            q_full,
            k_full,
            v_full,
            pregate_full,
            positions,
            args.tau,
            n_kv_heads,
            n_q_heads,
            head_dim,
            candidates,
            args.min_reference_cos,
        )
        chosen[layer] = cw
        print(f"layer {layer}: chosen = {cw}", flush=True)
        for kvh, info in ph.items():
            print(
                f"  kvh{kvh}: "
                + " ".join(f"w{w}={info['candidates'][str(w)]['mean_cos']:.4f}" for w in candidates)
                + f" -> {info['chosen_window']}",
                flush=True,
            )
        state = {
            "chosen": {str(layer): chosen[layer] for layer in sorted(chosen)},
            "positions": positions,
            "ctx": args.ctx,
            "complete": all(lv in chosen for lv in layers),
            "requested_layers": layers,
            "full_layers": full_layers,
            "preset": args.preset,
            "block_count": preset["block_count"],
            "n_kv_heads": n_kv_heads,
            "n_q_heads": n_q_heads,
            "head_dim": head_dim,
            "calibrator_schema": CALIBRATOR_SCHEMA,
            "config_fingerprint": config_fingerprint,
            "model_id": model_id,
            "model_sha256": actual_model_sha256,
            "model_metadata_sha256": metadata_sha256,
            "calibration_text_sha256": calibration_text_sha256,
            "calibration_token_count": args.calibration_token_count,
            "calibrator_sha256": calibrator_sha256,
            "trace_binary_id": trace_binary_id,
            "trace_binary_sha256": trace_binary_sha256,
            "runtime_id": args.runtime_id,
            "gpu_id": args.gpu_id,
            "gpu_driver": args.gpu_driver,
            "policy": "smallest_window_mean_cos_ge_threshold_else_full",
            "tau": args.tau,
            "candidate_windows": candidates,
            "future_window": future_window,
            "seed": args.seed,
            "eval_start": args.eval_start,
            "n_positions": args.n_positions,
            "batch": args.batch,
            "ubatch": args.ubatch,
            "ngl": args.ngl,
            "cache_type_k": args.cache_type_k,
            "cache_type_v": args.cache_type_v,
            "min_reference_cos": args.min_reference_cos,
        }
        block_results.append(
            {
                "layer": layer,
                "chosen": cw,
                "full_reference_reconstruction_cosine_by_kv_head": self_cos_by_kv,
                "per_head": ph,
            }
        )
        # checkpoint.json is the sole canonical resume transaction. The two
        # legacy-compatible projections are written only after it commits.
        write_json_atomic(
            checkpoint_path,
            {"state": state, "block_results": block_results},
        )
        write_json_atomic(state_path, state)
        write_json_atomic(out_dir / "block_results.json", block_results)
        del q_full, k_full, v_full, pregate, pregate_full
    env_name = args.env_name or f"{preset['slug']}_seqcalib.env"
    if Path(env_name).name != env_name:
        raise ValueError("--env-name must be a filename, not a path")
    env_path = out_dir / env_name
    env_path.write_text(
        render_env(chosen, args.ctx, args.tau, n_kv_heads, args.preset),
        encoding="utf-8",
    )
    manifest["status"] = "complete"
    manifest["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
    manifest["deploy_env"] = str(env_path)
    write_json_atomic(out_dir / "run_manifest.json", manifest)
    print(f"\nwrote {env_path}")


if __name__ == "__main__":
    main()
