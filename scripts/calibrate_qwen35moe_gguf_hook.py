from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def repo_path(text: str | Path) -> Path:
    path = Path(text)
    return path if path.is_absolute() else ROOT / path


def parse_int_list(text: str) -> list[int]:
    out: list[int] = []
    for part in text.split(","):
        p = part.strip().lower()
        if not p:
            continue
        if p.endswith("k"):
            out.append(int(float(p[:-1]) * 1024))
        else:
            out.append(int(p))
    return out


def tensor_names(windows: list[int], n_kv_heads: int) -> list[str]:
    names: list[str] = []
    for kvh in range(n_kv_heads):
        names.append(f"attn_pregate_per_kv_full_kv{kvh}")
        for w in windows:
            names.append(f"attn_pregate_per_kv_w{w}_kv{kvh}")
    return names


def run_trace(args: argparse.Namespace, run_dir: Path, names: list[str], layers: list[int], windows: list[int]) -> None:
    env = os.environ.copy()
    env["QWEN35_CALIB_KV_WINDOWS"] = ",".join(str(w) for w in windows)
    env["QWEN35_GDN_TRACE_DIR"] = str(run_dir)
    env["QWEN35_GDN_TRACE_NAMES"] = ",".join(names)
    env["QWEN35_GDN_TRACE_LAYERS"] = ",".join(str(x) for x in layers)

    cmd = [
        str(repo_path(args.bin)),
        "-m", str(repo_path(args.model)),
        "-f", str(repo_path(args.text)),
        "-c", str(args.ctx),
        "-b", str(args.batch),
        "-ub", str(args.ubatch),
        "-ngl", "all",
        "-fa", "on" if args.flash_attn else "off",
        "--chunks", str(args.chunks),
        "--no-warmup",
    ]
    log = run_dir / "trace_run.log"
    with log.open("w", encoding="utf-8") as fh:
        fh.write("CMD " + json.dumps(cmd, ensure_ascii=False) + "\n")
        fh.write("ENV " + json.dumps({
            "QWEN35_CALIB_KV_WINDOWS": env["QWEN35_CALIB_KV_WINDOWS"],
            "QWEN35_GDN_TRACE_NAMES": env["QWEN35_GDN_TRACE_NAMES"],
            "QWEN35_GDN_TRACE_LAYERS": env["QWEN35_GDN_TRACE_LAYERS"],
        }, ensure_ascii=False) + "\n")
        fh.flush()
        proc = subprocess.run(cmd, cwd=ROOT, env=env, stdout=fh, stderr=subprocess.STDOUT, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"trace failed exit={proc.returncode}, log={log}")


def load_meta(run_dir: Path) -> list[dict]:
    meta_path = run_dir / "trace_meta.jsonl"
    if not meta_path.exists():
        raise FileNotFoundError(f"missing trace meta: {meta_path}")
    events: list[dict] = []
    for line in meta_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            events.append(json.loads(line))
    return events


def group_tensor_events(events: list[dict]) -> dict[tuple[int, int, str], list[dict]]:
    grouped: dict[tuple[int, int, str], list[dict]] = {}
    for ev in events:
        if ev.get("event") != "tensor":
            continue
        key = (int(ev["chunk"]), int(ev["layer"]), str(ev["name"]))
        grouped.setdefault(key, []).append(ev)
    return grouped


def read_dump(path: Path, dim: int) -> np.ndarray:
    arr = np.fromfile(path, dtype=np.float32)
    if arr.size % dim != 0:
        raise RuntimeError(f"bad dump size: {path}, floats={arr.size}, dim={dim}")
    return arr.reshape(arr.size // dim, dim)


def accum_stats(pred: np.ndarray, full: np.ndarray) -> dict[str, float | int]:
    if pred.shape != full.shape:
        raise RuntimeError(f"shape mismatch pred={pred.shape} full={full.shape}")
    pred64 = pred.astype(np.float64, copy=False)
    full64 = full.astype(np.float64, copy=False)
    diff = pred64 - full64
    sse = float(np.sum(diff * diff))
    full2 = float(np.sum(full64 * full64))
    pred2 = float(np.sum(pred64 * pred64))
    dot = float(np.sum(pred64 * full64))
    return {"sse": sse, "full2": full2, "pred2": pred2, "dot": dot, "numel": int(full.size)}


def add_acc(dst: dict[str, float | int], src: dict[str, float | int]) -> None:
    for k in ("sse", "full2", "pred2", "dot"):
        dst[k] = float(dst.get(k, 0.0)) + float(src[k])
    dst["numel"] = int(dst.get("numel", 0)) + int(src["numel"])


def finalize(acc: dict[str, float | int]) -> dict[str, float | int]:
    sse = float(acc["sse"])
    full2 = max(float(acc["full2"]), 1e-30)
    pred2 = max(float(acc["pred2"]), 1e-30)
    dot = float(acc["dot"])
    numel = max(int(acc["numel"]), 1)
    return {
        "mse": sse / numel,
        "relative_mse": sse / full2,
        "global_cosine": dot / max(math.sqrt(full2 * pred2), 1e-30),
        "full2": float(acc["full2"]),
        "pred2": float(acc["pred2"]),
        "numel": int(acc["numel"]),
    }


def analyze(run_dir: Path, layers: list[int], windows: list[int], n_kv_heads: int) -> dict:
    events = load_meta(run_dir)
    grouped = group_tensor_events(events)
    rows: list[dict] = []

    for layer in layers:
        full_energy: dict[int, float] = {}
        per_key_acc: dict[tuple[int, int], dict[str, float | int]] = {}

        for kvh in range(n_kv_heads):
            full_name = f"attn_pregate_per_kv_full_kv{kvh}"
            full_acc: dict[str, float | int] = {"sse": 0.0, "full2": 0.0, "pred2": 0.0, "dot": 0.0, "numel": 0}

            for chunk in sorted({k[0] for k in grouped if k[1] == layer and k[2] == full_name}):
                evs = grouped[(chunk, layer, full_name)]
                dim = int(evs[0]["ne"][0])
                full = read_dump(Path(evs[0]["file"]), dim)
                st = accum_stats(full, full)
                add_acc(full_acc, st)

            if int(full_acc["numel"]) == 0:
                raise RuntimeError(f"missing full tensor for layer={layer} kv={kvh}")
            full_energy[kvh] = float(full_acc["full2"])

            for w in windows:
                acc: dict[str, float | int] = {"sse": 0.0, "full2": 0.0, "pred2": 0.0, "dot": 0.0, "numel": 0}
                win_name = f"attn_pregate_per_kv_w{w}_kv{kvh}"
                chunks = sorted({k[0] for k in grouped if k[1] == layer and k[2] == full_name})
                for chunk in chunks:
                    full_evs = grouped[(chunk, layer, full_name)]
                    win_evs = grouped.get((chunk, layer, win_name))
                    if not win_evs:
                        raise RuntimeError(f"missing window tensor for chunk={chunk} layer={layer} name={win_name}")
                    dim_full = int(full_evs[0]["ne"][0])
                    dim_win = int(win_evs[0]["ne"][0])
                    if dim_full != dim_win:
                        raise RuntimeError(f"dim mismatch layer={layer} kv={kvh} window={w}: {dim_full} vs {dim_win}")
                    full = read_dump(Path(full_evs[0]["file"]), dim_full)
                    pred = read_dump(Path(win_evs[0]["file"]), dim_win)
                    add_acc(acc, accum_stats(pred, full))
                per_key_acc[(kvh, w)] = acc

        total_energy = max(sum(full_energy.values()), 1e-30)
        for kvh in range(n_kv_heads):
            energy_share = full_energy[kvh] / total_energy
            for w in windows:
                m = finalize(per_key_acc[(kvh, w)])
                m.update({
                    "layer": layer,
                    "kv_head": kvh,
                    "window": w,
                    "head_energy_share": energy_share,
                    "weighted_loss": energy_share * float(m["relative_mse"]),
                })
                rows.append(m)

    return {
        "scope": {
            "question": "Qwen3.5-MoE GGUF hook calibration: full-attention per-KV pre-O window sensitivity.",
            "metric": "For each full-attention layer/KV head/window, compare hook-dumped window pre-gate pre-O output against full-context pre-gate pre-O output under the same full-forward hidden states.",
            "run_dir": str(run_dir),
            "layers": layers,
            "windows": windows,
            "n_kv_heads": n_kv_heads,
        },
        "rows": rows,
        "worst_by_weighted_loss": sorted(rows, key=lambda x: x["weighted_loss"], reverse=True)[:32],
        "worst_by_relative_mse": sorted(rows, key=lambda x: x["relative_mse"], reverse=True)[:32],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=r"E:\MoEDenser\gguf\qwen3_5_moe_35b_a3b_Q4_K_M.gguf")
    ap.add_argument("--text", default=r"results\data\fineweb_edu_eval_20mb.txt")
    ap.add_argument("--bin", default=r"E:\MoEDenser\tools\llama_cpp_b9222\build_hot64_elevated\bin\llama-gdn-trace.exe")
    ap.add_argument("--out-dir", default=r"results\calibration_sweep\qwen35moe_gguf_hook")
    ap.add_argument("--ctx", type=int, default=8192)
    ap.add_argument("--chunks", type=int, default=1)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--ubatch", type=int, default=512)
    ap.add_argument("--layers", default="3,7,11,15,19,23,27,31,35,39")
    ap.add_argument("--windows", default="1024,2048,4096")
    ap.add_argument("--n-kv-heads", type=int, default=2)
    ap.add_argument("--flash-attn", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--analyze-only", default=None)
    args = ap.parse_args()

    layers = parse_int_list(args.layers)
    windows = parse_int_list(args.windows)
    names = tensor_names(windows, args.n_kv_heads)

    if args.analyze_only:
        run_dir = repo_path(args.analyze_only)
    else:
        stamp = time.strftime("%Y%m%d-%H%M%S")
        run_dir = repo_path(args.out_dir) / f"ctx{args.ctx}_chunks{args.chunks}_{stamp}"
        run_dir.mkdir(parents=True, exist_ok=False)
        run_trace(args, run_dir, names, layers, windows)

    result = analyze(run_dir, layers, windows, args.n_kv_heads)
    result["scope"].update({
        "model": str(repo_path(args.model)),
        "text": str(repo_path(args.text)),
        "ctx": args.ctx,
        "chunks": args.chunks,
        "batch": args.batch,
        "ubatch": args.ubatch,
    })
    out_json = run_dir / "summary.json"
    out_json.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"summary": str(out_json), "rows": len(result["rows"])}, ensure_ascii=False))


if __name__ == "__main__":
    main()
