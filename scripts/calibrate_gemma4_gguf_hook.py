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
        names.append(f"attn_pregate_full_kv{kvh}")
        for w in windows:
            names.append(f"attn_pregate_w{w}_kv{kvh}")
    return names


def run_trace(args: argparse.Namespace, run_dir: Path, names: list[str], layers: list[int], windows: list[int]) -> None:
    env = os.environ.copy()
    env["GEMMA4_CALIB_FULL_KV_WINDOWS"] = ",".join(str(w) for w in windows)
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
        "-ngl", "999",
        "-fa", "on" if args.flash_attn else "off",
        "--chunks", str(args.chunks),
        "--no-warmup",
    ]
    log = run_dir / "trace_run.log"
    with log.open("w", encoding="utf-8") as fh:
        fh.write("CMD " + json.dumps(cmd, ensure_ascii=False) + "\n")
        fh.write("ENV " + json.dumps({
            "GEMMA4_CALIB_FULL_KV_WINDOWS": env["GEMMA4_CALIB_FULL_KV_WINDOWS"],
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
    return [json.loads(line) for line in meta_path.read_text(encoding="utf-8").splitlines() if line.strip()]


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
    return {
        "sse": float(np.sum(diff * diff)),
        "full2": float(np.sum(full64 * full64)),
        "pred2": float(np.sum(pred64 * pred64)),
        "dot": float(np.sum(pred64 * full64)),
        "numel": int(full.size),
    }


def add_acc(dst: dict[str, float | int], src: dict[str, float | int]) -> None:
    for key in ("sse", "full2", "pred2", "dot"):
        dst[key] = float(dst.get(key, 0.0)) + float(src[key])
    dst["numel"] = int(dst.get("numel", 0)) + int(src["numel"])


def finalize(acc: dict[str, float | int]) -> dict[str, float | int]:
    full2 = max(float(acc["full2"]), 1e-30)
    pred2 = max(float(acc["pred2"]), 1e-30)
    dot = float(acc["dot"])
    sse = float(acc["sse"])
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
            full_name = f"attn_pregate_full_kv{kvh}"
            full_acc: dict[str, float | int] = {"sse": 0.0, "full2": 0.0, "pred2": 0.0, "dot": 0.0, "numel": 0}
            chunks = sorted({k[0] for k in grouped if k[1] == layer and k[2] == full_name})
            for chunk in chunks:
                evs = grouped[(chunk, layer, full_name)]
                dim = int(evs[0]["ne"][0])
                full = read_dump(Path(evs[0]["file"]), dim)
                add_acc(full_acc, accum_stats(full, full))

            if int(full_acc["numel"]) == 0:
                raise RuntimeError(f"missing full tensor for layer={layer} kv={kvh}")
            full_energy[kvh] = float(full_acc["full2"])

            for w in windows:
                acc: dict[str, float | int] = {"sse": 0.0, "full2": 0.0, "pred2": 0.0, "dot": 0.0, "numel": 0}
                win_name = f"attn_pregate_w{w}_kv{kvh}"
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
            "question": "Gemma4 GGUF hook calibration: full-attention per-KV pre-O window sensitivity.",
            "metric": "For each full-attention layer/KV head/window, compare hook-dumped window pre-O output against full-context pre-O output under the same full-forward hidden states.",
            "run_dir": str(run_dir),
            "layers": layers,
            "windows": windows,
            "n_kv_heads": n_kv_heads,
        },
        "rows": rows,
        "worst_by_weighted_loss": sorted(rows, key=lambda x: x["weighted_loss"], reverse=True)[:32],
        "worst_by_relative_mse": sorted(rows, key=lambda x: x["relative_mse"], reverse=True)[:32],
    }


def greedy_allocation(rows: list[dict], windows: list[int], keep_full: int, keep_4k: int, keep_2k: int) -> dict[tuple[int, int], int]:
    row_by_key = {(int(r["layer"]), int(r["kv_head"]), int(r["window"])): float(r["weighted_loss"]) for r in rows}
    heads = sorted({(int(r["layer"]), int(r["kv_head"])) for r in rows})
    w1, w2, w4 = windows[0], windows[1], windows[2]
    alloc = {h: w1 for h in heads}

    for h in sorted(heads, key=lambda h: row_by_key[(h[0], h[1], w4)], reverse=True)[:keep_full]:
        alloc[h] = 0
    remaining = [h for h in heads if alloc[h] != 0]
    for h in sorted(remaining, key=lambda h: row_by_key[(h[0], h[1], w2)] - row_by_key[(h[0], h[1], w4)], reverse=True)[:keep_4k]:
        alloc[h] = w4
    remaining = [h for h in heads if alloc[h] == w1]
    for h in sorted(remaining, key=lambda h: row_by_key[(h[0], h[1], w1)] - row_by_key[(h[0], h[1], w2)], reverse=True)[:keep_2k]:
        alloc[h] = w2
    return alloc


def format_alloc(alloc: dict[tuple[int, int], int]) -> dict[str, list[int]]:
    by_layer: dict[str, list[int]] = {}
    for layer, kvh in sorted(alloc):
        by_layer.setdefault(str(layer), [None, None, None, None])[kvh] = alloc[(layer, kvh)]
    return by_layer


def format_env(alloc: dict[tuple[int, int], int]) -> str:
    by_layer = format_alloc(alloc)
    return ";".join(f"{layer}:{','.join(str(x) for x in wins)}" for layer, wins in sorted(by_layer.items(), key=lambda x: int(x[0])))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=r"E:\HeadWiseKV\models\gemma-4-31B-it-Q4_K_M.gguf")
    ap.add_argument("--text", default=r"results\calibration_sweep\gemma4_31b_dense_fullkv_smoke\chat_eval_ctx8192.txt")
    ap.add_argument("--bin", default=r"E:\MoEDenser\tools\llama_cpp_b9222\build_hot64_elevated\bin\llama-gdn-trace.exe")
    ap.add_argument("--out-dir", default=r"results\calibration_sweep\gemma4_31b_dense_greedy_calib")
    ap.add_argument("--ctx", type=int, default=8192)
    ap.add_argument("--chunks", type=int, default=1)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--ubatch", type=int, default=512)
    ap.add_argument("--layers", default="5,11,17,23,29,35,41,47,53,59")
    ap.add_argument("--windows", default="1024,2048,4096")
    ap.add_argument("--n-kv-heads", type=int, default=4)
    ap.add_argument("--keep-full", type=int, default=10)
    ap.add_argument("--keep-4k", type=int, default=10)
    ap.add_argument("--keep-2k", type=int, default=10)
    ap.add_argument("--flash-attn", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--analyze-only", default=None)
    args = ap.parse_args()

    layers = parse_int_list(args.layers)
    windows = parse_int_list(args.windows)
    if len(windows) != 3:
        raise SystemExit("--windows must have exactly 3 entries for greedy allocation")
    names = tensor_names(windows, args.n_kv_heads)

    if args.analyze_only:
        run_dir = repo_path(args.analyze_only)
    else:
        stamp = time.strftime("%Y%m%d-%H%M%S")
        run_dir = repo_path(args.out_dir) / f"ctx{args.ctx}_chunks{args.chunks}_{stamp}"
        run_dir.mkdir(parents=True, exist_ok=False)
        run_trace(args, run_dir, names, layers, windows)

    result = analyze(run_dir, layers, windows, args.n_kv_heads)
    alloc = greedy_allocation(result["rows"], windows, args.keep_full, args.keep_4k, args.keep_2k)
    result["scope"].update({
        "model": str(repo_path(args.model)),
        "text": str(repo_path(args.text)),
        "ctx": args.ctx,
        "chunks": args.chunks,
        "batch": args.batch,
        "ubatch": args.ubatch,
        "greedy_budget": {
            "full": args.keep_full,
            str(windows[2]): args.keep_4k,
            str(windows[1]): args.keep_2k,
            str(windows[0]): len(alloc) - args.keep_full - args.keep_4k - args.keep_2k,
        },
    })
    result["greedy_allocation"] = format_alloc(alloc)
    result["greedy_env"] = format_env(alloc)
    out_json = run_dir / "summary.json"
    out_json.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"summary": str(out_json), "rows": len(result["rows"]), "greedy_env": result["greedy_env"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
