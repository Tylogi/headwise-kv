"""Calibrate Qwen KV windows from sampled full and candidate attention outputs."""

import argparse
import csv
import hashlib
import json
import os
import random
import subprocess
import tempfile
from pathlib import Path

import numpy as np

SHAPES = {"qwen35-9b": (32, 4), "qwen36-27b": (64, 4), "qwen36-35b": (40, 2)}
ARMS = ("seqcalib", "binary", "per_layer", "independent")
HEAD_DIM = 256


def checksum(path):
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def matrix(windows):
    return ";".join(f"{layer}:" + ",".join(map(str, values)) for layer, values in windows.items())


def prefix(layers, heads, layer, chosen, arm):
    return {
        i: (
            [8192] * heads
            if i > layer
            else [0] * heads
            if i == layer or arm == "independent"
            else chosen[i]
        )
        for i in layers
    }


def choose(per_head, tau, arm):
    selected = []
    for idx in range(len(per_head)):
        scores = per_head[str(idx)]["candidates"]
        windows = [8192] if arm == "binary" else sorted(map(int, scores))
        selected.append(next((w for w in windows if scores[str(w)]["mean_cos"] >= tau), 0))
    if arm == "per_layer":
        common = next(
            (
                w
                for w in windows
                if all(h["candidates"][str(w)]["mean_cos"] >= tau for h in per_head.values())
            ),
            0,
        )
        return [common] * len(selected)
    return selected


def load_samples(events, name, positions):
    rows = [e for e in events if e["name"] == name]
    if [p for row in rows for p in row["positions"]] != positions:
        raise ValueError(f"missing, repeated or unordered sample positions for {name}")
    if len({(row["file"], row["row_width"]) for row in rows}) != 1:
        raise ValueError(f"inconsistent sample file for {name}")
    width = rows[0]["row_width"]
    data = np.fromfile(rows[0]["file"], dtype=np.float32)
    if width % HEAD_DIM or data.size != width * len(positions) or not np.isfinite(data).all():
        raise ValueError(f"invalid samples for {name}")
    return data.reshape(len(positions), -1, HEAD_DIM)


def cosine(reference, candidate):
    if reference.shape != candidate.shape:
        raise ValueError("attention output shape mismatch")
    a = np.linalg.norm(reference, axis=-1)
    b = np.linalg.norm(candidate, axis=-1)
    valid = (a > 1e-12) & (b > 1e-12)
    out = ((a <= 1e-12) & (b <= 1e-12)).astype(np.float32)
    np.divide((reference * candidate).sum(axis=-1), a * b, out=out, where=valid)
    if not np.isfinite(out).all():
        raise ValueError("non-finite cosine score")
    return out


def calibrate_layer(args, layer, deployment, positions, windows, heads):
    names = {
        h: {w: f"attn_pregate_per_kv_{'w' + str(w) if w else 'full'}_kv{h}" for w in (0, *windows)}
        for h in range(heads)
    }
    with tempfile.TemporaryDirectory(dir=args.out_dir) as tmp:
        work = Path(tmp).resolve()
        spec = work / "positions.csv"
        with spec.open("w", newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(("layer", "kv_head", "window", "position"))
            writer.writerows((layer, h, 0, pos) for h in names for pos in positions)
        env = {
            k: v
            for k, v in os.environ.items()
            if not k.startswith(("QWEN35_", "QWEN3_", "GEMMA4_", "LLAMA_ARG_"))
        }
        env.update(
            QWEN35_PER_KV_WINDOWS_BY_LAYER=matrix(deployment),
            QWEN35_CALIB_KV_WINDOWS=",".join(map(str, windows)),
            QWEN35_CALIB_KV_LAYERS=str(layer),
            QWEN35_GDN_TRACE_DIR=str(work),
            QWEN35_GDN_TRACE_LAYERS=str(layer),
            QWEN35_GDN_TRACE_NAMES=",".join(n for group in names.values() for n in group.values()),
            QWEN35_GDN_TRACE_SAMPLE_SPEC=str(spec),
        )
        cmd = [
            args.gdn_binary,
            "-m",
            args.model,
            "-f",
            args.text,
            "-c",
            str(args.ctx),
            "-b",
            str(args.batch),
            "-ub",
            str(args.ubatch),
            "--chunks",
            "1",
            "-ngl",
            str(args.ngl),
            "-t",
            "16",
            "-tb",
            "16",
            "-fa",
            "on",
            "-ctk",
            "f16",
            "-ctv",
            "f16",
        ]
        log = args.out_dir / f"layer{layer}.log"
        with log.open("w") as f:
            subprocess.run(cmd, env=env, stdout=f, stderr=subprocess.STDOUT, check=True)
        events = [json.loads(line) for line in (work / "trace_meta.jsonl").read_text().splitlines()]
        events = [e for e in events if e.get("mode") == "append_sampled" and e["layer"] == layer]
        per_head = {}
        for h, group in names.items():
            full = load_samples(events, group[0], positions)
            scores = {}
            for w in windows:
                values = cosine(full, load_samples(events, group[w], positions))
                mean = float(values.mean())
                scores[str(w)] = dict(
                    mean_cos=mean, min_cos=float(values.min()), meets_threshold=mean >= args.tau
                )
            per_head[str(h)] = dict(candidates=scores)
        selected = choose(per_head, args.tau, args.arm)
        for h, w in enumerate(selected):
            per_head[str(h)]["chosen_window"] = w
        return dict(
            layer=layer, chosen_windows=selected, per_head=per_head, n_q_heads=full.shape[1] * heads
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", choices=SHAPES, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--text", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--gdn-binary", type=Path, required=True)
    parser.add_argument("--arm", choices=ARMS, default="seqcalib")
    parser.add_argument("--ctx", type=int, default=131072)
    parser.add_argument("--eval-start", type=int)
    parser.add_argument("--n-positions", type=int, default=256)
    parser.add_argument("--seed", type=int, default=20260708)
    parser.add_argument("--batch", type=int, default=8192)
    parser.add_argument("--ubatch", type=int, default=512)
    parser.add_argument("--ngl", type=int, default=999)
    parser.add_argument("--tau", type=float, default=0.995)
    parser.add_argument("--add-64k", action="store_true")
    args = parser.parse_args()
    start = args.eval_start if args.eval_start is not None else args.ctx * 3 // 4
    if not 0 <= start < args.ctx or not 0 < args.n_positions <= args.ctx - start:
        parser.error("invalid sampling interval")
    if not 0 < args.tau <= 1 or not 0 < args.ubatch <= args.batch:
        parser.error("invalid threshold or batch sizes")
    if args.arm == "binary" and args.add_64k:
        parser.error("binary allocation uses 8K and full history")
    windows = [8192] if args.arm == "binary" else [8192, 16384, 32768]
    if args.add_64k:
        windows.append(65536)
    count, heads = SHAPES[args.preset]
    layers = list(range(3, count, 4))
    positions = sorted(random.Random(args.seed).sample(range(start, args.ctx), args.n_positions))
    args.out_dir.mkdir(parents=True, exist_ok=False)
    state = dict(
        calibrator_schema="sampled-" + args.arm,
        model_id=args.model_id,
        ctx=args.ctx,
        requested_layers=layers,
        n_kv_heads=heads,
        head_dim=HEAD_DIM,
        seed=args.seed,
        eval_start=start,
        positions=positions,
        batch=args.batch,
        ubatch=args.ubatch,
        tau=args.tau,
        candidate_windows=windows,
        cache_type_k="f16",
        cache_type_v="f16",
        trace_binary_id=checksum(args.gdn_binary),
        calibration_text_sha256=checksum(args.text),
    )
    chosen, blocks = {}, []
    for layer in layers:
        deployment = prefix(layers, heads, layer, chosen, args.arm)
        block = calibrate_layer(args, layer, deployment, positions, windows, heads)
        blocks.append(block)
        chosen[layer] = block["chosen_windows"]
        state.update(
            chosen=chosen, complete=len(blocks) == len(layers), n_q_heads=block["n_q_heads"]
        )
        for name, data in [("block_results", blocks), ("chosen", state)]:
            (args.out_dir / f"{name}.json").write_text(json.dumps(data, indent=2) + "\n")
        print(f"layer {layer} {chosen[layer]}", flush=True)
    (args.out_dir / "policy.env").write_text(
        "QWEN35_PER_KV_HEADWISE=1\nQWEN35_PER_KV_WINDOWS_BY_LAYER='" + matrix(chosen) + "'\n"
    )


if __name__ == "__main__":
    main()
