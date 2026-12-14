"""Run SeqCalib on a paper GGUF. Pass extra calibrator options after the threshold."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from runtime import MODEL_INFO, ROOT, RUNTIME, environment, verify_model

PRESETS = {"qwen35-9b": "9b", "qwen36-27b": "27b", "qwen36-35b": "35b", "gemma4-31b": "31b"}


def gemma_metadata(model, info):
    sys.path.insert(0, str(RUNTIME / "gguf-py"))
    import gguf

    reader = gguf.GGUFReader(model)

    def read(key):
        field = reader.get_field(key)
        return field.contents() if field is not None else None

    data = {
        key: read("general." + key) for key in ("architecture", "file_type", "quantization_version")
    }
    for key in (
        "block_count",
        "context_length",
        "expert_count",
        "expert_used_count",
        "expert_feed_forward_length",
    ):
        data[key] = read("gemma4." + key)
    for key in (
        "head_count",
        "key_length",
        "value_length",
        "sliding_window",
        "sliding_window_pattern",
        "key_length_swa",
        "value_length_swa",
    ):
        data["attention_" + key] = read("gemma4.attention." + key)
    heads = read("gemma4.attention.head_count_kv")
    data["attention_head_count_kv_by_layer"] = (
        [heads] * data["block_count"] if isinstance(heads, int) else heads
    )
    return dict(schema="headwisekv-gguf-metadata-v1", artifact=info, gguf=data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("preset", choices=PRESETS)
    parser.add_argument("gguf", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("tau", type=float, nargs="?", default=0.995)
    parser.add_argument("extra", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    key = PRESETS[args.preset]
    info = MODEL_INFO[key]
    trace = Path(os.getenv("GDN_BINARY", RUNTIME / "build/bin/llama-gdn-trace")).resolve()
    text = Path(
        os.getenv(
            "CALIBRATION_TEXT", ROOT.parent / "data/calibration/wikitext103_contiguous_128k.txt"
        )
    )
    if not trace.is_file() or not text.is_file():
        parser.error(f"expected trace tool {trace} and calibration text {text}")
    if args.output.exists():
        parser.error("choose a new directory for this calibration")
    verify_model(args.gguf, key)
    common = [
        "--model",
        args.gguf,
        "--model-id",
        "sha256:" + info["sha256"],
        "--text",
        text,
        "--gdn-binary",
        trace,
        "--tau",
        str(args.tau),
        "--out-dir",
        args.output,
    ]
    env = environment({})
    if key == "31b":
        env.setdefault("CUDA_VISIBLE_DEVICES", "0")
        calibrator = "calibrate_gemma4.py"
        report = subprocess.check_output(
            [
                trace.with_name("llama-tokenize"),
                "-m",
                args.gguf,
                "-f",
                text,
                "--no-parse-special",
                "--ids",
                "--show-count",
            ],
            text=True,
        )
        count = int(report.rsplit("Total number of tokens:", 1)[1].strip())
        doc = gemma_metadata(args.gguf, info)
        args.output.mkdir(parents=True)
        metadata = args.output / "model.json"
        metadata.write_text(json.dumps(doc, indent=2) + "\n")
        common.extend(
            [
                "--preset",
                args.preset,
                "--model-sha256",
                info["sha256"],
                "--metadata-json",
                metadata,
                "--calibration-token-count",
                str(count),
                "--runtime-id",
                "headwisekv",
                "--gpu-id",
                os.getenv("CUDA_VISIBLE_DEVICES", "0"),
                "--ctx",
                "131072",
                "--n-positions",
                "256",
                "--eval-start",
                "98304",
                "--seed",
                "20260723",
            ]
        )
    elif os.getenv("CALIBRATION_MODE", "sampled") == "sampled":
        calibrator = "sampled.py"
        common.extend(["--preset", args.preset])
    elif key in ("9b", "27b") and os.getenv("CALIBRATION_MODE") == "reference":
        calibrator = "calibrate_" + args.preset.replace("-", "_") + ".py"
    else:
        parser.error("use sampled for Qwen, or reference for dense Qwen")
    subprocess.run(
        [sys.executable, ROOT / "calibration" / calibrator, *common, *args.extra],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
