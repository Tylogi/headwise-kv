"""Shared llama-server configuration for quality and single-GPU systems runs."""

import argparse
import hashlib
import json
import os
import shlex
import subprocess
import tempfile
from pathlib import Path

from quality import longmemeval_protocol as lme

ROOT = Path(__file__).resolve().parent
RUNTIME = ROOT.parent / "src_runtime/llama.cpp-9a532ae-kvmemfix"
SERVER = RUNTIME / "build/bin/llama-server"
PROFILES = ROOT / "profiles"
MODELS = ("9b", "27b", "35b", "31b")
PROTOCOLS = ("quality", "systems", "longmemeval")
METHODS = ("full_kv", "headwise", "adakv", "headkv_r2", "streamingllm", "duoattention")
DYNAMIC = ("adakv", "headkv_r2")
FIXED = ("streamingllm", "duoattention")
MODEL_INFO = json.loads((PROFILES / "models.json").read_text())


def verify_model(path, model):
    metadata = MODEL_INFO[model]
    if path.stat().st_size != metadata["size_bytes"]:
        raise ValueError(f"GGUF size mismatch for {metadata['display_name']}")
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            digest.update(chunk)
    if digest.hexdigest() != metadata["sha256"]:
        raise ValueError(f"expected {model} Q4_K_M with SHA-256 {metadata['sha256']}")


def read_policy(path, model):
    """Read only the two deployment variables. Never execute a policy file."""
    prefix = "GEMMA4_FULL_KV_" if model == "31b" else "QWEN35_PER_KV_"
    keys = {prefix + "HEADWISE", prefix + "WINDOWS_BY_LAYER"}
    values = {}
    for line in path.read_text().splitlines():
        key, _, value = line.partition("=")
        if key in keys:
            values[key] = value.strip().strip("'\"")
    if values.keys() != keys or values[prefix + "HEADWISE"] != "1":
        raise ValueError(f"missing {prefix} policy in {path}")
    layers, heads = {
        "9b": (range(3, 32, 4), 4),
        "27b": (range(3, 64, 4), 4),
        "35b": (range(3, 40, 4), 2),
        "31b": (range(5, 60, 6), 4),
    }[model]
    rows = values[prefix + "WINDOWS_BY_LAYER"].split(";")
    for layer, row in zip(layers, rows, strict=True):
        index, windows = row.split(":")
        entries = windows.split(",")
        if int(index) != layer or len(entries) != heads or not all(w.isdecimal() for w in entries):
            raise ValueError(f"invalid {model} policy at layer {layer}")
    return values


def slot_size(requested):
    return (requested + 255) // 256 * 256


def quality_budget(context):
    """Mean number of resident positions per KV head in the 27B quality policy."""
    env = read_policy(PROFILES / "27b/quality.env", "27b")
    table = env["QWEN35_PER_KV_WINDOWS_BY_LAYER"]
    windows = [int(w) for row in table.split(";") for w in row.split(":")[1].split(",")]
    return sum(min(context, w or context) for w in windows) // len(windows)


def settings(model, method, requested, profile, work, policy=None, budget_k=None):
    """Build one method's environment and, for DuoAttention, a slot-sized role file."""
    if method not in METHODS or model not in MODELS or profile not in PROTOCOLS:
        raise ValueError("unknown model, method or profile")
    if profile == "longmemeval" and (model != "9b" or requested != lme.CONTEXT_TOKENS):
        raise ValueError("LongMemEval-S uses --model 9b with a 131072-token context")
    if method == "duoattention" and model == "27b" and profile != "systems":
        raise ValueError("the 27B DuoAttention preset requires --profile systems")
    if budget_k and (method not in DYNAMIC or model != "27b" or profile != "quality"):
        raise ValueError("--budget-k selects a 27B dynamic baseline budget for RULER")
    if policy and method != "headwise":
        raise ValueError("--policy selects a HeadWiseKV allocation")
    if model in ("31b", "35b") and (method not in METHODS[:2] or profile != "quality"):
        raise ValueError("transfer experiments use Full-KV or HeadWiseKV with --profile quality")
    folder = PROFILES / model
    # LongMemEval-S shares the 9B throughput allocation and uses a longer decode.
    allocation = "systems" if profile == "longmemeval" else profile
    if method in ("full_kv", "headwise"):
        env = {}
        if model in ("9b", "27b"):
            env.update(QWEN35_FAST_KQ_MASK="1", QWEN35_DEDUP_KQ_MASK="1")
        if method == "headwise":
            env.update(read_policy(policy or folder / f"{allocation}.env", model))
        return env

    if model == "9b" and profile == "quality":
        raise ValueError("9B baselines use --profile systems or --profile longmemeval")
    slot = slot_size(requested)
    if model == "27b" and profile == "quality" and slot != 131328:
        raise ValueError("the 27B downstream baselines use a 128K server with a guard token")
    layers = range(3, 32 if model == "9b" else 64, 4)
    capacity = (
        70400
        if model == "9b"
        else (91648 if profile == "systems" else quality_budget((budget_k or 128) * 1024))
    )
    env = {
        "KV_BASELINE": "headkv" if method == "headkv_r2" else method,
        "KV_BASELINE_LAYERS": ",".join(map(str, layers)),
        "KV_BASELINE_PHYSICAL": "1",
        "KV_BASELINE_DECODE_RESERVE": str(
            lme.MAX_ANSWER_TOKENS if profile == "longmemeval" else 128
        ),
    }
    if method in DYNAMIC:
        env.update(KV_BASE_CAPACITY=str(capacity), KV_BASELINE_KERNEL="7")
        if method == "adakv":
            env.update(KV_BASELINE_WINDOW="32", ADAKV_ALPHA="0.2")
        else:
            env.update(
                KV_BASELINE_WINDOW="8",
                HEADKV_BETA="1.1",
                HEADKV_BASE_CAPACITY=str(capacity // (4 if model == "9b" else 6)),
                HEADKV_SCORES_FILE=str(folder / "headkv_scores.json"),
            )
    elif method == "streamingllm":
        recent = min(capacity, slot - 512) - 4
        if recent <= 0 or (model == "27b" and recent != capacity - 4):
            raise ValueError("slot too small for the StreamingLLM cache")
        env.update(STREAMINGLLM_SINK_SIZE="4", STREAMINGLLM_RECENT_SIZE=str(recent))
    else:
        role = json.loads((folder / "duo_systems.json").read_text())
        role["context_size"] = slot
        if model == "9b":
            role["recent_size"] = min(role["recent_size"], slot - 512 - role["sink_size"])
        if role["recent_size"] <= 0 or role["recent_size"] + role["sink_size"] > slot - 512:
            raise ValueError("slot too small for DuoAttention")
        path = work / "duo.json"
        path.write_text(json.dumps(role, indent=2) + "\n")
        env["DUOATTENTION_PROFILE"] = str(path.resolve())
    return {"QWEN35_" + key: value for key, value in env.items()}


def environment(overrides, gpu=None):
    prefixes = ("QWEN35_", "QWEN3_", "QWEN35BLOCK_", "GEMMA4_", "LLAMA_ARG_")
    env = {k: v for k, v in os.environ.items() if not k.startswith(prefixes)}
    if gpu is not None:
        env.update(CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=gpu)
    env.update(overrides)
    return env


def command(server, gguf, requested, port, profile="systems"):
    return [
        str(server),
        "-m",
        str(gguf),
        "-c",
        str(requested),
        "-ngl",
        "999",
        "-fa",
        "on",
        "-ctk",
        "f16",
        "-ctv",
        "f16",
        "-fit",
        "off",
        "-b",
        "1536" if profile == "longmemeval" else "2048",
        "-ub",
        "512",
        "-t",
        "16",
        "-tb",
        "32",
        "--threads-http",
        "8",
        "--parallel",
        "1",
        "--slots",
        "--cache-ram",
        "0",
        "--cache-reuse",
        "0",
        "--no-cache-idle-slots",
        *(["--no-cache-prompt"] if profile == "longmemeval" else []),
        "--ctx-checkpoints",
        "0",
        "--checkpoint-every-n-tokens",
        "-1",
        "--no-context-shift",
        "--no-warmup",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", type=Path, default=SERVER)
    parser.add_argument("--gguf", required=True, type=Path)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--profile", choices=PROTOCOLS, default="quality")
    parser.add_argument(
        "--budget-k",
        type=int,
        choices=(4, 8, 16, 32, 64, 128),
        help="27B AdaKV or HeadKV-R2 RULER context in K",
    )
    parser.add_argument("--policy", type=Path, help="override the HeadWiseKV allocation")
    parser.add_argument(
        "--headkv-control",
        type=Path,
        help="HeadKV-R2 calibration control file, used with --method full_kv",
    )
    parser.add_argument("--headkv-scores", type=Path, help="custom HeadKV-R2 score file")
    parser.add_argument("--slot-dir", type=Path, help="directory for LoCoMo prefix snapshots")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--ctx", type=int, help="llama-server -c, in tokens")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--verify-model", action="store_true")
    parser.add_argument("extra", nargs=argparse.REMAINDER, help="extra server options after --")
    args = parser.parse_args()
    if args.verify_model:
        verify_model(args.gguf, args.model)
    requested = args.ctx or (131073 if args.model == "27b" else 131072)
    with tempfile.TemporaryDirectory() as tmp:
        try:
            opts = settings(
                args.model,
                args.method,
                requested,
                args.profile,
                Path(tmp),
                args.policy,
                args.budget_k,
            )
        except ValueError as exc:
            parser.error(str(exc))
        if args.headkv_control:
            if args.method != "full_kv" or args.model not in ("9b", "27b"):
                parser.error("--headkv-control requires 9b or 27b Full-KV")
            opts["QWEN35_HEADKV_CALIBRATION_CONTROL"] = str(args.headkv_control.resolve())
            opts["QWEN35_KV_BASELINE_LAYERS"] = ",".join(
                map(str, range(3, 32 if args.model == "9b" else 64, 4))
            )
        if args.headkv_scores:
            if args.method != "headkv_r2":
                parser.error("--headkv-scores requires --method headkv_r2")
            opts["QWEN35_HEADKV_SCORES_FILE"] = str(args.headkv_scores.resolve())
        cmd = command(args.server, args.gguf, requested, args.port, args.profile)
        cmd += ["--alias", args.model, "--jinja", "--reasoning", "off"]
        if args.slot_dir:
            if args.method in DYNAMIC:
                parser.error("run AdaKV and HeadKV-R2 with a fresh prefill for each question")
            if args.method in FIXED:
                opts["QWEN35_KV_BASELINE_PREFIX_REUSE"] = "1"
            if not args.dry_run:
                args.slot_dir.mkdir(parents=True, exist_ok=True)
            cmd += ["--slot-save-path", str(args.slot_dir.resolve())]
        cmd += args.extra[1:] if args.extra[:1] == ["--"] else args.extra
        if args.dry_run:
            print(shlex.join([f"{k}={v}" for k, v in opts.items()] + cmd))
            if args.method == "duoattention":
                print((Path(tmp) / "duo.json").read_text())
            return
        subprocess.run(cmd, check=True, env=environment(opts))


if __name__ == "__main__":
    main()
