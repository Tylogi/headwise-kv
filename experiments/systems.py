"""Plan, measure and pool the Qwen single-GPU systems experiments."""

import argparse
import csv
import json
import math
import re
import socket
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import defaultdict
from pathlib import Path

from runtime import (
    DYNAMIC,
    FIXED,
    METHODS,
    ROOT,
    SERVER,
    command,
    environment,
    settings,
    slot_size,
    verify_model,
)

LENGTHS = (8, 16, 32, 64, 96, 112, 128)
FIELDS = "model method context repeat status prompt_tokens prefill_ms decode_steps decode_ms peak_mib".split()
SUMMARY = "model method context status n_success n_oom prefill_tok_s decode_tok_s peak_mib".split()
OOM = re.compile(
    r"CUDA_ERROR_OUT_OF_MEMORY|CUDA error: out of memory|cudaMalloc.*out of memory", re.I
)
CLIENT = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def plan(model, methods, lengths, repeats):
    # The paired 27B runs alternate the leading method by length and repetition.
    reversed_pair = list(methods)
    if model == "27b" and "full_kv" in methods and "headwise" in methods:
        i, j = methods.index("full_kv"), methods.index("headwise")
        reversed_pair[i], reversed_pair[j] = methods[j], methods[i]
    for repeat in range(1, repeats + 1):
        for index, k in enumerate(lengths):
            order = methods if (index + repeat) % 2 else reversed_pair
            for method in order:
                if model == "27b" and (
                    (method == "streamingllm" and k < 96) or (method == "duoattention" and k < 32)
                ):
                    continue
                yield dict(model=model, method=method, context=k * 1024, repeat=repeat)


def geometry(model, context):
    # The server reserves a guard token and rounds allocated slots up to 256.
    requested = context + int(model == "27b")
    return requested, requested - 129


def aggregate(rows, repeats):
    groups = defaultdict(dict)
    for row in rows:
        model, method = row["model"], row["method"]
        context, repeat = int(row["context"]), int(row["repeat"])
        key = model, method, context
        if model not in ("9b", "27b") or method not in METHODS or context <= 129:
            raise ValueError(f"unknown point {key}")
        if repeat in groups[key]:
            raise ValueError(f"duplicate run {key} repeat {repeat}")
        if row["status"] == "ok":
            if (
                int(row["prompt_tokens"]) != geometry(model, context)[1]
                or int(row["decode_steps"]) != 127
            ):
                raise ValueError(f"token count mismatch at {key}")
            for name in ("prefill_ms", "decode_ms", "peak_mib"):
                v = float(row[name])
                if not math.isfinite(v) or v <= 0:
                    raise ValueError(f"invalid {name} at {key}")
        elif row["status"] not in ("startup_oom", "request_oom"):
            raise ValueError(f"unexpected status at {key}")
        groups[key][repeat] = row
    if not groups:
        raise ValueError("empty measurements")
    for key, runs in groups.items():
        if set(runs) != set(range(1, repeats + 1)):
            raise ValueError(f"incomplete repetitions at {key}")
        good = [r for r in runs.values() if r["status"] == "ok"]
        if not good:
            yield (*key, "oom", 0, repeats, "", "", "")
        elif len(good) != repeats:
            yield (*key, "mixed", len(good), repeats - len(good), "", "", "")
        else:

            def pooled(tokens, duration):
                return (
                    sum(int(r[tokens]) for r in good) * 1000 / sum(float(r[duration]) for r in good)
                )

            yield (
                *key,
                "ok",
                repeats,
                0,
                pooled("prompt_tokens", "prefill_ms"),
                pooled("decode_steps", "decode_ms"),
                statistics.median(float(r["peak_mib"]) for r in good),
            )


def request(url, payload=None, timeout=10):
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(url, data, {"Content-Type": "application/json"})
    return CLIENT.open(req, timeout=timeout)


def completion(url, n):
    with request(
        url + "/tokenize",
        {"content": " hello" * n, "add_special": False, "parse_special": True},
        timeout=120,
    ) as response:
        tokens = json.load(response)["tokens"]
    if len(tokens) != n or len(set(tokens)) != 1:
        raise ValueError("unexpected prompt tokenization")
    payload = dict(
        prompt=tokens,
        n_predict=128,
        temperature=0,
        top_k=1,
        top_p=1,
        min_p=0,
        seed=42,
        ignore_eos=True,
        cache_prompt=False,
        n_cache_reuse=0,
        backend_sampling=False,
        return_tokens=True,
        return_progress=False,
        timings_per_token=False,
        stream=True,
    )
    output, stops = [], []
    with request(url + "/completion", payload, timeout=1800) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            event = json.loads(data)
            if "error" in event:
                raise RuntimeError(event["error"])
            output.extend(event.get("tokens", []))
            if event.get("stop"):
                stops.append(event)
    if len(stops) != 1 or len(output) != 128:
        raise ValueError("incomplete completion stream")
    final = stops[0]
    times = final["timings"]
    if (
        final["truncated"] is not False
        or final["stop_type"] != "limit"
        or final["tokens_evaluated"] != n
        or final["tokens_predicted"] != 128
        or times["cache_n"] != 0
        or times["prompt_n"] != n
        or times["predicted_n"] != 128
    ):
        raise ValueError("invalid completion length, prompt cache or stop condition")
    return dict(
        prompt_tokens=n,
        prefill_ms=times["prompt_ms"],
        decode_steps=127,
        decode_ms=times["predicted_ms"],
    ), output


def smi(gpu, query):
    return subprocess.check_output(
        ["nvidia-smi", "-i", gpu, "--query-" + query, "--format=csv,noheader,nounits"],
        text=True,
        timeout=10,
    ).strip()


def idle_gpu(index):
    uuid = smi(index, "gpu=uuid")
    if not uuid.startswith("GPU-") or "\n" in uuid:
        raise ValueError("select one GPU by index or UUID")
    deadline = time.monotonic() + 900
    while time.monotonic() < deadline:
        if smi(uuid, "compute-apps=pid"):
            raise RuntimeError("GPU is occupied, select an idle device")
        if int(smi(uuid, "gpu=temperature.gpu")) <= 55:
            return uuid
        time.sleep(2)
    raise TimeoutError("GPU temperature above 55 C")


def sample(gpu, interval, pid, stop, samples, errors):
    next_check = 0
    try:
        while not stop.is_set():
            now = time.monotonic()
            samples.append((now, int(smi(gpu, "gpu=memory.used"))))
            if now >= next_check:
                active = smi(gpu, "compute-apps=pid").splitlines()
                if set(active) - {str(pid)}:
                    raise RuntimeError("concurrent GPU workload detected")
                next_check = now + 1
            stop.wait(max(0, now + interval - time.monotonic()))
    except Exception as exc:
        errors.append(exc)


def wait_ready(proc, url, slot):
    deadline = time.monotonic() + 600
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited with code {proc.returncode}")
        try:
            with request(url + "/health") as response:
                if json.load(response)["status"] == "ok":
                    break
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            pass
        time.sleep(0.2)
    else:
        raise TimeoutError("server startup timed out")
    with request(url + "/slots") as response:
        slots = json.load(response)
    if len(slots) != 1 or slots[0]["n_ctx"] != slot:
        raise ValueError("unexpected /slots geometry")


def check_activation(method, text):
    if method == "headwise" and "HeadWiseKV policy active:" not in text:
        raise RuntimeError("missing HeadWiseKV activation marker")
    if method in DYNAMIC + FIXED:
        marker = "physical compaction" if method in DYNAMIC else "fixed physical cache"
        if f"KV baseline {marker} ready:" not in text:
            raise RuntimeError(f"missing {marker} marker")


def measure(point, args, work):
    model, method = point["model"], point["method"]
    requested, n = geometry(model, point["context"])
    overrides = settings(model, method, requested, "systems", work)
    gpu = idle_gpu(args.gpu)
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    cmd = command(args.server, args.gguf, requested, port)
    (work / "run.json").write_text(json.dumps(dict(point=point, argv=cmd, env=overrides), indent=2))
    log = work / "server.log"
    samples, errors, stop = [], [], threading.Event()
    phase, failure = "startup", None
    with log.open("x") as f:
        proc = subprocess.Popen(
            cmd, stdout=f, stderr=subprocess.STDOUT, env=environment(overrides, gpu)
        )
        monitor = threading.Thread(
            target=sample,
            args=(gpu, 0.2 if model == "9b" else 0.1, proc.pid, stop, samples, errors),
        )
        monitor.start()
        try:
            wait_ready(proc, url, slot_size(requested))
            phase = "request"
            timing, output = completion(url, n)
        except Exception as exc:
            failure = exc
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
            stop.set()
            monitor.join()
            with (work / "memory.csv").open("w", newline="") as stream:
                csv.writer(stream).writerows([("monotonic_s", "used_mib"), *samples])
    if errors:
        raise errors[0]
    text = log.read_text(errors="replace")
    if failure:
        if OOM.search(text):
            return dict(point, status=phase + "_oom")
        raise RuntimeError(f"measurement failed, see {log}") from failure
    if not samples:
        raise RuntimeError("missing GPU memory samples")
    check_activation(method, text)
    (work / "tokens.json").write_text(json.dumps(output))
    row = dict(point, status="ok", peak_mib=max(m for _, m in samples), **timing)
    for key in ("prefill_ms", "decode_ms"):
        if not math.isfinite(row[key]) or row[key] <= 0:
            raise ValueError(f"invalid {key}")
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    summary = actions.add_parser("summarize")
    summary.add_argument("csv", nargs="?", type=Path, default=ROOT / "data/systems.csv")
    run = actions.add_parser("run")
    for action in (summary, actions.add_parser("plan"), run):
        action.add_argument("--repeats", type=int, default=3)
        if action is summary:
            continue
        action.add_argument("--model", choices=("9b", "27b"), required=True)
        action.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
        action.add_argument(
            "--lengths", type=int, nargs="+", default=LENGTHS, help="context sizes in K"
        )
        if action is run:
            action.add_argument("--server", type=Path, default=SERVER)
            action.add_argument("--gguf", type=Path, required=True)
            action.add_argument("--gpu", default="0")
            action.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("repeats must be positive")
    if args.action == "summarize":
        with args.csv.open(newline="") as f:
            rows = list(aggregate(csv.DictReader(f), args.repeats))
        csv.writer(sys.stdout, lineterminator="\n").writerows([SUMMARY, *rows])
        return
    if (
        len(set(args.methods)) != len(args.methods)
        or len(set(args.lengths)) != len(args.lengths)
        or min(args.lengths) < 1
    ):
        parser.error("select unique methods and positive, unique lengths")
    jobs = list(plan(args.model, args.methods, args.lengths, args.repeats))
    if not jobs:
        parser.error("no points in this grid")
    if args.action == "plan":
        for point in jobs:
            requested, n = geometry(args.model, point["context"])
            print(
                json.dumps(
                    dict(point, server_ctx=requested, slot=slot_size(requested), prompt_tokens=n)
                )
            )
        return
    verify_model(args.gguf, args.model)
    args.out.mkdir(parents=True, exist_ok=False)
    with (args.out / "systems.csv").open("x", newline="") as f:
        writer = csv.DictWriter(f, FIELDS, lineterminator="\n")
        writer.writeheader()
        for i, point in enumerate(jobs, 1):
            where = args.out / "{method}_{context}_r{repeat}".format(**point)
            where.mkdir()
            print(f"[{i}/{len(jobs)}] {where}", flush=True)
            writer.writerow(measure(point, args, where))
            f.flush()


if __name__ == "__main__":
    main()
