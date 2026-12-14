#!/usr/bin/env python3
"""Run the HeadKV R2 calibration protocol against a llama-server."""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import string
import sys
import time
import urllib.error
import urllib.request


DEFAULT_LAYERS = 65
DEFAULT_HEADS = 24
ACTIVE_LAYERS = tuple(range(3, 64, 4))
# Map (layers, query heads) to the per-query capacity at the 128K systems budget.
GEOMETRIES = {(65, 24): 15274, (32, 16): 17600}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def atomic_write_json(path: Path, payload: object) -> None:
    atomic_write_text(path, json.dumps(payload, ensure_ascii=False, indent=2) + "\n")


def append_jsonl(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                if line_number == sum(1 for _ in path.open(encoding="utf-8")):
                    break
                raise
            if isinstance(row, dict):
                rows.append(row)
    return rows


def normalize_answer(text: str) -> str:
    text = text.lower()
    text = "".join(character for character in text if character not in set(string.punctuation))
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def qa_f1_score(prediction: str, ground_truth: str) -> float:
    prediction_tokens = normalize_answer(prediction).split()
    ground_truth_tokens = normalize_answer(ground_truth).split()
    if not prediction_tokens or not ground_truth_tokens:
        return float(prediction_tokens == ground_truth_tokens)
    common = Counter(prediction_tokens) & Counter(ground_truth_tokens)
    count = sum(common.values())
    if count == 0:
        return 0.0
    precision = count / len(prediction_tokens)
    recall = count / len(ground_truth_tokens)
    return 2 * precision * recall / (precision + recall)


def rounded_linspace(start: int, stop: int, count: int) -> list[int]:
    if count < 2:
        raise ValueError("count must be at least two")
    step = (stop - start) / (count - 1)
    return [round(start + index * step) for index in range(count)]


def find_needle_span(prompt_tokens: list[int], needle_tokens: list[int]) -> tuple[int, int, float, bool]:
    if not needle_tokens or len(needle_tokens) > len(prompt_tokens):
        raise ValueError("needle tokens do not fit in the prompt")
    width = len(needle_tokens)
    for start in range(len(prompt_tokens) - width + 1):
        if prompt_tokens[start : start + width] == needle_tokens:
            return start, start + width, 1.0, True

    needle_set = set(needle_tokens)
    best_start = 0
    best_overlap = -1.0
    for start in range(len(prompt_tokens) - width + 1):
        overlap = len(set(prompt_tokens[start : start + width]) & needle_set) / len(needle_set)
        if overlap >= best_overlap:
            best_start = start
            best_overlap = overlap
    return best_start, best_start + width, best_overlap, False


def insert_needle_tokens(
    context_tokens: list[int],
    needle_tokens: list[int],
    depth_percent: int,
    target_length: int,
    final_buffer: int,
    period_tokens: set[int],
) -> tuple[list[int], int]:
    usable = target_length - final_buffer
    if usable <= len(needle_tokens):
        raise ValueError("target context is too short for the needle and final buffer")
    context_tokens = context_tokens[:target_length]
    if len(context_tokens) + len(needle_tokens) > usable:
        context_tokens = context_tokens[: usable - len(needle_tokens)]
    if depth_percent == 100:
        insertion = len(context_tokens)
    else:
        insertion = int(len(context_tokens) * depth_percent / 100)
        while insertion > 0 and context_tokens[insertion - 1] not in period_tokens:
            insertion -= 1
    return context_tokens[:insertion] + needle_tokens + context_tokens[insertion:], insertion


def aggregate_scores(rows: list[dict], score_count: int) -> tuple[list[float], list[dict]]:
    accepted = [row for row in rows if row.get("accepted") is True]
    if not accepted:
        return [], []
    totals = [0.0] * score_count
    for row in accepted:
        scores = row.get("head_scores")
        if not isinstance(scores, list) or len(scores) != score_count:
            raise ValueError(f"sample {row.get('sample_id')} has an invalid score vector")
        for index, value in enumerate(scores):
            totals[index] += float(value)
    return [value / len(accepted) for value in totals], accepted


def allocate_headkv_capacities(
    layer_scores: list[list[float]], layer: int, base_old: int, beta: float
) -> list[int]:
    if beta <= 1 or base_old < 0 or not layer_scores:
        raise ValueError("invalid HeadKV allocation inputs")
    total = sum(max(0.0, score) for scores in layer_scores for score in scores)
    if total <= 0:
        raise ValueError("HeadKV scores sum to zero")
    heads = len(layer_scores[0])
    pooled_per_head = math.floor(base_old / beta)
    pool = pooled_per_head * len(layer_scores) * heads
    minimum = base_old - pooled_per_head
    return [round(minimum + max(0.0, score) / total * pool) for score in layer_scores[layer]]


class LlamaServer:
    def __init__(self, base_url: str, timeout: float, attempts: int):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.attempts = attempts

    def post(self, endpoint: str, payload: object, timeout: float | None = None) -> dict:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        request = urllib.request.Request(
            self.base_url + endpoint,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        last_error = None
        for attempt in range(1, self.attempts + 1):
            try:
                with urllib.request.urlopen(request, timeout=timeout or self.timeout) as response:
                    result = json.loads(response.read().decode("utf-8"))
                if not isinstance(result, dict):
                    raise RuntimeError(f"{endpoint} returned non-object JSON")
                return result
            except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as error:
                last_error = error
                if attempt == self.attempts:
                    break
                time.sleep(min(30, 2 ** attempt))
        raise RuntimeError(f"{endpoint} failed after {self.attempts} attempts: {last_error}")

    def tokenize(self, content: str, add_special: bool) -> list[int]:
        result = self.post(
            "/tokenize",
            {"content": content, "add_special": add_special, "parse_special": True},
            timeout=min(self.timeout, 600),
        )
        tokens = result.get("tokens")
        if not isinstance(tokens, list) or not all(isinstance(token, int) for token in tokens):
            raise RuntimeError("/tokenize returned invalid tokens")
        return tokens

    def detokenize(self, tokens: list[int]) -> str:
        result = self.post("/detokenize", {"tokens": tokens}, timeout=min(self.timeout, 600))
        content = result.get("content")
        if not isinstance(content, str):
            raise RuntimeError("/detokenize returned invalid content")
        return content

    def complete(self, prompt_tokens: list[int], n_predict: int, seed: int) -> dict:
        return self.post(
            "/completion",
            {
                "prompt": prompt_tokens,
                "n_predict": n_predict,
                "temperature": 0,
                "top_p": 1,
                "top_k": 1,
                "seed": seed,
                "stop": ["\n"],
                "stream": False,
                "cache_prompt": False,
            },
        )


def predicted_tokens(response: dict) -> int:
    candidates = [
        response.get("tokens_predicted"),
        response.get("timings", {}).get("predicted_n") if isinstance(response.get("timings"), dict) else None,
    ]
    for value in candidates:
        if isinstance(value, int) and value >= 0:
            return value
    raise RuntimeError("completion response did not report the generated token count")


def write_control(path: Path, sample_id: str, start: int, end: int, output: Path) -> None:
    fields = {
        "sample_id": sample_id,
        "needle_start": str(start),
        "needle_end": str(end),
        "output": str(output.resolve()),
    }
    for key, value in fields.items():
        if "\n" in value or "\r" in value:
            raise ValueError(f"invalid control value for {key}")
    atomic_write_text(path, "".join(f"{key}={value}\n" for key, value in fields.items()))


def wait_for_calibration(path: Path, sample_id: str, steps: int, timeout: float = 60) -> dict:
    deadline = time.monotonic() + timeout
    last = None
    while time.monotonic() < deadline:
        try:
            last = json.loads(path.read_text(encoding="utf-8"))
        except (FileNotFoundError, json.JSONDecodeError):
            time.sleep(0.1)
            continue
        if last.get("sample_id") == sample_id and last.get("decode_steps") == steps:
            return last
        time.sleep(0.1)
    raise RuntimeError(f"calibration output did not reach {steps} steps: {last}")


def build_context_source(directory: Path, minimum_words: int) -> str:
    files = sorted(directory.glob("*.txt"))
    if not files:
        raise FileNotFoundError(f"no haystack text files in {directory}")
    unit = "".join(path.read_text(encoding="utf-8") for path in files)
    words = len(unit.split())
    if words == 0:
        raise ValueError(f"empty haystack in {directory}")
    return unit * math.ceil(minimum_words / words)


def extract_content(response: dict) -> str:
    content = response.get("content")
    if not isinstance(content, str):
        raise RuntimeError("completion response did not contain text")
    return content.strip()


def update_outputs(work_dir: Path, rows: list[dict], expected_scores: int, total_samples: int) -> None:
    scores, accepted = aggregate_scores(rows, expected_scores)
    complete = {row.get("sample_id") for row in rows if row.get("status") == "complete"}
    if scores:
        atomic_write_text(
            work_dir / "headkv_scores.json",
            json.dumps(scores, separators=(",", ":")) + "\n",
        )
        (layers, heads), capacity = next(
            (shape, base) for shape, base in GEOMETRIES.items()
            if shape[0] * shape[1] == expected_scores
        )
        full_layers = list(range(3, layers, 4))
        active = [scores[layer * heads:(layer + 1) * heads] for layer in full_layers]
        capacities = {
            str(beta): [
                allocate_headkv_capacities(active, layer, capacity, beta)
                for layer in range(len(active))
            ]
            for beta in (1.005, 1.01, 1.1, 1.2, 1.5, 2.0, 5.0, 10.0)
        }
        atomic_write_json(
            work_dir / "headkv_scores.meta.json",
            {
                "method": "HeadKV R2",
                "score_layout": f"layer-major query-head scores, {layers}x{heads}",
                "active_full_attention_layers": full_layers,
                "accepted_samples": len(accepted),
                "completed_samples": len(complete),
                "total_samples": total_samples,
                "acceptance_rule": "official qa_f1_score > 0.5",
                "beta_sweep": [1.005, 1.01, 1.1, 1.2, 1.5, 2.0, 5.0, 10.0],
                "capacity_reference_base": capacity,
                "headkv_observation_window": 8,
                "capacity_reference": capacities,
                "updated_at": utc_now(),
            },
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--control-path", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--haystack-dir", type=Path, required=True)
    parser.add_argument("--min-context", type=int, default=1000)
    parser.add_argument("--max-context", type=int, default=128000)
    parser.add_argument("--context-intervals", type=int, default=5)
    parser.add_argument("--depth-intervals", type=int, default=10)
    parser.add_argument("--final-buffer", type=int, default=200)
    parser.add_argument("--layers", type=int, default=DEFAULT_LAYERS)
    parser.add_argument("--heads", type=int, default=DEFAULT_HEADS)
    parser.add_argument("--timeout", type=float, default=3600)
    parser.add_argument("--attempts", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    requested_geometry = (args.layers, args.heads)
    if requested_geometry not in GEOMETRIES:
        raise ValueError("expected --layers 65 --heads 24 (27B) or --layers 32 --heads 16 (9B)")
    args.work_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = args.work_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    records_path = args.work_dir / "samples.jsonl"
    failure_path = args.work_dir / "failures.jsonl"
    rows = load_jsonl(records_path)
    completed = {row["sample_id"]: row for row in rows if row.get("status") == "complete"}

    needles_path = args.haystack_dir / "needles.jsonl"
    needles = [json.loads(line) for line in needles_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    lengths = rounded_linspace(args.min_context, args.max_context, args.context_intervals)
    depths = rounded_linspace(0, 100, args.depth_intervals)
    total_samples = len(needles) * len(lengths) * len(depths)
    if total_samples != 100:
        raise ValueError(f"HeadKV R2 protocol requires 100 examples, got {total_samples}")

    server = LlamaServer(args.base_url, args.timeout, args.attempts)
    period_tokens = set(server.tokenize(".", add_special=False))
    if not period_tokens:
        raise RuntimeError("the tokenizer produced no period token")

    atomic_write_json(
        args.work_dir / "run_config.json",
        {
            "protocol": "HeadKV R2",
            "upstream_examples": 2,
            "context_lengths": lengths,
            "depth_percents": depths,
            "context_adaptation": "model maximum training/runtime length set to 128000 tokens",
            "final_context_length_buffer": args.final_buffer,
            "generation": {"temperature": 0, "top_p": 1, "top_k": 1, "stop": ["\\n"]},
            "score_shape": [args.layers, args.heads],
            "created_at": utc_now(),
        },
    )

    expected_scores = args.layers * args.heads
    for needle_index, needle in enumerate(needles):
        source_text = build_context_source(args.haystack_dir / f"part{needle_index}", args.max_context)
        source_tokens = server.tokenize(source_text, add_special=False)
        needle_tokens = server.tokenize(needle["needle"], add_special=False)
        real_needle_tokens = server.tokenize(needle["real_needle"], add_special=False)
        answer_tokens = server.tokenize(needle["answer"], add_special=False)
        if not answer_tokens:
            raise RuntimeError(f"needle {needle_index} has an empty answer")
        for context_length in lengths:
            for depth in depths:
                sample_id = f"n{needle_index}_l{context_length}_d{depth}"
                if sample_id in completed:
                    continue
                state = {
                    "status": "running",
                    "sample_id": sample_id,
                    "completed": len(completed),
                    "accepted": sum(row.get("accepted") is True for row in completed.values()),
                    "total": total_samples,
                    "updated_at": utc_now(),
                }
                atomic_write_json(args.work_dir / "state.json", state)
                started = time.perf_counter()
                try:
                    inserted, insertion = insert_needle_tokens(
                        source_tokens,
                        needle_tokens,
                        depth,
                        context_length,
                        args.final_buffer,
                        period_tokens,
                    )
                    context = server.detokenize(inserted)
                    template = f"Based on the content of the book, Question: {needle['question']}\nAnswer:"
                    prompt_tokens = server.tokenize(context + template, add_special=True)
                    span_start, span_end, overlap, exact = find_needle_span(prompt_tokens, real_needle_tokens)
                    calibration_path = raw_dir / f"{sample_id}.json"
                    calibration_path.unlink(missing_ok=True)
                    write_control(args.control_path, sample_id, span_start, span_end, calibration_path)
                    response = server.complete(prompt_tokens, len(answer_tokens), args.seed)
                    generated = predicted_tokens(response)
                    calibration = wait_for_calibration(calibration_path, sample_id, generated)
                    scores = calibration.get("scores")
                    if not isinstance(scores, list) or len(scores) != expected_scores:
                        raise RuntimeError(f"calibration returned {len(scores) if isinstance(scores, list) else 'invalid'} scores")
                    if calibration.get("prompt_tokens") != len(prompt_tokens):
                        raise RuntimeError("calibration prompt token count mismatch")
                    if calibration.get("needle_start") != span_start or calibration.get("needle_end") != span_end:
                        raise RuntimeError("calibration needle span mismatch")
                    content = extract_content(response)
                    f1 = qa_f1_score(content, needle["answer"])
                    row = {
                        "status": "complete",
                        "sample_id": sample_id,
                        "needle_index": needle_index,
                        "context_length": context_length,
                        "depth_percent": depth,
                        "prompt_tokens": len(prompt_tokens),
                        "needle_start": span_start,
                        "needle_end": span_end,
                        "needle_token_count": span_end - span_start,
                        "needle_exact_match": exact,
                        "needle_overlap": overlap,
                        "insertion_token": insertion,
                        "answer": needle["answer"],
                        "response": content,
                        "qa_f1": f1,
                        "accepted": f1 > 0.5,
                        "tokens_predicted": generated,
                        "decode_steps": calibration.get("decode_steps"),
                        "duration_s": round(time.perf_counter() - started, 3),
                        "head_scores": [float(value) for value in scores],
                        "completed_at": utc_now(),
                    }
                    append_jsonl(records_path, row)
                    rows.append(row)
                    completed[sample_id] = row
                    update_outputs(args.work_dir, rows, expected_scores, total_samples)
                    print(
                        f"sample={sample_id} f1={f1:.4f} accepted={int(f1 > 0.5)} "
                        f"prompt={len(prompt_tokens)} generated={generated} "
                        f"progress={len(completed)}/{total_samples}",
                        flush=True,
                    )
                except Exception as error:
                    failure = {
                        "sample_id": sample_id,
                        "error_type": type(error).__name__,
                        "error": str(error),
                        "failed_at": utc_now(),
                    }
                    append_jsonl(failure_path, failure)
                    atomic_write_json(
                        args.work_dir / "state.json",
                        {
                            "status": "error",
                            "sample_id": sample_id,
                            "completed": len(completed),
                            "total": total_samples,
                            **failure,
                        },
                    )
                    raise

    update_outputs(args.work_dir, rows, expected_scores, total_samples)
    accepted_count = sum(row.get("accepted") is True for row in completed.values())
    if len(completed) != total_samples or accepted_count == 0:
        raise RuntimeError(f"incomplete calibration: completed={len(completed)} accepted={accepted_count}")
    atomic_write_json(
        args.work_dir / "state.json",
        {
            "status": "complete",
            "completed": len(completed),
            "accepted": accepted_count,
            "total": total_samples,
            "score_file": str((args.work_dir / "headkv_scores.json").resolve()),
            "completed_at": utc_now(),
        },
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        raise
