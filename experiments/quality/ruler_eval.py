#!/usr/bin/env python3
"""Evaluate a pinned 40-item-per-cell NVIDIA RULER retrieval matrix.

The input tree is the model-tokenizer-specific official-code layout:
    <data_root>/<task>/<context_length>.jsonl

Each source cell contains exactly 40 rows generated with NVIDIA RULER's pinned
official code, the evaluated model's tokenizer, and seed 42.  This runner
shards by whole task-length cells and applies RULER's case-insensitive
substring score.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
import urllib.error
import urllib.request
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

TASKS = (
    "niah_single_1",
    "niah_single_2",
    "niah_multikey_1",
    "niah_multivalue",
    "niah_multiquery",
)
CONTEXTS = (4096, 8192, 16384, 32768, 65536, 131072)
SOURCE_ROWS_PER_CELL = 40
SELECTED_ROWS_PER_CELL = 40


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def midpoint_positions(source_count: int, target_count: int) -> list[int]:
    if not 0 < target_count <= source_count:
        raise ValueError(f"invalid midpoint selection {target_count}/{source_count}")
    positions = [
        min(source_count - 1, math.floor((idx + 0.5) * source_count / target_count))
        for idx in range(target_count)
    ]
    if len(set(positions)) != target_count:
        raise RuntimeError(f"midpoint selection is not unique: {positions}")
    return positions


def read_source_cell(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise TypeError(f"{path}:{line_no} is not an object")
            rows.append(value)
    if len(rows) != SOURCE_ROWS_PER_CELL:
        raise RuntimeError(f"{path}: expected {SOURCE_ROWS_PER_CELL} rows, found {len(rows)}")
    return rows


def make_item_id(task: str, context: int, source_position: int, row: dict[str, Any]) -> str:
    source_index = row.get("index", source_position)
    return f"{task}:{context}:pos{source_position}:idx{source_index}"


def load_matrix(data_root: Path) -> tuple[list[dict[str, Any]], dict[str, str]]:
    positions = midpoint_positions(SOURCE_ROWS_PER_CELL, SELECTED_ROWS_PER_CELL)
    selected: list[dict[str, Any]] = []
    source_hashes: dict[str, str] = {}
    for task in TASKS:
        for context in CONTEXTS:
            path = data_root / task / f"{context}.jsonl"
            if not path.is_file():
                raise FileNotFoundError(path)
            source_hashes[str(path.relative_to(data_root))] = sha256_file(path)
            rows = read_source_cell(path)
            for selected_rank, source_position in enumerate(positions):
                row = rows[source_position]
                if str(row.get("task", task)) != task:
                    raise RuntimeError(f"{path}: task mismatch at row {source_position}")
                if not isinstance(row.get("input"), str) or not row["input"]:
                    raise RuntimeError(f"{path}: missing input at row {source_position}")
                outputs = row.get("outputs")
                if not isinstance(outputs, list) or not outputs:
                    raise RuntimeError(f"{path}: missing outputs at row {source_position}")
                answer_prefix = row.get("answer_prefix", row.get("gen_prefix", ""))
                if not isinstance(answer_prefix, str):
                    raise RuntimeError(
                        f"{path}: answer prefix is not text at row {source_position}"
                    )
                item = {
                    "item_id": make_item_id(task, context, source_position, row),
                    "task": task,
                    "context": context,
                    "selected_rank": selected_rank,
                    "source_position": source_position,
                    "source_index": row.get("index"),
                    "declared_length": row.get("length"),
                    "length_w_model_temp": row.get("length_w_model_temp"),
                    "input": row["input"],
                    "answer_prefix": answer_prefix,
                    "outputs": [str(value) for value in outputs],
                }
                selected.append(item)
    expected = len(TASKS) * len(CONTEXTS) * SELECTED_ROWS_PER_CELL
    if len(selected) != expected:
        raise RuntimeError(f"matrix size mismatch: {len(selected)} != {expected}")
    return selected, source_hashes


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as error:
                raise RuntimeError(f"invalid JSONL at {path}:{line_no}: {error}") from error
            if not isinstance(value, dict):
                raise TypeError(f"{path}:{line_no} is not an object")
            rows.append(value)
    return rows


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        handle.flush()


def chat_url(base_url: str) -> str:
    base = base_url.rstrip("/")
    if base.endswith("/chat/completions"):
        return base
    if base.endswith("/v1"):
        return f"{base}/chat/completions"
    return f"{base}/v1/chat/completions"


def post_json(url: str, payload: dict[str, Any], timeout_s: int) -> dict[str, Any]:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout_s) as response:
        value = json.loads(response.read().decode("utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"non-object response from {url}")
    return value


def score_prediction(prediction: str, outputs: list[str]) -> float:
    lowered = prediction.strip().lower()
    return sum(1.0 if output.lower() in lowered else 0.0 for output in outputs) / len(outputs)


def latest_successes(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    successes: dict[str, dict[str, Any]] = {}
    for row in rows:
        if row.get("status") == "ok":
            successes[str(row["item_id"])] = row
    return successes


def make_summary(
    *,
    all_items: list[dict[str, Any]],
    assigned_items: list[dict[str, Any]],
    result_rows: list[dict[str, Any]],
    shard_index: int,
    shard_count: int,
) -> dict[str, Any]:
    successes = latest_successes(result_rows)
    errors = [row for row in result_rows if row.get("status") != "ok"]
    assigned_ids = {str(item["item_id"]) for item in assigned_items}
    valid = [row for item_id, row in successes.items() if item_id in assigned_ids]
    by_cell: dict[tuple[str, int], list[float]] = defaultdict(list)
    for row in valid:
        by_cell[(str(row["task"]), int(row["context"]))].append(float(row["score"]))
    cell_rows = []
    for (task, context), scores in sorted(by_cell.items()):
        cell_rows.append(
            {
                "task": task,
                "context": context,
                "valid": len(scores),
                "score_mean": sum(scores) / len(scores),
            }
        )
    return {
        "schema_version": 1,
        "updated_at": utc_now(),
        "benchmark": "NVIDIA RULER v1 retrieval subset",
        "tasks": list(TASKS),
        "contexts": list(CONTEXTS),
        "source_rows_per_cell": SOURCE_ROWS_PER_CELL,
        "selected_rows_per_cell": SELECTED_ROWS_PER_CELL,
        "selection": "all 40 model-tokenizer-specific official-code rows",
        "selection_positions": midpoint_positions(SOURCE_ROWS_PER_CELL, SELECTED_ROWS_PER_CELL),
        "matrix_total": len(all_items),
        "shard_index": shard_index,
        "shard_count": shard_count,
        "assigned_total": len(assigned_items),
        "valid_total": len(valid),
        "pending_total": len(assigned_items) - len(valid),
        "error_attempts": len(errors),
        "score_mean": (sum(float(row["score"]) for row in valid) / len(valid) if valid else None),
        "cells": cell_rows,
    }


def atomic_write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--out-jsonl", type=Path, required=True)
    parser.add_argument("--summary-json", type=Path, required=True)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--method", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--timeout-s", type=int, default=1800)
    parser.add_argument("--max-attempts", type=int, default=3)
    parser.add_argument("--max-items", type=int, default=0)
    parser.add_argument(
        "--max-items-per-cell",
        type=int,
        default=0,
        help="Keep at most N rows from every selected task/context cell.",
    )
    parser.add_argument(
        "--only-context",
        type=int,
        action="append",
        choices=CONTEXTS,
        default=[],
        help="Restrict assigned cells to one or more context lengths (smoke testing).",
    )
    parser.add_argument(
        "--only-task",
        action="append",
        choices=TASKS,
        default=[],
        help="Restrict assigned cells to one or more tasks (smoke testing).",
    )
    args = parser.parse_args()

    if not 0 <= args.shard_index < args.shard_count:
        parser.error("--shard-index must be in [0, shard-count)")

    items, source_hashes = load_matrix(args.data_root)
    cell_order = {
        (task, context): index
        for index, (task, context) in enumerate(
            (task, context) for task in TASKS for context in CONTEXTS
        )
    }
    assigned = [
        item
        for item in items
        if cell_order[(item["task"], item["context"])] % args.shard_count == args.shard_index
    ]
    if args.only_context:
        allowed_contexts = set(args.only_context)
        assigned = [item for item in assigned if item["context"] in allowed_contexts]
    if args.only_task:
        allowed_tasks = set(args.only_task)
        assigned = [item for item in assigned if item["task"] in allowed_tasks]
    if args.max_items_per_cell:
        cell_counts: dict[tuple[str, int], int] = defaultdict(int)
        limited = []
        for item in assigned:
            cell = (str(item["task"]), int(item["context"]))
            if cell_counts[cell] >= args.max_items_per_cell:
                continue
            limited.append(item)
            cell_counts[cell] += 1
        assigned = limited
    if args.max_items:
        assigned = assigned[: args.max_items]

    existing = read_jsonl(args.out_jsonl)
    successes = latest_successes(existing)
    if any(
        row["model"] != args.model or row["method"] != args.method for row in successes.values()
    ):
        raise RuntimeError("RULER output contains a different model or method")
    pending = [item for item in assigned if item["item_id"] not in successes]
    contract = {
        "schema_version": 1,
        "created_at": utc_now(),
        "method": args.method,
        "model": args.model,
        "base_url": args.base_url,
        "temperature": 0.0,
        "top_p": 1.0,
        "top_k": 1,
        "seed": 42,
        "n_predict": 128,
        "thinking": "off; chat_template_kwargs.enable_thinking=false",
        "prompt_mode": (
            "Qwen chat template with user=input, assistant=answer_prefix, "
            "continue_final_message=true"
        ),
        "cache_prompt": False,
        "source_hashes": source_hashes,
        "source_hash_manifest_sha256": sha256_bytes(
            json.dumps(source_hashes, sort_keys=True).encode("utf-8")
        ),
        "shard_index": args.shard_index,
        "shard_count": args.shard_count,
        "only_context": args.only_context,
        "only_task": args.only_task,
        "max_items_per_cell": args.max_items_per_cell,
        "assigned_total": len(assigned),
    }
    contract_path = args.summary_json.with_suffix(".contract.json")
    atomic_write_json(contract_path, contract)
    print(
        f"matrix={len(items)} assigned={len(assigned)} "
        f"complete={len(assigned) - len(pending)} pending={len(pending)}",
        flush=True,
    )

    for ordinal, item in enumerate(pending, start=1):
        prompt = item["input"]
        messages = [{"role": "user", "content": prompt}]
        continue_final_message = False
        if item["answer_prefix"]:
            messages.append({"role": "assistant", "content": item["answer_prefix"]})
            continue_final_message = True
        payload = {
            "model": args.model,
            "messages": messages,
            "max_tokens": 128,
            "temperature": 0.0,
            "top_p": 1.0,
            "top_k": 1,
            "seed": 42,
            "stream": False,
            "cache_prompt": False,
            "chat_template_kwargs": {"enable_thinking": False},
            "continue_final_message": continue_final_message,
            "add_generation_prompt": not continue_final_message,
        }
        last_error: str | None = None
        for attempt in range(1, args.max_attempts + 1):
            started = time.perf_counter()
            try:
                response = post_json(chat_url(args.base_url), payload, timeout_s=args.timeout_s)
                elapsed = time.perf_counter() - started
                choices = response.get("choices")
                if not isinstance(choices, list) or not choices:
                    raise RuntimeError(f"chat response has no choices: {str(response)[:500]}")
                prediction = str(choices[0].get("message", {}).get("content", ""))
                row = {
                    "schema_version": 1,
                    "recorded_at": utc_now(),
                    "status": "ok",
                    "attempt": attempt,
                    "method": args.method,
                    "model": args.model,
                    "item_id": item["item_id"],
                    "task": item["task"],
                    "context": item["context"],
                    "selected_rank": item["selected_rank"],
                    "source_position": item["source_position"],
                    "source_index": item["source_index"],
                    "declared_length": item["declared_length"],
                    "length_w_model_temp": item["length_w_model_temp"],
                    "prompt_sha256": sha256_bytes(
                        json.dumps(
                            messages,
                            ensure_ascii=False,
                            sort_keys=True,
                            separators=(",", ":"),
                        ).encode("utf-8")
                    ),
                    "prompt_chars": sum(len(str(message["content"])) for message in messages),
                    "outputs": item["outputs"],
                    "prediction": prediction,
                    "score": score_prediction(prediction, item["outputs"]),
                    "elapsed_s": round(elapsed, 6),
                    "timings": response.get("timings"),
                    "tokens_cached": response.get("tokens_cached"),
                    "stop_type": response.get("stop_type"),
                    "stopped_limit": response.get("stopped_limit"),
                }
                append_jsonl(args.out_jsonl, row)
                existing.append(row)
                print(
                    f"[{ordinal}/{len(pending)}] {item['item_id']} "
                    f"score={row['score']:.4f} elapsed={elapsed:.2f}s",
                    flush=True,
                )
                last_error = None
                break
            except (OSError, ValueError, TypeError, urllib.error.HTTPError) as error:
                elapsed = time.perf_counter() - started
                last_error = f"{type(error).__name__}: {error}"
                error_row = {
                    "schema_version": 1,
                    "recorded_at": utc_now(),
                    "status": "error",
                    "attempt": attempt,
                    "method": args.method,
                    "model": args.model,
                    "item_id": item["item_id"],
                    "task": item["task"],
                    "context": item["context"],
                    "error": last_error,
                    "elapsed_s": round(elapsed, 6),
                }
                append_jsonl(args.out_jsonl, error_row)
                existing.append(error_row)
                print(
                    f"[retry {attempt}/{args.max_attempts}] {item['item_id']} {last_error}",
                    file=sys.stderr,
                    flush=True,
                )
                time.sleep(min(2**attempt, 16))
        if last_error is not None:
            atomic_write_json(
                args.summary_json,
                make_summary(
                    all_items=items,
                    assigned_items=assigned,
                    result_rows=existing,
                    shard_index=args.shard_index,
                    shard_count=args.shard_count,
                ),
            )
            raise RuntimeError(f"{item['item_id']} failed: {last_error}")
        atomic_write_json(
            args.summary_json,
            make_summary(
                all_items=items,
                assigned_items=assigned,
                result_rows=existing,
                shard_index=args.shard_index,
                shard_count=args.shard_count,
            ),
        )

    final_summary = make_summary(
        all_items=items,
        assigned_items=assigned,
        result_rows=existing,
        shard_index=args.shard_index,
        shard_count=args.shard_count,
    )
    atomic_write_json(args.summary_json, final_summary)
    print(json.dumps(final_summary, ensure_ascii=False, indent=2), flush=True)
    return 0 if final_summary["pending_total"] == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
