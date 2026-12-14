#!/usr/bin/env python3
"""Validate fixed-baseline LoCoMo slot-prefix reuse against full prefill."""

from __future__ import annotations

import argparse
import json
import time
import unicodedata
from pathlib import Path

from locomo_eval import (
    atomic_write_json,
    balanced_conversation_shards,
    build_answer_prompt,
    build_tasks,
    load_json,
    post_chat,
    post_json,
    prepare_prefix_snapshot,
    response_cache_tokens,
    server_root_url,
    utc_now,
)


def canonical_answer(text: str) -> str:
    """Ignore only Unicode compatibility, punctuation, and whitespace."""
    normalized = unicodedata.normalize("NFKC", text).casefold()
    return "".join(character for character in normalized if character.isalnum())


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-path", type=Path, required=True)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--snapshot-filename", required=True)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--timeout-s", type=int, default=1800)
    args = parser.parse_args()

    data = load_json(args.dataset_path)
    if not isinstance(data, list):
        raise TypeError("LoCoMo dataset root is not a list")
    tasks = build_tasks(data, {"1", "2", "3", "4"})
    shards, mapping = balanced_conversation_shards(tasks, args.shard_count)
    if not 0 <= args.shard_index < args.shard_count:
        parser.error("--shard-index must be in [0, shard-count)")
    conversation_idx = shards[args.shard_index][0]
    group = [
        task
        for task in tasks
        if int(task["conversation_idx"]) == conversation_idx
        and mapping[int(task["conversation_idx"])] == args.shard_index
    ]
    if len(group) < 2:
        raise RuntimeError("prefix-cache smoke needs two questions in one conversation")

    prompt = build_answer_prompt(group[0]["sample"], group[0]["qa"])
    ordinary_started = time.perf_counter()
    ordinary, ordinary_response = post_chat(
        base_url=args.base_url,
        model=args.model,
        prompt=prompt,
        timeout_s=args.timeout_s,
        id_slot=0,
        cache_prompt=False,
        max_tokens=1,
    )
    ordinary_latency = time.perf_counter() - ordinary_started

    prefix = prepare_prefix_snapshot(
        base_url=args.base_url,
        tasks=group,
        snapshot_filename=args.snapshot_filename,
        timeout_s=args.timeout_s,
    )
    restored, restore_latency = post_json(
        f"{server_root_url(args.base_url)}/slots/0?action=restore",
        {"filename": args.snapshot_filename},
        timeout_s=args.timeout_s,
    )
    if int(restored.get("n_restored", -1)) != int(prefix["prefix_tokens"]):
        raise RuntimeError(f"slot restore is incomplete: {restored}")

    cached_started = time.perf_counter()
    cached, cached_response = post_chat(
        base_url=args.base_url,
        model=args.model,
        prompt=prompt,
        timeout_s=args.timeout_s,
        id_slot=0,
        cache_prompt=True,
        max_tokens=1,
    )
    cached_latency = time.perf_counter() - cached_started
    cached_tokens = response_cache_tokens(cached_response)
    outputs_identical = ordinary == cached
    outputs_equivalent = bool(canonical_answer(ordinary)) and canonical_answer(
        ordinary
    ) == canonical_answer(cached)
    if not outputs_equivalent:
        raise RuntimeError(
            "cached output differs materially from deterministic full-prefill "
            "output after Unicode/punctuation/whitespace normalization: "
            f"ordinary={ordinary!r} cached={cached!r}"
        )
    if cached_tokens < int(prefix["prefix_tokens"]) - 1:
        raise RuntimeError(
            f"shared prefix was not reused: cached={cached_tokens} prefix={prefix['prefix_tokens']}"
        )

    restored_repeat, restore_repeat_latency = post_json(
        f"{server_root_url(args.base_url)}/slots/0?action=restore",
        {"filename": args.snapshot_filename},
        timeout_s=args.timeout_s,
    )
    if int(restored_repeat.get("n_restored", -1)) != int(prefix["prefix_tokens"]):
        raise RuntimeError(f"repeated slot restore is incomplete: {restored_repeat}")
    repeated, repeated_response = post_chat(
        base_url=args.base_url,
        model=args.model,
        prompt=prompt,
        timeout_s=args.timeout_s,
        id_slot=0,
        cache_prompt=True,
        max_tokens=1,
    )
    repeated_cached_tokens = response_cache_tokens(repeated_response)
    repeat_outputs_identical = repeated == ordinary and repeated == cached
    repeat_outputs_equivalent = (
        bool(canonical_answer(repeated))
        and canonical_answer(repeated) == canonical_answer(ordinary)
        and canonical_answer(repeated) == canonical_answer(cached)
    )
    if not repeat_outputs_equivalent:
        raise RuntimeError(
            "repeated restore did not reproduce a materially equivalent deterministic output"
        )
    if repeated_cached_tokens < int(prefix["prefix_tokens"]) - 1:
        raise RuntimeError(
            f"repeated restore did not reuse the shared prefix: "
            f"cached={repeated_cached_tokens} prefix={prefix['prefix_tokens']}"
        )

    result = {
        "schema_version": 3,
        "status": "passed",
        "validated_at": utc_now(),
        "model": args.model,
        "conversation_idx": conversation_idx,
        "shared_prefix_tokens": int(prefix["prefix_tokens"]),
        "cached_tokens": cached_tokens,
        "ordinary_latency_s": round(ordinary_latency, 6),
        "ordinary_usage": ordinary_response.get("usage"),
        "ordinary_timings": ordinary_response.get("timings"),
        "prefix": prefix,
        "restore_latency_s": round(restore_latency, 6),
        "restore": restored,
        "cached_latency_s": round(cached_latency, 6),
        "cached_usage": cached_response.get("usage"),
        "cached_timings": cached_response.get("timings"),
        "repeat_restore_latency_s": round(restore_repeat_latency, 6),
        "repeat_cached_tokens": repeated_cached_tokens,
        "repeat_cached_usage": repeated_response.get("usage"),
        "repeat_cached_timings": repeated_response.get("timings"),
        "outputs_identical": outputs_identical,
        "outputs_equivalent": outputs_equivalent,
        "output_equivalence_rule": "unicode_nfkc_casefold_alphanumeric",
        "comparison_scope": "first_greedy_generated_token",
        "smoke_max_tokens": 1,
        "repeat_outputs_identical": repeat_outputs_identical,
        "repeat_outputs_equivalent": repeat_outputs_equivalent,
        "ordinary_answer": ordinary,
        "repeat_answer": repeated,
        "answer": cached,
    }
    atomic_write_json(args.out, result)
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
