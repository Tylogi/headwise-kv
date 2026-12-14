#!/usr/bin/env python3
"""Run the frozen Qwen LoCoMo full-context answer protocol in resumable shards."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
import urllib.error
import urllib.request
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

CATEGORY_LABELS = {
    "1": "Multi-hop",
    "2": "Temporal",
    "3": "Open-domain",
    "4": "Single-hop",
    "5": "Adversarial",
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def format_full_conversation(sample: dict[str, Any]) -> str:
    conversation = sample["conversation"]
    lines: list[str] = []
    speaker_a = conversation.get("speaker_a", "Speaker A")
    speaker_b = conversation.get("speaker_b", "Speaker B")
    lines.append(f"Participants: {speaker_a}, {speaker_b}")
    for idx in range(1, 1000):
        session = conversation.get(f"session_{idx}")
        if not isinstance(session, list):
            break
        date = conversation.get(f"session_{idx}_date_time", "")
        lines.append(f"\n[Session {idx}] {date}")
        for turn in session:
            speaker = str(turn.get("speaker", "?")).strip()
            text = str(turn.get("text", "")).strip()
            if text:
                lines.append(f"{speaker}: {text}")
    return "\n".join(lines).strip()


def build_answer_prompt(sample: dict[str, Any], qa: dict[str, Any]) -> str:
    return (
        "Answer the question using the complete conversation history below. "
        "Use only information supported by the history. Be concise.\n\n"
        "Conversation history:\n"
        f"{format_full_conversation(sample)}\n\n"
        f"Question: {qa.get('question', '')}\n"
        "Answer:\n/no_think"
    )


def normalize_tokens(text: str) -> list[str]:
    text = str(text).lower()
    text = re.sub(r"[^a-z0-9\u4e00-\u9fff]+", " ", text)
    return [part for part in text.split() if part]


def bleu1(prediction: str, reference: str) -> float:
    pred = normalize_tokens(prediction)
    ref = normalize_tokens(reference)
    if not pred or not ref:
        return 0.0
    ref_counts: dict[str, int] = {}
    for token in ref:
        ref_counts[token] = ref_counts.get(token, 0) + 1
    overlap = 0
    for token in pred:
        count = ref_counts.get(token, 0)
        if count > 0:
            overlap += 1
            ref_counts[token] = count - 1
    return overlap / len(pred)


def f1_score(prediction: str, reference: str) -> float:
    pred = set(normalize_tokens(prediction))
    ref = set(normalize_tokens(reference))
    if not pred and not ref:
        return 1.0
    if not pred or not ref:
        return 0.0
    overlap = len(pred & ref)
    if overlap == 0:
        return 0.0
    precision = overlap / len(pred)
    recall = overlap / len(ref)
    return 2 * precision * recall / (precision + recall)


def build_tasks(data: list[dict[str, Any]], categories: set[str]) -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []
    for conversation_idx, sample in enumerate(data):
        sample_id = str(sample.get("sample_id", f"conv-{conversation_idx}"))
        for question_idx, qa in enumerate(sample.get("qa", []), start=1):
            category = str(qa.get("category", ""))
            if category not in categories:
                continue
            tasks.append(
                {
                    "task_id": f"{sample_id}:{question_idx}",
                    "sample_id": sample_id,
                    "conversation_idx": conversation_idx,
                    "question_idx": question_idx,
                    "category": category,
                    "sample": sample,
                    "qa": qa,
                }
            )
    return tasks


def balanced_conversation_shards(
    tasks: list[dict[str, Any]], shard_count: int
) -> tuple[list[list[int]], dict[int, int]]:
    by_conversation: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for task in tasks:
        by_conversation[int(task["conversation_idx"])].append(task)
    weighted = []
    for conversation_idx, conversation_tasks in by_conversation.items():
        prefix = format_full_conversation(conversation_tasks[0]["sample"])
        cost = len(prefix) * len(conversation_tasks)
        weighted.append((cost, conversation_idx))
    bins: list[list[int]] = [[] for _ in range(shard_count)]
    bin_costs = [0 for _ in range(shard_count)]
    for cost, conversation_idx in sorted(weighted, reverse=True):
        target = min(range(shard_count), key=lambda idx: (bin_costs[idx], idx))
        bins[target].append(conversation_idx)
        bin_costs[target] += cost
    mapping = {
        conversation_idx: shard_index
        for shard_index, conversations in enumerate(bins)
        for conversation_idx in conversations
    }
    return [sorted(values) for values in bins], mapping


def chat_url(base_url: str) -> str:
    base = base_url.rstrip("/")
    if base.endswith("/chat/completions"):
        return base
    return f"{base}/chat/completions"


def server_root_url(base_url: str) -> str:
    base = base_url.rstrip("/")
    if base.endswith("/chat/completions"):
        base = base[: -len("/chat/completions")]
    if base.endswith("/v1"):
        base = base[:-3]
    return base


def post_json(
    url: str,
    payload: dict[str, Any],
    *,
    timeout_s: int,
) -> tuple[dict[str, Any], float]:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    started = time.perf_counter()
    with urllib.request.urlopen(request, timeout=timeout_s) as response:
        value = json.loads(response.read().decode("utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"response from {url} is not an object")
    return value, time.perf_counter() - started


def post_chat(
    *,
    base_url: str,
    model: str,
    prompt: str,
    timeout_s: int,
    id_slot: int | None = None,
    cache_prompt: bool | None = None,
    max_tokens: int = 256,
) -> tuple[str, dict[str, Any]]:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "top_p": 1.0,
        "seed": 42,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if id_slot is not None:
        payload["id_slot"] = id_slot
    if cache_prompt is not None:
        payload["cache_prompt"] = cache_prompt
    request = urllib.request.Request(
        chat_url(base_url),
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout_s) as response:
        value = json.loads(response.read().decode("utf-8"))
    if not isinstance(value, dict):
        raise TypeError("chat response is not an object")
    choices = value.get("choices")
    if not isinstance(choices, list) or not choices:
        raise RuntimeError(f"chat response has no choices: {str(value)[:500]}")
    content = choices[0].get("message", {}).get("content")
    if not isinstance(content, str):
        raise RuntimeError(f"chat response has no text content: {str(value)[:500]}")
    return content.strip(), value


def response_cache_tokens(response: dict[str, Any]) -> int:
    timings = response.get("timings")
    if isinstance(timings, dict) and timings.get("cache_n") is not None:
        return int(timings["cache_n"])
    usage = response.get("usage")
    if not isinstance(usage, dict):
        return 0
    details = usage.get("prompt_tokens_details")
    if isinstance(details, dict) and details.get("cached_tokens") is not None:
        return int(details["cached_tokens"])
    return 0


def prompt_token_lists(
    *,
    base_url: str,
    tasks: list[dict[str, Any]],
    timeout_s: int,
) -> list[list[int]]:
    root = server_root_url(base_url)
    result: list[list[int]] = []
    for task in tasks:
        template, _ = post_json(
            f"{root}/apply-template",
            {
                "messages": [
                    {
                        "role": "user",
                        "content": build_answer_prompt(task["sample"], task["qa"]),
                    }
                ],
                "add_generation_prompt": True,
                "chat_template_kwargs": {"enable_thinking": False},
            },
            timeout_s=timeout_s,
        )
        prompt = template.get("prompt")
        if not isinstance(prompt, str):
            raise RuntimeError(f"apply-template returned no prompt: {template}")
        tokenized, _ = post_json(
            f"{root}/tokenize",
            {
                "content": prompt,
                "add_special": True,
                "parse_special": True,
            },
            timeout_s=timeout_s,
        )
        tokens = tokenized.get("tokens")
        if not isinstance(tokens, list) or not tokens:
            raise RuntimeError(f"tokenize returned no tokens: {tokenized}")
        result.append([int(token) for token in tokens])
    return result


def common_token_prefix(token_lists: list[list[int]]) -> list[int]:
    if not token_lists:
        raise RuntimeError("cannot build a prefix from an empty task group")
    common = token_lists[0]
    for tokens in token_lists[1:]:
        limit = min(len(common), len(tokens))
        index = 0
        while index < limit and common[index] == tokens[index]:
            index += 1
        common = common[:index]
    if len(common) < 64:
        raise RuntimeError(f"implausibly short shared prefix: {len(common)} tokens")
    return common


def prepare_prefix_snapshot(
    *,
    base_url: str,
    tasks: list[dict[str, Any]],
    snapshot_filename: str,
    timeout_s: int,
) -> dict[str, Any]:
    token_lists = prompt_token_lists(
        base_url=base_url,
        tasks=tasks,
        timeout_s=timeout_s,
    )
    prefix = common_token_prefix(token_lists)
    root = server_root_url(base_url)
    prefill, prefill_latency = post_json(
        f"{root}/completion",
        {
            "prompt": prefix,
            "id_slot": 0,
            # A conversation boundary is always created from a clean fixed
            # baseline state. Reuse is armed only by the explicit restore below.
            "cache_prompt": False,
            "n_predict": 0,
            "temperature": 0,
        },
        timeout_s=timeout_s,
    )
    timings = prefill.get("timings")
    if not isinstance(timings, dict):
        raise RuntimeError(f"prefill-only request returned no timings: {prefill}")
    if prefill.get("content") or int(timings.get("predicted_n", -1)) != 0:
        raise RuntimeError(f"prefill-only request generated output: {prefill}")
    if int(timings.get("prompt_n", 0)) < len(prefix) - 1:
        raise RuntimeError(f"prefix prefill was incomplete: {timings}")

    saved, save_latency = post_json(
        f"{root}/slots/0?action=save",
        {"filename": snapshot_filename},
        timeout_s=timeout_s,
    )
    if int(saved.get("n_saved", -1)) != len(prefix):
        raise RuntimeError(
            f"slot snapshot token count differs from prefix ({len(prefix)}): {saved}"
        )
    return {
        "conversation_idx": int(tasks[0]["conversation_idx"]),
        "prefix_tokens": len(prefix),
        "prefix_token_sha256": sha256_text(json.dumps(prefix, separators=(",", ":"))),
        "min_full_prompt_tokens": min(len(tokens) for tokens in token_lists),
        "max_full_prompt_tokens": max(len(tokens) for tokens in token_lists),
        "prefill_processed_tokens": int(timings.get("prompt_n", 0)),
        "prefill_latency_s": round(prefill_latency, 6),
        "save_latency_s": round(save_latency, 6),
        "snapshot_filename": snapshot_filename,
        "snapshot_bytes": int(saved.get("n_written", 0)),
    }


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise TypeError(f"{path}:{line_no} is not an object")
            rows.append(value)
    return rows


def append_jsonl(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(value, ensure_ascii=False, sort_keys=True) + "\n")
        handle.flush()


def atomic_write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def latest_successes(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    successes = {}
    for row in rows:
        if row.get("status") == "ok":
            successes[str(row["task_id"])] = row
    return successes


def summarize(
    *,
    all_tasks: list[dict[str, Any]],
    assigned_tasks: list[dict[str, Any]],
    rows: list[dict[str, Any]],
    shard_index: int,
    shard_count: int,
    shard_conversations: list[list[int]],
) -> dict[str, Any]:
    assigned_ids = {str(task["task_id"]) for task in assigned_tasks}
    successes = latest_successes(rows)
    valid = [row for task_id, row in successes.items() if task_id in assigned_ids]
    by_category: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in valid:
        by_category[str(row["category"])].append(row)
    return {
        "schema_version": 1,
        "updated_at": utc_now(),
        "benchmark": "LoCoMo-10 full-context QA",
        "categories": ["1", "2", "3", "4"],
        "matrix_total": len(all_tasks),
        "shard_index": shard_index,
        "shard_count": shard_count,
        "shard_conversations": shard_conversations,
        "assigned_total": len(assigned_tasks),
        "valid_total": len(valid),
        "pending_total": len(assigned_tasks) - len(valid),
        "error_attempts": sum(1 for row in rows if row.get("status") != "ok"),
        "avg_bleu1": (
            sum(float(row["bleu_score"]) for row in valid) / len(valid) if valid else None
        ),
        "avg_f1": (sum(float(row["f1_score"]) for row in valid) / len(valid) if valid else None),
        "by_category": {
            category: {
                "label": CATEGORY_LABELS[category],
                "total": len(category_rows),
                "avg_bleu1": sum(float(row["bleu_score"]) for row in category_rows)
                / len(category_rows),
                "avg_f1": sum(float(row["f1_score"]) for row in category_rows) / len(category_rows),
            }
            for category, category_rows in sorted(by_category.items())
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-path", type=Path, required=True)
    parser.add_argument("--out-jsonl", type=Path, required=True)
    parser.add_argument("--summary-json", type=Path, required=True)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--method", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--timeout-s", type=int, default=600)
    parser.add_argument("--max-attempts", type=int, default=3)
    parser.add_argument("--max-items", type=int, default=0)
    parser.add_argument("--slot-prefix-cache", action="store_true")
    parser.add_argument("--slot-prefix-filename", default="conversation.bin")
    parser.add_argument("--prefix-smoke-report", type=Path)
    args = parser.parse_args()

    if not 0 <= args.shard_index < args.shard_count:
        parser.error("--shard-index must be in [0, shard-count)")
    if args.slot_prefix_cache:
        if not args.prefix_smoke_report:
            parser.error("provide --prefix-smoke-report with --slot-prefix-cache")
        smoke = load_json(args.prefix_smoke_report)
        smoke_outputs_equivalent = (
            smoke.get("outputs_equivalent", smoke.get("outputs_identical"))
            if isinstance(smoke, dict)
            else False
        )
        smoke_repeat_outputs_equivalent = (
            smoke.get(
                "repeat_outputs_equivalent",
                smoke.get("repeat_outputs_identical"),
            )
            if isinstance(smoke, dict)
            else False
        )
        if (
            not isinstance(smoke, dict)
            or smoke.get("status") != "passed"
            or smoke_outputs_equivalent is not True
            or smoke_repeat_outputs_equivalent is not True
            or int(smoke.get("cached_tokens", 0)) < int(smoke.get("shared_prefix_tokens", 1)) - 1
            or int(smoke.get("repeat_cached_tokens", 0))
            < int(smoke.get("shared_prefix_tokens", 1)) - 1
        ):
            raise RuntimeError(
                f"prefix-cache smoke report is absent or invalid: {args.prefix_smoke_report}"
            )
    data = load_json(args.dataset_path)
    if not isinstance(data, list):
        raise TypeError("LoCoMo dataset root is not a list")
    tasks = build_tasks(data, {"1", "2", "3", "4"})
    if len(tasks) != 1540:
        raise RuntimeError(f"expected 1540 LoCoMo tasks, found {len(tasks)}")
    shard_conversations, mapping = balanced_conversation_shards(tasks, args.shard_count)
    assigned = [
        task for task in tasks if mapping[int(task["conversation_idx"])] == args.shard_index
    ]
    if args.max_items:
        assigned = assigned[: args.max_items]
    existing = read_jsonl(args.out_jsonl)
    successes = latest_successes(existing)
    incompatible = [
        task_id
        for task_id, row in successes.items()
        if row["model"] != args.model
        or row["method"] != args.method
        or bool(row.get("prefix_cache")) != args.slot_prefix_cache
        or (
            args.slot_prefix_cache
            and int(row["prefix_cache"]["cached_tokens"])
            < int(row["prefix_cache"]["prefix_tokens"]) - 1
        )
    ]
    if incompatible:
        raise RuntimeError(f"run settings differ from saved answers {incompatible[:5]}")
    pending = [task for task in assigned if task["task_id"] not in successes]

    contract = {
        "schema_version": 1,
        "created_at": utc_now(),
        "method": args.method,
        "model": args.model,
        "base_url": args.base_url,
        "dataset_path": str(args.dataset_path),
        "dataset_sha256": sha256_file(args.dataset_path),
        "categories": ["1", "2", "3", "4"],
        "expected_total": 1540,
        "max_answer_tokens": 256,
        "temperature": 0.0,
        "top_p": 1.0,
        "seed": 42,
        "thinking": "off; chat_template_kwargs.enable_thinking=false and /no_think",
        "prompt_contract": "Answer concisely using only evidence from the full conversation.",
        "prefix_cache": {
            "mode": "conversation-token-lcp-slot-snapshot-v1",
            "slot_id": 0,
            "snapshot_filename": args.slot_prefix_filename,
            "smoke_report": str(args.prefix_smoke_report),
            "smoke_report_sha256": sha256_file(args.prefix_smoke_report),
            "deterministic_equivalence": True,
        }
        if args.slot_prefix_cache
        else None,
        "shard_index": args.shard_index,
        "shard_count": args.shard_count,
        "shard_conversations": shard_conversations,
        "assigned_total": len(assigned),
    }
    contract_path = args.summary_json.with_suffix(".contract.json")
    atomic_write_json(contract_path, contract)
    print(
        f"matrix={len(tasks)} assigned={len(assigned)} "
        f"complete={len(assigned) - len(pending)} pending={len(pending)} "
        f"conversations={shard_conversations[args.shard_index]}",
        flush=True,
    )

    pending_ids = {str(task["task_id"]) for task in pending}
    ordinal = 0
    for conversation_idx in shard_conversations[args.shard_index]:
        group = [task for task in tasks if int(task["conversation_idx"]) == conversation_idx]
        group_pending = [task for task in group if str(task["task_id"]) in pending_ids]
        if not group_pending:
            continue
        prefix = None
        if args.slot_prefix_cache:
            prefix = prepare_prefix_snapshot(
                base_url=args.base_url,
                tasks=group,
                snapshot_filename=args.slot_prefix_filename,
                timeout_s=args.timeout_s,
            )
            print(
                f"prefix conversation={conversation_idx} "
                f"tokens={prefix['prefix_tokens']} "
                f"prefill={prefix['prefill_latency_s']:.2f}s "
                f"save={prefix['save_latency_s']:.2f}s",
                flush=True,
            )

        for task in group_pending:
            ordinal += 1
            qa = task["qa"]
            prompt = build_answer_prompt(task["sample"], qa)
            last_error: str | None = None
            for attempt in range(1, args.max_attempts + 1):
                attempt_started = time.perf_counter()
                try:
                    restore_latency = 0.0
                    if prefix:
                        restored, restore_latency = post_json(
                            f"{server_root_url(args.base_url)}/slots/0?action=restore",
                            {"filename": args.slot_prefix_filename},
                            timeout_s=args.timeout_s,
                        )
                        if int(restored.get("n_restored", -1)) != int(prefix["prefix_tokens"]):
                            raise RuntimeError(f"slot restore is incomplete: {restored}")

                    answer_started = time.perf_counter()
                    answer, response = post_chat(
                        base_url=args.base_url,
                        model=args.model,
                        prompt=prompt,
                        timeout_s=args.timeout_s,
                        id_slot=0,
                        cache_prompt=args.slot_prefix_cache,
                    )
                    answer_elapsed = time.perf_counter() - answer_started
                    cached_tokens = response_cache_tokens(response)
                    if prefix and cached_tokens < int(prefix["prefix_tokens"]) - 1:
                        raise RuntimeError(
                            f"restored prefix was not reused: "
                            f"cached={cached_tokens} prefix={prefix['prefix_tokens']}"
                        )
                    gold = str(qa.get("answer", ""))
                    usage = response.get("usage")
                    if not isinstance(usage, dict):
                        usage = {}
                    if isinstance(response.get("timings"), dict):
                        usage = {**usage, "llama_timings": response["timings"]}
                    row = {
                        "schema_version": 1,
                        "recorded_at": utc_now(),
                        "status": "ok",
                        "attempt": attempt,
                        "method": args.method,
                        "model": args.model,
                        "task_id": task["task_id"],
                        "sample_id": task["sample_id"],
                        "conversation_idx": task["conversation_idx"],
                        "question_idx": task["question_idx"],
                        "question": str(qa.get("question", "")),
                        "category": task["category"],
                        "category_label": CATEGORY_LABELS[task["category"]],
                        "gold_answer": gold,
                        "generated_answer": answer,
                        "evidence": qa.get("evidence", []),
                        "prompt_sha256": sha256_text(prompt),
                        "prompt_chars": len(prompt),
                        "bleu_score": round(bleu1(answer, gold), 4),
                        "f1_score": round(f1_score(answer, gold), 4),
                        "answer_latency_s": round(answer_elapsed, 6),
                        "answer_usage": usage,
                        "system_fingerprint": response.get("system_fingerprint"),
                        "prefix_cache": {
                            **prefix,
                            "restore_latency_s": round(restore_latency, 6),
                            "n_restored": int(restored["n_restored"]),
                            "n_read": int(restored.get("n_read", 0)),
                            "cached_tokens": cached_tokens,
                        }
                        if prefix
                        else None,
                    }
                    append_jsonl(args.out_jsonl, row)
                    existing.append(row)
                    print(
                        f"[{ordinal}/{len(pending)}] {task['task_id']} "
                        f"cat={task['category']} answer={answer_elapsed:.2f}s "
                        f"restore={restore_latency:.2f}s "
                        f"cached={cached_tokens}",
                        flush=True,
                    )
                    last_error = None
                    break
                except (
                    OSError,
                    RuntimeError,
                    ValueError,
                    TypeError,
                    urllib.error.HTTPError,
                ) as error:
                    elapsed = time.perf_counter() - attempt_started
                    last_error = f"{type(error).__name__}: {error}"
                    error_row = {
                        "schema_version": 1,
                        "recorded_at": utc_now(),
                        "status": "error",
                        "attempt": attempt,
                        "method": args.method,
                        "model": args.model,
                        "task_id": task["task_id"],
                        "conversation_idx": task["conversation_idx"],
                        "question_idx": task["question_idx"],
                        "category": task["category"],
                        "error": last_error,
                        "elapsed_s": round(elapsed, 6),
                        "prefix_cache": prefix,
                    }
                    append_jsonl(args.out_jsonl, error_row)
                    existing.append(error_row)
                    print(
                        f"[retry {attempt}/{args.max_attempts}] {task['task_id']} {last_error}",
                        file=sys.stderr,
                        flush=True,
                    )
                    time.sleep(min(2**attempt, 16))
            current_summary = summarize(
                all_tasks=tasks,
                assigned_tasks=assigned,
                rows=existing,
                shard_index=args.shard_index,
                shard_count=args.shard_count,
                shard_conversations=shard_conversations,
            )
            atomic_write_json(args.summary_json, current_summary)
            if last_error is not None:
                raise RuntimeError(f"{task['task_id']} failed: {last_error}")

    final_summary = summarize(
        all_tasks=tasks,
        assigned_tasks=assigned,
        rows=existing,
        shard_index=args.shard_index,
        shard_count=args.shard_count,
        shard_conversations=shard_conversations,
    )
    atomic_write_json(args.summary_json, final_summary)
    print(json.dumps(final_summary, ensure_ascii=False, indent=2), flush=True)
    return 0 if final_summary["pending_total"] == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
