#!/usr/bin/env python3
"""Generate frozen-protocol LongMemEval-S answers with durable sharded resume."""

from __future__ import annotations

import argparse
import json
import time
import urllib.error
import urllib.request
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

try:
    from .longmemeval_protocol import (
        ANSWER_FREQUENCY_PENALTY,
        ANSWER_MIN_P,
        ANSWER_PRESENCE_PENALTY,
        ANSWER_REPEAT_PENALTY,
        ANSWER_SCHEMA,
        ANSWER_SEED,
        ANSWER_TEMPERATURE,
        ANSWER_TOP_K,
        ANSWER_TOP_P,
        CONTEXT_TOKENS,
        DATASET_SHA256,
        MAX_ANSWER_TOKENS,
        MAX_INPUT_TOKENS,
        ProtocolError,
        append_jsonl,
        atomic_write_json,
        canonical_json_sha256,
        generation_contract,
        get_answer_prompt,
        load_frozen_dataset,
        read_jsonl,
        select_shard,
        sha256_text,
        utc_now,
        validate_shard,
    )
except ImportError:  # Direct execution from this file.
    from longmemeval_protocol import (  # type: ignore[no-redef]
        ANSWER_FREQUENCY_PENALTY,
        ANSWER_MIN_P,
        ANSWER_PRESENCE_PENALTY,
        ANSWER_REPEAT_PENALTY,
        ANSWER_SCHEMA,
        ANSWER_SEED,
        ANSWER_TEMPERATURE,
        ANSWER_TOP_K,
        ANSWER_TOP_P,
        CONTEXT_TOKENS,
        DATASET_SHA256,
        MAX_ANSWER_TOKENS,
        MAX_INPUT_TOKENS,
        ProtocolError,
        append_jsonl,
        atomic_write_json,
        canonical_json_sha256,
        generation_contract,
        get_answer_prompt,
        load_frozen_dataset,
        read_jsonl,
        select_shard,
        sha256_text,
        utc_now,
        validate_shard,
    )


class AnswerServer:
    """Minimal llama-server JSON client with the frozen prompt preparation."""

    def __init__(
        self,
        base_url: str,
        model: str,
        *,
        request_timeout_s: float,
        tokenizer_timeout_s: float,
    ) -> None:
        root = base_url.rstrip("/")
        if root.endswith("/v1"):
            root = root[:-3]
        if not root.startswith(("http://", "https://")):
            raise ProtocolError("--base-url must start with http:// or https://")
        self.root = root
        self.model = model
        self.request_timeout_s = request_timeout_s
        self.tokenizer_timeout_s = tokenizer_timeout_s
        # GPU endpoints are normally local/private.  Ignoring ambient HTTP proxy
        # variables avoids accidentally routing large prompts through a proxy.
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def post_json(
        self,
        path: str,
        payload: dict[str, Any],
        *,
        timeout_s: float,
    ) -> dict[str, Any]:
        url = f"{self.root}{path}"
        request = urllib.request.Request(
            url,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with self.opener.open(request, timeout=timeout_s) as response:
                decoded = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"HTTP {exc.code} from {url}: {body[:2000]}") from exc
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"request failed for {url}: {exc}") from exc
        if not isinstance(decoded, dict):
            raise RuntimeError(f"non-object JSON response from {url}")
        return decoded

    def tokenize(self, content: str) -> list[int]:
        payload = self.post_json(
            "/tokenize",
            {"content": content, "add_special": False, "parse_special": True},
            timeout_s=self.tokenizer_timeout_s,
        )
        tokens = payload.get("tokens")
        if not isinstance(tokens, list) or not all(isinstance(token, int) for token in tokens):
            raise RuntimeError("/tokenize returned invalid tokens")
        return tokens

    def detokenize(self, tokens: list[int]) -> str:
        payload = self.post_json(
            "/detokenize",
            {"tokens": tokens},
            timeout_s=self.tokenizer_timeout_s,
        )
        content = payload.get("content")
        if not isinstance(content, str):
            raise RuntimeError("/detokenize returned non-text content")
        return content

    def templated_prompt_tokens(self, prompt: str) -> int:
        payload = self.post_json(
            "/apply-template",
            {
                "model": self.model,
                "messages": [{"role": "user", "content": prompt}],
                "add_generation_prompt": True,
                "chat_template_kwargs": {"enable_thinking": False},
            },
            timeout_s=self.tokenizer_timeout_s,
        )
        templated = payload.get("prompt")
        if not isinstance(templated, str):
            raise RuntimeError("/apply-template returned a non-text prompt")
        return len(self.tokenize(templated))

    def prepare_prompt(self, prompt: str) -> dict[str, Any]:
        """Apply the source runner's 50/50 head-tail overflow policy."""

        tokens = self.tokenize(prompt)
        original_content_tokens = len(tokens)
        original_input_tokens = self.templated_prompt_tokens(prompt)
        if original_input_tokens <= MAX_INPUT_TOKENS:
            return {
                "prompt": prompt,
                "prompt_tokens_original": original_input_tokens,
                "prompt_tokens_sent": original_input_tokens,
                "prompt_truncated": False,
                "prompt_content_tokens_original": original_content_tokens,
                "prompt_content_tokens_sent": original_content_tokens,
            }

        content_budget = max(
            1,
            original_content_tokens - (original_input_tokens - MAX_INPUT_TOKENS),
        )
        for _ in range(4):
            head_tokens = content_budget // 2
            tail_tokens = content_budget - head_tokens
            tail = tokens[-tail_tokens:] if tail_tokens else []
            truncated_prompt = self.detokenize(tokens[:head_tokens] + tail)
            sent_content_tokens = len(self.tokenize(truncated_prompt))
            sent_input_tokens = self.templated_prompt_tokens(truncated_prompt)
            if sent_input_tokens <= MAX_INPUT_TOKENS:
                return {
                    "prompt": truncated_prompt,
                    "prompt_tokens_original": original_input_tokens,
                    "prompt_tokens_sent": sent_input_tokens,
                    "prompt_truncated": True,
                    "prompt_content_tokens_original": original_content_tokens,
                    "prompt_content_tokens_sent": sent_content_tokens,
                }
            content_budget -= sent_input_tokens - MAX_INPUT_TOKENS
            if content_budget <= 0:
                break
        raise ProtocolError(f"could not truncate templated prompt to {MAX_INPUT_TOKENS} tokens")

    def complete(self, prompt: str) -> dict[str, Any]:
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": MAX_ANSWER_TOKENS,
            "temperature": ANSWER_TEMPERATURE,
            "top_p": ANSWER_TOP_P,
            "top_k": ANSWER_TOP_K,
            "min_p": ANSWER_MIN_P,
            "seed": ANSWER_SEED,
            "repeat_penalty": ANSWER_REPEAT_PENALTY,
            "presence_penalty": ANSWER_PRESENCE_PENALTY,
            "frequency_penalty": ANSWER_FREQUENCY_PENALTY,
            "chat_template_kwargs": {"enable_thinking": False},
            "stream": False,
        }
        started = time.perf_counter()
        result = self.post_json(
            "/v1/chat/completions",
            payload,
            timeout_s=self.request_timeout_s,
        )
        elapsed = time.perf_counter() - started
        choices = result.get("choices")
        if not isinstance(choices, list) or not choices:
            raise RuntimeError("chat completion returned no choices")
        choice = choices[0]
        if not isinstance(choice, dict) or not isinstance(choice.get("message"), dict):
            raise RuntimeError("chat completion returned an invalid choice")
        message = choice["message"]
        content = str(message.get("content") or "").strip()
        reasoning = str(message.get("reasoning_content") or message.get("reasoning") or "").strip()
        if reasoning:
            raise ProtocolError("thinking-off contract violated: server returned reasoning content")
        if not content:
            raise RuntimeError("empty final completion")
        usage = result.get("usage", {})
        return {
            "response": content,
            "reasoning": reasoning,
            "answer_latency_s": round(elapsed, 3),
            "usage": usage if isinstance(usage, dict) else {},
            "finish_reason": choice.get("finish_reason"),
        }


def _base_row(dataset_index: int, entry: dict[str, Any]) -> dict[str, Any]:
    return {
        "dataset_index": dataset_index,
        "question_id": str(entry["question_id"]),
        "question_type": str(entry["question_type"]),
        "question": entry.get("question", ""),
        "answer": entry.get("answer", ""),
    }


def generate_one(
    client: AnswerServer,
    dataset_index: int,
    entry: dict[str, Any],
    *,
    contract_sha256: str,
    max_attempts: int,
    retry_initial_s: float,
) -> dict[str, Any]:
    """Generate one durable result row; network failures become retryable rows."""

    row = _base_row(dataset_index, entry)
    prompt = get_answer_prompt(entry)
    last_error: Exception | None = None
    started_all = time.perf_counter()
    delay = retry_initial_s
    for attempt in range(1, max_attempts + 1):
        try:
            prepared = client.prepare_prompt(prompt)
            completion = client.complete(str(prepared["prompt"]))
            sent_prompt = str(prepared.pop("prompt"))
            row.update(prepared)
            row.update(completion)
            row.update(
                {
                    "answer_status": "complete",
                    "answer_attempts": attempt,
                    "answer_total_latency_s": round(time.perf_counter() - started_all, 3),
                    "prompt_sha256": sha256_text(prompt),
                    "sent_prompt_sha256": sha256_text(sent_prompt),
                    "response_sha256": sha256_text(str(completion["response"])),
                    "contract_sha256": contract_sha256,
                    "completed_at": utc_now(),
                }
            )
            return row
        except Exception as exc:  # Preserve failure and retry the whole preparation.
            last_error = exc
            if attempt < max_attempts:
                time.sleep(delay)
                delay = min(60.0, max(delay * 2.0, 0.01))

    assert last_error is not None
    row.update(
        {
            "response": "",
            "reasoning": "",
            "answer_status": "error",
            "answer_error": f"{type(last_error).__name__}: {last_error}",
            "answer_attempts": max_attempts,
            "answer_total_latency_s": round(time.perf_counter() - started_all, 3),
            "prompt_sha256": sha256_text(prompt),
            "response_sha256": None,
            "contract_sha256": contract_sha256,
            "completed_at": utc_now(),
        }
    )
    return row


def _merge_answer_row(
    rows: dict[str, dict[str, Any]],
    candidate: dict[str, Any],
    *,
    selected_by_id: dict[str, tuple[int, dict[str, Any]]],
    contract_sha256: str,
) -> None:
    question_id = str(candidate.get("question_id", ""))
    if question_id not in selected_by_id:
        raise ProtocolError(f"resume artifact contains out-of-shard question {question_id}")
    dataset_index, _ = selected_by_id[question_id]
    if candidate.get("dataset_index") != dataset_index:
        raise ProtocolError(f"dataset index drift for question {question_id}")
    if candidate.get("contract_sha256") != contract_sha256:
        raise ProtocolError(f"generation contract drift for question {question_id}")
    status = candidate.get("answer_status")
    if status not in ("complete", "error"):
        raise ProtocolError(f"invalid answer status for question {question_id}: {status}")
    if status == "complete":
        response = str(candidate.get("response", ""))
        if not response or candidate.get("response_sha256") != sha256_text(response):
            raise ProtocolError(f"invalid response binding for question {question_id}")

    existing = rows.get(question_id)
    if (
        existing
        and existing.get("answer_status") == "complete"
        and status == "complete"
        and existing.get("response_sha256") != candidate.get("response_sha256")
    ):
        raise ProtocolError(f"completed answer drift for question {question_id}")
    if existing is None or status == "complete" or existing.get("answer_status") != "complete":
        rows[question_id] = candidate


def load_existing_answers(
    output: Path,
    progress: Path,
    *,
    selected_by_id: dict[str, tuple[int, dict[str, Any]]],
    contract_sha256: str,
    shard_index: int,
    shard_count: int,
) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    if output.exists():
        payload = json.loads(output.read_text(encoding="utf-8"))
        if not isinstance(payload, dict) or payload.get("schema") != ANSWER_SCHEMA:
            raise ProtocolError(f"invalid answer snapshot: {output}")
        if payload.get("contract_sha256") != contract_sha256:
            raise ProtocolError(f"generation contract mismatch in {output}")
        if payload.get("shard") != {
            "index": shard_index,
            "count": shard_count,
            "policy": "dataset_index_modulo",
        }:
            raise ProtocolError(f"shard contract mismatch in {output}")
        saved_rows = payload.get("results", [])
        if not isinstance(saved_rows, list):
            raise ProtocolError(f"invalid results array in {output}")
        for row in saved_rows:
            if not isinstance(row, dict):
                raise ProtocolError(f"non-object result in {output}")
            _merge_answer_row(
                rows,
                row,
                selected_by_id=selected_by_id,
                contract_sha256=contract_sha256,
            )

    for record in read_jsonl(progress):
        if record.get("record_type") != "answer":
            raise ProtocolError(f"unexpected progress record in {progress}")
        _merge_answer_row(
            rows,
            record,
            selected_by_id=selected_by_id,
            contract_sha256=contract_sha256,
        )
    return rows


def _snapshot(
    *,
    rows: dict[str, dict[str, Any]],
    selected_by_id: dict[str, tuple[int, dict[str, Any]]],
    contract: dict[str, Any],
    contract_sha256: str,
    answer_base_url: str,
    shard_index: int,
    shard_count: int,
) -> dict[str, Any]:
    ordered = sorted(rows.values(), key=lambda row: int(row["dataset_index"]))
    complete = sum(row.get("answer_status") == "complete" for row in ordered)
    errors = sum(row.get("answer_status") == "error" for row in ordered)
    selected = len(selected_by_id)
    if complete == selected:
        status = "complete"
    elif complete + errors == selected:
        status = "complete_with_errors"
    else:
        status = "running"
    return {
        "schema": ANSWER_SCHEMA,
        "status": status,
        "protocol": contract,
        "contract_sha256": contract_sha256,
        "dataset_sha256": DATASET_SHA256,
        "answer_base_url": answer_base_url,
        "shard": {
            "index": shard_index,
            "count": shard_count,
            "policy": "dataset_index_modulo",
        },
        "selected": selected,
        "recorded": len(ordered),
        "answered": complete,
        "errors": errors,
        "updated_at": utc_now(),
        "results": ordered,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Generate one deterministic LongMemEval-S answer shard. Existing "
            "progress is resumed automatically after contract validation."
        )
    )
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--progress",
        type=Path,
        help="append-only JSONL journal (default: <output>.progress.jsonl)",
    )
    parser.add_argument(
        "--state",
        type=Path,
        help="small atomic status file (default: <output>.state.json)",
    )
    parser.add_argument("--base-url", required=True, help="llama-server URL")
    parser.add_argument("--model", required=True, help="served model identifier")
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="parallel questions; keep 1 unless server has matching parallel slots",
    )
    parser.add_argument("--request-timeout-s", type=float, default=6000.0)
    parser.add_argument("--tokenizer-timeout-s", type=float, default=300.0)
    parser.add_argument("--max-attempts", type=int, default=3)
    parser.add_argument("--retry-initial-s", type=float, default=2.0)
    return parser


def _derived_path(output: Path, suffix: str) -> Path:
    return output.with_name(f"{output.name}{suffix}")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    validate_shard(args.shard_index, args.shard_count)
    if args.workers <= 0:
        raise ProtocolError("--workers must be positive")
    if args.request_timeout_s <= 0 or args.tokenizer_timeout_s <= 0:
        raise ProtocolError("timeouts must be positive")
    if args.max_attempts <= 0 or args.retry_initial_s < 0:
        raise ProtocolError("retry settings are invalid")
    if MAX_INPUT_TOKENS + MAX_ANSWER_TOKENS != CONTEXT_TOKENS:
        raise ProtocolError("frozen token budgets no longer fill the context exactly")

    progress = args.progress or _derived_path(args.output, ".progress.jsonl")
    state = args.state or _derived_path(args.output, ".state.json")
    entries = load_frozen_dataset(args.dataset)
    selected = select_shard(entries, args.shard_index, args.shard_count)
    selected_by_id = {
        str(entry["question_id"]): (dataset_index, entry) for dataset_index, entry in selected
    }
    contract = generation_contract(args.model)
    contract_sha256 = canonical_json_sha256(contract)
    rows = load_existing_answers(
        args.output,
        progress,
        selected_by_id=selected_by_id,
        contract_sha256=contract_sha256,
        shard_index=args.shard_index,
        shard_count=args.shard_count,
    )
    client = AnswerServer(
        args.base_url,
        args.model,
        request_timeout_s=args.request_timeout_s,
        tokenizer_timeout_s=args.tokenizer_timeout_s,
    )

    pending = [
        (dataset_index, entry)
        for dataset_index, entry in selected
        if rows.get(str(entry["question_id"]), {}).get("answer_status") != "complete"
    ]
    initial_snapshot = _snapshot(
        rows=rows,
        selected_by_id=selected_by_id,
        contract=contract,
        contract_sha256=contract_sha256,
        answer_base_url=args.base_url,
        shard_index=args.shard_index,
        shard_count=args.shard_count,
    )
    atomic_write_json(args.output, initial_snapshot)
    atomic_write_json(
        state,
        {key: value for key, value in initial_snapshot.items() if key != "results"},
    )
    print(
        json.dumps(
            {
                "event": "generation_start",
                "selected": len(selected),
                "resumed_complete": initial_snapshot["answered"],
                "pending": len(pending),
                "shard_index": args.shard_index,
                "shard_count": args.shard_count,
                "workers": args.workers,
            },
            ensure_ascii=False,
        ),
        flush=True,
    )

    futures: dict[Future[dict[str, Any]], str] = {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for dataset_index, entry in pending:
            future = pool.submit(
                generate_one,
                client,
                dataset_index,
                entry,
                contract_sha256=contract_sha256,
                max_attempts=args.max_attempts,
                retry_initial_s=args.retry_initial_s,
            )
            futures[future] = str(entry["question_id"])

        for future in as_completed(futures):
            question_id = futures[future]
            row = future.result()
            progress_record = {"record_type": "answer", **row}
            append_jsonl(progress, progress_record)
            _merge_answer_row(
                rows,
                row,
                selected_by_id=selected_by_id,
                contract_sha256=contract_sha256,
            )
            snapshot = _snapshot(
                rows=rows,
                selected_by_id=selected_by_id,
                contract=contract,
                contract_sha256=contract_sha256,
                answer_base_url=args.base_url,
                shard_index=args.shard_index,
                shard_count=args.shard_count,
            )
            atomic_write_json(args.output, snapshot)
            atomic_write_json(
                state,
                {key: value for key, value in snapshot.items() if key != "results"},
            )
            print(
                json.dumps(
                    {
                        "event": "answer_saved",
                        "question_id": question_id,
                        "answer_status": row["answer_status"],
                        "answered": snapshot["answered"],
                        "errors": snapshot["errors"],
                        "selected": snapshot["selected"],
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )

    final = _snapshot(
        rows=rows,
        selected_by_id=selected_by_id,
        contract=contract,
        contract_sha256=contract_sha256,
        answer_base_url=args.base_url,
        shard_index=args.shard_index,
        shard_count=args.shard_count,
    )
    atomic_write_json(args.output, final)
    atomic_write_json(
        state,
        {key: value for key, value in final.items() if key != "results"},
    )
    print(
        json.dumps(
            {key: value for key, value in final.items() if key not in ("results", "protocol")},
            ensure_ascii=False,
        ),
        flush=True,
    )
    return 0 if final["status"] == "complete" else 2


if __name__ == "__main__":
    raise SystemExit(main())
