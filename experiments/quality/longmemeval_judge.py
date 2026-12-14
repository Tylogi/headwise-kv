#!/usr/bin/env python3
"""Judge frozen LongMemEval-S answers with the existing V4-Pro protocol."""

from __future__ import annotations

import argparse
import json
import os
import time
import urllib.error
import urllib.request
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

try:
    from .longmemeval_protocol import (
        ANSWER_SCHEMA,
        DATASET_SHA256,
        JUDGE_INITIAL_BACKOFF_S,
        JUDGE_MAX_ATTEMPTS,
        JUDGE_MAX_BACKOFF_S,
        JUDGE_MAX_TOKENS,
        JUDGE_MODEL,
        JUDGE_SCHEMA,
        JUDGE_TEMPERATURE,
        JUDGE_TIMEOUT_S,
        JUDGE_URL,
        ProtocolError,
        append_jsonl,
        atomic_write_json,
        canonical_json_sha256,
        generation_contract,
        get_v4pro_judge_prompt,
        judge_contract,
        load_frozen_dataset,
        parse_v4pro_score,
        read_jsonl,
        select_shard,
        sha256_file,
        sha256_text,
        utc_now,
        validate_shard,
    )
except ImportError:  # Direct execution from this file.
    from longmemeval_protocol import (  # type: ignore[no-redef]
        ANSWER_SCHEMA,
        DATASET_SHA256,
        JUDGE_INITIAL_BACKOFF_S,
        JUDGE_MAX_ATTEMPTS,
        JUDGE_MAX_BACKOFF_S,
        JUDGE_MAX_TOKENS,
        JUDGE_MODEL,
        JUDGE_SCHEMA,
        JUDGE_TEMPERATURE,
        JUDGE_TIMEOUT_S,
        JUDGE_URL,
        ProtocolError,
        append_jsonl,
        atomic_write_json,
        canonical_json_sha256,
        generation_contract,
        get_v4pro_judge_prompt,
        judge_contract,
        load_frozen_dataset,
        parse_v4pro_score,
        read_jsonl,
        select_shard,
        sha256_file,
        sha256_text,
        utc_now,
        validate_shard,
    )


class V4ProClient:
    """OpenRouter client whose API key exists only in process environment."""

    def __init__(self, api_key: str) -> None:
        if not api_key:
            raise ProtocolError("OPENROUTER_API_KEY is missing")
        self._api_key = api_key
        # This matches the frozen V4-Pro runner and avoids ambient proxy drift.
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def judge(
        self,
        *,
        dataset_index: int,
        entry: dict[str, Any],
        response: str,
        response_sha256: str,
        contract_sha256: str,
    ) -> dict[str, Any]:
        prompt = get_v4pro_judge_prompt(
            str(entry.get("question_type", "?")),
            str(entry.get("question", "")),
            str(entry.get("answer", "")),
            response,
        )
        body = json.dumps(
            {
                "model": JUDGE_MODEL,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": JUDGE_TEMPERATURE,
                "max_tokens": JUDGE_MAX_TOKENS,
            },
            ensure_ascii=False,
        ).encode("utf-8")
        delay = JUDGE_INITIAL_BACKOFF_S
        last_error: Exception | None = None
        for attempt in range(1, JUDGE_MAX_ATTEMPTS + 1):
            try:
                request = urllib.request.Request(
                    JUDGE_URL,
                    data=body,
                    headers={
                        "Content-Type": "application/json",
                        "Authorization": f"Bearer {self._api_key}",
                    },
                    method="POST",
                )
                started = time.perf_counter()
                with self._opener.open(request, timeout=JUDGE_TIMEOUT_S) as response_obj:
                    payload = json.loads(response_obj.read().decode("utf-8"))
                latency_s = time.perf_counter() - started
                choices = payload.get("choices") if isinstance(payload, dict) else None
                if not isinstance(choices, list) or not choices:
                    raise RuntimeError("judge completion returned no choices")
                message = choices[0].get("message")
                if not isinstance(message, dict):
                    raise RuntimeError("judge completion returned an invalid message")
                raw_content = message.get("content")
                if not isinstance(raw_content, str):
                    raise RuntimeError("judge completion returned non-text content")
                raw = raw_content.strip()
                score = parse_v4pro_score(raw)
                usage = payload.get("usage", {})
                return {
                    "record_type": "judge",
                    "dataset_index": dataset_index,
                    "question_id": str(entry["question_id"]),
                    "question_type": str(entry["question_type"]),
                    "question": entry.get("question", ""),
                    "answer": entry.get("answer", ""),
                    "response": response,
                    "response_sha256": response_sha256,
                    "judge_prompt_sha256": sha256_text(prompt),
                    "judge_raw": raw,
                    "judge_raw_sha256": sha256_text(raw),
                    "judge_score": score,
                    "judge_status": "complete",
                    "judge_latency_s": round(latency_s, 3),
                    "judge_attempts": attempt,
                    "judge_usage": usage if isinstance(usage, dict) else {},
                    "contract_sha256": contract_sha256,
                    "completed_at": utc_now(),
                }
            except Exception as exc:
                last_error = exc
                if attempt < JUDGE_MAX_ATTEMPTS:
                    time.sleep(delay)
                    delay = min(JUDGE_MAX_BACKOFF_S, delay * 2.0)

        assert last_error is not None
        return {
            "record_type": "judge",
            "dataset_index": dataset_index,
            "question_id": str(entry["question_id"]),
            "question_type": str(entry["question_type"]),
            "question": entry.get("question", ""),
            "answer": entry.get("answer", ""),
            "response": response,
            "response_sha256": response_sha256,
            "judge_prompt_sha256": sha256_text(prompt),
            "judge_raw": "",
            "judge_raw_sha256": None,
            "judge_score": None,
            "judge_status": "error",
            "judge_error": f"{type(last_error).__name__}: {last_error}",
            "judge_attempts": JUDGE_MAX_ATTEMPTS,
            "contract_sha256": contract_sha256,
            "completed_at": utc_now(),
        }


def _load_answer_rows(
    paths: list[Path],
    *,
    dataset_by_id: dict[str, tuple[int, dict[str, Any]]],
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    answers: dict[str, dict[str, Any]] = {}
    artifacts: list[dict[str, Any]] = []
    answer_model: str | None = None

    for path in paths:
        if not path.is_file():
            raise ProtocolError(f"answer artifact does not exist: {path}")
        artifact_sha256 = sha256_file(path)
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict) or payload.get("schema") != ANSWER_SCHEMA:
            raise ProtocolError(f"invalid LongMemEval-S answer artifact: {path}")
        if payload.get("dataset_sha256") != DATASET_SHA256:
            raise ProtocolError(f"dataset binding mismatch in {path}")
        protocol = payload.get("protocol")
        if not isinstance(protocol, dict):
            raise ProtocolError(f"missing generation protocol in {path}")
        artifact_model = str(protocol.get("answer_model", ""))
        expected_contract = generation_contract(artifact_model)
        expected_contract_sha256 = canonical_json_sha256(expected_contract)
        if protocol != expected_contract:
            raise ProtocolError(f"generation protocol drift in {path}")
        if payload.get("contract_sha256") != expected_contract_sha256:
            raise ProtocolError(f"generation contract digest mismatch in {path}")
        if answer_model is None:
            answer_model = artifact_model
        elif answer_model != artifact_model:
            raise ProtocolError("answer artifacts use different model identifiers")
        rows = payload.get("results")
        if not isinstance(rows, list):
            raise ProtocolError(f"invalid results array in {path}")

        artifacts.append(
            {
                "path": str(path),
                "sha256": artifact_sha256,
                "status": payload.get("status"),
                "shard": payload.get("shard"),
                "answer_model": artifact_model,
                "contract_sha256": expected_contract_sha256,
            }
        )
        for row in rows:
            if not isinstance(row, dict):
                raise ProtocolError(f"non-object answer row in {path}")
            if row.get("answer_status") != "complete":
                continue
            question_id = str(row.get("question_id", ""))
            if question_id not in dataset_by_id:
                raise ProtocolError(f"unknown answer question_id {question_id} in {path}")
            dataset_index, entry = dataset_by_id[question_id]
            if row.get("dataset_index") != dataset_index:
                raise ProtocolError(f"dataset index drift for answer {question_id}")
            if row.get("question") != entry.get("question"):
                raise ProtocolError(f"question text drift for answer {question_id}")
            if row.get("answer") != entry.get("answer"):
                raise ProtocolError(f"reference answer drift for answer {question_id}")
            response = str(row.get("response", ""))
            response_sha256 = sha256_text(response)
            if not response or row.get("response_sha256") != response_sha256:
                raise ProtocolError(f"invalid response binding for answer {question_id}")
            existing = answers.get(question_id)
            if existing and existing["response_sha256"] != response_sha256:
                raise ProtocolError(f"conflicting answer artifacts for {question_id}")
            answers[question_id] = {
                "dataset_index": dataset_index,
                "question_id": question_id,
                "response": response,
                "response_sha256": response_sha256,
            }
    if not artifacts:
        raise ProtocolError("at least one --answers artifact is required")
    return answers, artifacts


def _merge_judge_row(
    rows: dict[str, dict[str, Any]],
    candidate: dict[str, Any],
    *,
    selected_by_id: dict[str, tuple[int, dict[str, Any]]],
    answers: dict[str, dict[str, Any]],
    contract_sha256: str,
) -> None:
    question_id = str(candidate.get("question_id", ""))
    if question_id not in selected_by_id:
        raise ProtocolError(f"judge artifact contains out-of-shard question {question_id}")
    if question_id not in answers:
        raise ProtocolError(f"judge artifact has no bound answer for {question_id}")
    dataset_index, _ = selected_by_id[question_id]
    if candidate.get("dataset_index") != dataset_index:
        raise ProtocolError(f"judge dataset index drift for {question_id}")
    if candidate.get("contract_sha256") != contract_sha256:
        raise ProtocolError(f"judge contract drift for {question_id}")
    if candidate.get("response_sha256") != answers[question_id]["response_sha256"]:
        raise ProtocolError(f"answer changed after judging: {question_id}")
    status = candidate.get("judge_status")
    if status not in ("complete", "error"):
        raise ProtocolError(f"invalid judge status for {question_id}: {status}")
    if status == "complete":
        raw = str(candidate.get("judge_raw", ""))
        if candidate.get("judge_raw_sha256") != sha256_text(raw):
            raise ProtocolError(f"invalid judge completion binding for {question_id}")
        if candidate.get("judge_score") != parse_v4pro_score(raw):
            raise ProtocolError(f"judge score drift for {question_id}")

    existing = rows.get(question_id)
    if (
        existing
        and existing.get("judge_status") == "complete"
        and status == "complete"
        and (
            existing.get("judge_raw_sha256") != candidate.get("judge_raw_sha256")
            or existing.get("judge_score") != candidate.get("judge_score")
        )
    ):
        raise ProtocolError(f"completed judge result drift for {question_id}")
    if existing is None or status == "complete" or existing.get("judge_status") != "complete":
        rows[question_id] = candidate


def _load_existing_judgements(
    output: Path,
    progress: Path,
    *,
    selected_by_id: dict[str, tuple[int, dict[str, Any]]],
    answers: dict[str, dict[str, Any]],
    contract_sha256: str,
    shard_index: int,
    shard_count: int,
) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    if output.exists():
        payload = json.loads(output.read_text(encoding="utf-8"))
        if not isinstance(payload, dict) or payload.get("schema") != JUDGE_SCHEMA:
            raise ProtocolError(f"invalid judge snapshot: {output}")
        if payload.get("contract_sha256") != contract_sha256:
            raise ProtocolError(f"judge contract mismatch in {output}")
        if payload.get("shard") != {
            "index": shard_index,
            "count": shard_count,
            "policy": "dataset_index_modulo",
        }:
            raise ProtocolError(f"judge shard mismatch in {output}")
        saved_rows = payload.get("results", [])
        if not isinstance(saved_rows, list):
            raise ProtocolError(f"invalid judge results in {output}")
        for row in saved_rows:
            if not isinstance(row, dict):
                raise ProtocolError(f"non-object judge result in {output}")
            _merge_judge_row(
                rows,
                row,
                selected_by_id=selected_by_id,
                answers=answers,
                contract_sha256=contract_sha256,
            )

    for record in read_jsonl(progress):
        if record.get("record_type") != "judge":
            raise ProtocolError(f"unexpected progress record in {progress}")
        _merge_judge_row(
            rows,
            record,
            selected_by_id=selected_by_id,
            answers=answers,
            contract_sha256=contract_sha256,
        )
    return rows


def _snapshot(
    *,
    rows: dict[str, dict[str, Any]],
    selected_by_id: dict[str, tuple[int, dict[str, Any]]],
    answers: dict[str, dict[str, Any]],
    answer_artifacts: list[dict[str, Any]],
    contract: dict[str, Any],
    contract_sha256: str,
    shard_index: int,
    shard_count: int,
) -> dict[str, Any]:
    ordered = sorted(rows.values(), key=lambda row: int(row["dataset_index"]))
    selected = len(selected_by_id)
    available_answers = sum(question_id in answers for question_id in selected_by_id)
    judged = sum(row.get("judge_status") == "complete" for row in ordered)
    errors = sum(row.get("judge_status") == "error" for row in ordered)
    correct = sum(
        int(row["judge_score"]) for row in ordered if row.get("judge_status") == "complete"
    )
    if judged == selected:
        status = "complete"
    elif available_answers < selected:
        status = "blocked_on_answers"
    elif judged + errors == selected:
        status = "complete_with_errors"
    else:
        status = "running"
    return {
        "schema": JUDGE_SCHEMA,
        "status": status,
        "protocol": contract,
        "contract_sha256": contract_sha256,
        "dataset_sha256": DATASET_SHA256,
        "answer_artifacts": answer_artifacts,
        "shard": {
            "index": shard_index,
            "count": shard_count,
            "policy": "dataset_index_modulo",
        },
        "selected": selected,
        "available_answers": available_answers,
        "missing_answers": selected - available_answers,
        "judged": judged,
        "errors": errors,
        "correct": correct,
        "accuracy": correct / judged if judged else None,
        "updated_at": utc_now(),
        "results": ordered,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Judge one deterministic LongMemEval-S shard with the frozen "
            "deepseek/deepseek-v4-pro prompt. OPENROUTER_API_KEY is read only "
            "from the environment; existing progress resumes automatically."
        )
    )
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument(
        "--answers",
        type=Path,
        required=True,
        action="append",
        help="answer snapshot; repeat for multiple generation shards",
    )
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
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--workers", type=int, default=4)
    return parser


def _derived_path(output: Path, suffix: str) -> Path:
    return output.with_name(f"{output.name}{suffix}")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    validate_shard(args.shard_index, args.shard_count)
    if args.workers <= 0:
        raise ProtocolError("--workers must be positive")

    progress = args.progress or _derived_path(args.output, ".progress.jsonl")
    state = args.state or _derived_path(args.output, ".state.json")
    entries = load_frozen_dataset(args.dataset)
    dataset_by_id = {
        str(entry["question_id"]): (dataset_index, entry)
        for dataset_index, entry in enumerate(entries)
    }
    selected = select_shard(entries, args.shard_index, args.shard_count)
    selected_by_id = {
        str(entry["question_id"]): (dataset_index, entry) for dataset_index, entry in selected
    }
    answers, answer_artifacts = _load_answer_rows(
        args.answers,
        dataset_by_id=dataset_by_id,
    )
    contract = judge_contract()
    contract_sha256 = canonical_json_sha256(contract)
    rows = _load_existing_judgements(
        args.output,
        progress,
        selected_by_id=selected_by_id,
        answers=answers,
        contract_sha256=contract_sha256,
        shard_index=args.shard_index,
        shard_count=args.shard_count,
    )
    pending = [
        (dataset_index, entry, answers[str(entry["question_id"])])
        for dataset_index, entry in selected
        if str(entry["question_id"]) in answers
        and rows.get(str(entry["question_id"]), {}).get("judge_status") != "complete"
    ]

    initial = _snapshot(
        rows=rows,
        selected_by_id=selected_by_id,
        answers=answers,
        answer_artifacts=answer_artifacts,
        contract=contract,
        contract_sha256=contract_sha256,
        shard_index=args.shard_index,
        shard_count=args.shard_count,
    )
    atomic_write_json(args.output, initial)
    atomic_write_json(
        state,
        {key: value for key, value in initial.items() if key != "results"},
    )
    print(
        json.dumps(
            {
                "event": "judge_start",
                "selected": initial["selected"],
                "available_answers": initial["available_answers"],
                "resumed_judged": initial["judged"],
                "pending": len(pending),
                "workers": args.workers,
                "judge_model": JUDGE_MODEL,
            },
            ensure_ascii=False,
        ),
        flush=True,
    )

    if pending:
        api_key = os.environ.get("OPENROUTER_API_KEY", "")
        client = V4ProClient(api_key)
        futures: dict[Future[dict[str, Any]], str] = {}
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for dataset_index, entry, answer_row in pending:
                future = pool.submit(
                    client.judge,
                    dataset_index=dataset_index,
                    entry=entry,
                    response=str(answer_row["response"]),
                    response_sha256=str(answer_row["response_sha256"]),
                    contract_sha256=contract_sha256,
                )
                futures[future] = str(entry["question_id"])

            for future in as_completed(futures):
                question_id = futures[future]
                row = future.result()
                append_jsonl(progress, row)
                _merge_judge_row(
                    rows,
                    row,
                    selected_by_id=selected_by_id,
                    answers=answers,
                    contract_sha256=contract_sha256,
                )
                snapshot = _snapshot(
                    rows=rows,
                    selected_by_id=selected_by_id,
                    answers=answers,
                    answer_artifacts=answer_artifacts,
                    contract=contract,
                    contract_sha256=contract_sha256,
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
                            "event": "judge_saved",
                            "question_id": question_id,
                            "judge_status": row["judge_status"],
                            "judge_score": row["judge_score"],
                            "judged": snapshot["judged"],
                            "correct": snapshot["correct"],
                            "selected": snapshot["selected"],
                        },
                        ensure_ascii=False,
                    ),
                    flush=True,
                )

    final = _snapshot(
        rows=rows,
        selected_by_id=selected_by_id,
        answers=answers,
        answer_artifacts=answer_artifacts,
        contract=contract,
        contract_sha256=contract_sha256,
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
            {
                key: value
                for key, value in final.items()
                if key not in ("results", "protocol", "answer_artifacts")
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    return 0 if final["status"] == "complete" else 2


if __name__ == "__main__":
    raise SystemExit(main())
