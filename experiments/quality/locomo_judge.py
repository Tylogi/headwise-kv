#!/usr/bin/env python3
"""Judge completed LoCoMo answer shards with the frozen evidence-aware protocol."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import time
import urllib.error
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

CATEGORY_LABELS = {
    "1": "Multi-hop",
    "2": "Temporal",
    "3": "Open-domain",
    "4": "Single-hop",
}
EXPECTED_CATEGORY_COUNTS = {"1": 282, "2": 321, "3": 96, "4": 841}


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


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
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


def latest_answer_successes(paths: list[Path]) -> dict[str, dict[str, Any]]:
    successes: dict[str, dict[str, Any]] = {}
    for path in paths:
        for row in read_jsonl(path):
            if row.get("status") == "ok":
                successes[str(row["task_id"])] = row
    return successes


def latest_judge_successes(path: Path) -> dict[str, dict[str, Any]]:
    successes: dict[str, dict[str, Any]] = {}
    for row in read_jsonl(path):
        if row.get("judge_status") == "ok":
            successes[str(row["task_id"])] = row
    return successes


def load_prompts(prompt_doc_path: Path):
    """Use the same evidence and no-evidence templates for every category."""
    prompt_doc = prompt_doc_path.read_text(encoding="utf-8")
    blocks = re.findall(r"```text\n(.*?)\n```", prompt_doc, flags=re.DOTALL)
    if len(blocks) != 3:
        raise ValueError("missing LoCoMo prompt template")
    system, evidence_template, plain_template = blocks

    def render(category, question, answer, response, evidence=None):
        template = plain_template if evidence is None else evidence_template
        return template.format(
            question=question, answer=answer, response=response, evidence_context=evidence
        )

    def preprocess(category, answer):
        return answer.partition(";")[0].strip() if category == 3 and ";" in answer else answer

    return system, render, render, preprocess


def build_sample_index(dataset_path: Path) -> dict[str, dict[str, Any]]:
    data = read_json(dataset_path)
    if not isinstance(data, list):
        raise TypeError("LoCoMo dataset root is not a list")
    return {
        str(sample.get("sample_id", f"conv-{index}")): sample for index, sample in enumerate(data)
    }


def evidence_context(sample: dict[str, Any], evidence_ids: list[str]) -> str:
    wanted = {str(item) for item in evidence_ids}
    if not wanted:
        return ""
    conversation = sample["conversation"]
    session_dates: dict[str, str] = {}
    for key, value in conversation.items():
        if key.startswith("session_") and key.endswith("_date_time"):
            session_number = key.removeprefix("session_").removesuffix("_date_time")
            session_dates[session_number] = str(value)
    lines: list[str] = []
    for key, turns in conversation.items():
        if not (key.startswith("session_") and isinstance(turns, list)):
            continue
        for turn in turns:
            dialogue_id = str(turn.get("dia_id", ""))
            if dialogue_id not in wanted:
                continue
            match = re.match(r"D(\d+):", dialogue_id)
            date_suffix = ""
            if match:
                date = session_dates.get(match.group(1), "")
                if date:
                    date_suffix = f", said on {date}"
            lines.append(
                f'[{dialogue_id}{date_suffix}] {turn.get("speaker", "")}: "{turn.get("text", "")}"'
            )
    return "\n".join(lines)


def completions_url(base_url: str) -> str:
    base_url = base_url.rstrip("/")
    if base_url.endswith("/chat/completions"):
        return base_url
    return f"{base_url}/chat/completions"


def parse_label(content: str) -> tuple[int, str]:
    candidate = content.strip()
    if candidate.startswith("```"):
        candidate = re.sub(r"^```(?:json)?\s*", "", candidate, flags=re.IGNORECASE)
        candidate = re.sub(r"\s*```$", "", candidate)
    label = ""
    try:
        value = json.loads(candidate)
        if isinstance(value, dict):
            label = str(value.get("label", "")).strip().upper()
    except json.JSONDecodeError:
        match = re.search(
            r'["\']?label["\']?\s*:\s*["\']?(CORRECT|WRONG)',
            candidate,
            flags=re.IGNORECASE,
        )
        if match:
            label = match.group(1).upper()
    if label not in {"CORRECT", "WRONG"}:
        raise ValueError(f"judge returned no valid label: {candidate[:300]}")
    return (1 if label == "CORRECT" else 0), label


def post_judge(
    *,
    endpoint: str,
    api_key: str,
    model: str,
    system_prompt: str,
    judge_prompt: str,
    timeout_s: int,
    max_attempts: int,
) -> tuple[str, float, str | None]:
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": judge_prompt},
        ],
        "max_tokens": 96,
        "temperature": 0,
        "top_p": 1,
        "response_format": {"type": "json_object"},
        "chat_template_kwargs": {"enable_thinking": False},
    }
    encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    last_error: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        started = time.perf_counter()
        request = urllib.request.Request(
            completions_url(endpoint),
            data=encoded,
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout_s) as response:
                body = json.loads(response.read().decode("utf-8"))
            choices = body.get("choices")
            if not isinstance(choices, list) or not choices:
                raise RuntimeError(f"judge response has no choices: {str(body)[:500]}")
            content = choices[0].get("message", {}).get("content")
            if not isinstance(content, str) or not content.strip():
                raise RuntimeError(f"judge response has no content: {str(body)[:500]}")
            parse_label(content)
            return (
                content.strip(),
                time.perf_counter() - started,
                str(body.get("model")) if body.get("model") is not None else None,
            )
        except urllib.error.HTTPError as error:
            body = error.read().decode("utf-8", errors="replace")
            last_error = RuntimeError(f"HTTP {error.code}: {body[:1000]}")
        except Exception as error:
            last_error = error
        if attempt < max_attempts:
            time.sleep(min(2**attempt, 30))
    raise RuntimeError(str(last_error) if last_error else "judge request failed")


def judge_one(
    row: dict[str, Any],
    *,
    sample_index: dict[str, dict[str, Any]],
    official: tuple[Any, Any, Any, Any],
    endpoint: str,
    api_key: str,
    model: str,
    timeout_s: int,
    max_attempts: int,
) -> dict[str, Any]:
    judge_system, get_judge_prompt, get_evidence_prompt, preprocess_answer = official
    category = int(row["category"])
    processed_gold = preprocess_answer(category, str(row.get("gold_answer", "")))
    sample = sample_index.get(str(row.get("sample_id", "")))
    if sample is None:
        raise KeyError(f"missing dataset sample for {row.get('sample_id')}")
    context = evidence_context(sample, row.get("evidence", []))
    if context:
        prompt = get_evidence_prompt(
            category,
            str(row.get("question", "")),
            processed_gold,
            str(row.get("generated_answer", "")),
            context,
        )
    else:
        prompt = get_judge_prompt(
            category,
            str(row.get("question", "")),
            processed_gold,
            str(row.get("generated_answer", "")),
        )
    raw, elapsed, routed_model = post_judge(
        endpoint=endpoint,
        api_key=api_key,
        model=model,
        system_prompt=judge_system,
        judge_prompt=prompt,
        timeout_s=timeout_s,
        max_attempts=max_attempts,
    )
    score, label = parse_label(raw)
    judged = dict(row)
    judged.update(
        {
            "answer_status": row.get("status"),
            "status": "ok",
            "judge_status": "ok",
            "judge_recorded_at": utc_now(),
            "processed_gold_answer": processed_gold,
            "llm_score": score,
            "judge_label": label,
            "judge_raw": raw,
            "judge_latency_s": round(elapsed, 6),
            "judge_prompt_sha256": sha256_text(
                json.dumps(
                    [
                        {"role": "system", "content": judge_system},
                        {"role": "user", "content": prompt},
                    ],
                    ensure_ascii=False,
                    sort_keys=True,
                )
            ),
            "judge_routed_model": routed_model,
            "use_evidence_judge": bool(context),
        }
    )
    return judged


def summarize(
    answers: dict[str, dict[str, Any]],
    judged: dict[str, dict[str, Any]],
    error_attempts: int,
    *,
    judge_model: str,
    workers: int,
) -> dict[str, Any]:
    rows = list(judged.values())
    by_category: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_category[str(row["category"])].append(row)
    return {
        "schema_version": 1,
        "updated_at": utc_now(),
        "dataset": "LoCoMo-10",
        "mode": "full_context_incremental_evidence_judge",
        "answer_rows_seen": len(answers),
        "judge_model": judge_model,
        "judge_temperature": 0,
        "workers": workers,
        "error_attempts": error_attempts,
        "summary": {
            "total": len(rows),
            "scored_total": len(rows),
            "correct": sum(int(row["llm_score"]) for row in rows),
            "accuracy": (
                round(sum(int(row["llm_score"]) for row in rows) / len(rows), 4) if rows else None
            ),
            "avg_bleu1": (
                round(sum(float(row.get("bleu_score", 0.0)) for row in rows) / len(rows), 4)
                if rows
                else None
            ),
            "avg_f1": (
                round(sum(float(row.get("f1_score", 0.0)) for row in rows) / len(rows), 4)
                if rows
                else None
            ),
            "avg_answer_latency_s": (
                round(
                    sum(float(row.get("answer_latency_s", 0.0)) for row in rows) / len(rows),
                    4,
                )
                if rows
                else None
            ),
            "avg_judge_latency_s": (
                round(
                    sum(float(row.get("judge_latency_s", 0.0)) for row in rows) / len(rows),
                    4,
                )
                if rows
                else None
            ),
            "by_category": {
                category: {
                    "label": CATEGORY_LABELS[category],
                    "total": len(category_rows),
                    "correct": sum(int(row["llm_score"]) for row in category_rows),
                    "accuracy": round(
                        sum(int(row["llm_score"]) for row in category_rows) / len(category_rows),
                        4,
                    ),
                }
                for category, category_rows in sorted(by_category.items())
            },
        },
    }


def main() -> int:
    urllib.request.install_opener(urllib.request.build_opener(urllib.request.ProxyHandler({})))
    parser = argparse.ArgumentParser()
    parser.add_argument("--answer-shard", type=Path, action="append", required=True)
    parser.add_argument("--dataset-path", type=Path, required=True)
    parser.add_argument("--prompt-doc-path", type=Path, required=True)
    parser.add_argument("--prompt-doc-commit", required=True)
    parser.add_argument("--expected-prompt-doc-sha256", required=True)
    parser.add_argument("--prompt-source-snapshot-sha256", required=True)
    parser.add_argument("--out-jsonl", type=Path, required=True)
    parser.add_argument("--summary-json", type=Path, required=True)
    parser.add_argument("--contract-json", type=Path, required=True)
    parser.add_argument("--judge-endpoint", required=True)
    parser.add_argument("--judge-model", required=True)
    parser.add_argument("--api-key-env", default="OPENROUTER_API_KEY")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--timeout-s", type=int, default=600)
    parser.add_argument("--max-attempts", type=int, default=7)
    args = parser.parse_args()

    normalized_answer_shards = [path.resolve() for path in args.answer_shard]
    if len(set(normalized_answer_shards)) != len(normalized_answer_shards):
        parser.error("--answer-shard paths must be unique")
    if args.workers < 1:
        parser.error("--workers must be positive")
    prompt_doc_sha256 = sha256_file(args.prompt_doc_path)
    if prompt_doc_sha256 != args.expected_prompt_doc_sha256:
        raise RuntimeError(
            f"prompt document hash mismatch: {prompt_doc_sha256} != "
            f"{args.expected_prompt_doc_sha256}"
        )
    prompt_doc_text = args.prompt_doc_path.read_text(encoding="utf-8")
    if args.prompt_source_snapshot_sha256 not in prompt_doc_text:
        raise RuntimeError("prompt document does not contain the declared source snapshot SHA256")
    api_key = os.environ.get(args.api_key_env, "")
    if not api_key:
        raise RuntimeError(f"API key is absent from {args.api_key_env}")

    answers = latest_answer_successes(args.answer_shard)
    if len(answers) != 1540:
        raise RuntimeError(f"expected 1540 completed answers, found {len(answers)}")
    category_counts: dict[str, int] = defaultdict(int)
    for row in answers.values():
        category_counts[str(row["category"])] += 1
    if dict(category_counts) != EXPECTED_CATEGORY_COUNTS:
        raise RuntimeError(
            f"answer category counts {dict(category_counts)} != {EXPECTED_CATEGORY_COUNTS}"
        )

    contract = {
        "schema_version": 1,
        "created_at": utc_now(),
        "dataset": "LoCoMo-10",
        "dataset_path": str(args.dataset_path),
        "dataset_sha256": sha256_file(args.dataset_path),
        "answer_shards": {str(path): sha256_file(path) for path in args.answer_shard},
        "answer_total": len(answers),
        "category_counts": EXPECTED_CATEGORY_COUNTS,
        "judge_endpoint": completions_url(args.judge_endpoint),
        "judge_model": args.judge_model,
        "judge_temperature": 0,
        "judge_top_p": 1,
        "judge_max_tokens": 96,
        "judge_workers": args.workers,
        "response_format": {"type": "json_object"},
        "thinking": "off; chat_template_kwargs.enable_thinking=false",
        "evidence_aware": True,
        "prompt_doc_path": str(args.prompt_doc_path),
        "prompt_doc_commit": args.prompt_doc_commit,
        "prompt_doc_sha256": prompt_doc_sha256,
        "prompt_source_snapshot_sha256": args.prompt_source_snapshot_sha256,
        "prompt_selection": (
            "documented evidence prompt for rows with evidence; source-module "
            "non-evidence fallback for the four dataset rows without evidence"
        ),
        "api_key_source": f"environment:{args.api_key_env}",
        "api_key_recorded": False,
    }
    if args.contract_json.exists():
        old_contract = read_json(args.contract_json)
        immutable_keys = (
            "dataset_sha256",
            "answer_shards",
            "judge_endpoint",
            "judge_model",
            "prompt_doc_commit",
            "prompt_doc_sha256",
            "prompt_source_snapshot_sha256",
        )
        mismatches = [key for key in immutable_keys if old_contract.get(key) != contract.get(key)]
        if mismatches:
            raise RuntimeError(f"resume contract mismatch in fields: {', '.join(mismatches)}")
    else:
        atomic_write_json(args.contract_json, contract)

    sample_index = build_sample_index(args.dataset_path)
    official = load_prompts(args.prompt_doc_path)
    all_judge_rows = read_jsonl(args.out_jsonl)
    judged = latest_judge_successes(args.out_jsonl)
    pending = [row for task_id, row in sorted(answers.items()) if task_id not in judged]
    print(
        f"answers={len(answers)} judged={len(judged)} pending={len(pending)} "
        f"workers={args.workers}",
        flush=True,
    )

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        future_rows = {
            executor.submit(
                judge_one,
                row,
                sample_index=sample_index,
                official=official,
                endpoint=args.judge_endpoint,
                api_key=api_key,
                model=args.judge_model,
                timeout_s=args.timeout_s,
                max_attempts=args.max_attempts,
            ): row
            for row in pending
        }
        for ordinal, future in enumerate(as_completed(future_rows), start=1):
            answer_row = future_rows[future]
            try:
                result = future.result()
                judged[str(result["task_id"])] = result
                label = result["judge_label"]
                latency = float(result["judge_latency_s"])
            except Exception as error:
                result = {
                    "schema_version": 1,
                    "judge_recorded_at": utc_now(),
                    "judge_status": "error",
                    "task_id": answer_row["task_id"],
                    "sample_id": answer_row.get("sample_id"),
                    "category": answer_row.get("category"),
                    "error": f"{type(error).__name__}: {error}",
                }
                label = "ERROR"
                latency = 0.0
            append_jsonl(args.out_jsonl, result)
            all_judge_rows.append(result)
            error_attempts = sum(1 for row in all_judge_rows if row.get("judge_status") != "ok")
            if ordinal % 10 == 0 or ordinal == len(pending):
                atomic_write_json(
                    args.summary_json,
                    summarize(
                        answers,
                        judged,
                        error_attempts,
                        judge_model=args.judge_model,
                        workers=args.workers,
                    ),
                )
            print(
                f"[{ordinal}/{len(pending)}] {answer_row['task_id']} "
                f"label={label} judge={latency:.2f}s total={len(judged)}/1540",
                flush=True,
            )

    error_attempts = sum(1 for row in all_judge_rows if row.get("judge_status") != "ok")
    final_summary = summarize(
        answers,
        judged,
        error_attempts,
        judge_model=args.judge_model,
        workers=args.workers,
    )
    atomic_write_json(args.summary_json, final_summary)
    print(json.dumps(final_summary, ensure_ascii=False, indent=2), flush=True)
    return 0 if len(judged) == 1540 else 2


if __name__ == "__main__":
    raise SystemExit(main())
