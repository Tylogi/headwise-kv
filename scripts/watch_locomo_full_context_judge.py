#!/usr/bin/env python3
import argparse
import json
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

from run_locomo_full_context_local import (
    chat_completion,
    evidence_context,
    load_json,
    load_official_prompts,
    parse_judge,
    save_output,
    summarize,
)


def safe_load_json(path: Path) -> dict[str, Any] | None:
    try:
        return load_json(path)
    except json.JSONDecodeError:
        return None
    except FileNotFoundError:
        return None


def build_sample_index(dataset_path: Path) -> dict[str, dict[str, Any]]:
    data = load_json(dataset_path)
    return {str(sample.get("sample_id", f"conv-{idx}")): sample for idx, sample in enumerate(data)}


def judge_one(
    row: dict[str, Any],
    *,
    sample_index: dict[str, dict[str, Any]],
    official: tuple[Any, Any, Any, Any],
    judge_model: str,
    judge_base_url: str,
    judge_api_key_env: str,
    use_evidence_judge: bool,
) -> dict[str, Any]:
    judge_system, get_judge_prompt, get_judge_prompt_with_evidence, preprocess_answer = official
    category = int(row["category"])
    processed_gold = preprocess_answer(category, str(row.get("gold_answer", "")))
    sample = sample_index.get(str(row.get("sample_id", "")))
    ev_ctx = ""
    if sample is not None and use_evidence_judge:
        ev_ctx = evidence_context(sample, row.get("evidence", []))

    if ev_ctx:
        judge_prompt = get_judge_prompt_with_evidence(
            category,
            str(row.get("question", "")),
            processed_gold,
            str(row.get("generated_answer", "")),
            ev_ctx,
        )
    else:
        judge_prompt = get_judge_prompt(
            category,
            str(row.get("question", "")),
            processed_gold,
            str(row.get("generated_answer", "")),
        )

    judge, judge_s = chat_completion(
        model=judge_model,
        base_url=judge_base_url,
        api_key_env=judge_api_key_env,
        messages=[{"role": "system", "content": judge_system}, {"role": "user", "content": judge_prompt}],
        max_tokens=96,
        temperature=0,
        top_p=1,
        response_format={"type": "json_object"},
        chat_template_kwargs={"enable_thinking": False},
    )
    llm_score, label = parse_judge(judge)
    judged = dict(row)
    judged.update(
        {
            "processed_gold_answer": processed_gold,
            "llm_score": llm_score,
            "judge_label": label,
            "judge_raw": judge,
            "judge_latency_s": round(judge_s, 4),
            "mode": "full_context_answer_and_stream_judge",
            "use_evidence_judge": bool(ev_ctx),
        }
    )
    return judged


def write_payload(
    out_path: Path,
    *,
    answers_path: Path,
    answer_payload: dict[str, Any],
    judged_rows: list[dict[str, Any]],
    judge_model: str,
    judge_base_url: str,
    started: float,
) -> None:
    payload = {
        "dataset": answer_payload.get("dataset", "LoCoMo-10"),
        "mode": "full_context_stream_judge",
        "answers_path": str(answers_path),
        "answer_rows_seen": len(answer_payload.get("results", [])),
        "answer_summary": answer_payload.get("summary", {}),
        "judge_model": judge_model,
        "judge_base_url": judge_base_url,
        "elapsed_s": round(time.perf_counter() - started, 3),
        "summary": summarize(judged_rows),
        "results": sorted(judged_rows, key=lambda item: (str(item.get("sample_id", "")), int(item.get("question_idx", 0)))),
    }
    save_output(out_path, payload)


def main() -> None:
    urllib.request.install_opener(urllib.request.build_opener(urllib.request.ProxyHandler({})))

    parser = argparse.ArgumentParser()
    parser.add_argument("--answers-path", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--dataset-path", type=Path, default=Path(r"E:\LongMem\SpeculativeMemory-v3\memory_benchmark\data\locomo10.json"))
    parser.add_argument("--memory-benchmarks-root", type=Path, default=Path(r"E:\LongMem\SpeculativeMemory-v3\external\memory-benchmarks-main"))
    parser.add_argument("--judge-model", default="openai/gpt-4o-mini")
    parser.add_argument("--judge-base-url", default="https://openrouter.ai/api/v1")
    parser.add_argument("--judge-api-key-env", default="OPENROUTER_API_KEY")
    parser.add_argument("--poll-seconds", type=float, default=10.0)
    parser.add_argument("--until-total", type=int, default=1540)
    parser.add_argument("--max-new", type=int, default=0)
    parser.add_argument("--use-evidence-judge", action="store_true")
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()

    answers_path = args.answers_path.resolve()
    out_path = args.out or answers_path.with_name(answers_path.stem + "_stream_judged.json")
    sample_index = build_sample_index(args.dataset_path)
    official = load_official_prompts(args.memory_benchmarks_root)

    judged_rows: list[dict[str, Any]] = []
    judged_ids: set[str] = set()
    if out_path.exists():
        old = load_json(out_path)
        judged_rows = old.get("results", [])
        judged_ids = {str(row["task_id"]) for row in judged_rows}

    started = time.perf_counter()
    print(f"watching={answers_path}", flush=True)
    print(f"out={out_path}", flush=True)
    print(f"resume_judged={len(judged_ids)}", flush=True)

    while True:
        answer_payload = safe_load_json(answers_path)
        if answer_payload is None:
            time.sleep(args.poll_seconds)
            continue

        rows = answer_payload.get("results", [])
        new_rows = [
            row
            for row in rows
            if str(row.get("task_id", "")) not in judged_ids
            and str(row.get("category", "")) in {"1", "2", "3", "4"}
            and str(row.get("generated_answer", "")).strip()
        ]
        if args.max_new > 0:
            new_rows = new_rows[: args.max_new]

        for row in new_rows:
            judged = judge_one(
                row,
                sample_index=sample_index,
                official=official,
                judge_model=args.judge_model,
                judge_base_url=args.judge_base_url,
                judge_api_key_env=args.judge_api_key_env,
                use_evidence_judge=args.use_evidence_judge,
            )
            judged_rows.append(judged)
            judged_ids.add(str(judged["task_id"]))
            write_payload(
                out_path,
                answers_path=answers_path,
                answer_payload=answer_payload,
                judged_rows=judged_rows,
                judge_model=args.judge_model,
                judge_base_url=args.judge_base_url,
                started=started,
            )
            summary = summarize(judged_rows)
            print(
                f"[{len(judged_rows)}/{len(rows)} seen] {judged['task_id']} "
                f"score={judged['llm_score']} acc={summary['accuracy']} "
                f"judge={judged['judge_latency_s']:.2f}s",
                flush=True,
            )

        write_payload(
            out_path,
            answers_path=answers_path,
            answer_payload=answer_payload,
            judged_rows=judged_rows,
            judge_model=args.judge_model,
            judge_base_url=args.judge_base_url,
            started=started,
        )

        if args.once:
            break
        if len(rows) >= args.until_total and len(judged_ids) >= len(rows):
            break
        time.sleep(args.poll_seconds)

    print(out_path, flush=True)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
