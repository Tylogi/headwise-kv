#!/usr/bin/env python3
import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def resolve_api_key(env_spec: str) -> str | None:
    if env_spec.strip().lower() in {"", "none", "no", "false"}:
        return None
    for name in [part.strip() for part in env_spec.split(",") if part.strip()]:
        value = os.environ.get(name)
        if value:
            return value
    raise RuntimeError(f"API key not found in env spec: {env_spec}")


def completions_url(base_url: str) -> str:
    base_url = base_url.rstrip("/")
    if base_url.endswith("/chat/completions"):
        return base_url
    return f"{base_url}/chat/completions"


def chat_completion(
    *,
    model: str,
    base_url: str,
    api_key_env: str,
    messages: list[dict[str, str]],
    max_tokens: int,
    temperature: float | None,
    top_p: float | None,
    response_format: dict[str, str] | None = None,
    chat_template_kwargs: dict[str, Any] | None = None,
    retries: int = 5,
    timeout_s: int = 600,
) -> tuple[str, float]:
    payload: dict[str, Any] = {"model": model, "messages": messages, "max_tokens": max_tokens}
    if temperature is not None:
        payload["temperature"] = temperature
    if top_p is not None:
        payload["top_p"] = top_p
    if response_format is not None:
        payload["response_format"] = response_format
    if chat_template_kwargs is not None:
        payload["chat_template_kwargs"] = chat_template_kwargs

    headers = {"Content-Type": "application/json"}
    api_key = resolve_api_key(api_key_env)
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    last_error: Exception | None = None
    for attempt in range(retries):
        request = urllib.request.Request(completions_url(base_url), data=data, headers=headers, method="POST")
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(request, timeout=timeout_s) as response:
                raw = response.read().decode("utf-8")
            elapsed = time.perf_counter() - t0
            obj = json.loads(raw)
            return (obj["choices"][0]["message"].get("content") or "").strip(), elapsed
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            last_error = RuntimeError(f"HTTP {exc.code}: {body[:1000]}")
        except Exception as exc:
            last_error = exc
        time.sleep(min(2**attempt, 16))
    raise RuntimeError(str(last_error) if last_error else "chat completion failed")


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
    for tok in ref:
        ref_counts[tok] = ref_counts.get(tok, 0) + 1
    overlap = 0
    for tok in pred:
        count = ref_counts.get(tok, 0)
        if count > 0:
            overlap += 1
            ref_counts[tok] = count - 1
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


CATEGORY_LABELS = {
    "1": "Multi-hop",
    "2": "Temporal",
    "3": "Open-domain",
    "4": "Single-hop",
    "5": "Adversarial",
}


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


def evidence_context(sample: dict[str, Any], evidence_ids: list[str]) -> str:
    wanted = {str(item) for item in evidence_ids}
    if not wanted:
        return ""
    conversation = sample["conversation"]
    session_dates: dict[str, str] = {}
    for key, value in conversation.items():
        if key.startswith("session_") and key.endswith("_date_time"):
            session_num = key.replace("session_", "").replace("_date_time", "")
            session_dates[session_num] = str(value)
    lines: list[str] = []
    for key, turns in conversation.items():
        if not (key.startswith("session_") and isinstance(turns, list)):
            continue
        for turn in turns:
            dia_id = str(turn.get("dia_id", ""))
            if dia_id not in wanted:
                continue
            speaker = turn.get("speaker", "")
            text = turn.get("text", "")
            dia_match = re.match(r"D(\d+):", dia_id)
            date_suffix = ""
            if dia_match:
                date = session_dates.get(dia_match.group(1), "")
                if date:
                    date_suffix = f", said on {date}"
            lines.append(f'[{dia_id}{date_suffix}] {speaker}: "{text}"')
    return "\n".join(lines)


def parse_judge(text: str) -> tuple[int, str]:
    match = re.search(r"\{[^{}]*\}", text)
    payload = match.group(0) if match else text
    try:
        obj = json.loads(payload)
        label = str(obj.get("label", "")).upper()
    except Exception:
        label = text.strip().upper()
    return (1 if "CORRECT" in label and "WRONG" not in label else 0, label)


def load_official_prompts(root: Path):
    sys.path.insert(0, str(root))
    from benchmarks.locomo.prompts import (  # type: ignore
        JUDGE_SYSTEM_PROMPT,
        get_judge_prompt,
        get_judge_prompt_with_evidence,
        preprocess_answer,
    )

    return JUDGE_SYSTEM_PROMPT, get_judge_prompt, get_judge_prompt_with_evidence, preprocess_answer


def build_tasks(data: list[dict[str, Any]], categories: set[str], limit: int) -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []
    for conv_idx, sample in enumerate(data):
        sample_id = str(sample.get("sample_id", f"conv-{conv_idx}"))
        for question_idx, qa in enumerate(sample.get("qa", []), start=1):
            category = str(qa.get("category", ""))
            if categories and category not in categories:
                continue
            tasks.append(
                {
                    "sample": sample,
                    "sample_id": sample_id,
                    "conversation_idx": conv_idx,
                    "question_idx": question_idx,
                    "task_id": f"{sample_id}:{question_idx}",
                    "qa": qa,
                    "category": category,
                }
            )
            if limit > 0 and len(tasks) >= limit:
                return tasks
    return tasks


def summarize(results: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(results)
    scored = [row for row in results if row.get("llm_score") is not None]
    by_category: dict[str, Any] = {}
    for category in sorted({str(row.get("category", "")) for row in results}):
        rows = [row for row in results if str(row.get("category", "")) == category]
        scored_rows = [row for row in rows if row.get("llm_score") is not None]
        by_category[category] = {
            "label": rows[0].get("category_label", category) if rows else category,
            "total": len(rows),
            "correct": sum(int(row["llm_score"]) for row in scored_rows) if scored_rows else None,
            "accuracy": (
                round(sum(int(row["llm_score"]) for row in scored_rows) / len(scored_rows), 4)
                if scored_rows
                else None
            ),
        }
    return {
        "total": n,
        "scored_total": len(scored),
        "correct": sum(int(row["llm_score"]) for row in scored) if scored else None,
        "accuracy": round(sum(int(row["llm_score"]) for row in scored) / len(scored), 4) if scored else None,
        "avg_bleu1": round(sum(float(row.get("bleu_score", 0.0)) for row in results) / n, 4) if n else 0.0,
        "avg_f1": round(sum(float(row.get("f1_score", 0.0)) for row in results) / n, 4) if n else 0.0,
        "avg_answer_latency_s": round(sum(float(row.get("answer_latency_s", 0.0)) for row in results) / n, 4) if n else 0.0,
        "avg_judge_latency_s": round(sum(float(row.get("judge_latency_s", 0.0)) for row in results) / n, 4) if n else 0.0,
        "by_category": by_category,
    }


def save_output(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-path", type=Path, default=Path(r"E:\LongMem\SpeculativeMemory-v3\memory_benchmark\data\locomo10.json"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--answer-model", required=True)
    parser.add_argument("--answer-base-url", required=True)
    parser.add_argument("--answer-api-key-env", default="none")
    parser.add_argument("--judge-model", default="")
    parser.add_argument("--judge-base-url", default="https://openrouter.ai/api/v1")
    parser.add_argument("--judge-api-key-env", default="OPENROUTER_API_KEY")
    parser.add_argument("--memory-benchmarks-root", type=Path, default=Path(r"E:\LongMem\SpeculativeMemory-v3\external\memory-benchmarks-main"))
    parser.add_argument("--categories", default="1,2,3,4")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--max-answer-tokens", type=int, default=256)
    parser.add_argument("--answer-temperature", type=float, default=None)
    parser.add_argument("--answer-top-p", type=float, default=None)
    parser.add_argument("--disable-thinking", action="store_true")
    parser.add_argument("--with-judge", action="store_true")
    parser.add_argument("--use-evidence-judge", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    data = load_json(args.dataset_path)
    categories = {item.strip() for item in args.categories.split(",") if item.strip()}
    tasks = build_tasks(data, categories, args.limit)

    official = None
    if args.with_judge:
        if not args.judge_model:
            raise RuntimeError("--judge-model is required when --with-judge is set")
        official = load_official_prompts(args.memory_benchmarks_root)

    results: list[dict[str, Any]] = []
    done: set[str] = set()
    if args.resume and args.out.exists():
        old = load_json(args.out)
        results = old.get("results", [])
        done = {str(row["task_id"]) for row in results}
    pending = [task for task in tasks if task["task_id"] not in done]
    started = time.perf_counter()
    print(f"tasks={len(tasks)} pending={len(pending)} out={args.out}")

    def run_task(task: dict[str, Any]) -> dict[str, Any]:
        qa = task["qa"]
        prompt = build_answer_prompt(task["sample"], qa)
        answer, answer_s = chat_completion(
            model=args.answer_model,
            base_url=args.answer_base_url,
            api_key_env=args.answer_api_key_env,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=args.max_answer_tokens,
            temperature=args.answer_temperature,
            top_p=args.answer_top_p,
            chat_template_kwargs={"enable_thinking": False} if args.disable_thinking else None,
        )

        judge = None
        judge_s = 0.0
        llm_score = None
        label = None
        processed_gold = str(qa.get("answer", ""))
        if args.with_judge:
            assert official is not None
            judge_system, get_judge_prompt, get_judge_prompt_with_evidence, preprocess_answer = official
            category_int = int(task["category"])
            processed_gold = preprocess_answer(category_int, processed_gold)
            ev_ctx = evidence_context(task["sample"], qa.get("evidence", []))
            if args.use_evidence_judge and ev_ctx:
                judge_prompt = get_judge_prompt_with_evidence(category_int, qa.get("question", ""), processed_gold, answer, ev_ctx)
            else:
                judge_prompt = get_judge_prompt(category_int, qa.get("question", ""), processed_gold, answer)
            judge, judge_s = chat_completion(
                model=args.judge_model,
                base_url=args.judge_base_url,
                api_key_env=args.judge_api_key_env,
                messages=[{"role": "system", "content": judge_system}, {"role": "user", "content": judge_prompt}],
                max_tokens=96,
                temperature=0,
                top_p=1,
                response_format={"type": "json_object"},
            )
            llm_score, label = parse_judge(judge)

        return {
            "system": "full_context_local",
            "task_id": task["task_id"],
            "sample_id": task["sample_id"],
            "conversation_idx": task["conversation_idx"],
            "question_idx": task["question_idx"],
            "question": str(qa.get("question", "")),
            "category": task["category"],
            "category_label": CATEGORY_LABELS.get(task["category"], task["category"]),
            "gold_answer": str(qa.get("answer", "")),
            "processed_gold_answer": processed_gold,
            "generated_answer": answer,
            "llm_score": llm_score,
            "judge_label": label,
            "judge_raw": judge,
            "bleu_score": round(bleu1(answer, str(qa.get("answer", ""))), 4),
            "f1_score": round(f1_score(answer, str(qa.get("answer", ""))), 4),
            "answer_latency_s": round(answer_s, 4),
            "judge_latency_s": round(judge_s, 4),
            "evidence": qa.get("evidence", []),
            "mode": "full_context_answer_and_judge" if args.with_judge else "full_context_answer_only",
        }

    with ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as executor:
        futures = [executor.submit(run_task, task) for task in pending]
        for idx, future in enumerate(as_completed(futures), start=1):
            result = future.result()
            results.append(result)
            payload = {
                "dataset": "LoCoMo-10",
                "mode": "full_context",
                "dataset_path": str(args.dataset_path),
                "answer_model": args.answer_model,
                "answer_base_url": args.answer_base_url,
                "judge_model": args.judge_model if args.with_judge else None,
                "judge_base_url": args.judge_base_url if args.with_judge else None,
                "categories": sorted(categories),
                "limit": args.limit,
                "concurrency": args.concurrency,
                "elapsed_s": round(time.perf_counter() - started, 3),
                "summary": summarize(results),
                "results": sorted(results, key=lambda row: (row["sample_id"], int(row["question_idx"]))),
            }
            save_output(args.out, payload)
            print(
                f"[{idx}/{len(pending)}] {result['task_id']} cat={result['category']} "
                f"score={result['llm_score']} ans={result['answer_latency_s']:.2f}s judge={result['judge_latency_s']:.2f}s"
            )

    final = load_json(args.out)
    print(json.dumps(final["summary"], ensure_ascii=False, indent=2))
    print(args.out)


if __name__ == "__main__":
    main()
