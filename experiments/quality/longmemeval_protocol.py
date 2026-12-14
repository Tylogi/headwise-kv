"""Frozen LongMemEval-S generation and V4-Pro judging protocol.

The constants and prompt text in this module intentionally mirror the formal
LongMemEval-S source package.  Runtime entry points import this module so that
generation and judging cannot silently drift between hosts or shards.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

PROTOCOL_VERSION = "longmemeval-s-qwen35-9b-20260730-v1"
ANSWER_SCHEMA = "longmemeval-s-answer-shard-v1"
JUDGE_SCHEMA = "longmemeval-s-v4pro-judge-shard-v1"

DATASET_SHA256 = "d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442"
DATASET_ROWS = 500
DATASET_NAME = "longmemeval_s_cleaned.json"

CONTEXT_TOKENS = 131_072
MAX_INPUT_TOKENS = 122_880
MAX_ANSWER_TOKENS = 8_192
ANSWER_TEMPERATURE = 0.0
ANSWER_TOP_P = 1.0
ANSWER_TOP_K = 1
ANSWER_MIN_P = 0.0
ANSWER_SEED = 42
ANSWER_REPEAT_PENALTY = 1.0
ANSWER_PRESENCE_PENALTY = 0.0
ANSWER_FREQUENCY_PENALTY = 0.0

JUDGE_URL = "https://openrouter.ai/api/v1/chat/completions"
JUDGE_MODEL = "deepseek/deepseek-v4-pro"
JUDGE_TEMPERATURE = 0.0
JUDGE_MAX_TOKENS = 1024
JUDGE_TIMEOUT_S = 300.0
JUDGE_MAX_ATTEMPTS = 10
JUDGE_INITIAL_BACKOFF_S = 2.0
JUDGE_MAX_BACKOFF_S = 60.0

GENERATION_RUNNER_SOURCE_SHA256 = "24656f332f0b43540686072e4f5449b1bbf89fc7c4422acc717be6f9623ff7b2"
GENERATION_PROMPT_SOURCE_SHA256 = "dd922f5650c817d633d2cfe1e47f1de16b88b531f6403866fe0c35b1f66a9c91"
V4PRO_JUDGE_SOURCE_SHA256 = "3a20e5e4a76c7f7e81f79ce74bb51162bf05720286155b9c2bdf0dd66ee37e12"
OFFICIAL_LONGMEMEVAL_COMMIT = "9e0b455f4ef0e2ab8f2e582289761153549043fc"
OFFICIAL_EVALUATOR_SHA256 = "ecce9c4c79dc89d99534ac17b383a5cbb5b9f0c69ee98adaf0684742e3d95251"

QUESTION_TYPES = frozenset(
    {
        "knowledge-update",
        "multi-session",
        "single-session-assistant",
        "single-session-preference",
        "single-session-user",
        "temporal-reasoning",
    }
)


class ProtocolError(RuntimeError):
    """Raised when an artifact or request would violate the frozen protocol."""


def utc_now() -> str:
    """Return a stable, timezone-aware timestamp."""

    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_json_sha256(payload: Any) -> str:
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return sha256_bytes(encoded)


def atomic_write_json(path: Path, payload: Any) -> None:
    """Durably replace *path* with JSON without exposing a partial snapshot."""

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary = Path(handle.name)
            json.dump(payload, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        temporary = None
        try:
            directory_fd = os.open(path.parent, os.O_RDONLY)
        except OSError:
            return
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def append_jsonl(path: Path, payload: dict[str, Any]) -> None:
    """Repair a crash-truncated tail, then append and fsync one JSONL record."""

    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    with path.open("a+b") as handle:
        handle.seek(0)
        raw = handle.read()
        if raw and not raw.endswith(b"\n"):
            last_newline = raw.rfind(b"\n")
            tail = raw[last_newline + 1 :]
            try:
                tail_record = json.loads(tail)
            except (UnicodeDecodeError, json.JSONDecodeError):
                # read_jsonl() deliberately ignores this same crash tail. Drop
                # it before resuming so the next valid record cannot be glued
                # onto an invalid fragment.
                handle.truncate(last_newline + 1)
            else:
                if not isinstance(tail_record, dict):
                    raise ProtocolError(
                        f"unterminated final JSONL record in {path} is not an object"
                    )
                # A complete record may have reached disk just before its
                # newline. Preserve it and restore the delimiter.
                handle.write(b"\n")
        handle.write(encoded)
        handle.write(b"\n")
        handle.flush()
        os.fsync(handle.fileno())


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read JSONL, tolerating only a truncated final record after a crash."""

    if not path.exists():
        return []
    raw = path.read_bytes()
    lines = raw.splitlines()
    records: list[dict[str, Any]] = []
    for index, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            is_truncated_tail = index == len(lines) - 1 and not raw.endswith(b"\n")
            if is_truncated_tail:
                break
            raise ProtocolError(f"invalid JSONL record {index + 1} in {path}") from exc
        if not isinstance(row, dict):
            raise ProtocolError(f"JSONL record {index + 1} in {path} is not an object")
        records.append(row)
    return records


def validate_dataset_entries(
    entries: Any,
    *,
    expected_rows: int | None = DATASET_ROWS,
) -> list[dict[str, Any]]:
    """Validate the fields that the frozen prompt and evaluator consume."""

    if not isinstance(entries, list):
        raise ProtocolError("LongMemEval-S dataset root must be a JSON list")
    if expected_rows is not None and len(entries) != expected_rows:
        raise ProtocolError(
            f"LongMemEval-S dataset has {len(entries)} rows; expected {expected_rows}"
        )

    seen: set[str] = set()
    validated: list[dict[str, Any]] = []
    for index, entry in enumerate(entries):
        if not isinstance(entry, dict):
            raise ProtocolError(f"dataset row {index} is not an object")
        question_id = str(entry.get("question_id", ""))
        if not question_id:
            raise ProtocolError(f"dataset row {index} has no question_id")
        if question_id in seen:
            raise ProtocolError(f"duplicate question_id: {question_id}")
        seen.add(question_id)

        question_type = str(entry.get("question_type", ""))
        if question_type not in QUESTION_TYPES:
            raise ProtocolError(f"question {question_id} has unsupported type {question_type!r}")
        for key in ("question", "answer", "question_date"):
            if key not in entry:
                raise ProtocolError(f"question {question_id} is missing {key}")
        dates = entry.get("haystack_dates")
        session_ids = entry.get("haystack_session_ids")
        sessions = entry.get("haystack_sessions")
        if not all(isinstance(value, list) for value in (dates, session_ids, sessions)):
            raise ProtocolError(f"question {question_id} has invalid session arrays")
        if not (len(dates) == len(session_ids) == len(sessions)):
            raise ProtocolError(f"question {question_id} has misaligned session arrays")
        validated.append(entry)
    return validated


def load_frozen_dataset(path: Path) -> list[dict[str, Any]]:
    """Load only the checksummed 500-question LongMemEval-S cleaned dataset."""

    if not path.is_file():
        raise ProtocolError(f"dataset does not exist: {path}")
    observed_sha = sha256_file(path)
    if observed_sha != DATASET_SHA256:
        raise ProtocolError(
            "LongMemEval-S dataset SHA256 mismatch: "
            f"observed={observed_sha} expected={DATASET_SHA256}"
        )
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ProtocolError(f"cannot decode LongMemEval-S dataset: {path}") from exc
    return validate_dataset_entries(payload)


def validate_shard(shard_index: int, shard_count: int) -> None:
    if shard_count <= 0:
        raise ProtocolError("shard_count must be positive")
    if not 0 <= shard_index < shard_count:
        raise ProtocolError(f"shard_index must be in [0, {shard_count}); got {shard_index}")


def select_shard(
    entries: Iterable[dict[str, Any]],
    shard_index: int,
    shard_count: int,
) -> list[tuple[int, dict[str, Any]]]:
    """Select a deterministic source-order modulo shard."""

    validate_shard(shard_index, shard_count)
    return [
        (dataset_index, entry)
        for dataset_index, entry in enumerate(entries)
        if dataset_index % shard_count == shard_index
    ]


def format_history(entry: dict[str, Any]) -> str:
    """Exact history formatting frozen in the formal source package."""

    lines: list[str] = []
    for index, (date, session_id, session) in enumerate(
        zip(
            entry.get("haystack_dates", []),
            entry.get("haystack_session_ids", []),
            entry.get("haystack_sessions", []),
        )
    ):
        del session_id
        lines.append(f"[Session {index + 1}] Date: {date}")
        if isinstance(session, list):
            for turn in session:
                role = turn.get("role", "?")
                content = turn.get("content", "")
                speaker = "User" if role == "user" else "Assistant"
                lines.append(f"{speaker}: {content}")
        lines.append("")
    return "\n".join(lines)


def get_answer_prompt(entry: dict[str, Any]) -> str:
    """Exact answer prompt frozen in the formal source package."""

    history = format_history(entry)
    question = entry.get("question", "")
    date = entry.get("question_date", "")
    return (
        "I will give you several history chats between you and a user. "
        "Please answer the question based on the relevant chat history.\n\n\n"
        f"History Chats:\n\n{history}\n\n"
        f"Current Date: {date}\n"
        f"Question: {question}\n"
        "Answer:"
    )


def get_v4pro_judge_prompt(
    question_type: str,
    question: str,
    answer: str,
    response: str,
) -> str:
    """Exact prompt used by the existing LongMemEval-S V4-Pro judge."""

    if question_type in (
        "single-session-user",
        "single-session-assistant",
        "multi-session",
    ):
        template = (
            "I will give you a question, a correct answer, and a response from a model. "
            "Please answer yes if the response contains the correct answer. Otherwise, "
            "answer no. If the response is equivalent to the correct answer or contains "
            "all the intermediate steps to get the correct answer, you should also answer "
            "yes. If the response only contains a subset of the information required by "
            "the answer, answer no.\n\nQuestion: {}\n\nCorrect Answer: {}\n\n"
            "Model Response: {}\n\nIs the model response correct? Answer yes or no only."
        )
    elif question_type == "temporal-reasoning":
        template = (
            "I will give you a question, a correct answer, and a response from a model. "
            "Please answer yes if the response contains the correct answer. Otherwise, "
            "answer no. If the response is equivalent to the correct answer or contains "
            "all the intermediate steps to get the correct answer, you should also answer "
            "yes. If the response only contains a subset of the information required by "
            "the answer, answer no. In addition, do not penalize off-by-one errors for the "
            "number of days. If the question asks for the number of days/weeks/months, etc., "
            "and the model makes off-by-one errors, the model's response is still correct."
            "\n\nQuestion: {}\n\nCorrect Answer: {}\n\nModel Response: {}\n\n"
            "Is the model response correct? Answer yes or no only."
        )
    elif question_type == "knowledge-update":
        template = (
            "I will give you a question, a correct answer, and a response from a model. "
            "Please answer yes if the response contains the correct answer. Otherwise, "
            "answer no. If the response contains some previous information along with an "
            "updated answer, the response should be considered as correct as long as the "
            "updated answer is the required answer.\n\nQuestion: {}\n\nCorrect Answer: "
            "{}\n\nModel Response: {}\n\nIs the model response correct? Answer yes or no only."
        )
    elif question_type == "single-session-preference":
        template = (
            "I will give you a question, a rubric for desired personalized response, and a "
            "response from a model. Please answer yes if the response satisfies the desired "
            "response. Otherwise, answer no. The model does not need to reflect all the "
            "points in the rubric. The response is correct as long as it recalls and utilizes "
            "the user's personal information correctly.\n\nQuestion: {}\n\nRubric: {}\n\n"
            "Model Response: {}\n\nIs the model response correct? Answer yes or no only."
        )
    else:
        template = (
            "I will give you a question, a correct answer, and a response from a model. "
            "Please answer yes if the response contains the correct answer. Otherwise, "
            "answer no.\n\nQuestion: {}\n\nCorrect Answer: {}\n\nModel Response: "
            "{}\n\nIs the model response correct? Answer yes or no only."
        )
    return template.format(question, answer, response)


def parse_v4pro_score(content: str) -> int:
    """Match the existing V4-Pro parser: only a leading yes/no is accepted."""

    normalized = re.sub(r"^[^a-z]+", "", content.strip().lower())
    if re.match(r"^yes\b", normalized):
        return 1
    if re.match(r"^no\b", normalized):
        return 0
    raise ProtocolError(f"unexpected judge completion: {content[:200]!r}")


def generation_contract(answer_model: str) -> dict[str, Any]:
    """Return the immutable generation settings shared by every shard."""

    if not answer_model.strip():
        raise ProtocolError("answer model identifier must not be empty")
    return {
        "protocol_version": PROTOCOL_VERSION,
        "benchmark": "LongMemEval-S",
        "dataset_name": DATASET_NAME,
        "dataset_sha256": DATASET_SHA256,
        "dataset_rows": DATASET_ROWS,
        "answer_model": answer_model,
        "context_tokens": CONTEXT_TOKENS,
        "max_input_tokens": MAX_INPUT_TOKENS,
        "max_answer_tokens": MAX_ANSWER_TOKENS,
        "thinking": {
            "mode": "off",
            "chat_template_kwargs": {"enable_thinking": False},
            "server_requirement": "reasoning disabled",
        },
        "sampling": {
            "temperature": ANSWER_TEMPERATURE,
            "top_p": ANSWER_TOP_P,
            "top_k": ANSWER_TOP_K,
            "min_p": ANSWER_MIN_P,
            "seed": ANSWER_SEED,
            "repeat_penalty": ANSWER_REPEAT_PENALTY,
            "presence_penalty": ANSWER_PRESENCE_PENALTY,
            "frequency_penalty": ANSWER_FREQUENCY_PENALTY,
        },
        "overflow_policy": "50/50 head-tail content-token truncation after template recount",
        "source": {
            "answer_runner_sha256": GENERATION_RUNNER_SOURCE_SHA256,
            "prompt_helper_sha256": GENERATION_PROMPT_SOURCE_SHA256,
            "official_longmemeval_commit": OFFICIAL_LONGMEMEVAL_COMMIT,
        },
    }


def judge_contract() -> dict[str, Any]:
    """Return the immutable V4-Pro judge settings."""

    return {
        "protocol_version": PROTOCOL_VERSION,
        "benchmark": "LongMemEval-S",
        "view": "automatic-v4pro",
        "dataset_sha256": DATASET_SHA256,
        "judge_url": JUDGE_URL,
        "judge_model": JUDGE_MODEL,
        "temperature": JUDGE_TEMPERATURE,
        "max_tokens": JUDGE_MAX_TOKENS,
        "timeout_s": JUDGE_TIMEOUT_S,
        "max_attempts": JUDGE_MAX_ATTEMPTS,
        "initial_backoff_s": JUDGE_INITIAL_BACKOFF_S,
        "max_backoff_s": JUDGE_MAX_BACKOFF_S,
        "source": {
            "v4pro_runner_sha256": V4PRO_JUDGE_SOURCE_SHA256,
            "official_evaluator_sha256": OFFICIAL_EVALUATOR_SHA256,
            "official_longmemeval_commit": OFFICIAL_LONGMEMEVAL_COMMIT,
        },
    }
