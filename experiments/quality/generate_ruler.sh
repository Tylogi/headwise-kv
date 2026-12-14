#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -ne 4 ]; then
    echo "usage: $0 <python> <nvidia-ruler-source> <qwen36-tokenizer-dir> <output-dir>" >&2
    exit 2
fi

PYTHON=$1
RULER_SOURCE=$2
TOKENIZER_DIR=$3
OUTPUT=$4
RULER_COMMIT=38da79d79519ef87aa46ae804f838e1eab7f86d7
TOKENIZER_COMMIT=6a9e13bd6fc8f0983b9b99948120bc37f49c13e9
TOKENIZER_JSON_SHA256=5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42
ESSAY="$RULER_SOURCE/scripts/data/synthetic/json/PaulGrahamEssays.json"

test -x "$PYTHON"
test -d "$RULER_SOURCE/.git"
test -f "$TOKENIZER_DIR/tokenizer.json"
test -f "$ESSAY"
test "$(git -C "$RULER_SOURCE" rev-parse HEAD)" = "$RULER_COMMIT"
test "$(sha256sum "$TOKENIZER_DIR/tokenizer.json" | cut -d ' ' -f1)" = \
    "$TOKENIZER_JSON_SHA256"
ESSAY_SIZE=$(wc -c < "$ESSAY")
case "$ESSAY_SIZE" in
    3108618|3108621) ;;
    *) echo "unexpected PaulGrahamEssays.json size: $ESSAY_SIZE" >&2; exit 1 ;;
esac
mkdir -p "$OUTPUT/.official_raw"
export PATH
PATH="$(dirname "$PYTHON"):$PATH"

tasks=(
    niah_single_1
    niah_single_2
    niah_multikey_1
    niah_multivalue
    niah_multiquery
)
contexts=(4096 8192 16384 32768 65536 131072)

for task in "${tasks[@]}"; do
    mkdir -p "$OUTPUT/$task"
    for context in "${contexts[@]}"; do
        target_file="$OUTPUT/$task/$context.jsonl"
        if [ -f "$target_file" ]; then
            test "$(wc -l < "$target_file")" -eq 40
            continue
        fi
        raw_root="$OUTPUT/.official_raw/$context"
        "$PYTHON" "$RULER_SOURCE/scripts/data/prepare.py" \
            --save_dir "$raw_root" \
            --benchmark synthetic \
            --task "$task" \
            --subset validation \
            --tokenizer_path "$TOKENIZER_DIR" \
            --tokenizer_type hf \
            --max_seq_length "$context" \
            --model_template_type base \
            --num_samples 40 \
            --random_seed 42
        source_file="$raw_root/$task/validation.jsonl"
        test "$(wc -l < "$source_file")" -eq 40
        mv "$source_file" "$target_file"
    done
done

"$PYTHON" - "$OUTPUT" "$RULER_SOURCE" "$TOKENIZER_DIR" \
    "$RULER_COMMIT" "$TOKENIZER_COMMIT" "$TOKENIZER_JSON_SHA256" <<'PY'
import hashlib
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

output = Path(sys.argv[1])
ruler_source = Path(sys.argv[2])
tokenizer_dir = Path(sys.argv[3])
ruler_commit = sys.argv[4]
tokenizer_commit = sys.argv[5]
tokenizer_json_sha256 = sys.argv[6]
tasks = (
    "niah_single_1",
    "niah_single_2",
    "niah_multikey_1",
    "niah_multivalue",
    "niah_multiquery",
)
contexts = (4096, 8192, 16384, 32768, 65536, 131072)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


files = {}
rows_total = 0
length_ranges = {}
answer_positions = Counter()
for task in tasks:
    for context in contexts:
        path = output / task / f"{context}.jsonl"
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        if len(rows) != 40:
            raise SystemExit(f"{path}: {len(rows)} rows")
        lengths = [int(row["length_w_model_temp"]) for row in rows]
        if max(lengths) > context:
            raise SystemExit(f"{path}: max length {max(lengths)} > {context}")
        for row in rows:
            if not row.get("input") or not row.get("outputs"):
                raise SystemExit(f"{path}: missing input or output")
            for answer in row["outputs"]:
                if str(answer) not in row["input"]:
                    raise SystemExit(f"{path}: answer is absent from input")
            answer_positions[
                f"{task}:{context}:{int(row['token_position_answer']) // max(1, context // 8)}"
            ] += 1
        relative = str(path.relative_to(output))
        files[relative] = {
            "sha256": sha256_file(path),
            "size_bytes": path.stat().st_size,
            "rows": len(rows),
        }
        length_ranges[f"{task}:{context}"] = [min(lengths), max(lengths)]
        rows_total += len(rows)

contract = {
    "schema_version": 1,
    "created_at": datetime.now(timezone.utc).isoformat(),
    "benchmark": "NVIDIA RULER v1 model-tokenizer-specific retrieval matrix",
    "official_repo": "https://github.com/NVIDIA/RULER",
    "official_commit": ruler_commit,
    "official_source_path": str(ruler_source),
    "tokenizer_repo": "Qwen/Qwen3.6-27B",
    "tokenizer_commit": tokenizer_commit,
    "tokenizer_path": str(tokenizer_dir),
    "tokenizer_json_sha256": tokenizer_json_sha256,
    "paul_graham_essay_sha256": sha256_file(
        ruler_source / "scripts/data/synthetic/json/PaulGrahamEssays.json"
    ),
    "paul_graham_essay_size_bytes": (
        ruler_source / "scripts/data/synthetic/json/PaulGrahamEssays.json"
    ).stat().st_size,
    "paul_graham_manifest_size_bytes": 3108621,
    "paul_graham_source_note": (
        "The official downloader was used. A transient yahoo.html failure was "
        "retried and inserted at its sorted position; the reconstructed file "
        "is three bytes smaller than the source manifest in late HTML metadata. "
        "The 128K generator consumes the unchanged leading corpus prefix."
    ),
    "tasks": list(tasks),
    "contexts": list(contexts),
    "rows_per_cell": 40,
    "rows_total": rows_total,
    "random_seed": 42,
    "tokens_to_generate": 128,
    "model_template_type": "base",
    "remove_newline_tab": False,
    "length_ranges": length_ranges,
    "files": files,
}
(output / "generation_contract.json").write_text(
    json.dumps(contract, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
    encoding="utf-8",
)
print(json.dumps({"rows_total": rows_total, "files": len(files)}, sort_keys=True))
PY

rmdir "$OUTPUT/.official_raw"/*/* 2>/dev/null || true
rmdir "$OUTPUT/.official_raw"/* 2>/dev/null || true
rmdir "$OUTPUT/.official_raw" 2>/dev/null || true
