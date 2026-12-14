#!/usr/bin/env bash
# Regenerate the patch and focused source copies from the staged runtime.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
base=35ebf11c8c196d643fc168bc462a5847176b497c
runtime=src_runtime/llama.cpp-9a532ae-kvmemfix
patch=patches/qwen35_per_head_swa_ggml.patch
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

git diff --quiet -- "$runtime" || { echo "Stage runtime edits first" >&2; exit 1; }
git -C "$runtime" diff --cached --relative --full-index --binary "$base" -- . > "$tmp/runtime.patch"
git archive "$base:$runtime" | tar -x -C "$tmp"
(
  cd "$tmp"
  git apply --check runtime.patch
  git apply runtime.patch
)
git ls-files -z -- "$runtime/" | while IFS= read -r -d '' path; do
  cmp "$path" "$tmp/${path#"$runtime"/}"
done
cp "$tmp/runtime.patch" "$patch"
for path in llama-graph.{h,cpp} llama-kv-cache-iswa.{h,cpp} \
    models/{models.h,qwen35.cpp,qwen35moe.cpp,qwen35-calibration.h,gemma4.cpp} \
    qwen35-kv-{policy,baseline}.{h,cpp}; do
  cp "$runtime/src/$path" "src_patched/llama.cpp/src/$path"
done
