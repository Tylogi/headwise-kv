#!/usr/bin/env bash
set -euo pipefail

root=$(cd "$(dirname "$0")/.." && pwd)
runtime="$root/src_runtime/llama.cpp-9a532ae-kvmemfix"
build_dir=${BUILD_DIR:-"$runtime/build"}

cmake -S "$runtime" -B "$build_dir" -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_SERVER=ON \
  -DLLAMA_BUILD_UI=OFF -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_TESTS=ON \
  -DLLAMA_BUILD_EXAMPLES=OFF "$@"
cmake --build "$build_dir" --parallel "${JOBS:-4}" \
  --target llama-server llama-gdn-trace llama-tokenize test-qwen35-kv-policy
"$build_dir/bin/test-qwen35-kv-policy"
