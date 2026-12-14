#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
runtime=../src_runtime/llama.cpp-9a532ae-kvmemfix
build_dir=${BUILD_DIR:-"$runtime/build"}
uv run --frozen python -m pytest -q tests "$runtime"/tests/test_{adakv_position_vec_mask,headkv_compact_mask,headkv_r2_calibration}.py
"$build_dir/bin/test-qwen35-kv-policy"
uv run --frozen python tests/check_masks.py --build "$build_dir"
uv run --frozen python tests/check_runtime.py --build "$build_dir"
