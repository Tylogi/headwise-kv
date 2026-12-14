#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")" && pwd)
exec uv run --frozen --project "$root" python "$root/calibrate.py" "$@"
