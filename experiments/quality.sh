#!/usr/bin/env bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1

root=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

if [[ $# -lt 1 ]]; then
  echo "usage: $0 {ruler|locomo-prefix-smoke|locomo-generate|locomo-judge|longmemeval-generate|longmemeval-judge|tau2-summary} [arguments...]" >&2
  exit 2
fi
task=$1
shift

case "${task}" in
  tau2-summary)
    exec uv run --frozen --project "${root}" python "${root}/quality/tau2_summary.py" "$@"
    ;;
  ruler)
    exec uv run --frozen --project "${root}" python "${root}/quality/ruler_eval.py" "$@"
    ;;
  locomo-prefix-smoke)
    exec uv run --frozen --project "${root}" python "${root}/quality/locomo_prefix_smoke.py" "$@"
    ;;
  locomo-generate)
    exec uv run --frozen --project "${root}" python "${root}/quality/locomo_eval.py" "$@"
    ;;
  locomo-judge)
    exec uv run --frozen --project "${root}" python "${root}/quality/locomo_judge.py" \
      "$@" \
      --prompt-doc-path "${root}/quality/LOCOMO_EVIDENCE_JUDGE_PROMPT.md" \
      --prompt-doc-commit bundled-file-sha256:1d72fd45727bf1270180834d7d9aa57f6ed930a7d76e69b50f2f64bebf9855b5 \
      --expected-prompt-doc-sha256 1d72fd45727bf1270180834d7d9aa57f6ed930a7d76e69b50f2f64bebf9855b5 \
      --prompt-source-snapshot-sha256 f912c301773cfd724fef030e273c54d47290e4dcf25781a83fe0b7ff681b64ee \
      --judge-endpoint https://openrouter.ai/api/v1/chat/completions \
      --judge-model deepseek/deepseek-chat \
      --api-key-env OPENROUTER_API_KEY
    ;;
  longmemeval-generate)
    exec uv run --frozen --project "${root}" python "${root}/quality/longmemeval_generate.py" "$@"
    ;;
  longmemeval-judge)
    exec uv run --frozen --project "${root}" python "${root}/quality/longmemeval_judge.py" "$@"
    ;;
  *)
    echo "unknown quality task: ${task}" >&2
    exit 2
    ;;
esac
