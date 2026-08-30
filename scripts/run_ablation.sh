#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${repo_root}"
source "${repo_root}/scripts/resolve_conda.sh"
: "${TOKAG_AGD20K_PATH:?Set TOKAG_AGD20K_PATH to the real AGD20K root}"

# All four fair token-selection strategies are emitted from the same cache and
# metrics.csv. This command recomputes metrics only; it never reloads Qwen.
"${conda_executable}" run -n affordance-grounding python main.py \
  --config configs/tokag_qwen3vl2b_unseen.json \
  --dataset-root "${TOKAG_AGD20K_PATH}" \
  --output-dir results/main \
  --evaluate-only \
  --resume
