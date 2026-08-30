#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
output_path="${1:-${repo_root}/environment.txt}"

{
  date --iso-8601=seconds
  hostname
  nvidia-smi
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
  nvcc --version || true
  if command -v python >/dev/null 2>&1; then
    python --version
  else
    echo "shell python: not found (use the affordance-grounding environment record below)"
  fi
  df -h
  free -h
  git --version
  git -C "${repo_root}" rev-parse HEAD
} 2>&1 | tee "${output_path}"
