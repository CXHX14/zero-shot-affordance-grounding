#!/usr/bin/env bash

conda_executable="${TOKAG_CONDA_EXE:-}"
if [[ -z "${conda_executable}" ]]; then
  conda_executable="$(command -v conda 2>/dev/null || true)"
fi

if [[ -z "${conda_executable}" ]]; then
  for candidate in \
    "${HOME}/miniconda3/bin/conda" \
    "${HOME}/miniforge3/bin/conda" \
    "${HOME}/anaconda3/bin/conda"; do
    if [[ -x "${candidate}" ]]; then
      conda_executable="${candidate}"
      break
    fi
  done
fi

if [[ -z "${conda_executable}" || ! -x "${conda_executable}" ]]; then
  echo "conda was not found; set TOKAG_CONDA_EXE to its absolute path" >&2
  exit 1
fi
