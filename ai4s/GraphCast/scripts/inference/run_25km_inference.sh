#!/usr/bin/env bash
# Direct entry for operational 25km PyTorch-compatible GraphCast inference.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CALLER_DIR="$PWD"
cd "${SCRIPT_DIR}"

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
  exec python3 "$SCRIPT_DIR/scripts/inference/launch_inference.py" --help
fi

if [[ -n "${ENV_SH:-}" ]]; then
  source "${ENV_SH}"
fi

if [[ -n "${CONDA_ENV:-}" ]]; then
  if ! command -v conda >/dev/null 2>&1; then
    echo "CONDA_ENV was set, but conda is unavailable. Set ENV_SH or use PYTHON_BIN." >&2
    exit 2
  fi
  conda activate "${CONDA_ENV}"
fi

export PYTHONNOUSERSITE="${PYTHONNOUSERSITE:-1}"

if [[ -n "${CONDA_PREFIX_OVERRIDE:-}" ]]; then
  export LD_LIBRARY_PATH="${CONDA_PREFIX_OVERRIDE}/lib:${LD_LIBRARY_PATH:-}"
elif [[ -n "${CONDA_PREFIX:-}" ]]; then
  export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
fi

cd "$CALLER_DIR"
exec python3 "$SCRIPT_DIR/scripts/inference/launch_inference.py" "$@"
