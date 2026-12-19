#!/usr/bin/env bash
# Preparation always asks the public launcher for a preview. It never starts a worker.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
exec "${PYTHON_BIN:-python3}" -B "$root/tools/prepare_operator_sources.py" "$@"
