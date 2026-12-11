#!/usr/bin/env bash
set -euo pipefail
release=$(cd "$(dirname "$0")/.." && pwd)
exec python3 -B "$release/scripts/delivery.py" "$@"
