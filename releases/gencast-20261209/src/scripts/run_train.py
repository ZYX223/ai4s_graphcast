#!/usr/bin/env python3
"""Public H100/BW1100 training entry; dry-run unless --execute is supplied."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from gencast_pipeline.train_runner import main

if __name__ == "__main__":
    raise SystemExit(main())
