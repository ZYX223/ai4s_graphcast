#!/usr/bin/env python3
"""Compatibility entry for validation commands using the scoped training adapters."""

import runpy
from pathlib import Path


def main():
    # Execute by path so help and argument checks do not initialize the model package.
    worker = Path(__file__).resolve().parents[2] / "src/graphcast_compat/training_adapters.py"
    runpy.run_path(str(worker), run_name="__main__")


if __name__ == "__main__":
    main()
