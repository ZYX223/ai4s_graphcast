"""Enter an original external training worker with its operator import lock active."""
import os
from pathlib import Path
import runpy
import sys


def enable():
    # Load the guard from this checkout even if the external bootstrap changes sys.path.
    guard = Path(__file__).resolve().parents[2] / "src/graphcast_operator_guard.py"
    runpy.run_path(str(guard))["guard_external_imports"](os.environ, sys.modules, sys.meta_path)


if __name__ == "__main__":
    enable()
    sys.argv = sys.argv[1:]
    runpy.run_path(sys.argv[0], run_name="__main__")
