"""Summarize a paired, same-platform rollout trace without loading Torch."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src/graphcast_compat"))
from operator_coverage import build_report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("native", "flagos", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--rules", type=Path, help="Optional mappings bound to both trace hashes")
    args = parser.parse_args()
    print(
        json.dumps(build_report(args.native, args.flagos, args.output, rules=args.rules), indent=2)
    )


if __name__ == "__main__":
    main()
