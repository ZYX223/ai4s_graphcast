"""Extract the declared steady-state timing without rerunning inference."""

import argparse
import json
from pathlib import Path
import statistics


def steady_state(summary: dict) -> dict:
    records = summary["step_records"]
    if summary.get("status") != "COMPLETED" or len(records) != 30:
        raise ValueError("A completed 30-step summary is required")
    measured = [record["compute_seconds"] for record in records[1:]]
    return {
        "steps": 30,
        "warmup_steps": 0,
        "timed_steps": "2-30",
        "steady_step_compute_total_seconds": sum(measured),
        "steady_step_compute_mean_seconds": statistics.fmean(measured),
        "steady_step_compute_median_seconds": statistics.median(measured),
        "excludes": ["JIT", "first_step", "D2H", "Zarr_output"],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    summary = json.loads((args.run_dir / "output/summary.json").read_text())
    print(json.dumps(steady_state(summary), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
