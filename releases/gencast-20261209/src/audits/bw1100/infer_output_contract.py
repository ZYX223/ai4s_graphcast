#!/usr/bin/env python3
"""Audit CPU/NUMA or completed output without initializing JAX."""
import argparse
import json
import mmap
import os
from pathlib import Path
import sys
import threading

ROOT = next(p for p in Path(__file__).resolve().parents if (p / 'source-manifest.json').is_file())
sys.path.insert(0, str(ROOT))
from gencast_pipeline.common.artifacts import sha256, write_json
from gencast.infer.official import verify_source


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--validate-output", action="store_true")
    args = parser.parse_args()
    verify_source(ROOT / "gencast/model", ROOT / "source-manifest.json")
    if args.validate_output:
        import zarr
        output = args.run_dir / "output"
        summary = json.loads((output / "summary.json").read_text())
        audit = json.loads((output / "precision-audit.json").read_text())
        if not (
            (output / "COMPLETED").is_file()
            and summary["status"] == "COMPLETED" and summary["steps"] == 30
            and len(summary["step_records"]) == 30 and audit.get("passed") is True
            and audit.get("compile_count") == 1
        ):
            raise RuntimeError("Completion contract failed")
        group = zarr.open_consolidated(str(output / "prediction.zarr"), mode="r")
        if not (
            group["time"].shape == (30,) and group["level"].shape == (13,)
            and group["lat"].shape == (721,) and group["lon"].shape == (1440,)
        ):
            raise RuntimeError("Full30 output coordinate shapes changed")
        write_json(args.run_dir / "output-validation.json", {
            "passed": True, "steps": 30,
            "summary_sha256": sha256(output / "summary.json"),
            "precision_audit_sha256": sha256(output / "precision-audit.json"),
            "qualification_result_sha256": sha256(args.run_dir / "qualification/result.json"),
            "prediction_zarr": str(output / "prediction.zarr"), "metadata_only": True,
        })
        return 0

    import numpy as np
    values = []
    thread = threading.Thread(target=lambda: values.append(1))
    thread.start()
    thread.join()
    if values != [1] or not np.isfinite(np.ones((8, 8)) @ np.ones((8, 8))).all():
        raise RuntimeError("CPU thread or NumPy smoke failed")
    pages = mmap.mmap(-1, 16 * 1024 * 1024)
    for index in range(0, len(pages), 4096):
        pages[index] = 1
    policies = [
        line for line in Path("/proc/self/numa_maps").read_text().splitlines()
        if "interleave" in line
    ]
    if not policies:
        raise RuntimeError("Actual process NUMA interleave policy not observed")
    write_json(args.run_dir / "cpu-smoke.json", {
        "passed": True, "numpy": np.__version__, "thread_passed": True,
        "actual_numa_interleave": True, "numa_maps_interleave": policies,
        "process_ROCBLAS_MATH_MODE": os.environ.get("ROCBLAS_MATH_MODE"),
        "source_manifest_sha256": sha256(ROOT / "source-manifest.json"),
        "GPU_initialized": False,
    })
    pages.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
