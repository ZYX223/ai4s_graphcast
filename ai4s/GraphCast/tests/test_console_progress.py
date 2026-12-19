"""Console output is a view over the original measurements."""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts/training"))
from epoch_reporting import TrainingProgress  # noqa: E402
from launch_settings import launch_summary  # noqa: E402

from scripts.inference.diagnose_inference import accuracy_lines  # noqa: E402
from scripts.inference.rollout_metrics import rollout_summary  # noqa: E402


def contract():
    ref = json.loads((ROOT / "configs/workloads/training/h100_loss_reference.json").read_text())
    start = dict(ref["inputs"], resume_contract={"schedule_digest": ref["schedule_digest"]})
    rows = [
        {
            "step": i,
            "rollout_steps": r,
            "learning_rate": lr,
            "loss": loss,
            "origins_by_rank": [{"global_window_indices": windows}],
            "data_load_seconds": 0.1,
            "step_seconds": 9.9,
            "end_to_end_step_seconds": 10.0,
            "peak_allocated_gib_per_device": 63.0,
            "aggregate_peak_tflops": 495.0,
            "busy_profiled": False,
        }
        for i, (r, windows, lr, loss) in enumerate(ref["updates"], 1)
    ]
    return start, rows


def test_training_progress_counts_first_step_and_uses_absolute_relative_error():
    start, rows = contract()
    assert len(rows) == 38
    progress = TrainingProgress(38, start)
    rows[0]["loss"] *= 0.99
    output = [progress.row(row) for row in rows]
    assert output[0].split()[:4] == ["01/38", "1", "0.950845", "1.0000"]
    assert output[-1].split()[:2] == ["38/38", "12"]
    summary = progress.summary(rows)
    assert f"MFU(original)={29434.23636529152 / 380 / 495 * 100:.4f}%" in summary
    assert "mean=0.0263%  max=1.0000%  step=1" in summary
    rows[1]["busy_profiled"] = True
    assert "MFU" not in progress.summary(rows)
    assert progress.summary(rows[-2:]) == "COMPLETED 38/38  segment=37-38  segment_e2e=20.00s"


@pytest.mark.parametrize("total", [8, 13])
def test_diagnostics_use_actual_target_without_formal_metrics(total):
    start, rows = contract()
    progress = TrainingProgress(total, start)
    assert progress.row(rows[0]).split()[0] == f"01/{total}"
    assert "—" in progress.row(rows[1])
    assert "MFU" not in progress.summary(rows[:total])


def test_reference_requires_matching_start_and_all_preceding_windows():
    start, rows = contract()
    other = TrainingProgress(38, dict(start, data_sha256=["other"]))
    assert "—" in other.row(rows[0])
    progress = TrainingProgress(38, start)
    rows[0]["origins_by_rank"][0]["global_window_indices"].reverse()
    assert all("—" in progress.row(row) for row in rows)
    assert "ΔH100" not in progress.summary(rows)


def test_inference_accuracy_reports_each_final_frame_pair():
    release = {
        "model": "BW1101",
        "platform": "hygon",
        "task": "inference",
        "mode": "rollout",
        "backend": "flaggems",
        "recipe": "standard",
        "public_sources": {"commit": "1234567890"},
    }
    assert "flaggems@12345678" in launch_summary(
        {"operator_release": release, "requested_precision": "tf32"}
    )
    result = {
        "status": "failed",
        "comparisons": [
            {
                "title": f"H100 TF32 r{i}",
                "overall_mean_percent": 1.2,
                "z500_percent": v,
                "metrics_within_limits": v < 5,
            }
            for i, v in enumerate([1.0, 5.0, 2.0], 1)
        ],
    }
    lines = list(accuracy_lines("r1", result))
    assert len(lines) == 4
    assert lines[2].endswith("Z500=5.0000%  FAIL")
    assert lines[-1].endswith("Z500=2.0000%  PASS")


def test_rollout_has_one_end_to_end_timer_and_no_invented_accuracy():
    report = {
        "status": "passed",
        "workload": {"steps": 40, "step_hours": 6},
        "measurement": {"e2e_seconds": 24.05449, "mfu_percent": 28.1619768},
    }
    assert (
        rollout_summary(report) == "COMPLETED  steps=40  horizon=+240h  e2e=24.054s  MFU=28.1620%"
    )
    report["measurement"]["mfu_percent"] = None
    assert rollout_summary(report).endswith("MFU=—")
