"""Run ownership, atomic progress records and sampling summaries."""

from __future__ import annotations

import json
import os
import socket
import time
from pathlib import Path
from typing import Any


def _rank_zero_progress(
    event: str,
    *,
    rank: int | None = None,
    **values: Any,
) -> None:
    """Emit an immediately visible progress line from global rank zero."""
    effective_rank = int(os.environ.get("RANK", "0")) if rank is None else rank
    if effective_rank != 0:
        return
    if event == "official_graphcast_init":
        if values["status"] == "start":
            print(f"INIT  {values['stage']}", flush=True)
        return
    fields = " ".join(f"{name}={value}" for name, value in values.items())
    print(f"{event} {fields}".rstrip(), flush=True)


CONFIGS = Path(__file__).resolve().parents[2] / "configs"
STEP_HEADER = "DONE    R       loss   ΔH100%        lr   data_s  compute_s    e2e_s  peak_GiB"


def formal_performance(metrics, peak, seconds):
    """Use the original model FLOPs even when a platform reuses projections."""
    from matrix_diagnostics import per_lead_flops

    catalog = json.loads((CONFIGS / "platforms.json").read_text())
    h100 = catalog["recipes"]["training"]["standard"]["platforms"]["h100"]["native"]
    work = per_lead_flops(False) * sum(m["rollout_steps"] for m in metrics) / 1e12
    mfu = 100 * work / seconds / peak
    relative = 100 * mfu / h100["reference_mfu_percent"]
    return {
        "e2e_seconds": seconds,
        "peak_tflops_per_device": peak,
        "mfu_percent": mfu,
        "h100_mfu_percent": h100["reference_mfu_percent"],
        "relative_h100_mfu_percent": relative,
        "passed": relative >= 80,
    }


class TrainingProgress:
    """Rank-zero console only. The full metrics and formal diagnostics stay separate."""

    def __init__(self, total, start):
        self.total = total
        self.errors = []
        self.curve = None
        ref = json.loads((CONFIGS / "workloads/training/h100_loss_reference.json").read_text())
        if (
            total == len(ref["updates"])
            and start["resume_contract"]["schedule_digest"] == ref["schedule_digest"]
            and all(start[key] == value for key, value in ref["inputs"].items())
        ):
            self.curve = ref["updates"]

    def row(self, metric):
        step = metric["step"]
        rollout = metric["rollout_steps"]
        lr = metric["learning_rate"]
        loss = metric["loss"]
        delta = "—"
        if self.curve:
            r, windows, rate, baseline = self.curve[step - 1]
            # A missed update also invalidates every later comparison in this trajectory.
            if (
                step == len(self.errors) + 1
                and rollout == r
                and lr == rate
                and metric["origins_by_rank"][0]["global_window_indices"] == windows
            ):
                error = 100 * abs(loss - baseline) / abs(baseline)
                self.errors.append(error)
                delta = f"{error:.4f}"
            else:
                self.curve = None
        return (
            f"{step:02d}/{self.total:<2}  {rollout:2}  {loss:9.6f}  {delta:>7}  {lr:.2e}"
            f"  {metric['data_load_seconds']:7.2f}  {metric['step_seconds']:9.2f}"
            f"  {metric['end_to_end_step_seconds']:7.2f}  {metric['peak_allocated_gib_per_device']:8.2f}"
        )

    def summary(self, metrics):
        seconds = sum(m["end_to_end_step_seconds"] for m in metrics)
        if metrics and metrics[0]["step"] > 1:
            first, last = metrics[0]["step"], metrics[-1]["step"]
            return (
                f"COMPLETED {last}/{self.total}  segment={first}-{last}  segment_e2e={seconds:.2f}s"
            )
        text = f"COMPLETED {len(metrics)}/{self.total}  e2e={seconds:.2f}s"
        if (
            not self.curve
            or len(metrics) != len(self.errors)
            or len(self.errors) != len(self.curve)
        ):
            return text
        peak = metrics[0]["aggregate_peak_tflops"]
        if peak and not any(row["busy_profiled"] for row in metrics):
            result = formal_performance(metrics, peak, seconds)
            text += (
                f"  MFU(original)={result['mfu_percent']:.4f}%"
                f"  vs_H100_v2={result['relative_h100_mfu_percent']:.2f}%"
            )
        worst = max(self.errors)
        return (
            f"{text}\nLOSS ΔH100  mean={sum(self.errors) / len(self.errors):.4f}%"
            f"  max={worst:.4f}%  step={self.errors.index(worst) + 1}"
        )


def _atomic_json_dump(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp-{os.getpid()}")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def _acquire_run_lock(run_dir: Path) -> tuple[Path, str] | None:
    if int(os.environ.get("RANK", "0")) != 0:
        return None
    path = run_dir / ".run.lock"
    value = json.dumps(
        {
            "hostname": socket.gethostname(),
            "pid": os.getpid(),
            "started_at_unix": time.time(),
        },
        sort_keys=True,
    )
    try:
        descriptor = os.open(
            path,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL,
            0o600,
        )
    except FileExistsError as error:
        owner = path.read_text(encoding="utf-8", errors="replace")
        raise RuntimeError(f"run directory is locked by another/stale process: {owner}") from error
    try:
        os.write(descriptor, (value + "\n").encode("utf-8"))
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
    return path, value


def _release_run_lock(lock: tuple[Path, str] | None) -> None:
    if lock is None:
        return
    path, expected = lock
    if not path.exists():
        return
    actual = path.read_text(encoding="utf-8").strip()
    if actual != expected:
        raise RuntimeError("run lock ownership changed unexpectedly")
    path.unlink()


def _write_heartbeat(
    run_dir: Path,
    *,
    state: str,
    global_optimizer_step: int,
    epoch: int | None = None,
    next_batch_index: int | None = None,
) -> None:
    _atomic_json_dump(
        run_dir / "heartbeat.json",
        {
            "state": state,
            "global_optimizer_step": global_optimizer_step,
            "epoch": epoch,
            "next_batch_index": next_batch_index,
            "updated_at_unix": time.time(),
        },
    )


def _write_state_marker(run_dir: Path, state: str, **values: Any) -> None:
    for old_state in ("RUNNING", "STOPPED", "COMPLETED", "FAILED"):
        (run_dir / old_state).unlink(missing_ok=True)
    _atomic_json_dump(
        run_dir / state,
        {
            "state": state,
            "updated_at_unix": time.time(),
            **values,
        },
    )


def _coverage_summary(
    metrics: list[dict[str, Any]],
    *,
    epochs: int,
    expected_windows: int,
) -> dict[str, Any]:
    per_epoch = []
    for epoch in range(epochs):
        indices = [
            index
            for row in metrics
            if int(row["epoch"]) == epoch
            for origin in row["origins_by_rank"]
            for index, weight in zip(
                origin["local_window_indices"],
                origin["sample_weights"],
                strict=True,
            )
            if weight > 0.0
        ]
        unique = len(set(indices))
        per_epoch.append(
            {
                "epoch": epoch,
                "valid_sample_count": len(indices),
                "unique_window_count": unique,
                "duplicate_valid_count": len(indices) - unique,
                "coverage": unique / expected_windows,
                "complete": (len(indices) == expected_windows and unique == expected_windows),
            }
        )
    return {
        "expected_windows_per_epoch": expected_windows,
        "epochs": per_epoch,
        "all_epochs_complete": all(row["complete"] for row in per_epoch),
    }


def _replacement_sampling_summary(
    metrics: list[dict[str, Any]],
    *,
    available_windows_by_rollout: dict[int, int],
    global_batch_size: int,
    target_optimizer_updates: int,
) -> dict[str, Any]:
    """Summarize the paper's update-driven, with-replacement sampler."""

    indices = [
        index
        for row in metrics
        for origin in row["origins_by_rank"]
        for index, weight in zip(
            origin["local_window_indices"],
            origin["sample_weights"],
            strict=True,
        )
        if weight > 0.0
    ]
    unique = len(set(indices))
    per_rollout = []
    for rollout_steps, available_count in sorted(available_windows_by_rollout.items()):
        rollout_indices = [
            index
            for row in metrics
            if int(row["rollout_steps"]) == rollout_steps
            for origin in row["origins_by_rank"]
            for index, weight in zip(
                origin["local_window_indices"],
                origin["sample_weights"],
                strict=True,
            )
            if weight > 0.0
        ]
        rollout_unique = len(set(rollout_indices))
        per_rollout.append(
            {
                "rollout_steps": rollout_steps,
                "available_window_count": available_count,
                "draw_count": len(rollout_indices),
                "unique_window_count": rollout_unique,
                "duplicate_draw_count": (len(rollout_indices) - rollout_unique),
                "observed_window_fraction": (rollout_unique / available_count),
            }
        )
    expected_draws = len(metrics) * global_batch_size
    per_update_batch_complete = all(
        int(row["valid_sample_count"]) == global_batch_size
        and int(row["padded_sample_count"]) == 0
        and row["training_sampling"] == "trajectory_with_replacement_per_optimizer_update"
        for row in metrics
    )
    update_budget_complete = len(metrics) == target_optimizer_updates
    return {
        "sampling_unit": "optimizer_update",
        "replacement": True,
        "global_batch_size": global_batch_size,
        "target_optimizer_updates": target_optimizer_updates,
        "completed_optimizer_updates": len(metrics),
        "expected_draw_count": expected_draws,
        "draw_count": len(indices),
        "unique_window_count": unique,
        "duplicate_draw_count": len(indices) - unique,
        "available_window_count_by_rollout": {
            str(key): value for key, value in sorted(available_windows_by_rollout.items())
        },
        "per_rollout": per_rollout,
        "union_available_window_count": max(available_windows_by_rollout.values()),
        "union_observed_window_fraction": (unique / max(available_windows_by_rollout.values())),
        "per_update_batch_complete": per_update_batch_complete,
        "update_budget_complete": update_budget_complete,
        "sampling_self_check": (
            len(indices) == expected_draws and per_update_batch_complete and update_budget_complete
        ),
    }
