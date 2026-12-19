"""Offline training report tests, including the boundary between partial and full audits."""

import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/training/summarize_retest.py"


def audit(r):
    return {
        "r": r,
        "direct": ["add", "mm", "isinf", "lt"],
        "matched": {"abs": ["isinf", "isinf_kernel", 1]},
        "missing": ["max"],
        "covered": 5,
        "total": 6,
        "mixed": {"mm": [1, 2]},
        "hits": {op: {op + "_kernel": 1} for op in ("add", "mm", "isinf", "lt")},
        "native_unattributed": {},
        "native_outside": {},
        "native_hash": f"n{r}",
        "candidate_hash": f"f{r}",
    }


def publish(tmp_path, records, code):
    src = tmp_path / "audit-steps.json"
    src.write_text(json.dumps(records))
    output = tmp_path / "retest"
    result = subprocess.run(
        [
            sys.executable,
            "-S",
            str(SCRIPT),
            "--platform",
            "c550",
            "--audit-steps",
            str(src),
            "--output",
            str(output),
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == code, result.stderr
    return output


def test_training_coverage_report(tmp_path):
    output = publish(tmp_path, [audit(r) for r in range(1, 13)], 0)
    result = json.loads((output / "summary.json").read_text())
    assert result["passed"] and result["coverage"]["passed_windows"] == 12
    assert result["coverage"]["presence_type_count"] == 5
    assert result["coverage"]["partial_type_count"] == 1
    assert result["coverage"]["coverage_percent"] == pytest.approx(100 * 5 / 6)
    assert result["coverage"]["full_coverage_percent"] == pytest.approx(100 * 4 / 6)
    data = (output / "coverage/coverage_summary.json").read_bytes()
    assert hashlib.sha256(data).hexdigest() == result["coverage_summary_sha256"]
    window = json.loads(data)["windows"][0]
    assert (window["presence_type_count"], window["covered_type_count"]) == (5, 4)
    with (output / "coverage/coverage_mapping.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 12 * 6
    assert [row["status"] for row in rows if row["operator_id"] == "aten::mm"] == ["partial"] * 12
    assert "isinf_kernel" in rows[0]["evidence"]
    assert rows[0]["flagos_kernel_events"] == "0"


def test_pilot_only_reports_observed_windows(tmp_path):
    output = publish(tmp_path, [audit(r) for r in (1, 5, 12)], 1)
    result = json.loads((output / "summary.json").read_text())
    assert result["passed"] is None and result["coverage"]["passed_windows"] == 3


def test_exactly_eighty_fails_and_duplicate_is_invalid(tmp_path):
    rows = [audit(r) for r in range(1, 13)]
    rows[-1].update(matched={}, covered=4, total=5)
    output = publish(tmp_path, rows, 1)
    result = json.loads((output / "summary.json").read_text())
    assert result["passed"] is False and result["coverage"]["passed_windows"] == 11
    assert result["coverage"]["minimum_rollout_steps"] == 12
    assert result["coverage"]["coverage_percent"] == pytest.approx(80)
    other = tmp_path / "duplicate"
    other.mkdir()
    assert not publish(other, [audit(1)] * 12, 2).exists()


@pytest.fixture
def coverage_paths(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPT.parent))
    monkeypatch.syspath_prepend(str(SCRIPT.parents[2] / "src/graphcast_compat"))


def write_trace(folder, kernel):
    trace = folder / "processes/from_00000001/rank_0/hotspot_profile/trace.json"
    trace.parent.mkdir(parents=True)

    def event(name, cat, start, duration, **args):
        return {
            "name": name,
            "cat": cat,
            "ts": start,
            "dur": duration,
            "pid": 1,
            "tid": 2,
            "ph": "X",
            "args": args,
        }

    events = [
        event("ProfilerStep#1", "user_annotation", 0, 90),
        event("aten::add.Tensor", "cpu_op", 10, 20, **{"External id": 5}),
        event("launch", "cuda_runtime", 12, 1, correlation=17, **{"External id": 5}),
        event(kernel, "kernel", 31, 4, correlation=17, device=0, **{"External id": 5}),
    ]
    trace.write_text(json.dumps({"traceEvents": events}))
    return trace


def test_offline_capture_uses_recorded_sources_and_matching_inputs(tmp_path, coverage_paths):
    import coverage_capture as capture

    source = tmp_path / "src/flag_gems/ops/add.py"
    source.parent.mkdir(parents=True)
    source.write_text("def fg_add(): pass")
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / "fg_add.ttir").write_text(f'loc("{source}":1:1)')
    (cache / "stale.ttir").write_text(f'tt.func public @fg_add loc("{source.parent}/old.py":1:1)')
    (cache / "shadow.ttir").write_text(f'tt.func public @shadow loc("{source}":1:1)')
    (cache / "unknown.ttir").write_text(f'tt.func public @shadow loc("{tmp_path}/other.py":1:1)')
    (cache / "foreign.ttir").write_text(f'loc("{tmp_path}/other.py":1:1)')
    plan = {
        "hardware_model": "C550",
        "mode": "coverage",
        "operator_release": {"source_root": str(tmp_path), "source_verification": "verified"},
        "environment": {"TRITON_CACHE_DIR": str(cache)},
        "native_control": {"environment": {"GRAPHCAST_FLAGOS_MODE": "off"}},
        "sampling": {"rollout_budget": [1, 1], "profiled_steps": [2]},
    }
    for folder, mode, kernel in (
        ("run", "flaggems", "fg_add"),
        ("native-control/run", "torch_native", "native"),
    ):
        trace = write_trace(tmp_path / folder, kernel)
        rows = [
            {
                "step": i,
                "rollout_steps": 1,
                "operator_mode": mode,
                "grad_ok": True,
                "origins_by_rank": [[i]],
                "learning_rate": 3e-7,
                "global_batch_size": 2,
                "gradient_accumulation_steps": 2,
            }
            for i in (1, 2)
        ]
        summary = tmp_path / folder / "summary.json"
        for name in ("run_config.json", "environment.json"):
            (summary.parent / name).write_text("{}")
        summary.write_text(
            json.dumps({"status": "DIAGNOSTIC", "profiled_steps": [2], "metrics": rows})
        )

    capture.save_capture(plan, tmp_path)
    source.unlink()
    output = tmp_path / "report"
    command = [
        sys.executable,
        "-S",
        str(SCRIPT),
        "--capture",
        str(tmp_path),
        "--output",
        str(output),
    ]
    result = subprocess.run(command, capture_output=True, text=True)
    assert result.returncode == 1, result.stderr
    report = json.loads((output / "coverage/coverage_summary.json").read_bytes())
    assert list(report["kernel_sources"]) == ["fg_add"]
    assert (
        report["windows"][0]["native_trace_sha256"]
        == hashlib.sha256(trace.read_bytes()).hexdigest()
    )
    assert json.loads((output / "audit-steps.json").read_bytes())[0]["hits"] == {
        "add": {"fg_add": 1}
    }
    manifest = json.loads((tmp_path / "capture.json").read_bytes())
    for side, label in (("run", "FlagGems"), ("native-control/run", "Native")):
        path = next((tmp_path / side).rglob("trace.json"))
        original = path.read_bytes()
        path.write_bytes(original + b" ")
        with pytest.raises(ValueError, match=label + " coverage files changed"):
            capture.audit(tmp_path, manifest)
        path.write_bytes(original)
    rows[-1]["origins_by_rank"] = [[99]]
    summary.write_text(json.dumps({"status": "DIAGNOSTIC", "profiled_steps": [2], "metrics": rows}))
    with pytest.raises(ValueError, match="changed training summary"):
        capture.workload(tmp_path, manifest)
    manifest["summaries"]["native-control/run"] = capture.digest(summary)
    with pytest.raises(ValueError, match="samples differ"):
        capture.workload(tmp_path, manifest)


def test_ascend_correlates_device_tasks_before_counting(tmp_path, coverage_paths):
    import sqlite3

    from ascend_coverage import attribute
    from coverage_capture import compare_window

    database = tmp_path / "device.db"
    with sqlite3.connect(database) as db:
        db.executescript("""
            CREATE TABLE STRING_IDS(id, value);
            INSERT INTO STRING_IDS VALUES (1, 'aten::add'), (2, 'GC_OP/aten.add.Tensor'),
                (3, 'fg_add'), (4, 'KERNEL_AIVEC'), (5, 'MEMCPY_ASYNC');
            CREATE TABLE PYTORCH_API(globalTid, startNs, endNs, name, connectionId);
            INSERT INTO PYTORCH_API VALUES (1, 1, 90, 1, NULL), (1, 2, 85, 2, NULL), (1, 10, 20, 3, 42);
            CREATE TABLE CONNECTION_IDS(id, connectionId);
            INSERT INTO CONNECTION_IDS VALUES (42, 90);
            CREATE TABLE TASK(deviceId, globalPid, streamId, taskId, taskType, startNs, endNs, connectionId);
            INSERT INTO TASK VALUES (0, 1, 1, 1, 4, 105, 111, 90), (0, 1, 1, 2, 4, 115, 124, 99),
                (0, 1, 1, 3, 5, 125, 129, 100);
        """)
    record = attribute(database)
    assert record["calls"] == {"add": {"fg_add": 1}}
    assert record["kernels"] == 2 and record["unknown"] == {"KERNEL_AIVEC": 1}
    assert not compare_window(1, record, record, {"fg_add"})["direct"]
    native = dict(record, calls={"add": {"native": 1}})
    assert compare_window(1, record, native, {"fg_add"})["direct"] == ["add"]


def test_ascend_reads_each_window_in_isolation(tmp_path, coverage_paths, monkeypatch):
    import ascend_coverage
    import ascend_profile

    manifest = tmp_path / "npu_raw_profiles.json"
    captures = []
    for i in (1, 2):
        profile = tmp_path / "raw" / f"rank0_{i}"
        profile.mkdir(parents=True)
        (profile / "device.db").write_text(str(i))
        captures.append({"capture_index": i, "local_step": i + 1, "path": str(profile)})
    manifest.write_text(json.dumps({"captures": captures}))

    def parse(command, *, check):
        assert check and command[0] == sys.executable
        database = Path(command[-1])
        database.write_text("merged " + database.read_text())

    monkeypatch.setattr(
        ascend_profile, "ensure_msprof_database", lambda root, **kw: root / "device.db"
    )
    monkeypatch.setattr(ascend_coverage.subprocess, "run", parse)
    monkeypatch.setattr(ascend_coverage, "attribute", Path.read_text)
    for i in (1, 2):
        assert ascend_coverage.ascend_trace(manifest, i) == f"merged {i}"
        assert (tmp_path / "raw" / f"rank0_{i}/device.db").read_text() == str(i)


def test_time_overlap_cannot_create_a_new_operator_hit(tmp_path, coverage_paths):
    from training_trace import chrome_trace

    path = write_trace(tmp_path, "fg_add")
    events = json.loads(path.read_bytes())["traceEvents"]
    # No external IDs on the launch or kernel. Timing alone would credit view.
    for correlation, op in ((18, "view"), (19, "add")):
        ts = 38 + (correlation - 18) * 20
        events.extend(
            [
                dict(
                    events[1], name=f"aten::{op}", ts=ts, dur=15, args={"External id": correlation}
                ),
                dict(events[2], ts=ts + 2, args={"correlation": correlation}),
                dict(events[3], ts=ts + 3, args={"correlation": correlation, "device": 0}),
            ]
        )
    path.write_text(json.dumps({"traceEvents": events}))
    record = chrome_trace(path, 1)
    assert record["kernels"] == 3
    assert record["calls"] == {"add": {"fg_add": 2}}
    assert record["unknown"] == {"fg_add": 1}
