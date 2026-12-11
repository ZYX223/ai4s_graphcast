"""Public training startup selects only the operator policy for this workload."""
import json
import os
from pathlib import Path
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[2]
FULL = ROOT / "configs/flaggems/training/graphcast_training_full.yaml"
LEGACY = ROOT / "configs/flaggems/training/graphcast_training.yaml"


def preview(*args):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("GRAPHCAST_", "FLAGOS_"))}
    raw = subprocess.check_output(["bash", "scripts/train.sh", *args, "--dry-run"], cwd=ROOT, env=env)
    return json.loads(raw)


def test_thead_training_selects_tested_list_and_both_worker_scopes(tmp_path):
    machine = tmp_path / "machine.json"
    machine.write_text(json.dumps({"platform": "thead", "flaggems_root": "source-rows"}))
    plan = preview("--settings", str(machine), "--backend", "flaggems", "--output-dir", str(tmp_path / "run"))
    env = plan["environment"]
    assert env["GRAPHCAST_FLAGGEMS_CONFIG"] == str(FULL)
    assert env["GRAPHCAST_FLAGGEMS_OPS"] == ""
    assert env["GRAPHCAST_FLAGGEMS_SOURCE_ROOT"] == str(tmp_path / "source-rows")
    assert env["GEMS_VENDOR"] == "thead"
    assert plan["operator_policy"]["adapters"] == ["ptg_clip", "layernorm"]
    worker = plan["launch_command"]
    wrapper = worker.index(str(ROOT / "src/graphcast_compat/training_adapters.py"))
    assert worker[wrapper + 1:wrapper + 6] == [
        "--platform-operators", "thead", "--operator-reports", str(tmp_path / "run/operator-reports"),
        str(ROOT / "scripts/training/run_official_epoch_training.py")]
    assert plan["forward_backward_coverage"] == "unverified"
    assert not (tmp_path / "run").exists()


@pytest.mark.parametrize("args,config", [
    (["--platform", p, "--backend", "flaggems"], str(LEGACY))
    for p in ("metax", "hygon", "ascend910c", "h100", "mthreads")
] + [
    (["--platform", "thead", "--backend", "native"], str(LEGACY)),
    (["--platform", "thead", "--backend", "flaggems", "--mp", "2"], str(LEGACY)),
    (["--platform", "thead", "--backend", "flaggems", "--tensor-core", "disabled"], str(LEGACY)),
    (["--platform", "thead", "--backend", "flaggems", "--flaggems-config", str(FULL)], str(FULL)),
    (["--platform", "thead", "--backend", "flaggems", "--flaggems-ops", "add,mm"], str(LEGACY)),
    (["--platform", "thead", "--backend", "flaggems", "--flaggems-variant", "official"], str(LEGACY)),
])
def test_other_platforms_and_explicit_choices_keep_their_worker(args, config):
    plan = preview(*args)
    assert "operator_policy" not in plan
    assert "--platform-operators" not in plan["launch_command"]
    assert Path(plan["environment"]["GRAPHCAST_FLAGGEMS_CONFIG"]).samefile(config)
    if "--flaggems-ops" in args:
        assert plan["environment"]["GRAPHCAST_FLAGGEMS_OPS"] == "add,mm"


def test_platform_policy_rejects_unverified_source_before_import(tmp_path, monkeypatch):
    from unittest.mock import patch
    import runpy
    worker = ROOT / "src/graphcast_compat/training_adapters.py"
    engine = ROOT / "scripts/training/run_official_epoch_training.py"
    argv = [str(worker), "--platform-operators", "thead", "--operator-reports", str(tmp_path), str(engine)]
    for k, v in preview("--platform", "thead", "--backend", "flaggems")["environment"].items():
        monkeypatch.setenv(k, v)
    monkeypatch.setenv("GRAPHCAST_FLAGGEMS_SOURCE_ROOT", str(tmp_path))
    with patch("sys.argv", argv), pytest.raises(ValueError, match="tested FlagGems checkout"):
        runpy.run_path(str(worker), run_name="__main__")
    (tmp_path / "retest-source-manifest.json").write_text("{}")
    with patch("sys.argv", argv), pytest.raises(ValueError, match="source manifest mismatch"):
        runpy.run_path(str(worker), run_name="__main__")
