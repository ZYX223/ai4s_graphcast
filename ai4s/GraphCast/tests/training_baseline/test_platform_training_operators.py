"""Public training startup selects only the operator policy for this workload."""

import json
import os
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
FULL = ROOT / "configs/operators/policies/training/graphcast_training_full.yaml"
LEGACY = ROOT / "configs/operators/policies/training/graphcast_training.yaml"


def preview(*args):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("GRAPHCAST_", "FLAGOS_"))}
    raw = subprocess.check_output(
        ["bash", "scripts/train.sh", *args, "--dry-run"], cwd=ROOT, env=env
    )
    return json.loads(raw)


def test_thead_training_selects_tested_list_and_both_worker_scopes(tmp_path):
    machine = tmp_path / "machine.json"
    machine.write_text(json.dumps({"platform": "thead", "flaggems_root": "source-rows"}))
    plan = preview(
        "--settings", str(machine), "--backend", "flaggems", "--output-dir", str(tmp_path / "run")
    )
    env = plan["environment"]
    assert env["GRAPHCAST_FLAGGEMS_CONFIG"] == str(FULL)
    names = env["GRAPHCAST_FLAGGEMS_OPS"].split(",")
    assert names == plan["platform_selection"]["requested_operators"]
    assert len(names) == 46 and "foreach_norm" not in names
    assert env["GRAPHCAST_FLAGGEMS_SOURCE_ROOT"] == str(tmp_path / "source-rows")
    assert env["GEMS_VENDOR"] == "thead"
    assert plan["operator_policy"]["adapters"] == ["ptg_clip", "layernorm"]
    worker = plan["launch_command"]
    wrapper = worker.index(str(ROOT / "src/graphcast_compat/training_adapters.py"))
    assert worker[wrapper + 1 : wrapper + 6] == [
        "--platform-operators",
        "thead",
        "--operator-reports",
        str(tmp_path / "run/operator-reports"),
        str(ROOT / "scripts/training/run_official_epoch_training.py"),
    ]
    assert plan["forward_backward_coverage"] == "unverified"
    assert not (tmp_path / "run").exists()


@pytest.mark.parametrize(
    "args,config",
    [
        (["--platform", p, "--backend", "flaggems"], str(LEGACY))
        for p in ("metax", "hygon", "ascend910c", "h100", "mthreads")
    ]
    + [
        (["--platform", "thead", "--backend", "native"], str(LEGACY)),
        (["--platform", "thead", "--backend", "flaggems", "--mp", "2"], str(LEGACY)),
        (
            ["--platform", "thead", "--backend", "flaggems", "--tensor-core", "disabled"],
            str(LEGACY),
        ),
        (
            ["--platform", "thead", "--backend", "flaggems", "--flaggems-config", str(FULL)],
            str(FULL),
        ),
        (["--platform", "thead", "--backend", "flaggems", "--flaggems-ops", "add,mm"], str(LEGACY)),
        (
            ["--platform", "thead", "--backend", "flaggems", "--flaggems-variant", "official"],
            str(LEGACY),
        ),
    ],
)
def test_other_platforms_and_explicit_choices_keep_their_worker(args, config):
    plan = preview(*args)
    assert "operator_policy" not in plan
    assert "--training-variant" not in plan["engine_argv"]
    assert "--platform-operators" not in plan["launch_command"]
    assert Path(plan["environment"]["GRAPHCAST_FLAGGEMS_CONFIG"]).samefile(config)
    if "--flaggems-ops" in args:
        assert plan["environment"]["GRAPHCAST_FLAGGEMS_OPS"] == "add,mm"


def test_platform_policy_rejects_missing_explicit_source_before_import(tmp_path, monkeypatch):
    import runpy
    from unittest.mock import patch

    worker = ROOT / "src/graphcast_compat/training_adapters.py"
    engine = ROOT / "scripts/training/run_official_epoch_training.py"
    argv = [
        str(worker),
        "--platform-operators",
        "thead",
        "--operator-reports",
        str(tmp_path),
        str(engine),
    ]
    for k, v in preview("--platform", "thead", "--backend", "flaggems")["environment"].items():
        monkeypatch.setenv(k, v)
    monkeypatch.setenv("GRAPHCAST_FLAGGEMS_SOURCE_ROOT", str(tmp_path))
    with patch("sys.argv", argv), pytest.raises(ValueError, match="FlagGems source tree missing"):
        runpy.run_path(str(worker), run_name="__main__")
    monkeypatch.setenv("GRAPHCAST_FLAGGEMS_OPS", "mm")
    with patch("sys.argv", argv), pytest.raises(ValueError, match="operator list mismatch"):
        runpy.run_path(str(worker), run_name="__main__")


def test_platform_adapters_work_for_any_declared_platform_without_custom_worker(
    tmp_path, monkeypatch
):
    """Adding a platform operator_policy requires only JSON config, not a new Python worker."""
    import importlib.util
    import sys
    import types

    monkeypatch.syspath_prepend(str(ROOT / "scripts/training"))
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location(
        "adapter_generic", ROOT / "src/graphcast_compat/training_adapters.py"
    )
    adapter_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(adapter_mod)

    from training import training_profile

    fake_policy = {
        "name": "hygon-ln-only",
        "operator_config": "configs/operators/policies/training/graphcast_training_full.yaml",
        "environment": {"GEMS_VENDOR": "hygon"},
        "adapters": ["layernorm"],
    }
    monkeypatch.setattr(training_profile, "automatic_training_policy", {"hygon": fake_policy}.get)
    monkeypatch.setenv("GRAPHCAST_PLATFORM", "hygon")
    monkeypatch.setenv("GRAPHCAST_FLAGOS_MODE", "flaggems")
    monkeypatch.setenv("GRAPHCAST_ACCELERATOR_TYPE", "cuda")
    monkeypatch.setenv("GEMS_VENDOR", "hygon")
    monkeypatch.setenv("GRAPHCAST_FLAGGEMS_CONFIG", str(FULL))
    monkeypatch.setenv("GRAPHCAST_FLAGGEMS_OPS", "")
    monkeypatch.delenv("GRAPHCAST_FLAGGEMS_SOURCE_ROOT", raising=False)

    monkeypatch.setattr(
        training_profile,
        "import_verified_flaggems",
        lambda *a, **k: (types.ModuleType("flag_gems"), {}),
    )
    monkeypatch.setattr(training_profile, "verify_single_device", lambda *a, **k: None)
    monkeypatch.setitem(sys.modules, "torch", types.ModuleType("torch"))
    ln_mod = types.ModuleType("graphcast_compat.training_layernorm_routing")
    ln_mod.ModelLayerNormRouting = lambda: "ln-adapter"
    monkeypatch.setitem(sys.modules, "graphcast_compat.training_layernorm_routing", ln_mod)

    adapters = adapter_mod.platform_adapters("hygon", tmp_path)
    assert len(adapters) == 1
    assert adapters[0][0].name == "layernorm.json"
    assert adapters[0][1] == "ln-adapter"
