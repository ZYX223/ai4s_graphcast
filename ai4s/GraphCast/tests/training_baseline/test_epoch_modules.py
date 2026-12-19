"""Check the modular public training engine split and short8 sampler interception."""

import ast
import runpy
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
TRAINING = ROOT / "scripts/training"


def test_split_engine_modules_stay_modular():
    engine = TRAINING / "run_official_epoch_training.py"
    for name in (
        "epoch_arguments.py",
        "epoch_reporting.py",
        "epoch_setup.py",
        "epoch_loop.py",
        "epoch_finalize.py",
    ):
        assert (TRAINING / name).is_file()
    tree = ast.parse(engine.read_text(encoding="utf-8"))
    train_fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "train")
    assert train_fn.end_lineno - train_fn.lineno + 1 < 120


def test_sparse_sampler_can_still_intercept_engine(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(TRAINING))
    import short8
    from training.training_profile import ENGINE_PATH

    install = short8.Controller
    seen = []

    def install_without_training(runner, completion):
        controller = install(runner, completion)

        # Stop before argument parsing or device setup, after installing all hooks.
        def stop():
            assert runner.resolve_training_schedule == controller.resolve
            seen.append(True)
            return 0

        runner._main = stop
        return controller

    monkeypatch.setattr(short8, "Controller", install_without_training)
    monkeypatch.setattr(short8, "STATE", {})
    monkeypatch.setattr(runpy, "run_path", runpy.run_path)
    monkeypatch.setitem(sys.modules, "np43_frozen_runner", None)
    plan = short8.sampling_plan(tmp_path)
    assert plan["checkpoint_sha256"] == short8.FORMAL38["input_sha256"]["initial"]
    short8.bind(plan)
    with pytest.raises(SystemExit) as exit_info:
        runpy.run_path(str(ROOT / ENGINE_PATH))
    assert exit_info.value.code == 0 and seen == [True]
    assert (tmp_path / "sampling-contract.json").is_file()
