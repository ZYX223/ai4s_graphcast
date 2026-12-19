"""Exercise the public shortcuts without training, hardware or Docker."""

import json
import os
import runpy
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
QUICK = ROOT / "quickstart"


def preview(cwd, *args):
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("GRAPHCAST_", "FLAGOS_", "FLAGGEMS_"))
    }
    env.update(
        PYTHON_BIN=sys.executable, PATH=str(Path(sys.executable).parent) + os.pathsep + env["PATH"]
    )
    return subprocess.run([*args, "--dry-run"], cwd=cwd, env=env, capture_output=True, text=True)


def compare(cwd, task, *args):
    direct = preview(cwd, "bash", ROOT / "scripts" / (task + ".sh"), *args)
    shortcut = preview(cwd, QUICK, task, *args)
    assert direct.returncode == 0, direct.stderr
    assert shortcut.returncode == 0, shortcut.stderr
    plan = json.loads(shortcut.stdout)
    assert plan == json.loads(direct.stdout)
    return plan


@pytest.mark.parametrize("model", ["h100", "c550", "bw1101", "810e", "s5000", "910c"])
def test_public_plans(tmp_path, model):
    settings = json.loads((ROOT / "configs/machine.example.json").read_text())
    settings.update(platform=model, flaggems_source_root="shared-ops")
    (tmp_path / "machine.json").write_text(json.dumps(settings))
    shutil.copyfile(
        ROOT / "configs/workloads/inference/retest-case.example.json", tmp_path / "rollout.json"
    )
    args = ["--settings", "machine.json", "--output-dir"]
    train = compare(tmp_path, "train", *args, "runs/train")
    infer = compare(tmp_path, "infer", *args, "runs/infer")
    assert train["stop_at_update"] == 38 and train["global_batch_size"] == 2
    assert infer["mode"] == "rollout"
    command = infer["launch_command"]
    assert command[command.index("--steps") + 1] == "40"
    assert (
        train["requested_backend"]
        == infer["requested_backend"]
        == ("native" if model == "h100" else "flaggems")
    )
    if model == "h100":
        assert "reference_environment" not in train and "reference_environment" not in infer
        return
    train_env, infer_env = train["reference_environment"], infer["reference_environment"]
    for key in ("image", "tested_image_id", "python", "pythonpath"):
        assert train_env[key] == infer_env[key]
    assert train_env["image_source"] == ("offline" if model == "910c" else "registry")
    assert ("@sha256:" in train_env["image"]) == (model != "910c")
    for plan in (train, infer):
        assert plan["environment"]["GRAPHCAST_FLAGGEMS_SOURCE_ROOT"] == str(tmp_path / "shared-ops")
        env = plan["reference_environment"]
        assert env["mounts"] and env["pythonpath"] and env["packages"]["numpy"]
        assert env["versions"]["torch"] and env["versions"]["triton"]
    if model == "910c":
        assert train_env["env"]["TORCH_DEVICE_BACKEND_AUTOLOAD"] == "0"
        assert infer_env["env"]["TORCH_DEVICE_BACKEND_AUTOLOAD"] == "1"
    else:
        assert train_env == infer_env


def test_relative_settings_and_overrides(tmp_path):
    name = "machine settings.json"
    (tmp_path / name).write_text(json.dumps({"platform": "c550"}))
    compare(tmp_path, "train", "--settings", name, "--mode", "short8", "--recipe", "c550-c03e")
    compare(
        tmp_path,
        "infer",
        "--settings",
        name,
        "--backend",
        "native",
        "--case",
        ROOT / "configs/workloads/inference/retest-case.example.json",
    )


def test_bad_model_preserves_public_error(tmp_path):
    args = ["--platform", "unknown-model"]
    direct = preview(tmp_path, "bash", ROOT / "scripts/train.sh", *args)
    shortcut = preview(tmp_path, QUICK, "train", *args)
    assert shortcut.returncode == direct.returncode != 0
    assert shortcut.stderr == direct.stderr


def test_launch_forwards_exact_arguments(monkeypatch):
    monkeypatch.setattr(sys, "path", sys.path.copy())
    main = runpy.run_path(str(QUICK))["main"]
    calls = []
    monkeypatch.setattr(os, "execvp", lambda program, argv: calls.append((program, argv)))
    args = ["--settings", "relative dir/machine.json", "--output-dir", "dir with spaces"]
    main(["train", *args])
    assert calls == [("bash", ["bash", str(ROOT / "scripts/train.sh"), *args])]


def test_help_and_unknown_subcommand(capsys):
    main = runpy.run_path(str(QUICK))["main"]
    main([])
    assert "train --platform" in capsys.readouterr().out
    with pytest.raises(SystemExit) as exc_info:
        main(["docker"])
    assert exc_info.value.code == 2
    assert "unknown quickstart command" in capsys.readouterr().err
