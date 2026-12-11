"""Exercise the public shortcuts without training, hardware or Docker."""

import json
import os
from pathlib import Path
import runpy
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
QUICK = ROOT / "quickstart"


def preview(cwd, *args):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("GRAPHCAST_", "FLAGOS_", "FLAGGEMS_"))}
    env.update(PYTHON_BIN=sys.executable, PATH=str(Path(sys.executable).parent) + os.pathsep + env["PATH"])
    return subprocess.run([*args, "--dry-run"], cwd=cwd, env=env, capture_output=True, text=True)


def compare(cwd, task, *args):
    direct = preview(cwd, "bash", ROOT / "scripts" / (task + ".sh"), *args)
    shortcut = preview(cwd, QUICK, task, *args)
    assert direct.returncode == 0, direct.stderr
    assert shortcut.returncode == 0, shortcut.stderr
    assert json.loads(shortcut.stdout) == json.loads(direct.stdout)


@pytest.mark.parametrize("model", ["h100", "c550", "bw1101", "810e", "s5000", "910c"])
def test_public_plans(tmp_path, model):
    compare(tmp_path, "train", "--platform", model)
    compare(tmp_path, "infer", "--platform=" + model, "--smoke")


def test_relative_settings_and_overrides(tmp_path):
    name = "machine settings.json"
    (tmp_path / name).write_text(json.dumps({"platform": "c550"}))
    compare(tmp_path, "train", "--settings", name, "--mode", "short8", "--recipe", "c550-c03e")
    compare(tmp_path, "infer", "--settings", name, "--backend", "native", "--smoke")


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


@pytest.mark.parametrize("args,mode", [
    ([], "infer"), (["train"], "train"), (["--rm", "infer"], "infer"),
    (["docker", "train", "--steps", "2"], "train"), (["all"], "all"),
    (["container-only"], "container-only"),
])
def test_legacy_preview_stops_before_hardware(monkeypatch, capsys, args, mode):
    monkeypatch.setattr(sys, "path", sys.path.copy())
    entry = runpy.run_path(str(QUICK))
    monkeypatch.setattr(entry["quickstart_docker"], "detect_platform", lambda: pytest.fail("hardware probe"))
    entry["main"]([*args, "--dry-run"])
    plan = json.loads(capsys.readouterr().out)
    assert plan["entry"] == "legacy-docker"
    assert plan["mode"] == mode
    assert plan["training"] == ("sgd-probe" if mode in ("train", "all") else None)
