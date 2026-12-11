"""Check the public engine split against the immutable C550 source without training."""
import ast
import hashlib
import json
from pathlib import Path
import runpy
import shutil
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[2]
TRAINING = ROOT / "scripts/training"
HISTORY = ROOT / "tools/c550_reproduction"


def definitions(source):
    return {node.name: ast.dump(node) for node in ast.parse(source).body
            if isinstance(node, (ast.FunctionDef, ast.ClassDef))}


def test_split_preserves_archived_functions_and_classes(monkeypatch):
    monkeypatch.syspath_prepend(str(TRAINING))
    from training_profile import ENGINE_PATH, public_engine_sources, verify_tree

    revision = "0a07f098c723753e7748ee920fb8c98709399720"
    # Source archives and shallow clones may lack the historical comparison tree.
    if not shutil.which("git") or subprocess.run(
        ["git", "cat-file", "-e", revision], cwd=ROOT, capture_output=True,
    ).returncode:
        pytest.skip(f"Historical AST comparison requires GraphCast commit {revision}")
    original = subprocess.check_output(
        ["git", "show", f"{revision}:ai4s/graphcast/{ENGINE_PATH}"], cwd=ROOT,
    )
    pins = public_engine_sources(hashlib.sha256(original).hexdigest())
    verify_tree(ROOT, pins, reject_unlisted=False)
    actual = {}
    for path in pins:
        moved = definitions((ROOT / path).read_bytes())
        assert not actual.keys() & moved.keys()
        actual.update(moved)
    assert actual == definitions(original)


def test_split_rejects_wrong_parent_or_changed_helper(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(TRAINING))
    from training_profile import public_engine_sources, verify_tree

    with pytest.raises(ValueError, match="unrecognized archived"):
        public_engine_sources("0" * 64)
    plan = json.loads((HISTORY / "templates/short8/plan-template.json").read_text())
    pins = public_engine_sources(plan["runner_sha256"])
    for name in pins:
        target = tmp_path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, target)
    for name in pins:
        target = tmp_path / name
        target.write_text("# changed")
        with pytest.raises(ValueError, match="source drift"):
            verify_tree(tmp_path, pins, reject_unlisted=False)
        shutil.copyfile(ROOT / name, target)


def test_sparse_sampler_can_still_intercept_engine(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(TRAINING))
    import short8
    from training_profile import ENGINE_PATH, public_engine_sources

    monkeypatch.syspath_prepend(str(short8.HARNESS))
    import sampling_runtime

    install = sampling_runtime.install
    seen = []

    def install_without_training(runner, completion):
        controller = install(runner, completion)
        # Stop before argument parsing or device setup, after installing all hooks.
        def stop():
            assert runner.train.__globals__["resolve_training_schedule"] == controller.resolve
            seen.append(True)
            return 0
        runner._main = stop
        return controller

    monkeypatch.setattr(sampling_runtime, "install", install_without_training)
    monkeypatch.setattr(sampling_runtime, "STATE", {})
    monkeypatch.setattr(runpy, "run_path", runpy.run_path)
    monkeypatch.setitem(sys.modules, "np43_frozen_runner", None)
    plan = json.loads(short8.TEMPLATE.read_text())
    digest = public_engine_sources(plan["runner_sha256"])[ENGINE_PATH]
    sampling_runtime.bind(dict(plan, model=str(ROOT), output_dir=str(tmp_path), runner_sha256=digest))
    with pytest.raises(SystemExit) as exit_info:
        runpy.run_path(str(ROOT / ENGINE_PATH))
    assert exit_info.value.code == 0 and seen == [True]
    assert json.loads((tmp_path / "sampling-contract.json").read_text())["runner_sha256"] == digest
