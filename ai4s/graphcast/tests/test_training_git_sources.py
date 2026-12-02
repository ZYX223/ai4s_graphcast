import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from training_source_catalog import catalog_policy, pinned_runtime


@pytest.mark.parametrize("model,profile", [
    ("c550", "c550-c03e"), ("bw1101", "bw1101-native-dw"), ("810e", "810e-clip-six"),
    ("s5000", "s5000-dual80-ln"), ("s5000", "s5000-0e8"), ("910c", "910c-source-mm"), ("910c", "910c-v16-hybrid-mm"),
])
def test_training_preview_selects_pinned_sources(model, profile):
    command = ["bash", "scripts/train.sh", "--platform", model, "--dry-run"]
    if profile in ("910c-v16-hybrid-mm", "s5000-0e8"):
        command.extend(["--recipe", profile])
    preview = json.loads(subprocess.check_output(command, cwd=ROOT))
    source = preview["operator_release"]["source"]
    assert source["kind"] == "pinned_git"
    assert all(len(ref["commit"]) == 40 for ref in source["repositories"])
    if model == "bw1101":
        assert len(source["diagnostic_source"]["commit"]) == 40
    if profile == "910c-v16-hybrid-mm":
        assert len(source["external_lock"]["sha256"]) == 64
    if model in {"810e", "c550", "bw1101"}:
        key = "bw1101-mm-full-store" if model == "bw1101" else profile
        assert source["manifest_sha256"] == catalog_policy(key)["accepted_manifest_sha256"]


def test_conflicting_platform_and_source_manifests_are_rejected():
    with pytest.raises(ValueError, match="disagrees"):
        pinned_runtime({"git_source_profile": "810e-clip-six", "source_manifest_sha256": "0" * 64})


def test_locked_external_worker_checks_real_lazy_imports(tmp_path):
    import os
    source = tmp_path / "source"
    package = source / "src/flag_gems"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("")
    kernel = package / "mm.py"
    kernel.write_text("value = 1\n")
    data = {f"src/flag_gems/{p.name}": hashlib.sha256(p.read_bytes()).hexdigest() for p in package.iterdir()}
    lock = tmp_path / "lock.json"
    lock.write_text(json.dumps({"files": data}))
    worker = tmp_path / "worker.py"
    worker.write_text("from flag_gems import mm\nassert mm.value == 1\n")
    env = dict(os.environ, GRAPHCAST_OPERATOR_LOCK_FILE=str(lock), GRAPHCAST_FLAGGEMS_SOURCE_ROOT=str(source),
               GRAPHCAST_OPERATOR_LOCK_SHA256=hashlib.sha256(lock.read_bytes()).hexdigest(),
               PYTHONPATH=str(source / "src"), PYTHONDONTWRITEBYTECODE="1")
    argv = [sys.executable, "-S", str(ROOT / "scripts/training/locked_worker.py"), str(worker)]
    subprocess.run(argv, env=env, check=True)
    kernel.write_text("raise AssertionError('unexpected execution')\n")
    failed = subprocess.run(argv, env=env, capture_output=True, text=True)
    assert failed.returncode and "imported operator source differs: src/flag_gems/mm.py" in failed.stderr
