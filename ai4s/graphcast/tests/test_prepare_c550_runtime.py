"""Compose tiny real Git objects; never fetch or import GPU dependencies."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import prepare_flaggems_runtime as preparation


def sha(data): return hashlib.sha256(data).hexdigest()


def git(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()


@pytest.fixture
def trees(tmp_path, monkeypatch):
    base = tmp_path / "base"
    common = tmp_path / "common"
    base.mkdir(); common.mkdir()
    content = {"src/flag_gems/__init__.py": b"# frozen init\n", "src/flag_gems/ops/mm.py": b"old = 1\n"}
    for name, data in content.items():
        path = base / name; path.parent.mkdir(parents=True, exist_ok=True); path.write_bytes(data)
    patch = b"accepted = 2\n"
    base_manifest = {name: sha(data) for name, data in content.items()}
    accepted = dict(base_manifest, **{"src/flag_gems/ops/mm.py": sha(patch)})
    prefix = "patches/flaggems/wip-metax-c550-training-c03e"
    directory = common / prefix
    directory.mkdir(parents=True)
    for name, data in (("BASE_SOURCE_MANIFEST.json", base_manifest), ("ACCEPTED_SOURCE_MANIFEST.json", accepted)):
        (directory / name).write_text(json.dumps(data, indent=2) + "\n")
    target = directory / "files/src/flag_gems/ops/mm.py"
    target.parent.mkdir(parents=True); target.write_bytes(patch)
    git(common, "init", "-q")
    git(common, "add", ".")
    git(common, "-c", "user.name=Test", "-c", "user.email=test@example.com", "commit", "-qm", "fixture")
    policy = dict(commit=git(common, "rev-parse", "HEAD"), snapshot=prefix,
        base_manifest_sha256=sha((directory / "BASE_SOURCE_MANIFEST.json").read_bytes()),
        accepted_manifest_sha256=sha((directory / "ACCEPTED_SOURCE_MANIFEST.json").read_bytes()),
        files=2, overlay={"src/flag_gems/ops/mm.py": sha(patch)})
    monkeypatch.setattr(preparation, "load_training_runtime_policy", lambda: policy)
    return base, common, tmp_path / "out", policy


def test_pinned_objects_are_used_even_when_common_checkout_is_dirty(trees):
    base, common, out, policy = trees
    (common / policy["snapshot"] / "files/src/flag_gems/ops/mm.py").write_text("wrong = 0")
    result = preparation.prepare_training_runtime(base, common, out)
    assert (out / "src/flag_gems/ops/mm.py").read_bytes() == b"accepted = 2\n"
    assert (base / "src/flag_gems/ops/mm.py").read_bytes() == b"old = 1\n"
    assert result["accepted_manifest_sha256"] == policy["accepted_manifest_sha256"]
    assert (out / "retest-source-manifest.json").is_file()
    assert (out / "training-runtime-provenance.json").is_file()


def test_existing_destination_is_never_replaced(trees):
    base, common, out, _ = trees
    out.mkdir(); (out / "keep").write_text("original")
    with pytest.raises(preparation.PreparationError, match="exists"):
        preparation.prepare_training_runtime(base, common, out)
    assert (out / "keep").read_text() == "original"


def test_cli_fetches_pinned_common_with_genuine_parent(trees, monkeypatch, capsys):
    base, common, out, policy = trees
    policy["repository"] = common.as_uri()
    cache = base.parent / "cache"
    command = ["prepare", "--training-profile", "c550-c03e", "--cache-root", str(cache),
               "--destination", str(out)]
    monkeypatch.setattr(sys, "argv", command + ["--base-source", str(base)])
    assert preparation.main() == 0
    assert (out / "src/flag_gems/ops/mm.py").read_bytes() == b"accepted = 2\n"


@pytest.mark.parametrize("which", ["base", "overlay", "manifest", "commit"])
def test_source_drift_aborts_without_publishing_partial_tree(trees, which):
    base, common, out, policy = trees
    if which == "base": (base / "src/flag_gems/ops/mm.py").write_text("drift")
    if which == "overlay": policy["overlay"]["src/flag_gems/ops/mm.py"] = "0" * 64
    if which == "manifest": policy["base_manifest_sha256"] = "0" * 64
    if which == "commit": policy["commit"] = "0" * 40
    with pytest.raises(preparation.PreparationError):
        preparation.prepare_training_runtime(base, common, out)
    assert not out.exists()
    assert not list(out.parent.glob(".out.staged-*"))


def test_destination_cannot_be_inside_inputs(trees):
    base, common, _, _ = trees
    with pytest.raises(preparation.PreparationError, match="overlap"):
        preparation.prepare_training_runtime(base, common, base / "new")


def test_symlink_parent_source_is_not_copied_as_unaudited_payload(trees):
    base, common, out, _ = trees
    path = base / "src/flag_gems/ops/mm.py"
    other = base.parent / "external.py"; other.write_bytes(path.read_bytes())
    path.unlink(); path.symlink_to(other)
    with pytest.raises(preparation.PreparationError, match="unsafe"):
        preparation.prepare_training_runtime(base, common, out)
