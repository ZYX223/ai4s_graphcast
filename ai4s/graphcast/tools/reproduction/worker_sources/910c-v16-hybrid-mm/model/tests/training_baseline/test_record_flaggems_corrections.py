"""Correction records must be replayable against the exact official base."""
import hashlib
import importlib.util
import json
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "tools/record_flaggems_corrections.py"


def recorder():
    assert SCRIPT.is_file(), "a reproducible correction recorder is required"
    spec = importlib.util.spec_from_file_location("correction_recorder", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def trees(tmp_path, monkeypatch):
    module = recorder()
    original, candidate = tmp_path / "official", tmp_path / "candidate"
    contents = {"src/flag_gems/ops/mm.py": "# original\n",
                "pyproject.toml": "# build\n", "setup.py": "# build\n"}
    hashes = {}
    for name, text in contents.items():
        hashes[name] = hashlib.sha256(text.encode()).hexdigest()
        for tree in (original, candidate):
            path = tree / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
    lock = dict(schema="graphcast.flaggems_runtime.v1", version="5.4.0", tag="v5.4.0",
        commit="6ed2f39071ef85db26b7e64f0652a162f434959c", runtime_files=3, overlays=[],
        runtime_manifest_sha256=hashlib.sha256(json.dumps(
            hashes, sort_keys=True, separators=(",", ":")).encode()).hexdigest())
    pin = tmp_path / "official.json"
    pin.write_text(json.dumps(lock))
    monkeypatch.setattr(module.entry, "RUNTIME_LOCK", pin)
    return module, original, candidate, hashes


def test_record_has_exact_before_after_and_independent_patch_hash(trees):
    module, original, candidate, before = trees
    name = "src/flag_gems/ops/mm.py"
    (candidate / name).write_text("# corrected\n")
    patch = b"recorded source diff\n"
    lock = module.make_manifest(original, candidate, patch)
    assert lock["source_kind"] == "approved_v540_corrections"
    assert lock["patch_sha256"] == hashlib.sha256(patch).hexdigest()
    assert lock["changes"] == {name: {
        "before_sha256": before[name],
        "after_sha256": hashlib.sha256(b"# corrected\n").hexdigest()}}
    assert module.entry.verify_runtime(candidate, lock) == module.entry.runtime_hashes(candidate)


def test_recorder_rejects_modified_official_base(trees):
    module, original, candidate, _ = trees
    (original / "setup.py").write_text("# altered base\n")
    (candidate / "setup.py").write_text("# candidate\n")
    with pytest.raises(ValueError):
        module.make_manifest(original, candidate, b"diff")


@pytest.mark.parametrize("change,patch", [(False, b"diff"), (True, b"")])
def test_no_correction_can_be_reported_without_change_and_diff(trees, change, patch):
    module, original, candidate, _ = trees
    if change:
        (candidate / "setup.py").write_text("# candidate\n")
    with pytest.raises(ValueError):
        module.make_manifest(original, candidate, patch)
