"""Approved v5.4 corrections must prove their exact official ancestry."""
import hashlib
import importlib.util
import json
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[2]


def entry():
    spec = importlib.util.spec_from_file_location(
        "v540_correction_entry", ROOT / "scripts/validation/run_flaggems_training.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def digest(hashes):
    return hashlib.sha256(json.dumps(
        hashes, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


@pytest.fixture
def correction(tmp_path, monkeypatch):
    module = entry()
    source = tmp_path / "source"
    originals = {"src/flag_gems/ops/mm.py": "# official matrix\n",
                 "pyproject.toml": "# build\n", "setup.py": "# build\n"}
    for name, text in originals.items():
        path = source / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    before = {name: sha(text) for name, text in originals.items()}
    official = dict(schema="graphcast.flaggems_runtime.v1", version="5.4.0",
                    tag="v5.4.0", commit="6ed2f39071ef85db26b7e64f0652a162f434959c",
                    runtime_files=3, runtime_manifest_sha256=digest(before), overlays=[])
    official_path = tmp_path / "official.json"
    official_path.write_text(json.dumps(official))
    monkeypatch.setattr(module, "RUNTIME_LOCK", official_path)
    name = "src/flag_gems/ops/mm.py"
    updated = "# matrix honoring precision\n"
    (source / name).write_text(updated)
    after = {**before, name: sha(updated)}
    lock = {**official, "source_kind": "approved_v540_corrections",
            "runtime_manifest_sha256": digest(after),
            "baseline_runtime_manifest_sha256": digest(before),
            "patch_sha256": "a" * 64,
            "changes": {name: {"before_sha256": before[name], "after_sha256": after[name]}}}
    return module, source, official, before, lock, after


def test_exact_recorded_correction_is_accepted_without_waiving_other_files(correction):
    module, source, _, _, lock, after = correction
    assert module.verify_runtime(source, lock) == after
    (source / "src/flag_gems/extra.py").write_text("# unapproved\n")
    with pytest.raises(ValueError):
        module.verify_runtime(source, lock)


@pytest.mark.parametrize("fault", ["wrong_base", "wrong_before", "wrong_after", "missing_changes",
                                  "wrong_version", "wrong_commit", "bad_path", "empty_patch"])
def test_matching_final_digest_does_not_waive_correction_provenance(correction, fault):
    module, source, _, _, lock, _ = correction
    change = lock["changes"]["src/flag_gems/ops/mm.py"]
    if fault == "wrong_base":
        lock["baseline_runtime_manifest_sha256"] = "b" * 64
    elif fault == "wrong_before":
        change["before_sha256"] = "b" * 64
    elif fault == "wrong_after":
        change["after_sha256"] = "b" * 64
    elif fault == "missing_changes":
        lock["changes"] = {}
    elif fault == "wrong_version":
        lock["version"] = "5.3.5"
    elif fault == "wrong_commit":
        lock["commit"] = "b" * 40
    elif fault == "bad_path":
        lock["changes"]["../escape.py"] = lock["changes"].pop("src/flag_gems/ops/mm.py")
    else:
        lock["patch_sha256"] = ""
    with pytest.raises(ValueError):
        module.verify_runtime(source, lock)


def test_reconstructed_baseline_includes_every_unchanged_file(correction):
    module, source, _, _, lock, after = correction
    (source / "setup.py").write_text("# unapproved build change\n")
    after["setup.py"] = sha("# unapproved build change\n")
    lock["runtime_manifest_sha256"] = digest(after)
    with pytest.raises(ValueError):
        module.verify_runtime(source, lock)


def test_corrected_source_requires_explicit_selection(correction, monkeypatch):
    module, source, _, _, lock, _ = correction
    path = source.parent / "corrections.json"
    path.write_text(json.dumps(lock))
    monkeypatch.setattr(module, "CORRECTION_LOCK", path, raising=False)
    with pytest.raises(ValueError):
        module.verify_runtime(source)
    monkeypatch.setenv("GRAPHCAST_TRAINING_FLAGGEMS_RUNTIME", "corrections")
    assert module.verify_runtime(source) == module.runtime_hashes(source)


def test_unknown_selection_cannot_load_an_arbitrary_manifest(correction, monkeypatch):
    module, source, _, _, _, _ = correction
    monkeypatch.setenv("GRAPHCAST_TRAINING_FLAGGEMS_RUNTIME", "/tmp/untrusted.json")
    with pytest.raises(ValueError, match="selection"):
        module.verify_runtime(source)


def test_a_self_declared_official_lock_cannot_relabel_modified_source(correction):
    module, source, _, _, lock, _ = correction
    lock["source_kind"] = "official"
    with pytest.raises(ValueError):
        module.verify_runtime(source, lock)


@pytest.mark.parametrize("kind", [None, "official", "untrusted"])
def test_corrections_selection_is_bound_to_correction_provenance(correction, monkeypatch, kind):
    module, source, _, _, lock, _ = correction
    if kind is None:
        del lock["source_kind"]
    else:
        lock["source_kind"] = kind
    path = source.parent / "wrong-kind.json"
    path.write_text(json.dumps(lock))
    monkeypatch.setattr(module, "CORRECTION_LOCK", path)
    with pytest.raises(ValueError):
        module.load_runtime_lock("corrections")
