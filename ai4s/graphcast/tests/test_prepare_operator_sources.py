"""CPU-only source preparation through the real public launchers."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]


def cli(script, *args, fails=False):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("GRAPHCAST_", "FLAGOS_"))}
    env["PYTHON_BIN"] = sys.executable
    result = subprocess.run(["bash", str(ROOT / "scripts" / f"{script}.sh"), *map(str, args)],
                            env=env, capture_output=True, text=True)
    if fails:
        assert result.returncode != 0
        return result.stderr
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


@pytest.mark.parametrize("model", ["h100", "c550", "bw1101", "810e", "910c", "s5000"])
@pytest.mark.parametrize("task", ["train", "infer"])
def test_prepare_follows_public_selection_without_writes(tmp_path, model, task):
    settings = tmp_path / "machine.json"
    settings.write_text(json.dumps(dict(platform=model, training_flaggems_source_root="train",
                                        inference_flaggems_source_root="infer")))
    args = ["--settings", settings, "--dry-run"]
    extra = []
    lock = tmp_path / "release.json"
    if task == "infer":
        args.append("--smoke")
        if model != "h100":
            extra.extend(["--inference-base", tmp_path / "base"])
    if model != "h100":
        extra.extend(["--write-operator-lock", lock])
    expected = cli(task, *args)
    prepared = cli("prepare", task, *args, *extra)
    assert prepared["release"] == expected["operator_release"]
    assert prepared["operators"] == expected["platform_selection"]["requested_operators"]
    if model == "h100":
        assert prepared["action"] == "native"
    else:
        assert prepared["preview_only"] and prepared["action"] == "build"
        assert Path(prepared["root"]) == tmp_path.resolve() / task
    assert list(tmp_path.iterdir()) == [settings]


def test_wrong_inference_tree_fails_before_lock(tmp_path):
    package = tmp_path / "src/flag_gems"
    package.mkdir(parents=True)
    (package / "__init__.py").touch()
    lock = tmp_path.parent / (tmp_path.name + ".json")
    error = cli("prepare", "infer", "--platform", "c550", "--smoke", "--flaggems-source-root",
                tmp_path, "--write-operator-lock", lock, fails=True)
    assert "operator source differs" in error and not lock.exists()


def test_inference_overlay_uses_identical_git_copy_and_publishes_only_after_check(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "tools"))
    import prepare_operator_sources as prep

    base, cache, dest = (tmp_path / key for key in ("base", "cache", "infer"))
    package = base / "src/flag_gems"
    package.mkdir(parents=True)
    (package / "__init__.py").touch()
    name = "src/flag_gems/mm.py"
    (base / name).write_text("original")
    repo = cache / "example"
    blob = repo / "overlay" / name
    blob.parent.mkdir(parents=True)
    blob.write_bytes(b"pinned")

    def git(*args):
        return subprocess.check_output(["git", "-C", repo, *args], text=True).strip()

    git("init", "-q")
    git("add", ".")
    git("-c", "user.name=test", "-c", "user.email=test@example.org", "-c", "commit.gpgsign=false",
        "commit", "-qm", "fixture")
    commit = git("rev-parse", "HEAD")
    monkeypatch.setattr(prep, "catalog", lambda: {"references": {"archive": {"prefix": "overlay/"}}})
    ref = dict(reference="archive", repository="https://example.invalid/example", commit=commit, url="archive")
    row = dict(status="pinned", path=name, identical_reference_files=[ref])
    selected = dict(operator_sources={"mm": row})
    args = (base, dest, cache, True, {"source": {}}, selected)
    row["sha256"] = ref["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="blob differs"):
        prep.build_inference(*args)
    assert not dest.exists()
    row["sha256"] = ref["sha256"] = hashlib.sha256(b"pinned").hexdigest()
    checked = prep.build_inference(*args)
    assert checked["hashed_source_files"] == 2
    assert (dest / name).read_bytes() == b"pinned"
    assert (base / name).read_text() == "original"
    (dest / "src/flag_gems/__init__.py").write_text("changed")
    with pytest.raises(ValueError, match="prepared inference tree differs"):
        prep.verify(dest, {"source": {}}, selected)


def test_metax_file_without_registration_import_is_rejected(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "tools"))
    import prepare_operator_sources as prep

    package = tmp_path / "src/flag_gems"
    ops = package / "runtime/backend/_metax/ops"
    ops.mkdir(parents=True)
    (package / "__init__.py").touch()
    file = ops / "index_add.py"
    file.touch()
    init = ops / "__init__.py"
    init.write_text("from .index_add import index_add\n")
    row = dict(status="pinned", path=file.relative_to(tmp_path).as_posix(),
               sha256=hashlib.sha256(b"").hexdigest())
    args = (tmp_path, {"source": {}}, {"operator_sources": {"index_add_": row}})
    with pytest.raises(ValueError, match="missing MetaX import for index_add_"):
        prep.verify(*args)
    init.write_text("from .index_add import index_add, index_add_\n")
    assert prep.verify(*args)["hashed_source_files"] == 3


def test_inference_helpers_must_export_required_symbols(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "tools"))
    import prepare_operator_sources as prep

    package = tmp_path / "src/flag_gems"
    for name, text in {
        "runtime/matmul_precision.py": "def should_use_fast_float32_matmul(): pass",
        "utils/triton_lang_extension.py": "# round_to_tf32",
        "ops/index_add.py": "def _validate_index_add_args(): pass",
        "runtime/backend/_ascend/ops/__init__.py": "from .mul import mul_",
    }.items():
        path = package / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    with pytest.raises(ValueError, match="round_to_tf32"):
        prep.verify_inference_helpers(tmp_path, "C550")
    (package / "utils/triton_lang_extension.py").write_text("def round_to_tf32(x): return x")
    prep.verify_inference_helpers(tmp_path, "C550")
    prep.verify_inference_helpers(tmp_path, "S5000")
    with pytest.raises(ValueError, match="Ascend mul export"):
        prep.verify_inference_helpers(tmp_path, "910C")
    (package / "runtime/backend/_ascend/ops/__init__.py").write_text("from .mul import mul")
    prep.verify_inference_helpers(tmp_path, "910C")


def test_reproduction_uses_committed_locked_subset_and_rejects_drift(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "tools"))
    import prepare_operator_sources as prep

    repo, dest = tmp_path / "fork", tmp_path / "export"
    name = "src/flag_gems/__init__.py"
    file = repo / name
    file.parent.mkdir(parents=True)
    file.write_bytes(b"pinned")
    (file.parent / "extra.py").touch()

    def git(*args):
        return subprocess.check_output(["git", "-C", repo, *args], text=True).strip()

    git("init", "-q")
    git("add", ".")
    git("-c", "user.name=test", "-c", "user.email=test@example.org", "-c", "commit.gpgsign=false",
        "commit", "-qm", "fixture")
    commit = git("rev-parse", "HEAD")
    file.write_bytes(b"uncommitted")
    lock = tmp_path / "reference.json"
    release = dict(reference_lock=str(lock), source={})
    lock.write_text(json.dumps(dict(files={name: "0" * 64})))
    with pytest.raises(ValueError, match="operator source differs"):
        prep.build_reproduction(repo, commit, dest, release, {})
    assert not dest.exists()
    lock.write_text(json.dumps(dict(files={name: hashlib.sha256(b"pinned").hexdigest()})))
    prep.build_reproduction(repo, commit, dest, release, {})
    assert (dest / name).read_bytes() == b"pinned"
    assert not (dest / file.parent.relative_to(repo) / "extra.py").exists()


def test_reproduction_mapping_covers_all_non_native_references():
    config = ROOT / "configs/flaggems"
    pins = json.loads((config / "sources/reproduction.json").read_text())
    expected = {p.relative_to(ROOT).as_posix() for p in (config / "locks").glob("*/*.json")
                if json.loads(p.read_text())["scope"] == "portable_source"}
    assert pins["flaggems"].keys() == expected
    for commit in [pins["graphcast"], *pins["flaggems"].values()]:
        assert len(commit) == 40 and int(commit, 16)


def test_reproduction_preview_is_read_only_and_rejects_native(tmp_path):
    args = ["--reproduction-repo", tmp_path / "repo", "--dry-run",
            "--flaggems-source-root", tmp_path / "export"]
    plan = cli("prepare", "train", "--platform", "810e", *args)
    assert plan["preview_only"] and len(plan["reproduction_commit"]) == 40
    assert list(tmp_path.iterdir()) == []
    assert "Native" in cli("prepare", "train", "--platform", "h100", *args, fails=True)


def test_matrix90_locked_launch_requires_prepared_sources(tmp_path):
    out = tmp_path / "run"
    assert "prepared --flaggems-source-root" in cli(
        "train", "--platform", "s5000", "--check-profile", "--output-dir", out, fails=True)
    assert not out.exists()


def test_public_source_layers_read_only_the_assigned_blobs(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "tools"))
    import prepare_operator_sources as prep

    base, extra = "src/flag_gems/__init__.py", "src/flag_gems/mm.py"
    reference = tmp_path / "lock.json"
    reference.write_text(json.dumps({"files": {p: hashlib.sha256(p.encode()).hexdigest() for p in (base, extra)}}))
    official, fork = "a" * 40, "b" * 40
    release = dict(reference_lock=str(reference), source={}, public_sources={
        "repository": "fork", "commit": fork, "base": {"repository": "official", "commit": official},
        "overrides": [{"repository": "fork", "commit": fork, "files": [extra]}]})
    calls = []
    monkeypatch.setattr(prep, "_pinned_repo", lambda cache, url, rev, offline: url)

    def blobs(repo, commit, paths):
        calls.extend((repo, commit, path) for path in paths)
        return [p.encode() for p in paths]

    monkeypatch.setattr(prep, "_pinned_files", blobs)
    prep.build_reproduction(None, fork, tmp_path / "out", release, {}, cache=tmp_path / "cache")
    assert sorted(calls) == [("fork", fork, extra), ("official", official, base)]
    release["public_sources"]["overrides"][0]["files"].append(extra)
    with pytest.raises(ValueError, match="duplicate"):
        prep.build_reproduction(None, fork, tmp_path / "invalid", release, {}, cache=tmp_path / "cache")
    assert not (tmp_path / "invalid").exists()
