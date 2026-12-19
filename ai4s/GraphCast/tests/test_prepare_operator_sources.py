"""CPU-only source preparation through the real public launchers."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def cli(script, *args, fails=False):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("GRAPHCAST_", "FLAGOS_"))}
    env["PYTHON_BIN"] = sys.executable
    result = subprocess.run(
        ["bash", str(ROOT / "scripts" / f"{script}.sh"), *map(str, args)],
        env=env,
        capture_output=True,
        text=True,
    )
    if fails:
        assert result.returncode != 0
        return result.stderr
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


@pytest.mark.parametrize("model", ["h100", "c550", "bw1101", "810e", "910c", "s5000"])
@pytest.mark.parametrize("task", ["train", "infer"])
def test_prepare_follows_public_selection_without_writes(tmp_path, model, task):
    settings = tmp_path / "machine.json"
    settings.write_text(json.dumps({"platform": model, "flaggems_source_root": "FlagGems"}))
    args = ["--settings", settings, "--dry-run"]
    if task == "infer":
        args.extend(["--case", ROOT / "configs/workloads/inference/retest-case.example.json"])
    expected = cli(task, *args)
    prepared = cli("prepare", task, *args)
    assert prepared["release"] == expected["operator_release"]
    assert prepared["operators"] == expected["platform_selection"]["requested_operators"]
    if model == "h100":
        assert prepared["action"] == "native"
    else:
        assert prepared["preview_only"] and prepared["action"] == "build"
        assert Path(prepared["root"]) == tmp_path.resolve() / "FlagGems"
        assert "helpers" not in prepared["release"]["public_sources"]
    assert list(tmp_path.iterdir()) == [settings]


def test_inference_helpers_must_export_required_symbols(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "tools"))
    import prepare_operator_sources as prep

    package = tmp_path / "src/flag_gems"
    for name, text in {
        "utils/matmul_precision.py": "# round_tf32_rne",
        "ops/index_add.py": "def _validate_index_add_args(): pass",
        "runtime/backend/_ascend/ops/__init__.py": "from .mul import mul_",
    }.items():
        path = package / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    with pytest.raises(ValueError, match="round_tf32_rne"):
        prep.verify_inference_helpers(tmp_path, "C550")
    (package / "utils/matmul_precision.py").write_text("def round_tf32_rne(x): return x")
    prep.verify_inference_helpers(tmp_path, "C550")
    prep.verify_inference_helpers(tmp_path, "S5000")
    with pytest.raises(ValueError, match="Ascend mul export"):
        prep.verify_inference_helpers(tmp_path, "910C")
    (package / "runtime/backend/_ascend/ops/__init__.py").write_text("from .mul import mul")
    prep.verify_inference_helpers(tmp_path, "910C")


def test_build_from_sources_exports_committed_tree(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "tools"))
    import prepare_operator_sources as prep

    repo, dest = tmp_path / "fork", tmp_path / "export"
    name = "src/flag_gems/__init__.py"
    file = repo / name
    file.parent.mkdir(parents=True)
    file.write_bytes(b"pinned")

    def git(*args):
        return subprocess.check_output(["git", "-C", repo, *args], text=True).strip()

    git("init", "-q")
    git("add", ".")
    git(
        "-c",
        "user.name=test",
        "-c",
        "user.email=test@example.org",
        "-c",
        "commit.gpgsign=false",
        "commit",
        "-qm",
        "fixture",
    )
    commit = git("rev-parse", "HEAD")
    file.write_bytes(b"uncommitted")
    prep.build_from_sources(repo, commit, dest, {}, {})
    assert (dest / name).read_bytes() == b"pinned"

    # A local Fork can still depend on an upstream file from a different commit.
    file.write_bytes(b"official")
    git("add", ".")
    git(
        "-c",
        "user.name=test",
        "-c",
        "user.email=test@example.org",
        "-c",
        "commit.gpgsign=false",
        "commit",
        "-qm",
        "upstream",
    )
    layers = [{"repository": "official", "commit": git("rev-parse", "HEAD"), "files": [name]}]
    mixed = tmp_path / "mixed"
    prep.build_from_sources(
        repo, commit, mixed, {"public_sources": {"overrides": layers}}, {}, offline=True
    )
    assert (mixed / name).read_bytes() == b"official"

    # A pinned checkout may have removed a legacy module from its upstream base.
    direct = {
        "repository": "https://example.com/fork.git",
        "commit": commit,
        "export_commit": True,
        "base": {"repository": "unused", "commit": "0" * 40},
        "overrides": [{"repository": "unused", "commit": "1" * 40, "files": ["deleted.py"]}],
    }
    clean = tmp_path / "clean"
    prep.build_from_sources(
        None, commit, clean, {"public_sources": direct}, {}, cache=tmp_path, offline=True
    )
    assert (clean / name).read_bytes() == b"pinned"
    assert not (clean / "deleted.py").exists()


def test_sources_json_commits_are_valid_shas():
    pins = json.loads((ROOT / "configs/operators/sources.json").read_text())
    recipes = json.loads((ROOT / "configs/platforms.json").read_text())["recipes"]["training"]
    named = {name for name in recipes if name != "standard"}
    models = json.loads((ROOT / "configs/platforms.json").read_text())["models"]
    auto = {
        json.loads((ROOT / row["operators"]).read_text())["training"]["name"]
        for row in models.values()
        if row["train"] == "standard" and "operators" in row
    }
    assert {
        key.removeprefix("training/") for key in pins["flaggems"] if key.startswith("training/")
    } == named | auto
    assert len(named | auto) == 5
    assert set(pins["source_layers"]) == set(pins["flaggems"].values())
    assert len(pins["source_layers"]) == 1
    assert len([key for key in pins["flaggems"] if key.startswith("inference/")]) == 5
    for commit in pins["source_layers"]:
        assert len(commit) == 40 and int(commit, 16)


def test_reproduction_preview_is_read_only_and_rejects_native(tmp_path):
    args = [
        "--reproduction-repo",
        tmp_path / "repo",
        "--dry-run",
        "--flaggems-source-root",
        tmp_path / "export",
    ]
    plan = cli("prepare", "train", "--platform", "810e", *args)
    assert plan["preview_only"] and len(plan["reproduction_commit"]) == 40
    assert list(tmp_path.iterdir()) == []
    assert "Native" in cli("prepare", "train", "--platform", "h100", *args, fails=True)


def test_public_source_layers_overlay_overrides_on_base(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "tools"))
    import prepare_operator_sources as prep

    base_repo = tmp_path / "official"
    (base_repo / "src/flag_gems").mkdir(parents=True)
    (base_repo / "src/flag_gems/__init__.py").write_bytes(b"base-init")
    (base_repo / "src/flag_gems/mm.py").write_bytes(b"base-mm")
    subprocess.check_call(["git", "-C", base_repo, "init", "-q"])
    subprocess.check_call(["git", "-C", base_repo, "add", "."])
    subprocess.check_call(
        [
            "git",
            "-C",
            base_repo,
            "-c",
            "user.name=t",
            "-c",
            "user.email=t@e",
            "-c",
            "commit.gpgsign=false",
            "commit",
            "-qm",
            "init",
        ]
    )
    official = subprocess.check_output(
        ["git", "-C", base_repo, "rev-parse", "HEAD"], text=True
    ).strip()
    fork = "b" * 40
    extra = "src/flag_gems/mm.py"
    release = {
        "public_sources": {
            "repository": "fork",
            "commit": fork,
            "base": {"repository": "official", "commit": official},
            "overrides": [{"repository": "fork", "commit": fork, "files": [extra]}],
        }
    }
    monkeypatch.setattr(
        prep,
        "_pinned_repo",
        lambda cache, url, rev, offline: base_repo if url == "official" else "fork",
    )
    orig_pinned = prep._pinned_files
    monkeypatch.setattr(
        prep,
        "_pinned_files",
        lambda r, c, paths: [b"fork-mm"] if r == "fork" else orig_pinned(r, c, paths),
    )
    dest = tmp_path / "out"
    prep.build_from_sources(None, fork, dest, release, {}, cache=tmp_path / "cache")
    assert (dest / "src/flag_gems/__init__.py").read_bytes() == b"base-init"
    assert (dest / extra).read_bytes() == b"fork-mm"
