"""Public CPU-only operator provenance, source selection, and preview contracts."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


CASE = ROOT / "configs/workloads/inference/retest-case.example.json"


def cli(task, *args, success=True):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("GRAPHCAST_", "FLAGOS_"))}
    env["PYTHON_BIN"] = sys.executable
    result = subprocess.run(
        ["bash", str(ROOT / f"scripts/{task}.sh"), *map(str, args)],
        env=env,
        capture_output=True,
        text=True,
    )
    if success:
        assert result.returncode == 0, result.stderr
        return json.loads(result.stdout)
    assert result.returncode != 0
    return result.stderr


def source(path):
    package = path / "src/flag_gems"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("version = 1\n")
    (package / "mm.py").write_text("def mm(): return 1\n")


def test_local_source_edits_and_custom_ops_are_not_blocked(tmp_path):
    tree = tmp_path / "gems"
    source(tree)
    args = ("--platform", "hygon", "--backend", "flaggems", "--flaggems-source-root", tree)
    plan1 = cli("train", *args, "--dry-run")
    assert plan1["operator_release"]["source_root"] == str(tree.resolve())
    assert plan1["operator_release"]["graphcast"]["commit"]
    # Editing a local FlagGems file or overriding ops must not block local development.
    (tree / "src/flag_gems/mm.py").write_text("def mm(): return 2\n")
    plan2 = cli("train", *args, "--flaggems-ops", "mm", "--dry-run")
    assert (
        plan2["operator_release"]["selection_sha256"]
        != plan1["operator_release"]["selection_sha256"]
    )
    bad = tmp_path / "empty"
    bad.mkdir()
    assert "FlagGems source tree missing" in cli(
        "train",
        "--platform",
        "hygon",
        "--backend",
        "flaggems",
        "--flaggems-source-root",
        bad,
        "--dry-run",
        success=False,
    )


def test_shared_source_root_and_cli_override(tmp_path):
    shared, override = tmp_path / "shared", tmp_path / "override"
    source(shared)
    source(override)
    settings = tmp_path / "machine.json"
    settings.write_text(json.dumps({"platform": "hygon", "flaggems_source_root": "shared"}))
    common = ("--settings", settings, "--backend", "flaggems", "--dry-run")
    custom = tmp_path / "ops.json"
    custom.write_text('{"version":3,"ops":["mm"]}')
    rollout = ("--platform", "bw1101", "--case", CASE, "--flaggems-config", custom)
    for task, extra in (("train", ()), ("infer", rollout)):
        plan = cli(task, *common, *extra)
        assert plan["operator_release"]["source_root"] == str(shared)
        assert plan["environment"]["GRAPHCAST_FLAGGEMS_SOURCE_ROOT"] == str(shared)
        manual = cli(task, *common, *extra, "--flaggems-source-root", override)
        assert manual["operator_release"]["source_root"] == str(override)


def test_task_specific_source_roots_are_rejected(tmp_path):
    settings = tmp_path / "machine.json"
    settings.write_text(
        json.dumps(
            {
                "platform": "bw1101",
                "flaggems_source_root": "shared",
                "training_flaggems_source_root": "train",
                "inference_flaggems_source_root": "infer",
            }
        )
    )
    error = cli("train", "--settings", settings, "--dry-run", success=False)
    assert "unknown settings" in error
    assert "training_flaggems_source_root" in error and "inference_flaggems_source_root" in error


@pytest.mark.parametrize("model", ["810e", "c550", "bw1101", "910c", "s5000"])
def test_training_builtin_yaml_preserves_profile_and_sources(model):
    args = ("--platform", model, "--dry-run")
    auto = cli("train", *args)
    manual = cli("train", *args, "--flaggems-config", auto["platform_selection"]["operator_config"])
    assert manual["operator_release"] == auto["operator_release"]
    assert manual["platform_selection"] == auto["platform_selection"]
    assert manual["launch_command"] == auto["launch_command"]


def test_builtin_release_reports_recommended_git_sources():
    s = cli("train", "--platform", "s5000", "--dry-run")["operator_release"]
    assert s["public_sources"]["export_commit"]
    assert s["public_sources"]["commit"] == "b4edff38d8369dcb1d71cfc62ed94cadcc123f65"
    infer = cli("infer", "--platform", "s5000", "--case", CASE, "--dry-run")["operator_release"]
    for key in ("commit", "package_sha256"):
        assert s["public_sources"][key] == infer["public_sources"][key]
    bw = cli("train", "--platform", "bw1101", "--dry-run")["operator_release"]
    rollout = cli("infer", "--platform", "bw1101", "--case", CASE, "--dry-run")["operator_release"]
    for release in (bw, rollout):
        source = release["public_sources"]
        assert source["export_commit"]
        assert source["commit"] == s["public_sources"]["commit"]
        assert source["package_sha256"] == bw["public_sources"]["package_sha256"]
    assert bw["public_sources"] == dict(rollout["public_sources"], key="training/bw1101-native-dw")


@pytest.mark.parametrize(
    "recipe",
    [
        "bw1101-mm-full-store",
        "910c-source-mm",
        "s5000-0e8",
        "s5000-dual80-ln",
    ],
)
def test_retired_recipes_cannot_select_a_different_source(recipe):
    error = cli("train", "--recipe", recipe, "--dry-run", success=False)
    assert "invalid choice" in error and recipe in error


def test_train_entry_through_symlink_matches_real_checkout(tmp_path):
    alias = tmp_path / "linked checkout"
    alias.symlink_to(ROOT, target_is_directory=True)
    args = ["--platform", "c550", "--dry-run"]
    expected = cli("train", *args)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("GRAPHCAST_", "FLAGOS_"))}
    env["PYTHON_BIN"] = sys.executable
    actual = json.loads(
        subprocess.check_output(["bash", alias / "scripts/train.sh", *args], env=env)
    )
    assert actual["launch_command"] == expected["launch_command"]
    assert actual["operator_release"] == expected["operator_release"]


@pytest.mark.parametrize(
    "model,count",
    [
        ("c550", 46),
        ("bw1101", 46),
        ("810e", 46),
        ("910c", 39),
        ("s5000", 52),
    ],
)
def test_training_preview_reports_operators_and_sources(model, count):
    plan = cli("train", "--platform", model, "--dry-run")
    selected = plan["platform_selection"]
    preview = selected["operators"]
    assert preview["sources"] == "configs/operators/sources.json"
    assert len(preview["requested"]) == count
    assert preview["requested"] == selected["requested_operators"]
    assert preview["commit"] == plan["operator_release"]["public_sources"]["commit"]
    assert selected["actual_coverage"] == "unverified"
    if model == "910c":
        assert "copy_" not in preview["requested"]
        assert preview["ops"]["index"]["origin"] == "official"
        assert preview["ops"]["index"]["file"].endswith("/_ascend/ops/index.py")
    if model == "bw1101":
        assert selected["runtime_quirks"]["amdgcn_use_buffer_ops"] == "0"


def test_registered_sources_reject_incomplete_or_wrong_package(tmp_path):
    root = tmp_path / "tree"
    package = root / "src/flag_gems"
    package.mkdir(parents=True)
    (package / "__init__.py").touch()
    for task, flags in [("train", []), ("infer", ["--case", CASE])]:
        error = cli(
            task,
            "--platform",
            "c550",
            "--flaggems-source-root",
            root,
            "--dry-run",
            *flags,
            success=False,
        )
        assert "FlagGems source mismatch" in error
    config = ROOT / "configs/operators/policies/inference/graphcast_rollout.yaml"
    error = cli(
        "infer",
        "--platform",
        "c550",
        "--flaggems-source-root",
        root,
        "--case",
        CASE,
        "--flaggems-config",
        config,
        "--dry-run",
        success=False,
    )
    assert "FlagGems source mismatch" in error


def test_package_lock_is_portable_and_checks_bytes_and_paths(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "src"))
    import shutil

    from graphcast_operator_config import package_digest, verify_package

    root = tmp_path / "first"
    package = root / "src/flag_gems"
    package.mkdir(parents=True)
    (package / "__init__.py").touch()
    (package / "mm.py").write_text("a")
    expected = package_digest(root)
    other = tmp_path / "relocated"
    shutil.copytree(root, other)
    package = other / "src/flag_gems"
    (package / "__pycache__").mkdir()
    (package / "__pycache__/mm.pyc").touch()
    assert verify_package(other, expected) == expected
    (package / "mm.py").write_text("b")
    with pytest.raises(ValueError, match="mismatch"):
        verify_package(other, expected)
    (package / "mm.py").write_text("a")
    (package / "mm.py").rename(package / "addmm.py")
    with pytest.raises(ValueError, match="mismatch"):
        verify_package(other, expected)
    (package / "addmm.py").unlink()
    (package / "mm.py").symlink_to(root / "src/flag_gems/mm.py")
    with pytest.raises(ValueError, match="linked"):
        verify_package(other, expected)
    with pytest.raises(ValueError, match="source-root"):
        verify_package(None, expected)


@pytest.mark.parametrize("module", ["flag_gems", "flag_gems.ops.mm", "_metax.ops.mm"])
def test_preloaded_modules_must_come_from_selected_package(module, tmp_path, monkeypatch):
    from types import SimpleNamespace

    monkeypatch.syspath_prepend(str(ROOT / "src"))
    from graphcast_operator_config import verify_loaded_modules

    src = tmp_path / "src"
    (src / "flag_gems/runtime/backend/_metax").mkdir(parents=True)
    monkeypatch.setitem(
        sys.modules, module, SimpleNamespace(__file__=str(tmp_path / "other/mm.py"))
    )
    with pytest.raises(ValueError, match="unexpected FlagGems"):
        verify_loaded_modules(src)
    sys.modules[module].__file__ = str(src / "flag_gems/__init__.py")
    verify_loaded_modules(src)
