"""Public CPU-only release, relocation and version comparison contracts."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]


def cli(task, *args, success=True):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("GRAPHCAST_", "FLAGOS_"))}
    env["PYTHON_BIN"] = sys.executable
    result = subprocess.run(["bash", str(ROOT / f"scripts/{task}.sh"), *map(str, args)],
                            env=env, capture_output=True, text=True)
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


def test_lock_portable_new_source_has_new_identity_and_old_lock_still_works(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    source(a)
    shutil.copytree(a, b)
    lock = tmp_path / "v1.json"
    args = ("--platform", "hygon", "--backend", "flaggems")
    cli("train", *args, "--flaggems-source-root", a, "--write-operator-lock", lock)
    assert "already exists" in cli("train", *args, "--flaggems-source-root", a, "--write-operator-lock", lock, success=False)
    plan = cli("train", *args, "--flaggems-source-root", b, "--operator-lock", lock, "--dry-run")
    assert plan["operator_release"]["verified_source_files"] == 2
    (b / "src/flag_gems/mm.py").write_text("def mm(): return 2\n")
    assert "mm.py" in cli("train", *args, "--flaggems-source-root", b, "--operator-lock", lock, "--dry-run", success=False)
    new = tmp_path / "v2.json"
    cli("train", *args, "--flaggems-source-root", b, "--write-operator-lock", new)
    assert json.loads(new.read_text())["files"] != json.loads(lock.read_text())["files"]
    assert cli("train", *args, "--flaggems-source-root", a, "--operator-lock", lock, "--dry-run")["operator_release"]["lock_sha256"] == hashlib.sha256(lock.read_bytes()).hexdigest()
    assert "selection" in cli("train", *args, "--flaggems-ops", "mm", "--flaggems-source-root", a, "--operator-lock", lock, "--dry-run", success=False)


def test_train_infer_assets_are_separate_and_locks_cannot_cross_tasks(tmp_path):
    a, b = tmp_path / "train", tmp_path / "infer"
    source(a)
    source(b)
    settings = tmp_path / "machine.json"
    settings.write_text(json.dumps(dict(platform="hygon", training_flaggems_source_root="train",
                                        inference_flaggems_source_root="infer")))
    common = ("--settings", settings, "--backend", "flaggems")
    lock = tmp_path / "train-lock.json"
    cli("train", *common, "--write-operator-lock", lock)
    settings.write_text(json.dumps(dict(platform="hygon", training_flaggems_source_root="train",
                                        inference_flaggems_source_root="infer", training_operator_lock=lock.name)))
    assert cli("train", *common, "--dry-run")["operator_release"]["verified_source_files"] == 2
    plan = cli("infer", *common, "--smoke", "--dry-run")
    assert plan["environment"]["GRAPHCAST_FLAGGEMS_SOURCE_ROOT"] == str(b)
    assert "selection" in cli("infer", *common, "--smoke", "--operator-lock", lock, "--dry-run", success=False)
    infer_lock = tmp_path / "infer-lock.json"
    cli("infer", *common, "--smoke", "--write-operator-lock", infer_lock)
    (b / "src/flag_gems/new.yaml").write_text("changed")
    assert "new.yaml" in cli("infer", *common, "--smoke", "--operator-lock", infer_lock, "--dry-run", success=False)


def test_builtin_release_reports_immutable_git_and_snapshot_sources():
    s = cli("train", "--platform", "s5000", "--dry-run")["operator_release"]
    assert s["source"]["kind"] == "pinned_git"
    assert s["source"]["repositories"][-1]["commit"] == "feb68270d7caf8c42254c7820ef5631c0325c0c1"
    assert s["source"]["manifest_sha256"] == "bb24fc9577907334736642bae4c255b150b6f1afb1100031eb0a316baf1c0f1b"
    assert s["public_sources"]["commit"] == "f10fcd867b526c791047718b3b8bdb63ddbe853d"
    previous = cli("train", "--platform", "s5000", "--recipe", "s5000-0e8", "--dry-run")["operator_release"]
    assert previous["source"]["manifest_sha256"].startswith("cfd0db6b")
    p = cli("train", "--platform", "810e", "--dry-run")["operator_release"]
    assert p["source"]["manifest_sha256"].startswith("a314a288")
    old = cli("train", "--platform", "bw1101", "--recipe", "bw1101-mm-full-store", "--dry-run")
    new = cli("train", "--platform", "bw1101", "--dry-run")
    assert old["operator_release"]["selection_sha256"] != new["operator_release"]["selection_sha256"]
    assert old["operator_release"]["source"]["manifest_sha256"] == new["operator_release"]["source"]["manifest_sha256"]


def test_replay_rejects_changed_graphcast_routing(tmp_path):
    from unittest.mock import patch
    from types import SimpleNamespace
    sys.path.insert(0, str(ROOT / "scripts"))
    import operator_release as release
    r = tmp_path / "a"
    source(r)
    p = {"requested_backend": "flaggems", "mode": "train", "environment": {"GRAPHCAST_FLAGGEMS_SOURCE_ROOT":str(r)}}
    selected = dict(model="C550", platform="metax", recipe=None, requested_operators=["mm"])
    lock = tmp_path / "op.json"
    args = SimpleNamespace(machine={}, operator_lock=None, write_operator_lock=lock, dry_run=True)
    with patch.object(release, "integration_digest", return_value="a"*64):
        release.bind_release("training", args, p, selected)
    args.write_operator_lock, args.operator_lock = None, lock
    with patch.object(release, "integration_digest", return_value="b"*64), pytest.raises(ValueError, match="GraphCast"):
        release.bind_release("training", args, p, selected)


def test_worker_rejects_wrong_or_changed_module(tmp_path):
    from types import SimpleNamespace
    sys.path.insert(0, str(ROOT / "scripts"))
    import operator_release as release
    root = tmp_path / "source"
    source(root)
    files = release.source_files(root)
    path = root / "src/flag_gems/mm.py"
    lock = tmp_path / "run.json"
    lock.write_text(json.dumps(dict(files=files)))
    env = dict(GRAPHCAST_FLAGGEMS_SOURCE_ROOT=str(root), GRAPHCAST_OPERATOR_LOCK_FILE=str(lock),
               GRAPHCAST_OPERATOR_LOCK_SHA256=hashlib.sha256(lock.read_bytes()).hexdigest())
    modules = {"flag_gems": SimpleNamespace(__file__=root / "src/flag_gems/__init__.py"),
               "flag_gems.mm": SimpleNamespace(__file__=path)}
    assert release.verify_loaded_modules(env, modules)["src/flag_gems/mm.py"] == files["src/flag_gems/mm.py"]
    modules["flag_gems.mm"].__file__ = tmp_path / "foreign.py"
    with pytest.raises(ValueError, match="foreign"):
        release.verify_loaded_modules(env, modules)
    modules["flag_gems.mm"].__file__ = path
    path.write_text("changed\n")
    with pytest.raises(ValueError, match="mm.py"):
        release.verify_loaded_modules(env, modules)


@pytest.mark.parametrize("task", ["training", "inference"])
def test_shipped_references_cover_six_models_and_bind_complete_trees(task, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import operator_release as release

    directory = ROOT / "configs/flaggems/locks" / task
    records = [json.loads(path.read_bytes()) for path in directory.glob("*.json")]
    assert len(records) == (10 if task == "training" else 6)
    assert {r["model"] for r in records} == {"H100", "C550", "BW1101", "PPU-ZW810E", "910C", "S5000"}
    integration = release.integration_digest(task)
    for record in records:
        assert record["schema"] == release.REFERENCE_FORMAT
        assert record["task"] == task and record["integration_sha256"] == integration
        assert record["selections"]
        if task == "inference":
            assert set(record["selections"]) == {
                "smoke/runtime_default", "forecast/runtime_default", "rollout/fp32", "rollout/tf32"}
        files = record["files"]
        if record["model"] == "H100":
            assert not files and record["scope"] == "native_selection_only"
            continue
        assert record["source_tree_sha256"] == release.fingerprint(files)
        assert "src/flag_gems/__init__.py" in files
        assert all(not Path(p).is_absolute() and ".." not in Path(p).parts for p in files)


def test_reference_relocation_and_unrelated_file_drift(tmp_path, monkeypatch):
    from types import SimpleNamespace
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import operator_release as release

    tree = tmp_path / "original"
    source(tree)
    files = release.source_files(tree)
    tree = tree.rename(tmp_path / "relocated tree")
    args = SimpleNamespace(machine={}, operator_lock=None, write_operator_lock=None, dry_run=True)
    selected = dict(model="C550", platform="metax", recipe="fixture", operator_policy="fixture",
                    requested_operators=["mm"])
    plan = dict(mode="train", requested_backend="flaggems", requested_precision="tf32_hf32",
                environment={"GRAPHCAST_FLAGGEMS_SOURCE_ROOT": str(tree)})
    monkeypatch.setattr(release, "ROOT", tmp_path)
    monkeypatch.setattr(release, "integration_digest", lambda task: "a" * 64)
    path = release.reference_path("training", selected)
    path.parent.mkdir(parents=True)
    pins_path = tmp_path / "configs/operators/sources.json"
    pins_path.parent.mkdir(parents=True)
    pins_path.write_text(json.dumps({"flaggems": {path.relative_to(tmp_path).as_posix(): "1" * 40},
        "repositories": {"official": "official", "fork": "fork"},
        "source_layers": {"1" * 40: {"base": "2" * 40, "overrides": {}}}}))
    key = release.release_selection("training", plan, selected)["selection_sha256"]
    record = dict(schema=release.REFERENCE_FORMAT, task="training", model="C550", policy="fixture",
                  scope="portable_source", integration_sha256=release.integration_digest("training"),
                  selections={"train/tf32_hf32": key}, files=files, source_tree_sha256=release.fingerprint(files))
    path.write_text(json.dumps(record))
    release.bind_release("training", args, plan, selected)
    assert plan["operator_release"]["reference_status"] == "verified"
    assert plan["environment"]["GRAPHCAST_OPERATOR_LOCK_FILE"] == str(path.resolve())
    (tree / "src/flag_gems/helper.py").touch()
    with pytest.raises(ValueError, match="helper.py"):
        release.bind_release("training", args, plan, selected)
    record["selections"].clear()
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="selection differs"):
        release.bind_release("training", args, plan, selected)


def test_train_entry_through_symlink_matches_real_checkout(tmp_path):
    alias = tmp_path / "linked checkout"
    alias.symlink_to(ROOT, target_is_directory=True)
    args = ["--platform", "c550", "--dry-run"]
    expected = cli("train", *args)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("GRAPHCAST_", "FLAGOS_"))}
    env["PYTHON_BIN"] = sys.executable
    actual = json.loads(subprocess.check_output(["bash", alias / "scripts/train.sh", *args], env=env))
    assert actual["launch_command"] == expected["launch_command"]
    assert actual["operator_release"] == expected["operator_release"]


@pytest.mark.parametrize("model,recipe,count", [
    ("c550", None, 36), ("bw1101", None, 36), ("bw1101", "bw1101-mm-full-store", 36),
    ("810e", None, 36), ("910c", None, 35), ("910c", "910c-v16-hybrid-mm", 39),
    ("s5000", None, 52), ("s5000", "s5000-dual80-ln", 52), ("s5000", "s5000-0e8", 36),
])
def test_training_preview_binds_each_requested_function(model, recipe, count):
    args = ["--recipe", recipe] if recipe else []
    plan = cli("train", "--platform", model, *args, "--dry-run")
    selected = plan["platform_selection"]
    preview = selected["operators"]
    sources = json.loads((ROOT / preview["sources"]).read_text())["repositories"]
    files = json.loads((ROOT / preview["lock"]).read_text())["files"]
    ops = preview["ops"]
    assert len(ops) == count and set(ops) == set(selected["requested_operators"])
    public = plan["operator_release"]["public_sources"]
    layers = {path: layer for layer in public["overrides"] for path in layer["files"]}
    for entry in ops.values():
        path = entry["file"]
        layer = layers.get(path, public["base"])
        assert (entry["repository"], entry["commit"]) == (layer["repository"], layer["commit"])
        assert sources[entry["origin"]] == entry["repository"]
        assert entry["sha256"] == files[path]
    assert selected["actual_coverage"] == "unverified"
    if model == "c550":
        backward = ops["layer_norm_backward"]
        assert backward["origin"] == "fork"
        assert backward["upstream_function"]["origin"] == "official"
        assert backward["upstream_function"]["symbol"] == "layer_norm_backward"
    if model == "bw1101":
        routes = ops["mm"].get("native_routes", [])
        assert bool(routes) == (recipe is None)
        if routes:
            assert set(routes[0]["shapes_mkn"]) == {"512x327660x1536", "512x131072x1536"}
            assert routes[0]["source"]["file"].endswith("/bundle/native_dw.py")
        assert "native_routes" not in ops["addmm"]
    if model == "910c":
        assert "copy_" in preview["scoped_ops"]["copy"]["ops"]
        assert "copy_" not in ops
        if recipe:
            assert len(ops["mm"]["native_routes"][0]["shapes_mkn"]) == 2
            assert len(ops["addmm"]["native_routes"][0]["shapes_mkn"]) == 3
            stack = preview["scoped_ops"]["project"]["ops"]["aten.stack.default"]
            assert set(stack) == {"cat", "copy_"}
        else:
            assert "native_routes" not in ops["mm"]
    if model == "s5000":
        if recipe == "s5000-0e8":
            assert "native_routes" not in ops["mm"]
        elif recipe == "s5000-dual80-ln":
            assert ops["mm"]["native_routes"][0]["signatures"]
        else:
            routes = ops["mm"]["native_routes"]
            assert {s for route in routes for s in route["shapes_mkn"]} == {
                "512x327660x1536", "512x131072x1536", "327660x512x1536", "131072x512x1536"}
            assert ops["index_add_"]["native_routes"][0]["target"] == "aten.index_add.out"
            assert "native_routes" not in ops["index_add"]
    if model == "810e":
        scoped = preview["scoped_ops"]["ptg_clip"]["ops"]
        assert set(selected["scoped_operators"]["ptg_clip"]) <= set(scoped)
        assert set(scoped["aten._foreach_mul_.Tensor"]) == {"mul", "copy_"}
        assert set(scoped["aten.clamp.default"]) == {"clamp", "where_self", "isnan"}
        assert scoped["aten.eq.Scalar"]["eq_scalar"]["file"].endswith("/eq.py")


def test_unreviewed_training_pin_or_missing_source_is_rejected():
    sys.path.insert(0, str(ROOT / "scripts"))
    from training.operator_bindings import training_bindings
    ref = "c550-c03e"
    args = dict(root=ROOT, reference=ref, pins={}, selection={"model": "C550", "requested_operators": ["mm"]},
                runtime={}, mode="train", source=lambda path: None)
    with pytest.raises(ValueError, match="require review"):
        training_bindings(public={"commit": "0" * 40}, **args)
    pins = json.loads((ROOT / "configs/operators/sources.json").read_text())
    with pytest.raises(ValueError, match="outside the source lock"):
        training_bindings(public={"commit": pins["flaggems"][f"configs/flaggems/locks/training/{ref}.json"]}, **args)
