"""Offline contracts for the shared hardware catalog and platform adapters."""
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def test_inference_imports_without_training_or_device_runtime():
    subprocess.run([sys.executable, "-S", "-c", """
import sys
from inference import launch_inference
from platforms import PLATFORMS
from platform_catalog import CATALOG, ROLLOUT_BACKENDS
assert set(PLATFORMS) == set(CATALOG["platforms"])
assert ROLLOUT_BACKENDS == dict(h100="nvidia", c550="metax", bw1101="hygon",
                                s5000="mthreads", **{"810e": "ptg", "910c": "ascend"})
assert not {"training", "training_profile", "torch", "triton", "flag_gems"} & sys.modules.keys()
"""], cwd=SCRIPTS, check=True)


def test_rollout_report_and_execution_defaults(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    from platforms.rollout import rollout_adapter

    for model in ("h100", "c550", "bw1101", "s5000", "810e", "910c"):
        adapter = rollout_adapter(model)
        assert adapter.report_cuda_device == (model == "h100")
        assert adapter.execution_profile == ("baseline" if model == "h100" else "domestic-v1")
        assert adapter.index_add_execution == ("prevalidated-static" if model == "s5000" else "inline")
        assert adapter.forcing_time_decode == ("cf_lead_units" if model == "810e" else "xarray_default")


def test_training_override_order(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    from training.training_platform import platform_policy

    args = SimpleNamespace(platform="ascend910c", device_type=None, mp=4, dp=1, physical_devices=None)
    monkeypatch.setenv("GRAPHCAST_ASCEND_LAUNCH_BLOCKING", "0")
    values, env = platform_policy(args)
    assert env["ASCEND_LAUNCH_BLOCKING"] == "0"
    assert values["mesh_edge_chunk_size"] == 32768
    args.mp = 1
    args.edge_chunk_size = 512
    values, _ = platform_policy(args)
    assert values["mesh_edge_chunk_size"] == 8192
    assert values["edge_chunk_size"] == 512
    monkeypatch.setenv("GRAPHCAST_ASCEND_LAUNCH_BLOCKING", "invalid")
    with pytest.raises(ValueError, match="LAUNCH_BLOCKING"):
        platform_policy(args)


@pytest.mark.parametrize("task,entry", [("training", "train.sh"), ("inference", "infer.sh")])
def test_platform_edits_invalidate_integration_lock(monkeypatch, tmp_path, task, entry):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    import operator_release

    monkeypatch.setattr(operator_release, "ROOT", tmp_path)
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs/platforms.json").write_text("{}")
    recipes = tmp_path / "configs/operators/policies/standard.json"
    recipes.parent.mkdir(parents=True)
    recipes.write_text("{}")
    pins = tmp_path / "configs/operators/sources.json"
    pins.parent.mkdir(parents=True, exist_ok=True)
    pins.write_text("{}")
    for record in operator_release.RECIPES[task].values():
        for key in {"workload", "policy", "rollout_policy"}.intersection(record):
            path = tmp_path / record[key]
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
    scripts = tmp_path / "scripts"
    folder = scripts / "platforms"
    folder.mkdir(parents=True)
    for name in (entry, "launch_settings.py", "platform_catalog.py", "operator_release.py"):
        (scripts / name).touch()
    adapter = folder / "ptg810e.py"
    adapter.write_text("value = 1")
    before = operator_release.integration_digest(task)
    if task == "inference":
        rollout = tmp_path / operator_release.RECIPES[task]["standard"]["rollout_policy"]
        rollout.write_text('{"steps": 1}')
        assert operator_release.integration_digest(task) != before
        rollout.write_text("")
    recipes.write_text('{"changed": true}')
    assert operator_release.integration_digest(task) != before
    recipes.write_text("{}")
    pins.write_text('{"graphcast": "changed"}')
    assert operator_release.integration_digest(task) != before
    pins.write_text("{}")
    adapter.write_text("value = 2")
    assert operator_release.integration_digest(task) != before


def test_original_package_imports():
    subprocess.run([sys.executable, "-S", "-c", """
from scripts.inference.ppu_devices import MASK
from scripts.inference.rollout_adapters import rollout_adapter
from scripts.training.training_platform import PLATFORMS
assert rollout_adapter("s5000").index_add_execution == "prevalidated-static"
assert PLATFORMS["mthreads"].device == "musa"
assert MASK == PLATFORMS["thead"].visibility
"""], cwd=SCRIPTS.parent, check=True)


@pytest.mark.parametrize("relative", [
    "platforms/ptg810e.py", "inference/rollout_metrics.py", "inference/rollout_output.py",
])
def test_rollout_fingerprint_tracks_execution_source(monkeypatch, relative):
    monkeypatch.syspath_prepend(str(SCRIPTS.parent / "src"))
    from graphcast_compat import inference_coverage

    original = inference_coverage.file_sha256
    before = inference_coverage.source_fingerprint(SCRIPTS.parent)
    adapter = SCRIPTS / relative
    monkeypatch.setattr(inference_coverage, "file_sha256",
                        lambda path: "0" * 64 if path == adapter else original(path))
    assert inference_coverage.source_fingerprint(SCRIPTS.parent) != before


def test_device_defaults_and_explicit_family(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    from training.training_platform import training_platform

    for device, family in [(None, "h100"), ("cuda", "h100"), ("npu", "ascend910c"), ("musa", "mthreads")]:
        assert training_platform(SimpleNamespace(platform=None, device_type=device)) == family
    assert training_platform(SimpleNamespace(platform="hygon", device_type="cuda")) == "hygon"


def test_recipe_manifest_fallback_still_checks_content(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    import operator_release
    from training.training_profile import load_profile

    _, runtime = load_profile("c550-c03e")
    from training_source_catalog import training_manifest
    files = json.loads(training_manifest((SCRIPTS.parent / runtime["accepted_manifest"]).read_bytes(), runtime))
    selected = {"recipe": "c550-c03e"}
    release = {"source": {"manifest_sha256": runtime["accepted_manifest_sha256"],
                          "parent_manifest_sha256": runtime["base_manifest_sha256"]}}
    operator_release.verify_policy_files(tmp_path, release, selected, files)
    with pytest.raises(ValueError, match="operator source differs"):
        operator_release.verify_policy_files(tmp_path, release, selected, {})
    (tmp_path / "retest-source-manifest.json").write_text("{}")
    with pytest.raises(ValueError, match="manifest differs"):
        operator_release.verify_policy_files(tmp_path, release, selected, files)


def test_default_recipe_uses_only_its_own_modes(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    from platform_catalog import CATALOG, training_recipe_for_mode

    assert training_recipe_for_mode("C550", "resume") == "c550-c03e"
    assert training_recipe_for_mode("BW1101", "coverage") == "bw1101-native-dw"
    assert training_recipe_for_mode("PPU-ZW810E", "train") is None
    with pytest.raises(ValueError, match="no default recipe"):
        training_recipe_for_mode("910C", "short8")
    monkeypatch.setitem(CATALOG["models"]["910C"], "train", "910c-v16-hybrid-mm")
    assert training_recipe_for_mode("910C", "short8") == "910c-v16-hybrid-mm"
    monkeypatch.setitem(CATALOG["models"]["910C"], "train", "c550-c03e")
    with pytest.raises(ValueError, match="invalid default"):
        training_recipe_for_mode("910C", "train")


@pytest.mark.parametrize("name,family,model,backend", [
    ("h100", "h100", "H100", "native"),
    ("C550", "metax", "C550", "flaggems"),
    ("bw1101", "hygon", "BW1101", "flaggems"),
    ("810E", "thead", "PPU-ZW810E", "flaggems"),
    ("s5000", "mthreads", "S5000", "flaggems"),
    ("910c", "ascend910c", "910C", "flaggems"),
])
def test_exact_model_and_family_defaults(monkeypatch, name, family, model, backend):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    from platform_catalog import CATALOG, operator_backend, platform_for_backend, resolve_hardware

    assert resolve_hardware(family, name, model) == (family, model)
    assert operator_backend(model) == backend
    assert operator_backend(model, "native") == "native"
    assert operator_backend(model, "flaggems") == "flaggems"
    # Family-only training never silently opts into a domestic model recipe.
    assert operator_backend(resolve_hardware(family)[1]) == "native"
    for alias in CATALOG["platforms"][family]["backend_aliases"]:
        assert platform_for_backend(alias.upper()) == family


@pytest.mark.parametrize("key,value,error", [
    (("models", "C550", "aliases"), ["810E"], "ambiguous hardware model"),
    (("models", "C550", "aliases"), ["hygon"], "ambiguous hardware model"),
    (("models", "C550", "backend"), "unknown", "default backend"),
    (("models", "C550", "rollout_platform"), "h100", "duplicate rollout"),
    (("platforms", "metax", "model"), "BW1101", "fallback model"),
    (("platforms", "metax", "backend_aliases"), ["HIP"], "duplicate runtime"),
    (("default_family", "cuda"), "ascend910c", "invalid default family"),
])
def test_invalid_registration_fails_before_launch(monkeypatch, key, value, error):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    from platforms.common import CATALOG, _hardware_indexes
    from copy import deepcopy

    catalog = deepcopy(CATALOG)
    row = catalog
    for field in key[:-1]:
        row = row[field]
    row[key[-1]] = value
    with pytest.raises(ValueError, match=error):
        _hardware_indexes(catalog)


def test_operator_directories_preserve_flat_paths():
    root = SCRIPTS.parent / "configs/flaggems"
    # Only the names shipped before the move need flat compatibility links.
    legacy_names = {
        "training": (
            "910c_source_mm.json",
            "910c_v16.json",
            "910c_v16_training.yaml",
            "bw1101_mm_full_store.json",
            "bw1101_native_dw.json",
            "c550_c03e.json",
            "graphcast_training.yaml",
            "graphcast_training_full.yaml",
            "s5000_0e8.json",
            "s5000_dual80_ln.json",
            "s5000_dual80_ln_training.yaml",
            "training_platform_operators.json",
        ),
        "inference": (
            "810e_np26_inference.yaml",
            "810e_rollout.yaml",
            "graphcast_inference.yaml",
            "graphcast_rollout.yaml",
        ),
        "sources": (
            "inference_sources.json",
            "training_runtime_v540_corrections.json",
            "training_sources.json",
            "training_worker_sources.json",
        ),
    }
    for group, names in legacy_names.items():
        for name in names:
            legacy = root / name
            assert legacy.is_symlink() and legacy.samefile(root / group / name)


@pytest.mark.parametrize("task,model,config,extra", [
    ("train", "s5000", "s5000_dual80_ln_training.yaml", []),
    ("infer", "810e", "810e_np26_inference.yaml", ["--mode", "rollout", "--steps", "40"]),
])
def test_legacy_operator_path_selects_identical_plan(tmp_path, task, model, config, extra):
    root = SCRIPTS.parent
    base = root / "configs/flaggems"
    group = "training" if task == "train" else "inference"
    command = ["bash", str(SCRIPTS / f"{task}.sh"), "--platform", model, "--dry-run", *extra]
    if task == "infer":
        case = tmp_path / "case.json"
        case.write_text(json.dumps(dict(inputs="x.nc", target_template="y.nc", rollout_forcings="f.nc")))
        command.extend(["--case", str(case)])

    def preview(path):
        return json.loads(subprocess.check_output(
            [*command, "--flaggems-config", str(path)], cwd=tmp_path, text=True,
        ))

    assert preview(base / config) == preview(base / group / config)


def test_training_workloads_get_their_operator_policy_from_the_registry(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    from training import training_profile

    for name, path in training_profile.PROFILES.items():
        assert "operator_runtime" not in json.loads(path.read_text())
        profile, runtime = training_profile.load_profile(name)
        registered = training_profile.RECIPES["training"][name]["policy"]
        assert profile["operator_runtime"] == registered
        assert runtime["operator_config_sha256"]


def test_training_rejects_swapped_workloads(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    from training import training_profile

    monkeypatch.setitem(training_profile.PROFILES, "s5000-matrix90", training_profile.PROFILES["s5000-0e8"])
    with pytest.raises(ValueError, match="different recipe"):
        training_profile.load_profile("s5000-matrix90")
