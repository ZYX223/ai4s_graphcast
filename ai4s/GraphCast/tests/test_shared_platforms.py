"""Offline contracts for the shared hardware catalog and platform adapters."""

import json
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def test_training_needs_only_its_own_operator_policy(tmp_path):
    for directory in ("scripts", "configs", "src"):
        shutil.copytree(
            SCRIPTS.parent / directory,
            tmp_path / directory,
            ignore=shutil.ignore_patterns("__pycache__"),
        )
    command = [sys.executable, "-S", "scripts/training/run_training.py", "--dry-run", "--platform"]
    policies = tmp_path / "configs/operators/policies"
    (policies / "810e.json").rename(policies / "disabled.json")
    native = subprocess.run(
        [*command, "h100"], cwd=tmp_path, text=True, capture_output=True, check=True
    )
    assert json.loads(native.stdout)["requested_backend"] == "native"

    (policies / "disabled.json").rename(policies / "810e.json")
    missing = policies / "training/graphcast_training_full.yaml"
    missing.unlink()
    result = subprocess.run([*command, "810e"], cwd=tmp_path, text=True, capture_output=True)
    assert result.returncode == 2 and missing.name in result.stderr


def test_inference_imports_without_training_or_device_runtime():
    subprocess.run(
        [
            sys.executable,
            "-S",
            "-c",
            """
import sys
from inference import launch_inference
from platforms import PLATFORMS
from platform_catalog import CATALOG, ROLLOUT_BACKENDS
assert set(PLATFORMS) == set(CATALOG["platforms"])
assert ROLLOUT_BACKENDS == dict(h100="nvidia", c550="metax", bw1101="hygon",
                                s5000="mthreads", **{"810e": "ptg", "910c": "ascend"})
assert not {"training", "training_profile", "torch", "triton", "flag_gems",
            "platforms.c550", "platforms.ppu_devices", "platforms.ascend_mul_tuning"} & sys.modules.keys()
""",
        ],
        cwd=SCRIPTS,
        check=True,
    )


def test_platform_modules_import_without_worker_paths_or_device_runtime():
    subprocess.run(
        [
            sys.executable,
            "-S",
            "-c",
            """
import sys
from platforms import ascend910c, bw1101, c550, c550_resume, ptg810e, s5000
from training import training_profile
assert c550.verify_course_inputs is training_profile.verify_course_inputs
assert c550_resume.load_profile is training_profile.load_profile
assert not {"training_profile", "torch", "triton", "flag_gems"} & sys.modules.keys()
""",
        ],
        cwd=SCRIPTS,
        check=True,
    )


def test_810e_clipping_is_scoped_to_the_adapter(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    monkeypatch.syspath_prepend(str(SCRIPTS.parent / "src"))
    import torch
    from platforms import ptg810e

    original = torch.nn.utils.clip_grad_norm_
    with ptg810e.clip_adapter(torch, None, {"actual_coverage": "unverified"}) as adapter:
        assert torch.nn.utils.clip_grad_norm_ is adapter.routing.wrapper
        assert adapter.metadata()["actual_coverage"] == "unverified"
    assert torch.nn.utils.clip_grad_norm_ is original


def test_rollout_report_and_execution_defaults(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    from platforms.rollout import rollout_adapter

    for model in ("h100", "c550", "bw1101", "s5000", "810e", "910c"):
        adapter = rollout_adapter(model)
        assert adapter.report_cuda_device == (model == "h100")
        assert bool(adapter.tf32_reference) == (model == "c550")
        assert adapter.execution_profile == ("baseline" if model == "h100" else "domestic-v1")
        assert adapter.index_add_execution == (
            "prevalidated-static" if model == "s5000" else "inline"
        )
        assert adapter.forcing_time_decode == (
            "cf_lead_units" if model == "810e" else "xarray_default"
        )


def test_c550_tf32_reference_uses_loaded_compiler(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    from platforms.rollout import rollout_adapter

    adapter = rollout_adapter("c550")
    runtime = {
        "versions": {"triton": "3.6.0+metax3.8.1.0"},
        "imported_versions": {"torch": "2.10.0+metax3.8.1.0", "triton": "3.6.0"},
    }
    adapter.verify_tf32_runtime(runtime)
    runtime["imported_versions"]["triton"] = "3.1.0"
    with pytest.raises(ValueError, match="triton 3.6.0, got 3.1.0"):
        adapter.verify_tf32_runtime(runtime)


def test_training_override_order(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    from training.training_platform import platform_policy

    args = SimpleNamespace(
        platform="ascend910c", device_type=None, mp=4, dp=1, physical_devices=None
    )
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


def test_original_package_imports():
    subprocess.run(
        [
            sys.executable,
            "-S",
            "-c",
            """
from scripts.inference.ppu_devices import MASK
from scripts.inference.rollout_adapters import rollout_adapter
from scripts.training.training_platform import PLATFORMS
assert rollout_adapter("s5000").index_add_execution == "prevalidated-static"
assert PLATFORMS["mthreads"].device == "musa"
assert MASK == PLATFORMS["thead"].visibility
""",
        ],
        cwd=SCRIPTS.parent,
        check=True,
    )


@pytest.mark.parametrize(
    "relative,native",
    [
        ("scripts/platforms/ptg810e.py", False),
        ("scripts/platforms/ppu_devices.py", False),
        ("scripts/platforms/ascend_mul_tuning.py", False),
        ("scripts/inference/rollout_metrics.py", True),
        ("scripts/inference/rollout_output.py", True),
        ("src/graphcast_compat/google_small.py", True),
        ("src/graphcast_compat/assets/google_mesh6_vertices.npy", True),
        ("src/graphcast_compat/inference_precision.py", True),
    ],
)
def test_rollout_fingerprint_tracks_execution_source(monkeypatch, relative, native):
    from scripts.inference.rollout_sources import source_fingerprints

    root = SCRIPTS.parent
    before = source_fingerprints(root)
    original = Path.read_bytes
    monkeypatch.setattr(
        Path, "read_bytes", lambda path: b"changed" if path == root / relative else original(path)
    )
    after = source_fingerprints(root)
    assert after["project_sha256"] != before["project_sha256"]
    assert (after["h100_source_sha256"] != before["h100_source_sha256"]) is native


def test_rollout_fingerprint_excludes_training(tmp_path):
    from scripts.inference.rollout_sources import source_fingerprints

    root = SCRIPTS.parent
    for name in ("src", "scripts", "configs"):
        shutil.copytree(root / name, tmp_path / name, ignore=shutil.ignore_patterns("__pycache__"))
    before = source_fingerprints(root)
    for name in ("src/graphcast_compat/training_model.py", "scripts/platforms/c550.py"):
        (tmp_path / name).write_text("training only")
    catalog = tmp_path / "configs/platforms.json"
    settings = json.loads(catalog.read_text())
    settings["models"]["C550"]["train"] = "other-training-recipe"
    settings["recipes"]["training"] = {}
    catalog.write_text(json.dumps(settings))
    policy = tmp_path / settings["operators_policy"]
    operators = json.loads(policy.read_text())
    operators["training"] = {}
    policy.write_text(json.dumps(operators))
    assert source_fingerprints(tmp_path) == before
    operators["inference"]["fusions"] = {}
    policy.write_text(json.dumps(operators))
    changed = source_fingerprints(tmp_path)
    assert changed["h100_source_sha256"] == before["h100_source_sha256"]
    assert changed["project_sha256"] != before["project_sha256"]
    settings["models"]["H100"]["mfu"]["peak_tflops"] = 1
    catalog.write_text(json.dumps(settings))
    assert source_fingerprints(tmp_path)["h100_source_sha256"] != before["h100_source_sha256"]


def test_device_defaults_and_explicit_family(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    from training.training_platform import training_platform

    for device, family in [
        (None, "h100"),
        ("cuda", "h100"),
        ("npu", "ascend910c"),
        ("musa", "mthreads"),
    ]:
        assert training_platform(SimpleNamespace(platform=None, device_type=device)) == family
    assert training_platform(SimpleNamespace(platform="hygon", device_type="cuda")) == "hygon"


def test_default_recipe_uses_only_its_own_modes(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    from platform_catalog import CATALOG, training_recipe_for_mode

    assert training_recipe_for_mode("C550", "resume") == "c550-c03e"
    assert training_recipe_for_mode("BW1101", "train") == "bw1101-native-dw"
    assert training_recipe_for_mode("PPU-ZW810E", "train") is None
    for mode in ("train", "resume", "short8", "coverage"):
        assert training_recipe_for_mode("910C", mode) == "910c-v16-hybrid-mm"
    with pytest.raises(ValueError, match="no default recipe"):
        training_recipe_for_mode("910C", "unknown")
    monkeypatch.setitem(CATALOG["models"]["910C"], "train", "c550-c03e")
    with pytest.raises(ValueError, match="invalid default"):
        training_recipe_for_mode("910C", "train")


@pytest.mark.parametrize(
    "name,family,model,backend",
    [
        ("h100", "h100", "H100", "native"),
        ("C550", "metax", "C550", "flaggems"),
        ("bw1101", "hygon", "BW1101", "flaggems"),
        ("810E", "thead", "PPU-ZW810E", "flaggems"),
        ("s5000", "mthreads", "S5000", "flaggems"),
        ("910c", "ascend910c", "910C", "flaggems"),
    ],
)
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


@pytest.mark.parametrize(
    "key,value,error",
    [
        (("models", "C550", "aliases"), ["810E"], "ambiguous hardware model"),
        (("models", "C550", "aliases"), ["hygon"], "ambiguous hardware model"),
        (("models", "C550", "backend"), "unknown", "default backend"),
        (("models", "C550", "rollout_platform"), "h100", "duplicate rollout"),
        (("platforms", "metax", "model"), "BW1101", "fallback model"),
        (("platforms", "metax", "backend_aliases"), ["HIP"], "duplicate runtime"),
        (("default_family", "cuda"), "ascend910c", "invalid default family"),
    ],
)
def test_invalid_registration_fails_before_launch(monkeypatch, key, value, error):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    from copy import deepcopy

    from platforms.common import CATALOG, _hardware_indexes

    catalog = deepcopy(CATALOG)
    row = catalog
    for field in key[:-1]:
        row = row[field]
    row[key[-1]] = value
    with pytest.raises(ValueError, match=error):
        _hardware_indexes(catalog)


def test_catalog_recipes_split_policy_fields_and_deep_merge_operators(monkeypatch):
    from copy import deepcopy

    monkeypatch.syspath_prepend(str(SCRIPTS))
    import platform_catalog as catalog
    from platforms.common import CATALOG, RECIPES

    assert "operators" not in CATALOG["recipes"]["training"]["standard"]
    assert "operators" not in CATALOG["recipes"]["inference"]["standard"]
    assert "operators_policy" in RECIPES["training"]["standard"]
    assert "operators_policy" in RECIPES["inference"]["standard"]
    for name, recipe in RECIPES["training"].items():
        if name != "standard":
            assert "runtime_policy" in recipe and "policy" not in recipe
    patched = deepcopy(RECIPES["inference"]["standard"])
    patched["platforms"] = {
        "metax": {"operators": {"list": "configs/operators/policies/inference/custom.yaml"}}
    }
    monkeypatch.setitem(RECIPES["inference"], "standard", patched)
    merged = catalog.task_settings("inference", "metax")
    assert merged["operators"]["list"] == "configs/operators/policies/inference/custom.yaml"
    assert (
        merged["operators"]["rollout_tf32_list"]
        == RECIPES["inference"]["standard"]["operators"]["rollout_tf32_list"]
    )
    assert "fusions" in merged["operators"]


def test_training_workloads_get_their_operator_policy_from_the_registry(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    from training import training_profile

    for name, path in training_profile.PROFILES.items():
        workload = json.loads(path.read_text())
        assert not {"common", "operator_runtime", "short8"} & workload.keys()
        assert not {"platform", "device_type"} & workload.get("arguments", {}).keys()
        assert "GEMS_VENDOR" not in workload.get("environment", {})
        profile, runtime = training_profile.load_profile(name)
        model = training_profile.RECIPES["training"][name]["model"]
        family = training_profile.CATALOG["models"][model]["platform"]
        hardware = training_profile.PLATFORMS[family]
        assert profile["arguments"]["platform"] == family
        assert profile["arguments"]["device_type"] == hardware.device
        assert profile["environment"]["GEMS_VENDOR"] == hardware.vendor
        registered = training_profile.RECIPES["training"][name]["runtime_policy"]
        assert profile["operator_runtime"] == registered
        assert (SCRIPTS.parent / runtime["operator_config"]).is_file()


def test_training_rejects_swapped_workloads(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    from training import training_profile

    monkeypatch.setitem(
        training_profile.PROFILES, "s5000-matrix90", training_profile.PROFILES["c550-c03e"]
    )
    with pytest.raises(ValueError, match="different recipe"):
        training_profile.load_profile("s5000-matrix90")


def test_training_rejects_unknown_operator_group(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    from training import training_profile

    profile, runtime = training_profile.load_profile("s5000-matrix90")
    runtime["extra_groups"] = ["forech"]
    with pytest.raises(ValueError, match="forech"):
        training_profile.profile_defaults(profile, runtime)


def test_all_training_policies_conform_to_unified_schema(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    import platform_catalog as catalog

    policies = {
        name: row["operators"]
        for name, row in catalog.CATALOG["models"].items()
        if "operators" in row
    }
    assert len(policies) == len(set(policies.values())) == 5
    for model, path in policies.items():
        raw = json.loads((SCRIPTS.parent / path).read_text())
        assert set(raw) == {"training", "inference"}
        family = catalog.CATALOG["models"][model]["platform"]
        default = catalog.CATALOG["models"][model]["train"]
        assert list(catalog.training_recipes(family)) == (
            [] if default == "standard" else [default]
        )
        assert "recipes" not in raw["training"]
        policy = catalog.model_operators(model, "training")
        assert (SCRIPTS.parent / policy["operator_config"]).is_file()
        assert isinstance(policy["adapters"], list)

    bad = tmp_path / "legacy.json"
    bad.write_text(
        json.dumps(
            {
                "operator_config": "configs/operators/policies/training/graphcast_training_full.yaml",
                "accepted_manifest_sha256": "deadbeef",
            }
        )
    )
    with pytest.raises(ValueError, match="unsupported training policy keys"):
        catalog._training_policy(json.loads(bad.read_text()), "bad")


def test_delivery_matches_calibrated_h100_reference():
    from scripts.inference.rollout_sources import source_fingerprints

    # From contract.h100_source_sha256 in the calibrated H100 reference.
    source = source_fingerprints(SCRIPTS.parent)
    assert (
        source["h100_source_sha256"]
        == "da238308c0103cae4534f2b304d377dc6461fb3e07812d7a6663733cc910ca84"
    )
