"""The opt-in training integration must not change the frozen Native recipe."""
import importlib.util
import hashlib
import json
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
ENTRY = ROOT / "scripts/validation/run_flaggems_training.py"


def entry():
    spec = importlib.util.spec_from_file_location("training_integration_entry", ENTRY)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def arguments(module, tmp_path, platform="h100", backend="native", extra=()):
    return module.parser().parse_args([
        "--platform", platform, "--backend", backend, "--gpu", "0",
        "--corpus", "/data/corpus.json", "--stats", "/data/stats",
        "--weights", "/data/weights.pt", "--output-dir", str(tmp_path / "run"),
        "--flaggems-source", "/runtime/FlagGems", *extra,
    ])


def test_profile_uses_flaggems_function_names_for_31_logical_interfaces():
    profile = yaml.safe_load((ROOT / "configs/flaggems/graphcast_training_full.yaml").read_text())
    assert profile["version"] == 2 and profile["scope"] == "training"
    assert len(profile["ops"]) == len(set(profile["ops"])) == 36
    assert {"index_add", "index_add_", "mm", "layer_norm_backward", "silu_backward", "index_select"} <= set(profile["ops"])
    aliases = {"fill_scalar_": "fill_", "fill_tensor_": "fill_", "pow_tensor_scalar": "pow",
               "pow_tensor_tensor": "pow", "pow_scalar": "pow", "true_divide": "div",
               "div_mode": "div", "true_divide_": "div_", "div_mode_": "div_",
               "layer_norm_backward": "native_layer_norm_backward"}
    assert len({aliases.get(op, op) for op in profile["ops"]}) == 31
    assert "_local_scalar_dense" not in profile["ops"]
    assert "platform_ops" not in profile and "default_ops" not in profile


@pytest.mark.parametrize("platform", ["h100", "ascend910c", "hygon", "metax", "mthreads", "thead"])
def test_same_recipe_six_platforms_and_no_stale_routing(tmp_path, platform):
    m = entry()
    plan, env = m.build_plan(arguments(m, tmp_path, platform), {
        "GRAPHCAST_FLAGGEMS_OPS": "bad_op", "GRAPHCAST_FLAGOS_MODE": "flaggems",
        "GEMS_VENDOR": "wrong", "CUDA_VISIBLE_DEVICES": "7", "OMP_NUM_THREADS": "91",
    })
    contract = plan["contract"]
    assert contract["mp"] == contract["dp"] == contract["micro_batch_size_per_rank"] == 1
    assert contract["global_batch_size"] == 2
    assert contract["stop_at_update"] == 3
    assert contract["requested_precision"] == "tf32_hf32"
    assert env["GRAPHCAST_FLAGOS_MODE"] == "off" and env["FLAGOS_REPLACE"] == "0"
    assert env["GRAPHCAST_FLAGGEMS_OPS"] == "" and "GEMS_VENDOR" not in env
    assert env["OMP_NUM_THREADS"] == "8"
    assert len(plan["frozen_source_sha256"]) == 137
    engine = contract["engine_argv"]
    for flag, value in {"--rollout-checkpoint-implementation": "reentrant", "--edge-gather-group-size": "4", "--resident-training-inputs": "enabled", "--warmup-updates": "6", "--training-updates": "10", "--updates": "22"}.items():
        assert engine[engine.index(flag) + 1] == value


def test_flaggems_is_explicit_and_observation_not_performance(tmp_path):
    m = entry()
    plan, env = m.build_plan(arguments(m, tmp_path, backend="flaggems", extra=("--observe", "--profile")), {})
    assert env["GRAPHCAST_FLAGGEMS_SOURCE_ROOT"] == "/runtime/FlagGems"
    assert env["GRAPHCAST_FLAGOS_MODE"] == "flaggems"
    assert env["FLAGGEMS_CACHE_DIR"].startswith(str(tmp_path / "run"))
    assert env["TRITON_CACHE_DIR"].startswith(str(tmp_path / "run"))
    assert plan["performance_eligible"] is False
    assert any(v.endswith("trace_training_release.py") for v in plan["command"])
    assert "scripts/validation/trace_training_release.py" in plan["integration_source_sha256"]
    assert "--profile-active" in plan["command"]
    assert plan["flaggems_runtime"]["tag"] == "v5.4.0"
    assert plan["flaggems_runtime"]["commit"] == "6ed2f39071ef85db26b7e64f0652a162f434959c"
    assert plan["flaggems_runtime"]["overlays"] == []
    assert plan["layernorm_routing"]["official_source_unchanged"] is True
    assert "--layernorm-report" in plan["command"]


def test_invalid_configuration_fails_before_launch(tmp_path):
    m = entry()
    for extra, message in [(("--gpu", "0,1"), "one"), (("--max-updates", "39"), "38"), (("--observe",), "FlagGems")]:
        with pytest.raises(ValueError, match=message):
            m.build_plan(arguments(m, tmp_path, extra=extra), {})


def test_host_device_run_is_rejected(monkeypatch):
    m = entry()
    monkeypatch.setattr(Path, 'exists', lambda self: False)
    with pytest.raises(ValueError, match='container'):
        m.require_container()


def test_smoke_is_never_formal_performance(tmp_path):
    m = entry()
    plan, _ = m.build_plan(arguments(m, tmp_path), {})
    assert plan['performance_eligible'] is False
    full, _ = m.build_plan(arguments(m, tmp_path, extra=('--max-updates', '38')), {})
    assert full['timing_candidate'] is True
    assert full['performance_eligible'] is False  # paired diagnostic is still required


def test_ascend_copy_is_explicit_router_not_fake_registration(tmp_path):
    m = entry()
    plan, env = m.build_plan(arguments(m, tmp_path, "ascend910c", "flaggems", ("--observe",)), {})
    assert "copy_" not in env["GRAPHCAST_FLAGGEMS_OPS"].split(",")
    assert env["GRAPHCAST_TRAINING_NATIVE_COPY_IO"] == "1"
    assert plan["copy_routing"]["same_device"] == "flaggems_direct_via_dispatch_mode"
    assert plan["copy_routing"]["cross_device_counts_as_flaggems"] is False
    assert any(v.endswith("run_training_with_native_io.py") for v in plan["command"])
    assert any(v.endswith("trace_training_release.py") for v in plan["command"])
    assert len(plan["frozen_source_sha256"]) == 137


def test_native_does_not_enable_copy_router(tmp_path):
    m = entry()
    plan, env = m.build_plan(arguments(m, tmp_path, "ascend910c"), {})
    assert "GRAPHCAST_TRAINING_NATIVE_COPY_IO" not in env
    assert not any(v.endswith("run_training_with_native_io.py") for v in plan["command"])
    assert plan["layernorm_routing"] is None


@pytest.mark.parametrize("platform", ["h100", "ascend910c", "hygon", "metax", "mthreads", "thead"])
def test_layernorm_shape_adapter_is_scoped_to_all_flaggems_platforms(tmp_path, platform):
    m = entry()
    plan, _ = m.build_plan(arguments(m, tmp_path, platform, "flaggems"), {})
    assert plan["command"].count("--layernorm-report") == 1
    assert ("--copy-report" in plan["command"]) == (platform == "ascend910c")
    assert len(plan["frozen_source_sha256"]) == 137
    assert "src/graphcast_compat/training_layernorm_routing.py" in plan["integration_source_sha256"]


def test_pinned_runtime_rejects_operator_edits_and_extra_overlays(tmp_path, monkeypatch):
    m = entry()
    source = tmp_path / "official"
    package = source / "src/flag_gems"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("# official fixture\n")
    (source / "pyproject.toml").write_text("# build fixture\n")
    (source / "setup.py").write_text("# build fixture\n")
    hashes = m.runtime_hashes(source)
    lock = dict(tag="v5.4.0", runtime_files=len(hashes), runtime_manifest_sha256=
                hashlib.sha256(json.dumps(hashes, sort_keys=True, separators=(",", ":")).encode()).hexdigest())
    pin = tmp_path / "trusted-official.json"
    pin.write_text(json.dumps(lock))
    monkeypatch.setattr(m, "RUNTIME_LOCK", pin)
    assert m.verify_runtime(source, lock) == hashes
    # Standard SCM-generated metadata is not an operator overlay.
    (package / "_version.py").write_text("version = '5.4.0'\n")
    assert m.verify_runtime(source, lock) == hashes
    (package / "__init__.py").write_text("# modified operator routing\n")
    with pytest.raises(ValueError, match="unmodified official"):
        m.verify_runtime(source, lock)
    (package / "__init__.py").write_text("# official fixture\n")
    (package / "matmul_precision.py").write_text("# extra overlay\n")
    with pytest.raises(ValueError, match="overlays"):
        m.verify_runtime(source, lock)
