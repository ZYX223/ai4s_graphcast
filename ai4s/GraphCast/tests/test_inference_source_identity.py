"""CPU-only checks of the live runtime source receipt collected by inference workers."""

import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from inference import operator_sources as sources  # noqa: E402


def load_function(path, module_name, monkeypatch, name="mul"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"def {name}(*args):\n    pass\n")
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    return getattr(module, name)


@pytest.fixture
def installed(tmp_path, monkeypatch):
    root = tmp_path / "checkout"
    package = root / "src/flag_gems"
    fn = load_function(package / "ops/mul.py", "flag_gems.ops.mul", monkeypatch)
    init = package / "__init__.py"
    init.touch()
    gems = SimpleNamespace(
        __file__=str(init),
        FULL_CONFIG_BY_FUNC={"mul": [("mul.Tensor", fn), ("mul.Scalar", fn)]},
        current_work_registrar=SimpleNamespace(
            config=[("mul.Tensor", fn)], get_all_keys=lambda: ["mul.Tensor"]
        ),
    )
    monkeypatch.setitem(sys.modules, "flag_gems", gems)
    runtime = SimpleNamespace(
        flagos=SimpleNamespace(mode="flaggems", requested_ops=["mul"], variant="custom"),
        profile=SimpleNamespace(name="test"),
        to_metadata=lambda: {
            "flagos_mode": "flaggems",
            "flaggems_ops": ["mul"],
            "flaggems_variant": "custom",
            "backend": "test",
            "versions": {"torch": "fixture"},
        },
    )
    return root, gems, fn, runtime


def test_np26_binds_only_the_generic_forward_for_this_registration(installed, monkeypatch):
    from platforms.ptg810e import np26_registrar

    root, gems, _, _ = installed
    generic = load_function(
        root / "src/flag_gems/ops/native_layer_norm.py", "generic", monkeypatch, "native_layer_norm"
    )
    rows = load_function(
        root / "src/flag_gems/runtime/backend/_thead/ops/layernorm.py",
        "rows",
        monkeypatch,
        "native_layer_norm",
    )
    monkeypatch.setitem(sys.modules, "flag_gems.ops", SimpleNamespace(native_layer_norm=generic))
    table = gems.FULL_CONFIG_BY_FUNC
    table["native_layer_norm"] = [("native_layer_norm", rows)]
    table["layer_norm_backward"] = [("native_layer_norm_backward", object())]

    def register(config, *, full_config_by_func, user_include_ops):
        assert full_config_by_func["mul"] is table["mul"]
        assert full_config_by_func["layer_norm_backward"] is table["layer_norm_backward"]
        return SimpleNamespace(
            config=[row for name in user_include_ops for row in full_config_by_func[name]]
        )

    gems.registrar = register
    gems.current_work_registrar = np26_registrar(
        (), full_config_by_func=table, user_include_ops=["native_layer_norm", "mul"]
    )
    assert table["native_layer_norm"] == [("native_layer_norm", rows)]
    receipt = sources.registered_sources(gems, ["native_layer_norm", "mul"])
    assert (
        receipt["native_layer_norm"]["registered"][0]["path"]
        == "src/flag_gems/ops/native_layer_norm.py"
    )
    assert receipt["mul"]["registered"][0]["path"] == "src/flag_gems/ops/mul.py"


def test_910c_rollout_binds_grouped_schedule_only_for_inference(installed, monkeypatch):
    from platforms.rollout import rollout_registrar

    _, gems, _, _ = installed
    table = gems.FULL_CONFIG_BY_FUNC
    default, grouped = object(), object()
    table["addmm"] = [("addmm", default)]
    monkeypatch.setitem(
        sys.modules,
        "flag_gems.runtime.backend._ascend.ops.addmm",
        SimpleNamespace(addmm_grouped=grouped),
    )
    gems.registrar = lambda config, *, full_config_by_func: full_config_by_func
    register = rollout_registrar(SimpleNamespace(platform="910c", np26_compat=False))
    bound = register((), full_config_by_func=table)
    assert bound["addmm"] == [("addmm", grouped)]
    assert bound["mul"] is table["mul"]
    assert table["addmm"] == [("addmm", default)]


def test_rollout_registration_selection():
    from platforms.ptg810e import np26_registrar
    from platforms.rollout import rollout_registrar

    assert rollout_registrar(SimpleNamespace(platform="s5000", np26_compat=False)) is None
    assert rollout_registrar(SimpleNamespace(np26_compat=True)) is np26_registrar


def test_receipt_uses_filtered_registrar(installed):
    root, gems, fn, runtime = installed
    row = sources.runtime_sources(runtime)["mul"]
    assert [entry["schema"] for entry in row["registered"]] == ["mul.Tensor"]
    assert row["registration_evidence"] == "registrar_config"
    assert row["registered"][0]["path"] == "src/flag_gems/ops/mul.py"


def test_receipt_records_portable_identity_actual_version_and_config(
    installed, tmp_path, monkeypatch
):
    root, gems, fn, runtime = installed
    config = tmp_path / "ops.yaml"
    config.write_text("ops: [mul]\n")
    monkeypatch.setenv("GRAPHCAST_FLAGGEMS_CONFIG", str(config))
    monkeypatch.setenv("GRAPHCAST_FLAGGEMS_SOURCE_ROOT", str(root))
    result = sources.inference_source_receipt(runtime, profile="chip")
    saved = json.loads(json.dumps(result))
    assert saved["registration_source_profile"] == "chip"
    assert saved["registered_operator_sources"]["mul"]["registered"][0]["sha256"]
    assert saved["flaggems_ops_config_sha256"] == hashlib.sha256(config.read_bytes()).hexdigest()
    assert saved["versions"]["torch"] == "fixture"
    assert len(saved["operator_identity"]) == 64
    assert "graphcast_git_commit" in saved
    assert (
        saved["operator_identity"]
        != sources.inference_source_receipt(runtime, fused_residual=True)["operator_identity"]
    )


def test_package_and_commit_bind_identity_even_when_registered_files_match(installed, monkeypatch):
    *_, runtime = installed
    release = {"selection_sha256": "a" * 64, "commit": "b" * 40, "package_sha256": "c" * 64}

    def receipt(**changes):
        monkeypatch.setenv("GRAPHCAST_OPERATOR_IDENTITY", json.dumps({**release, **changes}))
        return sources.inference_source_receipt(runtime)

    result = receipt()
    assert result["operator_release"] == release
    for name, value in release.items():
        changed = receipt(**{name: "d" * len(value)})
        assert changed["registered_operator_sources"] == result["registered_operator_sources"]
        assert changed["operator_identity"] != result["operator_identity"]
    runtime.flagos.mode = "off"
    assert "operator_release" not in receipt()


def test_failed_custom_registration_cannot_reuse_a_previous_registrar(installed):
    root, gems, fn, runtime = installed
    runtime.flagos.status = "failed"
    row = sources.runtime_sources(runtime)["mul"]
    assert row["registered"] == []
    assert row["registration_evidence"] == "failed"


def test_explicit_list_records_effective_selection_not_an_ignored_config(
    installed, tmp_path, monkeypatch
):
    root, gems, fn, runtime = installed
    config = tmp_path / "ignored.yaml"
    config.write_text("ops: [other]\n")
    monkeypatch.setenv("GRAPHCAST_FLAGGEMS_OPS", "mul")
    monkeypatch.setenv("GRAPHCAST_FLAGGEMS_CONFIG", str(config))
    saved = sources.inference_source_receipt(runtime)
    assert saved["operator_selection"] == "explicit_operators"
    assert saved["flaggems_ops_config_sha256"] is None


def test_910c_feedback_records_ascend_mul_tuning_when_present(installed, monkeypatch):
    _, _, _, runtime = installed
    tuning = {"sections": {"mul_flat": {"sha256": "f" * 64}}}
    provider = SimpleNamespace(verify_ascend_mul=lambda gems: tuning.copy())
    monkeypatch.setitem(sys.modules, "platforms.ascend_mul_tuning", provider)
    receipt = sources.inference_source_receipt(runtime, profile="910C", feedback=True)
    assert receipt["ascend_mul_tuning"] == tuning
    tuning["sections"] = {"mul_flat": {"sha256": "a" * 64}}
    changed = sources.inference_source_receipt(runtime, profile="910C", feedback=True)
    assert receipt["operator_identity"] != changed["operator_identity"]
    assert "ascend_mul_tuning" not in sources.inference_source_receipt(runtime)


def test_rollout_fusion_implementation_participates_in_source_identity(installed):
    root, gems, fn, runtime = installed
    original = sources.inference_source_receipt(runtime)
    fused = sources.inference_source_receipt(runtime, fusions={"addmm_silu": fn})
    row = fused["rollout_fusion_sources"]["addmm_silu"]
    assert row["path"] == "src/flag_gems/ops/mul.py" and len(row["sha256"]) == 64
    assert fused["operator_identity"] != original["operator_identity"]
    assert fused["registered_operator_sources"] == original["registered_operator_sources"]


def test_residual_receipt_records_bound_operator_even_if_export_changes(installed):
    root, gems, fn, runtime = installed
    gems.post_layer_norm_residual = lambda *args: None
    metadata = sources.inference_source_receipt(
        runtime, fused_residual=True, fusions={"post_layer_norm_residual": fn}
    )
    row = metadata["rollout_fusion_sources"]["post_layer_norm_residual"]
    assert row["path"] == "src/flag_gems/ops/mul.py"
