"""CPU-only checks of the source receipt collected by the real inference workers."""
import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from inference import operator_sources as sources


def load_function(path, module_name, monkeypatch):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("def mul(a, b):\n    return a * b\n")
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    return module.mul


@pytest.fixture
def installed(tmp_path, monkeypatch):
    root = tmp_path / "checkout"
    package = root / "src/flag_gems"
    fn = load_function(package / "ops/mul.py", "flag_gems.ops.mul", monkeypatch)
    init = package / "__init__.py"
    init.touch()
    gems = SimpleNamespace(__file__=str(init), FULL_CONFIG_BY_FUNC={"mul": [("mul.Tensor", fn),
                           ("mul.Scalar", fn)]}, current_work_registrar=SimpleNamespace(
                               config=[("mul.Tensor", fn)], get_all_keys=lambda: ["mul.Tensor"]))
    monkeypatch.setitem(sys.modules, "flag_gems", gems)
    relative = "src/flag_gems/ops/mul.py"
    reference = {"kind": "official", "repository": "https://example.org/gems", "commit": "d"*40,
                 "files": {relative: hashlib.sha256((package / "ops/mul.py").read_bytes()).hexdigest()}}
    monkeypatch.setattr(sources, "catalog", lambda: {
        "references": {"fixture": reference}, "rollout_bindings": {"chip": {"mul": ["fixture", relative]}},
        "unresolved": {}})
    runtime = SimpleNamespace(flagos=SimpleNamespace(mode="flaggems", requested_ops=["mul"], variant="custom"),
                              profile=SimpleNamespace(name="test"), to_metadata=lambda: {
                                  "flagos_mode": "flaggems", "flaggems_ops": ["mul"], "flaggems_variant": "custom",
                                  "backend": "test", "versions": {"torch": "fixture"}})
    return root, gems, fn, runtime


def test_receipt_uses_filtered_registrar_and_detects_wrong_registered_implementation(installed, monkeypatch):
    root, gems, fn, runtime = installed
    row = sources.runtime_sources(runtime, "chip")["mul"]
    assert [entry["schema"] for entry in row["registered"]] == ["mul.Tensor"]
    assert row["registration_evidence"] == "registrar_config"
    other = load_function(root / "shadow/ops/mul.py", "external.mul", monkeypatch)
    gems.current_work_registrar.config = [("mul.Tensor", other)]
    with pytest.raises(ValueError, match="registered source differs"):
        sources.runtime_sources(runtime, "chip")


def test_locked_runtime_checks_package_and_callable_origins(installed, monkeypatch, tmp_path):
    root, gems, fn, runtime = installed
    monkeypatch.setenv("GRAPHCAST_OPERATOR_LOCK_SHA256", "e"*64)
    monkeypatch.setenv("GRAPHCAST_FLAGGEMS_SOURCE_ROOT", str(root))
    sources.runtime_sources(runtime)
    other = load_function(tmp_path / "shadow/flag_gems/ops/mul.py", "shadow.mul", monkeypatch)
    gems.current_work_registrar.config = [("mul.Tensor", other)]
    with pytest.raises(ValueError, match="outside the locked"):
        sources.runtime_sources(runtime)
    gems.__file__ = str(tmp_path / "shadow/flag_gems/__init__.py")
    with pytest.raises(ValueError, match="package origin"):
        sources.runtime_sources(runtime)


def test_availability_includes_distinct_helper_and_equivalent_snapshot_files(monkeypatch):
    path = "src/flag_gems/ops/mul.py"
    helper = "src/flag_gems/ops/shared.py"
    sources_catalog = {
        "references": {
            "saved": {"kind":"run_snapshot", "snapshot":"saved/rows", "files":{path:"a"*64, helper:"b"*64}},
            "upstream": {"kind":"official", "commit":"c"*40, "repository":"https://example.org/gems",
                         "files":{path:"a"*64}}},
        "rollout_bindings":{"chip":{"mul":["saved",path], "mul_":["saved",path]}},
        "implementation_files":{"chip":{"mul":[["saved",helper]]}}, "unresolved":{}}
    monkeypatch.setattr(sources, "catalog", lambda: sources_catalog)
    with pytest.raises(ValueError, match="missing pinned inference source for custom"):
        sources.expected_sources(["custom"], "chip")
    selected = sources.expected_sources(["mul", "mul_"], "chip")
    selected.update(sources.expected_sources(["custom"]))
    summary = sources.source_availability(selected)
    assert summary["required_snapshots"] == {"saved/rows": [helper]}
    assert summary["unresolved_operators"] == ["custom"]
    assert summary["counts"] == dict(requested_operators=3, pinned_operators=2, unresolved_operators=1,
                                     repository_files=1, snapshot_only_files=1)
    with pytest.raises(ValueError, match="source profile"):
        sources.expected_sources(["mul"], "unknown-chip")


def test_receipt_records_portable_identity_actual_version_and_config(installed, tmp_path, monkeypatch):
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
    assert saved["operator_identity"] != sources.inference_source_receipt(runtime, fused_residual=True)["operator_identity"]


def test_one_step_source_failure_precedes_input_and_model_access(monkeypatch):
    from inference import run_google_small_inference as worker
    runtime = SimpleNamespace(flagos=SimpleNamespace(mode="flaggems"), device="cpu")
    monkeypatch.setattr(worker, "resolve_runtime_backend", lambda _device: runtime)
    monkeypatch.setenv("GRAPHCAST_INFERENCE_SOURCE_PROFILE", "910C")

    def reject(runtime, *, profile, **kwargs):
        assert profile == "910C"
        raise ValueError("bad source")

    monkeypatch.setattr(worker, "inference_source_receipt", reject)
    monkeypatch.setattr(worker, "load_or_build_datasets", lambda _: pytest.fail("input read before source check"))
    with pytest.raises(ValueError, match="bad source"):
        worker.main([])

def test_snapshot_equivalents_are_downloadable_by_exact_commit():
    for model, op, suffix in (("C550", "index_add_", "/_metax/ops/index_add.py"),
                              ("C550", "addmm", "/_metax/ops/addmm.py"),
                              ("PPU-ZW810E", "mul", "/ops/mul.py"),
                              ("PPU-ZW810E", "copy_", "/ops/copy.py"),
                              ("PPU-ZW810E", "all", "/ops/all.py"),
                              ("PPU-ZW810E", "fill_scalar_", "/ops/fill.py")):
        selected = sources.expected_sources([op], model)[op]
        equivalents = selected["identical_reference_files"]
        assert any(ref.get("url", "").endswith(suffix) and ref["sha256"] == selected["sha256"]
                   and ref["commit"] in ref["url"] for ref in equivalents), (model, op)


def test_failed_custom_registration_cannot_reuse_a_previous_registrar(installed):
    root, gems, fn, runtime = installed
    runtime.flagos.status = "failed"
    row = sources.runtime_sources(runtime)["mul"]
    assert row["registered"] == []
    assert row["registration_evidence"] == "failed"
    with pytest.raises(ValueError, match="registration"):
        sources.runtime_sources(runtime, "chip")


def test_explicit_list_records_effective_selection_not_an_ignored_config(installed, tmp_path, monkeypatch):
    root, gems, fn, runtime = installed
    config = tmp_path / "ignored.yaml"
    config.write_text("ops: [other]\n")
    monkeypatch.setenv("GRAPHCAST_FLAGGEMS_OPS", "mul")
    monkeypatch.setenv("GRAPHCAST_FLAGGEMS_CONFIG", str(config))
    saved = sources.inference_source_receipt(runtime)
    assert saved["operator_selection"] == "explicit_operators"
    assert saved["flaggems_ops_config_sha256"] is None

def test_pinned_910c_feedback_binds_tuning_to_receipt_and_identity(installed, monkeypatch):
    _, _, _, runtime = installed
    data = sources.catalog()
    reference = data["references"].pop("fixture")
    data["references"]["upstream-ascend-mul"] = reference
    data["rollout_bindings"]["910C"] = {"mul": ["upstream-ascend-mul", next(iter(reference["files"]))]}
    monkeypatch.setattr(sources, "catalog", lambda: data)
    tuning = {"sections": {"mul_flat": {"sha256": "f" * 64}}}
    provider = SimpleNamespace(verify_ascend_mul=lambda gems: tuning.copy())
    monkeypatch.setitem(sys.modules, "inference.ascend_mul_tuning", provider)
    receipt = sources.inference_source_receipt(runtime, profile="910C", feedback=True)
    assert receipt["ascend_mul_tuning"] == tuning
    tuning["sections"] = {"mul_flat": {"sha256": "a" * 64}}
    changed = sources.inference_source_receipt(runtime, profile="910C", feedback=True)
    assert receipt["operator_identity"] != changed["operator_identity"]
    assert "ascend_mul_tuning" not in sources.inference_source_receipt(runtime)


def test_unbound_copy_and_fill_show_candidates_without_pinning_them():
    rows = sources.expected_sources(["copy_", "fill_scalar_"], vendor="thead")
    for op, path in (("copy_", "ops/copy.py"), ("fill_scalar_", "ops/fill.py")):
        assert rows[op]["status"] == "resolve_at_runtime"
        assert any(ref["path"].endswith(path) for ref in rows[op]["reference_candidates"])


def test_ascend_index_checks_project_and_bound_functions(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "src"))
    from graphcast_compat.backend import _build_graphcast_ascend_index
    from operator_release import verify_policy_files

    data = json.loads(sources.LOCK.read_text())
    monkeypatch.setattr(sources, "catalog", lambda: data)
    ref, path = data["implementation_files"]["910C"]["index"][0]
    file = tmp_path / path
    file.parent.mkdir(parents=True)
    file.write_text("def index_wrapper(*args): pass\ndef index(*args): pass\n")
    digest = hashlib.sha256(file.read_bytes()).hexdigest()
    data["references"][ref]["files"][path] = digest
    mod = SimpleNamespace(__file__=str(file))
    exec(compile(file.read_text(), str(file), "exec"), vars(mod))
    monkeypatch.setitem(sys.modules, "flag_gems.runtime.backend._ascend.ops.index", mod)
    adapter = _build_graphcast_ascend_index(mod.index, mod.index_wrapper)
    active = [("index.Tensor", adapter)]
    gems = SimpleNamespace(__file__=str(tmp_path / "src/flag_gems/__init__.py"),
                           FULL_CONFIG_BY_FUNC={"index": active},
                           current_work_registrar=SimpleNamespace(config=active))

    def check():
        return sources.registered_sources(gems, ["index"], profile="910C", locked=True,
                                          require_registrar=True)["index"]

    row = check()
    assert row["registered"][0]["bound_implementation"] == path
    selected = {"operator_sources": {"index": row["expected"]}}
    verify_policy_files(tmp_path, {"source": {}}, selected, {path: digest})
    with pytest.raises(ValueError, match="operator source differs"):
        verify_policy_files(tmp_path, {"source": {}}, selected, {})
    active[0] = ("index.Tensor", mod.index)
    with pytest.raises(ValueError, match="dim-1 adapter"):
        check()
    active[0] = ("index.Tensor", _build_graphcast_ascend_index(mod.index, lambda: None))
    with pytest.raises(ValueError, match="unexpected index_wrapper"):
        check()
    active[0] = ("index.Tensor", adapter)
    file.write_text("# changed\n")
    with pytest.raises(ValueError, match="implementation file differs"):
        check()
    row["expected"]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="GraphCast adapter differs"):
        verify_policy_files(tmp_path, {"source": {}}, selected, {path: digest})
