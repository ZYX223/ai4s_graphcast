"""Cross-platform allowance must not weaken the training/data identity checks."""
import importlib.util
import hashlib
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location(
    "h100_comparison", ROOT / "scripts/validation/compare_training_to_h100.py")
comparison = importlib.util.module_from_spec(spec)
spec.loader.exec_module(comparison)
import training_diagnostics as source_fields


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def pin_reference(reference, trusted_root):
    write(trusted_root / "configs/flaggems/h100_training_reference.json", dict(
        schema="graphcast.h100_training_reference.v1", title="Pinned H100 Native test reference",
        source_manifest="docs/training-native-baseline-20261012.source-sha256.json",
        archive_files={name: hashlib.sha256((reference / name).read_bytes()).hexdigest()
                       for name in ("source-pre.json", "run/metrics/segment_00000001.start.json",
                                    "run/metrics/segment_00000001.jsonl")}))


@pytest.fixture
def cases(tmp_path, monkeypatch):
    candidate, reference = tmp_path / "candidate", tmp_path / "reference"
    trusted_root = tmp_path / "trusted_project"
    monkeypatch.setattr(comparison, "ROOT", trusted_root)
    write(trusted_root / "docs/training-native-baseline-20261012.source-sha256.json",
          {"ai4s/graphcast/model.py": "same"})
    write(candidate / "launch.json", dict(frozen_source_sha256={"model.py": "same"},
          flaggems_runtime=None, layernorm_routing=None, copy_routing=None,
          contract=dict(requested_backend="native")))
    write(reference / "source-pre.json", {"ai4s/graphcast/model.py": "same"})
    write(candidate / "exit.json", dict(returncode=0, source_unchanged=True))
    write(candidate / "run/COMPLETED", dict(global_optimizer_step=38))
    write(candidate / "run/summary.json", dict(status="OK"))
    metadata = dict(schema=comparison.diagnostic.SEGMENT_SCHEMA, start_optimizer_step=0,
        corpus_index_sha256="index", data_sha256=["data"], stats_sha256={"mean": "stats"},
        config_sha256="config", optimizer={"name": "AdamW"}, normalization="same",
        per_variable_weights={"temperature": 1}, execution_policy=
            {name: 1 for name in source_fields.SOURCE_EXECUTION_FIELDS},
        states_by_rank=[dict(rank=0, parameters_sha256="init", optimizer_sha256="optimizer")],
        resume_contract={**dict.fromkeys(source_fields.SOURCE_CONTRACT_FIELDS, 1),
                         "data_parallel_replicas": 1, "precision": "fp32", "tensor_core_enabled": True},
        resolved_precision="tf32", runtime_by_rank=[dict(rank=0, mode="torch_native",
            enabled=False, operators=[], skipped=[], runtime=dict(backend="nvidia",
            device_type="cuda", runtime_family="cuda", chip="nvidia", flagos_mode="off",
            flagos_status="disabled", versions={k: "same" for k in comparison.diagnostic.COMMON_RUNTIME_VERSION_FIELDS}))])
    horizons = [1] * 16 + [r for r in range(2, 13) for _ in range(2)]
    rows = []
    for step, horizon in enumerate(horizons, 1):
        row = dict.fromkeys(comparison.UPDATE_FIELDS, 1)
        row.update(step=step, loss=1.0, grad_ok=True, grad_norm_before_clip=2.,
            participating_device_count=1, operator_mode="torch_native", training_sampling="same",
            rollout_steps=horizon, valid_sample_count=2,
            origins_by_rank=[dict(rank=0, global_window_indices=[1, 2], local_window_indices=[1, 2],
                sample_weights=[1, 1], global_sample_weights=[1, 1], reference_datetimes=["a", "b"],
                target_datetimes_by_sample=[["c"], ["d"]])])
        rows.append(row)
    for case in (candidate, reference):
        write(case / "run/metrics/segment_00000001.start.json", metadata)
        (case / "run/metrics/segment_00000001.jsonl").write_text("\n".join(map(json.dumps, rows)))
    pin_reference(reference, trusted_root)
    return candidate, reference, rows, metadata


def change_rows(candidate, rows):
    (candidate / "run/metrics/segment_00000001.jsonl").write_text("\n".join(map(json.dumps, rows)))


def test_full_aligned_comparison_and_inclusive_five_percent(cases):
    candidate, reference, rows, _ = cases
    for row in rows:
        row["loss"] = 1.05
    change_rows(candidate, rows)
    result = comparison.audit(candidate, reference)
    assert result["formal_loss_gate_passed"] and result["relative_loss_percent"] == "5.00"
    assert result["performance_eligible"] is False


def test_runtime_identity_may_differ_but_is_listed(cases):
    candidate, reference, _, metadata = cases
    metadata["runtime_by_rank"][0]["runtime"]["backend"] = "ascend"
    metadata["resolved_precision"] = "hf32"
    write(candidate / "run/metrics/segment_00000001.start.json", metadata)
    result = comparison.audit(candidate, reference)
    assert result["formal_loss_gate_passed"]
    assert result["intentional_platform_differences"]["runtime.0.backend"]["candidate"] == "ascend"


def test_prefix_is_not_formal_acceptance(cases):
    candidate, reference, rows, _ = cases
    change_rows(candidate, rows[:3])
    write(candidate / "run/STOPPED", dict(global_optimizer_step=3))
    write(candidate / "run/summary.json", dict(status="STOPPED"))
    result = comparison.audit(candidate, reference, updates=3)
    assert result["metric_passed"] and not result["formal_loss_gate_passed"]
    assert result["status"] == "preliminary_prefix_only"


@pytest.mark.parametrize("kind", ["gradient", "origin", "init", "recipe", "source", "exit"])
def test_no_waiver_for_non_platform_evidence(cases, kind):
    candidate, reference, rows, metadata = cases
    if kind == "gradient":
        rows[1]["grad_ok"] = False
    elif kind == "origin":
        rows[1]["origins_by_rank"][0]["local_window_indices"] = [99, 100]
    elif kind == "init":
        metadata["states_by_rank"][0]["parameters_sha256"] = "different"
    elif kind == "recipe":
        metadata["resume_contract"]["seed"] = 99
    elif kind == "source":
        write(reference / "source-pre.json", {"model.py": "different"})
    else:
        write(candidate / "exit.json", dict(returncode=0, source_unchanged=False))
    change_rows(candidate, rows)
    write(candidate / "run/metrics/segment_00000001.start.json", metadata)
    with pytest.raises((ValueError, comparison.diagnostic.DiagnosticError)):
        comparison.audit(candidate, reference)


def test_loss_failure_does_not_become_passed_through_platform_allowance(cases):
    candidate, reference, rows, _ = cases
    for row in rows:
        row["loss"] = 1.06
    change_rows(candidate, rows)
    result = comparison.audit(candidate, reference)
    assert result["status"] == "failed_loss" and not result["formal_loss_gate_passed"]


@pytest.mark.parametrize("kind", ["none", "empty_string", "empty_list", "empty_dict", "omitted"])
def test_matching_missing_source_evidence_is_rejected(cases, kind):
    candidate, reference, _, metadata = cases
    if kind == "omitted":
        del metadata["resume_contract"]["activation_checkpoint"]
    else:
        metadata["resume_contract"]["activation_checkpoint"] = {
            "none": None, "empty_string": "", "empty_list": [], "empty_dict": {},
        }[kind]
    for run in (candidate, reference):
        write(run / "run/metrics/segment_00000001.start.json", metadata)
    # A trusted fixture repin isolates context validation from byte validation.
    pin_reference(reference, comparison.ROOT)
    with pytest.raises(ValueError, match="missing.*context|missing.*metadata"):
        comparison.audit(candidate, reference)


def test_zero_and_false_source_context_values_are_valid(cases):
    candidate, reference, _, metadata = cases
    metadata["resume_contract"]["seed"] = 0
    metadata["resume_contract"]["activation_checkpoint"] = False
    metadata["execution_policy"]["data_prefetch_depth"] = 0
    for run in (candidate, reference):
        write(run / "run/metrics/segment_00000001.start.json", metadata)
    pin_reference(reference, comparison.ROOT)
    assert comparison.audit(candidate, reference)["formal_loss_gate_passed"]


@pytest.mark.parametrize("value", [None, "", [], {}, False, 0])
def test_matching_missing_corpus_index_hash_cannot_validate_data_identity(cases, value):
    candidate, reference, _, metadata = cases
    metadata["corpus_index_sha256"] = value
    for run in (candidate, reference):
        write(run / "run/metrics/segment_00000001.start.json", metadata)
    pin_reference(reference, comparison.ROOT)
    with pytest.raises(ValueError, match="corpus index.*metadata|missing.*corpus index"):
        comparison.audit(candidate, reference)


@pytest.mark.parametrize("kind", ["metadata", "rows", "both_source_manifests", "extra_rows", "extra_sidecar"])
def test_reference_must_be_fixed_content_not_an_arbitrary_native_archive(cases, kind):
    candidate, reference, rows, metadata = cases
    if kind == "metadata":
        metadata["runtime_by_rank"][0]["runtime"]["chip"] = "some_other_gpu"
        write(reference / "run/metrics/segment_00000001.start.json", metadata)
    elif kind == "rows":
        for row in rows:
            row["loss"] = 7.0
        change_rows(reference, rows)
    elif kind == "both_source_manifests":
        write(reference / "source-pre.json", {"ai4s/graphcast/model.py": "untrusted"})
        plan = comparison.read(candidate / "launch.json")
        plan["frozen_source_sha256"] = {"model.py": "untrusted"}
        write(candidate / "launch.json", plan)
    elif kind == "extra_rows":
        change_rows(reference, rows)  # Keep the pinned file unchanged.
        write(reference / "run/metrics/segment_00000099.jsonl", {"step": 99, "loss": 1})
    else:
        write(reference / "run/metrics/segment_00000099.start.json", {})
    with pytest.raises(ValueError, match="reference|segment|source"):
        comparison.audit(candidate, reference)


def select_flaggems(candidate, rows, metadata, *, copy=True, layernorm=True):
    hashes = {"src/flag_gems/ops/copy.py": "a" * 64, "setup.py": "b" * 64}
    lock = dict(tag="v5.4.0", runtime_files=len(hashes), runtime_manifest_sha256=
                hashlib.sha256(json.dumps(hashes, sort_keys=True, separators=(",", ":")).encode()).hexdigest())
    write(comparison.ROOT / "configs/flaggems/training_runtime.json", lock)
    plan = comparison.read(candidate / "launch.json")
    plan.update(flaggems_runtime=lock, flaggems_source_sha256=hashes,
                copy_routing={} if copy else None, layernorm_routing={} if layernorm else None,
                environment_overrides={"GRAPHCAST_FLAGGEMS_SOURCE_ROOT": "/trusted/FlagGems-v540-official"})
    plan["contract"]["requested_backend"] = "flaggems"
    write(candidate / "launch.json", plan)
    for row in rows:
        row["operator_mode"] = "flaggems"
    change_rows(candidate, rows)
    replacement = metadata["runtime_by_rank"][0]
    replacement.update(mode="flaggems", enabled=True, operators=["copy_"])
    replacement["runtime"].update(flagos_mode="flaggems", flagos_status="enabled_only_enable")
    write(candidate / "run/metrics/segment_00000001.start.json", metadata)
    if layernorm:
        write(candidate / "layernorm-routing.json", dict(
            route="model_layernorm_non_normalized_prefix_reshape", adapted_modules=1,
            normalized_shape_unchanged=True, parameters_unchanged=True,
            operator_registration_unchanged=True,
            count_kind="module_forward_calls_not_kernel_counts",
            counts={"successful_calls": 1}, exit_method="return", exit_code=0))


def copy_report():
    return dict(route="torch_dispatch_mode_not_global_registration",
                count_kind="successful_dispatch_calls_not_kernel_counts",
                cross_device_counts_as_flaggems=False,
                source="/trusted/FlagGems-v540-official/src/flag_gems/ops/copy.py",
                counts={"native_io": 3, "flaggems_device": 0}, exit_code=0)


@pytest.mark.parametrize("kind", ["missing", "route", "count_kind", "cross_device", "negative", "boolean",
                                 "source", "exit", "conflict"])
def test_copy_router_requires_its_own_valid_report_for_full_acceptance(cases, kind):
    candidate, reference, rows, metadata = cases
    select_flaggems(candidate, rows, metadata)
    report = copy_report()
    if kind == "route":
        report["route"] = "global_native_fallback"
    elif kind == "count_kind":
        report["count_kind"] = "kernel_counts"
    elif kind == "cross_device":
        report["cross_device_counts_as_flaggems"] = True
    elif kind == "negative":
        report["counts"]["flaggems_device"] = -1
    elif kind == "boolean":
        report["counts"]["flaggems_device"] = True
    elif kind == "source":
        report["source"] = "/outside/copy.py"
    elif kind == "exit":
        report["exit_code"] = 1
    elif kind == "conflict":
        report["counts"]["restoration_conflicts"] = 1
    if kind != "missing":
        write(candidate / "copy-routing.json", report)
    with pytest.raises(ValueError, match="copy|routing|adapter"):
        comparison.audit(candidate, reference)


def test_zero_device_copy_is_allowed_but_native_io_is_not_coverage(cases):
    candidate, reference, rows, metadata = cases
    select_flaggems(candidate, rows, metadata)
    write(candidate / "copy-routing.json", copy_report())
    result = comparison.audit(candidate, reference)
    assert result["formal_loss_gate_passed"]
    assert result["copy_adapter_evidence"] == "reported_dispatch_calls_not_kernel_certification"
    assert result["copy_flaggems_device_calls"] == 0
    assert result["operator_coverage"] == "not_certified_by_scalar_loss"


def test_positive_copy_trace_cannot_be_paired_with_zero_device_dispatch_count(cases):
    candidate, reference, rows, metadata = cases
    select_flaggems(candidate, rows, metadata)
    write(candidate / "copy-routing.json", copy_report())
    write(candidate / "calls/rank_0.jsonl", dict(calls=[dict(function="copy_", calls=1,
        source=copy_report()["source"], phase="forward", device="npu:0")]))
    with pytest.raises(ValueError, match="copy.*trace|copy.*count"):
        comparison.audit(candidate, reference)


def test_missing_copy_prefix_is_preliminary_and_explicit(cases):
    candidate, reference, rows, metadata = cases
    select_flaggems(candidate, rows[:3], metadata)
    write(candidate / "run/STOPPED", dict(global_optimizer_step=3))
    write(candidate / "run/summary.json", dict(status="STOPPED"))
    result = comparison.audit(candidate, reference, updates=3)
    assert not result["formal_loss_gate_passed"]
    assert result["copy_adapter_evidence"] == "missing_report_prefix_diagnostic_only"
    assert result["adapter_reports_complete"] is False


def test_reference_source_manifest_must_match_selected_project_manifest(cases):
    candidate, reference, _, _ = cases
    changed = {"ai4s/graphcast/model.py": "different"}
    write(reference / "source-pre.json", changed)
    plan = comparison.read(candidate / "launch.json")
    plan["frozen_source_sha256"] = {"model.py": "different"}
    write(candidate / "launch.json", plan)
    pin_reference(reference, comparison.ROOT)
    with pytest.raises(ValueError, match="selected model source manifest"):
        comparison.audit(candidate, reference)


@pytest.mark.parametrize("field", ["data_prefetch_depth", "split_cache_max_gib", "backward_execution"])
def test_execution_context_cannot_be_missing_on_both_sides(cases, field):
    candidate, reference, _, metadata = cases
    del metadata["execution_policy"][field]
    for run in (candidate, reference):
        write(run / "run/metrics/segment_00000001.start.json", metadata)
    pin_reference(reference, comparison.ROOT)
    with pytest.raises(ValueError, match="missing comparison context metadata"):
        comparison.audit(candidate, reference)


@pytest.mark.parametrize("field,value", [("exit_code", 1), ("exit_code", False),
    ("adapted_modules", True), ("counts", {"successful_calls": 1, "restoration_conflicts": 1}),
    ("counts", {"successful_calls": True}), ("counts", {"successful_calls": -1}),
    ("normalized_shape_unchanged", False), ("parameters_unchanged", False),
    ("operator_registration_unchanged", False), ("operator_registration_unchanged", None),
    ("count_kind", "kernel_counts"), ("count_kind", None)])
def test_selected_layernorm_report_is_validated_even_with_valid_copy_report(cases, field, value):
    candidate, reference, rows, metadata = cases
    select_flaggems(candidate, rows, metadata)
    write(candidate / "copy-routing.json", copy_report())
    report = comparison.read(candidate / "layernorm-routing.json")
    report[field] = value
    write(candidate / "layernorm-routing.json", report)
    with pytest.raises(ValueError, match="layernorm|LayerNorm"):
        comparison.audit(candidate, reference)


def test_copy_only_selection_does_not_require_unselected_layernorm_report(cases):
    candidate, reference, rows, metadata = cases
    select_flaggems(candidate, rows, metadata, layernorm=False)
    write(candidate / "copy-routing.json", copy_report())
    result = comparison.audit(candidate, reference)
    assert result["layernorm_adapter_evidence"] == "not_selected"
    assert result["copy_adapter_evidence"] == "reported_dispatch_calls_not_kernel_certification"


@pytest.mark.parametrize("source", ["/trusted/FlagGems-v540-official/src/flag_gems/missing.py",
                                  "/trusted/FlagGems-v540-official/src/flag_gems/../../outside.py",
                                  "src/flag_gems/ops/copy.py"])
def test_copy_report_source_is_bound_to_declared_official_manifest(cases, source):
    candidate, reference, rows, metadata = cases
    select_flaggems(candidate, rows, metadata)
    report = copy_report()
    report["source"] = source
    write(candidate / "copy-routing.json", report)
    with pytest.raises(ValueError, match="copy routing source"):
        comparison.audit(candidate, reference)


def test_copy_exit_and_scope_fields_may_be_absent_or_zero(cases):
    candidate, reference, rows, metadata = cases
    select_flaggems(candidate, rows, metadata)
    report = copy_report()
    del report["exit_code"]
    report["counts"]["scope_conflicts"] = 0
    report["restoration_conflicts"] = 0
    write(candidate / "copy-routing.json", report)
    assert comparison.audit(candidate, reference)["formal_loss_gate_passed"]


@pytest.mark.parametrize("fault", [None, "untrusted_lock", "wrong_ancestry"])
def test_explicit_v540_corrections_keep_fixed_reference_and_source_gates(cases, fault):
    candidate, reference, rows, metadata = cases
    select_flaggems(candidate, rows, metadata)
    write(candidate / "copy-routing.json", copy_report())
    baseline = comparison.read(comparison.ROOT / "configs/flaggems/training_runtime.json")
    baseline.update(version="5.4.0", commit="6ed2f39071ef85db26b7e64f0652a162f434959c", overlays=[])
    write(comparison.ROOT / "configs/flaggems/training_runtime.json", baseline)
    plan = comparison.read(candidate / "launch.json")
    hashes = plan["flaggems_source_sha256"]
    hashes["src/flag_gems/ops/copy.py"] = "c" * 64
    selected = {**baseline, "source_kind": "approved_v540_corrections",
        "runtime_manifest_sha256": hashlib.sha256(json.dumps(
            hashes, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
        "baseline_runtime_manifest_sha256": baseline["runtime_manifest_sha256"],
        "patch_sha256": "d" * 64,
        "changes": {"src/flag_gems/ops/copy.py": {"before_sha256": "a" * 64,
                                                 "after_sha256": "c" * 64}}}
    if fault == "wrong_ancestry":
        selected["changes"]["src/flag_gems/ops/copy.py"]["before_sha256"] = "e" * 64
    write(comparison.ROOT / "configs/flaggems/training_runtime_v540_corrections.json", selected)
    plan.update(flaggems_runtime=selected, flaggems_runtime_selection="corrections")
    if fault == "untrusted_lock":
        plan["flaggems_runtime"]["patch_sha256"] = "f" * 64
    write(candidate / "launch.json", plan)
    if fault:
        with pytest.raises(ValueError):
            comparison.audit(candidate, reference)
    else:
        result = comparison.audit(candidate, reference)
        assert result["formal_loss_gate_passed"] and not result["performance_eligible"]
        assert result["flaggems_source_kind"] == "approved_v540_corrections"


@pytest.mark.parametrize("fault", ["null_runtime", "empty_runtime", "unknown_backend", "correction_without_kind"])
def test_flaggems_cannot_waive_source_audit_by_removing_runtime_identity(cases, fault):
    candidate, reference, rows, metadata = cases
    select_flaggems(candidate, rows, metadata, copy=False, layernorm=False)
    plan = comparison.read(candidate / "launch.json")
    if fault in ("null_runtime", "empty_runtime"):
        plan["flaggems_runtime"] = None if fault == "null_runtime" else {}
        plan["flaggems_source_sha256"] = {}
    elif fault == "unknown_backend":
        plan["contract"]["requested_backend"] = "untrusted_mode"
        for row in rows:
            row["operator_mode"] = "untrusted_mode"
        change_rows(candidate, rows)
    else:
        plan["flaggems_runtime_selection"] = "corrections"
        write(comparison.ROOT / "configs/flaggems/training_runtime_v540_corrections.json",
              plan["flaggems_runtime"])
    write(candidate / "launch.json", plan)
    with pytest.raises(ValueError):
        comparison.audit(candidate, reference)
