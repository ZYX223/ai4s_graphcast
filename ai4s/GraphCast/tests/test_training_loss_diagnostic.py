"""Behavior tests for the team loss algorithm and strict comparison inputs."""

import csv
import importlib.util
import json
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/training/diagnose_training_loss.py"


@lru_cache(maxsize=1)
def diagnostic():
    assert SCRIPT.is_file(), "training loss diagnostic has not been integrated"
    spec = importlib.util.spec_from_file_location("training_loss_diagnostic", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def start_record():
    return {
        "event": "start",
        "requested_backend": "native",
        "resolved_precision": "tf32",
        "resolved_backend": {"flagos_mode": "off", "flagos_status": "disabled"},
        "loss_comparison": {
            "start_optimizer_step": 0,
            "starting_parameters_sha256": "a" * 64,
            "starting_optimizer_sha256": "b" * 64,
            "resume_contract": {
                "data_sha256": ["c" * 64],
                "stats_sha256": ["d" * 64],
                "config_sha256": "e" * 64,
                "schedule_digest": "f" * 64,
                "window_indices_sha256": "1" * 64,
                "epoch_policy": "fixed_maximum_rollout_universe_v1",
                "seed": 7,
                "shuffle": True,
                "global_batch_size": 4,
                "micro_batch_size_per_rank": 1,
                "dp": 1,
                "mp": 4,
                "policy": {
                    "storage_dtype": "float32",
                    "tensor_core": "enabled",
                    "per_variable_weights": {"2m_temperature": 1.0},
                    "optimizer": {"name": "AdamW", "betas": [0.9, 0.95]},
                    "normalization": "inputs_and_residuals_v1",
                    "backend": "native",
                },
            },
        },
    }


def updates(losses=(20.0, 180.0)):
    return [
        {
            "event": "update",
            "optimizer_step": i,
            "loss": loss,
            "epoch": 0,
            "batch_index": i - 1,
            "rollout_steps": 2,
            "phase": "curriculum",
            "learning_rate": 0.001,
            "effective_samples": 4,
            "accumulation_steps": 4,
            "finite": True,
            "gradient_norm": 1.0,
        }
        for i, loss in enumerate(losses, 1)
    ]


def write_log(path, rows, start=None):
    entries = ([start] if start else []) + rows
    path.write_text("".join(json.dumps(row) + "\n" for row in entries))
    return path


def pair(tmp_path, candidate_losses=(24.0, 180.0), reference_losses=(20.0, 180.0)):
    reference = write_log(tmp_path / "native.jsonl", updates(reference_losses), start_record())
    fg_start = start_record()
    fg_start["requested_backend"] = "flaggems"
    fg_start["resolved_backend"] = {
        "flagos_mode": "flaggems",
        "flagos_status": "enabled_only_enable",
    }
    fg_start["loss_comparison"]["resume_contract"]["policy"]["backend"] = "flaggems"
    candidate = write_log(tmp_path / "flaggems.jsonl", updates(candidate_losses), fg_start)
    return candidate, reference


def compare(candidate, reference, **kwargs):
    return diagnostic().compare_losses(candidate, reference, start_step=1, end_step=2, **kwargs)


def test_equally_weights_updates_and_allows_backend_difference(tmp_path):
    candidate, reference = pair(tmp_path)
    result = compare(candidate, reference)
    # The 20% miss and the exact match have equal weight, independent of loss magnitude.
    assert result["mean_relative_loss_percent"] == pytest.approx(10.0)
    assert result["mean_step_relative_percent"] == pytest.approx(10.0)
    assert result["status"] == "failed_loss"
    assert result["max_step_relative_percent"] == pytest.approx(20.0)
    assert result["weather_skill"] == "not_evaluated"


@pytest.mark.parametrize("losses,want", [((21.0, 21.0), "passed"), ((21.01, 21.01), "failed_loss")])
def test_preserves_inclusive_five_percent_loss_threshold(tmp_path, losses, want):
    candidate, reference = pair(tmp_path, losses, (20.0, 20.0))
    assert compare(candidate, reference)["status"] == want


@pytest.mark.parametrize("side", ["candidate", "reference", "both"])
def test_missing_steps_are_rejected_even_if_remaining_intersection_matches(tmp_path, side):
    candidate, reference = pair(tmp_path)
    for label, path in (("candidate", candidate), ("reference", reference)):
        if side in (label, "both"):
            write_log(path, updates()[:1], start_record())
    with pytest.raises(diagnostic().DiagnosticError, match="missing|incomplete"):
        compare(candidate, reference)


@pytest.mark.parametrize("bad_step", [1, 1.5, True, -1])
def test_duplicate_and_nonintegral_steps_cannot_be_overwritten_or_truncated(tmp_path, bad_step):
    module = diagnostic()
    candidate, reference = pair(tmp_path)
    rows = updates()
    rows[1]["optimizer_step"] = bad_step
    write_log(candidate, rows, start_record())
    with pytest.raises(module.DiagnosticError, match="step"):
        module.compare_losses(candidate, reference, start_step=1, end_step=2)


@pytest.mark.parametrize(
    "field,value", [("loss", float("nan")), ("gradient_norm", float("inf")), ("finite", False)]
)
def test_nonfinite_or_failed_updates_cannot_pass(tmp_path, field, value):
    module = diagnostic()
    candidate, reference = pair(tmp_path)
    rows = updates()
    rows[0][field] = value
    write_log(candidate, rows, start_record())
    with pytest.raises(module.DiagnosticError, match="finite"):
        module.compare_losses(candidate, reference, start_step=1, end_step=2)


@pytest.mark.parametrize(
    "field,value",
    [
        ("rollout_steps", 3),
        ("phase", "one_step"),
        ("learning_rate", 0.002),
        ("effective_samples", 3),
        ("batch_index", 3),
    ],
)
def test_update_training_semantics_must_match(tmp_path, field, value):
    candidate, reference = pair(tmp_path)
    rows = updates()
    rows[0][field] = value
    write_log(candidate, rows, start_record())
    result = compare(candidate, reference)
    assert result["status"] == "incomparable_training"
    assert any(field in reason for reason in result["comparison_issues"])


@pytest.mark.parametrize(
    "field,value",
    [
        ("global_batch_size", 8),
        ("seed", 8),
        ("data_sha256", ["9" * 64]),
        ("schedule_digest", "9" * 64),
    ],
)
def test_run_training_semantics_must_match(tmp_path, field, value):
    candidate, reference = pair(tmp_path)
    start = start_record()
    start["loss_comparison"]["resume_contract"][field] = value
    write_log(candidate, updates(), start)
    result = compare(candidate, reference)
    assert result["status"] == "incomparable_training"
    assert any(field in reason for reason in result["comparison_issues"])


def test_different_starting_weights_and_optimizer_are_not_a_backend_parity_run(tmp_path):
    candidate, reference = pair(tmp_path)
    for field in ("starting_parameters_sha256", "starting_optimizer_sha256"):
        start = start_record()
        start["loss_comparison"][field] = "9" * 64
        write_log(candidate, updates(), start)
        assert compare(candidate, reference)["status"] == "incomparable_training"


def test_legacy_csv_column_mapping_measures_but_cannot_claim_verified_training(tmp_path):
    candidate = tmp_path / "candidate.csv"
    reference = tmp_path / "reference.csv"
    candidate.write_text("iteration,train_loss\n1,24\n2,180\n")
    reference.write_text("step,jax_loss\n1,20\n2,180\n")
    result = compare(
        candidate,
        reference,
        step_column="iteration",
        loss_column="train_loss",
        baseline_step_column="step",
        baseline_loss_column="jax_loss",
    )
    assert result["mean_relative_loss_percent"] == pytest.approx(10.0)
    assert result["status"] == "unverified_comparison"


def test_csv_can_use_explicit_start_metadata_without_renaming_native_as_jax(tmp_path):
    candidate, reference = tmp_path / "candidate.csv", tmp_path / "reference.csv"
    for path in (candidate, reference):
        rows = updates()
        with path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    metadata = tmp_path / "start.json"
    metadata.write_text(json.dumps(start_record()))
    result = compare(candidate, reference, candidate_metadata=metadata, baseline_metadata=metadata)
    assert result["status"] == "passed"


def test_inactive_learning_rate_and_zero_reference_are_not_acceptance(tmp_path):
    candidate, reference = pair(tmp_path)
    for path in (candidate, reference):
        rows = updates()
        for row in rows:
            row["learning_rate"] = 0.0
        write_log(path, rows, start_record())
    assert compare(candidate, reference)["status"] == "unverified_comparison"
    for candidate_losses, reference_losses, zero_steps in (
        ((0.0, 0.0), (0.0, 0.0), [1, 2]),
        ((1.0, 0.0), (0.0, 0.0), [1, 2]),
        ((20.0, 0.0), (20.0, 0.0), [2]),
    ):
        candidate, reference = pair(tmp_path, candidate_losses, reference_losses)
        result = compare(candidate, reference)
        assert result["status"] == "invalid_reference"
        assert result["metric_passed"] is False
        assert result["zero_reference_steps"] == zero_steps
        assert any("zero reference loss" in issue for issue in result["comparison_issues"])


def test_explicit_interval_ignores_other_complete_updates_but_does_not_hide_duplicate_steps(
    tmp_path,
):
    candidate, reference = pair(tmp_path)
    for path in (candidate, reference):
        write_log(path, updates((20.0, 180.0, 400.0)), start_record())
    result = compare(candidate, reference)
    assert result["evaluated_steps"] == [1, 2]
    assert result["status"] == "passed"


def test_context_is_associated_with_each_resume_segment(tmp_path):
    candidate, reference = pair(tmp_path)
    rows = updates()
    second_start = start_record()
    second_start["loss_comparison"]["start_optimizer_step"] = 1
    second_start["loss_comparison"]["starting_parameters_sha256"] = "9" * 64
    write_log(candidate, [rows[0], second_start, rows[1]], start_record())
    assert compare(candidate, reference)["status"] == "incomparable_training"


def test_state_hash_record_feeds_legacy_diagnostic_without_training_loop(tmp_path):
    sys.path.insert(0, str(ROOT / "src"))
    from types import SimpleNamespace

    import torch

    from graphcast_compat.training_diagnostics import training_start_record
    from graphcast_compat.training_recipe import build_graphcast_adamw

    contract = start_record()["loss_comparison"]["resume_contract"]

    def session():
        torch.manual_seed(7)
        model = torch.nn.Linear(1, 1)
        return SimpleNamespace(
            model=model,
            optimizer=build_graphcast_adamw(model, lr=0.001),
            cursor=SimpleNamespace(global_optimizer_step=0),
            resume_contract=contract,
        )

    paths = [tmp_path / "first.jsonl", tmp_path / "second.jsonl"]
    for path in paths:
        trainer = session()
        start = training_start_record(
            trainer,
            {
                "requested_backend": "native",
                "resolved_precision": "tf32",
                "resolved_backend": {"flagos_mode": "off", "flagos_status": "disabled"},
            },
        )
        rows = updates()
        write_log(path, rows, start)
    result = compare(*paths)
    assert result["mean_relative_loss_percent"] == 0.0
    assert result["status"] == "passed"


@pytest.mark.parametrize("name,empty", [("data_sha256", []), ("policy", {})])
def test_empty_comparison_evidence_is_not_verified(tmp_path, name, empty):
    candidate, reference = pair(tmp_path)
    start = start_record()
    start["loss_comparison"]["resume_contract"][name] = empty
    for path in (candidate, reference):
        write_log(path, updates(), start)
    assert compare(candidate, reference)["status"] == "unverified_comparison"


@pytest.mark.parametrize("a,b", [("-0.001", "-0.001"), ("-0.001", "0.001")])
def test_invalid_learning_rate_is_rejected_even_when_another_update_is_active(tmp_path, a, b):
    module = diagnostic()
    candidate, reference = pair(tmp_path)
    for path, value in ((candidate, a), (reference, b)):
        rows = updates()
        rows[0]["learning_rate"] = value
        write_log(path, rows, start_record())
    with pytest.raises(module.DiagnosticError, match="learning_rate"):
        module.compare_losses(candidate, reference, start_step=1, end_step=2)


def test_cli_is_stdlib_only_explicit_baseline_and_outputs_nonpassing_exit_status(tmp_path):
    assert SCRIPT.is_file(), "training loss diagnostic has not been integrated"
    candidate, reference = pair(tmp_path, candidate_losses=(21.0, 180.0))
    output = tmp_path / "diagnostic.json"
    # A real isolated interpreter cannot load site-packages (torch, numpy, xarray).
    command = [
        sys.executable,
        "-I",
        "-S",
        str(SCRIPT),
        str(candidate),
        "--baseline",
        str(reference),
        "--start-step",
        "1",
        "--end-step",
        "2",
        "--output-json",
        str(output),
    ]
    completed = subprocess.run(command, text=True, capture_output=True)
    assert completed.returncode == 0, completed.stderr
    result = json.loads(output.read_text())
    assert result["status"] == "passed"
    assert result["baseline"] == str(reference.resolve())
    assert result["metric_passed"] is True
    assert result["weather_skill"] == "not_evaluated"
    # Do not overwrite a prior result, especially not an input log.
    repeated = subprocess.run(command, text=True, capture_output=True)
    assert repeated.returncode != 0
    assert json.loads(output.read_text()) == result
    command[-1] = str(candidate)
    collided = subprocess.run(command, text=True, capture_output=True)
    assert collided.returncode != 0
    assert candidate.read_text().startswith('{"event": "start"')


@pytest.mark.parametrize("threshold", [-1.0, float("nan"), float("inf")])
def test_invalid_threshold_cannot_manufacture_pass(tmp_path, threshold):
    module = diagnostic()
    candidate, reference = pair(tmp_path)
    with pytest.raises(module.DiagnosticError, match="threshold"):
        module.compare_losses(candidate, reference, start_step=1, end_step=2, threshold=threshold)


@pytest.mark.parametrize(
    "backend,want", [("flaggems", "incomparable_training"), (None, "unverified_comparison")]
)
def test_reference_must_be_identified_as_native_not_just_named_baseline(tmp_path, backend, want):
    candidate, reference = pair(tmp_path)
    start = start_record()
    start["requested_backend"] = backend
    start["loss_comparison"]["resume_contract"]["policy"]["backend"] = backend
    if backend == "flaggems":
        start["resolved_backend"] = {
            "flagos_mode": "flaggems",
            "flagos_status": "enabled_only_enable",
        }
    write_log(reference, updates(), start)
    assert compare(candidate, reference)["status"] == want


@pytest.mark.parametrize(
    "runtime,want",
    [
        (
            {"flagos_mode": "flaggems", "flagos_status": "enabled_only_enable"},
            "incomparable_training",
        ),
        ({"flagos_mode": "off", "flagos_status": "unsupported"}, "incomparable_training"),
        ({}, "unverified_comparison"),
    ],
)
def test_reference_request_alone_does_not_prove_native_resolution(tmp_path, runtime, want):
    candidate, reference = pair(tmp_path)
    start = start_record()
    start["resolved_backend"] = runtime
    write_log(reference, updates(), start)
    assert compare(candidate, reference)["status"] == want


def test_resolved_precision_must_match_requested_math_family(tmp_path):
    candidate, reference = pair(tmp_path)
    start = start_record()
    start["resolved_precision"] = "ieee_fp32"
    write_log(reference, updates(), start)
    assert compare(candidate, reference)["status"] == "incomparable_training"


def test_hf32_and_tf32_are_compatible_requests_not_equal_vendor_strings(tmp_path):
    candidate, reference = pair(tmp_path)
    start = start_record()
    start["resolved_precision"] = "hf32"
    write_log(candidate, updates(), start)
    assert compare(candidate, reference)["status"] == "passed"


def source_start(start=0):
    return {
        "schema": "graphcast.training_segment_comparison.v1",
        "start_optimizer_step": start,
        "states_by_rank": [
            {"rank": 0, "parameters_sha256": "a" * 64, "optimizer_sha256": "b" * 64}
        ],
        "data_sha256": ["c" * 64],
        "stats_sha256": {"mean.nc": "d" * 64},
        "config_sha256": "e" * 64,
        "resolved_precision": "tf32",
        "optimizer": {"name": "AdamW", "betas": [0.9, 0.95]},
        "per_variable_weights": {"2m_temperature": 1.0},
        "execution_policy": {
            "data_prefetch_depth": 0,
            "split_cache_max_gib": 0.0,
            "backward_execution": "runtime_default",
        },
        "normalization": "inputs_and_residuals_v1",
        "runtime_by_rank": [
            {
                "rank": 0,
                "mode": "native",
                "enabled": False,
                "operators": [],
                "skipped": [],
                "runtime": {
                    "backend": "nvidia",
                    "device_type": "cuda",
                    "runtime_family": "cuda",
                    "chip": "H100",
                    "versions": {
                        "torch": "2.8.0",
                        "torch_cuda": "12.8",
                        "torch_hip": "not-available",
                        "torch_npu": "not-installed",
                        "torch_musa": "not-installed",
                        "torch_metax": "not-installed",
                        "flag_gems": "not-installed",
                        "flagtree": "not-installed",
                    },
                    "flagos_mode": "off",
                    "flagos_status": "disabled",
                },
            }
        ],
        "resume_contract": {
            "precision": "fp32",
            "tensor_core_enabled": True,
            "schedule_digest": "f" * 64,
            "seed": 7,
            "training_sampling": "trajectory_with_replacement_per_optimizer_update",
            "global_batch_size": 2,
            "global_micro_batch_size": 1,
            "local_micro_batch_size": 1,
            "gradient_accumulation_steps": 2,
            "data_parallel_replicas": 1,
            "mp_devices_per_replica": 4,
            "gradient_sync": "manual",
            "activation_checkpoint": True,
            "rollout_checkpoint_segments": 1,
            "rollout_checkpoint_implementation": "reentrant",
            "single_step_rollout_checkpoint": "enabled",
            "mesh_checkpoint_granularity": "step",
            "mesh_split_step": 8,
            "grid2mesh_stage_device": "primary",
            "grid2mesh_node_stage_device": "stage",
            "grid2mesh_stage_checkpoint": "disabled",
            "mesh2grid_stage_device": "output",
            "mesh2grid_node_stage_device": "stage",
            "mesh2grid_decoder_stage_device": "output",
            "mesh2grid_stage_checkpoint": "disabled",
            "mesh_edge_chunk_size_override": 0,
            "edge_chunk_size_override": 0,
            "grid_node_chunk_size_override": 0,
            "loss_grid_chunk_size": 32,
            "graph_topology_version": "canonical_v1",
        },
    }


def source_rows(losses):
    return [
        {
            "step": i,
            "optimizer_step": i,
            "loss": loss,
            "epoch": 0,
            "epoch_batch_index": i - 1,
            "rollout_steps": 2,
            "schedule_phase": "warmup",
            "learning_rate": 0.001,
            "valid_sample_count": 2,
            "gradient_accumulation_steps": 2,
            "grad_ok": True,
            "grad_norm_before_clip": 1.0,
            "training_sampling": "trajectory_with_replacement_per_optimizer_update",
            "origins_by_rank": [
                {
                    "rank": 0,
                    "global_window_indices": [4, 4],
                    "local_window_indices": [4, 4],
                    "sample_weights": [1.0, 1.0],
                    "global_sample_weights": [1.0, 1.0],
                    "reference_datetimes": ["t4", "t4"],
                    "target_datetimes_by_sample": [["t5", "t6"], ["t5", "t6"]],
                }
            ],
        }
        for i, loss in enumerate(losses, 1)
    ]


def source_segment(root, rows, metadata):
    metrics = root / "metrics"
    metrics.mkdir(parents=True, exist_ok=True)
    path = metrics / f"segment_{metadata['start_optimizer_step'] + 1:08d}.jsonl"
    write_log(path, rows)
    path.with_suffix(".start.json").write_text(json.dumps(metadata))
    return path


@pytest.mark.parametrize(
    "losses,want",
    [
        ([2.0, 4.0], "passed"),
        ([2.1, 4.2], "passed"),
        ([2.2, 4.4], "failed_loss"),
        ([2.1000000001, 4.2000000002], "failed_loss"),
    ],
)
def test_source_final_metrics_and_sidecar_support_hand_derived_gate(tmp_path, losses, want):
    candidate, reference = tmp_path / "candidate", tmp_path / "reference"
    path = source_segment(candidate, source_rows(losses), source_start())
    source_segment(reference, source_rows([2.0, 4.0]), source_start())
    # Source finalization rewrites only metric rows; start evidence survives.
    write_log(path, source_rows(losses))
    assert compare(candidate, reference)["status"] == want
    assert compare(path, reference)["status"] == want


@pytest.mark.parametrize(
    "change",
    [
        "order",
        "precision",
        "parameters",
        "optimizer",
        "native_replaced",
        "memory",
        "backend",
        "weights",
        "cache",
    ],
)
def test_source_evidence_mismatches_cannot_qualify(tmp_path, change):
    candidate, reference = tmp_path / "candidate", tmp_path / "reference"
    start, rows = source_start(), source_rows([2.0, 4.0])
    source_segment(reference, rows, start)
    if change == "order":
        rows[0]["origins_by_rank"][0]["global_window_indices"] = [4, 5]
    if change == "precision":
        start["resolved_precision"] = "ieee_fp32"
    if change in ("parameters", "optimizer"):
        start["states_by_rank"][0][change + "_sha256"] = "9" * 64
    if change == "native_replaced":
        start["runtime_by_rank"][0]["enabled"] = True
    if change == "memory":
        start["resume_contract"]["loss_grid_chunk_size"] = 64
    if change == "backend":
        start["runtime_by_rank"][0]["runtime"]["backend"] = "hygon"
    if change == "weights":
        start["per_variable_weights"] = {"2m_temperature": 2.0}
    if change == "cache":
        start["execution_policy"]["split_cache_max_gib"] = 8.0
    source_segment(candidate, rows, start)
    assert compare(candidate, reference)["status"] == "incomparable_training"


def test_source_native_and_actual_enabled_flaggems_are_comparable(tmp_path):
    start = source_start()
    reference = source_segment(tmp_path / "reference", source_rows([2.0, 4.0]), start)
    runtime = start["runtime_by_rank"][0]
    runtime.update(mode="flaggems", enabled=True, operators=["silu"])
    runtime["runtime"].update(flagos_mode="flaggems", flagos_status="enabled_only_enable")
    candidate = source_segment(tmp_path / "candidate", source_rows([2.1, 4.2]), start)
    assert compare(candidate, reference)["status"] == "passed"


@pytest.mark.parametrize("missing", ["step", "sidecar", "origins", "state", "runtime"])
def test_source_missing_evidence_never_becomes_verified(tmp_path, missing):
    candidate, reference = tmp_path / "candidate", tmp_path / "reference"
    rows, start = source_rows([2.0, 4.0]), source_start()
    source_segment(reference, rows, start)
    if missing == "step":
        rows.pop()
    if missing == "origins":
        rows[0].pop("origins_by_rank")
    if missing == "state":
        start["states_by_rank"][0].pop("optimizer_sha256")
    if missing == "runtime":
        start["runtime_by_rank"] = []
    path = source_segment(candidate, rows, start)
    if missing == "sidecar":
        path.with_suffix(".start.json").unlink()
    if missing == "step":
        with pytest.raises(diagnostic().DiagnosticError, match="missing"):
            compare(candidate, reference)
    else:
        assert compare(candidate, reference)["status"] == "unverified_comparison"


def test_source_resume_binds_each_segment_state_and_cli_is_stdlib_only(tmp_path):
    candidate, reference = tmp_path / "candidate", tmp_path / "reference"
    for root in (candidate, reference):
        source_segment(root, source_rows([2.0, 4.0])[:1], source_start())
        source_segment(root, source_rows([2.0, 4.0])[1:], source_start(1))
    command = [
        sys.executable,
        "-I",
        "-S",
        str(SCRIPT),
        str(candidate),
        "--baseline",
        str(reference),
        "--start-step",
        "1",
        "--end-step",
        "2",
        "--output-json",
        str(tmp_path / "result.json"),
    ]
    result = subprocess.run(command, text=True, capture_output=True)
    assert result.returncode == 0, result.stderr
    start = source_start(1)
    start["states_by_rank"][0]["parameters_sha256"] = "9" * 64
    source_segment(candidate, source_rows([2.0, 4.0])[1:], start)
    assert compare(candidate, reference)["status"] == "incomparable_training"


@pytest.mark.parametrize(
    "losses,metadata,want", [((32.0, 180.0), True, 1), ((24.0, 180.0), False, 2)]
)
def test_cli_loss_failure_and_missing_context_return_distinct_nonzero_codes(
    tmp_path, losses, metadata, want
):
    candidate, reference = pair(tmp_path, losses)
    if not metadata:
        write_log(candidate, updates(losses))
    result = subprocess.run(
        [
            sys.executable,
            "-I",
            "-S",
            str(SCRIPT),
            str(candidate),
            "--baseline",
            str(reference),
            "--start-step",
            "1",
            "--end-step",
            "2",
            "--output-json",
            str(tmp_path / "result.json"),
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == want, result.stdout + result.stderr


@pytest.mark.parametrize(
    "location,value",
    [
        ((), ["invalid"]),
        (("resume_contract",), ["invalid"]),
        (("runtime_by_rank",), {"rank": 0}),
        (("runtime_by_rank", 0), None),
        (("runtime_by_rank", 0, "runtime"), ["invalid"]),
        (("states_by_rank",), 42),
        (("states_by_rank", 0), None),
        (("stats_sha256",), ["invalid"]),
        (("data_sha256",), {"invalid": "hash"}),
        (("optimizer",), "invalid"),
        (("per_variable_weights",), []),
        (("execution_policy",), []),
    ],
)
def test_cli_malformed_source_sidecars_are_invalid_input_without_traceback(
    tmp_path, location, value
):
    # Equal malformed structures on both sides must not qualify by equality;
    # malformed rank members must not escape as AttributeError / exit 1.
    runs = [tmp_path / "candidate", tmp_path / "reference"]
    for root in runs:
        start = source_start()
        segment = source_segment(root, source_rows([2.0, 4.0]), start)
        if location:
            container = start
            for key in location[:-1]:
                container = container[key]
            container[location[-1]] = value
        else:
            start = value
        segment.with_suffix(".start.json").write_text(json.dumps(start))
    result = subprocess.run(
        [
            sys.executable,
            "-I",
            "-S",
            str(SCRIPT),
            str(runs[0]),
            "--baseline",
            str(runs[1]),
            "--start-step",
            "1",
            "--end-step",
            "2",
            "--output-json",
            str(tmp_path / "result.json"),
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 2, result.stdout + result.stderr
    assert "Traceback" not in result.stderr


@pytest.mark.parametrize(
    "location,value",
    [
        (("origins_by_rank",), {"rank": 0}),
        (("origins_by_rank", 0), None),
        (("origins_by_rank", 0, "global_window_indices"), "4,4"),
        (("origins_by_rank", 0, "sample_weights"), {"0": 1.0}),
        (("origins_by_rank", 0, "target_datetimes_by_sample"), [None]),
    ],
)
def test_cli_malformed_source_provenance_is_invalid_input_without_traceback(
    tmp_path, location, value
):
    runs = [tmp_path / "candidate", tmp_path / "reference"]
    for root in runs:
        rows = source_rows([2.0, 4.0])
        container = rows[0]
        for key in location[:-1]:
            container = container[key]
        container[location[-1]] = value
        source_segment(root, rows, source_start())
    result = subprocess.run(
        [
            sys.executable,
            "-I",
            "-S",
            str(SCRIPT),
            str(runs[0]),
            "--baseline",
            str(runs[1]),
            "--start-step",
            "1",
            "--end-step",
            "2",
            "--output-json",
            str(tmp_path / "result.json"),
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 2, result.stdout + result.stderr
    assert "Traceback" not in result.stderr


@pytest.mark.parametrize(
    "location",
    [
        *(("resume_contract", key) for key in source_start()["resume_contract"]),
        *(
            ("execution_policy", key)
            for key in ("data_prefetch_depth", "split_cache_max_gib", "backward_execution")
        ),
        *(
            ("runtime_by_rank", 0, "runtime", key)
            for key in ("backend", "device_type", "runtime_family", "chip", "versions")
        ),
        *(
            ("runtime_by_rank", 0, "runtime", "versions", key)
            for key in (
                "torch",
                "torch_cuda",
                "torch_hip",
                "torch_npu",
                "torch_musa",
                "torch_metax",
            )
        ),
    ],
)
def test_missing_required_source_members_on_both_sides_never_qualify(tmp_path, location):
    runs = [tmp_path / "candidate", tmp_path / "reference"]
    for root in runs:
        start = source_start()
        container = start
        for key in location[:-1]:
            container = container[key]
        del container[location[-1]]
        source_segment(root, source_rows([2.0, 4.0]), start)
    result = compare(*runs)
    assert result["status"] == "unverified_comparison", result
    assert any(str(location[-1]) in reason for reason in result["comparison_issues"])
    completed = subprocess.run(
        [
            sys.executable,
            "-I",
            "-S",
            str(SCRIPT),
            str(runs[0]),
            "--baseline",
            str(runs[1]),
            "--start-step",
            "1",
            "--end-step",
            "2",
            "--output-json",
            str(tmp_path / "result.json"),
        ],
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 2, completed.stdout + completed.stderr
    assert "Traceback" not in completed.stderr


@pytest.mark.parametrize(
    "version", ["torch", "torch_cuda", "torch_hip", "torch_npu", "torch_musa", "torch_metax"]
)
def test_different_common_runtime_versions_are_incomparable(tmp_path, version):
    start = source_start()
    reference = source_segment(tmp_path / "reference", source_rows([2.0, 4.0]), start)
    start["runtime_by_rank"][0]["runtime"]["versions"][version] = "different-runtime"
    candidate = source_segment(tmp_path / "candidate", source_rows([2.0, 4.0]), start)
    result = compare(candidate, reference)
    assert result["status"] == "incomparable_training"
    assert any(version in reason for reason in result["comparison_issues"])


def test_flaggems_only_versions_and_rank_observations_may_differ(tmp_path):
    start = source_start()
    reference = source_segment(tmp_path / "reference", source_rows([2.0, 4.0]), start)
    replacement = start["runtime_by_rank"][0]
    replacement.update(mode="flaggems", enabled=True, operators=["silu"])
    runtime = replacement["runtime"]
    runtime.update(
        flagos_mode="flaggems",
        flagos_status="enabled_only_enable",
        device="cuda:3",
        flaggems_record_path="/tmp/process_123.log",
    )
    runtime["versions"].update(flag_gems="5.3.5", flagtree="0.2.3")
    candidate = source_segment(tmp_path / "candidate", source_rows([2.0, 4.0]), start)
    # Fixture includes actual zero override/cache/prefetch values and disabled
    # stage checkpoints. Presence, not truthiness, determines evidence.
    assert compare(candidate, reference)["status"] == "passed"


@pytest.mark.parametrize("versions", [["invalid"], {"torch": ["2.8.0"]}])
def test_cli_malformed_runtime_versions_return_invalid_input(tmp_path, versions):
    runs = [tmp_path / "candidate", tmp_path / "reference"]
    for root in runs:
        start = source_start()
        start["runtime_by_rank"][0]["runtime"]["versions"] = versions
        source_segment(root, source_rows([2.0, 4.0]), start)
    completed = subprocess.run(
        [
            sys.executable,
            "-I",
            "-S",
            str(SCRIPT),
            str(runs[0]),
            "--baseline",
            str(runs[1]),
            "--start-step",
            "1",
            "--end-step",
            "2",
            "--output-json",
            str(tmp_path / "result.json"),
        ],
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 2, completed.stdout + completed.stderr
    assert "Traceback" not in completed.stderr


def test_h100_reference_refuses_unpinned_baseline(tmp_path):
    candidate, reference = pair(tmp_path)
    with pytest.raises(diagnostic().DiagnosticError, match="frozen H100"):
        diagnostic().compare_losses(
            candidate, reference, start_step=1, end_step=38, h100_reference=True
        )
    completed = subprocess.run(
        [
            sys.executable,
            "-I",
            "-S",
            str(SCRIPT),
            str(candidate),
            "--baseline",
            str(reference),
            "--h100-reference",
            "--start-step",
            "1",
            "--end-step",
            "38",
            "--output-json",
            str(tmp_path / "result.json"),
        ],
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 2, completed.stdout + completed.stderr
    assert "frozen H100" in completed.stderr and "Traceback" not in completed.stderr


def test_h100_reference_fixes_interval_and_threshold(tmp_path):
    module = diagnostic()
    shipped = module.load_h100_reference()
    assert (shipped["start_step"], shipped["end_step"], shipped["threshold_percent"]) == (
        1,
        38,
        5.0,
    )
    candidate, reference = pair(tmp_path)
    with pytest.raises(module.DiagnosticError, match="covers steps 1-38"):
        module.compare_losses(candidate, reference, start_step=1, end_step=2, h100_reference=True)
    with pytest.raises(module.DiagnosticError, match="fixed at 5%"):
        module.compare_losses(
            candidate, reference, start_step=1, end_step=38, threshold=4.0, h100_reference=True
        )


def test_full_interval_without_h100_flag_is_an_ordinary_diagnostic(tmp_path):
    candidate, reference = pair(tmp_path, (21.0,) * 38, (20.0,) * 38)
    result = diagnostic().compare_losses(candidate, reference, start_step=1, end_step=38)
    assert result["status"] == "passed"
    assert result["reference_scope"] == "diagnostic_interval"
    assert result["reference_log_sha256"] is None and result["reference_manifest"] is None


@pytest.fixture
def pinned_reference(tmp_path, monkeypatch):
    module = diagnostic()
    reference = source_segment(tmp_path / "reference", source_rows([2.0, 4.0]), source_start())
    manifest = tmp_path / "h100_loss_reference.json"
    manifest.write_text(
        json.dumps(
            {
                "schema": module.H100_REFERENCE_SCHEMA,
                "start_step": 1,
                "end_step": 2,
                "threshold_percent": 5,
                "log_sha256": module.file_sha256(reference),
                "start_sha256": module.file_sha256(reference.with_suffix(".start.json")),
            }
        )
    )
    monkeypatch.setattr(module, "H100_REFERENCE_MANIFEST", manifest)
    return reference


def test_h100_reference_accepts_the_pinned_log_and_records_the_manifest(tmp_path, pinned_reference):
    module = diagnostic()
    reference, manifest = pinned_reference, module.H100_REFERENCE_MANIFEST
    candidate = source_segment(tmp_path / "candidate", source_rows([2.1, 4.2]), source_start())
    for baseline in (reference, tmp_path / "reference"):
        result = module.compare_losses(
            candidate, baseline, start_step=1, end_step=2, h100_reference=True
        )
        assert result["status"] == "passed"
        assert result["reference_scope"] == "frozen_h100_native_tf32"
        assert result["reference_log_sha256"] == module.file_sha256(reference)
        assert result["reference_manifest"] == {
            "path": str(manifest.resolve()),
            "sha256": module.file_sha256(manifest),
        }
    write_log(reference, source_rows([2.0, 4.5]))
    with pytest.raises(module.DiagnosticError, match="frozen H100"):
        module.compare_losses(candidate, reference, start_step=1, end_step=2, h100_reference=True)


@pytest.mark.parametrize("losses,status", [([2.1, 4.2], "passed"), ([2.2, 4.4], "failed_loss")])
def test_only_formal_comparison_allows_platform_optimizations(
    tmp_path, pinned_reference, losses, status
):
    start = source_start()
    start["resume_contract"].update(
        single_step_rollout_checkpoint="disabled",
        mesh_edge_input_projection="factorized",
        training_variant="mesh4",
    )
    candidate = source_segment(tmp_path / "candidate", source_rows(losses), start)
    result = compare(candidate, pinned_reference, h100_reference=True)
    assert result["status"] == status
    assert result["comparison_status"] == "verified" and not result["comparison_issues"]
    assert result["optimization_differences"] == {
        "single_step_rollout_checkpoint": {"candidate": "disabled", "reference": "enabled"},
        "mesh_edge_input_projection": {"candidate": "factorized", "reference": None},
        "training_variant": {"candidate": "mesh4", "reference": None},
    }
    assert compare(candidate, pinned_reference)["status"] == "incomparable_training"


@pytest.mark.parametrize(
    "field",
    [
        "seed",
        "global_batch_size",
        "schedule_digest",
        "unknown_option",
        "data_sha256",
        "parameters_sha256",
        "learning_rate",
        "origins_by_rank",
    ],
)
def test_platform_optimizations_do_not_hide_training_differences(tmp_path, pinned_reference, field):
    start, rows = source_start(), source_rows([2.0, 4.0])
    start["resume_contract"]["training_variant"] = "mesh4"
    if field == "data_sha256":
        start[field] = ["0" * 64]
    elif field == "parameters_sha256":
        start["states_by_rank"][0][field] = "0" * 64
    elif field == "learning_rate":
        rows[1][field] *= 2
    elif field == "origins_by_rank":
        rows[1][field][0]["global_window_indices"] = [4, 5]
    else:
        start["resume_contract"][field] = 42
    candidate = source_segment(tmp_path / "candidate", rows, start)
    result = compare(candidate, pinned_reference, h100_reference=True)
    assert result["metric_passed"] and result["status"] == "incomparable_training"
    assert "training_variant" in result["optimization_differences"]


def test_formal_comparison_still_requires_checkpoint_metadata(tmp_path, pinned_reference):
    start = source_start()
    del start["resume_contract"]["single_step_rollout_checkpoint"]
    candidate = source_segment(tmp_path / "candidate", source_rows([2.0, 4.0]), start)
    result = compare(candidate, pinned_reference, h100_reference=True)
    assert result["status"] == "unverified_comparison"
    assert (
        "missing run metadata: source.single_step_rollout_checkpoint" in result["comparison_issues"]
    )


def test_decimal_threshold_in_step_counts_and_mean(tmp_path):
    candidate, reference = pair(tmp_path, (2.1, 4.2), (2.0, 4.0))
    result = compare(candidate, reference)
    assert result["status"] == "passed"
    assert result["steps_above_threshold"] == 0
    assert all(row["metric_passed"] for row in result["records"])
