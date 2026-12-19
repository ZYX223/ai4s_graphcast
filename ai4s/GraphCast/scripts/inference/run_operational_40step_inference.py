#!/usr/bin/env python3
"""Run GraphCast as a device-resident autoregressive rollout of any positive length."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import uuid
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import torch
import xarray as xr

GRAPHCAST_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = GRAPHCAST_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

sys.path.insert(0, str(GRAPHCAST_ROOT / "scripts"))
from platform_catalog import ROLLOUT_BACKENDS as PLATFORM_RUNTIME_BACKENDS
from inference.operator_sources import inference_source_receipt
from inference.rollout_sources import source_fingerprints
from platforms.rollout import (
    EXECUTION_PROFILES, add_route_arguments, load_rollout_forcings, rollout_adapter, rollout_registrar,
)

from graphcast_compat import (  # noqa: E402
    GoogleSmallCompatibleModel,
    GoogleSmallConfig,
    load_normalization_stats,
)
from graphcast_compat.autoregressive_inference import (  # noqa: E402
    advance_device_rollout,
    normalized_output_to_prediction,
    prepare_device_rollout,
)
from graphcast_compat.backend import (  # noqa: E402
    configure_float32_math,
    memory_text,
    require_complete_flaggems_dispatch,
    reset_peak_memory,
    resolve_rollout_fusion,
    resolve_runtime_backend,
    use_prevalidated_flaggems_index_add,
)
from graphcast_compat.backend import (  # noqa: E402
    synchronize as synchronize_runtime,
)
from graphcast_compat.inference_precision import (  # noqa: E402
    InferencePrecisionPolicy,
    resolve_inference_precision,
    run_precision_forward,
)
from graphcast_compat.normalization import REQUIRED_STATS_FILES  # noqa: E402

from inference.rollout_metrics import (
    FORWARD_FLOPS, RolloutDtypeEvidence, RolloutMeasurement, calculate_throughput,
    dataset_is_finite, precision_metadata, rollout_summary, validate_normalization_stats,
)
from inference.rollout_output import (
    TrajectoryNetCDFWriter, _backup_existing_outputs, _require_distinct_paths,
    _restore_output_backups, _sha256, _stage_json, _stage_netcdf,
    _write_json, stamp_final_prediction_time,
)


@dataclass(frozen=True)
class ModelExecutionProfile:
    name: str
    platform: str
    runtime_backend: str
    edge_input_projection: str
    grid2mesh_edge_chunk_size: int | None
    mesh2grid_edge_chunk_size: int | None
    mesh2grid_full_grid_fast_path: bool
    index_add_execution: str

    def to_metadata(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "platform": self.platform,
            "runtime_backend": self.runtime_backend,
            "configuration_overrides": {
                "edge_input_projection": self.edge_input_projection,
                "grid2mesh_edge_chunk_size": self.grid2mesh_edge_chunk_size,
                "mesh2grid_edge_chunk_size": self.mesh2grid_edge_chunk_size,
                "mesh2grid_full_grid_fast_path": self.mesh2grid_full_grid_fast_path,
                "index_add_execution": self.index_add_execution,
            },
        }


def resolve_model_execution_profile(platform: str, name: str, precision: str = "fp32") -> ModelExecutionProfile:
    adapter = rollout_adapter(platform)
    if platform not in PLATFORM_RUNTIME_BACKENDS or name != adapter.execution_profile:
        raise ValueError(f"model execution profile {name!r} is not valid for platform {platform!r}")
    return ModelExecutionProfile(
        name=name, platform=platform, runtime_backend=PLATFORM_RUNTIME_BACKENDS[platform],
        **adapter.execution_options(precision),
    )


def validate_runtime_platform(platform: str, backend: str) -> None:
    expected = PLATFORM_RUNTIME_BACKENDS[platform]
    if backend != expected:
        raise RuntimeError(
            f"platform {platform!r} requires runtime backend {expected!r}, found {backend!r}"
        )


def run_tensor_resident_rollout(
    model: torch.nn.Module,
    prepared: Any,
    *,
    steps: int,
    warmup_calls: int,
    synchronize: Callable[[], None],
    clock: Callable[[], float] = time.perf_counter,
    precision_policy: InferencePrecisionPolicy | None = None,
    device_type: str | None = None,
    trajectory_callback: Callable[[int, torch.Tensor], None] | None = None,
    feedback_mul_2d: bool = False,
    capture_context: Any = None,
) -> RolloutMeasurement:
    """Warm up outside the timer, then measure all dependent rollout steps."""

    if steps <= 0:
        raise ValueError(f"rollout steps must be positive, got {steps}")
    if int(prepared.steps) != steps:
        raise ValueError(
            f"requested {steps} rollout steps but received {prepared.steps} forcing frames"
        )
    if warmup_calls < 1:
        raise ValueError("at least one warmup call is required")

    policy = precision_policy or resolve_inference_precision("fp32")
    state = prepared.initial_state.clone()
    resolved_device_type = device_type or state.device.type
    first_forcing = prepared.forcing_features[0]
    model_input_dtype: str | None = None
    model_output_dtype: str | None = None
    feedback_dtype: str | None = None

    def observe_forward(result: Any) -> None:
        nonlocal model_input_dtype, model_output_dtype, feedback_dtype
        if model_input_dtype is not None and model_input_dtype != result.model_input_dtype:
            raise RuntimeError("model input dtype changed during rollout")
        if model_output_dtype is not None and model_output_dtype != result.model_output_dtype:
            raise RuntimeError("model output dtype changed during rollout")
        model_input_dtype = result.model_input_dtype
        model_output_dtype = result.model_output_dtype
        feedback_dtype = str(result.prediction.dtype)

    with torch.inference_mode():
        for _ in range(warmup_calls):
            warmup = run_precision_forward(
                model,
                state,
                first_forcing,
                policy=policy,
                device_type=resolved_device_type,
            )
            observe_forward(warmup)
            if tuple(warmup.prediction.shape[-1:]) != (int(prepared.output_channels),):
                raise RuntimeError("warmup output does not match the configured output channels")
            del warmup
        synchronize()

        with capture_context if capture_context is not None else nullcontext():
            started = clock()
            normalized_output: torch.Tensor | None = None
            final_output: torch.Tensor | None = None
            finite = True
            for step_index in range(steps):
                forcing = prepared.forcing_features[step_index]
                forward = run_precision_forward(
                    model,
                    state,
                    forcing,
                    policy=policy,
                    device_type=resolved_device_type,
                )
                observe_forward(forward)
                prediction = forward.prediction
                final_step = step_index + 1 == steps
                normalized_output = advance_device_rollout(
                    state,
                    forcing,
                    prediction,
                    prepared,
                    advance_state=not final_step,
                    feedback_mul_2d=feedback_mul_2d,
                    return_absolute_output=final_step or trajectory_callback is not None,
                )
                if normalized_output is not None and trajectory_callback is not None:
                    finite = finite and bool(torch.isfinite(normalized_output).all().item())
                    captured = normalized_output.detach().to(
                        device="cpu", dtype=torch.float32
                    )
                    trajectory_callback(step_index, captured)
                    if final_step:
                        final_output = captured
                del forward, prediction
            if normalized_output is None:
                raise RuntimeError("the final rollout step did not produce an absolute output")
            finite = finite and bool(torch.isfinite(normalized_output).all().item())
            if final_output is None:
                final_output = normalized_output.detach().to(device="cpu", dtype=torch.float32)
            synchronize()
            e2e_seconds = clock() - started

    return RolloutMeasurement(
        steps=steps,
        warmup_calls=warmup_calls,
        e2e_seconds=e2e_seconds,
        final_output=final_output,
        finite=finite,
        dtype_evidence=RolloutDtypeEvidence(
            state=str(state.dtype),
            forcing=str(prepared.forcing_features.dtype),
            model_input=str(model_input_dtype),
            model_output=str(model_output_dtype),
            feedback=str(feedback_dtype),
            final_output=str(final_output.dtype),
        ),
    )


def _select_state_dict(payload: Any) -> dict[str, torch.Tensor]:
    if (
        isinstance(payload, dict)
        and payload
        and all(isinstance(value, torch.Tensor) for value in payload.values())
    ):
        return payload
    if isinstance(payload, dict):
        for key in ("model_state_dict", "model_state", "state_dict"):
            value = payload.get(key)
            if (
                isinstance(value, dict)
                and value
                and all(isinstance(tensor, torch.Tensor) for tensor in value.values())
            ):
                return value
    raise ValueError("checkpoint does not contain a supported model state dictionary")


def build_model_for_run(
    config: GoogleSmallConfig,
    *,
    edge_input_projection: str,
    mesh2grid_full_grid_fast_path: bool = False,
    index_add_execution: str = "inline",
) -> GoogleSmallCompatibleModel:
    return GoogleSmallCompatibleModel(
        config,
        edge_input_projection_mode=edge_input_projection,
        mesh2grid_full_grid_fast_path=mesh2grid_full_grid_fast_path,
        index_add_execution=index_add_execution,
    )


def apply_edge_chunk_overrides(
    config: GoogleSmallConfig,
    *,
    grid2mesh: int | None,
    mesh2grid: int | None,
) -> GoogleSmallConfig:
    for value in (grid2mesh, mesh2grid):
        if value is not None and value <= 0:
            raise ValueError("edge chunk size must be positive")
    return replace(
        config,
        grid2mesh_edge_chunk_size=(
            grid2mesh if grid2mesh is not None else config.grid2mesh_edge_chunk_size
        ),
        mesh2grid_edge_chunk_size=(
            mesh2grid if mesh2grid is not None else config.mesh2grid_edge_chunk_size
        ),
    )


def model_execution_metadata(
    model: GoogleSmallCompatibleModel,
    *,
    profile: ModelExecutionProfile | None = None,
) -> dict[str, Any]:
    metadata: dict[str, Any] = {
        "edge_input_projection": model.edge_input_projection_mode,
        "mesh2grid_full_grid_fast_path": model.mesh2grid_full_grid_fast_path,
        "index_add_execution": model.index_add_execution,
        "grid2mesh_edge_chunk_size": model.config.grid2mesh_edge_chunk_size,
        "mesh2grid_edge_chunk_size": model.config.mesh2grid_edge_chunk_size,
    }
    if profile is not None:
        metadata["model_execution_profile"] = profile.to_metadata()
    return metadata


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--rollout-forcings", type=Path, required=True)
    parser.add_argument("--target-template", type=Path, required=True)
    parser.add_argument("--stats-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument(
        "--platform",
        choices=tuple(PLATFORM_RUNTIME_BACKENDS),
        required=True,
    )
    parser.add_argument(
        "--model-execution-profile",
        dest="model_execution_profile_name",
        choices=tuple(EXECUTION_PROFILES),
        required=True,
    )
    add_route_arguments(parser)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--precision", choices=("fp32", "tf32", "bf16"), default="fp32")
    parser.add_argument(
        "--steps",
        type=int,
        default=40,
        help="Number of dependent autoregressive leads (default: 40)",
    )
    parser.add_argument("--warmup-calls", type=int, default=1)
    parser.add_argument("--forward-flops", type=int, default=FORWARD_FLOPS)
    parser.add_argument("--peak-tflops-per-device", type=float, default=0.0)
    parser.add_argument("--device-count", type=int, default=1)
    parser.add_argument(
        "--trajectory-output",
        type=Path,
        help="Diagnostic-only NetCDF containing every autoregressive lead",
    )
    parser.add_argument("--step-hours", type=int, default=6)
    parser.add_argument(
        "--coverage-dir", type=Path,
        help="Fresh directory for diagnostic-only full device trace; disables performance eligibility",
    )
    parser.add_argument(
        "--coverage-record-shapes", action="store_true",
        help="Opt-in profiler shape retention (may increase memory usage)",
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    if args.coverage_record_shapes and args.coverage_dir is None:
        parser.error("--coverage-record-shapes requires --coverage-dir")
    if args.coverage_dir is not None:
        if args.device_count != 1:
            parser.error("inference coverage currently requires --device-count 1")
        if args.trajectory_output is not None:
            parser.error("coverage and trajectory export require separate runs")
    try:
        args.model_execution_profile = resolve_model_execution_profile(
            args.platform, args.model_execution_profile_name, args.precision
        )
    except ValueError as error:
        parser.error(str(error))
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    with rollout_adapter(args.platform).model_scope(args, GoogleSmallCompatibleModel) as route:
        return _run(args, route)


def _run(args, layernorm_route=None):
    if args.step_hours <= 0:
        raise ValueError("step hours must be positive")
    if not math.isfinite(args.peak_tflops_per_device) or args.peak_tflops_per_device < 0:
        raise ValueError("peak TFLOPS per device must be finite and nonnegative")
    outputs = [args.output, args.report]
    if args.trajectory_output is not None:
        outputs.append(args.trajectory_output)
    input_paths = {
        "config": args.config,
        "weights": args.weights,
        "inputs": args.inputs,
        "rollout_forcings": args.rollout_forcings,
        "target_template": args.target_template,
        **{
            f"stats/{name}": args.stats_dir / name
            for name in REQUIRED_STATS_FILES
        },
    }
    output_paths = {"prediction": args.output, "report": args.report}
    if args.trajectory_output is not None:
        output_paths["trajectory"] = args.trajectory_output
    _require_distinct_paths({**input_paths, **output_paths})
    if args.coverage_dir is not None:
        coverage_root = args.coverage_dir.resolve()
        if coverage_root.exists():
            raise FileExistsError(f"coverage directory must be fresh: {coverage_root}")
        if any(path.resolve().is_relative_to(coverage_root)
               for path in (*input_paths.values(), *output_paths.values())):
            raise ValueError("coverage directory must be separate from inputs and prediction/report")
    if args.output.exists() and not args.overwrite:
        raise FileExistsError(f"output already exists: {args.output}")
    if args.report.exists() and not args.overwrite:
        raise FileExistsError(f"report already exists: {args.report}")
    if (
        args.trajectory_output is not None
        and args.trajectory_output.exists()
        and not args.overwrite
    ):
        raise FileExistsError(
            f"trajectory output already exists: {args.trajectory_output}"
        )
    for path in input_paths.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    source_identities = {
        name: {"path": str(path.resolve()), "sha256": _sha256(path)}
        for name, path in input_paths.items()
    }

    model_execution_profile = args.model_execution_profile
    runtime = resolve_runtime_backend(
        args.device,
        expected_profile=model_execution_profile.runtime_backend,
        registrar=rollout_registrar(args),
    )
    validate_runtime_platform(args.platform, runtime.profile.name)
    if layernorm_route is not None and runtime.flagos.mode != "flaggems":
        raise ValueError("NP-26 LayerNorm routing requires FlagGems")
    fusions = {}
    if runtime.flagos.mode == "flaggems":
        names = os.environ.get("GRAPHCAST_ROLLOUT_FUSIONS", "").split(",") if args.precision == "tf32" else []
        if os.environ.get("GRAPHCAST_FUSE_POST_LAYER_NORM_RESIDUAL", "").strip().lower() in {"1", "true", "yes", "on"}:
            names.append("post_layer_norm_residual")
        fusions = {name: resolve_rollout_fusion(name) for name in names if name}
    runtime_metadata = inference_source_receipt(
        runtime, profile=os.environ.get("GRAPHCAST_INFERENCE_SOURCE_PROFILE"),
        layernorm=args.np26_compat, feedback=args.feedback_mul_2d, fusions=fusions,
        fused_residual="post_layer_norm_residual" in fusions,
    )
    if args.precision == "tf32" and runtime_metadata["registration_source_profile"]:
        rollout_adapter(args.platform).verify_tf32_runtime(runtime_metadata)
    precision_policy = resolve_inference_precision(args.precision)
    float32_math_mode = configure_float32_math(
        precision_policy.fast_float32_math,
        runtime.profile.device_type,
    )
    config = apply_edge_chunk_overrides(
        GoogleSmallConfig.from_yaml(args.config),
        grid2mesh=model_execution_profile.grid2mesh_edge_chunk_size,
        mesh2grid=model_execution_profile.mesh2grid_edge_chunk_size,
    )
    inputs = xr.open_dataset(args.inputs).load()
    forcings = load_rollout_forcings(args.rollout_forcings, args.steps, args.step_hours, platform=args.platform)
    target_template = xr.open_dataset(args.target_template).load()
    stats = load_normalization_stats(args.stats_dir)
    validate_normalization_stats(
        stats,
        inputs=inputs,
        forcings=forcings,
        target_template=target_template,
    )

    model = build_model_for_run(
        config,
        edge_input_projection=model_execution_profile.edge_input_projection,
        mesh2grid_full_grid_fast_path=(
            model_execution_profile.mesh2grid_full_grid_fast_path
        ),
        index_add_execution=model_execution_profile.index_add_execution,
    )
    if fusions:
        model.set_rollout_fusions(fusions)
    model.load_state_dict(
        _select_state_dict(torch.load(args.weights, map_location="cpu")),
        strict=True,
    )
    model.init_graph(
        latitudes=inputs.coords["lat"].values,
        longitudes=inputs.coords["lon"].values,
    )
    model.to(runtime.device)
    model.eval()
    static_index_add_contract = None
    if model_execution_profile.index_add_execution == "prevalidated-static":
        static_index_add_contract = model.prevalidate_static_index_add()
    prepared = prepare_device_rollout(
        inputs,
        target_template,
        forcings,
        config=config,
        stats=stats,
        device=runtime.device,
    )

    reset_peak_memory(runtime)
    static_runtime_evidence: dict[str, Any] = {"status": "not_requested"}
    trajectory_writer = (
        TrajectoryNetCDFWriter(
            args.trajectory_output,
            steps=args.steps,
            step_hours=args.step_hours,
            valid_times=forcings.coords.get("datetime"),
        )
        if args.trajectory_output is not None
        else None
    )
    trajectory_physical_finite = True

    def capture_trajectory(step_index: int, normalized_output: torch.Tensor) -> None:
        nonlocal trajectory_physical_finite
        assert trajectory_writer is not None
        prediction = normalized_output_to_prediction(
            normalized_output, target_template, stats
        )
        trajectory_physical_finite = (
            trajectory_physical_finite and dataset_is_finite(prediction)
        )
        trajectory_writer.append(
            step_index,
            prediction,
        )

    staged_prediction: Path | None = None
    staged_report: Path | None = None
    publication_started = False
    output_backups: dict[Path, Path] = {}
    sources = source_fingerprints(GRAPHCAST_ROOT)
    if rollout_adapter(args.platform).report_cuda_device:
        runtime_metadata["device_name"] = torch.cuda.get_device_name(runtime.device)
    runtime_metadata["torch_version"] = str(torch.__version__)
    coverage = None
    if args.coverage_dir is not None:
        from graphcast_compat.inference_coverage import InferenceCoverage

        coverage = InferenceCoverage(
            args.coverage_dir, device_type=runtime.device.type,
            mode="native" if runtime.flagos.mode == "off" else "flagos",
            runtime=runtime_metadata, record_shapes=args.coverage_record_shapes,
            contract={
                "platform": args.platform, "device": str(runtime.device),
                "steps": args.steps, "step_hours": args.step_hours,
                "warmup_calls": args.warmup_calls, "precision": args.precision,
                "float32_math_mode": float32_math_mode,
                "execution_profile": model_execution_metadata(model, profile=model_execution_profile),
                "inputs": {key: value["sha256"] for key, value in source_identities.items()},
                "source_sha256": sources["project_sha256"],
                "h100_source_sha256": sources["h100_source_sha256"],
                "torch_version": str(torch.__version__),
                "gather_backend": runtime.to_metadata().get("gather_backend"),
                "record_shapes": args.coverage_record_shapes,
            },
        )
    try:
        trajectory_callback = capture_trajectory if trajectory_writer is not None else None
        if static_index_add_contract is None:
            measurement = run_tensor_resident_rollout(
                model,
                prepared,
                steps=args.steps,
                warmup_calls=args.warmup_calls,
                synchronize=lambda: synchronize_runtime(runtime),
                precision_policy=precision_policy,
                device_type=runtime.device.type,
                trajectory_callback=trajectory_callback,
                capture_context=coverage,
                feedback_mul_2d=args.feedback_mul_2d,
            )
        else:
            trusted_scope = (
                nullcontext({"status": "not_applicable_native"})
                if runtime.flagos.mode == "off"
                else use_prevalidated_flaggems_index_add(runtime)
            )
            print(f"RUNNING  rollout={args.steps}  horizon=+{args.steps * args.step_hours}h  "
                  f"warmup={args.warmup_calls}", flush=True)
            with trusted_scope as runtime_evidence:
                measurement = run_tensor_resident_rollout(
                    model,
                    prepared,
                    steps=args.steps,
                    warmup_calls=args.warmup_calls,
                    synchronize=lambda: synchronize_runtime(runtime),
                    precision_policy=precision_policy,
                    device_type=runtime.device.type,
                    trajectory_callback=trajectory_callback,
                    capture_context=coverage,
                    feedback_mul_2d=args.feedback_mul_2d,
                )
            model.verify_static_index_add(static_index_add_contract)
            static_runtime_evidence = runtime_evidence

        try:
            dispatch_audit = require_complete_flaggems_dispatch(runtime)
            dispatch_metadata = dispatch_audit.to_metadata() if dispatch_audit is not None else {"status": "not_requested"}
        except RuntimeError as error:
            if coverage is None:
                raise
            dispatch_metadata = {"status": "incomplete", "error": str(error)}
        prediction = normalized_output_to_prediction(
            measurement.final_output,
            target_template,
            stats,
        )
        prediction = stamp_final_prediction_time(
            prediction, steps=args.steps, step_hours=args.step_hours,
            valid_times=forcings.coords.get("datetime"),
        )
        physical_finite = dataset_is_finite(prediction) and trajectory_physical_finite
        for name, path in input_paths.items():
            if _sha256(path) != source_identities[name]["sha256"]:
                raise RuntimeError(f"runner input changed during inference: {name}")
        staged_prediction = _stage_netcdf(args.output, prediction)
        staged_trajectory = None
        if trajectory_writer is not None:
            staged_trajectory = trajectory_writer.seal()
        metrics = calculate_throughput(
            forward_flops=args.forward_flops,
            steps=args.steps,
            e2e_seconds=measurement.e2e_seconds,
            peak_tflops_per_device=args.peak_tflops_per_device,
            device_count=args.device_count,
        )
        passed = measurement.finite and physical_finite
        performance_eligible = trajectory_writer is None and coverage is None and passed
        report = {
            "schema": "graphcast.operational_rollout.v2",
            "execution_id": str(uuid.uuid4()),
            "status": "passed" if passed else "failed_nonfinite",
            "source": {
                **sources,
                "config": source_identities["config"]["path"],
                "config_sha256": source_identities["config"]["sha256"],
                "weights": source_identities["weights"]["path"],
                "weights_sha256": source_identities["weights"]["sha256"],
                "inputs_sha256": source_identities["inputs"]["sha256"],
                "rollout_forcings_sha256": source_identities["rollout_forcings"][
                    "sha256"
                ],
                "target_template_sha256": source_identities["target_template"][
                    "sha256"
                ],
                "normalization_stats": {
                    name: source_identities[f"stats/{name}"]
                    for name in REQUIRED_STATS_FILES
                },
            },
            "runtime": {
                **runtime_metadata,
                "feedback_mul_2d": args.feedback_mul_2d,
                "layernorm_routing": layernorm_route.metadata() if layernorm_route else None,
                "flaggems_dispatch": dispatch_metadata,
            },
            "precision": precision_metadata(
                precision_policy,
                measurement,
                model=model,
                device_type=runtime.device.type,
                float32_math_mode=float32_math_mode,
            ),
            "workload": {
                "forcing_time_decode": rollout_adapter(args.platform).forcing_time_decode,
                "steps": measurement.steps,
                "step_hours": args.step_hours,
                "warmup_calls": measurement.warmup_calls,
                "warmup_excluded_from_e2e": True,
                "final_output_d2h_included_in_e2e": True,
                "device_count": args.device_count,
                **model_execution_metadata(model, profile=model_execution_profile),
                "static_index_add": (
                    {
                        **static_index_add_contract.to_metadata(),
                        "runtime_trusted_scope": static_runtime_evidence,
                    }
                    if static_index_add_contract is not None
                    else {"status": "not_requested"}
                ),
            },
            "measurement": {
                "e2e_seconds": measurement.e2e_seconds,
                "forward_flops_per_step": args.forward_flops,
                **metrics,
                "peak_tflops_per_device": args.peak_tflops_per_device,
                "normalized_output_finite": measurement.finite,
                "physical_output_finite": physical_finite,
                "finite": passed,
                "memory": memory_text(runtime),
                "performance_eligible": performance_eligible,
            },
            "diagnostics": {
                "trajectory": (
                    str(args.trajectory_output.resolve())
                    if args.trajectory_output is not None
                    else None
                ),
                "all_leads_captured": trajectory_writer is not None,
                "performance_eligible": performance_eligible,
            },
            "artifacts": {
                "publication": "report_terminal_last",
                "prediction": {
                    "path": str(args.output.resolve()),
                    "sha256": _sha256(staged_prediction),
                },
                "trajectory": (
                    {
                        "path": str(args.trajectory_output.resolve()),
                        "sha256": _sha256(staged_trajectory),
                    }
                    if staged_trajectory is not None
                    else None
                ),
            },
            "output": str(args.output.resolve()),
        }
        if source_fingerprints(GRAPHCAST_ROOT) != sources:
            raise RuntimeError("Source changed during rollout")
        if coverage is not None:
            report["diagnostics"]["coverage"] = coverage.finalize(passed=passed)
        if not performance_eligible:
            report["measurement"].update(effective_tflops=None, mfu=None)
        fraction = report["measurement"]["mfu"]
        report["measurement"]["mfu_percent"] = None if fraction is None else 100 * fraction
        staged_report = _stage_json(args.report, report)
        if args.overwrite:
            output_backups = _backup_existing_outputs(outputs)
        publication_started = True
        os.replace(staged_prediction, args.output)
        staged_prediction = None
        if trajectory_writer is not None:
            trajectory_writer.publish()
        os.replace(staged_report, args.report)
        staged_report = None
        obsolete_backups = tuple(output_backups.values())
        output_backups = {}
        for backup in obsolete_backups:
            try:
                backup.unlink(missing_ok=True)
            except OSError:
                pass
    except BaseException:
        if staged_prediction is not None:
            staged_prediction.unlink(missing_ok=True)
        if staged_report is not None:
            staged_report.unlink(missing_ok=True)
        if trajectory_writer is not None:
            trajectory_writer.abort()
        if publication_started:
            for path in outputs:
                path.unlink(missing_ok=True)
            _restore_output_backups(output_backups)
        raise
    print(rollout_summary(report), flush=True)
    print(f"OUTPUT  {args.output}\nREPORT  {args.report}", flush=True)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
