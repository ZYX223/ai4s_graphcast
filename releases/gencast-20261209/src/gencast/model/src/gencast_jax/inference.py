"""Official WeatherNext v0.2 GenCast inference on one H100 or Hygon GPU."""

from __future__ import annotations

import argparse
import gc
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import statistics
import sys
import threading
import time
import traceback
from typing import Any, Mapping

from .attention_runtime import (
    ALLOWED_AV_LAYOUTS,
    ATTENTION_VALUES_AV_LAYOUT,
    bind_triblockdiag_av_layout,
)
from .contract import (
    ContractError,
    EXPECTED_DATASETS,
    EXPECTED_FORCING_VARIABLES,
    EXPECTED_JAX_VERSION,
    EXPECTED_PRESSURE_LEVELS,
    inspect_assets,
    load_json,
    resolve_assets,
    semantic_asset_roles,
    validate_contract,
    verification_failures,
)
from .dpm_solver_runtime import bind_runtime_loop_lower


PROJECT_ROOT = Path(__file__).resolve().parents[2]
VENDOR_ROOT = PROJECT_ROOT / "src/third_party/weathernext"
DEFAULT_CONFIG = PROJECT_ROOT / "configs/gencast/jax_official_v02_era5_0p25deg.json"
DEFAULT_ASSET_MANIFEST = PROJECT_ROOT / "configs/gencast/jax_official_v02_assets.json"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _atomic_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(temporary, path)


def _atomic_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    temporary.write_text(value, encoding="utf-8")
    os.replace(temporary, path)


class Heartbeat:
    def __init__(self, output_dir: Path, interval_seconds: int) -> None:
        self._path = output_dir / "heartbeat.json"
        self._interval = interval_seconds
        self._phase = "initializing"
        self._step = 0
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def start(self) -> None:
        self.write()
        self._thread.start()

    def update(self, phase: str, step: int = 0) -> None:
        with self._lock:
            self._phase = phase
            self._step = step
        self.write()

    def write(self) -> None:
        with self._lock:
            value = {
                "state": "RUNNING",
                "updated_at_utc": _utc_now(),
                "pid": os.getpid(),
                "phase": self._phase,
                "completed_weather_steps": self._step,
            }
        _atomic_json(self._path, value)

    def _loop(self) -> None:
        while not self._stop.wait(self._interval):
            self.write()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=max(1, self._interval + 1))


def _prepare_output(output_dir: Path, overwrite: bool) -> None:
    if output_dir.exists() and not output_dir.is_dir():
        raise ContractError(f"output path is not a directory: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    generated_files = (
        "RUNNING",
        "COMPLETED",
        "FAILED",
        "run_contract.json",
        "environment.json",
        "asset_inventory.json",
        "heartbeat.json",
        "summary.json",
        "failure.json",
    )
    prediction = output_dir / "prediction.zarr"
    existing = [output_dir / name for name in generated_files if (output_dir / name).exists()]
    if prediction.exists():
        existing.append(prediction)
    if existing and not overwrite:
        raise ContractError(
            f"generated run state already exists below {output_dir}; use --overwrite"
        )
    if not overwrite:
        return
    for path in existing:
        if path == prediction:
            if path.is_symlink() or not path.is_dir():
                raise ContractError(f"refusing to replace unsafe Zarr path: {path}")
            shutil.rmtree(path)
        elif path.is_file() and not path.is_symlink():
            path.unlink()
        else:
            raise ContractError(f"refusing to replace unsafe run-state path: {path}")


def _base_run_contract(
    args: argparse.Namespace,
    config: Mapping[str, Any],
    resolved: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    checkpoint_role, data_role = semantic_asset_roles(args.steps)
    return {
        "created_at_utc": _utc_now(),
        "contract_name": config["contract_name"],
        "upstream": config["implementation"],
        "platform": args.platform,
        "visible_device_selector": args.device_id,
        "jax_logical_device_id": 0,
        "logical_device_count": 1,
        "jax_api_version": EXPECTED_JAX_VERSION,
        "jax_default_matmul_precision": args.matmul_precision,
        "parameter_binding": {
            "mode": args.parameter_binding,
            "device_put_once": args.parameter_binding == "dynamic",
        },
        "dpm_solver_loop_lower": {
            "binding": args.dpm_loop_lower_binding,
            "value": 0,
            "dtype": "int32",
            "vendor_source_modified": False,
        },
        "model": config["model"],
        "rollout": {
            "steps": args.steps,
            "diagnostic": args.steps == 3,
            "step_hours": 12,
            "ensemble_members": 1,
            "seed": args.seed,
            "ensemble_member_index": 0,
            "rng_scheme": "fold_in(PRNGKey(seed), ensemble_member_index=0)",
            "state_residency": args.rollout_state_residency,
        },
        "gpu_attention": {
            "attention_type": "triblockdiag_mha",
            "mask_type": "full",
            "av_layout": args.hygon_xf32_av_layout,
            "mandatory": True,
        },
        "assets": {
            "root": str(args.asset_root.resolve()),
            "checkpoint": resolved[checkpoint_role]["path"],
            "dataset": resolved[data_role]["path"],
            "statistics": {
                role: record["path"]
                for role, record in resolved.items()
                if role not in {checkpoint_role, data_role}
            },
            "verification": args.verify_assets,
        },
        "output": {
            "directory": str(args.output_dir.resolve()),
            "prediction": str((args.output_dir / "prediction.zarr").resolve()),
            "format": "zarr_v2",
        },
        "timing_scope": {
            "jit_compile": "lower+compile before the rollout",
            "first_step_compute": "first compiled call through block_until_ready",
            "steady_step_compute": "steps 2..N through block_until_ready",
            "state_h2d": (
                "explicit host-state inputs/targets/forcings transfer before compute"
            ),
            "state_d2h": (
                "host-state prediction transfer inside the predictor wrapper; "
                "zero for device-state rollout"
            ),
            "d2h_and_zarr_io": "recorded separately from compute",
        },
        "dry_run": args.dry_run,
    }


def _assert_vendor_import(graphcast_module: Any) -> Path:
    source = Path(graphcast_module.__file__).resolve().parent
    expected = (VENDOR_ROOT / "graphcast").resolve()
    if source != expected:
        raise RuntimeError(
            f"graphcast import resolved to {source}; pinned source must be {expected}"
        )
    return source


def _validate_loaded_contract(
    example_batch: Any,
    checkpoint_value: Any,
    official_task: Any,
    atmospheric_target_variables: tuple[str, ...],
) -> None:
    model = checkpoint_value.task_config
    task_fields = (
        "input_variables",
        "target_variables",
        "forcing_variables",
        "pressure_levels",
        "input_duration",
    )
    mismatched_task = {}
    for field in task_fields:
        actual = getattr(model, field)
        expected = getattr(official_task, field)
        if field != "input_duration":
            actual = tuple(actual)
            expected = tuple(expected)
        else:
            actual = str(actual)
            expected = str(expected)
        if actual != expected:
            mismatched_task[field] = {"actual": actual, "expected": expected}
    if mismatched_task:
        raise ContractError(
            f"checkpoint task differs from official GenCast TASK: {mismatched_task}"
        )

    levels = tuple(int(value) for value in model.pressure_levels)
    atmospheric_names = set(atmospheric_target_variables)
    atmospheric = len(set(model.target_variables) & atmospheric_names)
    surface = len(set(model.target_variables) - atmospheric_names)
    output_channels = surface + atmospheric * len(levels)
    if output_channels != 84:
        raise ContractError(f"checkpoint produces {output_channels} channels, expected 84")

    sizes = example_batch.sizes
    expected_sizes = {
        "batch": 1,
        "time": 3,
        "lat": 721,
        "lon": 1440,
        "level": 13,
    }
    mismatches = {
        name: {"actual": sizes.get(name), "expected": expected}
        for name, expected in expected_sizes.items()
        if sizes.get(name) != expected
    }
    if mismatches:
        raise ContractError(f"official ERA5 dataset dimensions do not match: {mismatches}")
    observed_levels = tuple(int(value) for value in example_batch["level"].values)
    if observed_levels != EXPECTED_PRESSURE_LEVELS:
        raise ContractError(f"ERA5 dataset pressure levels are {observed_levels}")


def _build_future_template_and_forcings(
    *,
    example_batch: Any,
    one_step_targets: Any,
    one_step_forcings: Any,
    task_config: Any,
    steps: int,
    data_utils_module: Any,
    rollout_module: Any,
) -> tuple[Any, Any]:
    """Extend the official one-step schema and derive future time forcings."""
    import numpy as np
    import xarray

    if example_batch.sizes.get("time") != 3:
        raise ContractError("the compact ERA5 case must contain two inputs and one target")
    if one_step_targets.sizes.get("time") != 1:
        raise ContractError("the compact ERA5 case did not produce one target template")
    if "datetime" not in example_batch.coords:
        raise ContractError("the compact ERA5 case has no absolute datetime coordinate")

    target_step = np.asarray(one_step_targets.coords["time"].data)[0]
    expected_step = np.timedelta64(12, "h")
    if target_step != expected_step:
        raise ContractError(f"one-step target lead is {target_step}, expected 12 hours")

    # The final record in steps-01 is the real t0+12h target.  Therefore t0 is
    # exactly one model step earlier.  Xarray broadcasting preserves a batch
    # axis, when present, while adding the new future time axis.
    target_datetime = example_batch.coords["datetime"].isel(time=-1)
    forecast_reference_datetime = target_datetime - expected_step
    lead_times = (np.arange(steps, dtype=np.int64) + 1) * expected_step
    lead_time_coord = xarray.DataArray(
        lead_times,
        dims=("time",),
        coords={"time": lead_times},
    )
    future_datetime = forecast_reference_datetime + lead_time_coord
    future_datetime = future_datetime.transpose(
        *(forecast_reference_datetime.dims + ("time",))
    )

    targets_template = rollout_module.extend_targets_template(
        one_step_targets, required_num_steps=steps
    ).assign_coords(datetime=future_datetime)

    forcing_coords: dict[str, Any] = {
        "time": targets_template.coords["time"],
        "datetime": future_datetime,
        "lon": example_batch.coords["lon"],
    }
    for dimension in forecast_reference_datetime.dims:
        if dimension in example_batch.coords:
            forcing_coords[dimension] = example_batch.coords[dimension]
    forcing_source = xarray.Dataset(coords=forcing_coords)
    data_utils_module.add_derived_vars(forcing_source)
    forcing_names = tuple(task_config.forcing_variables)
    if forcing_names != EXPECTED_FORCING_VARIABLES:
        raise ContractError(
            f"GenCast forcings are {forcing_names}, expected "
            f"{EXPECTED_FORCING_VARIABLES}"
        )
    missing = set(forcing_names) - set(forcing_source.data_vars)
    if missing:
        raise ContractError(f"future forcing generation missed variables: {sorted(missing)}")
    forcings = forcing_source[list(forcing_names)]

    if tuple(forcings.data_vars) != forcing_names:
        raise ContractError("future forcing variables changed order")
    if forcings.sizes.get("time") != steps:
        raise ContractError("future forcing time axis has the wrong length")
    if not np.array_equal(forcings.coords["time"], targets_template.coords["time"]):
        raise ContractError("future forcing and target lead times differ")
    for name in forcing_names:
        if not np.isfinite(np.asarray(forcings[name].data)).all():
            raise ContractError(f"future forcing contains non-finite values: {name}")

    # This locks the generated calendar features to the official extraction at
    # the one real target time before extrapolating the same official formulas.
    try:
        xarray.testing.assert_allclose(
            forcings.isel(time=slice(0, 1)).drop_vars("datetime"),
            one_step_forcings,
        )
    except AssertionError as error:
        raise ContractError(
            "generated t0+12h forcings differ from official steps-01 forcings"
        ) from error
    return targets_template, forcings


def _prepare_rollout_compile_exemplar(
    *, inputs: Any, targets_template: Any, forcings: Any
) -> tuple[Any, Any, Any]:
    """Reproduce the official rollout's first-call dataset preprocessing."""
    import xarray

    compile_inputs = xarray.Dataset(inputs)
    compile_targets = xarray.Dataset(targets_template)
    compile_forcings = xarray.Dataset(forcings)
    for dataset in (compile_inputs, compile_targets, compile_forcings):
        if "datetime" in dataset.coords:
            del dataset.coords["datetime"]

    first_time = compile_targets.time.isel(time=slice(0, 1))
    first_targets = (
        compile_targets.isel(time=slice(0, 1))
        .assign_coords(time=first_time)
        .compute()
    )
    first_forcings = (
        compile_forcings.isel(time=slice(0, 1))
        .assign_coords(time=first_time)
        .compute()
    )
    return compile_inputs, first_targets, first_forcings


def _prepare_forward_parameter_binding(
    *, jax_module: Any, apply_fn: Any, params: Any, state: Any, mode: str
) -> tuple[Any, tuple[Any, ...]]:
    """Build a closed or dynamic-parameter jitted forward callable."""
    if mode == "closed":
        jitted = jax_module.jit(
            lambda rng, inputs, targets, forcings, *runtime_args: apply_fn(
                params, state, rng, inputs, targets, forcings, *runtime_args
            )[0]
        )
        return jitted, ()
    if mode != "dynamic":
        raise ContractError(f"unsupported parameter binding: {mode}")

    device_params = jax_module.device_put(params)
    device_state = jax_module.device_put(state)
    for leaf in jax_module.tree_util.tree_leaves((device_params, device_state)):
        if hasattr(leaf, "block_until_ready"):
            leaf.block_until_ready()
    jitted = jax_module.jit(
        lambda dynamic_params, dynamic_state, rng, inputs, targets, forcings,
        *runtime_args: apply_fn(
            dynamic_params,
            dynamic_state,
            rng,
            inputs,
            targets,
            forcings,
            *runtime_args,
        )[0]
    )
    return jitted, (device_params, device_state)


def _block_prediction(prediction: Any, jax_module: Any) -> int:
    """Wait for every device buffer hidden below the xarray wrappers."""
    blocked_buffers = 0
    for leaf in jax_module.tree_util.tree_leaves(prediction):
        block_until_ready = getattr(leaf, "block_until_ready", None)
        if callable(block_until_ready):
            block_until_ready()
            blocked_buffers += 1
    return blocked_buffers


def _release_device_buffers(value: Any, jax_module: Any) -> dict[str, Any]:
    """Explicitly retire unique concrete buffers after their host copy."""
    unique_leaves: dict[int, Any] = {}
    for leaf in jax_module.tree_util.tree_leaves(value):
        if callable(getattr(leaf, "block_until_ready", None)):
            unique_leaves.setdefault(id(leaf), leaf)

    explicitly_deleted = 0
    for leaf in unique_leaves.values():
        delete = getattr(leaf, "delete", None)
        if not callable(delete):
            continue
        delete()
        explicitly_deleted += 1
        is_deleted = getattr(leaf, "is_deleted", None)
        if callable(is_deleted) and not is_deleted():
            raise RuntimeError("JAX step buffer was not deleted")
    return {
        "device_buffers_seen": len(unique_leaves),
        "device_buffers_explicitly_deleted": explicitly_deleted,
    }


class _HostStatePredictorBridge:
    """Return host predictions so the official generator feeds back host state.

    The wrapped callable remains the already-compiled official predictor. This
    bridge changes only where the chunk-boundary state lives: it synchronizes
    the prediction, copies it to host, and retires its device buffers before
    the vendored generator calls its unchanged ``_get_next_inputs`` helper.
    """

    def __init__(self, predictor: Any, jax_module: Any) -> None:
        self._predictor = predictor
        self._jax = jax_module
        self._pending_timing: dict[str, Any] | None = None

    def __call__(
        self, *, rng: Any, inputs: Any, targets_template: Any, forcings: Any
    ) -> Any:
        if self._pending_timing is not None:
            raise RuntimeError("host-state predictor timing was not consumed")

        incoming_device_buffers = sum(
            callable(getattr(leaf, "block_until_ready", None))
            for leaf in self._jax.tree_util.tree_leaves(inputs)
        )
        if incoming_device_buffers:
            raise RuntimeError(
                "host-state rollout received device-resident feedback inputs"
            )
        h2d_start = time.perf_counter()
        device_inputs, device_targets, device_forcings = (
            self._jax.tree_util.tree_map(
                self._jax.device_put,
                (inputs, targets_template, forcings),
            )
        )
        blocked_h2d_buffers = _block_prediction(
            (device_inputs, device_targets, device_forcings), self._jax
        )
        state_h2d_seconds = time.perf_counter() - h2d_start
        if blocked_h2d_buffers == 0:
            raise RuntimeError("host-state inputs produced no device buffers")

        compute_start = time.perf_counter()
        device_prediction = self._predictor(
            rng=rng,
            inputs=device_inputs,
            targets_template=device_targets,
            forcings=device_forcings,
        )
        blocked_buffers = _block_prediction(device_prediction, self._jax)
        kernel_compute_seconds = time.perf_counter() - compute_start
        if blocked_buffers == 0:
            raise RuntimeError("host-state predictor produced no device buffers")

        d2h_start = time.perf_counter()
        host_prediction = self._jax.device_get(device_prediction)
        state_d2h_seconds = time.perf_counter() - d2h_start

        release_start = time.perf_counter()
        release = _release_device_buffers(
            (device_inputs, device_targets, device_forcings, device_prediction),
            self._jax,
        )
        del device_inputs, device_targets, device_forcings, device_prediction
        gc.collect()
        release_seconds = time.perf_counter() - release_start

        self._pending_timing = {
            "kernel_compute_seconds": kernel_compute_seconds,
            "state_h2d_seconds": state_h2d_seconds,
            "state_d2h_seconds": state_d2h_seconds,
            "device_buffer_release_seconds": release_seconds,
            "blocked_device_buffers": blocked_buffers,
            "blocked_h2d_buffers": blocked_h2d_buffers,
            "incoming_state_device_buffers": incoming_device_buffers,
            **release,
        }
        return host_prediction

    def pop_timing(self) -> dict[str, Any]:
        if self._pending_timing is None:
            raise RuntimeError("host-state predictor produced no timing record")
        timing = self._pending_timing
        self._pending_timing = None
        return timing


def _validate_host_prediction(prediction: Any) -> dict[str, Any]:
    import numpy as np

    nan_counts: dict[str, int] = {}
    for name, variable in prediction.data_vars.items():
        values = np.asarray(variable.values)
        if not np.issubdtype(values.dtype, np.floating):
            continue
        if np.isinf(values).any():
            raise FloatingPointError(f"prediction variable contains infinity: {name}")
        nan_count = int(np.isnan(values).sum())
        nan_counts[name] = nan_count
        if nan_count and name != "sea_surface_temperature":
            raise FloatingPointError(f"prediction variable contains NaN: {name}")
    return {"nan_counts": nan_counts}


def _zarr_encoding(dataset: Any) -> dict[str, dict[str, tuple[int, ...]]]:
    encoding: dict[str, dict[str, tuple[int, ...]]] = {}
    for name, variable in dataset.data_vars.items():
        chunks = []
        for dimension, size in zip(variable.dims, variable.shape):
            if dimension in {"time", "batch", "sample"}:
                chunks.append(1)
            elif dimension == "lat":
                chunks.append(min(180, size))
            elif dimension == "lon":
                chunks.append(min(360, size))
            else:
                chunks.append(size)
        encoding[name] = {"chunks": tuple(chunks)}
    return encoding


def _prepare_prediction_zarr_chunk(dataset: Any) -> Any:
    """Pin the non-index datetime coordinate to one CF encoding for appends."""
    import numpy as np

    if "datetime" not in dataset.coords:
        raise ContractError("prediction chunk has no absolute datetime coordinate")
    coordinate = dataset.coords["datetime"]
    values = np.asarray(coordinate.values)
    if not np.issubdtype(values.dtype, np.datetime64):
        raise ContractError(
            f"prediction datetime has dtype {values.dtype}, expected datetime64"
        )
    values_ns = values.astype("datetime64[ns]")
    if np.isnat(values_ns).any():
        raise ContractError("prediction datetime contains NaT")
    nanoseconds_per_hour = 60 * 60 * 1_000_000_000
    if (values_ns.astype(np.int64) % nanoseconds_per_hour != 0).any():
        raise ContractError("prediction datetime is not aligned to an exact hour")

    # ``datetime`` is a two-dimensional auxiliary coordinate, not the append
    # index.  Without an explicit encoding xarray independently chooses days
    # or hours for each one-step append, while Zarr retains the first chunk's
    # metadata.  Pinning one epoch and unit makes every appended raw value use
    # the same scale and still decodes normally through xarray.
    prepared = dataset.copy(deep=False)
    prepared.coords["datetime"].encoding = {
        "units": "hours since 1970-01-01 00:00:00",
        "calendar": "proleptic_gregorian",
        "dtype": "int64",
    }
    return prepared


def _run_inference(
    args: argparse.Namespace,
    run_contract: Mapping[str, Any],
    heartbeat: Heartbeat,
) -> dict[str, Any]:
    # This is intentionally repeated even though the launcher sets PYTHONPATH:
    # a direct module invocation must still make the pinned source win.
    vendor = str(VENDOR_ROOT)
    if sys.path[0] != vendor:
        sys.path.insert(0, vendor)

    import dataclasses
    import haiku as hk
    import jax
    import jaxlib
    import numpy as np
    import xarray
    import zarr

    import graphcast
    from graphcast import checkpoint
    from graphcast import data_utils
    from graphcast import dpm_solver_plus_plus_2s
    from graphcast import gencast
    from graphcast import nan_cleaning
    from graphcast import normalization
    from graphcast import rollout
    from graphcast import sparse_transformer

    graphcast_source = _assert_vendor_import(graphcast)
    if jax.__version__.split("+", 1)[0] != EXPECTED_JAX_VERSION:
        raise RuntimeError(f"JAX API must be 0.4.34, got {jax.__version__}")
    if jaxlib.__version__.split("+", 1)[0] != EXPECTED_JAX_VERSION:
        raise RuntimeError(f"jaxlib API must be 0.4.34, got {jaxlib.__version__}")
    devices = jax.local_devices()
    if len(devices) != 1 or devices[0].platform == "cpu":
        raise RuntimeError(f"one accelerator must be visible, got {devices}")

    environment = {
        "created_at_utc": _utc_now(),
        "python": sys.version,
        "jax": jax.__version__,
        "jaxlib": jaxlib.__version__,
        "backend": jax.default_backend(),
        "devices": [str(device) for device in devices],
        "device_kind": getattr(devices[0], "device_kind", None),
        "graphcast_source": str(graphcast_source),
        "gencast_source": str(Path(gencast.__file__).resolve()),
        "attention": run_contract["gpu_attention"],
        "rocblas_math_mode": os.environ.get("ROCBLAS_MATH_MODE"),
        "parameter_binding": run_contract["parameter_binding"],
        "rollout_state_residency": args.rollout_state_residency,
        "jax_default_matmul_precision": str(
            jax.config.jax_default_matmul_precision
        ),
    }
    _atomic_json(args.output_dir / "environment.json", environment)

    checkpoint_path = Path(run_contract["assets"]["checkpoint"])
    dataset_path = Path(run_contract["assets"]["dataset"])
    if checkpoint_path.name != "GenCast 0p25deg <2019.npz":
        raise ContractError(f"wrong checkpoint selected: {checkpoint_path.name}")
    if dataset_path.name != EXPECTED_DATASETS[args.steps]:
        raise ContractError(f"wrong ERA5 dataset selected: {dataset_path.name}")

    total_start = time.perf_counter()
    heartbeat.update("loading_checkpoint")
    with checkpoint_path.open("rb") as handle:
        checkpoint_value = checkpoint.load(handle, gencast.CheckPoint)

    heartbeat.update("loading_era5_dataset")
    data_start = time.perf_counter()
    example_batch = xarray.load_dataset(dataset_path).compute()
    data_load_seconds = time.perf_counter() - data_start
    _validate_loaded_contract(
        example_batch,
        checkpoint_value,
        gencast.TASK,
        tuple(gencast.graphcast.TARGET_ATMOSPHERIC_VARS),
    )

    heartbeat.update("loading_statistics")
    stats = run_contract["assets"]["statistics"]
    diffs_stddev_by_level = xarray.load_dataset(stats["diffs_stddev_by_level"]).compute()
    mean_by_level = xarray.load_dataset(stats["mean_by_level"]).compute()
    min_by_level = xarray.load_dataset(stats["min_by_level"]).compute()
    stddev_by_level = xarray.load_dataset(stats["stddev_by_level"]).compute()

    heartbeat.update("extracting_inputs_targets_forcings")
    eval_inputs, one_step_targets, one_step_forcings = (
        data_utils.extract_inputs_targets_forcings(
            example_batch,
            target_lead_times="12h",
            **dataclasses.asdict(checkpoint_value.task_config),
        )
    )
    if eval_inputs.sizes.get("time") != 2:
        raise ContractError(
            f"extracted {eval_inputs.sizes.get('time')} input frames, expected 2"
        )
    eval_targets, eval_forcings = _build_future_template_and_forcings(
        example_batch=example_batch,
        one_step_targets=one_step_targets,
        one_step_forcings=one_step_forcings,
        task_config=checkpoint_value.task_config,
        steps=args.steps,
        data_utils_module=data_utils,
        rollout_module=rollout,
    )
    if eval_targets.sizes.get("time") != args.steps:
        raise ContractError(
            f"built {eval_targets.sizes.get('time')} targets, expected {args.steps}"
        )

    params = checkpoint_value.params
    state: dict[str, Any] = {}
    task_config = checkpoint_value.task_config
    sampler_config = checkpoint_value.sampler_config
    noise_config = checkpoint_value.noise_config
    noise_encoder_config = checkpoint_value.noise_encoder_config
    architecture = checkpoint_value.denoiser_architecture_config
    architecture.sparse_transformer_config.attention_type = "triblockdiag_mha"
    architecture.sparse_transformer_config.mask_type = "full"
    if architecture.sparse_transformer_config.attention_type != "triblockdiag_mha":
        raise ContractError("GPU attention override was not applied")
    if architecture.sparse_transformer_config.mask_type != "full":
        raise ContractError("GPU mask override was not applied")

    def construct_predictor() -> Any:
        predictor = gencast.GenCast(
            sampler_config=sampler_config,
            task_config=task_config,
            denoiser_architecture_config=architecture,
            noise_config=noise_config,
            noise_encoder_config=noise_encoder_config,
        )
        predictor = normalization.InputsAndResiduals(
            predictor,
            diffs_stddev_by_level=diffs_stddev_by_level,
            mean_by_level=mean_by_level,
            stddev_by_level=stddev_by_level,
        )
        return nan_cleaning.NaNCleaner(
            predictor=predictor,
            reintroduce_nans=True,
            fill_value=min_by_level,
            var_to_clean="sea_surface_temperature",
        )

    if args.dpm_loop_lower_binding == "dynamic":
        @hk.transform_with_state
        def run_forward(
            inputs: Any,
            targets_template: Any,
            forcings: Any,
            dpm_loop_lower: Any,
        ) -> Any:
            with bind_runtime_loop_lower(
                dpm_solver_plus_plus_2s, dpm_loop_lower
            ):
                return construct_predictor()(
                    inputs,
                    targets_template=targets_template,
                    forcings=forcings,
                )

        # This stays an ordinary dynamic JAX argument.  It is deliberately not
        # a static_argnum and is supplied again to every compiled invocation.
        dpm_runtime_args = (np.int32(0),)
    else:
        @hk.transform_with_state
        def run_forward(
            inputs: Any, targets_template: Any, forcings: Any
        ) -> Any:
            return construct_predictor()(
                inputs,
                targets_template=targets_template,
                forcings=forcings,
            )

        dpm_runtime_args = ()

    parameter_binding_start = time.perf_counter()
    run_forward_jitted, bound_parameter_args = _prepare_forward_parameter_binding(
        jax_module=jax,
        apply_fn=run_forward.apply,
        params=params,
        state=state,
        mode=args.parameter_binding,
    )
    parameter_device_put_seconds = (
        time.perf_counter() - parameter_binding_start
        if args.parameter_binding == "dynamic"
        else None
    )
    compile_inputs, first_targets, first_forcings = (
        _prepare_rollout_compile_exemplar(
            inputs=eval_inputs,
            targets_template=eval_targets * np.nan,
            forcings=eval_forcings,
        )
    )
    member_rng = jax.random.fold_in(jax.random.PRNGKey(args.seed), 0)
    _, first_call_rng = jax.random.split(member_rng)

    heartbeat.update("jit_compiling")
    compile_start = time.perf_counter()
    with bind_triblockdiag_av_layout(
        sparse_transformer,
        layout=args.hygon_xf32_av_layout,
    ):
        compiled_forward = run_forward_jitted.lower(
            *bound_parameter_args,
            first_call_rng,
            compile_inputs,
            first_targets,
            first_forcings,
            *dpm_runtime_args,
        ).compile()
    jit_compile_seconds = time.perf_counter() - compile_start

    def compiled_predictor_device(
        *, rng: Any, inputs: Any, targets_template: Any, forcings: Any
    ) -> Any:
        return compiled_forward(
            *bound_parameter_args,
            rng,
            inputs,
            targets_template,
            forcings,
            *dpm_runtime_args,
        )

    host_state_bridge: _HostStatePredictorBridge | None = None
    if args.rollout_state_residency == "host":
        host_state_bridge = _HostStatePredictorBridge(
            compiled_predictor_device, jax
        )
        compiled_predictor = host_state_bridge
    else:
        compiled_predictor = compiled_predictor_device

    heartbeat.update("rollout", 0)
    generator = rollout.chunked_prediction_generator(
        predictor_fn=compiled_predictor,
        rng=member_rng,
        inputs=eval_inputs,
        targets_template=eval_targets * np.nan,
        forcings=eval_forcings,
        num_steps_per_chunk=1,
        verbose=True,
    )
    prediction_path = args.output_dir / "prediction.zarr"
    step_records: list[dict[str, Any]] = []
    first_step_seconds: float | None = None
    steady_seconds: list[float] = []
    for step in range(1, args.steps + 1):
        rollout_step_start = time.perf_counter()
        prediction = next(generator)
        if host_state_bridge is None:
            _block_prediction(prediction, jax)
            compute_seconds = time.perf_counter() - rollout_step_start
            d2h_start = time.perf_counter()
            host_prediction = jax.device_get(prediction)
            d2h_seconds = time.perf_counter() - d2h_start
            bridge_timing: dict[str, Any] = {
                "kernel_compute_seconds": compute_seconds,
                "state_h2d_seconds": 0.0,
                "state_d2h_seconds": 0.0,
                "device_buffer_release_seconds": 0.0,
            }
        else:
            bridge_timing = host_state_bridge.pop_timing()
            compute_seconds = bridge_timing["kernel_compute_seconds"]
            d2h_seconds = bridge_timing["state_d2h_seconds"]
            host_prediction = prediction
        rollout_step_seconds = time.perf_counter() - rollout_step_start
        validation = _validate_host_prediction(host_prediction)
        host_prediction = host_prediction.expand_dims(sample=[0])
        host_prediction = _prepare_prediction_zarr_chunk(host_prediction)

        io_start = time.perf_counter()
        if step == 1:
            host_prediction.to_zarr(
                prediction_path,
                mode="w",
                consolidated=False,
                encoding=_zarr_encoding(host_prediction),
                zarr_version=2,
            )
            first_step_seconds = compute_seconds
        else:
            host_prediction.to_zarr(
                prediction_path,
                mode="a",
                append_dim="time",
                consolidated=False,
                zarr_version=2,
            )
            steady_seconds.append(compute_seconds)
        zarr_io_seconds = time.perf_counter() - io_start

        record = {
            "weather_step": step,
            "lead_hours": step * 12,
            "compute_seconds": compute_seconds,
            "d2h_seconds": d2h_seconds,
            "rollout_step_seconds": rollout_step_seconds,
            "kernel_compute_seconds": bridge_timing["kernel_compute_seconds"],
            "state_h2d_seconds": bridge_timing["state_h2d_seconds"],
            "state_d2h_seconds": bridge_timing["state_d2h_seconds"],
            "device_buffer_release_seconds": bridge_timing[
                "device_buffer_release_seconds"
            ],
            "zarr_io_seconds": zarr_io_seconds,
            **validation,
        }
        for name in (
            "blocked_device_buffers",
            "blocked_h2d_buffers",
            "incoming_state_device_buffers",
            "device_buffers_seen",
            "device_buffers_explicitly_deleted",
        ):
            if name in bridge_timing:
                record[name] = bridge_timing[name]
        step_records.append(record)
        print(json.dumps({"event": "weather_step_complete", **record}, sort_keys=True))
        heartbeat.update("rollout", step)
        del prediction, host_prediction

    try:
        next(generator)
    except StopIteration:
        pass
    else:
        raise RuntimeError("rollout generated more weather steps than requested")
    zarr.consolidate_metadata(str(prediction_path))
    total_seconds = time.perf_counter() - total_start
    return {
        "status": "COMPLETED",
        "completed_at_utc": _utc_now(),
        "platform": args.platform,
        "steps": args.steps,
        "step_hours": 12,
        "ensemble_members": 1,
        "seed": args.seed,
        "parameter_binding": args.parameter_binding,
        "rollout_state_residency": args.rollout_state_residency,
        "dpm_solver_loop_lower": {
            "binding": args.dpm_loop_lower_binding,
            "value": 0,
            "dtype": "int32",
        },
        "prediction_zarr": str(prediction_path.resolve()),
        "timing_seconds": {
            "data_load": data_load_seconds,
            "parameter_device_put": parameter_device_put_seconds,
            "jit_compile": jit_compile_seconds,
            "first_step_compute": first_step_seconds,
            "steady_step_compute_total": sum(steady_seconds),
            "steady_step_compute_mean": (
                statistics.fmean(steady_seconds) if steady_seconds else None
            ),
            "steady_step_compute_median": (
                statistics.median(steady_seconds) if steady_seconds else None
            ),
            "d2h_total": sum(record["d2h_seconds"] for record in step_records),
            "state_h2d_total": sum(
                record["state_h2d_seconds"] for record in step_records
            ),
            "state_d2h_total": sum(
                record["state_d2h_seconds"] for record in step_records
            ),
            "device_buffer_release_total": sum(
                record["device_buffer_release_seconds"]
                for record in step_records
            ),
            "rollout_step_total": sum(
                record["rollout_step_seconds"] for record in step_records
            ),
            "zarr_io_total": sum(
                record["zarr_io_seconds"] for record in step_records
            ),
            "end_to_end_after_import": total_seconds,
        },
        "step_records": step_records,
        "environment": environment,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--platform", choices=("h100", "hygon"), required=True)
    parser.add_argument("--device-id", type=int, default=0)
    parser.add_argument("--asset-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--steps", type=int, choices=(1, 3, 30), required=True)
    parser.add_argument("--seed", type=int, default=20260828)
    parser.add_argument(
        "--matmul-precision",
        choices=("default", "highest", "tensorfloat32"),
        default="highest",
    )
    parser.add_argument(
        "--parameter-binding", choices=("closed", "dynamic"), default="closed"
    )
    parser.add_argument(
        "--dpm-loop-lower-binding",
        choices=("static", "dynamic"),
        default="static",
        help=(
            "bind the official DPM fori_loop lower bound as its original "
            "Python constant or as an explicit runtime int32 scalar"
        ),
    )
    parser.add_argument(
        "--rollout-state-residency",
        choices=("device", "host"),
        default="device",
        help=(
            "keep chunk-boundary feedback state on device, or copy each "
            "prediction to host before feedback (host is Hygon-only)"
        ),
    )
    parser.add_argument(
        "--hygon-xf32-av-layout",
        choices=ALLOWED_AV_LAYOUTS,
        default="upstream",
        help=(
            "keep the pinned upstream AV einsum, or use its equivalent "
            "attention-values GEMM orientation for Hygon rocBLAS XF32"
        ),
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument(
        "--asset-manifest", type=Path, default=DEFAULT_ASSET_MANIFEST
    )
    parser.add_argument(
        "--verify-assets", choices=("none", "size", "md5"), default="none"
    )
    parser.add_argument("--heartbeat-seconds", type=int, default=60)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    os.environ["JAX_DEFAULT_MATMUL_PRECISION"] = args.matmul_precision
    if args.hygon_xf32_av_layout == ATTENTION_VALUES_AV_LAYOUT:
        if args.platform != "hygon" or args.matmul_precision != "tensorfloat32":
            raise ContractError(
                "attention_values AV layout requires Hygon tensorfloat32"
            )
        existing_math_mode = os.environ.get("ROCBLAS_MATH_MODE")
        if existing_math_mode not in (None, "1"):
            raise ContractError(
                "attention_values AV layout requires ROCBLAS_MATH_MODE=1, "
                f"got {existing_math_mode!r}"
            )
        os.environ["ROCBLAS_MATH_MODE"] = "1"
    elif args.platform == "hygon":
        # Keep the formal Hygon FP32/upstream case isolated from a caller's
        # process-level rocBLAS XF32 setting.  This runs before JAX imports.
        os.environ.pop("ROCBLAS_MATH_MODE", None)
    if args.rollout_state_residency == "host" and args.platform != "hygon":
        raise ContractError("host rollout state residency is supported only on Hygon")
    if args.device_id < 0 or args.seed < 0:
        raise ContractError("device ID and seed must be non-negative")
    if args.heartbeat_seconds < 5:
        raise ContractError("heartbeat interval must be at least 5 seconds")
    config = load_json(args.config)
    validate_contract(config)
    manifest = load_json(args.asset_manifest)
    resolved = resolve_assets(args.asset_root, manifest, args.steps)
    inventory = inspect_assets(resolved, args.verify_assets)
    failures = verification_failures(inventory, args.verify_assets)
    run_contract = _base_run_contract(args, config, resolved)
    dry_report = {
        "run_contract": run_contract,
        "asset_inventory": inventory,
        "verification_failures": failures,
    }
    if args.dry_run:
        print(json.dumps(dry_report, indent=2, sort_keys=True))
        return 0
    if failures:
        raise ContractError(f"required asset verification failed: {failures}")

    _prepare_output(args.output_dir, args.overwrite)
    _atomic_json(args.output_dir / "run_contract.json", run_contract)
    _atomic_json(args.output_dir / "asset_inventory.json", inventory)
    _atomic_text(
        args.output_dir / "RUNNING",
        f"state=RUNNING\nstarted_at_utc={_utc_now()}\npid={os.getpid()}\n",
    )
    heartbeat = Heartbeat(args.output_dir, args.heartbeat_seconds)
    heartbeat.start()
    try:
        summary = _run_inference(args, run_contract, heartbeat)
    except BaseException as error:
        failure = {
            "state": "FAILED",
            "failed_at_utc": _utc_now(),
            "error_type": type(error).__name__,
            "error": str(error),
            "traceback": traceback.format_exc(),
        }
        _atomic_json(args.output_dir / "failure.json", failure)
        _atomic_text(
            args.output_dir / "FAILED",
            f"state=FAILED\nfailed_at_utc={failure['failed_at_utc']}\n"
            f"error_type={failure['error_type']}\nerror={failure['error']}\n",
        )
        raise
    else:
        _atomic_json(args.output_dir / "summary.json", summary)
        _atomic_text(
            args.output_dir / "COMPLETED",
            f"state=COMPLETED\ncompleted_at_utc={summary['completed_at_utc']}\n"
            f"steps={args.steps}\nseed={args.seed}\n",
        )
        return 0
    finally:
        heartbeat.stop()
        running = args.output_dir / "RUNNING"
        if running.is_file() and not running.is_symlink():
            running.unlink()


if __name__ == "__main__":
    raise SystemExit(main())
