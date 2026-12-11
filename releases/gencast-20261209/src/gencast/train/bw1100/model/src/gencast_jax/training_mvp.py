"""Minimal, reproducible GenCast v0.2 single-device training gate.

This entry deliberately reuses the pinned WeatherNext ``GenCast.loss`` path.
It is a continuation-training engineering gate from the published ERA5
checkpoint, not a reproduction of DeepMind's unpublished full training run.
The model, normalization, data extraction, noise distribution, and weighted
loss remain the official v0.2 implementation.  Only the optimizer and the
small update budget are project-owned provisional choices.

The timed interval is one already-compiled, device-resident optimizer update:
forward loss + backward + AdamW update + the reductions used to report gradient
and update norms.  It excludes data loading, H2D, JIT/lowering/backend compile,
checkpoint I/O and post-run correctness checks.
"""

from __future__ import annotations

import argparse
import ctypes
import dataclasses
from datetime import datetime, timezone
import hashlib
import json
import math
import numbers
import os
from pathlib import Path
import statistics
import sys
import time
import traceback
from typing import Any, Mapping


PROJECT_ROOT = Path(__file__).resolve().parents[2]
VENDOR_ROOT = PROJECT_ROOT / "src/third_party/weathernext"
DEFAULT_CONFIG = PROJECT_ROOT / "configs/gencast/jax_official_v02_era5_0p25deg.json"
DEFAULT_ASSET_MANIFEST = PROJECT_ROOT / "configs/gencast/jax_official_v02_assets.json"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _atomic_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    temporary.write_text(value, encoding="utf-8")
    os.replace(temporary, path)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _apply_process_thp_policy(disable: bool, output_dir: Path) -> dict[str, Any]:
    """Disable THP before importing JAX and record the same-process evidence."""
    pr_set_thp_disable = 41
    pr_get_thp_disable = 42
    libc = ctypes.CDLL(None, use_errno=True)
    prctl = libc.prctl
    prctl.argtypes = [
        ctypes.c_int,
        ctypes.c_ulong,
        ctypes.c_ulong,
        ctypes.c_ulong,
        ctypes.c_ulong,
    ]
    prctl.restype = ctypes.c_int

    before = int(prctl(pr_get_thp_disable, 0, 0, 0, 0))
    if disable:
        if int(prctl(pr_set_thp_disable, 1, 0, 0, 0)) != 0:
            error_number = ctypes.get_errno()
            raise OSError(error_number, "prctl(PR_SET_THP_DISABLE, 1) failed")
    after = int(prctl(pr_get_thp_disable, 0, 0, 0, 0))
    expected = 1 if disable else before
    evidence = {
        "recorded_at_utc": _utc_now(),
        "pid": os.getpid(),
        "requested": "disabled" if disable else "unchanged",
        "before": before,
        "after": after,
        "expected": expected,
        "jax_imported_before_gate": any(
            name == "jax" or name.startswith("jax.") for name in sys.modules
        ),
    }
    _atomic_json(output_dir / "thp_policy.json", evidence)
    if evidence["jax_imported_before_gate"]:
        raise RuntimeError("JAX was imported before the THP policy gate")
    if after != expected:
        raise RuntimeError(f"THP policy mismatch: got {after}, expected {expected}")
    return evidence


def _block_tree(value: Any, jax_module: Any) -> int:
    count = 0
    for leaf in jax_module.tree_util.tree_leaves(value):
        block = getattr(leaf, "block_until_ready", None)
        if callable(block):
            block()
            count += 1
    return count


def _normalize_cost_analysis(raw: Any, source: str) -> dict[str, Any]:
    if isinstance(raw, list) and len(raw) == 1:
        raw = raw[0]
    if not isinstance(raw, Mapping):
        return {"available": False, "source": source, "raw_repr": repr(raw)}
    result: dict[str, Any] = {"available": True, "source": source}
    for key, value in raw.items():
        if isinstance(value, numbers.Real) and math.isfinite(float(value)):
            result[str(key)] = float(value)
    if result.get("flops", -1.0) <= 0:
        result["available"] = False
        result["error"] = "cost analysis returned no positive FLOP count"
    return result


def _mean_loss_per_batch(
    loss_per_batch: Any, jnp_module: Any, unwrap_data: Any
) -> Any:
    """Reduce the official xarray loss without passing its wrapper into JAX."""
    data = unwrap_data(loss_per_batch, require_jax=True)
    return jnp_module.mean(data)


def _training_cost_analysis(compiled: Any, lowered: Any) -> dict[str, Any]:
    try:
        result = _normalize_cost_analysis(
            compiled.cost_analysis(), "compiled_training_update"
        )
    except Exception as error:  # backend-dependent capability
        result = {
            "available": False,
            "source": "compiled_training_update",
            "error": f"{type(error).__name__}: {error}",
        }
    if result.get("available"):
        result.update(
            {
                "scope": (
                    "one optimizer update including GenCast.loss forward, "
                    "backward, AdamW and metric reductions"
                ),
                "is_measured_hardware_counter": False,
            }
        )
        return result

    try:
        from jaxlib import xla_client

        cpu_client = xla_client.make_cpu_client()
        hlo = lowered.compiler_ir(dialect="hlo").as_hlo_module()
        fallback = _normalize_cost_analysis(
            xla_client._xla.hlo_module_cost_analysis(cpu_client, hlo),
            "generic_unoptimized_training_update_hlo",
        )
    except Exception as error:
        fallback = {
            "available": False,
            "source": "generic_unoptimized_training_update_hlo",
            "error": f"{type(error).__name__}: {error}",
        }
    fallback["compiled_backend_result"] = result
    fallback["scope"] = (
        "one optimizer update including GenCast.loss forward, backward, "
        "AdamW and metric reductions"
    )
    fallback["is_measured_hardware_counter"] = False
    return fallback


def _finite_float(value: Any, name: str) -> float:
    scalar = float(value)
    if not math.isfinite(scalar):
        raise RuntimeError(f"{name} is not finite: {scalar}")
    return scalar


def _device_memory_stats(device: Any) -> dict[str, Any]:
    try:
        raw = device.memory_stats()
    except Exception as error:
        return {"available": False, "error": f"{type(error).__name__}: {error}"}
    if raw is None:
        return {"available": False, "error": "backend returned no memory stats"}
    clean = {
        str(key): value
        for key, value in raw.items()
        if isinstance(value, (str, bool, int, float)) or value is None
    }
    return {"available": True, "values": clean}


def _compiled_memory_analysis(compiled: Any) -> dict[str, Any]:
    """Persist a conservative static device-memory bound before execution."""
    try:
        raw = compiled.memory_analysis()
    except Exception as error:
        return {
            "available": False,
            "raw_type": None,
            "raw_repr": None,
            "error": f"{type(error).__name__}: {error}",
        }
    raw_type = type(raw).__name__
    raw_repr = repr(raw)[:4096]
    if raw is None:
        return {
            "available": False,
            "raw_type": raw_type,
            "raw_repr": raw_repr,
            "error": "compiled.memory_analysis() returned None",
        }
    fields = (
        "argument_size_in_bytes",
        "output_size_in_bytes",
        "alias_size_in_bytes",
        "temp_size_in_bytes",
        "host_argument_size_in_bytes",
        "host_output_size_in_bytes",
        "host_alias_size_in_bytes",
        "host_temp_size_in_bytes",
        "generated_code_size_in_bytes",
    )
    values = {name: int(getattr(raw, name, 0) or 0) for name in fields}
    required = (
        values["argument_size_in_bytes"],
        values["output_size_in_bytes"],
        values["temp_size_in_bytes"],
    )
    if not any(required):
        return {
            "available": False,
            "raw_type": raw_type,
            "raw_repr": raw_repr,
            **values,
            "error": (
                "memory analysis had zero argument, output, and temporary sizes; "
                "refusing to treat missing backend data as a zero-memory graph"
            ),
        }
    planned_peak = (
        values["argument_size_in_bytes"]
        + values["output_size_in_bytes"]
        - values["alias_size_in_bytes"]
        + values["temp_size_in_bytes"]
    )
    return {
        "available": True,
        "raw_type": raw_type,
        "raw_repr": raw_repr,
        **values,
        "conservative_device_peak_bytes": planned_peak,
        "conservative_device_peak_gib": planned_peak / 1073741824,
        "formula": "argument + output - alias + temp",
    }


def _tree_l2_norm(tree: Any, jax_module: Any, jnp_module: Any) -> Any:
    terms = [
        jnp_module.vdot(leaf, leaf).real.astype(jnp_module.float32)
        for leaf in jax_module.tree_util.tree_leaves(tree)
    ]
    if not terms:
        return jnp_module.asarray(0.0, dtype=jnp_module.float32)
    return jnp_module.sqrt(jnp_module.sum(jnp_module.stack(terms)))


def _adam_init(params: Any, jax_module: Any, jnp_module: Any) -> dict[str, Any]:
    zeros = jax_module.tree_util.tree_map(jnp_module.zeros_like, params)
    return {
        "step": jnp_module.asarray(0, dtype=jnp_module.int32),
        "m": zeros,
        "v": jax_module.tree_util.tree_map(jnp_module.zeros_like, params),
    }


def _adam_update(
    params: Any,
    grads: Any,
    optimizer_state: Mapping[str, Any],
    learning_rate: Any,
    *,
    beta1: float,
    beta2: float,
    epsilon: float,
    weight_decay: float,
    jax_module: Any,
    jnp_module: Any,
) -> tuple[Any, dict[str, Any], Any]:
    step = optimizer_state["step"] + jnp_module.asarray(1, dtype=jnp_module.int32)
    m = jax_module.tree_util.tree_map(
        lambda old, grad: beta1 * old + (1.0 - beta1) * grad,
        optimizer_state["m"],
        grads,
    )
    v = jax_module.tree_util.tree_map(
        lambda old, grad: beta2 * old + (1.0 - beta2) * jnp_module.square(grad),
        optimizer_state["v"],
        grads,
    )
    step_f = step.astype(jnp_module.float32)
    correction1 = 1.0 - jnp_module.power(beta1, step_f)
    correction2 = 1.0 - jnp_module.power(beta2, step_f)

    def delta_one(param: Any, first: Any, second: Any) -> Any:
        # Adam/AdamW places epsilon *outside* the square root.  Keeping it
        # inside would implement a materially different optimizer for small
        # second moments while still labelling the run AdamW.
        direction = (first / correction1) / (
            jnp_module.sqrt(second / correction2) + epsilon
        )
        if weight_decay:
            direction = direction + weight_decay * param
        return -learning_rate.astype(param.dtype) * direction

    deltas = jax_module.tree_util.tree_map(delta_one, params, m, v)
    new_params = jax_module.tree_util.tree_map(
        lambda param, delta: param + delta, params, deltas
    )
    return new_params, {"step": step, "m": m, "v": v}, _tree_l2_norm(
        deltas, jax_module, jnp_module
    )


def _run(args: argparse.Namespace) -> dict[str, Any]:
    vendor = str(VENDOR_ROOT)
    if sys.path[0] != vendor:
        sys.path.insert(0, vendor)

    import dataclasses as dc
    import haiku as hk
    import jax
    import jax.numpy as jnp
    import numpy as np
    import xarray

    from graphcast import checkpoint
    from graphcast import data_utils
    from graphcast import gencast
    from graphcast import nan_cleaning
    from graphcast import normalization
    from graphcast import xarray_jax

    from .contract import (
        EXPECTED_DATASETS,
        inspect_assets,
        load_json,
        resolve_assets,
        semantic_asset_roles,
        validate_contract,
        verification_failures,
    )
    from .inference import _validate_loaded_contract

    if len(jax.devices()) != 1:
        raise RuntimeError(f"MVP requires exactly one visible device, got {jax.devices()}")
    device = jax.devices()[0]

    config = load_json(args.config)
    validate_contract(config)
    manifest = load_json(args.asset_manifest)
    resolved = resolve_assets(args.asset_root, manifest, 1)
    inventory = inspect_assets(resolved, args.verify_assets)
    failures = verification_failures(inventory, args.verify_assets)
    if failures:
        raise RuntimeError(f"asset verification failed: {failures}")
    checkpoint_role, data_role = semantic_asset_roles(1)
    checkpoint_path = Path(resolved[checkpoint_role]["path"])
    dataset_path = Path(resolved[data_role]["path"])
    if dataset_path.name != EXPECTED_DATASETS[1]:
        raise RuntimeError(f"unexpected training sample: {dataset_path.name}")

    load_start = time.perf_counter()
    with checkpoint_path.open("rb") as handle:
        checkpoint_value = checkpoint.load(handle, gencast.CheckPoint)
    example_batch = xarray.load_dataset(dataset_path).compute()
    stats = {
        role: xarray.load_dataset(resolved[role]["path"]).compute()
        for role in (
            "diffs_stddev_by_level",
            "mean_by_level",
            "min_by_level",
            "stddev_by_level",
        )
    }
    data_load_seconds = time.perf_counter() - load_start
    _validate_loaded_contract(
        example_batch,
        checkpoint_value,
        gencast.TASK,
        tuple(gencast.graphcast.TARGET_ATMOSPHERIC_VARS),
    )
    train_inputs, train_targets, train_forcings = (
        data_utils.extract_inputs_targets_forcings(
            example_batch,
            target_lead_times="12h",
            **dc.asdict(checkpoint_value.task_config),
        )
    )
    if train_inputs.sizes.get("batch") != 1 or train_targets.sizes.get("time") != 1:
        raise RuntimeError(
            "MVP requires the official one-sample, one-target training case; "
            f"got inputs={dict(train_inputs.sizes)}, targets={dict(train_targets.sizes)}"
        )

    checkpoint_architecture = checkpoint_value.denoiser_architecture_config
    checkpoint_sparse_config = checkpoint_architecture.sparse_transformer_config
    architecture = dataclasses.replace(
        checkpoint_architecture,
        sparse_transformer_config=dataclasses.replace(
            checkpoint_sparse_config,
            attention_type="triblockdiag_mha",
            mask_type="full",
        ),
    )
    _atomic_json(
        args.output_dir / "attention-training-contract.json",
        {
            "checkpoint_native": {
                "attention_type": checkpoint_sparse_config.attention_type,
                "mask_type": checkpoint_sparse_config.mask_type,
            },
            "gpu_execution": {
                "attention_type": architecture.sparse_transformer_config.attention_type,
                "mask_type": architecture.sparse_transformer_config.mask_type,
                "av_layout": args.hygon_xf32_av_layout,
            },
            "checkpoint_metadata_mutated": False,
            "reason": (
                "checkpoint-native splash/lazy is TPU Pallas-only in the pinned "
                "source; execute the official documented GPU triblock/full fallback"
            ),
        },
    )

    def construct_predictor() -> Any:
        predictor = gencast.GenCast(
            sampler_config=checkpoint_value.sampler_config,
            task_config=checkpoint_value.task_config,
            denoiser_architecture_config=architecture,
            noise_config=checkpoint_value.noise_config,
            noise_encoder_config=checkpoint_value.noise_encoder_config,
        )
        predictor = normalization.InputsAndResiduals(
            predictor,
            diffs_stddev_by_level=stats["diffs_stddev_by_level"],
            mean_by_level=stats["mean_by_level"],
            stddev_by_level=stats["stddev_by_level"],
        )
        return nan_cleaning.NaNCleaner(
            predictor=predictor,
            reintroduce_nans=True,
            fill_value=stats["min_by_level"],
            var_to_clean="sea_surface_temperature",
        )

    @hk.transform_with_state
    def run_loss(inputs: Any, targets: Any, forcings: Any) -> Any:
        return construct_predictor().loss(inputs, targets, forcings)

    def scalar_loss(
        params: Any, rng: Any, inputs: Any, targets: Any, forcings: Any
    ) -> Any:
        ((loss_per_batch, _diagnostics), _state) = run_loss.apply(
            params, {}, rng, inputs, targets, forcings
        )
        return _mean_loss_per_batch(
            loss_per_batch, jnp, xarray_jax.unwrap_data
        )

    # The training-only vendored adapters rematerialize each Transformer and
    # typed-graph processor block. Do not add a nested whole-loss remat barrier:
    # on this GPU backend it increased the planned graph and executable size.
    differentiated_loss = scalar_loss

    def training_update(
        params: Any,
        optimizer_state: Any,
        rng: Any,
        inputs: Any,
        targets: Any,
        forcings: Any,
        learning_rate: Any,
    ) -> tuple[Any, Any, Any, Any, Any]:
        loss, grads = jax.value_and_grad(differentiated_loss)(
            params, rng, inputs, targets, forcings
        )
        grad_norm = _tree_l2_norm(grads, jax, jnp)
        new_params, new_optimizer_state, update_norm = _adam_update(
            params,
            grads,
            optimizer_state,
            learning_rate,
            beta1=args.beta1,
            beta2=args.beta2,
            epsilon=args.epsilon,
            weight_decay=args.weight_decay,
            jax_module=jax,
            jnp_module=jnp,
        )
        return new_params, new_optimizer_state, loss, grad_norm, update_norm

    h2d_start = time.perf_counter()
    params = jax.device_put(checkpoint_value.params, device)
    train_inputs, train_targets, train_forcings = jax.tree_util.tree_map(
        lambda value: jax.device_put(value, device),
        (train_inputs, train_targets, train_forcings),
    )
    optimizer_state = _adam_init(params, jax, jnp)
    _block_tree(
        (params, optimizer_state, train_inputs, train_targets, train_forcings), jax
    )
    h2d_seconds = time.perf_counter() - h2d_start

    base_key = jax.random.PRNGKey(args.seed)
    keys = [
        jax.device_put(jax.random.fold_in(base_key, index), device)
        for index in range(args.warmup_updates + args.measured_updates + 1)
    ]
    learning_rate = jax.device_put(np.float32(args.learning_rate), device)
    zero_learning_rate = jax.device_put(np.float32(0.0), device)
    _block_tree((keys, learning_rate, zero_learning_rate), jax)

    jitted_update = jax.jit(training_update)
    lowering_start = time.perf_counter()
    # Trace the upstream WeatherNext triblock implementation.  The project
    # attention_values split2 adapter is an inference optimization and has not
    # been validated for backward memory or gradients.
    lowered = jitted_update.lower(
        params,
        optimizer_state,
        keys[0],
        train_inputs,
        train_targets,
        train_forcings,
        learning_rate,
    )
    lowering_seconds = time.perf_counter() - lowering_start

    compile_start = time.perf_counter()
    compiled_update = lowered.compile()
    backend_compile_seconds = time.perf_counter() - compile_start
    memory_analysis = _compiled_memory_analysis(compiled_update)
    memory_path = args.output_dir / "compiled-memory-analysis.json"
    memory_limit_bytes = int(args.compile_memory_limit_gib * 1073741824)
    memory_analysis.update({
        "gate_limit_bytes": memory_limit_bytes,
        "gate_limit_gib": args.compile_memory_limit_gib,
        "execution_attempted": False,
        "attention_backend": "upstream_triblockdiag_mha_full",
        "remat_policy": "per_transformer_block_and_typed_graph_process_step",
        "whole_loss_remat": False,
    })
    _atomic_json(memory_path, memory_analysis)
    if not memory_analysis.get("available"):
        _atomic_text(
            args.output_dir / "COMPILE_MEMORY_REJECTED",
            "state=REJECTED\nreason=memory_analysis_unavailable\n",
        )
        raise RuntimeError(
            "compiled memory analysis unavailable; refusing accelerator execution"
        )
    planned_peak_bytes = int(memory_analysis["conservative_device_peak_bytes"])
    if planned_peak_bytes > memory_limit_bytes:
        _atomic_text(
            args.output_dir / "COMPILE_MEMORY_REJECTED",
            (
                "state=REJECTED\nreason=planned_peak_exceeds_gate\n"
                f"planned_peak_bytes={planned_peak_bytes}\n"
                f"limit_bytes={memory_limit_bytes}\n"
            ),
        )
        raise RuntimeError(
            "compiled static memory gate rejected execution: "
            f"planned {planned_peak_bytes / 1073741824:.3f} GiB exceeds "
            f"{args.compile_memory_limit_gib:.3f} GiB"
        )
    memory_analysis["execution_authorized_by_gate"] = True
    _atomic_json(memory_path, memory_analysis)
    _atomic_text(
        args.output_dir / "COMPILE_MEMORY_ACCEPTED",
        (
            "state=ACCEPTED\n"
            f"planned_peak_bytes={planned_peak_bytes}\n"
            f"limit_bytes={memory_limit_bytes}\n"
        ),
    )
    cost_analysis = _training_cost_analysis(compiled_update, lowered)

    # A zero-learning-rate call gives a fixed-seed loss/gradient gate using the
    # exact compiled update graph.  Its returned state is discarded and it is
    # outside both warm-up and measured timing windows.
    memory_analysis["execution_attempted"] = True
    _atomic_json(memory_path, memory_analysis)
    eval_before_result = compiled_update(
        params,
        optimizer_state,
        keys[-1],
        train_inputs,
        train_targets,
        train_forcings,
        zero_learning_rate,
    )
    _block_tree(eval_before_result, jax)
    initial_eval_loss = _finite_float(
        np.asarray(jax.device_get(eval_before_result[2])), "initial_eval_loss"
    )
    initial_grad_norm = _finite_float(
        np.asarray(jax.device_get(eval_before_result[3])), "initial_grad_norm"
    )
    del eval_before_result

    warmup_records: list[dict[str, Any]] = []
    update_index = 0
    for warmup_index in range(1, args.warmup_updates + 1):
        update_index += 1
        started = time.perf_counter()
        result = compiled_update(
            params,
            optimizer_state,
            keys[update_index],
            train_inputs,
            train_targets,
            train_forcings,
            learning_rate,
        )
        _block_tree(result, jax)
        elapsed = time.perf_counter() - started
        params, optimizer_state, loss, grad_norm, update_norm = result
        record = {
            "warmup_update": warmup_index,
            "wall_seconds": elapsed,
            "loss": _finite_float(np.asarray(jax.device_get(loss)), "warmup_loss"),
            "grad_l2_norm": _finite_float(
                np.asarray(jax.device_get(grad_norm)), "warmup_grad_norm"
            ),
            "parameter_update_l2_norm": _finite_float(
                np.asarray(jax.device_get(update_norm)), "warmup_update_norm"
            ),
        }
        warmup_records.append(record)
        print(json.dumps({"event": "warmup_update_complete", **record}), flush=True)

    measured_records: list[dict[str, Any]] = []
    for measured_index in range(1, args.measured_updates + 1):
        update_index += 1
        started = time.perf_counter()
        result = compiled_update(
            params,
            optimizer_state,
            keys[update_index],
            train_inputs,
            train_targets,
            train_forcings,
            learning_rate,
        )
        _block_tree(result, jax)
        elapsed = time.perf_counter() - started
        params, optimizer_state, loss, grad_norm, update_norm = result
        record = {
            "measured_update": measured_index,
            "global_update": update_index,
            "device_synchronized_update_seconds": elapsed,
            "loss": _finite_float(np.asarray(jax.device_get(loss)), "training_loss"),
            "grad_l2_norm": _finite_float(
                np.asarray(jax.device_get(grad_norm)), "grad_norm"
            ),
            "parameter_update_l2_norm": _finite_float(
                np.asarray(jax.device_get(update_norm)), "update_norm"
            ),
        }
        measured_records.append(record)
        print(json.dumps({"event": "measured_update_complete", **record}), flush=True)

    eval_after_result = compiled_update(
        params,
        optimizer_state,
        keys[-1],
        train_inputs,
        train_targets,
        train_forcings,
        zero_learning_rate,
    )
    _block_tree(eval_after_result, jax)
    final_eval_loss = _finite_float(
        np.asarray(jax.device_get(eval_after_result[2])), "final_eval_loss"
    )
    final_grad_norm = _finite_float(
        np.asarray(jax.device_get(eval_after_result[3])), "final_grad_norm"
    )
    del eval_after_result

    if not measured_records:
        raise RuntimeError("at least one measured update is required")
    if initial_grad_norm <= 0.0:
        raise RuntimeError("initial global gradient norm is zero")
    if not any(record["parameter_update_l2_norm"] > 0.0 for record in measured_records):
        raise RuntimeError("no measured update changed the parameters")

    checkpoint_start = time.perf_counter()
    host_params = jax.device_get(params)
    host_optimizer_state = jax.device_get(optimizer_state)
    trained_checkpoint = dataclasses.replace(
        checkpoint_value,
        description=(
            f"{checkpoint_value.description}; provisional GenCast training MVP "
            f"continuation, {update_index} AdamW updates"
        ),
        params=host_params,
    )
    checkpoint_output = args.output_dir / "checkpoint-after-mvp.npz"
    with checkpoint_output.open("wb") as handle:
        checkpoint.dump(handle, trained_checkpoint)
    optimizer_output = args.output_dir / "optimizer-state-after-mvp.npz"
    with optimizer_output.open("wb") as handle:
        checkpoint.dump(handle, host_optimizer_state)

    # Verify that the official checkpoint schema round-trips.  This is outside
    # performance timing and does not inspect every tensor separately.
    with checkpoint_output.open("rb") as handle:
        reloaded = checkpoint.load(handle, gencast.CheckPoint)
    original_leaves = jax.tree_util.tree_leaves(host_params)
    reloaded_leaves = jax.tree_util.tree_leaves(reloaded.params)
    checkpoint_roundtrip = (
        len(original_leaves) == len(reloaded_leaves)
        and all(
            left.shape == right.shape
            and left.dtype == right.dtype
            and np.array_equal(left, right)
            for left, right in zip(original_leaves, reloaded_leaves)
        )
    )
    if not checkpoint_roundtrip:
        raise RuntimeError("trained checkpoint failed exact parameter round-trip")
    checkpoint_seconds = time.perf_counter() - checkpoint_start

    times = [record["device_synchronized_update_seconds"] for record in measured_records]
    mean_seconds = statistics.fmean(times)
    flops_per_update = (
        float(cost_analysis["flops"])
        if cost_analysis.get("available") and cost_analysis.get("flops")
        else None
    )
    achieved_tflops = (
        flops_per_update / mean_seconds / 1e12
        if flops_per_update is not None
        else None
    )
    mfu_percent = (
        100.0 * achieved_tflops / args.peak_tflops
        if achieved_tflops is not None and args.peak_tflops > 0
        else None
    )

    result = {
        "status": "COMPLETED",
        "completed_at_utc": _utc_now(),
        "scope": "single-device provisional continuation-training MVP",
        "official_structure_and_data_flow_preserved": True,
        "not_claimed": "reproduction of the unpublished official full training recipe",
        "platform": args.platform,
        "device": str(device),
        "model": "Google DeepMind WeatherNext GenCast v0.2, ERA5 0.25 degree",
        "training_sample": {
            "path": str(dataset_path),
            "inputs_sizes": dict(train_inputs.sizes),
            "targets_sizes": dict(train_targets.sizes),
            "forcings_sizes": dict(train_forcings.sizes),
            "batch_size": 1,
            "lead_time": "12h",
            "reuse_policy": "same official one-step sample for every MVP update",
        },
        "optimizer": {
            "name": "provisional_project_adamw",
            "learning_rate": args.learning_rate,
            "beta1": args.beta1,
            "beta2": args.beta2,
            "epsilon": args.epsilon,
            "weight_decay": args.weight_decay,
        },
        "precision": {
            "jax_matmul_precision": args.matmul_precision,
            "rocblas_math_mode": os.environ.get("ROCBLAS_MATH_MODE"),
            "attention_layout": args.hygon_xf32_av_layout,
            "gradient_checkpointing": args.gradient_checkpointing,
            "inference_strict_ffi_used": False,
        },
        "updates": {
            "warmup_excluded": args.warmup_updates,
            "measured": args.measured_updates,
            "total_parameter_updates": update_index,
            "warmup_records": warmup_records,
            "measured_records": measured_records,
        },
        "correctness": {
            "fixed_seed": args.seed,
            "initial_fixed_seed_loss": initial_eval_loss,
            "final_fixed_seed_loss": final_eval_loss,
            "fixed_seed_loss_change": final_eval_loss - initial_eval_loss,
            "initial_grad_l2_norm": initial_grad_norm,
            "final_grad_l2_norm": final_grad_norm,
            "all_reported_values_finite": True,
            "at_least_one_nonzero_parameter_update": True,
            "checkpoint_exact_parameter_roundtrip": checkpoint_roundtrip,
        },
        "timing_seconds": {
            "data_load": data_load_seconds,
            "h2d_and_optimizer_init": h2d_seconds,
            "jit_lowering": lowering_seconds,
            "jit_backend_compile": backend_compile_seconds,
            "warmup_total_excluded": sum(r["wall_seconds"] for r in warmup_records),
            "measured_update_total": sum(times),
            "measured_update_mean": mean_seconds,
            "measured_update_median": statistics.median(times),
            "measured_update_min": min(times),
            "measured_update_max": max(times),
            "checkpoint_and_roundtrip": checkpoint_seconds,
        },
        "timing_boundary": {
            "included": (
                "compiled device-resident GenCast.loss forward, backward, AdamW, "
                "gradient/update norm reductions, and device synchronization"
            ),
            "excluded": (
                "JIT/lowering/backend compile, input load, H2D, warmup, "
                "checkpoint I/O, correctness probes and host reporting"
            ),
        },
        "mfu": {
            "status": (
                "static_full_update_flop_utilization_estimate"
                if mfu_percent is not None
                else "N/A"
            ),
            "metric_name": "static_update_flop_utilization_percent",
            "standard_model_mfu_claimed": False,
            "comparability_note": (
                "The numerator covers the compiled full update graph, including "
                "model forward/backward, AdamW and metric reductions. It is an "
                "engineering utilization estimate and is not directly comparable "
                "to a model-only forward/backward MFU."
            ),
            "training_flops_per_optimizer_update": flops_per_update,
            "flops_source": cost_analysis.get("source"),
            "flops_scope": cost_analysis.get("scope"),
            "formula": (
                "100 * training_flops_per_update / "
                "(mean_device_synchronized_update_seconds * peak_tflops * 1e12)"
            ),
            "device_peak_tflops": args.peak_tflops,
            "device_count": 1,
            "achieved_static_tflops": achieved_tflops,
            "mfu_percent": mfu_percent,
            "hardware_counter_measurement": False,
            "cost_analysis": cost_analysis,
        },
        "memory": {
            "compiled_static_analysis": memory_analysis,
            "jax_backend_post_run": _device_memory_stats(device),
            "authoritative_peak_source": (
                "host sysfs sampler emitted by the BW1100 launcher; merged into "
                "host-vram-summary.txt after this process exits"
            ),
        },
        "artifacts": {
            "trained_checkpoint": str(checkpoint_output),
            "trained_checkpoint_sha256": _sha256(checkpoint_output),
            "optimizer_state": str(optimizer_output),
            "optimizer_state_sha256": _sha256(optimizer_output),
        },
        "assets": inventory,
    }
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--platform", choices=("h100", "hygon"), required=True)
    parser.add_argument("--device-id", type=int, default=0)
    parser.add_argument("--asset-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--asset-manifest", type=Path, default=DEFAULT_ASSET_MANIFEST)
    parser.add_argument("--verify-assets", choices=("none", "size", "md5"), default="none")
    parser.add_argument("--seed", type=int, default=20260828)
    parser.add_argument("--warmup-updates", type=int, default=1)
    parser.add_argument("--measured-updates", type=int, default=3)
    parser.add_argument("--learning-rate", type=float, default=1e-6)
    parser.add_argument("--beta1", type=float, default=0.9)
    parser.add_argument("--beta2", type=float, default=0.999)
    parser.add_argument("--epsilon", type=float, default=1e-8)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--peak-tflops", type=float, default=170.3936)
    parser.add_argument(
        "--matmul-precision",
        choices=("default", "highest", "tensorfloat32"),
        default="tensorfloat32",
    )
    parser.add_argument(
        "--hygon-xf32-av-layout",
        choices=("upstream", "attention_values"),
        default="upstream",
    )
    parser.add_argument(
        "--gradient-checkpointing",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--disable-thp",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--compile-memory-limit-gib",
        type=float,
        default=128.0,
        help=(
            "Refuse every accelerator execution unless compiled memory_analysis "
            "fits this conservative device-memory limit."
        ),
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.device_id < 0 or args.seed < 0:
        raise SystemExit("device-id and seed must be non-negative")
    if args.warmup_updates < 0 or args.measured_updates <= 0:
        raise SystemExit("warmup-updates must be >= 0 and measured-updates must be > 0")
    if not (0.0 < args.beta1 < 1.0 and 0.0 < args.beta2 < 1.0):
        raise SystemExit("Adam beta values must be between zero and one")
    if args.learning_rate <= 0 or args.epsilon <= 0 or args.peak_tflops <= 0:
        raise SystemExit("learning-rate, epsilon and peak-tflops must be positive")
    if args.compile_memory_limit_gib <= 0:
        raise SystemExit("compile-memory-limit-gib must be positive")
    if not args.gradient_checkpointing:
        raise SystemExit(
            "this full-grid training gate requires fine-grained gradient checkpointing"
        )
    if args.platform == "hygon":
        if args.matmul_precision != "tensorfloat32":
            raise SystemExit("BW1100 MVP is fixed to tensorfloat32/XF32")
        if args.hygon_xf32_av_layout != "upstream":
            raise SystemExit(
                "BW1100 training gate requires the upstream triblock AV path"
            )
        existing = os.environ.get("ROCBLAS_MATH_MODE")
        if existing not in (None, "1"):
            raise SystemExit(f"BW1100 XF32 requires ROCBLAS_MATH_MODE=1, got {existing!r}")
        os.environ["ROCBLAS_MATH_MODE"] = "1"
    elif args.hygon_xf32_av_layout != "upstream":
        raise SystemExit("H100 must use the upstream attention layout")
    os.environ["JAX_DEFAULT_MATMUL_PRECISION"] = args.matmul_precision

    if args.output_dir.exists() and any(args.output_dir.iterdir()) and not args.overwrite:
        raise SystemExit(f"output directory is not empty: {args.output_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for marker in ("RUNNING", "COMPLETED", "FAILED"):
        marker_path = args.output_dir / marker
        if marker_path.exists():
            marker_path.unlink()
    _atomic_text(
        args.output_dir / "RUNNING",
        f"state=RUNNING\nstarted_at_utc={_utc_now()}\npid={os.getpid()}\n",
    )
    process_start = time.perf_counter()
    try:
        _apply_process_thp_policy(args.disable_thp, args.output_dir)
        result = _run(args)
        result["timing_seconds"]["entry_process_total"] = (
            time.perf_counter() - process_start
        )
        _atomic_json(args.output_dir / "summary.json", result)
        _atomic_text(
            args.output_dir / "COMPLETED",
            f"state=COMPLETED\ncompleted_at_utc={result['completed_at_utc']}\n",
        )
        return 0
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
            f"state=FAILED\nerror_type={type(error).__name__}\nerror={error}\n",
        )
        raise
    finally:
        running = args.output_dir / "RUNNING"
        if running.is_file():
            running.unlink()


if __name__ == "__main__":
    raise SystemExit(main())
