"""Rollout measurements, input checks and precision reporting."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np
import torch
import xarray as xr

from graphcast_compat.inference_precision import InferencePrecisionPolicy


FORWARD_FLOPS = 28_857_094_475_776


@dataclass(frozen=True)
class RolloutDtypeEvidence:
    state: str
    forcing: str
    model_input: str
    model_output: str
    feedback: str
    final_output: str


@dataclass(frozen=True)
class RolloutMeasurement:
    steps: int
    warmup_calls: int
    e2e_seconds: float
    final_output: torch.Tensor
    finite: bool
    dtype_evidence: RolloutDtypeEvidence


def calculate_throughput(
    *,
    forward_flops: int,
    steps: int,
    e2e_seconds: float,
    peak_tflops_per_device: float,
    device_count: int,
) -> dict[str, int | float | None]:
    if forward_flops <= 0 or steps <= 0:
        raise ValueError("forward FLOPs and steps must be positive")
    if not math.isfinite(e2e_seconds) or e2e_seconds <= 0:
        raise ValueError("E2E seconds must be finite and positive")
    if device_count <= 0:
        raise ValueError("device count must be positive")
    useful_flops = int(forward_flops) * int(steps)
    effective_tflops = useful_flops / e2e_seconds / 1.0e12
    mfu = None
    if peak_tflops_per_device > 0:
        mfu = effective_tflops / (peak_tflops_per_device * device_count)
    return {
        "useful_flops": useful_flops,
        "effective_tflops": effective_tflops,
        "mfu": mfu,
    }


def rollout_summary(report):
    workload = report["workload"]
    metrics = report["measurement"]
    steps = workload["steps"]
    status = "COMPLETED" if report["status"] == "passed" else "FAILED"
    mfu = metrics["mfu_percent"]
    percent = "—" if mfu is None else f"{mfu:.4f}%"
    return (f"{status}  steps={steps}  horizon=+{steps * workload['step_hours']}h  "
            f"e2e={metrics['e2e_seconds']:.3f}s  MFU={percent}")


def dataset_is_finite(dataset: xr.Dataset) -> bool:
    return bool(dataset.data_vars) and all(
        np.isfinite(np.asarray(variable.values)).all()
        for variable in dataset.data_vars.values()
    )


def validate_normalization_stats(
    stats: Any,
    *,
    inputs: xr.Dataset,
    forcings: xr.Dataset,
    target_template: xr.Dataset,
) -> None:
    standard_variables = (
        set(inputs.data_vars)
        | set(forcings.data_vars)
        | set(target_template.data_vars)
    )
    residual_variables = set(inputs.data_vars) & set(target_template.data_vars)
    required_variables = {
        "mean_by_level": standard_variables,
        "stddev_by_level": standard_variables,
        "diffs_stddev_by_level": residual_variables,
    }
    for name, variables in required_variables.items():
        dataset = getattr(stats, name)
        if not dataset.data_vars:
            raise ValueError(f"{name} requires a non-empty variable set")
        missing = sorted(variables - set(dataset.data_vars))
        if missing:
            raise ValueError(f"{name} is missing required variables: {', '.join(missing)}")
        for variable_name in sorted(variables):
            variable = dataset[variable_name]
            values = np.asarray(variable.values)
            if not np.isfinite(values).all():
                qualifier = "positive finite" if name != "mean_by_level" else "finite"
                raise ValueError(
                    f"{name} variable {variable_name!r} must contain {qualifier} values"
                )
            if name != "mean_by_level" and np.any(values <= 0.0):
                raise ValueError(
                    f"{name} variable {variable_name!r} must contain positive finite values"
                )


def precision_metadata(
    policy: InferencePrecisionPolicy,
    measurement: RolloutMeasurement,
    *,
    model: torch.nn.Module,
    device_type: str,
    float32_math_mode: str,
) -> dict[str, Any]:
    parameter_dtypes = {str(parameter.dtype) for parameter in model.parameters()}
    if len(parameter_dtypes) != 1:
        raise RuntimeError(f"model parameters require one dtype, found {sorted(parameter_dtypes)}")
    evidence = measurement.dtype_evidence
    return {
        "requested": policy.requested,
        "effective": policy.effective,
        "autocast": {
            "enabled": policy.autocast_dtype is not None,
            "device_type": device_type,
            "dtype": str(policy.autocast_dtype) if policy.autocast_dtype is not None else None,
        },
        "parameter_dtype": next(iter(parameter_dtypes)),
        "state_dtype": evidence.state,
        "forcing_dtype": evidence.forcing,
        "model_input_dtype": evidence.model_input,
        "model_output_dtype": evidence.model_output,
        "feedback_dtype": evidence.feedback,
        "final_output_dtype": evidence.final_output,
        "float32_math_mode": float32_math_mode,
    }
