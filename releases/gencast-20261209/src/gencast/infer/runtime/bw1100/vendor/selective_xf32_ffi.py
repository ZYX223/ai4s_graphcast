"""Explicit vendor XF32 calls for a default-FP32 JAX 0.6.0 process.

This module owns no model selectors and patches no JAX or Haiku globals.
Only callers selecting fast_matmul / fast_batched_matmul enter this route.
"""
from __future__ import annotations

import ctypes
import math
import os
from pathlib import Path
from typing import Any

if "ROCBLAS_MATH_MODE" in os.environ:
    raise RuntimeError("Remove ROCBLAS_MATH_MODE before importing JAX/backend; 0 is not unset")

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax import ffi

TARGET = "gencast_selective_xf32_matmul_v1"
_LIBRARY: ctypes.CDLL | None = None
_LIBRARY_PATH: Path | None = None


def _require_unset() -> None:
    if "ROCBLAS_MATH_MODE" in os.environ:
        raise RuntimeError("Remove ROCBLAS_MATH_MODE before JAX import; 0 is not unset")


def register(library_path: str | Path) -> None:
    """Register one typed-FFI symbol; does not initialize a device or load a model."""
    global _LIBRARY, _LIBRARY_PATH
    _require_unset()
    path = Path(library_path).expanduser().resolve(strict=True)
    if _LIBRARY is not None:
        if path != _LIBRARY_PATH:
            raise RuntimeError("XF32 target already registered from a different library")
        return
    library = ctypes.CDLL(str(path), mode=ctypes.RTLD_GLOBAL)
    ffi.register_ffi_target(
        TARGET, ffi.pycapsule(library.GencastSelectiveXf32Matmul),
        platform="ROCM", api_version=1,
    )
    _LIBRARY, _LIBRARY_PATH = library, path


def _f32(name: str, value: Any) -> Any:
    # Reject unexpected dtype before JAX's x64 canonicalization can hide it.
    if not hasattr(value, "dtype") or np.dtype(value.dtype) != np.dtype("float32"):
        raise TypeError(f"{name} must already have float32 dtype")
    return jnp.asarray(value)


def _call(lhs3: Any, rhs3: Any, batch: int, *, round_inputs: bool) -> Any:
    _require_unset()
    if _LIBRARY is None:
        raise RuntimeError("Call register(library_path) before tracing")
    if not isinstance(round_inputs, bool):
        raise TypeError("round_inputs is a static Python bool")
    if any(int(s) <= 0 for s in (*lhs3.shape, *rhs3.shape)):
        raise ValueError("XF32 matmul does not accept empty dimensions")
    if round_inputs:
        lhs3 = lax.reduce_precision(lhs3, exponent_bits=8, mantissa_bits=10)
        rhs3 = lax.reduce_precision(rhs3, exponent_bits=8, mantissa_bits=10)
    output_shape = (batch, lhs3.shape[1], rhs3.shape[2])
    # Preserve the same dense rank3 operands and default row-major layout.
    # JAX0.6 returns a callable; actual0.6 numerical/layout gates are required.
    return ffi.ffi_call(
        TARGET, jax.ShapeDtypeStruct(output_shape, jnp.float32),
    )(lhs3, rhs3)


def fast_matmul(lhs: Any, rhs: Any, *, round_inputs: bool = True) -> Any:
    """Compute [...,K]@[K,N] through explicit XF32; preserve all prefix axes.

    Bias, activation and residual operations remain with the model caller.
    round_inputs=False exists for raw-input route qualification, not the
    selected model's production policy.
    """
    lhs, rhs = _f32("lhs", lhs), _f32("rhs", rhs)
    if lhs.ndim < 2 or rhs.ndim != 2 or lhs.shape[-1] != rhs.shape[0]:
        raise ValueError(f"Need lhs rank>=2 [...,K], rhs [K,N]: {lhs.shape}, {rhs.shape}")
    if tuple(rhs.shape) == (4, 512):
        raise ValueError("K4->512 is not qualified as XF32; keep its original raw FP32 Linear")
    prefix = tuple(lhs.shape[:-1])
    rows = math.prod(prefix)
    output = _call(jnp.reshape(lhs, (1, rows, lhs.shape[-1])),
                   jnp.reshape(rhs, (1, *rhs.shape)), 1,
                   round_inputs=round_inputs)
    return jnp.reshape(output, prefix + (rhs.shape[-1],))


def fast_batched_matmul(lhs: Any, rhs: Any, *, round_inputs: bool = True) -> Any:
    """Compute batch-prefix [M,K]@[K,N] with exactly matching prefixes.

    Prefixes are flattened into one strided batch. Shared/broadcast operands
    are intentionally rejected: the tested small broadcast path fell back to
    FP32 in the library and is not part of the production QK contraction.
    """
    lhs, rhs = _f32("lhs", lhs), _f32("rhs", rhs)
    if lhs.ndim < 2 or rhs.ndim < 2 or lhs.shape[-1] != rhs.shape[-2]:
        raise ValueError(f"Need [...,M,K] and [...,K,N]: {lhs.shape}, {rhs.shape}")
    lp, rp = tuple(lhs.shape[:-2]), tuple(rhs.shape[:-2])
    lb, rb = math.prod(lp), math.prod(rp)
    if lp != rp:
        raise ValueError(f"Broadcast batched XF32 is unqualified; batch prefixes must match: {lp}, {rp}")
    prefix = lp
    if (lhs.shape[-1], rhs.shape[-1]) == (4, 512):
        raise ValueError("K4->512 is not qualified as XF32; keep its original raw FP32 operation")
    batch = math.prod(prefix)
    a3 = jnp.reshape(lhs, (lb, lhs.shape[-2], lhs.shape[-1]))
    b3 = jnp.reshape(rhs, (rb, rhs.shape[-2], rhs.shape[-1]))
    output = _call(a3, b3, batch, round_inputs=round_inputs)
    return jnp.reshape(output, prefix + (lhs.shape[-2], rhs.shape[-1]))


__all__ = ["TARGET", "register", "fast_matmul", "fast_batched_matmul"]
