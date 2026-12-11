"""Aligned single-product TF32/XF32 backends. Import never initializes JAX/GPU.

Both adapters consume identical canonical f32 [B,M,K]/[B,K,N] operands.
H100 uses the JAX0.6.0 native HIGH request retained from the prior implementation. Actual
10-bit single-product behavior must pass same-shape low-bit qualification.
BW uses the same private-handle typed FFI math with the public JAX0.6 callable API;
software bilateral RNE is its only deliberate input-precision difference.
Qualification must verify real arithmetic for every selected geometry. A
successful algorithm/set_math_mode request alone is not numerical evidence.
"""
from __future__ import annotations

import hashlib
import importlib.util
import math
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
BW_WRAPPER_SHA256 = "197077cedb7886384433f5984d48da80d921efd282fd82468314c273e8bdc336"


def _unset():
    if "ROCBLAS_MATH_MODE" in os.environ:
        raise RuntimeError("Global ROCBLAS_MATH_MODE must genuinely be unset")


def _shapes(lhs, rhs, jnp):
    if lhs.dtype != jnp.float32 or rhs.dtype != jnp.float32:
        raise TypeError("Both original operands must already be float32")
    if (lhs.ndim != 3 or rhs.ndim != 3 or lhs.shape[0] != rhs.shape[0]
            or lhs.shape[2] != rhs.shape[1] or any(int(v) <= 0 for v in (*lhs.shape, *rhs.shape))):
        raise ValueError("Need equally batched [B,M,K] and [B,K,N]")


class H100Backend:
    platform = "h100"
    round_inputs = False

    def __init__(self, jax, jnp):
        _unset()
        if os.environ.get("NVIDIA_TF32_OVERRIDE") is not None:
            raise RuntimeError("NVIDIA_TF32_OVERRIDE must be unset for selective TF32")
        if str(jax.config.jax_default_matmul_precision) != "highest":
            raise RuntimeError("Unselected model operations require global highest")
        self.jax, self.jnp = jax, jnp
        # Keep the same selected native HIGH request for this version migration.
        # Old0.4 gates do not prove actual0.6 arithmetic; qualify every shape
        # before formal execution. No global context or algorithm override.
        try:
            self.precision = jax.lax.Precision.HIGH
        except AttributeError as error:
            raise RuntimeError("Native HIGH precision API is unavailable") from error

    def batched_matmul(self, lhs, rhs, *, round_inputs=False):
        _unset()
        if round_inputs is not False:
            raise RuntimeError("H100 fast route must not add software RNE")
        _shapes(lhs, rhs, self.jnp)
        # Override only this dot. Global HIGHEST remains unchanged. A HIGH
        # request alone is not proof of TF32; numerical low-bit gates must
        # exclude raw-FP32 fallback and x3 before a model run is authorized.
        return self.jax.lax.dot_general(lhs, rhs, (((2,), (1,)), ((0,), (0,))),
                                        precision=self.precision)

    def matmul(self, lhs, rhs, *, round_inputs=False):
        prefix = tuple(lhs.shape[:-1])
        if lhs.ndim < 2 or rhs.ndim != 2:
            raise ValueError("Linear expects [...,K] and [K,N]")
        value = self.batched_matmul(lhs.reshape((1, math.prod(prefix), lhs.shape[-1])),
                                   rhs.reshape((1, *rhs.shape)), round_inputs=round_inputs)
        return value.reshape(prefix + (rhs.shape[1],))

    def metadata(self):
        return dict(platform=self.platform, algorithm="native_JAX_HIGH", source_dot_count=1,
                    actual_single_TF32="requires same-shape RNE10 low-bit gate; not inferred from HIGH",
                    software_RNE=False, input_dtype="float32",
                    accumulator_dtype="float32", output_dtype="float32",
                    fallback_policy="fail numerical qualification; never silently relabel")


class BWBackend:
    platform = "bw"
    round_inputs = True

    def __init__(self, jax, jnp, library_path):
        _unset()
        if str(jax.config.jax_default_matmul_precision) != "highest":
            raise RuntimeError("Unselected model operations require global highest")
        self.jax, self.jnp = jax, jnp
        path = HERE / "vendor/selective_xf32_ffi.py"
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != BW_WRAPPER_SHA256:
            raise RuntimeError("Frozen JAX0.6 private-XF32 compatibility wrapper changed")
        spec = importlib.util.spec_from_file_location("_gencast_aligned_private_xf32", path)
        self.backend = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.backend)
        self.backend.register(library_path)
        self.library_path = str(Path(library_path).resolve())

    def batched_matmul(self, lhs, rhs, *, round_inputs=True):
        _unset()
        if round_inputs is not True:
            raise RuntimeError("Aligned BW model fast route requires bilateral RNE10")
        _shapes(lhs, rhs, self.jnp)
        # K4 is handled by explicit common padding or raw-shared policy above
        # this level. No production fast_matmul guard is silently disabled.
        if lhs.shape[2] == 4:
            raise RuntimeError("Unpadded K4 is a known vendor fallback; reject fast dispatch")
        return self.backend._call(lhs, rhs, lhs.shape[0], round_inputs=True)

    def matmul(self, lhs, rhs, *, round_inputs=True):
        prefix = tuple(lhs.shape[:-1])
        if lhs.ndim < 2 or rhs.ndim != 2:
            raise ValueError("Linear expects [...,K] and [K,N]")
        value = self.batched_matmul(lhs.reshape((1, math.prod(prefix), lhs.shape[-1])),
                                   rhs.reshape((1, *rhs.shape)), round_inputs=round_inputs)
        return value.reshape(prefix + (rhs.shape[1],))

    def metadata(self):
        return dict(platform=self.platform, algorithm="private rocBLAS XF32 mode1",
                    components=1, primitive_products=1, software_RNE=True,
                    software_RNE_format=dict(exponent_bits=8, mantissa_bits=10),
                    global_ROCBLAS_MATH_MODE=None, input_dtype="float32",
                    accumulator_dtype="float32", output_dtype="float32",
                    library_path=self.library_path, wrapper_sha256=BW_WRAPPER_SHA256,
                    fallback_policy="fail numerical qualification; never silently relabel")
