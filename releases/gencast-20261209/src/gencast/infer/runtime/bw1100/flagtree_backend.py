"""QK-only JAX dispatch to the verified Nov09 FlagTree HCU code object."""

import ctypes
import hashlib
import json
import os
from pathlib import Path
import re


TARGET = "gencast_flagtree_qk_matmul_v1"
LHS_SHAPE = (16, 10273, 128)
RHS_SHAPE = (16, 128, 10273)
OUT_SHAPE = (16, 10273, 10273)
XF32_INSTRUCTION = "v_mmac_f32_16x16x8_tf32"
_registration = None


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_code_object(compiled_dir):
    root = Path(compiled_dir).resolve(strict=True)
    receipt = json.loads((root / "compiled.json").read_text())
    hsaco = root / "qk.hsaco"
    if sha256(hsaco) != receipt["hsaco_sha256"]:
        raise RuntimeError("FlagTree HSACO differs from the compiler receipt")
    shapes = tuple(tuple(shape) for shape in receipt["logical_shapes"])
    if shapes != (LHS_SHAPE, RHS_SHAPE, OUT_SHAPE):
        raise RuntimeError("Compiler receipt differs from the full QK operand contract")
    if receipt["precision_adapter"]["explicit_tf32_dots"] != 1:
        raise RuntimeError("Compiler receipt does not bind the qualified XF32 lowering")
    isa = (root / "qk.s").read_text()
    matrix_ops = re.findall(r"(?m)^\s*(v_(?:mmac|mfma)\S*)\s", isa)
    if (
        set(matrix_ops) != {XF32_INSTRUCTION}
        or len(matrix_ops) != receipt["instruction_count"]
        or receipt["instruction_kinds"] != [XF32_INSTRUCTION]
    ):
        raise RuntimeError("FlagTree QK assembly does not match the expected XF32 instruction")
    if (
        receipt["scratch_arg_count"] not in (0, 1, 2)
        or receipt["num_warps"] != 4
        or receipt["shared_bytes"] < 0
    ):
        raise RuntimeError("FlagTree launch metadata does not match the QK FFI wrapper")
    return hsaco, receipt


class FlagTreeBWBackend:
    platform = "bw"
    round_inputs = True

    def __init__(self, jax, jnp, library_path, compiled_dir):
        global _registration
        if "ROCBLAS_MATH_MODE" in os.environ:
            raise RuntimeError("Global rocBLAS math mode must be unset")
        if str(jax.config.jax_default_matmul_precision) != "highest":
            raise RuntimeError("Unselected model operations require global highest")
        self.jax = jax
        self.jnp = jnp
        library_path = Path(library_path).resolve(strict=True)
        hsaco, receipt = verify_code_object(compiled_dir)
        self.receipt = receipt
        self.library_path = library_path
        self.library_sha256 = sha256(library_path)
        key = (str(library_path), self.library_sha256, str(hsaco), receipt["hsaco_sha256"])
        if _registration is None:
            os.environ.update(
                FLAGTREE_QK_HSACO=str(hsaco),
                FLAGTREE_QK_KERNEL=receipt["kernel_name"],
                FLAGTREE_QK_SHARED_BYTES=str(receipt["shared_bytes"]),
                FLAGTREE_QK_SCRATCH_ARG_COUNT=str(receipt["scratch_arg_count"]),
            )
            library = ctypes.CDLL(str(library_path), mode=ctypes.RTLD_GLOBAL)
            jax.ffi.register_ffi_target(
                TARGET, jax.ffi.pycapsule(library.GencastFlagtreeQkMatmul),
                platform="ROCM", api_version=1,
            )
            _registration = (key, library)
        elif _registration[0] != key:
            raise RuntimeError("QK target already registered with a different code object")
        self._launch_count = _registration[1].GencastFlagtreeQkLaunchCount
        self._launch_count.argtypes = []
        self._launch_count.restype = ctypes.c_uint64

    def launch_count(self):
        return int(self._launch_count())

    def batched_matmul(self, lhs, rhs, *, round_inputs=True):
        if round_inputs is not True or "ROCBLAS_MATH_MODE" in os.environ:
            raise RuntimeError("FlagTree QK requires bilateral RNE and unset global math mode")
        if tuple(lhs.shape) != LHS_SHAPE or tuple(rhs.shape) != RHS_SHAPE:
            raise ValueError(f"Unqualified FlagTree QK shapes {lhs.shape}, {rhs.shape}")
        if lhs.dtype != self.jnp.float32 or rhs.dtype != self.jnp.float32:
            raise TypeError("FlagTree QK requires original FP32 inputs")
        # The Nov09 precision adapter applies RNE on both inputs inside the kernel.
        result = self.jax.ShapeDtypeStruct(OUT_SHAPE, self.jnp.float32)
        return self.jax.ffi.ffi_call(TARGET, result)(lhs, rhs)

    def matmul(self, lhs, rhs, *, round_inputs=True):
        raise RuntimeError("The FlagTree backend is qualified only for Attention QK")

    def metadata(self):
        return dict(
            platform=self.platform, algorithm="FlagTree native XF32", components=1,
            primitive_products=1, software_RNE=True,
            software_RNE_format=dict(exponent_bits=8, mantissa_bits=10),
            rounding_location="FlagTree kernel, both operands",
            global_ROCBLAS_MATH_MODE=None, input_dtype="float32",
            accumulator_dtype="float32", output_dtype="float32",
            library_path=str(self.library_path), library_sha256=self.library_sha256,
            ffi_target=TARGET, flagtree_kernel=self.receipt["kernel_name"],
            launch_counter_symbol="GencastFlagtreeQkLaunchCount",
            flagtree_hsaco_sha256=self.receipt["hsaco_sha256"],
            xf32_instruction=XF32_INSTRUCTION,
            fallback_policy="raise on unqualified shape, code object or launch",
        )
