"""Bind the independently compiled BW1100 rectangular QK artifacts to JAX."""
import ctypes
import hashlib
import json
import os
from pathlib import Path
import re

from h3_port.rectangular import BUCKETS, DEPTH, QUERY

TARGET = "gencast_rectangular_qk_v1"
INSTRUCTION = "v_mmac_f32_16x16x8_tf32"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def inspect_artifacts(directory):
    root = Path(directory).resolve()
    manifest = json.loads((root / "manifest.json").read_text())
    library = root / "librectangular_qk.so"
    if digest(library) != manifest["library_sha256"]:
        raise ValueError("Rectangular typed FFI library digest differs")
    artifacts = {}
    for cols, batch in BUCKETS.items():
        folder = root / f"k{cols}"
        path = folder / "qk.hsaco"
        receipt_path = folder / "compiled.json"
        receipt = json.loads(receipt_path.read_text())
        assembly = (folder / "qk.s").read_text()
        matrix_instructions = re.findall(r"(?m)^\s*(v_(?:mmac|mfma)\S*)\s", assembly)
        shapes = [[batch, QUERY, DEPTH], [batch, DEPTH, cols], [batch, QUERY, cols]]
        if not (
            manifest["receipts_sha256"][str(cols)] == digest(receipt_path)
            and receipt["hsaco_sha256"] == digest(path)
            and receipt["logical_shapes"] == shapes
            and receipt["target"] == "gfx938"
            and receipt["tile"] == [128, 128, 32]
            and receipt["num_warps"] == 4
            and receipt["shared_bytes"] >= 0
            and receipt["scratch_arg_count"] == 2
            and receipt["precision_adapter"]["explicit_tf32_dots"] == 1
            and receipt["instruction_kinds"] == [INSTRUCTION]
            and len(matrix_instructions) == receipt["instruction_count"]
            and set(matrix_instructions) == {INSTRUCTION}
        ):
            raise ValueError(f"Invalid rectangular QK artifact Kslots={cols}")
        artifacts[cols] = (path, receipt)
    return library, artifacts


class RectangularBackend:
    platform = "bw"
    round_inputs = True

    def __init__(self, jax, jnp, directory):
        if str(jax.config.jax_default_matmul_precision) != "highest" or "ROCBLAS_MATH_MODE" in os.environ:
            raise RuntimeError("QK port requires global HIGHEST and no global rocBLAS override")
        self.jax, self.jnp = jax, jnp
        path, artifacts = inspect_artifacts(directory)
        self.artifacts = {str(cols): receipt["hsaco_sha256"] for cols, (_, receipt) in artifacts.items()}
        self.library_sha256 = digest(path)
        for cols, (hsaco, receipt) in artifacts.items():
            prefix = f"GENCAST_RECT_QK_{cols}_"
            os.environ.update({
                prefix + "HSACO": str(hsaco),
                prefix + "KERNEL": receipt["kernel_name"],
                prefix + "SHARED_BYTES": str(receipt["shared_bytes"]),
                prefix + "SCRATCH_ARG_COUNT": str(receipt["scratch_arg_count"]),
            })
        self.library = ctypes.CDLL(str(path), mode=ctypes.RTLD_GLOBAL)
        self.jax.ffi.register_ffi_target(
            TARGET, jax.ffi.pycapsule(self.library.GencastRectangularQkMatmul),
            platform="ROCM", api_version=1,
        )
        self.library.GencastRectangularQkLaunchCount.argtypes = []
        self.library.GencastRectangularQkLaunchCount.restype = ctypes.c_uint64

    def launch_count(self):
        return int(self.library.GencastRectangularQkLaunchCount())

    def batched_matmul(self, lhs, rhs, *, round_inputs=True):
        cols = rhs.shape[-1]
        batch = BUCKETS.get(cols)
        if (
            round_inputs is not True or "ROCBLAS_MATH_MODE" in os.environ
            or lhs.shape != (batch, QUERY, DEPTH) or rhs.shape != (batch, DEPTH, cols)
            or lhs.dtype != self.jnp.float32 or rhs.dtype != self.jnp.float32
        ):
            raise ValueError(f"Unqualified rectangular QK operands: {lhs.shape}, {rhs.shape}")
        result = self.jax.ShapeDtypeStruct((batch, QUERY, cols), self.jnp.float32)
        return self.jax.ffi.ffi_call(TARGET, result)(lhs, rhs)

    def metadata(self):
        return {"platform": self.platform, "algorithm": "FlagTree native XF32",
                "ffi_target": TARGET, "Bilateral_RNE": True, "FP32_accumulation": True,
                "xf32_instruction": INSTRUCTION, "library_sha256": self.library_sha256,
                "hsaco_by_key_slots": self.artifacts}
