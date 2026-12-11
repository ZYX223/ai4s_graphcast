"""Bind the separately built FP32 FlagTree softmax for the four qualified widths."""
import ctypes
import hashlib
import json
import os
from pathlib import Path

import jax
import jax.numpy as jnp

from h3_port.rectangular import BUCKETS

TARGET = "gencast_masked_softmax_rne_np104"
_handle = None


def register(directory):
    global _handle
    if _handle is not None:
        return
    root = Path(directory)
    for k in BUCKETS:
        receipt = json.loads((root / f"softmax-{k}.json").read_text())
        code = root / f"softmax-{k}.hsaco"
        if (not receipt["output_rne"] or receipt["kernel"] != "gencast_masked_softmax_rne"
                or hashlib.sha256(code.read_bytes()).hexdigest() != receipt["sha256"]):
            raise ValueError("Softmax code/receipt mismatch")
        prefix = f"NP104_SOFTMAX_RNE_{k}_"
        os.environ.update({prefix+"HSACO":str(code.resolve()),prefix+"KERNEL":receipt["kernel"],
                           prefix+"SHARED_BYTES":str(receipt["shared"]),prefix+"SCRATCH_ARG_COUNT":"2"})
    _handle = ctypes.CDLL(str(root / "libsoftmax.so"))
    jax.ffi.register_ffi_target(TARGET, jax.ffi.pycapsule(_handle.GencastMaskedSoftmaxRne), platform="ROCM")


def apply(logits, mask):
    return jax.ffi.ffi_call(TARGET,jax.ShapeDtypeStruct(logits.shape,jnp.float32))(logits,mask)
