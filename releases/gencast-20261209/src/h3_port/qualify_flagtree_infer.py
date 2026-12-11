"""Verify full-shape FlagTree QK through JAX FFI on the selected HCU."""

import argparse
import gc
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import sys

ROOT = next(
    parent for parent in Path(__file__).resolve().parents
    if (parent / "gencast/infer/runtime").is_dir()
)
RUNTIME = ROOT / "gencast/infer/runtime"
if not (RUNTIME / "flagtree_backend.py").is_file():
    RUNTIME = RUNTIME / "bw1100"
sys.path.insert(0, str(RUNTIME))

from flagtree_backend import FlagTreeBWBackend, LHS_SHAPE, OUT_SHAPE, RHS_SHAPE, TARGET, sha256


def save(output, report):
    temporary = output.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, indent=2) + "\n")
    temporary.replace(output)


def run(args, report):
    import jax
    import jax.numpy as jnp
    import jaxlib

    if (jax.__version__, jaxlib.__version__) != ("0.6.0", "0.6.0"):
        raise RuntimeError("JAX and jaxlib must both be 0.6.0")
    jax.config.update("jax_default_matmul_precision", "highest")
    jax.config.update("jax_enable_compilation_cache", False)
    devices = jax.devices()
    if len(devices) != 1 or devices[0].platform not in ("gpu", "rocm"):
        raise RuntimeError(f"Expected one visible ROCm device, got {devices}")
    from h3_port.device_binding import physical_card
    verified_physical_hcu = physical_card()
    backend = FlagTreeBWBackend(jax, jnp, args.library, args.compiled_dir)
    report.update(
        jax=jax.__version__, jaxlib=jaxlib.__version__, device=str(devices[0]),
        physical_hcu=verified_physical_hcu,
        backend=backend.metadata(), GPU_executed=False,
        hsaco_sha256=backend.receipt["hsaco_sha256"],
        instruction_kinds=backend.receipt["instruction_kinds"],
        library_sha256=backend.library_sha256,
        native_shape=[list(LHS_SHAPE), list(RHS_SHAPE), list(OUT_SHAPE)],
        compiled_receipt_sha256=sha256(args.compiled_dir / "compiled.json"),
        runtime_manifest_sha256=sha256(RUNTIME / "runtime-manifest.json"),
    )
    lowered = jax.jit(backend.batched_matmul).lower(
        jax.ShapeDtypeStruct(LHS_SHAPE, jnp.float32),
        jax.ShapeDtypeStruct(RHS_SHAPE, jnp.float32),
    )
    hlo = str(lowered.compiler_ir(dialect="stablehlo"))
    if hlo.count(TARGET) != 1 or "stablehlo.custom_call" not in hlo:
        raise RuntimeError("Lowered QK does not contain one FlagTree FFI target")
    (args.output.parent / "qualification.stablehlo.mlir").write_text(hlo)
    compiled = lowered.compile()
    reduce_minmax = jax.jit(lambda y: (jnp.min(y), jnp.max(y)))
    initial_launches = backend.launch_count()

    def apply(lhs, rhs):
        lhs_device = jax.device_put(lhs).block_until_ready()
        rhs_device = jax.device_put(rhs).block_until_ready()
        start = time.perf_counter()
        before = backend.launch_count()
        result = compiled(lhs_device, rhs_device).block_until_ready()
        elapsed = time.perf_counter() - start
        if backend.launch_count() != before + 1:
            raise RuntimeError("Expected exactly one FlagTree HCU launch for each QK call")
        report["GPU_executed"] = True
        return result, elapsed

    def check_uniform(lhs, rhs, expected, **details):
        result, seconds = apply(lhs, rhs)
        low, high = [float(x.block_until_ready()) for x in reduce_minmax(result)]
        row = dict(details, expected=float(expected), min=low, max=high,
                   elapsed_seconds=seconds, passed=bool(math.isfinite(low) and low == high == expected))
        report["witnesses"].append(row)
        save(args.output, report)
        print(json.dumps(row), flush=True)
        del result
        gc.collect()
        if not row["passed"]:
            raise RuntimeError(f"FlagTree QK witness failed: {row}")

    raw = np.float32(1 + 3 * 2 ** -12)
    rounded = np.float32(1 + 2 ** -10)
    for position in (0, 127):
        for side in ("lhs", "rhs"):
            lhs = np.zeros(LHS_SHAPE, dtype=np.float32)
            rhs = np.zeros(RHS_SHAPE, dtype=np.float32)
            lhs[:, :, position] = raw if side == "lhs" else 1
            rhs[:, position, :] = raw if side == "rhs" else 1
            check_uniform(lhs, rhs, rounded, kind="low_bit_RNE", side=side,
                          original_K_position=position, original_FP32=float(raw))
            del lhs, rhs

    # Every term and partial sum is exactly representable in FP32. The final
    # result is not representable as FP16 or XF32 around one.
    lhs = np.ones(LHS_SHAPE, dtype=np.float32)
    rhs = np.full(RHS_SHAPE, 2 ** -15, dtype=np.float32)
    rhs[:, 0, :] = 1
    check_uniform(lhs, rhs, np.float32(1 + 127 * 2 ** -15), kind="FP32_accumulation")
    del lhs, rhs

    lhs = np.zeros(LHS_SHAPE, dtype=np.float32)
    rhs = np.zeros(RHS_SHAPE, dtype=np.float32)
    batch_values = np.arange(1, LHS_SHAPE[0] + 1, dtype=np.float32)
    lhs[:, 0, -1], lhs[:, -1, -1] = batch_values, -batch_values
    rhs[:, -1, 0], rhs[:, -1, -1] = 2, -3
    result, seconds = apply(lhs, rhs)
    sample = jax.jit(lambda y: jnp.stack(
        (y[:, 0, 0], y[:, 0, -1], y[:, -1, 0], y[:, -1, -1], y[:, 513, 1025]),
        axis=1,
    ))
    actual = np.asarray(sample(result).block_until_ready())
    expected = batch_values[:, None] * np.array([2, -3, -2, 3, 0], dtype=np.float32)
    passed = bool(np.array_equal(actual, expected))
    report["witnesses"].append(dict(kind="batch_and_edge_layout", actual=actual.tolist(),
                                    expected=expected.tolist(), elapsed_seconds=seconds, passed=passed))
    if not passed:
        raise RuntimeError("FlagTree QK changed batch strides or edge tiles")
    report["flagTree_QK_HCU_launches"] = backend.launch_count() - initial_launches
    if report["flagTree_QK_HCU_launches"] != len(report["witnesses"]):
        raise RuntimeError("FlagTree HCU launch count differs from the completed witnesses")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--compiled-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise RuntimeError("Use a new qualification output path")
    report = dict(status="RUNNING", passed=False, whole_model_compile=False, witnesses=[])
    save(args.output, report)
    try:
        run(args, report)
    except Exception as error:
        report.update(status="FAILED", error=repr(error))
        save(args.output, report)
        raise
    report.update(status="PASSED", passed=True)
    save(args.output, report)
    print(json.dumps(dict(status=report["status"], witnesses=len(report["witnesses"]),
                          backend=report["backend"])), flush=True)


if __name__ == "__main__":
    main()
