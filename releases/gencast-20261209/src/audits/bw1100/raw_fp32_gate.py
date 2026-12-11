#!/usr/bin/env python3
"""Small original-input FP32 GEMM/einsum and compiler gates; no model graph."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import traceback

from gencast.infer.official import verify_source, sha, write_json

CASES = [
    ("G2M267", 267, 512),
    ("LINEAR512", 512, 512),
    ("FFN_DOWN2048", 2048, 512),
    ("K4_NATIVE", 4, 512),
    ("NORM16_NATIVE", 16, 1024),
]


def witness_values(np):
    return dict(
        low=np.nextafter(np.float32(1), np.float32(2)),
        above_half=np.float32(1 + 3 * 2**-12),
        tie_even=np.float32(1 + 2**-11),
        tie_odd=np.float32(1 + 3 * 2**-11),
    )


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project", type=Path, required=True)
    p.add_argument("--source-manifest", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--hcu", type=int, required=True)
    p.add_argument("--run-gpu", action="store_true")
    args = p.parse_args(argv)
    verify_source(args.project, args.source_manifest)
    if not args.run_gpu:
        print(
            json.dumps(
                dict(
                    status="PLAN_ONLY",
                    GPU_started=False,
                    full_model_compile=False,
                    cases=CASES,
                    QK="original bnqhd,bnkhd->bnhqk",
                    AV="original bnhqk,bnkhd->bnqhd, K10273",
                    scope="Representative small leading dimensions; full contraction K; not every full-geometry kernel",
                )
            )
        )
        return 0
    if "jax" in sys.modules or "ROCBLAS_MATH_MODE" in os.environ:
        raise RuntimeError(
            "Fresh default-FP32 process with global math mode absent required"
        )
    if args.output_dir.exists():
        raise RuntimeError("Gate output exists; preserve evidence")
    args.output_dir.mkdir(parents=True)
    os.environ.update(
        JAX_PLATFORMS="rocm",
        JAX_DEFAULT_MATMUL_PRECISION="highest",
        JAX_ENABLE_COMPILATION_CACHE="false",
    )
    os.environ.pop("JAX_COMPILATION_CACHE_DIR", None)
    import numpy as np
    import jax
    import jax.numpy as jnp

    report = dict(
        schema="gencast.bw_native_full_fp32.qualification.v1",
        passed=False,
        GPU_executed=False,
        physical_hcu=args.hcu,
        source_manifest_sha256=sha(args.source_manifest),
        process_ROCBLAS_MATH_MODE=None,
        private_XF32_handle_used=False,
        manual_RNE10_in_model_path=False,
        model_loaded=False,
        full_model_compile=False,
        cases=[],
        scope="Representative native APIs and full K with small leading dimensions; no full-model accuracy claim",
    )
    try:
        if jax.__version__.split("+")[0] != "0.6.0" or len(jax.devices()) != 1:
            raise RuntimeError("One BW device and JAX0.6.0 required")
        platform = str(jax.lib.xla_bridge.get_backend().platform_version)
        if not any(x in platform.lower() for x in ("rocm", "hip", "dtk")):
            raise RuntimeError("Expected BW ROCm backend")
        jax.config.update("jax_default_matmul_precision", "highest")
        jax.config.update("jax_enable_compilation_cache", False)
        report.update(
            jax=jax.__version__,
            jaxlib=__import__("jaxlib").__version__,
            platform=platform,
        )
        geometries = []
        for name, k, n in CASES:
            geometries.append(
                (
                    name,
                    (8, 1, k),
                    (k, n),
                    lambda a, b: jnp.dot(a, b, precision=jax.lax.Precision.HIGHEST),
                    lambda a, b: np.dot(a, b),
                    2,
                    0,
                )
            )
        geometries.extend(
            [
                (
                    "QK",
                    (1, 1, 8, 4, 128),
                    (1, 1, 8, 4, 128),
                    lambda a, b: jnp.einsum(
                        "bnqhd,bnkhd->bnhqk", a, b, precision=jax.lax.Precision.HIGHEST
                    ),
                    lambda a, b: np.einsum("bnqhd,bnkhd->bnhqk", a, b, optimize=True),
                    4,
                    4,
                ),
                (
                    "AV_K10273",
                    (1, 1, 4, 4, 10273),
                    (1, 1, 10273, 4, 128),
                    lambda a, b: jnp.einsum(
                        "bnhqk,bnkhd->bnqhd", a, b, precision=jax.lax.Precision.HIGHEST
                    ),
                    lambda a, b: np.einsum("bnhqk,bnkhd->bnqhd", a, b, optimize=True),
                    4,
                    2,
                ),
            ]
        )
        rng = np.random.default_rng(20260828)
        for name, ashape, bshape, operation, reference, ac, bc in geometries:
            compiled = (
                jax.jit(operation)
                .lower(
                    jax.ShapeDtypeStruct(ashape, jnp.float32),
                    jax.ShapeDtypeStruct(bshape, jnp.float32),
                )
                .compile()
            )
            result = dict(
                name=name, lhs_shape=ashape, rhs_shape=bshape, raw_input_witnesses={}
            )
            for side in ("lhs", "rhs"):
                observed = {}
                for label, value in witness_values(np).items():
                    a = np.zeros(ashape, np.float32)
                    b = np.zeros(bshape, np.float32)
                    ai = [slice(None)] * len(ashape)
                    bi = [slice(None)] * len(bshape)
                    ai[ac] = 0
                    bi[bc] = 0
                    a[tuple(ai)] = value if side == "lhs" else 1
                    b[tuple(bi)] = value if side == "rhs" else 1
                    y = compiled(a, b).block_until_ready()
                    bits = np.asarray(y).view(np.uint32)
                    expected = int(value.view(np.uint32))
                    # Negative control is isolated to this gate and never installed as a model hook.
                    qa = jax.lax.reduce_precision(jnp.asarray(a), 8, 10)
                    qb = jax.lax.reduce_precision(jnp.asarray(b), 8, 10)
                    control = np.asarray(compiled(qa, qb).block_until_ready()).view(
                        np.uint32
                    )
                    expected_control = int(
                        np.asarray(
                            jax.lax.reduce_precision(jnp.asarray(value), 8, 10)
                        ).view(np.uint32)
                    )
                    passed = bool(
                        np.all(bits == expected) and np.all(control == expected_control)
                    )
                    observed[label] = dict(
                        passed=passed,
                        raw_bits=expected,
                        first_output_bits=int(bits.flat[0]),
                        rne_control_bits=expected_control,
                        first_control_bits=int(control.flat[0]),
                    )
                    if not passed:
                        raise RuntimeError(
                            "Raw operand precision gate failed: "
                            + name
                            + "/"
                            + side
                            + "/"
                            + label
                        )
                result["raw_input_witnesses"][side] = observed
            a = rng.normal(size=ashape).astype(np.float32)
            b = rng.normal(size=bshape).astype(np.float32)
            actual = np.asarray(compiled(a, b).block_until_ready())
            ref = reference(a.astype(np.float64), b.astype(np.float64))
            rel = float(
                np.linalg.norm(actual.astype(np.float64) - ref) / np.linalg.norm(ref)
            )
            result.update(
                relative_l2_vs_cpu_float64=rel,
                passed=bool(np.isfinite(actual).all() and rel < 1e-5),
            )
            report["cases"].append(result)
            report["GPU_executed"] = True
            write_json(args.output_dir / "result.json", report)
            if not result["passed"]:
                raise RuntimeError("FP32 numerical reference gate failed: " + name)

        @jax.jit
        def tiny(x, key):
            return jnp.stack(
                (
                    jnp.exp(x),
                    jnp.sin(x),
                    jax.lax.rsqrt(x * x + 1),
                    jax.random.normal(key, x.shape),
                    jax.nn.gelu(x),
                )
            )

        out = np.asarray(
            tiny(
                jnp.asarray(np.linspace(-1, 1, 512, dtype=np.float32)),
                jax.random.PRNGKey(20260828),
            ).block_until_ready()
        )
        if not np.isfinite(out).all():
            raise RuntimeError("Small non-matrix JIT failed")
        report.update(
            passed=True,
            status="PASSED",
            small_nonmatrix_jit_passed=True,
            completed_at_utc=datetime.now(timezone.utc).isoformat(),
        )
        write_json(args.output_dir / "result.json", report)
        print(json.dumps(report, indent=2))
        return 0
    except BaseException as exc:
        report.update(
            status="FAILED", error=repr(exc), traceback=traceback.format_exc()
        )
        write_json(args.output_dir / "result.json", report)
        raise


if __name__ == "__main__":
    raise SystemExit(main())
