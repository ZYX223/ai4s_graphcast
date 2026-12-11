"""Small random native-QK layout/curried-FFI check against independent CPU f64."""

import argparse, pathlib, sys, os, json, hashlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "gencast/infer"))


def sha(p):
    return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=pathlib.Path, required=True)
    a = p.parse_args()
    if a.output.exists() or "ROCBLAS_MATH_MODE" in os.environ:
        raise RuntimeError("Fresh result and truly unset mode required")
    import jax, jax.numpy as jnp, numpy as np, jaxlib

    if jax.__version__ != jaxlib.__version__ or jax.__version__ != "0.6.0":
        raise RuntimeError("Actual0.6 API required")
    jax.config.update("jax_default_matmul_precision", "highest")
    jax.config.update("jax_threefry_partitionable", False)
    jax.config.update("jax_default_prng_impl", "threefry2x32")
    from runtime.aligned_backend import BWBackend
    from runtime.aligned_selector import call_specs, execute_call

    backend = BWBackend(jax, jnp, ROOT / "native/libgencast_selective_xf32_ffi.so")
    case = dict(call_specs("QK", k4_policy="pad32")[0])
    case.update(
        lhs_shape=[1, 1, 8, 4, 128],
        rhs_shape=[1, 1, 7, 4, 128],
        output_shape=[1, 1, 4, 8, 7],
        B=4,
        M=8,
        N=7,
    )
    rng = np.random.default_rng(20260828)
    lhs = rng.normal(size=case["lhs_shape"]).astype(np.float32)
    rhs = rng.normal(size=case["rhs_shape"]).astype(np.float32)

    def rne(v):
        bits = np.ascontiguousarray(v).view(np.uint32)
        return (
            (bits + np.uint32(0xFFF) + ((bits >> 13) & 1)) & np.uint32(0xFFFFE000)
        ).view(np.float32)

    reference = np.einsum(
        "bnqhd,bnkhd->bnhqk", rne(lhs).astype(np.float64), rne(rhs).astype(np.float64)
    )
    output = np.asarray(
        jax.jit(lambda l, r: execute_call(case, l, r, backend=backend, jnp=jnp))(
            lhs, rhs
        ).block_until_ready()
    )
    relative = float(
        np.linalg.norm(output.astype(np.float64) - reference)
        / np.linalg.norm(reference)
    )
    key = jax.random.fold_in(jax.random.PRNGKey(20260828), 0)
    _, first = jax.random.split(key)
    bits = np.asarray(jax.random.bits(first, shape=(32,), dtype=np.uint32))
    normal = np.asarray(jax.random.normal(first, shape=(4, 8), dtype=np.float32))
    result = dict(
        schema="gencast.jax060.bw.qk_layout_gate.v1",
        passed=bool(
            output.shape == (1, 1, 4, 8, 7)
            and np.isfinite(output).all()
            and relative < 1e-5
        ),
        GPU_executed=True,
        physical_hcu=int(os.environ["ROCR_VISIBLE_DEVICES"]),
        jax=jax.__version__,
        jaxlib=jaxlib.__version__,
        group="QK",
        runtime_manifest_sha256=sha(
            ROOT / "gencast/infer/runtime/runtime-manifest.json"
        ),
        library_sha256=sha(ROOT / "native/libgencast_selective_xf32_ffi.so"),
        lhs_shape=case["lhs_shape"],
        rhs_shape=case["rhs_shape"],
        output_shape=list(output.shape),
        relative_l2=relative,
        cpu_reference="float64 native QK einsum of independently integer-RNE10 operands",
        scope="Small-leading random layout control; full-native QK numerical precision is separately qualified, not inferred from this potentially fallback-prone small geometry",
        random_bits_sha256=hashlib.sha256(bits.tobytes()).hexdigest(),
        random_normal_sha256=hashlib.sha256(normal.tobytes()).hexdigest(),
        jax_threefry_partitionable=False,
        jax_default_prng_impl="threefry2x32",
        default_ROCBLAS_MATH_MODE=None,
        full_model_compile=False,
    )
    a.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
