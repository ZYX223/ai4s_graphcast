#!/usr/bin/env python3
"""Full-native G2 head/tail low-bit qualification; scalar transfers only."""

import argparse, gc, hashlib, json, os, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PINNED_RUNTIME = "40300239aa8813cc394c918e0429bb472e87419fc2f26af34a40793b7f9c96c9"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def write(p, value):
    p = Path(p)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    tmp.replace(p)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--library", type=Path, required=True)
    p.add_argument("--wrapper", type=Path)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--run-gpu", action="store_true")
    a = p.parse_args()
    sys.path.insert(0, str(ROOT / "gencast/infer"))
    from runtime.aligned_selector import call_specs, execute_call

    cases = call_specs("QK", k4_policy="pad32")
    cases.sort(key=lambda c: (c["K"] != 267, c["K"] != 1536, c["case_id"]))
    if not a.run_gpu:
        print(
            json.dumps(dict(GPU_started=False, whole_model_compile=False, cases=cases))
        )
        return 0
    if "ROCBLAS_MATH_MODE" in os.environ:
        raise RuntimeError("Global mode must be truly unset")
    manifest_path = ROOT / "gencast/infer/runtime/runtime-manifest.json"
    if sha(manifest_path) != PINNED_RUNTIME:
        raise RuntimeError("Unexpected shared runtime revision")
    manifest = json.loads(manifest_path.read_text())
    for name, digest in manifest["files"].items():
        if sha(ROOT / "gencast/infer/runtime" / name) != digest:
            raise RuntimeError("Shared runtime changed")
    if a.output_dir.exists():
        raise RuntimeError("Preserve previous supplement")
    a.output_dir.mkdir(parents=True)
    import jax, jax.numpy as jnp, numpy as np

    assert jax.__version__ == "0.6.0" and __import__("jaxlib").__version__ == "0.6.0"
    jax.config.update("jax_threefry_partitionable", False)
    jax.config.update("jax_default_prng_impl", "threefry2x32")
    jax.config.update("jax_default_matmul_precision", "highest")
    jax.config.update("jax_enable_compilation_cache", False)
    from runtime.aligned_backend import BWBackend

    backend = BWBackend(jax, jnp, a.library)

    class RawPrivate:
        round_inputs = False

        def batched_matmul(self, lhs, rhs, *, round_inputs=False):
            if round_inputs:
                raise RuntimeError("Raw diagnostic must not insert RNE")
            return backend.backend._call(lhs, rhs, lhs.shape[0], round_inputs=False)

    raw_backend = RawPrivate()
    value = np.float32(1 + 3 * 2**-12)
    expected_raw = np.float32(1)
    expected_rne = np.float32(1 + 2**-10)
    report = dict(
        jax=jax.__version__,
        jaxlib=__import__("jaxlib").__version__,
        schema="gencast.aligned.bw.all_shapes_head_tail.v1",
        passed=False,
        GPU_executed=False,
        platform="bw",
        group="QK",
        k4_policy="pad32",
        runtime_manifest_sha256=sha(manifest_path),
        runtime_files_sha256=manifest["files"],
        library_sha256=sha(a.library),
        process_ROCBLAS_MATH_MODE=None,
        physical_hcu=os.environ.get("ROCR_VISIBLE_DEVICES"),
        algorithm="private_XF32",
        bilateral_software_RNE=True,
        model_loaded=False,
        whole_model_compile=False,
        scope="Only QK-01 selected native-shape record, original full M/N/K/layout; one nonzero contraction term at original head and tail; GPU min/max scalars over complete output; not real-activation or general-accuracy test",
        cases=[],
    )
    write(a.output_dir / "result.json", report)
    for case in cases:
        started = time.perf_counter()
        record = dict(
            case_id=case["case_id"],
            kind=case["kind"],
            native_lhs_shape=case["lhs_shape"],
            native_rhs_shape=case["rhs_shape"],
            native_output_shape=case["output_shape"],
            B=case["B"],
            M=case["M"],
            N=case["N"],
            K=case["K"],
            effective_K=case["effective_K"],
            canonical_layout=case["canonical_layout"],
            passed=True,
            witnesses=[],
        )
        write(
            a.output_dir / "heartbeat.json",
            dict(
                state="RUNNING",
                case_id=case["case_id"],
                completed_cases=len(report["cases"]),
                total_cases=1,
                whole_model_compile=False,
                at_unix=time.time(),
            ),
        )
        abstract = (
            jax.ShapeDtypeStruct(tuple(case["lhs_shape"]), jnp.float32),
            jax.ShapeDtypeStruct(tuple(case["rhs_shape"]), jnp.float32),
        )
        raw = (
            jax.jit(lambda l, r: execute_call(case, l, r, backend=raw_backend, jnp=jnp))
            .lower(*abstract)
            .compile()
        )
        rounded = (
            jax.jit(lambda l, r: execute_call(case, l, r, backend=backend, jnp=jnp))
            .lower(*abstract)
            .compile()
        )
        reduce_minmax = jax.jit(lambda y: (jnp.min(y), jnp.max(y)))
        for position in (0, case["K"] - 1):
            for side in ("lhs", "rhs"):
                lhs = np.zeros(tuple(case["lhs_shape"]), np.float32)
                rhs = np.zeros(tuple(case["rhs_shape"]), np.float32)
                li = [slice(None)] * lhs.ndim
                ri = [slice(None)] * rhs.ndim
                if case["kind"] == "qk":
                    li[4] = position
                    ri[4] = position
                else:
                    li[-1] = position
                    ri[0] = position
                lhs[tuple(li)] = value if side == "lhs" else np.float32(1)
                rhs[tuple(ri)] = value if side == "rhs" else np.float32(1)
                lhs = jax.device_put(lhs)
                rhs = jax.device_put(rhs)
                row = dict(
                    side=side,
                    original_K_position=position,
                    input_float32=float(value),
                    input_bits=int(value.view(np.uint32)),
                )
                for name, compiled, expected in [
                    ("raw_private_XF32", raw, expected_raw),
                    ("bilateral_RNE_private_XF32", rounded, expected_rne),
                ]:
                    output = compiled(lhs, rhs)
                    minimum, maximum = reduce_minmax(output)
                    lower = float(np.asarray(minimum.block_until_ready()))
                    upper = float(np.asarray(maximum.block_until_ready()))
                    passed = bool(
                        np.isfinite(lower)
                        and np.isfinite(upper)
                        and lower == float(expected)
                        and upper == float(expected)
                    )
                    row[name] = dict(
                        min=lower, max=upper, expected=float(expected), passed=passed
                    )
                    record["passed"] &= passed
                    report["GPU_executed"] = True
                    del output, minimum, maximum
                record["witnesses"].append(row)
                del lhs, rhs
                gc.collect()
        record["wall_seconds_for_qualification"] = time.perf_counter() - started
        report["cases"].append(record)
        write(a.output_dir / "result.json", report)
        del raw, rounded, reduce_minmax
        gc.collect()
        jax.clear_caches()
    report["passed"] = len(report["cases"]) == 1 and all(
        c["passed"] for c in report["cases"]
    )
    report["status"] = "PASSED" if report["passed"] else "FAILED"
    write(a.output_dir / "result.json", report)
    write(
        a.output_dir / "heartbeat.json",
        dict(
            state=report["status"],
            completed_cases=1,
            total_cases=1,
            whole_model_compile=False,
            at_unix=time.time(),
        ),
    )
    print(
        json.dumps(
            dict(
                status=report["status"],
                completed_cases=1,
                failed_cases=[c["case_id"] for c in report["cases"] if not c["passed"]],
            )
        )
    )
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
