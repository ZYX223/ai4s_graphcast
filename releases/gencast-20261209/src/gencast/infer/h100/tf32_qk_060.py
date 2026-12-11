#!/usr/bin/env python3
"""QK-only full-native-shape JAX 0.6 H100 precision gate; no model JIT."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone

CASES = ("QK-01",)
RUNTIME_SHA = "e188611812c1af88530465667485361f23fb9a05b9091b6446ab7fa5487aa876"
BACKEND_SHA = "e9d15c8e097f18bffce60b8477b3c71d3d7978bcbd29c8579e585401646ca8f6"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: tf32_qk_060.py OUTPUT_JSON EXPECTED_GPU_UUID")
    output, expected_uuid = Path(sys.argv[1]), sys.argv[2]
    if output.exists():
        raise RuntimeError("Preserve prior QK full-native gate")
    if "jax" in sys.modules or os.environ.get("NVIDIA_TF32_OVERRIDE") is not None:
        raise RuntimeError("Fresh process and genuinely unset NVIDIA override required")
    if os.environ.get("JAX_DEFAULT_MATMUL_PRECISION") != "highest":
        raise RuntimeError("Unselected global precision must be highest")
    rows = [x.strip().split(",") for x in subprocess.check_output(
        ["nvidia-smi", "--query-gpu=uuid,name", "--format=csv,noheader"], text=True).splitlines() if x.strip()]
    if len(rows) != 1 or rows[0][0] != expected_uuid or "H100" not in rows[0][1]:
        raise RuntimeError("Independent physical H100 GPU UUID mismatch")
    os.environ["JAX_PLATFORMS"] = "cuda"
    os.environ["JAX_ENABLE_COMPILATION_CACHE"] = "false"
    import numpy as np
    import jax
    import jaxlib
    import jax.numpy as jnp
    from jax import lax
    if (jax.__version__.split("+", 1)[0], jaxlib.__version__.split("+", 1)[0]) != ("0.6.0", "0.6.0"):
        raise RuntimeError("Exact JAX/jaxlib 0.6.0 required")
    jax.config.update("jax_default_matmul_precision", "highest")
    jax.config.update("jax_enable_compilation_cache", False)
    devices = jax.local_devices()
    if len(devices) != 1 or "H100" not in devices[0].device_kind:
        raise RuntimeError("Exactly one H100 must be visible")
    sys.path.insert(0, "/aligned-runtime")
    from aligned_backend import H100Backend
    from aligned_selector import call_specs, execute_call
    if sha("/aligned-runtime/aligned_backend.py") != BACKEND_SHA or sha("/aligned-runtime/runtime-manifest.json") != RUNTIME_SHA:
        raise RuntimeError("Shared runtime identity differs")
    backend = H100Backend(jax, jnp)
    if backend.metadata()["algorithm"] != "native_JAX_HIGH":
        raise RuntimeError("Native single-product HIGH route changed")
    specs = {x["case_id"]: x for x in call_specs("QK", k4_policy="pad32")}
    if set(CASES) != set(specs) or len(CASES) != len(specs) or len(specs) != 1:
        raise RuntimeError("QK-only geometry set differs")
    value = np.float32(1 + 3 * 2**-12)
    raw_bits = int(np.asarray(value).view(np.uint32))
    tf32_bits = (raw_bits + 0xFFF + ((raw_bits >> 13) & 1)) & 0xFFFFE000
    report = dict(schema="gencast.h100_qk_jax060_fullnative_high.v1",
                  started_at_utc=datetime.now(timezone.utc).isoformat(), platform="h100",
                  gpu_uuid=expected_uuid, group="QK", k4_policy="pad32",
                  selected_linear_count=0, GPU_executed=True,
                  passed=False, model_run=False, NVIDIA_TF32_OVERRIDE=None,
                  JAX_DEFAULT_MATMUL_PRECISION="highest", algorithm="native_JAX_HIGH",
                  jax=jax.__version__, jaxlib=jaxlib.__version__,
                  runtime_manifest_sha256=RUNTIME_SHA, backend_sha256=BACKEND_SHA,
                  cases=[], scope="QK-01 actual full native geometry B16 M/N10273 K128, K head/tail and both operand sides. One selected HIGH dot with f32 inputs/output/accumulation; HIGHEST raw control. No whole-model JIT.")

    class HighestBackend:
        round_inputs = False

        def batched_matmul(self, left, right, *, round_inputs=False):
            if round_inputs is not False:
                raise RuntimeError("Control may not round inputs")
            return lax.dot_general(left, right, (((2,), (1,)), ((0,), (0,))),
                                   precision=lax.Precision.HIGHEST)

    for case_id in CASES:
        spec = specs[case_id]
        item = dict(case_id=case_id, native_lhs_shape=spec["lhs_shape"],
                    native_rhs_shape=spec["rhs_shape"], native_output_shape=spec["output_shape"],
                    canonical_BMKN=[spec[name] for name in ("B", "M", "N", "K")],
                    effective_K=spec["effective_K"], sides=[])

        def selected_reduced(left, right):
            product = execute_call(spec, left, right, backend=backend, jnp=jnp)
            return jnp.min(product), jnp.max(product)

        def highest_reduced(left, right):
            product = execute_call(spec, left, right, backend=HighestBackend(), jnp=jnp)
            return jnp.min(product), jnp.max(product)

        try:
            shapes = (jax.ShapeDtypeStruct(tuple(spec["lhs_shape"]), jnp.float32),
                      jax.ShapeDtypeStruct(tuple(spec["rhs_shape"]), jnp.float32))
            selected = jax.jit(selected_reduced).lower(*shapes).compile()
            highest = jax.jit(highest_reduced).lower(*shapes).compile()
            for side in ("lhs", "rhs"):
                for position in (0, spec["K"] - 1):
                    left = jnp.zeros(tuple(spec["lhs_shape"]), dtype=jnp.float32)
                    right = jnp.zeros(tuple(spec["rhs_shape"]), dtype=jnp.float32)
                    left = left.at[..., position].set(value if side == "lhs" else np.float32(1))
                    if spec["kind"] == "qk":
                        right = right.at[..., position].set(value if side == "rhs" else np.float32(1))
                    else:
                        right = right.at[position, :].set(value if side == "rhs" else np.float32(1))
                    selected_bits = [int(np.asarray(x.block_until_ready()).view(np.uint32)) for x in selected(left, right)]
                    highest_bits = [int(np.asarray(x.block_until_ready()).view(np.uint32)) for x in highest(left, right)]
                    item["sides"].append(dict(side=side, K_position=position,
                                               selected_minmax_bits=selected_bits,
                                               highest_minmax_bits=highest_bits,
                                               expected_tf32_bits=tf32_bits,
                                               raw_input_bits=raw_bits,
                                               passed=selected_bits == [tf32_bits] * 2 and highest_bits == [raw_bits] * 2))
                    del left, right
            item["passed"] = len(item["sides"]) == 4 and all(x["passed"] for x in item["sides"])
        except Exception as error:
            item.update(passed=False, error_type=type(error).__name__, error=str(error)[:500])
        report["cases"].append(item)
        print(json.dumps(dict(case_id=case_id, passed=item["passed"], error_type=item.get("error_type"))), flush=True)
        jax.clear_caches()
        if not item["passed"]:
            break
    report["passed"] = len(report["cases"]) == len(CASES) and all(x["passed"] for x in report["cases"])
    report["qualified_geometry_count"] = sum(bool(x["passed"]) for x in report["cases"])
    report["required_geometry_count"] = len(CASES)
    report["status"] = "PASSED" if report["passed"] else "FAILED"
    report["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
    with output.open("x") as handle:
        json.dump(report, handle, indent=2, sort_keys=True)
        handle.write("\n")
    print(json.dumps(dict(status=report["status"], output=str(output), sha256=sha(output))))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
