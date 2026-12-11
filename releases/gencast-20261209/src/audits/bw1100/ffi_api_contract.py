"""Verify public-curried FFI argument placement, with no real JAX or GPU."""

from pathlib import Path
import importlib.util, json, os, sys, types
import numpy as np

HERE = Path(__file__).resolve().parent


def run():
    original = {name: sys.modules.get(name) for name in ("jax", "jax.numpy")}
    old_mode = os.environ.pop("ROCBLAS_MATH_MODE", None)
    calls = []
    rounds = []
    jax = types.ModuleType("jax")
    jax.__path__ = []
    jnp = types.ModuleType("jax.numpy")
    jnp.float32 = np.float32
    jnp.asarray = np.asarray
    jax.ShapeDtypeStruct = lambda shape, dtype: types.SimpleNamespace(
        shape=shape, dtype=dtype
    )

    def reduce(value, *, exponent_bits, mantissa_bits):
        rounds.append((value, exponent_bits, mantissa_bits))
        return value.copy()

    jax.lax = types.SimpleNamespace(reduce_precision=reduce)

    def factory(target, output):
        # Old ffi_call(target,output,lhs,rhs) must fail this exact two-argument API.
        calls.append(("factory", target, output.shape, output.dtype))

        def invoke(lhs, rhs):
            calls.append(("invoke", lhs, rhs))
            return np.matmul(lhs, rhs)

        return invoke

    jax.ffi = types.SimpleNamespace(ffi_call=factory)
    jax.numpy = jnp
    sys.modules.update({"jax": jax, "jax.numpy": jnp})
    try:
        spec = importlib.util.spec_from_file_location(
            "public_ffi_api_fixture",
            HERE.parent / "gencast/infer/runtime/vendor/selective_xf32_ffi.py",
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        module._LIBRARY = object()  # No dlopen, native registration, device or stream.
        a = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
        b = np.arange(40, dtype=np.float32).reshape(2, 4, 5)
        before = (a.copy(), b.copy())
        result = module._call(a, b, 2, round_inputs=True)
        assert len(rounds) == 2 and rounds[0][0] is a and rounds[1][0] is b
        assert all((e, m) == (8, 10) for _, e, m in rounds)
        assert calls[0] == ("factory", module.TARGET, (2, 3, 5), np.float32)
        assert calls[1][1] is not a and calls[1][2] is not b
        np.testing.assert_array_equal(result, np.matmul(a, b))
        np.testing.assert_array_equal(a, before[0])
        np.testing.assert_array_equal(b, before[1])
        calls.clear()
        rounds.clear()
        module._call(a, b, 2, round_inputs=False)
        assert not rounds and calls[1][1] is a and calls[1][2] is b
        return dict(
            passed=True,
            tests=2,
            GPU_executed=False,
            real_JAX_imported=False,
            scope="Public ffi_call factory/invocation and bilateral-RNE call placement; not real RNE arithmetic or typed-FFI GPU compatibility",
        )
    finally:
        for name, value in original.items():
            if value is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = value
        if old_mode is not None:
            os.environ["ROCBLAS_MATH_MODE"] = old_mode


if __name__ == "__main__":
    result = run()
    (HERE.parent / "outputs/audits/ffi-api-cpu.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(result))
