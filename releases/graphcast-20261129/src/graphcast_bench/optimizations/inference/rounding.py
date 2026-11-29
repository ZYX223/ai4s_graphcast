"""FP32-to-TF32-width RNE used by selected inference Linear input hooks.

RneHook inserts these JAX operations during tracing. Storage remains FP32 and
XLA may fuse the bit operations with the activation producer. This helper does
not select the rocBLAS math mode or alter the frozen reference implementation.
"""


def rne(x):
    import jax
    import jax.numpy as jnp

    if x.dtype != jnp.float32:
        raise TypeError("RNE requires float32 storage")
    bits = jax.lax.bitcast_convert_type(x, jnp.uint32)
    # Integer work, preserving NaN payloads/Inf and nearest-even tie behavior.
    rounded = (bits + jnp.uint32(0xFFF) + ((bits >> 13) & jnp.uint32(1))) & jnp.uint32(0xFFFFE000)
    result = jnp.where((bits & jnp.uint32(0x7F800000)) == jnp.uint32(0x7F800000), bits, rounded)
    return jax.lax.bitcast_convert_type(result, jnp.float32)
