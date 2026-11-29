"""The operand/FFI boundary shared by the full predictor and isolated Linear tests."""
import jax
import jax.numpy as jnp

TARGET = "gc_flaggems_hygon_mm_xf32_v1"


def round_to_xf32(value):
    bits = jax.lax.bitcast_convert_type(value, jnp.uint32)
    tie = (bits >> jnp.uint32(13)) & jnp.uint32(1)
    rounded = (bits + jnp.uint32(4095) + tie) & jnp.uint32(0xffffe000)
    special = (bits & jnp.uint32(0x7fffffff)) >= jnp.uint32(0x7f800000)
    return jax.lax.bitcast_convert_type(jnp.where(special,bits,rounded),jnp.float32)


def linear(x, w, bias, plan, target):
    """Apply exactly one shape-qualified Linear and return [M,1,N].

    The target is named per shape in a full graph and per variant during paired
    microbenchmarks. Both callers use the same operand layout and RNE semantics.
    """
    m,k,n = plan.rows,plan.depth,plan.columns
    if (x.shape,w.shape,bias.shape) != ((m,1,k),(k,n),(n,)):
        raise ValueError("Linear operands do not match the registered plan")
    if any(value.dtype != jnp.float32 for value in (x,w,bias)):
        raise TypeError("GraphCast Linear requires FP32 storage")

    lhs = x.reshape(1,m,k)
    if plan.name in ("stream1024", "stream4096"):
        lhs = jax.ffi.ffi_call(target + "_round", jax.ShapeDtypeStruct(lhs.shape, lhs.dtype))(lhs)
    elif not plan.round_in_kernel:
        lhs = round_to_xf32(lhs)
    rhs = round_to_xf32(w)
    if plan.name.startswith("pack"):
        fragments = rhs.reshape(k // 8, 4, 2, n // 16, 16)
        order = (3, 0, 1, 4, 2) if plan.name == "packn_reg" else (0, 3, 1, 4, 2)
        rhs = fragments.transpose(order).reshape(k, n)
    if plan.physical_k != k:
        lhs = jnp.pad(lhs, ((0,0),(0,0),(0,plan.physical_k-k)))
    if plan.physical_k != k or plan.weight_columns != n:
        rhs = jnp.pad(rhs, ((0,plan.physical_k-k),(0,plan.weight_columns-n)))
    if plan.output_columns != n:
        bias = jnp.pad(bias, ((0,plan.output_columns-n),))
    result = jax.ShapeDtypeStruct((1,m,plan.output_columns),jnp.float32)
    y = jax.ffi.ffi_call(target,result)(lhs,rhs[None],bias)
    return y[:,:,:n].reshape(m,1,n)
