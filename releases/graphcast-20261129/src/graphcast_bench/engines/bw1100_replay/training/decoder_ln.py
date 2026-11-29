"""A custom backward for just the decoder's first edge embedding LayerNorm."""
import jax
import jax.numpy as jnp
from jax.ad_checkpoint import checkpoint_name
from graphcast_bench.optimizations.training import layernorm_stats as stats

TARGET = 'mesh2grid_gnn/~_networks_builder/encoder_edges_mesh2grid_layer_norm'
ROWS, CHANNELS, TILE = 3114720, 512, 32
original = stats.annotated_layer_norm


def forward(x, scale, offset):
    mean = checkpoint_name(jnp.mean(x, axis=-1, keepdims=True), stats.STAT_NAMES[0])
    var = checkpoint_name(jnp.var(x, axis=-1, keepdims=True), stats.STAT_NAMES[1])
    inv_std = checkpoint_name(jax.lax.rsqrt(var + jnp.float32(1e-5)), stats.STAT_NAMES[2])
    y = (scale * inv_std) * (x - mean) + offset
    return y, (x, scale, mean, inv_std)


@jax.custom_vjp
def optimized(x, scale, offset):
    return original(x, scale, offset)


def backward(residuals, dy):
    x, scale, mean, inv_std = residuals
    z = (x - mean) * inv_std
    u = dy * scale
    dx = inv_std * (u - u.mean(-1, keepdims=True) - z * (u * z).mean(-1, keepdims=True))
    def channel_sum(value):
        # Partial channel gradients per group of rows, then across all groups.
        grouped = value.reshape((-1, TILE, CHANNELS))
        return grouped.sum(axis=1).sum(axis=0)
    return dx, channel_sum(dy*z), channel_sum(dy)


optimized.defvjp(forward, backward)


def install():
    import haiku as hk
    import json
    import os
    from pathlib import Path
    audit = Path(os.environ['LN_AUDIT'])
    def dispatch(x, scale, offset, eps=1e-5):
        if hk.experimental.current_name() != TARGET:
            return original(x, scale, offset, eps)
        assert x.shape == (ROWS, 1, CHANNELS) and scale.shape == offset.shape == (CHANNELS,)
        assert float(eps) == 1e-5 and x.dtype == scale.dtype == offset.dtype == jnp.float32
        audit.parent.mkdir(parents=True, exist_ok=True)
        audit.write_text(json.dumps(dict(target=TARGET, shape=x.shape, tile=TILE)))
        return optimized(x, scale, offset)
    stats.annotated_layer_norm = dispatch
