"""Calculate the three bias-free GenCast attention projections with one GEMM."""


def project(x, cfg):
    import haiku as hk
    import jax
    import jax.numpy as jnp

    head_count, key_width, value_width = cfg.num_heads, cfg.key_size, cfg.value_size
    sizes = (head_count * key_width, head_count * key_width, head_count * value_width)
    weights = []
    for name, width in zip(("q", "k", "v"), sizes, strict=True):
        init = hk.initializers.VarianceScaling(cfg.attn_winit_mult / cfg.num_layers)
        with hk.experimental.name_scope("mha_proj_" + name):
            weights.append(hk.get_parameter("w", (x.shape[-1], width), x.dtype, init=init))
    merged = jnp.matmul(x, jnp.concatenate(weights, axis=-1), precision=jax.lax.Precision.HIGHEST)
    return tuple(part.reshape(-1, head_count, width) for part, width in zip(
        jnp.split(merged, (sizes[0], sizes[0] + sizes[1]), axis=-1),
        (key_width, key_width, value_width), strict=True))
