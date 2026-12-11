"""Qualify HIP kernel capture using the same JAX precision and runtime."""

import jax
import jax.numpy as jnp

from h3_port.profile import hip_profiler_switch

matrix = jnp.arange(2048 * 2048, dtype=jnp.float32).reshape(2048, 2048)
step = jax.jit(lambda a, b: jnp.sin(a @ b))
step(matrix, matrix.T).block_until_ready()
hip_profiler_switch("Start")
for _ in range(4):
    step(matrix, matrix.T).block_until_ready()
hip_profiler_switch("Stop")
