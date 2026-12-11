"""Qualify each rectangular QK shape with the actual FFI on the selected HCU."""
import numpy as np

from h3_port.rectangular import BUCKETS, DEPTH, QUERY


def qualify(backend):
    jax, jnp = backend.jax, backend.jnp
    if len(jax.devices()) != 1 or jax.default_backend() == "cpu":
        raise RuntimeError("QK qualification requires one visible BW1100")

    def operand(shape, phase, offset):
        indices = jnp.arange(int(np.prod(shape)), dtype=jnp.uint32)
        mixed = (indices ^ (indices >> 11) ^ (indices >> 21)) * 1664525 + phase
        base = ((mixed >> 9) % 32).astype(jnp.float32) * 2**-8 + 1
        # Distinct, one-direction errors prevent cancellation in the one-side checks.
        # One operand lies below the half-ULP tie; the other lies above it.
        return (base + offset * 2**-16).reshape(shape)

    make = jax.jit(operand, static_argnums=(0, 1, 2))

    @jax.jit
    def sampled(a, b, bi, ri, ci):
        out = backend.batched_matmul(a, b)
        return out[bi[:, None, None], ri[None, :, None], ci[None, None, :]]

    reports = []
    for cols, batch in BUCKETS.items():
        a = make((batch, QUERY, DEPTH), 701, 7)
        b = make((batch, DEPTH, cols), 503, 33)
        bi = np.array([0, batch // 2, batch - 1], dtype=np.int32)
        ri = np.array([0, 127, 128, 256, 511], dtype=np.int32)
        ci = np.array([0, 127, 128, cols // 2, cols - 1], dtype=np.int32)
        before = backend.launch_count()
        observed = np.asarray(sampled(a, b, bi, ri, ci))
        launches = backend.launch_count() - before
        aa = a[bi[:, None], ri[None, :], :]
        bb = b[bi[:, None], :, ci[None, :]].transpose(0, 2, 1)
        rounded_a, rounded_b = (
            np.asarray(jax.lax.reduce_precision(x, 8, 10)) for x in (aa, bb)
        )
        aa, bb = np.asarray(aa), np.asarray(bb)
        expected = rounded_a @ rounded_b
        references = (aa @ rounded_b, rounded_a @ bb, aa @ bb)
        tolerance = 5e-4
        error = float(np.max(np.abs(observed - expected)))
        separations = [float(np.max(np.abs(expected - ref))) for ref in references]
        if not (
            launches == 1 and np.isfinite(observed).all() and error <= tolerance
            and all(distance > 2 * tolerance for distance in separations)
        ):
            raise RuntimeError(f"Rectangular QK Kslots={cols} qualification failed: {error}, {separations}, {launches}")
        reports.append({"key_slots": cols, "batch": batch, "sample_count": observed.size,
                        "max_abs_error": error, "separation_from_unrounded_operands": separations,
                        "launches": launches})
        del a, b
    return reports
