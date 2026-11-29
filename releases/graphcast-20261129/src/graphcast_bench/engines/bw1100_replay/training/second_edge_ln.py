"""Apply the verified decoder backward to the second edge LayerNorm as well."""
import json
import os
from pathlib import Path

import haiku as hk
import jax.numpy as jnp
import decoder_ln as first

SECOND = "mesh2grid_gnn/~_networks_builder/processor_edges_0_mesh2grid_layer_norm"


def second_rule(x, scale, offset, eps=1e-5):
    if (x.shape != (first.ROWS, 1, first.CHANNELS)
            or scale.shape != (first.CHANNELS,) or offset.shape != scale.shape
            or any(t.dtype != jnp.float32 for t in (x, scale, offset)) or eps != 1e-5):
        raise ValueError("Unexpected decoder message LayerNorm parameters")
    return first.optimized(x, scale, offset)


def install():
    # Keep the complete previously measured first-layer implementation in place.
    first.install()
    first_layer_dispatch = first.stats.annotated_layer_norm
    audit = Path(os.environ["LN_AUDIT"]).with_name("second-edge-ln-audit.json")

    def dispatch(x, scale, offset, eps=1e-5):
        if hk.current_name() == SECOND:
            result = second_rule(x, scale, offset, eps)
            audit.write_text(json.dumps(dict(target=SECOND, shape=x.shape, tile=first.TILE)))
            return result
        return first_layer_dispatch(x, scale, offset, eps)

    first.stats.annotated_layer_norm = dispatch
