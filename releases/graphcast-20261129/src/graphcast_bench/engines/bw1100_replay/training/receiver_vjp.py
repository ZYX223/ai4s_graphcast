"""Transpose the frozen decoder receiver gather with one reduction per grid node."""
from functools import wraps

import jax
import jax.numpy as jnp
import numpy as np

from graphcast_bench.optimizations.training.regular3 import ScopedTopology, regular3_sum

GRID_ROWS = 1038240
RECEIVER_SHA = 'cab5bf5dff0ef38c72274f68b8b4dc15d25dd4272fdb4127b0e78d7f5f90e4b0'
gate = ScopedTopology(GRID_ROWS)


@jax.custom_vjp
def gather_regular_rows(nodes, receivers):
    return nodes[receivers]


def gather_forward(nodes, receivers):
    # The forward gather and its order match the original path.
    return nodes[receivers], None


def gather_backward(_, edge_grad):
    # The static receiver check proves that rows 3*i..3*i+2 all belong to grid node i.
    with jax.named_scope('decoder_receiver_triplet_vjp'):
        node_grad = regular3_sum(edge_grad, edge_grad.shape[0] // 3, jnp)
    return node_grad, None


gather_regular_rows.defvjp(gather_forward, gather_backward)


def bind_decoder():
    from graphcast.graphcast import GraphCast
    original = GraphCast._run_mesh2grid_gnn

    @wraps(original)
    def scoped(owner, *args, **kwargs):
        with gate.model(owner):
            return original(owner, *args, **kwargs)

    GraphCast._run_mesh2grid_gnn = scoped


def gather_grid_features(nodes, edge, key):
    binding = gate.check_current()
    receivers = edge.indices.receivers
    if key != binding['key'] or binding['indices_sha256'] != RECEIVER_SHA:
        raise ValueError('Current decoder edge set differs from the frozen receiver topology')
    if nodes.shape != (GRID_ROWS, 512) or receivers.shape != (3 * GRID_ROWS,):
        raise ValueError('Unexpected node or edge geometry for the receiver transpose')
    if nodes.dtype != jnp.float32 or not jnp.issubdtype(receivers.dtype, jnp.integer):
        raise ValueError('Unexpected receiver or feature dtype')
    if isinstance(receivers, np.ndarray):
        if receivers is not binding['ids']:
            raise ValueError('Receiver indices do not belong to the current static graph')
    elif not isinstance(receivers, jax.core.Tracer):
        raise ValueError('Expected static indices or their frozen-graph remat tracer')
    return gather_regular_rows(nodes, receivers)
