"""Use the frozen seven receiver groups for the transpose of one mesh gather."""
from functools import wraps

import jax
import jax.numpy as jnp
import numpy as np

from graphcast_bench.optimizations.training import mesh


def receiver_gather(groups):
    @jax.custom_vjp
    def gather(nodes, receivers):
        return nodes[receivers]

    def forward(nodes, receivers):
        return nodes[receivers], ()

    def backward(_, edge_grad):
        # Each row of a group's table contains the incoming edge IDs of one node.
        # Read all FP32 feature channels for those edges, then sum along degree.
        if edge_grad.shape != (mesh.EDGES, mesh.CHANNELS) or edge_grad.dtype != jnp.float32:
            raise ValueError('Unexpected mesh receiver gradient geometry')
        with jax.named_scope('mesh_projection_receiver_grouped_vjp'):
            # The installed training helper validates [edge, batch=1, channel].
            node_grad = mesh.grouped_sum(edge_grad[:, None, :], groups, jnp)[:, 0, :]
        return node_grad, None

    gather.defvjp(forward, backward)
    return gather


def bind_receiver():
    from graphcast.graphcast import GraphCast

    gate = mesh.ScopedMeshTopology()
    original = GraphCast._run_mesh_gnn

    @wraps(original)
    def scoped(owner, *args, **kwargs):
        with gate.model(owner) as binding:
            binding['project_receiver'] = receiver_gather(binding['groups'])
            return original(owner, *args, **kwargs)

    GraphCast._run_mesh_gnn = scoped

    def apply(nodes, edge, key):
        binding = gate.check_current()
        ids = edge.indices.receivers
        if (binding['key'] != key or nodes.shape != (mesh.NODES, mesh.CHANNELS)
                or nodes.dtype != jnp.float32 or ids.shape != (mesh.EDGES,)
                or np.dtype(ids.dtype) != np.dtype('int32')):
            raise ValueError('Unexpected mesh receiver projection')
        if isinstance(ids, np.ndarray):
            if ids is not binding['ids']:
                raise ValueError('Wrong static mesh receiver array')
        elif not isinstance(ids, jax.core.Tracer):
            raise ValueError('Expected the frozen mesh indices or their remat tracer')
        return binding['project_receiver'](nodes, ids)

    return apply
