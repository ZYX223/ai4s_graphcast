"""Reuse the same FP32 node projection across Grid↔Mesh edges."""
from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
from unittest.mock import patch

MODULES = {
    "mesh2grid": "mesh2grid_gnn/~_networks_builder/processor_edges_0_mesh2grid_mlp/~/linear_0",
    "grid2mesh": "grid2mesh_gnn/~_networks_builder/processor_edges_0_grid2mesh_mlp/~/linear_0",
}
EDGE_COUNTS = {"mesh2grid": 3114720, "grid2mesh": 1618818}
active_edge = ContextVar("h3_active_edge", default=None)


@contextmanager
def reuse_node_projections():
    from graphcast import typed_graph_net
    import haiku as hk
    import jax
    import jax.numpy as jnp

    hits = Counter()
    original_edge = typed_graph_net._edge_update
    original_linear = hk.Linear.__call__

    @wraps(original_edge)
    def edge_update(graph, edge_fn, key):
        if key.name not in MODULES:
            return original_edge(graph, edge_fn, key)
        edge = graph.edges[key]
        sender_key, receiver_key = key.node_sets
        sender = graph.nodes[sender_key].features
        receiver = graph.nodes[receiver_key].features
        args = (edge.features, sender, receiver, edge.indices.senders, edge.indices.receivers)
        token = active_edge.set((key.name, args, graph.context.features))
        try:
            return original_edge(graph, edge_fn, key)
        finally:
            active_edge.reset(token)

    @wraps(original_linear)
    def linear(layer, inputs, *args, **kwargs):
        active = active_edge.get()
        if active is None or layer.module_name != MODULES[active[0]]:
            return original_linear(layer, inputs, *args, **kwargs)
        graph, arrays, context = active
        edge, sender, receiver, senders, receivers = arrays
        edge_count = EDGE_COUNTS[graph]
        if (inputs.shape != (edge_count, 1, 1536)
                or edge.shape != (edge_count, 1, 512)
                or any(x.shape[1:] != (1, 512) or x.dtype != jnp.float32 for x in (edge, sender, receiver))
                or jax.tree_util.tree_leaves(context)):
            raise ValueError(f"Unexpected {graph} edge, sender or receiver layout")
        original_dot = jnp.dot
        seen = 0

        def dot(x, weight, *dot_args, **dot_kwargs):
            nonlocal seen
            if (x is not inputs or weight.shape != (1536, 512) or dot_args
                    or dot_kwargs.get("precision") not in (None, jax.lax.Precision.HIGHEST)
                    or dot_kwargs.get("preferred_element_type") not in (None, jnp.float32)
                    or dot_kwargs.get("out_sharding") is not None):
                raise ValueError(f"Unexpected {graph} first-Linear dot signature")
            seen += 1
            edge_w, sender_w, receiver_w = jnp.split(weight, 3, axis=0)
            edge_projection = jnp.matmul(edge, edge_w, precision=jax.lax.Precision.HIGHEST)
            sender_projection = jnp.matmul(sender, sender_w, precision=jax.lax.Precision.HIGHEST)
            receiver_projection = jnp.matmul(receiver, receiver_w, precision=jax.lax.Precision.HIGHEST)
            return (edge_projection + sender_projection[senders]) + receiver_projection[receivers]

        with patch.object(jnp, "dot", dot):
            result = original_linear(layer, inputs, *args, **kwargs)
        if seen != 1 or result.shape != (edge_count, 1, 512):
            raise ValueError(f"Missing {graph} projection or unexpected output shape")
        hits[graph] += 1
        return result

    with patch.object(typed_graph_net, "_edge_update", edge_update), patch.object(hk.Linear, "__call__", linear):
        yield hits
