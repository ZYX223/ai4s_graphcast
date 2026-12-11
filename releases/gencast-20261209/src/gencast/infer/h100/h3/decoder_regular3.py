"""NP-102 candidate for the H3 mesh-to-grid decoder. Install before JAX tracing."""
from contextlib import contextmanager
from functools import wraps

import numpy as np


def ordered_triplets(receivers, num_grid_nodes):
    """Check topology on host for the current graph, independent of feature values."""
    if not isinstance(receivers, np.ndarray) or receivers.dtype.kind not in "iu":
        return False
    if num_grid_nodes <= 0 or receivers.shape != (num_grid_nodes * 3,):
        return False
    triplets = receivers.reshape(num_grid_nodes, 3)
    grid_ids = np.arange(num_grid_nodes, dtype=receivers.dtype)
    return all(np.array_equal(triplets[:, column], grid_ids) for column in range(3))


@contextmanager
def install(architecture, segment_sum, audit):
    """Patch only the receiver reduction inside the decoder, keeping GNN scaling."""
    original_decode = architecture._run_mesh2grid_gnn

    @wraps(original_decode)
    def decode(self, updated_latent_mesh_nodes, latent_grid_nodes, *args, **kwargs):
        graph = self._mesh2grid_graph_structure
        receivers = graph.edge_by_name("mesh2grid").indices.receivers
        grid_size = latent_grid_nodes.shape[0]
        gnn = self._mesh2grid_gnn
        original_sum = gnn._aggregate_edges_for_nodes_fn
        if original_sum is not segment_sum or not ordered_triplets(receivers, grid_size):
            audit["decoder_fallbacks"] += 1
            return original_decode(self, updated_latent_mesh_nodes, latent_grid_nodes, *args, **kwargs)

        def aggregate(messages, indices, num_segments):
            # The same GNN also visits sender edges. Only the actual receiver
            # array validated above identifies the mesh-to-grid sum.
            if (indices is receivers and num_segments == grid_size
                    and messages.shape == (3 * grid_size, 1, 512)
                    and messages.dtype == np.float32):
                audit["receiver_trace_hits"] += 1
                audit["message_shape"] = list(messages.shape)
                return messages.reshape(grid_size, 3, 1, 512).sum(axis=1)
            return original_sum(messages, indices, num_segments)

        gnn._aggregate_edges_for_nodes_fn = aggregate
        try:
            return original_decode(self, updated_latent_mesh_nodes, latent_grid_nodes, *args, **kwargs)
        finally:
            gnn._aggregate_edges_for_nodes_fn = original_sum

    architecture._run_mesh2grid_gnn = decode
    try:
        yield
    finally:
        architecture._run_mesh2grid_gnn = original_decode
