"""Retain the two dynamic mesh feature arrays at the exit of processor 7."""
import json

NODE = 'graphcast_mesh_after_processor7_nodes'
EDGE = 'graphcast_mesh_after_processor7_edges'


def mark_graph(graph, marker):
    node_key = 'mesh_nodes'
    edge_key = graph.edge_key_by_name('mesh')
    node = graph.nodes[node_key]
    edge = graph.edges[edge_key]
    for features, rows in ((node.features, 40962), (edge.features, 327660)):
        if features.shape != (rows, 1, 512) or str(features.dtype) != 'float32':
            raise ValueError('Unexpected midpoint activation: %s %s' % (features.shape, features.dtype))
    return graph._replace(
        nodes={**graph.nodes, node_key: node._replace(features=marker(node.features, name=NODE))},
        edges={**graph.edges, edge_key: edge._replace(features=marker(edge.features, name=EDGE))},
    )


def install_boundary(output):
    from jax.ad_checkpoint import checkpoint_name
    import candidate_remat
    from graphcast_bench.optimizations.training import remat
    original_names = remat.function_stats_names

    def names(candidate, func):
        preserved = original_names(candidate, func)
        return preserved + (NODE, EDGE) if func == 'one_step_loss' else preserved

    def at_group_exit(graph, indices):
        if tuple(indices) == tuple(range(8, 16)):
            return graph
        if tuple(indices) != tuple(range(8)):
            raise ValueError('Unexpected mesh group %s' % (indices,))
        marked = mark_graph(graph, checkpoint_name)
        with (output / 'midpoint-trace.jsonl').open('a') as stream:
            stream.write(json.dumps(dict(indices=list(indices), names=[NODE, EDGE],
                                         bytes_per_time_step=4 * 512 * (40962 + 327660))) + '\n')
        return marked

    candidate_remat.mark_group_exit = at_group_exit
    remat.function_stats_names = names
    remat.install_message_policy = candidate_remat.install_message_policy
