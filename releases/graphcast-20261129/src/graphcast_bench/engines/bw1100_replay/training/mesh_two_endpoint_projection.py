"""Reuse mesh-node projections in the first edge Linear of each processor."""
import json
from functools import wraps
from pathlib import Path

EXPECTED = {
    f'mesh_gnn/~_networks_builder/processor_edges_{index}_mesh_mlp/~/linear_0'
    for index in range(16)
}


def install(output):
    import haiku as hk
    import jax
    import jax.numpy as jnp
    from graphcast import typed_graph_net
    from graphcast_bench.training import runner

    from mesh_receiver_grad import bind_receiver
    from mesh_sender_grad import bind_sender
    receiver_gather = bind_receiver()
    sender_gather = bind_sender()
    original_edge = typed_graph_net._edge_update
    if getattr(original_edge, 'uses_shared_projection', False):
        raise RuntimeError('Mesh projection hook was already installed')
    seen = set()

    @wraps(original_edge)
    def edge_update(graph, edge_fn, edge_set_key):
        if edge_set_key.name != 'mesh':
            return original_edge(graph, edge_fn, edge_set_key)
        if tuple(edge_set_key.node_sets) != ('mesh_nodes', 'mesh_nodes'):
            raise ValueError('Unexpected mesh endpoints')
        edge = graph.edges[edge_set_key]
        nodes = graph.nodes['mesh_nodes'].features

        def project_or_forward(next_f, args, kwargs, context):
            module = context.module
            if not (isinstance(module, hk.Linear) and context.method_name == '__call__'
                    and module.module_name in EXPECTED):
                return next_f(*args, **kwargs)
            inputs = args[0] if args else kwargs['inputs']
            if not (inputs.shape == (327660, 1, 1536) and edge.features.shape == (327660, 1, 512)
                    and nodes.shape == (40962, 1, 512) and inputs.dtype == jnp.float32
                    and module.with_bias and module.output_size == 512):
                raise ValueError('Unexpected processor edge projection')
            seen.add(module.module_name)
            # Fetch the existing checkpoint leaves under the original Haiku module.
            weights = hk.get_parameter('w', (1536, 512), jnp.float32)
            bias = hk.get_parameter('b', (512,), jnp.float32)
            we, ws, wr = jnp.split(weights, 3, axis=0)
            with jax.named_scope('node_reuse_edge'):
                edge_part = jnp.dot(edge.features[:, 0, :], we)
            with jax.named_scope('node_reuse_sender'):
                sender_part = jnp.dot(nodes[:, 0, :], ws)
            with jax.named_scope('node_reuse_receiver'):
                receiver_part = jnp.dot(nodes[:, 0, :], wr)
            # Apply the two index arrays in the order used by the official edge_fn.
            result = edge_part + sender_gather(sender_part, edge, edge_set_key) + receiver_gather(receiver_part, edge, edge_set_key)
            return (result + bias)[:, None, :]

        with hk.intercept_methods(project_or_forward):
            return original_edge(graph, edge_fn, edge_set_key)

    edge_update.uses_shared_projection = True
    typed_graph_net._edge_update = edge_update
    compile_original = runner._compile_gradient

    @wraps(compile_original)
    def compile_checked(*args, **kwargs):
        seen.clear()
        grad = compile_original(*args, **kwargs)
        target = Path(kwargs['output'])
        hlo = (target / 'optimized-hlo.txt').read_text()
        roles = ('edge', 'sender', 'receiver')
        counts = {role: sum('node_reuse_' + role in line and 'custom_call_target="__cublas$gemm"' in line
                            for line in hlo.splitlines()) for role in roles}
        report = dict(horizon=kwargs['rollout'], modules=sorted(seen), native_hlo_gemms=counts)
        (target / 'node-projection-audit.json').write_text(json.dumps(report, indent=2))
        if seen != EXPECTED or not all(counts.values()):
            raise RuntimeError('Compiled graph does not match the requested projection: ' + str(report))
        return grad

    runner._compile_gradient = compile_checked
