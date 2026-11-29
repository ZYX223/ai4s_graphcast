"""Reuse encoder and decoder node projections without changing checkpoint leaves."""
import json
from functools import wraps
from pathlib import Path

WIDTH = 512
NODE_ROWS = {'mesh_nodes': 40962, 'grid_nodes': 1038240}
EDGES = {
    'grid2mesh': (1618746, 'grid_nodes', 'mesh_nodes'),
    'mesh2grid': (3114720, 'mesh_nodes', 'grid_nodes'),
}
LAYERS = {key: f'{key}_gnn/~_networks_builder/processor_edges_0_{key}_mlp/~/linear_0'
          for key in EDGES}
ROLES = ('edge', 'sender', 'receiver')


def install():
    import haiku as hk
    import jax
    import jax.numpy as jnp
    from graphcast import typed_graph_net
    from graphcast_bench.training import runner

    from receiver_vjp import bind_decoder, gather_grid_features
    bind_decoder()
    original_update = typed_graph_net._edge_update
    seen = set()

    @wraps(original_update)
    def update(graph, edge_fn, key):
        if key.name not in EDGES:
            return original_update(graph, edge_fn, key)
        size, sender, receiver = EDGES[key.name]
        if tuple(key.node_sets) != (sender, receiver):
            raise ValueError(f'Unexpected node sets for {key}')
        edge = graph.edges[key]
        features = (edge.features, graph.nodes[sender].features, graph.nodes[receiver].features)

        def intercept(next_f, args, kwargs, context):
            module = context.module
            if not (isinstance(module, hk.Linear) and context.method_name == '__call__'
                    and module.module_name == LAYERS[key.name]):
                return next_f(*args, **kwargs)
            x = args[0] if args else kwargs['inputs']
            assert x.shape == (size, 1, 3*WIDTH) and x.dtype == jnp.float32
            assert module.with_bias and module.output_size == WIDTH
            for value, rows in zip(features, (size, NODE_ROWS[sender], NODE_ROWS[receiver])):
                assert value.shape == (rows, 1, WIDTH) and value.dtype == x.dtype
            seen.add(module.module_name)
            weights = hk.get_parameter('w', (3*WIDTH, WIDTH), x.dtype)
            bias = hk.get_parameter('b', (WIDTH,), x.dtype)
            projected = []
            # Regular JAX dots produce dX and dW under autodiff. The existing
            # post-AD lowering rounds their operands, including backward dots.
            for role, value, w in zip(ROLES, features, jnp.split(weights, 3, axis=0)):
                with jax.named_scope(f'reuse_{key.name}_{role}'):
                    projected.append(jnp.dot(value[:, 0, :], w))
            e, s, r = projected
            received = (gather_grid_features(r, edge, key) if key.name == 'mesh2grid'
                        else r[edge.indices.receivers])
            y = e + s[edge.indices.senders] + received
            return (y + bias)[:, None, :]

        with hk.intercept_methods(intercept):
            return original_update(graph, edge_fn, key)

    typed_graph_net._edge_update = update
    old_compile = runner._compile_gradient

    @wraps(old_compile)
    def checked(*args, **kwargs):
        seen.clear()
        grad = old_compile(*args, **kwargs)
        output = Path(kwargs['output'])
        lines = [line for line in (output / 'optimized-hlo.txt').read_text().splitlines()
                 if 'custom_call_target="__cublas$gemm"' in line]
        counts = {f'reuse_{key}_{role}': sum(f'reuse_{key}_{role}/' in line for line in lines)
                  for key in EDGES for role in ROLES}
        report = dict(horizon=kwargs['rollout'], modules=sorted(seen), native_hlo_gemms=counts)
        (output / 'cross-projection-audit.json').write_text(json.dumps(report, indent=2))
        if seen != set(LAYERS.values()) or not all(counts.values()):
            raise RuntimeError(f'Cross projection missing in compiled training: {report}')
        return grad

    runner._compile_gradient = checked
