"""Project Mesh→Grid edge features, mesh senders and grid receivers before gathering."""
from contextvars import ContextVar
from functools import wraps

import haiku as hk
import jax.numpy as jnp
from graphcast import typed_graph_net
from graphcast_bench.optimizations.inference import rne_hook
from linear_call import TARGET, linear
from linear_plan import plan_for

LAYER = 'mesh2grid_gnn/~_networks_builder/processor_edges_0_mesh2grid_mlp/~/linear_0'
EDGE_COUNT = 3114720
MESH_NODES = 40962
GRID_NODES = 1038240
WIDTH = 512


def install(layers, choices, traced):
    """Wrap only the decoder projection on top of the locked 16-layer mesh hook."""
    if layers[LAYER]['shape'] != [3 * WIDTH, WIDTH]:
        raise ValueError('Unexpected decoder weights')
    operands = ContextVar('decoder_edge_operands')
    previous_update = typed_graph_net._edge_update

    @wraps(previous_update)
    def with_decoder_inputs(graph, edge_fn, key):
        if key.name != 'mesh2grid':
            return previous_update(graph, edge_fn, key)
        if tuple(key.node_sets) != ('mesh_nodes', 'grid_nodes'):
            raise ValueError('Unexpected decoder endpoints')
        token = operands.set((graph.edges[key], graph.nodes['mesh_nodes'].features,
                              graph.nodes['grid_nodes'].features))
        try:
            return previous_update(graph, edge_fn, key)
        finally:
            operands.reset(token)

    def project(features, weight, zero_bias):
        rows = features.shape[0]
        shape = f'{rows}_{WIDTH}_{WIDTH}'
        plan = plan_for(rows, WIDTH, WIDTH, choices[shape])
        return linear(features, weight, zero_bias, plan, TARGET + '_shape_' + shape)

    class DecoderHook(rne_hook.RneHook):
        def __call__(self, next_f, args, kwargs, context):
            module = context.module
            if not (isinstance(module, hk.Linear) and context.method_name == '__call__'
                    and module.module_name == LAYER):
                return super().__call__(next_f, args, kwargs, context)
            edge, mesh, grid = operands.get()
            x = args[0] if args else kwargs['inputs']
            if (x.shape != (EDGE_COUNT, 1, 3 * WIDTH) or x.dtype != jnp.float32
                    or edge.features.shape != (EDGE_COUNT, 1, WIDTH)
                    or mesh.shape != (MESH_NODES, 1, WIDTH) or grid.shape != (GRID_NODES, 1, WIDTH)
                    or not module.with_bias or module.output_size != WIDTH):
                raise ValueError('Unexpected Mesh→Grid decoder projection inputs')
            if LAYER in self.targets:
                assert list(x.shape) == self.targets[LAYER]['input_shape']
                self.seen.add(LAYER)
            traced[LAYER] = f'{EDGE_COUNT}_{3 * WIDTH}_{WIDTH}'
            w = hk.get_parameter('w', (3 * WIDTH, WIDTH), jnp.float32)
            bias = hk.get_parameter('b', (WIDTH,), jnp.float32)
            edge_w, sender_w, receiver_w = jnp.split(w, 3, axis=0)
            # Each frozen Triton FFI supports bias; apply the checkpoint bias once after the sum.
            zero = jnp.zeros_like(bias)
            edge_out = project(edge.features, edge_w, zero)
            sender_out = project(mesh, sender_w, zero)
            receiver_out = project(grid, receiver_w, zero)
            return (edge_out + sender_out[edge.indices.senders]
                    + receiver_out[edge.indices.receivers]) + bias

    typed_graph_net._edge_update = with_decoder_inputs
    rne_hook.RneHook = DecoderHook
