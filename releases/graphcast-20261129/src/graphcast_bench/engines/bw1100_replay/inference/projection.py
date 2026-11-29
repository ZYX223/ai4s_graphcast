"""Reuse sender and receiver projections within one mesh processor invocation."""
from contextvars import ContextVar
from functools import wraps

import haiku as hk
import jax.numpy as jnp
from graphcast import typed_graph_net
from graphcast_bench.optimizations.inference import rne_hook
from linear_call import TARGET, linear
from linear_plan import plan_for

target_names = {f'mesh_gnn/~_networks_builder/processor_edges_{i}_mesh_mlp/~/linear_0' for i in range(16)}
original_shape = '327660_1536_512'


def install(layers, choices, traced):
    """Make the node and edge inputs available to the existing Linear interceptor."""
    if not target_names.issubset(layers):
        raise ValueError('Checkpoint policy lacks processor projections')
    current = ContextVar('mesh_edge_operands', default=None)
    edge_update = typed_graph_net._edge_update

    @wraps(edge_update)
    def with_operands(graph, edge_fn, edge_set_key):
        if edge_set_key.name != 'mesh':
            return edge_update(graph, edge_fn, edge_set_key)
        if tuple(edge_set_key.node_sets) != ('mesh_nodes', 'mesh_nodes'):
            raise ValueError('Unexpected mesh endpoints')
        token = current.set((graph.edges[edge_set_key], graph.nodes['mesh_nodes'].features))
        try:
            return edge_update(graph, edge_fn, edge_set_key)
        finally:
            current.reset(token)

    def project(features, weights, zero_bias):
        m = features.shape[0]
        shape = f'{m}_512_512'
        plan = plan_for(m, 512, 512, choices[shape])
        return linear(features, weights, zero_bias, plan, TARGET + '_shape_' + shape)

    class SharedProjectionHook(rne_hook.RneHook):
        def __call__(self, next_f, args, kwargs, context):
            module = context.module
            if not (isinstance(module, hk.Linear) and context.method_name == '__call__'
                    and module.module_name in target_names):
                return super().__call__(next_f, args, kwargs, context)
            name = module.module_name
            edge, nodes = current.get()
            x = args[0] if args else kwargs['inputs']
            if (x.shape != (327660,1,1536) or edge.features.shape != (327660,1,512)
                    or nodes.shape != (40962,1,512) or x.dtype != jnp.float32
                    or not module.with_bias or module.output_size != 512):
                raise ValueError('Unexpected mesh edge Linear inputs at ' + name)
            traced[name] = original_shape
            if name in self.targets:
                assert list(x.shape) == self.targets[name]['input_shape']
                self.seen.add(name)
            weights = hk.get_parameter('w', (1536,512), jnp.float32)
            bias = hk.get_parameter('b', (512,), jnp.float32)
            edge_w, sender_w, receiver_w = jnp.split(weights, 3, axis=0)
            # Frozen FFI kernels add a bias; all partial products must remain unbiased.
            zero = jnp.zeros_like(bias)
            edge_out = project(edge.features, edge_w, zero)
            send = project(nodes, sender_w, zero)
            recv = project(nodes, receiver_w, zero)
            return (edge_out + send[edge.indices.senders] + recv[edge.indices.receivers]) + bias

    typed_graph_net._edge_update = with_operands
    rne_hook.RneHook = SharedProjectionHook
