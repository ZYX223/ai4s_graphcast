"""Reverse only the verified sender gather of mesh edge projections."""
from functools import wraps
import hashlib
import jax
import jax.numpy as jnp
import numpy as np

from graphcast_bench.optimizations.training import mesh

SENDER_SHA = 'c0e347c93170d1c5291b30ec8fb8563ae86becc4ee46bcf6baa83ce43e78f522'


def make_groups(ids, receiver_groups):
    if (ids.shape != (mesh.EDGES,) or ids.dtype != np.int32 or
            hashlib.sha256(ids.tobytes()).hexdigest() != SENDER_SHA):
        raise ValueError('Unexpected frozen mesh sender indices')
    order = np.argsort(ids, kind='stable').astype(np.int32)
    degrees = np.bincount(ids, minlength=mesh.NODES)
    offsets = np.r_[0, np.cumsum(degrees)]
    groups = []
    for lo, hi, degree, _ in receiver_groups:
        if not np.all(degrees[lo:hi] == degree):
            raise ValueError('Unexpected sender degree within group')
        table = order[offsets[lo]:offsets[hi]].reshape(hi-lo, degree)
        if not np.all(ids[table] == np.arange(lo, hi)[:, None]):
            raise ValueError('Sender grouping changed node order')
        table.setflags(write=False)
        groups.append(table)
    if not np.array_equal(np.sort(np.concatenate([t.ravel() for t in groups])), np.arange(mesh.EDGES)):
        raise ValueError('Sender groups do not partition edges')
    return tuple(groups)


def sender_gather(groups):
    @jax.custom_vjp
    def gather(nodes, ids):
        return nodes[ids]

    def forward(nodes, ids):
        return nodes[ids], ()

    def backward(_, edge_grad):
        if edge_grad.shape != (mesh.EDGES, mesh.CHANNELS) or edge_grad.dtype != jnp.float32:
            raise ValueError('Unexpected mesh sender gradient geometry')
        with jax.named_scope('mesh_projection_sender_grouped_vjp'):
            # The established receiver helper validates receiver-specific IDs.
            # Use the separately verified outgoing-edge tables for sender grads.
            groups_out = [jnp.sum(edge_grad[table], axis=1) for table in groups]
            return jnp.concatenate(groups_out, axis=0), None

    gather.defvjp(forward, backward)
    return gather


def bind_sender():
    from graphcast.graphcast import GraphCast
    gate = mesh.ScopedMeshTopology()
    original = GraphCast._run_mesh_gnn

    @wraps(original)
    def scoped(owner, *args, **kwargs):
        with gate.model(owner) as binding:
            ids = binding['edge'].indices.senders
            binding['project_sender'] = sender_gather(make_groups(ids, binding['groups']))
            return original(owner, *args, **kwargs)

    GraphCast._run_mesh_gnn = scoped

    def apply(nodes, edge, key):
        binding = gate.check_current()
        ids = edge.indices.senders
        if (binding['key'] != key or nodes.shape != (mesh.NODES, mesh.CHANNELS)
                or nodes.dtype != jnp.float32 or ids.shape != (mesh.EDGES,)
                or np.dtype(ids.dtype) != np.dtype('int32')):
            raise ValueError('Unexpected mesh sender projection')
        if isinstance(ids, np.ndarray):
            if ids is not binding['edge'].indices.senders:
                raise ValueError('Wrong static mesh sender array')
        elif not isinstance(ids, jax.core.Tracer):
            raise ValueError('Expected the frozen sender or its remat tracer')
        return binding['project_sender'](nodes, ids)
    return apply
