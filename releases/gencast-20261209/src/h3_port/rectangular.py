"""H3 spatial attention, with the QK kernel supplied by the BW1100 backend."""
from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
import hashlib
import json
import os
from pathlib import Path
from unittest.mock import patch

BUCKETS = {4096: 4, 7168: 120, 7680: 192, 8192: 8}
PLAN_SHA = "e080467736f91f187b6b1d261425dd78858efab1e32ac7ba42327ba1adb09cc6"
QUERY = 512
HEADS = 4
DEPTH = 128
NODES = 40962
PADDING = 4 * 10273 - NODES


def load_plan(directory):
    import jax
    import numpy as np

    directory = Path(directory)
    receipt = json.loads((directory / "summary.json").read_text())
    archive_file = directory / "plan.npz"
    if (
        hashlib.sha256(archive_file.read_bytes()).hexdigest() != PLAN_SHA
        or receipt["plan_sha256"] != PLAN_SHA
        or receipt["query_tile"] != QUERY
        or receipt["key_tile"] != 32
        or receipt["exact_edges"] != 127019682
        or {row["key_slots"]: HEADS * row["query_tiles"] for row in receipt["groups"]} != BUCKETS
    ):
        raise ValueError("Invalid frozen H3 rectangular buckets")

    with np.load(archive_file, allow_pickle=False) as archive:
        order = archive["query_order"]
        permutation = order[order >= 0]
        inverse = archive["inverse"]
        if (
            len(permutation) != NODES
            or not np.array_equal(np.sort(permutation), np.arange(NODES))
            or not np.array_equal(permutation[inverse], np.arange(NODES))
        ):
            raise ValueError("Invalid H3 mesh permutation")
        key_nodes = inverse[np.maximum(archive["key_order"], 0)].reshape(-1, 32)
        groups = []
        tiles = []
        for row in receipt["groups"]:
            name = row["name"]
            query_ids = archive[name + "_q"]
            keys = key_nodes[archive[name + "_k"]].reshape(len(query_ids), -1)
            mask = np.unpackbits(archive[name + "_bits"], axis=-1, bitorder="little").astype(bool)
            width = row["key_slots"]
            if keys.shape != (row["query_tiles"], width) or mask.shape != (len(query_ids), QUERY, width):
                raise ValueError(f"Invalid frozen bucket {name}")
            tiles.extend(query_ids.tolist())
            groups.append(tuple(jax.device_put(value).block_until_ready() for value in (query_ids, keys, mask)))
        if sorted(tiles) != list(range((NODES + QUERY - 1) // QUERY)):
            raise ValueError("The rectangular plan must include every query tile exactly once")
    return permutation, inverse, groups


def canonical_qk(q, k, batched_matmul):
    """Convert tile/query/head/depth to the typed FFI's batched matrix ABI."""
    tiles, rows, heads, depth = q.shape
    keys = k.shape[1]
    lhs = q.transpose(0, 2, 1, 3).reshape(tiles * heads, rows, depth)
    rhs = k.transpose(0, 2, 3, 1).reshape(tiles * heads, depth, keys)
    return batched_matmul(lhs, rhs).reshape(tiles, heads, rows, keys)


def ordered_attention(q, k, v, groups, batched_matmul):
    import jax
    import jax.numpy as jnp
    from gencast.infer.runtime.vendor import selective_xf32_ffi as xf32

    use_fusion = os.environ["NP104_MODEL"] == "candidate"
    if not use_fusion:
        raise ValueError("The AV writeback experiment requires the RNE softmax kernel")
    from h3_port import fused_softmax
    fused_softmax.register("/np104/softmax-rne-build-r1")
    block = groups[0][2].shape[-2]
    q_tiles = jnp.pad(q, ((0, (-q.shape[0]) % block), (0, 0), (0, 0)))
    q_tiles = q_tiles.reshape(-1, block, HEADS, DEPTH)
    outputs, query_ids = [], []
    for ids, key_nodes, mask in groups:
        logits = canonical_qk(q_tiles[ids], k[key_nodes], batched_matmul)
        probabilities = fused_softmax.apply(logits, mask)
        # Keep tile/head as the GEMM batch. Each probability row multiplies V
        # once; the private rocBLAS handle selects XF32 only for this call.
        values = v[key_nodes].transpose(0, 2, 1, 3)
        # P was rounded by the softmax store. V still uses the original JAX rule.
        values = jax.lax.reduce_precision(values, exponent_bits=8, mantissa_bits=10)
        weighted = xf32.fast_batched_matmul(probabilities, values, round_inputs=False)
        outputs.append(weighted.transpose(0, 2, 1, 3))
        query_ids.append(ids)
    ordered = jnp.empty_like(q_tiles).at[jnp.concatenate(query_ids)].set(
        jnp.concatenate(outputs), unique_indices=True
    )
    return ordered.reshape(-1, HEADS, DEPTH)[:q.shape[0]]


@contextmanager
def install(transformer, selector, backend, directory):
    import haiku as hk
    import jax.numpy as jnp
    from h3_port.pack_qkv import project

    permutation, inverse, groups = load_plan(directory)
    original = transformer.Transformer.__call__
    ordered = ContextVar("gencast_h3_rectangular_order", default=False)
    hits = Counter()

    @wraps(original)
    def transform(layer, node_features, global_norm_conditioning):
        if (node_features.shape != (1, NODES, 512) or layer._cfg.num_layers != 16
                or layer._cfg.attention_type != "triblockdiag_mha"):
            raise ValueError("Unexpected GenCast H3 transformer")
        token = ordered.set(True)
        try:
            result = original(layer, node_features[:, permutation], global_norm_conditioning)
        finally:
            ordered.reset(token)
        return result[:, inverse]

    def attention(q_input, kv_input, mask, cfg):
        if (not ordered.get() or q_input is not kv_input or q_input.shape != (1, 4, 10273, 512)
                or q_input.dtype != jnp.float32 or (cfg.num_heads, cfg.key_size, cfg.value_size) != (4, 128, 128)
                or mask.shape != (1, 3, 4, 1, 10273, 10273)):
            raise ValueError("Unexpected GenCast H3 attention inputs")
        hits[selector._BLOCK.get()] += 1
        q, k, v = project(q_input.reshape(-1, 512)[:NODES], cfg)
        result = ordered_attention(q, k, v, groups, backend.batched_matmul).reshape(NODES, 512)
        init = hk.initializers.VarianceScaling(cfg.attn_winit_final_mult / cfg.num_layers)
        result = hk.Linear(cfg.d_model, name="mha_final", w_init=init)(result)
        return jnp.pad(result, ((0, PADDING), (0, 0))).reshape(q_input.shape)

    with patch.object(transformer.Transformer, "__call__", transform):
        with patch.object(transformer, "triblockdiag_mha", attention):
            yield hits
