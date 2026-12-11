"""Rectangular H3 attention with one spatial query order across all layers."""
import hashlib
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

HEADS = 4
HIDDEN = 128
SCALE = HIDDEN ** -0.5


def load_plan(directory):
    directory = Path(directory)
    manifest = json.loads((directory / "summary.json").read_text())
    with (directory / "plan.npz").open("rb") as handle:
        if hashlib.file_digest(handle, "sha256").hexdigest() != manifest["plan_sha256"]:
            raise ValueError("Rectangular plan digest differs")
    qtile, ktile = manifest["query_tile"], manifest["key_tile"]
    with np.load(directory / "plan.npz", allow_pickle=False) as archive:
        query_order = archive["query_order"]
        perm = query_order[query_order >= 0]
        inverse = archive["inverse"]
        if len(perm) != 40962 or manifest["exact_edges"] != 127019682:
            raise ValueError("Expected the frozen GenCast H3 mesh")
        if not np.array_equal(np.sort(perm), np.arange(len(perm))) or not np.array_equal(perm[inverse], np.arange(len(perm))):
            raise ValueError("Invalid query permutation")
        key = archive["key_order"]
        # Compile the old-node to query-order mapping into the K/V gather indices.
        key_to_query_order = inverse[np.maximum(key, 0)].reshape(-1, ktile)
        groups = []
        for row in manifest["groups"]:
            name = row["name"]
            indices = archive[name+"_q"]
            keys = key_to_query_order[archive[name+"_k"]].reshape(len(indices), -1)
            valid = np.unpackbits(archive[name+"_bits"], axis=-1, bitorder="little").astype(bool)
            if valid.shape != (len(indices),qtile,row["key_slots"]) or keys.shape[-1] != row["key_slots"]:
                raise ValueError("Bucket arrays differ from the H3 plan")
            groups.append(tuple(jax.device_put(arr).block_until_ready() for arr in (indices,keys,valid)))
    return perm, inverse, tuple(groups), manifest


def ordered_products(q, k, v, groups):
    node_count = q.shape[0]
    tile = groups[0][2].shape[-2]
    q_tiles = jnp.pad(q, ((0, (-node_count) % tile), (0,0), (0,0))).reshape(-1,tile,HEADS,HIDDEN)
    outputs = []
    query_ids = []
    for ids, key_nodes, mask in groups:
        q_group, k_group = q_tiles[ids], k[key_nodes]
        scores = jnp.einsum('bqhd,bkhd->bhqk', q_group, k_group, precision=jax.lax.Precision.HIGH)
        scores = jnp.where(mask[:,None], scores * SCALE, -1e30)
        probabilities = jax.nn.softmax(scores, axis=-1)
        v_group = v[key_nodes]
        outputs.append(jnp.einsum('bhqk,bkhd->bqhd', probabilities, v_group,
                                  precision=jax.lax.Precision.HIGHEST))
        query_ids.append(ids)
    ordered = jnp.empty_like(q_tiles).at[jnp.concatenate(query_ids)].set(
        jnp.concatenate(outputs), unique_indices=True)
    return ordered.reshape(-1,HEADS,HIDDEN)[:node_count]


def products(q, k, v, permutation, inverse, groups):
    """One-block entry retaining H3 order on input/output for standalone checks."""
    return ordered_products(q[permutation], k[permutation], v[permutation], groups)[inverse]
