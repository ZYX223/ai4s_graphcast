"""Exact H3 neighborhood attention on spatial query and key tiles."""
import jax
import jax.numpy as jnp

HEADS = 4
HIDDEN = 128
SCALE = HIDDEN**-0.5

def sparse_products(q, k, v, permutation, inverse, groups):
    tile = 128
    pad = (-q.shape[0]) % tile
    tiles = (len(permutation) + pad) // tile

    def arrange(x):
        return jnp.pad(x[permutation], ((0,pad),(0,0),(0,0))).reshape(tiles,tile,HEADS,HIDDEN)

    q, k, v = arrange(q), arrange(k), arrange(v)
    outputs = []
    query_ids = []
    for ids, kv_ids, mask in groups:
        batch_count = ids.size
        q_group = q[ids]
        k_group = k[kv_ids].reshape(batch_count,-1,HEADS,HIDDEN)
        v_group = v[kv_ids].reshape(batch_count,-1,HEADS,HIDDEN)
        scores = jnp.einsum('bqhd,bkhd->bhqk', q_group, k_group, precision=jax.lax.Precision.HIGH)
        scores = jnp.where(mask[:,None], scores * SCALE, -1e30)
        probabilities = jax.nn.softmax(scores, axis=-1)
        outputs.append(jnp.einsum('bhqk,bkhd->bqhd', probabilities, v_group,
                                  precision=jax.lax.Precision.HIGHEST))
        query_ids.append(ids)
    # Each query tile occurs in one group. Scatter before returning H3's node order.
    ordered = jnp.empty_like(q).at[jnp.concatenate(query_ids)].set(
        jnp.concatenate(outputs), unique_indices=True)
    return ordered.reshape(-1,HEADS,HIDDEN)[inverse]
