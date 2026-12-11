"""Keep one spatial ordering through the H3 Mesh Transformer and pack Q/K/V."""
from contextlib import contextmanager
from contextvars import ContextVar
from functools import partial, wraps
from pathlib import Path
import sys
from unittest.mock import patch

import retry_cache
import run_cached_noise_h3 as noise
import run_sparse_edge_h3 as edges
import run_sparse_h3 as sparse

PLAN = Path("/rect-plan")
ORDERED = ContextVar("h3_rectangular_query_order", default=False)


@contextmanager
def rectangular(denoiser, mesh, **kwargs):
    import haiku as hk
    import jax.numpy as jnp
    from graphcast import sparse_transformer
    import aligned_selector
    from pack_qkv import project
    from rect_attention import load_plan, ordered_products

    perm, inverse, groups, receipt = load_plan(PLAN)
    base_transform = sparse_transformer.Transformer.__call__
    n_nodes = sparse.NODE_COUNT
    transformer_calls = 0

    @wraps(base_transform)
    def transform(self, node_features, global_norm_conditioning):
        nonlocal transformer_calls
        if (node_features.shape != (1,n_nodes,512) or self._cfg.num_layers != 16
                or self._cfg.attention_type != "triblockdiag_mha"):
            raise ValueError("Unexpected H3 graph transformer shape")
        token = ORDERED.set(True)
        try:
            transformed = base_transform(self, node_features[:,perm], global_norm_conditioning)
        finally:
            ORDERED.reset(token)
        transformer_calls += 1
        return transformed[:,inverse]

    def attention(q_input, kv_input, mask, cfg):
        if (not ORDERED.get() or q_input is not kv_input or q_input.shape != (1,4,10273,512)
                or q_input.dtype != jnp.float32 or (cfg.num_heads,cfg.key_size,cfg.value_size) != (4,128,128)
                or mask.shape != (1,3,4,1,10273,10273)):
            raise ValueError("Unexpected H3 rectangular attention scope")
        block = aligned_selector._BLOCK.get()
        sparse.trace_calls[block] += 1
        q,k,v = project(q_input.reshape(-1,512)[:n_nodes],cfg)
        output = ordered_products(q,k,v,groups).reshape(n_nodes,512)
        init = hk.initializers.VarianceScaling(cfg.attn_winit_final_mult / cfg.num_layers)
        projected = hk.Linear(cfg.d_model,name="mha_final",w_init=init)(output)
        return jnp.pad(projected,((0,4*10273-n_nodes),(0,0))).reshape(q_input.shape)

    with sparse.old_install(denoiser, mesh, **kwargs) as graph:
        if graph["graph_cache_manifest_sha256"] != "169d1aacaa177bfeab62eb642f18af5c8e286e8c6ec9b271975958553f2c9a66":
            raise ValueError("Rectangular plan is bound to H3's frozen mesh cache")
        with patch.object(sparse_transformer.Transformer,"__call__",transform), \
             patch.object(sparse_transformer,"triblockdiag_mha",attention):
            yield graph
        if transformer_calls != 2:
            raise ValueError(f"Unexpected Mesh Transformer tracing count {transformer_calls}")
        graph["sparse_attention"] = dict(mask_edges=receipt["exact_edges"], plan_sha256=receipt["plan_sha256"],
            trace_calls=dict(sparse.trace_calls), packed_qkv=True, spatial_order_per_transformer=True,
            groups=receipt["groups"], rectangular=receipt,
            selected={"computed_fraction_of_h3":receipt["dense_pairs_within_tiles"]/(4*3*10273**2)})


def load(steps):
    driver = edges.load(steps)
    save = driver.write

    def write(path, data):
        if path.name in ("trial.json","precision-audit.json","aligned-run-evidence.json"):
            data = dict(data, attention="rectangular_exact_mask_and_packed_qkv",
                        attention_core_sha256=driver.sha(Path(__file__).with_name("rect_attention.py")),
                        qkv_sha256=driver.sha(Path(__file__).with_name("pack_qkv.py")))
        save(path,data)

    driver.write = write
    return driver


if __name__ == "__main__":
    sys.path.insert(0,"/aligned-runtime")
    import aligned_selector
    bound = partial(sparse.sparse_bind,aligned_selector,aligned_selector.bind_aligned)
    with patch.object(sparse,"install",rectangular), patch.object(noise,"install",edges.install), \
         patch.object(noise,"load_with_noise_receipt",load), patch.object(aligned_selector,"bind_aligned",bound):
        raise SystemExit(retry_cache.main())
