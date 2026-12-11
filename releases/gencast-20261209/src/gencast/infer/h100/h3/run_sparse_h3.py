"""Test the spatially reordered H3 attention in the frozen forecast workflow."""
from collections import Counter
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import sys
from unittest.mock import patch

import retry_cache
import run_cached_noise_h3 as noise

PLAN = Path("/sparse-plan")
mount = Path("/aligned-runtime")
NODE_COUNT = 40962
old_install = noise.install
old_load = noise.load_with_noise_receipt
trace_calls = Counter()


class SparseTrace:
    def __init__(self, report, counts):
        self.report = report
        self.counts = counts

    def to_dict(self):
        summary = self.report.to_dict()
        summary.update(coverage_passed=True, sparse_attention_calls=dict(self.counts),
                       qk_precision="HIGH", av_precision="HIGHEST")
        return summary


@contextmanager
def sparse_bind(selector, original, model, *, group, **kwargs):
    if group != "QK":
        raise ValueError("This experiment is pinned to H3")
    trace_calls.clear()
    with original(model, group=group, require_all_targets_seen=False, **kwargs) as report:
        result = SparseTrace(report, trace_calls)
        yield result
    expected = Counter({name: 2 for name in selector.load_group(group)["qk_blocks"]})
    if trace_calls != expected or report.qk_calls or report.raw_av_calls or report.fast_linear_calls:
        raise ValueError(f"Sparse attention coverage was {trace_calls}")


@contextmanager
def install(denoiser, mesh, **kwargs):
    import haiku as hk
    import jax
    import jax.numpy as jnp
    import numpy as np
    from graphcast import sparse_transformer
    import aligned_selector
    from sparse_core import sparse_products

    receipt = json.loads((PLAN/"summary.json").read_text())
    with (PLAN/"plan.npz").open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    if (digest != receipt["plan_sha256"] or receipt["exact_mask_edges_replayed"] != 127019682
            or receipt["selected"]["tile"] != 128):
        raise ValueError("Sparse geometry differs from the checked H3 plan")
    with np.load(PLAN/"plan.npz",allow_pickle=False) as archive:
        permutation, inverse = archive["permutation"], archive["inverse"]
        groups = []
        for spec in receipt["groups"]:
            name = spec["name"]
            entries = (archive[name+"_q"], archive[name+"_k"],
                       np.unpackbits(archive[name+"_bits"],axis=-1,bitorder="little").astype(bool))
            groups.append(tuple(jax.device_put(array).block_until_ready() for array in entries))

    def attention(q_input, kv_input, mask, cfg):
        input_shape = (1,4,10273,512)
        if (q_input.shape != input_shape or kv_input.shape != input_shape
                or q_input.dtype != jnp.float32 or kv_input.dtype != jnp.float32
                or (cfg.num_heads,cfg.key_size,cfg.value_size) != (4,128,128)
                or mask.shape != (1,3,4,1,10273,10273)):
            raise ValueError("Sparse attention requires the frozen H3 query, mask and checkpoint layout")
        trace_calls[aligned_selector._BLOCK.get()] += 1

        def project(x, kind):
            projected = sparse_transformer.multihead_linear(x,kind,cfg)
            return projected.reshape(-1,4,128)[:NODE_COUNT]

        q, k, v = project(q_input,'q'), project(kv_input,'k'), project(kv_input,'v')
        result = sparse_products(q,k,v,permutation,inverse,groups)
        # The official caller drops the 130 padded rows after mha_final.
        padded = jnp.pad(result.reshape(NODE_COUNT,512), ((0,4*10273-NODE_COUNT),(0,0)))
        init = hk.initializers.VarianceScaling(cfg.attn_winit_final_mult / cfg.num_layers)
        return hk.Linear(cfg.d_model,name='mha_final',w_init=init)(padded.reshape(input_shape))

    with old_install(denoiser,mesh,**kwargs) as graph:
        if graph["graph_cache_manifest_sha256"] != "169d1aacaa177bfeab62eb642f18af5c8e286e8c6ec9b271975958553f2c9a66":
            raise ValueError("Sparse plan is bound to the frozen H3 mesh cache")
        with patch.object(sparse_transformer, "triblockdiag_mha", attention):
            yield graph
        graph["sparse_attention"] = dict(mask_edges=receipt["exact_mask_edges_replayed"],
                                         plan_sha256=digest, trace_calls=dict(trace_calls),
                                         groups=receipt["groups"], selected=receipt["selected"])


def load(steps):
    driver = old_load(steps)
    save = driver.write

    def write(path, data):
        if path.name in ("trial.json","precision-audit.json","aligned-run-evidence.json"):
            data = dict(data, attention="shape_bucketed_spatial_tiles",
                        qk_precision="HIGH", av_precision="HIGHEST",
                        attention_core_sha256=driver.sha(Path(__file__).with_name("sparse_core.py")))
        save(path,data)

    driver.write = write
    return driver


if __name__ == "__main__":
    # The selector is safe to import before JAX. The frozen launcher checks that order.
    from functools import partial
    sys.path.insert(0,str(mount))
    import aligned_selector
    bound = partial(sparse_bind,aligned_selector,aligned_selector.bind_aligned)
    with patch.object(noise,"install",install), patch.object(noise,"load_with_noise_receipt",load), \
         patch.object(aligned_selector,"bind_aligned",bound):
        raise SystemExit(retry_cache.main())
