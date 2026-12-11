"""Try TF32x3 only for the four measured rectangular H3 attention AV buckets."""
from collections import Counter
from contextlib import contextmanager
from functools import partial
from pathlib import Path
import sys
from unittest.mock import patch

import retry_cache
import run_cached_noise_h3 as noise
import run_rect_edge_h3 as rect
import run_sparse_edge_h3 as edges
import run_sparse_h3 as sparse

AV_EQUATION = "bhqk,bkhd->bqhd"
AV_CASES = {4096: 1, 7168: 30, 7680: 48, 8192: 2}
ALGORITHM = "TF32_TF32_F32_X3"


class AVTrace(sparse.SparseTrace):
    def to_dict(self):
        return dict(super().to_dict(), av_precision=ALGORITHM)


@contextmanager
def install(denoiser, mesh, **kwargs):
    import jax
    import jax.numpy as jnp
    import rect_attention

    base_products = rect_attention.ordered_products
    hits = Counter()

    def products(q, k, v, groups):
        einsum = jnp.einsum

        def with_av_x3(equation, *args, **options):
            if equation != AV_EQUATION:
                return einsum(equation, *args, **options)
            probabilities, values = args
            k_size = probabilities.shape[-1]
            tiles = AV_CASES.get(k_size)
            if (
                options.get("precision") != jax.lax.Precision.HIGHEST
                or probabilities.dtype != jnp.float32
                or values.dtype != jnp.float32
                or probabilities.shape != (tiles, 4, 512, k_size)
                or values.shape != (tiles, k_size, 4, 128)
            ):
                raise ValueError(f"Unexpected rectangular AV operands {probabilities.shape}, {values.shape}")
            hits[k_size] += 1
            return einsum(equation, *args, **{**options, "precision": ALGORITHM})

        with patch.object(jnp, "einsum", with_av_x3):
            return base_products(q, k, v, groups)

    with patch.object(rect_attention, "ordered_products", products):
        with edges.install(denoiser, mesh, **kwargs) as graph:
            yield graph
            expected = {key: 2 * 16 for key in AV_CASES}
            if hits != expected:
                raise RuntimeError(f"Unexpected rectangular AV tracing coverage {hits}")
            graph["av_tf32x3"] = {"precision": ALGORITHM, "trace_calls_by_key_slots": dict(hits)}


def load(steps):
    def load_av_precision(count):
        driver = sparse.old_load(count)
        save = driver.write

        def write(path, data):
            if path.name in ("trial.json", "precision-audit.json", "aligned-run-evidence.json"):
                data = dict(
                    data,
                    qk_precision="HIGH",
                    av_precision=ALGORITHM,
                    av_tf32x3_source_sha256=driver.sha(Path(__file__)),
                )
            save(path, data)

        driver.write = write
        return driver

    # Preserve the graph, edge and QKV receipts while recording the new AV algorithm.
    with patch.object(sparse, "load", load_av_precision):
        return rect.load(steps)


if __name__ == "__main__":
    sys.path.insert(0, "/aligned-runtime")
    import aligned_selector

    bound = partial(sparse.sparse_bind, aligned_selector, aligned_selector.bind_aligned)
    with (
        patch.object(sparse, "install", rect.rectangular),
        patch.object(sparse, "SparseTrace", AVTrace),
        patch.object(noise, "install", install),
        patch.object(noise, "load_with_noise_receipt", load),
        patch.object(aligned_selector, "bind_aligned", bound),
    ):
        raise SystemExit(retry_cache.main())
