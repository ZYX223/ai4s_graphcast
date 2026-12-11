"""Verify grid and basis reuse with the H3 predictor and its original random keys."""
from contextlib import contextmanager
from unittest.mock import patch

import bw_vertex_anchor_adapter_060 as anchor
import cached_geometry
import noise_grid
import run_cached_h3 as cached
import run_pair_member as trial

@contextmanager
def install(denoiser, mesh, **kwargs):
    from graphcast import samplers_utils
    with cached_geometry.install(denoiser, mesh, **kwargs) as graph:
        with noise_grid.reuse_grid(samplers_utils) as counts:
            yield graph
    if counts["grid_builds"] != 1 or counts["grid_hits"] < 1:
        raise RuntimeError("The shared noise grid was not confirmed")
    graph.update(noise_grid=dict(counts, implementation_sha256=cached_geometry.cache.sha(noise_grid.__file__)))

def load_with_noise_receipt(steps):
    driver = cached.load_with_geometry_receipt(steps)
    save = driver.write

    def write(path, data):
        if path.name in ("trial.json", "precision-audit.json", "aligned-run-evidence.json"):
            data = dict(data, noise_grid="reuse_by_exact_coordinates",
                        noise_grid_impl_sha256=cached_geometry.cache.sha(noise_grid.__file__))
        save(path, data)

    driver.write = write
    return driver


if __name__ == "__main__":
    with patch.object(anchor, "install_bw_vertex_anchor", install), \
         patch.object(trial, "load_driver", load_with_noise_receipt):
        raise SystemExit(trial.main())
