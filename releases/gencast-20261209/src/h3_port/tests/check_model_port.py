"""Validate the migrated graph against the fixed model inputs on JAX CPU."""
from pathlib import Path
from types import SimpleNamespace

import haiku as hk
import jax
import jax.numpy as jnp
import numpy as np
import xarray as xr

from graphcast import checkpoint, denoiser, gencast, icosahedral_mesh, sparse_transformer
from h3_port.backend import inspect_artifacts
from h3_port.pack_qkv import project
from h3_port.rectangular import NODES, QUERY, load_plan
from h3_port.static_geometry import cache, install

root = Path("/candidate")
port = root / "h3_port"
assert {device.platform for device in jax.devices()} == {"cpu"}

with next(Path("/assets").rglob("GenCast 0p25deg <2019.npz")).open("rb") as stream:
    cfg = checkpoint.load(stream, gencast.CheckPoint).denoiser_architecture_config
assert cfg.sparse_transformer_config.attention_k_hop == 32
with xr.open_dataset(next(Path("/assets").rglob("source-era5_date-2019-03-29_res-0.25_levels-13_steps-01.nc"))) as weather:
    coords = xr.Dataset(coords={name:weather[name].load() for name in ("lat", "lon")})


@hk.transform
def init(inputs):
    model = denoiser._DenoiserArchitecture(cfg)
    model._maybe_init(inputs)
    return model._num_grid_nodes


with install(denoiser, icosahedral_mesh, directory="/canonical",
             cpu_gate_path=port/"assets/cpu-vertex-gate.json",
             expected_source_manifest_sha256=cache.sha(root/"source-manifest.json")) as report:
    init.init(jax.random.PRNGKey(0), coords)
    try:
        init.init(jax.random.PRNGKey(0), coords.assign_coords(lon=coords.lon.values[::-1]))
    except RuntimeError as error:
        if "coordinates differ" not in str(error):
            raise
    else:
        raise AssertionError("Wrong grid accepted")
assert report["passed"] and report["model_arrays_matched"] == 36 and not any(report["builder_calls"].values())
print("Static restoration matched 36 fields, skipped all 3 graph builders and rejected a different longitude order.", flush=True)
_, _, groups = load_plan(port/"assets/rect-plan")
observed_edges = 0
for ids, _, mask in groups:
    live = np.asarray(ids)[:, None] * QUERY + np.arange(QUERY) < NODES
    mask = np.asarray(mask)
    # The plan gives each discarded padding query a finite softmax row.
    assert np.all(mask[~live].sum(axis=-1) == 1)
    observed_edges += int(np.count_nonzero(mask[live]))
assert observed_edges == 127019682
print("Verified four rectangular buckets, including all 127019682 mask connections.", flush=True)
_, artifacts = inspect_artifacts(port/"artifacts")
print("Verified four code object digests, shapes and XF32 instruction lists.", flush=True)

config = SimpleNamespace(num_heads=4, key_size=128, value_size=128, attn_winit_mult=1, num_layers=16)
def projections(x, packed):
    with hk.experimental.name_scope("block_00"):
        if packed:
            return project(x, config)
        return tuple(sparse_transformer.multihead_linear(x, part, config) for part in ("q", "k", "v"))

key = jax.random.PRNGKey(0)
x = jax.random.normal(key, (19, 512))
model = hk.transform(projections)
parameters = model.init(key, x, False)
for actual, expected in zip(model.apply(parameters, key, x, True), model.apply(parameters, key, x, False), strict=True):
    np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=3e-6)
print("Packed QKV accepted all original parameter scopes and matched CPU output.", flush=True)
