"""Share GenCast's fixed spherical-harmonic grid, leaving random draws per variable."""
from contextlib import contextmanager
from functools import wraps
from unittest.mock import patch

import numpy as np


@contextmanager
def reuse_grid(sampler):
    original = sampler.sample
    last_coords = None
    last_grid = None
    counts = {"grid_builds": 0, "grid_hits": 0}

    @wraps(original)
    def sample(key, power_spectrum, template, grid=None):
        nonlocal last_grid, last_coords
        if grid is None:
            # Coordinate precision and ordering both determine whether a grid is reusable.
            axes = [np.asarray(template.coords[name].data) for name in ("lat", "lon")]
            coords = tuple((axis.shape, axis.dtype.str, axis.tobytes()) for axis in axes)
            if coords != last_coords:
                last_grid = sampler.Grid.for_nodal_data(template)
                last_coords = coords
                counts["grid_builds"] += 1
            else:
                counts["grid_hits"] += 1
            grid = last_grid
        return original(key, power_spectrum, template, grid=grid)

    with patch.object(sampler, "sample", sample):
        yield counts
