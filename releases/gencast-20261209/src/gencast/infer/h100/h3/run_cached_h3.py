"""Use validated geometry in the unmodified H3 forecasting and precision path."""
from pathlib import Path
import resource
from unittest.mock import patch

import bw_vertex_anchor_adapter_060 as original
import cached_geometry
import run_pair_member as trial

load_frozen = trial.load_driver

def load_with_geometry_receipt(steps):
    driver = load_frozen(steps)
    save = driver.write

    def write(path, data):
        data = dict(data)
        if data.get("graph_cache_method") == "canonical_vertices_original_builders":
            data.update(graph_cache_method="h3_verified_restore",
                        graph_cache_adapter_sha256=driver.sha(Path(cached_geometry.__file__)),
                        graph_cache_reader_sha256=driver.sha(Path(cached_geometry.cache.__file__)))
        if path.name == "trial.json":
            data.update(graph_cache_method="h3_verified_restore",
                        process_peak_rss_gib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2)
        save(path, data)

    driver.write = write
    return driver

if __name__ == "__main__":
    with patch.object(original, "install_bw_vertex_anchor", cached_geometry.install), \
         patch.object(trial, "load_driver", load_with_geometry_receipt):
        raise SystemExit(trial.main())
