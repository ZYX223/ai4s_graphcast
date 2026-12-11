"""Retry H3 cache validation with serialized heartbeat writes and process-local NumPy allocation policy."""
from contextlib import contextmanager
from functools import wraps
import os
import threading
from unittest.mock import patch


@contextmanager
def serialize_heartbeat(inference):
    # The frozen runner gives the timer thread and rollout thread one temporary filename.
    # Hold a lock across both the snapshot and its rename to preserve write order.
    lock = threading.Lock()
    original = inference.Heartbeat.write

    @wraps(original)
    def write(self):
        with lock:
            return original(self)

    with patch.object(inference.Heartbeat, "write", write):
        yield


def main():
    import numpy as np
    import run_pair_member as trial
    import run_cached_h3 as cached
    import run_cached_noise_h3 as noise

    if np.core.multiarray._get_madvise_hugepage():
        raise ValueError("Expected NumPy hugepage advice to be disabled for this retry")
    use_noise = os.environ["GENCAST_SHARE_NOISE_GRID"] == "1"
    adapter = noise.install if use_noise else cached.cached_geometry.install
    loader = noise.load_with_noise_receipt if use_noise else cached.load_with_geometry_receipt
    profile = trial.profile_steps

    @contextmanager
    def measured(inference, trace_dir, selected):
        with serialize_heartbeat(inference), profile(inference, trace_dir, selected):
            yield

    def load(steps):
        driver = loader(steps)
        save = driver.write
        def write(path, data):
            if path.name in ("trial.json", "precision-audit.json", "aligned-run-evidence.json"):
                data = dict(data, serialized_heartbeat=True, numpy_madvise_hugepage=False,
                            shared_noise_grid=use_noise)
            save(path, data)
        driver.write = write
        return driver

    with patch.object(cached.original, "install_bw_vertex_anchor", adapter), \
         patch.object(trial, "load_driver", load), patch.object(trial, "profile_steps", measured):
        return trial.main()


if __name__ == "__main__":
    raise SystemExit(main())
