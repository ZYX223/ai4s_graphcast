"""Capture selected rollout steps and serialize writes from the heartbeat threads."""
from contextlib import contextmanager
from ctypes import CDLL
from functools import lru_cache
import os
from threading import Lock
from unittest.mock import patch


@lru_cache(maxsize=1)
def hip_runtime():
    return CDLL("libamdhip64.so")


def hip_profiler_switch(action):
    code = getattr(hip_runtime(), f"hipProfiler{action}")()
    if code != 0:
        raise RuntimeError(f"hipProfiler{action} failed with status {code}")


@contextmanager
def capture_steps(inference, jax, root, selected, *, profiler="jax"):
    heartbeat = inference.Heartbeat
    original_write = heartbeat.write
    original_update = heartbeat.update
    lock = Lock()
    active = None
    captured = set()

    marked = os.environ.get("NP104_STEPS") == "30" and profiler == "hipprof"
    def mark_boundary():
        if marked and CDLL("/np104/softmax-build-r1/libmarker.so").MarkTrial():
            raise RuntimeError("Failed to delimit the weather step in HIPPROF")
    def end_capture():
        if profiler == "hipprof":
            mark_boundary()
            hip_profiler_switch("Stop")
        else:
            jax.profiler.stop_trace()

    def write(self):
        with lock:
            return original_write(self)

    def update(self, phase, step=0):
        nonlocal active
        if phase == "rollout" and active == step:
            end_capture()
            captured.add(step)
            active = None
        original_update(self, phase, step)
        if phase == "rollout" and step + 1 in selected:
            if profiler == "hipprof":
                hip_profiler_switch("Start")
                mark_boundary()
            else:
                path = root / f"step-{step+1:02d}"
                path.mkdir(parents=True)
                jax.profiler.start_trace(str(path), create_perfetto_link=False)
            active = step + 1

    with patch.object(heartbeat, "write", write), patch.object(heartbeat, "update", update):
        try:
            yield captured
        finally:
            if active is not None:
                end_capture()
