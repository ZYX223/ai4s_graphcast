"""Compare two full (not chunked) Linear forwards, then stream the host error reduction."""
import ctypes
import gzip
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
import haiku as hk
import jax
import numpy as np
from candidate import compile_handler, register, selected_linear, TARGET
from graphcast_bench.optimizations.inference.rne_hook import RneHook
from graphcast_bench.platforms.native import verify_native
from graphcast_bench.router import Router

def check_device():
    hip = ctypes.CDLL('libamdhip64.so')
    count = ctypes.c_int()
    pci = ctypes.create_string_buffer(32)
    assert hip.hipGetDeviceCount(ctypes.byref(count)) == 0 and count.value == 1
    assert hip.hipDeviceGetPCIBusId(pci, len(pci), 0) == 0
    assert pci.value.decode().lower() == os.environ['EXPECTED_PCI']
    return pci.value.decode()

def accuracy(reference, candidate):
    absolute = square = norm = norm_square = maximum = 0.
    changed = 0
    for offset in range(0, len(reference), 2048):
        ref = reference[offset:offset+2048].astype(np.float64)
        alt = candidate[offset:offset+2048].astype(np.float64)
        if not (np.isfinite(ref).all() and np.isfinite(alt).all()):
            raise ValueError('Non-finite output at row '+str(offset))
        delta = alt-ref
        absolute += np.abs(delta).sum(); norm += np.abs(ref).sum()
        square += np.square(delta).sum(); norm_square += np.square(ref).sum()
        changed += np.count_nonzero(delta)
        maximum = max(maximum, float(np.abs(delta).max()))
    return dict(output_elements=int(reference.size), different_elements=int(changed),
                relative_mae_pct=float(100*absolute/norm), relative_l2=float(np.sqrt(square/norm_square)), max_abs=maximum)

def profile(exe, args, path):
    from trace_capture import capture, device_duration

    def run_once(folder):
        with jax.profiler.trace(str(folder)):
            exe(*args).block_until_ready()
        file, = folder.rglob('*.trace.json.gz')
        with gzip.open(file, 'rt') as stream:
            return device_duration(json.load(stream)['traceEvents'], folder)

    return capture(run_once, path)
