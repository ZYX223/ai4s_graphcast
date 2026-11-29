"""Recompute 40-step GPU-active MFU and all nine +240h output comparisons on CPU."""
from collections import Counter
from hashlib import sha256
import importlib.util
import json
import math
from pathlib import Path
from statistics import median
import sys
import sysconfig

from graphcast_bench.validation.inference_comparison import compare_frames, load_frame, reference_files
from inference_xplane import capture, union

ROOT = Path("/probe")
REFERENCE = Path("/reference")
PEAK = 170.3936e12
ROUNDS = 3
STEPS = 40


def read(path):
    return json.loads(path.read_text())


def digest(path):
    h = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def gpu_time(run, index, expected):
    # Load the XSpace schema alone. Protobuf parsing needs no accelerator.
    schema = Path(sysconfig.get_path("purelib")) / "tensorflow/tsl/profiler/protobuf/xplane_pb2.py"
    spec = importlib.util.spec_from_file_location("xplane_schema", schema)
    schema_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(schema_module)
    label = f"round-{index}"
    path, = (run / "traces" / label).rglob("*.xplane.pb")
    space = schema_module.XSpace()
    space.ParseFromString(path.read_bytes())
    data = capture(space, label)
    if data["outside_kernels"]:
        raise ValueError("Unexpected kernels outside measured range")
    names = Counter(name for _, _, name in data["kernels"])
    assert all(names[kernel] == count * STEPS for kernel, count in expected.items())
    assert not any(name.startswith("Cijk") for name in names)
    ns = union((start, end) for start, end, _ in data["kernels"])
    duration = data["range_ns"][1] - data["range_ns"][0]
    assert 0 < ns <= duration
    return dict(trace=str(path.relative_to(run)), trace_sha256=digest(path),
                gpu_active_s=ns / 1e9, physical_kernels=len(data["kernels"]),
                actual_routed_kernel_counts={name:names[name] for name in expected},
                memcpy_memset_union_s=union((a,b) for a,b,_ in data["copies"]) / 1e9,
                trace_warnings=list(space.warnings))
