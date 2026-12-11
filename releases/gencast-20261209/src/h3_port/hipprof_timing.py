"""Take the union of physical HIP kernel intervals from a scoped HIPPROF trace."""

from collections import Counter
import json
from pathlib import Path
from typing import Optional, Sequence


def union_seconds(intervals):
    duration_ns = 0
    covered_until_ns = 0
    for begin_ns, end_ns in sorted(intervals):
        duration_ns += max(0, end_ns - max(begin_ns, covered_until_ns))
        covered_until_ns = max(covered_until_ns, end_ns)
    return duration_ns / 1e9


def measure(paths: Sequence[Path], *, model_pid: Optional[int] = None):
    kernel_intervals = []
    copy_intervals = []
    names = Counter()
    duration_ns = Counter()
    seen = set()
    devices = set()
    for path in paths:
        events = json.loads(path.read_text())["traceEvents"]
        for event in events:
            category = event.get("cat", "")
            if event.get("ph") != "X" or category not in ("HIPOPS", "HIPCOPY", "COPY"):
                continue
            args = event["args"]
            if model_pid is not None and int(args.get("pid", -1)) != model_pid:
                raise ValueError(f"Other process captured by HIPPROF: {args.get('pid')}")
            begin, end = int(args["BeginNs"]), int(args["EndNs"])
            if end < begin:
                raise ValueError(f"Invalid HIP event in {path}: {event['name']}")
            if category != "HIPOPS":
                copy_intervals.append((begin, end))
                continue
            name = args.get("name", event["name"])
            device = args["devId"]
            devices.add(device)
            key = device, args["queueId"], begin, end, name
            if key in seen:
                raise ValueError(f"Duplicate HIP kernel event: {key}")
            seen.add(key)
            kernel_intervals.append((begin, end))
            names[name] += 1
            duration_ns[name] += end - begin
    if len(devices) != 1:
        raise ValueError(f"Expected kernel events from one device, found {devices}")
    return {
        "trace_files": [str(path) for path in paths],
        "device_ids": sorted(devices),
        "warnings": [],
        "kernel_count": len(kernel_intervals),
        "gpu_active_seconds": union_seconds(kernel_intervals),
        "copy_memset_union_seconds": union_seconds(copy_intervals),
        "kernel_sum_seconds": sum(duration_ns.values()) / 1e9,
        "kernel_span_seconds": (
            max(end for _, end in kernel_intervals) - min(begin for begin, _ in kernel_intervals)
        ) / 1e9,
        "kernels_by_sum_seconds": [
            [name, nanoseconds / 1e9, names[name]]
            for name, nanoseconds in duration_ns.most_common()
        ],
    }
