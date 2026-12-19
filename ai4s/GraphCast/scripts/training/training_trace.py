"""Read one profiler window at a time without materializing a multi-GB Chrome trace."""

from __future__ import annotations

import sys
from collections import Counter, defaultdict
from pathlib import Path

from operator_coverage import sha256
from profiled_mfu import iter_trace_events


def cpu_index(threads):
    links, ambiguous, parents = {}, set(), defaultdict(Counter)
    for thread, rows in threads.items():
        stack = []
        for start, duration, external, name in sorted(rows, key=lambda item: item[:2]):
            end = start - duration
            while stack and end > stack[-1][0] + 0.01:
                stack.pop()
            parent = stack[-1][1] if stack else ""
            op = parent
            if name.startswith("aten::"):
                op = name[6:].split(".", 1)[0]
                parents[op][parent] += 1
            stack.append((end, op))
            if external is not None:
                key = (*thread, external)
                if key in links:
                    ambiguous.add(key)
                links[key] = (op, start, end)
    for key in ambiguous:
        del links[key]
    return links, parents


def resolve(launches, external, links, threads):
    matches = set()
    for thread, launch_id, start, end in launches:
        if launch_id is not None and external is not None and launch_id != external:
            continue
        key = (*thread, launch_id if launch_id is not None else external)
        if key in links:
            op, left, right = links[key]
            if (
                launch_id is not None and external is not None
            ) or left <= start <= end <= right + 0.01:
                matches.add(op)
        elif len(launches) == 1 and launch_id is None and external is None:
            # Some backends omit both IDs. Require a unique innermost enclosing op.
            enclosing = []
            for _, _, event_id, _ in threads[thread]:
                scope = links.get((*thread, event_id))
                if scope and scope[1] <= start <= end <= scope[2]:
                    enclosing.append((scope[2] - scope[1], scope[0]))
            if enclosing:
                smallest = min(enclosing)[0]
                matches = {op for span, op in enclosing if span == smallest}
    return matches.pop() if len(matches) == 1 else None


def chrome_trace(path, sequence):
    threads, launches = defaultdict(list), defaultdict(list)
    windows, devices, kernels = set(), set(), []
    for event in iter_trace_events(path):
        if event.get("ph") != "X":
            continue
        cat, args = event.get("cat", ""), event.get("args", {})
        name = sys.intern(event.get("name", ""))
        external, correlation = args.get("External id"), args.get("correlation")
        if cat == "kernel":
            kernels.append((name, correlation, external))
            devices.add(args.get("device"))
        elif cat in ("cpu_op", "user_annotation"):
            if name.startswith("ProfilerStep#"):
                windows.add(name)
            threads[event["pid"], event["tid"]].append((event["ts"], -event["dur"], external, name))
        elif cat.endswith(("_runtime", "_driver")) and correlation is not None:
            launches[correlation].append(
                ((event["pid"], event["tid"]), external, event["ts"], event["ts"] + event["dur"])
            )
    if windows != {f"ProfilerStep#{sequence}"} or not kernels or len(devices) != 1:
        raise ValueError(f"expected one measured window and one device in {path}")
    links, parents = cpu_index(threads)
    calls, unknown, timed = defaultdict(Counter), Counter(), Counter()
    for name, correlation, external in kernels:
        options = launches.get(correlation, ())
        op = resolve(options, external, links, threads)
        if op is None:
            unknown[name] += 1
        elif external is None and len(options) == 1 and options[0][1] is None:
            timed[op, name] += 1
        else:
            calls[op][name] += 1
    # Clock overlap alone can put a GEMM under an adjacent view. Require the
    # same ATen/kernel pair with an ID in this window before crediting it.
    for (op, name), count in timed.items():
        if name in calls.get(op, {}):
            calls[op][name] += count
        else:
            unknown[name] += count
    return {
        "sha": sha256(path),
        "kernels": len(kernels),
        "calls": calls,
        "parents": parents,
        "unknown": unknown,
        "device": devices.pop(),
    }


def read_trace(directory: Path, sequence: int):
    manifest = directory / "npu_raw_profiles.json"
    if manifest.is_file():
        from ascend_coverage import ascend_trace

        return ascend_trace(manifest, sequence)
    name = "trace.json" if sequence == 1 else f"trace_cycle_{sequence:03d}.json"
    return chrome_trace(directory / name, sequence)
