"""Explicit ROCTracer physical-to-visible ID adapter; never changes raw traces or compute."""
import argparse
from contextlib import contextmanager
import importlib
import hashlib
import json
import os
from pathlib import Path
import runpy
import sys

GPU_CATEGORIES = {"kernel", "gpu_memcpy", "gpu_memset", "gpu_user_annotation"}


def _device(value):
    if isinstance(value, bool) or not str(value).isdigit():
        raise ValueError("device IDs must be nonnegative integers")
    return int(value)


def _mapping(mapping):
    result = {_device(key): _device(value) for key, value in mapping.items()}
    if not result or len(result) != len(mapping) or len(set(result.values())) != len(result):
        raise ValueError("trace device mapping must be nonempty and one-to-one")
    return result


def visibility_mapping(environ, physical_devices):
    physical = [_device(value) for value in physical_devices]
    if len(set(physical)) != len(physical):
        raise ValueError("physical devices must be unique")
    if not environ.get("HIP_VISIBLE_DEVICES"):
        raise ValueError("an explicit HIP visibility contract is required")
    for key in ("HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"):
        if key in environ and [_device(x.strip()) for x in environ[key].split(",")] != physical:
            raise ValueError("physical selection disagrees with " + key)
    return _mapping({raw: logical for logical, raw in enumerate(physical)})


def mapped_events(events, mapping):
    mapping = _mapping(mapping)
    for event in events:
        args = event.get("args")
        if (event.get("cat") not in GPU_CATEGORIES or not isinstance(args, dict)
                or args.get("device") is None):
            yield event
            continue
        raw = _device(args["device"])
        if raw not in mapping:
            raise ValueError("unmapped physical trace device: " + str(raw))
        yield dict(event, args=dict(args, device=mapping[raw]))


@contextmanager
def install(reader, mapping):
    mapping = _mapping(mapping)
    original = reader.iter_trace_events
    receipt = dict(physical_to_runtime=mapping, raw_trace_unchanged=True,
                   computation_unchanged=True, kernel_events_mapped=0, traces={})

    def read(path):
        count = 0
        try:
            for event in mapped_events(original(path), mapping):
                if event.get("cat") == "kernel":
                    count += 1
                yield event
        finally:
            key = str(Path(path).resolve())
            receipt["traces"][key] = max(count, receipt["traces"].get(key, 0))
            receipt["kernel_events_mapped"] = sum(receipt["traces"].values())

    reader.iter_trace_events = read
    try:
        yield receipt
    finally:
        reader.iter_trace_events = original


def augment_plan(plan, environ, args):
    """Add a parser-only child entry while retaining the frozen launcher gates."""
    if args.platform != "hygon" or args.backend != "flaggems" or not args.profile:
        raise ValueError("trace adapter is limited to explicit Hygon FlagGems profile runs")
    mapping = visibility_mapping(environ, [args.gpu])
    command = list(plan["command"])
    entries = [i for i, item in enumerate(command)
               if item.endswith("/run_training_with_native_io.py")]
    if len(entries) != 1:
        raise ValueError("expected exactly one frozen training adapter entry")
    path = Path(__file__).resolve()
    command[entries[0]:entries[0]] = [str(path), "--physical-devices", args.gpu,
        "--record", str(args.output_dir.resolve() / "profile-device-mapping.json")]
    return dict(plan, command=command, profiler_device_adapter=dict(
        source=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        physical_to_runtime=mapping, raw_trace_unchanged=True, target_compute_unchanged=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--physical-devices", required=True)
    parser.add_argument("--record", type=Path, required=True)
    parser.add_argument("entry", type=Path)
    parser.add_argument("training_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    mapping = visibility_mapping(os.environ, args.physical_devices.split(","))
    if args.record.exists():
        parser.error("mapping receipt must not overwrite old evidence")
    import torch
    if not torch.version.hip or torch.cuda.device_count() != len(mapping):
        raise ValueError("adapter requires matching actual HIP visible devices")
    reader = importlib.import_module("graphcast_compat.profiled_mfu")
    old_argv = sys.argv
    receipt = None
    try:
        sys.argv = [str(args.entry), *args.training_args]
        with install(reader, mapping) as receipt:
            receipt.update(reader_source=str(Path(reader.__file__).resolve()),
                           torch_device_names=[torch.cuda.get_device_name(i) for i in range(len(mapping))])
            runpy.run_path(str(args.entry), run_name="__main__")
    finally:
        sys.argv = old_argv
        if receipt is not None:
            args.record.parent.mkdir(parents=True, exist_ok=True)
            with args.record.open("x") as output:
                json.dump(receipt, output, indent=2)


if __name__ == "__main__":
    main()
