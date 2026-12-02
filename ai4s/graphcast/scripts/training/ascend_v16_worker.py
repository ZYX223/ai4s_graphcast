"""Bind the V16 rank worker to the frozen engine and the requested update schedule."""
from dataclasses import replace
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import runpy
import sys

from ascend_v16 import ROLLOUTS


class DiagnosticSchedule:
    def __init__(self, parent, mode):
        self.parent, self.mode = parent, mode

    def __getattr__(self, name):
        return getattr(self.parent, name)

    def value_for_update(self, index):
        value = self.parent.value_for_update(index)
        if self.mode == "short8":
            if index < 3:
                return value
            rollout = ROLLOUTS[min(index, len(ROLLOUTS) - 1)]
            phase = "np43_single_process_r"
            offset = 3
        else:
            if index < 2:
                return value
            rollout = min(max(index, 1), 12)
            phase = "coverage_r"
            offset = 2
        return replace(value, update_index=index, phase_index=2, phase_name=phase + str(rollout),
                       phase_update_index=index - offset, learning_rate=3e-7, rollout_steps=rollout)


def short8_timing_context(env, driver_file=Path("/usr/local/Ascend/driver/version.info")):
    """Record observable cache state before device initialization, outside update timing."""
    caches = {}
    for key in ("TRITON_CACHE_DIR", "FLAGGEMS_CACHE_DIR", "XDG_CACHE_HOME"):
        location = env.get(key)
        if not location:
            continue
        try:
            entries = "nonempty" if next(Path(location).iterdir(), None) is not None else "empty"
        except FileNotFoundError:
            entries = "missing"
        except OSError:
            entries = "unreadable"
        caches[key] = {"directory": location, "state": entries}
    try:
        version = next((line.partition("=")[2].strip() for line in driver_file.read_text().splitlines()
                        if line.partition("=")[0].strip().lower() == "version"), None)
    except OSError:
        version = None
    return {"worker_host": os.uname().nodename, "driver_version": version,
            "visible_devices": env.get("ASCEND_RT_VISIBLE_DEVICES"), "cache_before_import": caches}


def main(plan_path):
    plan = json.loads(plan_path.read_text())
    if plan["mode"] == "short8":
        target = Path(plan["output_dir"]) / "short8-timing-context.json"
        with target.open("x") as stream:
            json.dump(short8_timing_context(os.environ), stream, indent=2)
    if plan["backend"] != "native" and os.environ.get("GRAPHCAST_OPERATOR_LOCK_FILE"):
        runpy.run_path(str(Path(__file__).with_name("locked_worker.py")))["enable"]()
    model = Path(plan["model"])
    archive = Path(plan["archive"])
    sys.path[:0] = [str(archive), str(model / "src"), str(model / "scripts/training")]
    import torch
    import torch_npu

    if (torch.__version__.split("+")[0] != "2.10.0" or torch_npu.__version__.split("+")[0] != "2.10.0"
            or torch.npu.device_count() != 1 or torch.npu.get_device_name(0) != "Ascend910_9382"):
        raise ValueError("expected the pinned 910C software and a single visible logical chip")
    original = runpy.run_path
    engine = model / "scripts/training/run_official_epoch_training.py"

    def dispatch(path, *args, **kwargs):
        if Path(path).resolve() != engine.resolve() or plan["mode"] == "train":
            return original(path, *args, **kwargs)
        spec = importlib.util.spec_from_file_location("v16_diagnostic_training_engine", engine)
        runner = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = runner
        spec.loader.exec_module(runner)
        resolve = runner.resolve_training_schedule
        def schedule(options):
            parent, src = resolve(options)
            return DiagnosticSchedule(parent, plan["mode"]), src
        runner.resolve_training_schedule = schedule
        if plan["mode"] == "coverage":
            from torch.utils._python_dispatch import TorchDispatchMode

            class CoverageScopes(TorchDispatchMode):
                def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                    with torch.profiler.record_function("GC_OP/" + str(func)):
                        return func(*args, **(kwargs or {}))

            with CoverageScopes():
                raise SystemExit(runner._main())
        raise SystemExit(runner._main())

    runpy.run_path = dispatch
    if plan["backend"] == "native":
        if plan["mode"] != "coverage":
            raise ValueError("native control is restricted to coverage")
        sys.argv = list(plan["command"])
        try:
            dispatch(engine)
        finally:
            runpy.run_path = original
            evidence = dict(flaggems_loaded="flag_gems" in sys.modules,
                            matmul_hf32=bool(torch.npu.matmul.allow_hf32), conv_hf32=bool(torch.npu.conv.allow_hf32))
            (Path(plan["output_dir"]) / "native-control.json").write_text(json.dumps(evidence))
            if evidence["flaggems_loaded"] or not (evidence["matmul_hf32"] and evidence["conv_hf32"]):
                raise ValueError(f"native coverage control differs from requested backend or precision: {evidence}")
        return
    sys.argv = [str(archive / "training_worker_hybrid_mm_r2.py"), "--plan", str(plan_path)]
    try:
        original(sys.argv[0], run_name="__main__")
    finally:
        runpy.run_path = original
        if plan["mode"] == "coverage":
            source = Path(plan["new_source"]).resolve()
            imported = {}
            for module in tuple(sys.modules.values()):
                filename = getattr(module, "__file__", None)
                if not isinstance(filename, str) or not filename.endswith(".py"):
                    continue
                path = Path(filename).resolve()
                if path.is_relative_to(source / "src/flag_gems"):
                    relative = str(path.relative_to(source))
                    if relative not in imported:
                        imported[relative] = hashlib.sha256(path.read_bytes()).hexdigest()
            (Path(plan["output_dir"]) / "imported-flaggems.json").write_text(json.dumps(imported, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
