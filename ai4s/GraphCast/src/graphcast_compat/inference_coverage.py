"""Opt-in inference trace collection. Never changes operator registration.

Source-attested JIT launch ranges are evidence for FlagGems kernels, not for
native kernels called by a FlagGems wrapper. Missing launch ranges stay unknown.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import os
import shutil
import sys
import threading
from contextlib import ExitStack
from pathlib import Path

import torch

from .operator_profile import device_profiler

WINDOW = "graphcast.coverage.measured_rollout"
MARKER = "graphcast.coverage.flaggems_jit:"


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class JITLaunchObserver:
    """Observe real Triton JITFunction.run calls without patching kernel code.

    Only the current inference thread is instrumented. Other threads and runtime
    implementations that don't expose this Python hook remain unattributed.
    A conflicting profiler is refused rather than replaced silently.
    """

    def __init__(self):
        self.evidence = {}
        self._ranges = {}
        self._hashes = {}
        self._roots = ()

    def __enter__(self):
        if sys.getprofile() is not None:
            raise RuntimeError("Coverage JIT observer cannot replace an existing Python profiler")
        gems = sys.modules.get("flag_gems")
        self._roots = tuple(Path(path).resolve() for path in getattr(gems, "__path__", ()))
        self.thread_id = threading.get_ident()
        sys.setprofile(self._observe)
        return self

    def _pointwise_origins(self, frame, function, source):
        """Prove generated overload ownership, including manual instantiate()."""
        caller = Path(frame.f_code.co_filename).resolve()
        if not any(caller.is_relative_to(root) for root in self._roots):
            return []
        values = tuple(frame.f_locals.values())
        overloads = [
            value
            for value in values
            if inspect.isfunction(value) and Path(value.__code__.co_filename).resolve() == source
        ]
        if not overloads:
            return []
        for owner in values:
            cls = type(owner)
            if cls.__name__ != "PointwiseDynamicFunction" or not cls.__module__.startswith(
                "flag_gems."
            ):
                continue
            scalar_jit = getattr(owner, "_scalar_fn", None)
            scalar = getattr(scalar_jit, "fn", None)
            registered = getattr(owner, "overloads", None)
            if not inspect.isfunction(scalar) or not isinstance(registered, dict):
                continue
            try:
                generator_file = inspect.getsourcefile(cls)
            except (TypeError, OSError):
                continue
            if generator_file is None:
                continue
            generator = Path(generator_file).resolve()
            scalar_path = Path(scalar.__code__.co_filename).resolve()
            if not all(
                any(path.is_relative_to(root) for root in self._roots)
                for path in (scalar_path, generator)
            ):
                continue
            for overload in overloads:
                if not any(overload is entry for entry in registered.values()):
                    continue
                if overload.__globals__.get(scalar.__name__) is not scalar_jit:
                    continue
                candidate = overload.__globals__.get(function.__name__)
                for _ in range(10):
                    if candidate is function:
                        return [scalar_path, generator, caller]
                    candidate = getattr(candidate, "fn", None)
                    if candidate is None:
                        break
        return []

    def _origin(self, frame):
        obj = frame.f_locals.get("self")
        cls = type(obj)
        cached = cls.__name__ == "LibEntry" and cls.__module__.startswith("flag_gems.")
        # LibEntry may replay CompiledKernel directly after warmup, without
        # JITFunction.run. Bind it to its actual JIT function, not a host op.
        if cached:
            jit = getattr(obj, "jit_function", None)
            function = getattr(jit, "fn", None)
        elif "triton" in cls.__module__ and "JITFunction" in cls.__name__:
            function = getattr(obj, "fn", None)
        else:
            return None
        if not inspect.isfunction(function):
            return None
        source = Path(function.__code__.co_filename).resolve()
        origins = []
        if not any(source.is_relative_to(root) for root in self._roots):
            # Generated kernels require object-identity proof back to FlagGems.
            parent = getattr(frame, "f_back", None)
            active_codes = []
            while parent is not None:
                active_codes.append(parent.f_code)
                owner = parent.f_locals.get("self")
                owner_cls = type(owner)
                generator = Path(parent.f_code.co_filename).resolve()
                overload = parent.f_locals.get("overload")
                if overload is None and owner is not None:
                    registered = getattr(owner, "overloads", None)
                    if isinstance(registered, dict):
                        active = [
                            entry
                            for entry in registered.values()
                            if inspect.isfunction(entry)
                            and any(entry.__code__ is code for code in active_codes)
                        ]
                        if len(active) == 1:
                            overload = active[0]
                origins = self._pointwise_origins(parent, function, source)
                if origins:
                    break
                # Rank-specialized index/index_add use a generated overload.
                # Require object identity of the executing JIT function in its
                # globals, not merely a generated-looking file/kernel name.
                # Vendor loaders may import as _metax.ops.index; use the
                # attested source path, not the loader's module alias.
                if (
                    owner is not None
                    and owner_cls.__name__ != "PointwiseDynamicFunction"
                    and any(generator.is_relative_to(root) for root in self._roots)
                    and inspect.isfunction(overload)
                    and Path(overload.__code__.co_filename).resolve() == source
                ):
                    candidate = overload.__globals__.get(function.__name__)
                    for _ in range(10):
                        if candidate is function:
                            origins = [generator]
                            break
                        candidate = getattr(candidate, "fn", None)
                        if candidate is None:
                            break
                    if origins:
                        break
                parent = parent.f_back
            if not origins:
                return None
        if cached:
            launcher = Path(frame.f_code.co_filename).resolve()
            if not any(launcher.is_relative_to(root) for root in self._roots):
                return None
            origins.append(launcher)
        if source not in self._hashes:
            self._hashes[source] = file_sha256(source)
        for origin in origins:
            if origin not in self._hashes:
                self._hashes[origin] = file_sha256(origin)
        record = {
            "provider": "flaggems",
            "source_path": str(source),
            "source_sha256": self._hashes[source],
            "function": function.__qualname__,
            "module": function.__module__,
            "line": function.__code__.co_firstlineno,
            "kernel_function": function.__name__,
            "origin_files": {str(p): self._hashes[p] for p in origins},
            "evidence_kind": (
                "source_attested_cached_jit_launch" if cached else "source_attested_jit_launch"
            ),
        }
        identity = hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest()
        self.evidence[identity] = record
        return identity

    def _observe(self, frame, event, arg):
        if event == "return":
            scope = self._ranges.pop(id(frame), None)
            if scope is not None:
                scope.__exit__(None, None, None)
        elif event == "call" and frame.f_code.co_name == "run":
            identity = self._origin(frame)
            if identity is not None:
                scope = torch.profiler.record_function(MARKER + identity)
                scope.__enter__()
                self._ranges[id(frame)] = scope

    def __exit__(self, *exc):
        sys.setprofile(None)
        for scope in reversed(list(self._ranges.values())):
            scope.__exit__(*exc)
        self._ranges.clear()
        return False


class InferenceCoverage:
    """Capture only after warmup and before physical conversion / serialization."""

    def __init__(self, directory, *, device_type, contract, mode, runtime, record_shapes=False):
        if mode not in {"native", "flagos"}:
            raise ValueError("Coverage mode must be native or flagos")
        if int(os.environ.get("WORLD_SIZE", "1")) != 1 or int(os.environ.get("RANK", "0")) != 0:
            raise ValueError("This inference collector supports one process/rank only")
        if device := os.environ.get("GRAPHCAST_COVERAGE_DEVICE"):
            contract = dict(contract, device_identity=json.loads(device))
        if mode == "flagos" and (native := os.environ.get("GRAPHCAST_REUSE_NATIVE")):
            from .operator_coverage import matches_native, verified_manifest

            if not matches_native(verified_manifest(native), device_type, contract):
                raise ValueError(
                    "Native inference device, inputs, runtime, source or rollout differ"
                )
        self.directory = Path(directory).resolve()
        self.directory.mkdir(parents=True, exist_ok=False)
        self.trace = self.directory / "trace.json"
        self.device_type = device_type
        self.contract = contract
        self.mode = mode
        self.runtime = runtime
        self.record_shapes = record_shapes
        self.observer = JITLaunchObserver()
        self.finished = False

    def __enter__(self):
        if self.mode == "native" and any(name in sys.modules for name in ("flag_gems", "flagcx")):
            raise RuntimeError("Native coverage requires a clean process without FlagGems/FlagCX")
        with ExitStack() as stack:
            if self.device_type == "npu":
                # torch_npu exports under the worker's cwd. Each side owns a fresh trace directory.
                stack.callback(os.chdir, Path.cwd())
                os.chdir(self.directory)
            profiler = device_profiler(self.device_type, record_shapes=self.record_shapes)
            profiler.start()
            stack.callback(profiler.export_chrome_trace, str(self.trace))
            stack.callback(profiler.stop)
            stack.enter_context(torch.profiler.record_function(WINDOW))
            stack.enter_context(self.observer)
            self.stack = stack.pop_all()
        return self

    def __exit__(self, *exc):
        self.stack.__exit__(*exc)
        self.finished = exc[0] is None
        return False

    def finalize(self, *, passed):
        """A manifest binds the raw trace, exact workload and runtime evidence."""
        if not self.trace.is_file():
            raise RuntimeError("Coverage profiler did not export its device trace")
        for path, digest in self.observer._hashes.items():
            if file_sha256(path) != digest:
                raise RuntimeError(f"FlagGems JIT source changed during capture: {path}")
        record = {
            "schema": "graphcast.inference_coverage_capture.v1",
            "mode": self.mode,
            "execution": "eager",
            "rank": 0,
            "contract": self.contract,
            "runtime": self.runtime,
            "device_type": self.device_type,
            "record_shapes": self.record_shapes,
            "trace_file": self.trace.name,
            "trace_sha256": file_sha256(self.trace),
            "window": WINDOW,
            "collection_finished": self.finished,
            "model_finite": bool(passed),
            "performance_eligible": False,
            "execution_contract": "eager_tensor_resident_rollout",
            "jit_launch_evidence": self.observer.evidence,
            "observer_scope": "current_python_thread; unobserved launches are unknown",
        }
        if self.device_type == "npu" and self.mode == "flagos":
            from .ascend_profile import ensure_msprof_database

            exports = list(
                (self.directory / "export_only_prof_dir").glob(f"*_{os.getpid()}_*_ascend_pt")
            )
            if len(exports) == 1:
                source = ensure_msprof_database(
                    exports[0], export_log=self.directory / "msprof.log"
                )
                db = shutil.copyfile(source, self.directory / "msprof.db")
                record["msprof_sha256"] = file_sha256(db)
        manifest = self.directory / "capture.json"
        with manifest.open("x") as stream:
            json.dump(record, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
        return {
            "manifest": str(manifest),
            "sha256": file_sha256(manifest),
            "performance_eligible": False,
        }
