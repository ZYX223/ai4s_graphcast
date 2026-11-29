"""Explicit JAX/native profiling boundaries; no generated Python source."""

import ctypes
import sys
import time
from contextlib import contextmanager

from graphcast_bench.assets import write_json


@contextmanager
def capture(output, name, steps, enabled, ranges):
    if not enabled:
        yield
        return
    import jax

    runtime = ctypes.CDLL("libamdhip64.so")
    native_started = trace_started = False
    primary_error = None
    primary_traceback = None
    errors = []
    try:
        jax.profiler.start_trace(str(output / "jax-trace" / name))
        trace_started = True
        if runtime.hipProfilerStart() != 0:
            raise RuntimeError("HIP profiler start failed")
        native_started = True
        with jax.profiler.TraceAnnotation("graphcast-inference-" + name):
            begin_wall, begin_mono = time.time_ns(), time.monotonic_ns()
            try:
                yield
            except BaseException as error:
                # Save before timing/annotation finalizers can replace the error.
                primary_error, primary_traceback = error, error.__traceback__
                raise
            finally:
                try:
                    end_mono, end_wall = time.monotonic_ns(), time.time_ns()
                    ranges.append(
                        dict(
                            label=name,
                            wall_start_ns=begin_wall,
                            wall_end_ns=end_wall,
                            monotonic_start_ns=begin_mono,
                            monotonic_end_ns=end_mono,
                            measured_steps=steps,
                        )
                    )
                except BaseException as error:
                    errors.append(dict(operation="capture-range.record", error=repr(error)))
    except BaseException as error:
        if primary_error is None:
            primary_error, primary_traceback = error, error.__traceback__
        elif error is not primary_error:
            errors.append(dict(operation="trace-annotation.exit", error=repr(error)))
    finally:
        def attempt(operation, action):
            try:
                action()
            except BaseException as error:
                errors.append(dict(operation=operation, error=repr(error)))

        def stop_native():
            if runtime.hipProfilerStop() != 0:
                raise RuntimeError("HIP profiler stop failed")

        # Each cleanup operation gets a chance, even after model/capture failure.
        # Keep timing evidence when a profiler stop fails; never mark that as pass.
        if native_started:
            attempt("hipProfilerStop", stop_native)
        if trace_started:
            attempt("jax.profiler.stop_trace", jax.profiler.stop_trace)
        attempt("capture-ranges.save", lambda: write_json(output / "capture-ranges.json", ranges))
        if errors:
            diagnostic = dict(
                label=name,
                primary_error=repr(primary_error) if primary_error is not None else None,
                cleanup_errors=errors,
            )
            attempt("profile-cleanup.save", lambda: write_json(output / "profile-cleanup.json", diagnostic))
            try:
                print("Inference profile cleanup failed: " + repr(errors), file=sys.stderr)
            except BaseException:
                pass  # A closed stderr must not replace the original failure.
    # Also rethrow if a context manager unexpectedly suppressed the body error.
    if primary_error is not None:
        raise primary_error.with_traceback(primary_traceback)
    if errors:
        raise RuntimeError("Inference profile cleanup failed: " + repr(errors))
