"""Runtime-only adaptations for the pinned GenCast DPM solver.

The vendored WeatherNext source remains byte-identical to upstream.  This
module changes only how the existing zero lower bound is presented to JAX
during tracing: as an explicit scalar argument instead of a Python constant.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Iterator


class _HaikuLoopLowerProxy:
    """Delegate Haiku except for the one official DPM ``fori_loop`` call."""

    def __init__(self, haiku_module: Any, loop_lower: Any) -> None:
        self._haiku_module = haiku_module
        self._loop_lower = loop_lower

    def __getattr__(self, name: str) -> Any:
        return getattr(self._haiku_module, name)

    def fori_loop(
        self, lower: int, upper: Any, body_fun: Any, init_val: Any
    ) -> Any:
        if lower != 0:
            raise ValueError(
                "the GenCast DPM runtime-lower adaptation only accepts the "
                f"official Python lower bound 0, got {lower!r}"
            )
        return self._haiku_module.fori_loop(
            self._loop_lower, upper, body_fun=body_fun, init_val=init_val
        )


@contextmanager
def bind_runtime_loop_lower(
    dpm_solver_module: Any, loop_lower: Any
) -> Iterator[None]:
    """Overlay the official DPM sampler's zero lower bound while it is traced.

    ``dpm_solver_module.hk`` is a module-local global, so rebinding that name
    does not mutate the shared Haiku package.  The original binding is always
    restored before this context exits.  GenCast inference traces on one
    thread before executing the compiled program.
    """

    original_haiku = dpm_solver_module.hk
    if isinstance(original_haiku, _HaikuLoopLowerProxy):
        raise RuntimeError("nested GenCast DPM loop-lower adaptation")
    dpm_solver_module.hk = _HaikuLoopLowerProxy(original_haiku, loop_lower)
    try:
        yield
    finally:
        dpm_solver_module.hk = original_haiku
