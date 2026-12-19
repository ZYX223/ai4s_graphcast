"""810E-specific routes inside the shared gradient clipping scope."""

import math
from contextlib import nullcontext

from .training_clip_routing import ClipRouting, eligible, select_route

FP32_MAX = 3.4028234663852886e38


def disjoint(xs):
    intervals = sorted((t.data_ptr(), t.data_ptr() + t.numel() * t.element_size()) for t in xs)
    return all(left[1] <= right[0] for left, right in zip(intervals, intervals[1:], strict=False))


class ClipRoutes(ClipRouting):
    @staticmethod
    def select(name, args, kw, *, device_type):
        if not args or name == "aten.linalg_vector_norm.default":
            return None
        x = args[0]
        other = args[1] if len(args) > 1 else kw.get("other")
        if name == "aten._foreach_mul_.Tensor":
            if (
                isinstance(x, tuple | list)
                and x
                and eligible(other)
                and other.ndim == 0
                and other.numel() == 1
                and all(eligible(t) and t.device == other.device for t in x)
                and disjoint([*x, other])
            ):
                return "foreach_mul"
            return None
        if name == "aten.eq.Scalar":
            if (
                eligible(x)
                and type(other) in (float, int)
                and (abs(other) <= FP32_MAX or (type(other) is float and not math.isfinite(other)))
            ):
                return "eq_scalar"
            return None
        if name == "aten.logical_or.default" and len(args) == 1:
            args = (x, other)
        if name == "aten.clamp.default":
            lo = args[1] if len(args) > 1 else kw.get("min")
            hi = args[2] if len(args) > 2 else kw.get("max")
            if any(
                v is not None and (type(v) not in (int, float) or abs(v) > FP32_MAX)
                for v in (lo, hi)
            ):
                return None
        return select_route(name, args, kw, device_type=device_type)

    def scope(self, name):
        if name == "aten.isinf.default" or not self.annotation:
            return nullcontext()
        return self.annotation("aten::" + name.split(".")[1])

    def apply(self, route, args, kw):
        if route == "isinf":
            # Preserve the separate eq.Scalar event in device traces.
            absolute = self.gems.abs(args[0])
            with self.mode():
                return self.torch.ops.aten.eq.Scalar(absolute, math.inf)
        if route == "foreach_mul":
            scale = args[1] if len(args) > 1 else kw["other"]
            for t in args[0]:
                self.gems.copy_(t, self.gems.mul(t, scale))
                self.torch.autograd.graph.increment_version(t)
            return None
        return super().apply(route, args, kw)

    def record(self):
        return {
            "scope": "gradient clipping only",
            "calls": dict(self.calls),
            "native_fallback": dict(self.fallback_calls),
        }
