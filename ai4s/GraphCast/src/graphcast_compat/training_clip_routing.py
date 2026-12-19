"""Scoped FP32 gradient clipping with the current device's FlagGems functions."""

import functools
import math
from contextlib import nullcontext


def eligible(x, allow_bool=False, *, device_type="cuda"):
    dtypes = ("torch.float32", "torch.bool") if allow_bool else ("torch.float32",)
    return (
        str(getattr(x, "dtype", None)) in dtypes
        and str(getattr(x, "device", "")).split(":")[0] == device_type
        and str(getattr(x, "layout", None)) == "torch.strided"
        and not getattr(x, "requires_grad", True)
        and x.numel() > 0
        and x.is_contiguous()
    )


def select_route(name, args, kwargs, *, device_type):
    if not args:
        return None

    def get(index, key, default):
        return args[index] if len(args) > index else kwargs.get(key, default)

    dtype = get(2, "dtype", None) if name == "aten._foreach_norm.Scalar" else kwargs.get("dtype")
    if name == "aten._foreach_norm.Scalar":
        xs = args[0]
        if (
            isinstance(xs, list | tuple)
            and xs
            and get(1, "ord", 2) == 2
            and (dtype is None or str(dtype) == "torch.float32")
            and all(eligible(x, device_type=device_type) for x in xs)
            and len({str(x.device) for x in xs}) == 1
        ):
            return "foreach_norm"
        return None
    if not eligible(args[0], device_type=device_type, allow_bool=name == "aten.logical_or.default"):
        return None
    if name == "aten.linalg_vector_norm.default":
        if (
            get(1, "ord", 2) == 2
            and get(2, "dim", None) is None
            and not get(3, "keepdim", False)
            and (dtype is None or str(dtype) == "torch.float32")
        ):
            return "vector_norm"
    elif name in ("aten.isinf.default", "aten.reciprocal.default"):
        return name.split(".")[1]
    elif name == "aten.logical_or.default":
        if (
            len(args) == 2
            and eligible(args[1], allow_bool=True, device_type=device_type)
            and str(args[0].device) == str(args[1].device)
        ):
            return "logical_or"
    elif name == "aten.clamp.default":
        lo, hi = get(1, "min", None), get(2, "max", None)
        if (lo is not None or hi is not None) and all(
            v is None or (isinstance(v, float | int) and math.isfinite(v)) for v in (lo, hi)
        ):
            return "clamp"
    return None


def clamp_preserve_nan(gems, value, minimum, maximum):
    # Frozen backend clamp loses NaNs. Compose existing public operations rather
    # than relaxing correctness or changing the shared/public kernel source.
    clipped = gems.clamp(value, mini=minimum, maxi=maximum)
    return gems.where_self(gems.isnan(value), value, clipped)


class ClipRouting:
    select = staticmethod(select_route)

    def __init__(self, torch, gems, annotation=None, *, device_type="cuda"):
        from torch.utils._python_dispatch import TorchDispatchMode

        self.torch, self.gems, self.annotation = torch, gems, annotation
        self.device_type = device_type
        self.original = None
        self.calls = {}
        self.fallback_calls = {}
        routing = self

        class Mode(TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                kw = kwargs or {}
                name = str(func)
                route = (
                    None
                    if torch.is_grad_enabled()
                    else routing.select(name, args, kw, device_type=device_type)
                )
                if route is None:
                    routing.fallback_calls[name] = routing.fallback_calls.get(name, 0) + 1
                    return func(*args, **kw)
                with routing.scope(name):
                    value = routing.apply(route, args, kw)
                routing.calls[name] = routing.calls.get(name, 0) + 1
                return value

        self.Mode = Mode

    def scope(self, name):
        return self.annotation(name) if self.annotation else nullcontext()

    def apply(self, route, args, kw):
        gems = self.gems
        if route in ("foreach_norm", "vector_norm"):
            # Ascend infers the FP32 input dtype and cannot convert torch.float32 via torch.dtype().
            options = {} if self.device_type == "npu" else {"dtype": self.torch.float32}
            if route == "foreach_norm":
                if self.device_type == "npu":
                    from flag_gems.ops._foreach_reduction import _foreach_norm

                    return _foreach_norm(args[0], ord=2)
                return [
                    gems.vector_norm(x, ord=2, dim=None, keepdim=False, **options) for x in args[0]
                ]
            return gems.vector_norm(args[0], ord=2, dim=None, keepdim=False, **options)
        if route == "clamp":
            lo = args[1] if len(args) > 1 else kw.get("min")
            hi = args[2] if len(args) > 2 else kw.get("max")
            return clamp_preserve_nan(gems, args[0], lo, hi)
        return getattr(gems, route)(*args, **kw)

    def mode(self):
        return self.Mode()

    def install(self):
        if self.original is not None:
            raise RuntimeError("duplicate clip routing installation")
        self.original = self.torch.nn.utils.clip_grad_norm_
        original, routing = self.original, self

        @functools.wraps(original)
        def clipped(*args, **kwargs):
            with routing.mode():
                return original(*args, **kwargs)

        self.wrapper = clipped
        self.torch.nn.utils.clip_grad_norm_ = clipped
        return self

    def close(self):
        if self.original is not None:
            if self.torch.nn.utils.clip_grad_norm_ is not self.wrapper:
                raise RuntimeError("clip function binding changed unexpectedly")
            self.torch.nn.utils.clip_grad_norm_ = self.original
            self.original = None

    def record(self):
        return {
            "kind": "project scoped composition using existing FlagGems public functions",
            "scope": "torch.nn.utils.clip_grad_norm_ only",
            "calls": self.calls,
            "native_fallback_calls": self.fallback_calls,
            "public_kernels_modified": False,
            "shared_environment_modified": False,
        }
