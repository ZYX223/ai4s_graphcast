"""Experiment-only Ascend routing for five measured default ATen signatures."""

from collections import Counter
from functools import wraps
from threading import local

import torch

ADDMM_CASES = frozenset({(327660, 1536, 512), (131072, 1536, 512), (131072, 512, 512)})
MM_CASES = frozenset({(327660, 512, 1536), (131072, 512, 1536)})
OPS = {"mm": torch.ops.aten.mm, "addmm": torch.ops.aten.addmm}


def confirmed_native_keys():
    assert all(
        torch._C._dispatch_has_kernel_for_dispatch_key(f"aten::{name}.{overload}", "PrivateUse1")
        for name in OPS
        for overload in ("out",)
    )
    dumped = {name: torch._C._dispatch_dump(f"aten::{name}.out") for name in OPS}
    for schema in dumped.values():
        assert sum(line.startswith("PrivateUse1: ") for line in schema.splitlines()) == 1
        assert "PrivateUse1 (inactive)" not in schema, schema
    return dumped


def native_callables(method):
    if method == "native-functional":
        capture = getattr(torch.library, "get_kernel", None)
        if capture is None:
            raise RuntimeError("torch.library.get_kernel is unavailable")
        kernels = {name: capture(f"aten::{name}", "PrivateUse1") for name in OPS}
        if not all(callable(getattr(kernel, "call_boxed", None)) for kernel in kernels.values()):
            raise RuntimeError("native functional kernels do not support boxed calls")
        keyset = torch._C.DispatchKeySet(torch._C.DispatchKey.PrivateUse1)

        def boxed(kernel):
            def call(*args, **kwargs):
                return kernel.call_boxed(keyset, *args, **kwargs)

            return call

        return {name: boxed(kernel) for name, kernel in kernels.items()}
    if method != "native-out":
        raise ValueError(method)

    def mm(a, b):
        out = torch.empty((a.shape[0], b.shape[1]), dtype=a.dtype, device=a.device)
        with torch._C._AutoDispatchBelowAutograd():
            return OPS["mm"].out(a, b, out=out)

    def addmm(bias, a, b, *, beta=1, alpha=1):
        out = torch.empty((a.shape[0], b.shape[1]), dtype=a.dtype, device=a.device)
        with torch._C._AutoDispatchBelowAutograd():
            return OPS["addmm"].out(bias, a, b, beta=beta, alpha=alpha, out=out)

    return {"mm": mm, "addmm": addmm}


def plain_fp32(tensor, device):
    return (
        tensor.device == device
        and tensor.dtype == torch.float32
        and tensor.layout == torch.strided
        and tensor.storage_offset() == 0
        and not tensor.is_conj()
        and not tensor.is_neg()
    )


def eligible(a, b, bias=None, *, beta=1, alpha=1):
    if a.ndim != 2 or b.ndim != 2 or a.device.type != "npu":
        return None
    m, k = a.shape
    k2, n = b.shape
    case = (m, k, n)
    if k != k2 or case not in (MM_CASES if bias is None else ADDMM_CASES):
        return None
    if (
        a.stride() != (k, 1)
        or b.stride() != ((n, 1) if bias is None else (1, k))
        or not plain_fp32(a, a.device)
        or not plain_fp32(b, a.device)
    ):
        return None
    if bias is not None and (
        alpha != 1
        or beta != 1
        or bias.shape != (n,)
        or bias.stride() != (1,)
        or not plain_fp32(bias, a.device)
    ):
        return None
    return case


class HybridMatrixRouting:
    def __init__(self, flag_gems, method):
        self.gems = flag_gems
        self.method = method
        self.counts = Counter()
        self.hits = Counter()
        self._native = native_callables(method)
        self._active = local()
        self._out_before = confirmed_native_keys()
        self._previous = None
        mm, addmm = flag_gems.mm, flag_gems.addmm

        @wraps(mm)
        def route_mm(a, b):
            case = eligible(a, b)
            return self._route("mm", case, mm, a, b)

        @wraps(addmm)
        def route_addmm(bias, a, b, *, beta=1, alpha=1):
            case = eligible(a, b, bias, beta=beta, alpha=alpha)
            return self._route("addmm", case, addmm, bias, a, b, beta=beta, alpha=alpha)

        self._routes = {"mm": route_mm, "addmm": route_addmm}

    def _route(self, name, case, original, *args, **kwargs):
        if getattr(self._active, "redispatch", False):
            raise RuntimeError(f"native {self.method} re-entered FlagGems {name}")
        if case is None:
            self.counts[f"{name}_flaggems"] += 1
            return original(*args, **kwargs)
        self._active.redispatch = True
        try:
            result = self._native[name](*args, **kwargs)
        finally:
            self._active.redispatch = False
        self.counts[f"{name}_native"] += 1
        self.hits[f"{name}:" + "x".join(map(str, case))] += 1
        return result

    def install(self):
        assert self._previous is None
        assert getattr(self.gems, "current_work_registrar", None) is None
        full = self.gems._FULL_CONFIG
        by_func = self.gems.FULL_CONFIG_BY_FUNC
        self._previous = full, by_func

        def replace(item):
            if item[0] in self._routes:
                return item[0], self._routes[item[0]], *item[2:]
            return item

        for name in OPS:
            assert sum(item[0] == name for item in full) == 1
            assert sum(item[0] == name for item in by_func[name]) == 1
        self.gems._FULL_CONFIG = tuple(map(replace, full))
        self.gems.FULL_CONFIG_BY_FUNC = {k: list(map(replace, v)) for k, v in by_func.items()}
        return self

    def record(self):
        assert confirmed_native_keys() == self._out_before
        return {
            "method": self.method,
            "route_counts": dict(self.counts),
            "native_cases": dict(self.hits),
            "native_out_dispatch": self._out_before,
        }

    def close(self):
        self.gems._FULL_CONFIG, self.gems.FULL_CONFIG_BY_FUNC = self._previous
        self._previous = None
