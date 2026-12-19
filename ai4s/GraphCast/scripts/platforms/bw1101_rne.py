"""Pair Hygon fused producers with their next projection below ATen autograd."""

from contextlib import nullcontext

import flag_gems
import torch
from torch.utils._python_dispatch import TorchDispatchMode


class CatRneMode(TorchDispatchMode):
    def __init__(self, counts, annotation=None):
        super().__init__()
        self.counts = counts
        self.annotation = annotation or (lambda name: nullcontext())
        self.pending = None

    def count(self, name):
        self.counts[name] = self.counts.get(name, 0) + 1

    def drop(self):
        if self.pending is not None:
            self.pending = None
            self.count("released_unused")

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func is torch.ops.aten.cat.default:
            self.drop()
            xs = args[0]
            dim = args[1] if len(args) > 1 else kwargs.get("dim", 0)
            if not torch.is_inference_mode_enabled() and flag_gems.can_cat_rne(xs, dim):
                with self.annotation("cat"):
                    raw, rounded = flag_gems.cat_rne(xs)
                # Hold the allocation until consumption. Linear may flatten its leading axes.
                self.pending = raw, rounded.view(-1, raw.size(-1)), raw._version
                self.count("cat_fused")
                return raw
        elif func is torch.ops.aten.addmm.default and self.pending is not None:
            raw, rounded, version = self.pending
            self.pending = None
            bias, a, b = args
            alpha, beta = kwargs.get("alpha", 1), kwargs.get("beta", 1)
            if (
                a.device == raw.device
                and a.dtype == raw.dtype
                and a.data_ptr() == raw.data_ptr()
                and a._version == version
                and a.shape == rounded.shape
                and a.stride() == rounded.stride()
                and flag_gems.can_addmm_rne(bias, a, b, alpha=alpha, beta=beta)
            ):
                with self.annotation("addmm"):
                    out = flag_gems.addmm_rne(bias, rounded, b)
                self.count("addmm_paired")
                return out
            self.count("addmm_fallback")
        return func(*args, **kwargs)

    def __exit__(self, *exc):
        self.drop()
        return super().__exit__(*exc)
