"""Short-lived FP32 activation and gradient handoffs for TF32 training."""

import threading
import weakref
from importlib import import_module

import flag_gems
import torch
from flag_gems.utils.matmul_precision import float32_dot_precision

# Bind the backend already selected by FlagGems, including its tuned kernels.
_package = flag_gems.addmm.__module__.rsplit(".", 1)[0]
_addmm = import_module(f"{_package}.addmm")
_mm = import_module(f"{_package}.mm")
_ppu = flag_gems.vendor_name == "thead"
_round = _mm.round_matrix_rne if _ppu else _addmm._round_matrix_rne
_pending = threading.local()
_CAT_ROWS = (16384, 131072)
_SILU_ROWS = (16384, 40962, 131072, 327660)
_DY_ROWS = _SILU_ROWS if _ppu else (16384, 40962)
# The node projection retains only W. Its input Cat is outside the replay region.
_WEIGHT_ONLY = (16384, 1024)
_PROJECTIONS = {(m, 512) for m in _SILU_ROWS} | {_WEIGHT_ONLY, (131072, 1536)}


def _tf32(x):
    return (
        x.device.type == "cuda"
        and x.dtype == torch.float32
        and not x.is_neg()
        and not torch.is_inference_mode_enabled()
        and float32_dot_precision(x.dtype, x.dtype, x.device.type) == "tf32"
    )


def _expire(ref):
    item = getattr(_pending, "item", None)
    if item and item[0] is ref:
        _pending.item = None


def _offer(raw, rounded):
    _pending.item = (
        weakref.ref(raw, _expire),
        raw._version,
        torch.cuda.current_stream(raw.device),
        rounded,
    )
    return raw


def _take(x):
    item = getattr(_pending, "item", None)
    if item is None:
        return None
    _pending.item = None
    ref, version, stream, rounded = item
    raw = ref()
    if (
        raw is not None
        and x.shape == rounded.shape
        and x.is_contiguous()
        and x.device == raw.device
        and x.data_ptr() == raw.data_ptr()
        and x._version == raw._version == version
        and _tf32(x)
        and torch.cuda.current_stream(x.device) == stream
    ):
        return rounded
    return None


def cat(tensors, dim=0):
    if len(tensors) not in (2, 3) or dim not in (-1, 2):
        return flag_gems.cat(tensors, dim)
    x = tensors[0]
    if (
        x.ndim == 3
        and x.size(0) == 1
        and x.size(1) in _CAT_ROWS
        and x.size(2) == 512
        and _tf32(x)
        and all(
            t.shape == x.shape
            and t.device == x.device
            and t.dtype == x.dtype
            and t.stride(-1) == 1
            and not t.is_neg()
            for t in tensors
        )
    ):
        raw, rounded = flag_gems.cat_rne_pair([t[0] for t in tensors])
        return _offer(raw.unsqueeze(0), rounded)
    return flag_gems.cat(tensors, dim)


def silu(self):
    if (
        self.ndim == 3
        and self.size(0) == 1
        and self.size(1) in _SILU_ROWS
        and self.size(2) == 512
        and self.is_contiguous()
        and _tf32(self)
    ):
        raw, rounded = flag_gems.silu_rne_pair(self)
        return _offer(raw, rounded.view(-1, 512))
    return flag_gems.silu(self)


def addmm(bias, mat1, mat2, *, beta=1, alpha=1):
    rx = _take(mat1)
    if (
        rx is not None
        and mat2.dtype == bias.dtype == torch.float32
        and mat2.shape == (mat1.size(1), 512)
        and mat2.T.is_contiguous()
        and bias.shape == (512,)
        and bias.is_contiguous()
        and alpha == beta == 1
    ):
        if not _ppu:
            return _addmm._addmm_impl(bias, mat1, mat2, None, beta, alpha, a_rne=rx)
        if tuple(mat1.shape) in _PROJECTIONS:
            return _addmm.addmm_rne(bias, rx, mat2, b_rne=False)
    return flag_gems.addmm(bias, mat1, mat2, beta=beta, alpha=alpha)


def _rounded_dy(node, dy):
    # The two products can arrive in either order, with dY or dY.T.
    meta = node.metadata
    key = (
        torch._C._current_graph_task_id(),
        dy.data_ptr(),
        dy._version,
        dy.shape,
        torch.cuda.current_stream(dy.device),
    )
    previous = meta.pop("graphcast_rne_dy", None)
    if previous is not None and previous[0] == key:
        return previous[1]
    rounded = _round(dy)
    meta["graphcast_rne_dy"] = (key, rounded)
    node.register_hook(lambda *_: _clear_dy(meta))
    return rounded


def _clear_dy(meta):
    meta.pop("graphcast_rne_dy", None)


def mm(a, b):
    if (
        a.ndim != 2
        or b.ndim != 2
        or 512 not in a.shape
        or b.dtype != torch.float32
        or not b.is_contiguous()
        or a.size(1) != b.size(0)
        or not _tf32(a)
    ):
        return flag_gems.mm(a, b)
    transposed = a.size(0) == 512
    dy = a.T if transposed else a
    shape = (dy.size(0), b.size(1))
    if not dy.is_contiguous():
        return flag_gems.mm(a, b)
    # Only these four weight gradients use native MM, on the original FP32 inputs.
    if (
        not _ppu
        and transposed
        and dy.size(0) in (131072, 327660)
        and b.size(1) in (512, 1536)
        and a.device == b.device
    ):
        out = a.new_empty((512, b.size(1)))
        return torch.ops.aten.mm.out(a, b, out=out)
    if dy.size(0) in _DY_ROWS and (shape in _PROJECTIONS if _ppu else b.size(1) == 512):
        node = torch._C._current_autograd_node()
        if node is not None and node.name() == "AddmmBackward0":
            rg = _rounded_dy(node, dy)
            ra = rg.T if transposed else rg
            if _ppu:
                return _mm.mm_rne(ra, b, b_rne=False)
            return _mm._mm_impl(a, b, a_rne=ra)
    return flag_gems.mm(a, b)


class _Projection(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, rx):
        rw = _round(weight)
        y = _addmm.addmm_rne(bias, rx, rw.T, b_rne=True)
        ctx.save_x = tuple(rx.shape) != _WEIGHT_ONLY
        ctx.save_for_backward(rx if ctx.save_x else x[0], weight, rw)
        ctx.input_ref, ctx.version = weakref.ref(x), x._version
        return y.unsqueeze(0)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad):
        x, _, rw = ctx.saved_tensors
        raw = ctx.input_ref()
        if raw is not None and raw._version != ctx.version:
            raise RuntimeError("projection input was modified after forward")
        dy = grad.contiguous().view(-1, 512)
        rg = _round(dy)
        dx = _mm.mm_rne(rg, rw, b_rne=True)
        dw = _mm.mm_rne(rg.T, x, b_rne=ctx.save_x)
        return dx.unsqueeze(0), dw, dy.sum(0), None


def project(x, weight, bias):
    if not (
        x.ndim == 3
        and x.size(0) == 1
        and tuple(x.shape[1:]) in _PROJECTIONS
        and weight.shape == (512, x.size(-1))
        and bias is not None
        and bias.shape == (512,)
        and all(
            t.is_contiguous() and t.requires_grad and t.dtype == torch.float32
            for t in (x, weight, bias)
        )
        and _tf32(x)
    ):
        return None
    rx = _take(x[0])
    if rx is None:
        if tuple(x.shape[1:]) != _WEIGHT_ONLY:
            return None
        rx = _round(x[0])
    return _Projection.apply(x, weight, bias, rx)


def registrar(config, *, full_config_by_func, **options):
    bindings = full_config_by_func.copy()
    for fn in (cat, silu, addmm, mm):
        name = fn.__name__
        bindings[name] = [(op, fn, *extra) for op, _, *extra in bindings[name]]
    registration = flag_gems.registrar(config, full_config_by_func=bindings, **options)
    if _ppu:
        from . import precision

        precision.projection = project
    return registration
