"""FP32-only precision-aware Linear layers for GraphCast training."""

from __future__ import annotations

import sys
import weakref

import torch
from torch import nn
from torch.nn import functional as F

from .recompute_flops import record_linear_recompute

projection = None


class _EdgeLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inputs, weight, bias, ops):
        x = inputs.view(-1, 1536)
        rx, rwt = ops.edge_inputs(x, weight.T)
        y = ops.route_addmm(bias, rx, rwt, 1, 1)
        # Only save one activation. Keep the parameter for its version counter.
        ctx.save_for_backward(rx, weight, rwt.T)
        ctx.ops = ops
        ctx.input_ref, ctx.version = weakref.ref(inputs), inputs._version
        return y.unsqueeze(0)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad):
        rx, _, rw = ctx.saved_tensors
        raw = ctx.input_ref()
        if raw is not None and raw._version != ctx.version:
            raise RuntimeError("edge input was modified after forward")
        ops = ctx.ops
        dy = grad.contiguous().view(-1, 512)
        rg = ops.round_one(dy)
        dx = ops.route_mm(rg, rw)
        dw = ops.route_mm(rg.T, rx)
        return dx.unsqueeze(0), dw, dy.sum(dim=0), None


def edge_linear(inputs, weight, bias):
    if projection is not None and torch.is_grad_enabled():
        y = projection(inputs, weight, bias)
        if y is not None:
            return y
    if (
        inputs.device.type == "musa"
        and torch.is_grad_enabled()
        and inputs.shape in ((1, 131072, 1536), (1, 327660, 1536))
        and inputs.is_contiguous()
        and weight.shape == (512, 1536)
        and weight.is_contiguous()
        and bias is not None
        and bias.shape == (512,)
        and bias.is_contiguous()
        and inputs.requires_grad
        and weight.requires_grad
        and inputs.grad_fn is not None
        and inputs.grad_fn.name() == "CatBackward0"
    ):
        ops = sys.modules.get(f"{__package__}.s5000_gemm")
        if ops is not None and ops.can_reuse(inputs, weight, bias):
            return _EdgeLinear.apply(inputs, weight, bias, ops)
    return F.linear(inputs, weight, bias)


class PrecisionLinear(nn.Linear):
    """Linear with recomputation accounting and compatible state keys."""

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        record_linear_recompute(inputs, self.weight)
        return edge_linear(inputs, self.weight, self.bias)


def configure_model_precision(
    model: nn.Module,
    precision: str,
    *,
    fp8_backend: str = "native",
) -> int:
    """Validate the approved FP32 policy and count managed linears.

    The fp8_backend keyword remains accepted for source runner call
    compatibility; it has no effect because this integration intentionally
    exposes no mixed- or low-precision training modes.
    """

    del fp8_backend
    if precision != "fp32":
        raise ValueError(f"unsupported training precision: {precision!r}; only 'fp32' is approved")
    return sum(isinstance(module, PrecisionLinear) for module in model.modules())
