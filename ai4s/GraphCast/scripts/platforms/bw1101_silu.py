"""BW1101 SiLU and RNE fusion for the 16384-row Mesh projection."""

import flag_gems
import torch

from graphcast_compat.recompute_flops import record_linear_recompute


class Paired(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, b, counts):
        out, rx, rw = flag_gems.silu_addmm_rne_forward(x.view(-1, 512), w, b)
        ctx.save_for_backward(x, rx, rw)
        ctx.counts = counts
        counts["xw_forward"] = counts.get("xw_forward", 0) + 1
        return out.view_as(x)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dy):
        x, rx, rw = ctx.saved_tensors
        gradients = flag_gems.silu_addmm_rne_backward(dy, x, rx, rw)
        ctx.counts["xw_backward"] = ctx.counts.get("xw_backward", 0) + 1
        return (*gradients, None)


def fused_mlp(counts):
    def forward(mlp, x):
        x = mlp.linear_0(x)
        layer = mlp.linear_1
        if x.numel() != 16384 * 512 or layer.weight.shape != (512, 512) or not x.is_contiguous():
            return layer(mlp.activation(x))
        record_linear_recompute(x, layer.weight)
        return Paired.apply(x, layer.weight, layer.bias, counts)

    return forward
