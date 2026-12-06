"""Scoped project compositions using audited public FlagGems kernels.

The cropped old package lacks public clone/stack/slice_backward implementations.
These adapters preserve their model semantics using copy, cat and fill kernels.
They are project integration, not a claim of upstream operator implementation.
"""

import functools


class ProjectRoutes:
    def __init__(self, torch, gems, annotation=None):
        self.torch, self.gems, self.annotation = torch, gems, annotation
        self.calls = {}
        self.lib = None
        self.original_step = None
        self.sqrt_calls = 0
        routing = self

        def count(name):
            routing.calls[name] = routing.calls.get(name, 0) + 1

        class Clone(torch.autograd.Function):
            @staticmethod
            def forward(ctx, inp, memory_format):
                if inp.layout != torch.strided or inp.is_conj() or inp.is_neg():
                    raise RuntimeError(
                        "project clone requires ordinary strided storage"
                    )
                from flag_gems.runtime.backend._ascend.ops import nonmatrix_v13 as fast

                if fast.can_clone(inp, memory_format):
                    return fast.optimized_clone(inp)
                preserve = memory_format in (None, torch.preserve_format)
                # Native torch_npu 2.10 materializes preserve_format clones contiguous.
                # Match that measured platform behavior, including transposes.
                if preserve or memory_format == torch.contiguous_format:
                    out = torch.empty(inp.shape, dtype=inp.dtype, device=inp.device)
                else:
                    out = torch.empty_like(inp, memory_format=memory_format)
                if out.numel():
                    gems.copy_(out, inp)
                return out

            @staticmethod
            def backward(ctx, gradient):
                return gradient, None

        class Stack(torch.autograd.Function):
            @staticmethod
            def forward(ctx, dim, *tensors):
                if not tensors:
                    raise RuntimeError("stack expects a nonempty tensor list")
                rank = tensors[0].ndim + 1
                dim = dim + rank if dim < 0 else dim
                if not 0 <= dim < rank or any(
                    x.shape != tensors[0].shape for x in tensors
                ):
                    raise RuntimeError("invalid stack dimension or shapes")
                ctx.dim = dim
                if 2 <= len(tensors) <= 4:
                    return gems.cat([x.unsqueeze(dim) for x in tensors], dim=dim)
                # The old cat specializes each input offset and compiles hundreds
                # of kernels for scalar lists. Use one public copy specialization.
                dtype = tensors[0].dtype
                for x in tensors[1:]:
                    dtype = torch.promote_types(dtype, x.dtype)
                shape = list(tensors[0].shape)
                shape.insert(dim, len(tensors))
                out = torch.empty(shape, dtype=dtype, device=tensors[0].device)
                for i, x in enumerate(tensors):
                    if x.numel():
                        gems.copy_(out.select(dim, i), x)
                return out

            @staticmethod
            def backward(ctx, gradient):
                return (None, *gradient.unbind(ctx.dim))

        def clone(inp, *, memory_format=None):
            out = Clone.apply(inp, memory_format)
            count("clone")
            return out

        def stack(tensors, dim=0):
            out = Stack.apply(dim, *tensors)
            count("stack")
            return out

        def slice_backward(grad, input_sizes, dim, start, end, step):
            if step <= 0:
                raise RuntimeError("slice step must be positive")
            from flag_gems.runtime.backend._ascend.ops import nonmatrix_v13 as fast

            if fast.can_prefix_slice(grad, input_sizes, dim, start, end, step):
                count("slice_backward")
                return fast.optimized_prefix_slice(grad, input_sizes)
            out = torch.empty(input_sizes, dtype=grad.dtype, device=grad.device)
            if out.numel():
                gems.fill_scalar_(out, 0)
            slices = [slice(None)] * len(input_sizes)
            slices[dim] = slice(start, end, step)
            if grad.numel():
                gems.copy_(out[tuple(slices)], grad)
            count("slice_backward")
            return out

        self.implementations = dict(
            clone=clone, stack=stack, slice_backward=slice_backward
        )

    def install(self):
        if self.lib is not None:
            raise RuntimeError("duplicate project registration")
        torch, gems, routing = self.torch, self.gems, self
        from torch.utils._python_dispatch import TorchDispatchMode
        from coverage_extension_npu import eligible

        class SqrtMode(TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                kw = kwargs or {}
                xs = args[0] if args else None
                if (
                    str(func) == "aten._foreach_sqrt.default"
                    and not kw
                    and isinstance(xs, (list, tuple))
                    and xs
                    and all(eligible(x, torch.is_grad_enabled()) for x in xs)
                ):
                    result = tuple(gems.sqrt(x) for x in xs)
                    routing.sqrt_calls += 1
                    return result
                return func(*args, **kw)

        self.lib = torch.library.Library("aten", "IMPL", "PrivateUse1")
        for name, implementation in self.implementations.items():
            self.lib.impl(name, implementation)
        self.original_step = torch.optim.AdamW.step
        original = self.original_step

        @functools.wraps(original)
        def step(*args, **kwargs):
            with SqrtMode():
                return original(*args, **kwargs)

        self.step_wrapper = step
        torch.optim.AdamW.step = step
        return self

    def close(self):
        if self.original_step is not None:
            current = self.torch.optim.AdamW.step
            if current is not self.step_wrapper:
                # Optimizer construction wraps a previously unhooked class step.
                # Accept only PyTorch's exact standard hook around our function.
                import inspect
                from pathlib import Path

                expected_file = Path(
                    inspect.getsourcefile(self.torch.optim.Optimizer.profile_hook_step)
                ).resolve()
                if (
                    getattr(current, "__wrapped__", None) is not self.step_wrapper
                    or Path(current.__code__.co_filename).resolve() != expected_file
                ):
                    raise RuntimeError("optimizer step binding changed")
            self.torch.optim.AdamW.step = self.original_step
            self.original_step = None
        if self.lib is not None:
            self.lib._destroy()
            self.lib = None

    def record(self):
        return dict(
            kind="private process project composition with V13 guarded layout kernels",
            calls=self.calls,
            optimizer_foreach_sqrt_calls=self.sqrt_calls,
            primitives=["copy_", "cat", "fill_scalar_", "sqrt"],
            model_source_modified=False,
            shared_package_modified=False,
            coverage_acceptance=False,
        )
