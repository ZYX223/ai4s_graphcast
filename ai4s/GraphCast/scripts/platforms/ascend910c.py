"""910C training defaults, graph fusion and matrix registration."""

import os

from .common import ScopedRoutingAdapter


def training_defaults(args, values, env):
    env["ASCEND_LAUNCH_BLOCKING"] = os.environ.get("GRAPHCAST_ASCEND_LAUNCH_BLOCKING", "1")
    if env["ASCEND_LAUNCH_BLOCKING"] not in ("0", "1"):
        raise ValueError("GRAPHCAST_ASCEND_LAUNCH_BLOCKING must be 0 or 1")
    values.update(
        edge_chunk_size=8192,
        grid_node_chunk_size=4096,
        mesh_edge_chunk_size=8192,
        loss_grid_chunk_size=65536,
        single_step_rollout_checkpoint="enabled",
        rollout_checkpoint_implementation="reentrant",
        mesh_split_step=16,
        mesh_checkpoint_granularity="stage",
        grid2mesh_stage_device="output",
        grid2mesh_node_stage_device="output",
        mesh2grid_node_stage_device="mesh_second",
        mesh2grid_decoder_stage_device="mesh_second",
        mesh2grid_stage_checkpoint="enabled",
    )
    if args.mp == 4 and args.dp == 1:
        # Limit mesh replay to one message step instead of keeping all
        # sixteen steps' chunk activations live on mesh_first.
        values.update(
            edge_chunk_size=131072,
            grid_node_chunk_size=65536,
            mesh_edge_chunk_size=32768,
            mesh_checkpoint_granularity="step",
        )


def rollout_registrar(config, *, full_config_by_func, **options):
    """Select the grouped AddMM schedule only in the rollout registry."""
    from flag_gems import registrar
    from flag_gems.runtime.backend._ascend.ops.addmm import addmm_grouped

    bindings = full_config_by_func.copy()
    bindings["addmm"] = [("addmm", addmm_grouped)]
    return registrar(config, full_config_by_func=bindings, **options)


def grid_cases(policy):
    # Factorized Mesh projections no longer use the concatenated 1536-wide routes.
    return {case for case in policy["native_cases"] if "131072" in case}


def configure_matrix(args, plan, policy, output):
    plan["training_profile"]["native_cases"] = sorted(grid_cases(policy))


def matrix_factories(policy, torch, gems, stack, annotation):
    return {
        "project": lambda: project_routes(stack, torch, gems),
        "hybrid_mm": lambda: hybrid_matrix(policy, gems),
    }


def project_routes(stack, torch, gems):
    from functools import wraps
    from unittest.mock import patch

    from flag_gems.ops._foreach_unary import _foreach_sqrt
    from flag_gems.runtime.backend._ascend.ops.index_add import index_add_grouped_
    from torch.utils._python_dispatch import TorchDispatchMode

    from graphcast_compat import training_backend
    from graphcast_compat.training_clip_routing import eligible

    stack.enter_context(patch.object(training_backend, "_grouped_index_add", index_add_grouped_))
    calls = {}

    def counted(name, op):
        def call(*args, **kwargs):
            result = op(*args, **kwargs)
            calls[name] = calls.get(name, 0) + 1
            return result

        return call

    def clone(inp, *, memory_format=None):
        # torch_npu materializes preserve_format clones as contiguous.
        if memory_format in (None, torch.preserve_format):
            memory_format = torch.contiguous_format
        return gems.clone(inp, memory_format=memory_format)

    def stack_tensors(tensors, dim=0):
        if not tensors or any(x.shape != tensors[0].shape for x in tensors):
            raise RuntimeError("stack requires nonempty inputs with identical shapes")
        first = tensors[0]
        if not -first.ndim - 1 <= dim <= first.ndim:
            raise IndexError("stack dimension out of range")
        if 2 <= len(tensors) <= 4:
            return gems.cat([x.unsqueeze(dim) for x in tensors], dim=dim)
        if first.ndim and all(x.dtype == first.dtype for x in tensors):
            return gems.stack(tensors, dim=dim)
        # Scalar norm lists reuse one copy specialization. Ascend stack takes
        # the first dtype, so mixed lists also need explicit promotion.
        dtype = first.dtype
        for x in tensors[1:]:
            dtype = torch.promote_types(dtype, x.dtype)
        shape = list(first.shape)
        shape.insert(dim % (first.ndim + 1), len(tensors))
        out = torch.empty(shape, device=first.device, dtype=dtype)
        for i, x in enumerate(tensors):
            if x.numel():
                gems.copy_(out.select(dim, i), x)
        return out

    class SqrtMode(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if (
                func is torch.ops.aten._foreach_sqrt.default
                and not kwargs
                and not torch.is_grad_enabled()
                and args[0]
                and all(eligible(x, device_type="npu") for x in args[0])
            ):
                result = _foreach_sqrt(args[0])
                calls["_foreach_sqrt"] = calls.get("_foreach_sqrt", 0) + 1
                return result
            return func(*args, **(kwargs or {}))

    original = torch.optim.AdamW.step

    @wraps(original)
    def step(*args, **kwargs):
        with SqrtMode():
            return original(*args, **kwargs)

    class ProjectRoutes:
        implementations = {
            "clone": counted("clone", clone),
            "stack": counted("stack", stack_tensors),
            "slice_backward": counted("slice_backward", gems.slice_backward),
        }

        def install(self):
            self.lib = torch.library.Library("aten", "IMPL", "PrivateUse1")
            for name, implementation in self.implementations.items():
                self.lib.impl(name, implementation)
            self.hook = patch.object(torch.optim.AdamW, "step", step)
            self.hook.start()

        def close(self):
            self.hook.stop()
            self.lib._destroy()

        def record(self):
            return {"calls": calls, "optimizer_foreach_sqrt_calls": calls.get("_foreach_sqrt", 0)}

    return ScopedRoutingAdapter(ProjectRoutes())


def hybrid_matrix(policy, gems):
    from .ascend910c_hybrid_mm import ADDMM_CASES, MM_CASES, HybridMatrixRouting

    cases = {
        op + ":" + "x".join(map(str, shape))
        for op, shapes in (("mm", MM_CASES), ("addmm", ADDMM_CASES))
        for shape in shapes
    }
    if cases != set(policy["native_cases"]):
        raise ValueError("V16 native matrix shapes disagree with the model route")
    return ScopedRoutingAdapter(HybridMatrixRouting(gems, "native-functional"))


def describe_routes(ops, policy, model_source):
    source = model_source("ai4s/GraphCast/scripts/platforms/ascend910c_hybrid_mm.py")
    for case in policy["native_cases"]:
        name, shape = case.split(":")
        routes = ops[name].setdefault(
            "native_routes",
            [
                {
                    "target": f"aten.{name}.default (NPU native-functional)",
                    "source": source,
                    "when": "NPU native-functional guard, matching layout and dtype",
                    "shapes_mkn": [],
                }
            ],
        )
        routes[0]["shapes_mkn"].append(shape)


def verify_routes(require, policy):
    expected = grid_cases(policy)
    report = require("hybrid_mm", "native_cases", expected)
    if report["method"] != "native-functional" or set(report["native_cases"]) != expected:
        raise ValueError("V16 native matrix routing mismatch")
