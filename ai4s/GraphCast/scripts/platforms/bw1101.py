"""BW1101 edge feature fusion and native weight-gradient routes."""

import inspect
import os
from contextlib import ExitStack
from functools import wraps

from .common import ScopedRoutingAdapter


def configure_matrix(args, plan, policy, output):
    validate_device(args.physical_devices)
    if "native_dw" in policy:
        plan["training_profile"]["native_dw"] = dict(policy["native_dw"], k=[131072])
        plan["activation_policy"].update(
            mesh_steps_retained=15,
            mesh_step_checkpoint_replay=[16],
            grid2mesh_stage_checkpoint=True,
            single_step_rollout_checkpoint=False,
            stack_on_cpu=True,
            silu_xw=True,
        )


def matrix_factories(policy, torch, gems, stack, annotation):
    from graphcast_compat import training_model

    def fusion():
        adapter = feature_fusion(training_model, annotation)
        if "native_dw" in policy:
            from unittest.mock import patch

            from graphcast_compat.google_small import HaikuStyleMLP

            from .bw1101_silu import fused_mlp

            stack.enter_context(patch.object(HaikuStyleMLP, "forward", fused_mlp(adapter.counts)))
            stack.enter_context(
                retain_mesh_steps(training_model.GoogleSmallCompatibleModel, torch, adapter.counts)
            )
        return adapter

    return {
        "feature_fusion": fusion,
        "native_dw": lambda: weight_gradients(policy, gems),
    }


def retain_mesh_steps(model, torch, counts):
    """Preserve the outer rollout checkpoint. Only skip replay inside mesh steps 1–15."""
    from unittest.mock import patch

    original = model._run_graphnet_stage

    @wraps(original)
    def stage(graphnet, nodes, edges, edge_indices, **kwargs):
        if "mesh" in edges and kwargs.get("checkpoint_stage") and torch.is_grad_enabled():
            end = kwargs.get("step_end") or graphnet.message_passing_steps
            if end <= 15:
                kwargs.update(checkpoint_stage=False, checkpoint_chunks=False)
                counts["mesh_retained"] = counts.get("mesh_retained", 0) + 1
            elif kwargs.get("step_start") == 15:
                counts["mesh_checkpointed"] = counts.get("mesh_checkpointed", 0) + 1
        return original(graphnet, nodes, edges, edge_indices, **kwargs)

    return patch.object(model, "_run_graphnet_stage", staticmethod(stage))


def validate_device(physical_devices):
    masks = ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES")
    if physical_devices not in (None, "0") or any(os.environ.get(k, "0") != "0" for k in masks):
        raise ValueError("BW1101 matrix routes require physical device 0")


class FeatureFusion(ExitStack):
    """Limit CatRneMode to the original two edge producers, including checkpoint replay."""

    def __init__(self, graph_net, mode, annotation=None):
        super().__init__()
        self.graph_net, self.mode = graph_net, mode
        self.counts = {}
        self.annotation = annotation

    def wrap(self, fn):
        @wraps(fn)
        def call(*args, **kwargs):
            with self.mode(self.counts, self.annotation):
                return fn(*args, **kwargs)

        return call

    def __enter__(self):
        from unittest.mock import patch

        for name in ("_message_step", "_edge_chunk"):
            fn = getattr(self.graph_net, name)
            self.enter_context(patch.object(self.graph_net, name, self.wrap(fn)))
        return self

    def metadata(self):
        return {"counts": self.counts, "backward": "save unrounded cat output"}


class WeightGradients(ScopedRoutingAdapter):
    def __exit__(self, *exc):
        self.result = self.routing.close()

    def metadata(self):
        # Hard exits flush the counters before unwinding the adapter stack.
        if hasattr(self, "result"):
            return self.result
        return {"native_calls_by_K": self.routing.counts, "restored": False}


def feature_fusion(training_model, annotation):
    from .bw1101_rne import CatRneMode

    return FeatureFusion(training_model.GoogleSmallGraphNet, CatRneMode, annotation)


def weight_gradients(policy, gems):
    from .bw1101_native_dw import LENGTHS, NativeDW

    if list(LENGTHS) != policy["native_dw"]["k"]:
        raise ValueError("BW1101 native dW shapes disagree with the model route")
    return WeightGradients(NativeDW(inspect.getmodule(gems.mm)))


def describe_routes(ops, policy, model_source):
    if dw := policy.get("native_dw"):
        ops["mm"]["native_routes"] = [
            {
                "target": "aten.mm.default (boxed native CUDA/HIP kernel)",
                "source": model_source("ai4s/GraphCast/scripts/platforms/bw1101_native_dw.py"),
                "when": f"{dw['autograd_node']} weight gradient, exact strides",
                "shapes_mkn": [f"{dw['m']}x{k}x{dw['n']}" for k in dw["k"]],
            }
        ]


def verify_routes(require, policy):
    required = ["cat_fused", "addmm_paired"]
    if "native_dw" in policy:
        required.extend(("mesh_retained", "mesh_checkpointed", "xw_forward", "xw_backward"))
    counts = require("feature_fusion", "counts", required)["counts"]
    if "native_dw" in policy:
        if counts["mesh_retained"] != 15 * counts["mesh_checkpointed"]:
            raise ValueError("unexpected BW1101 mesh checkpoint ratio")
        expected = {str(k) for k in policy["native_dw"]["k"]}
        report = require("native_dw", "native_calls_by_K", {"131072"})
        if (
            set(report["native_calls_by_K"]) != expected
            or report["native_calls_by_K"]["327660"] != 0
        ):
            raise ValueError("unexpected native dW shapes")
