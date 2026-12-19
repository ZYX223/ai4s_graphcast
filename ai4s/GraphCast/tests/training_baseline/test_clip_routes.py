"""Test clip dispatch without importing any vendor package or running a model."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch


@pytest.fixture(autouse=True)
def source_path(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "src"))


def tensor(device="cuda:0", ptr=16, size=2):
    return SimpleNamespace(
        device=device,
        dtype=torch.float32,
        layout=torch.strided,
        requires_grad=False,
        is_contiguous=lambda: True,
        ndim=int(size != 1),
        numel=lambda: size,
        element_size=lambda: 4,
        data_ptr=lambda: ptr,
    )


def dispatch(router, op, *args, **kwargs):
    with torch.no_grad():
        return router.mode().__torch_dispatch__(op, (), args, kwargs)


@pytest.mark.parametrize("target", ["cuda", "npu", "ptg"])
def test_clip_norm_and_nan_handling(target, monkeypatch):
    import sys

    from graphcast_compat.ptg_clip_routing import ClipRoutes
    from graphcast_compat.training_clip_routing import ClipRouting

    gems = Mock()
    router = (
        ClipRoutes(torch, gems) if target == "ptg" else ClipRouting(torch, gems, device_type=target)
    )
    device = "npu:0" if target == "npu" else "cuda:0"
    xs = [tensor(device), tensor(device, ptr=64)]
    gems.vector_norm.side_effect = [1, 2]
    if target == "npu":
        batch = Mock(return_value=[1, 2])
        monkeypatch.setitem(
            sys.modules, "flag_gems.ops._foreach_reduction", SimpleNamespace(_foreach_norm=batch)
        )
    assert dispatch(router, torch.ops.aten._foreach_norm.Scalar, xs, 2) == [1, 2]
    if target == "npu":
        batch.assert_called_once_with(xs, ord=2)
        gems.vector_norm.assert_not_called()
    else:
        assert [c.args[0] for c in gems.vector_norm.call_args_list] == xs
        for call in gems.vector_norm.call_args_list:
            assert call.kwargs == {"ord": 2, "dim": None, "keepdim": False, "dtype": torch.float32}
    x = xs[0]
    out = dispatch(router, torch.ops.aten.clamp.default, x, None, 1.0)
    gems.clamp.assert_called_once_with(x, mini=None, maxi=1.0)
    gems.where_self.assert_called_once_with(gems.isnan.return_value, x, gems.clamp.return_value)
    assert out is gems.where_self.return_value


@pytest.mark.parametrize("target", ["cuda", "npu", "ptg"])
def test_clip_keeps_original_dispatch_outside_scope(target):
    from graphcast_compat.ptg_clip_routing import ClipRoutes
    from graphcast_compat.training_clip_routing import ClipRouting

    gems = Mock()
    router = (
        ClipRoutes(torch, gems) if target == "ptg" else ClipRouting(torch, gems, device_type=target)
    )
    device = "npu:0" if target == "npu" else "cuda:0"
    x = tensor(device)
    for xs, order in [
        ([], 2),
        ([x], 1),
        ([tensor("cpu")], 2),
        ([x, tensor(device[:-1] + "1")], 2),
        ([tensor(device, size=0)], 2),
    ]:
        op = Mock()
        op.__str__ = lambda self: "aten._foreach_norm.Scalar"
        assert dispatch(router, op, xs, order) is op.return_value
        op.assert_called_once_with(xs, order)
    assert not gems.mock_calls


def test_810e_isinf_keeps_separate_eq_dispatch():
    from graphcast_compat.ptg_clip_routing import ClipRoutes

    x = tensor()
    gems, api = Mock(), Mock(wraps=torch)
    api.ops.aten.eq.Scalar = Mock()
    router = ClipRoutes(api, gems)
    dispatch(router, torch.ops.aten.isinf.default, x)
    gems.abs.assert_called_once_with(x)
    api.ops.aten.eq.Scalar.assert_called_once_with(gems.abs.return_value, float("inf"))
    gems.isinf.assert_not_called()
    assert router.select("aten.linalg_vector_norm.default", (x,), {}, device_type="cuda") is None


@pytest.mark.parametrize(
    "platform,route,name",
    [
        ("metax", "clip", "GC_OP/aten.clamp.default"),
        ("thead", "ptg_clip", "GC_OP/aten.clamp"),
    ],
)
def test_coverage_labels_scoped_clip_calls(platform, route, name, tmp_path, monkeypatch):
    from contextlib import nullcontext

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    from platforms import adapters

    record = Mock(return_value=nullcontext())
    monkeypatch.setattr(torch.profiler, "record_function", record)
    ((_, adapter),) = adapters.automatic(
        platform, [route], tmp_path, torch, Mock(), {}, annotation=adapters.record_operator
    )
    dispatch(adapter.routing, torch.ops.aten.clamp.default, tensor(), None, 1.0)
    record.assert_called_once_with(name)


def test_clip_uses_per_tensor_norm_and_preserves_nan():
    from graphcast_compat.training_clip_routing import ClipRouting

    gems = SimpleNamespace(
        vector_norm=torch.linalg.vector_norm,
        isnan=torch.isnan,
        where_self=torch.where,
        clamp=lambda x, mini, maxi: torch.clamp(x.nan_to_num(), min=mini, max=maxi),
    )
    router = ClipRouting(torch, gems)
    xs = [torch.tensor([3.0, 4.0]), torch.tensor([0.0, -2.0])]
    assert [v.item() for v in router.apply("foreach_norm", (xs,), {})] == [5.0, 2.0]
    x = torch.tensor([-1.0, 2.0, float("nan")])
    torch.testing.assert_close(
        router.apply("clamp", (x, None, 1.0), {}), x.clamp(max=1), equal_nan=True
    )


def test_810e_tensor_scale_is_not_a_scalar_foreach_kernel():
    from graphcast_compat.ptg_clip_routing import ClipRoutes

    gems = Mock()
    api = Mock(wraps=torch)
    api.float32 = torch.float32
    api.autograd.graph.increment_version = Mock()
    router = ClipRoutes(api, gems)
    x, scale = tensor(), tensor(ptr=64, size=1)
    dispatch(router, torch.ops.aten._foreach_mul_.Tensor, [x], scale)
    gems.mul.assert_called_once_with(x, scale)
    gems.copy_.assert_called_once_with(x, gems.mul.return_value)
    api.autograd.graph.increment_version.assert_called_once_with(x)
    op = Mock()
    op.__str__ = lambda self: "aten._foreach_mul_.Tensor"
    alias = tensor(ptr=16, size=1)
    dispatch(router, op, [x], alias)
    op.assert_called_once_with([x], alias)
    assert gems.copy_.call_count == 1
