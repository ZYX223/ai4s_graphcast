"""CPU checks for the model's activation lifetime and projection backward."""

import sys
from importlib import import_module
from types import SimpleNamespace

import pytest
import torch


@pytest.fixture
def routes(monkeypatch):
    def addmm(b, x, wt, *, b_rne):
        return torch.addmm(b, x, wt if b_rne else wt.round())

    def mm(a, b, *, b_rne):
        return a @ (b if b_rne else b.round())

    addmm.__module__ = "_test_ppu.ops.addmm"
    monkeypatch.setitem(sys.modules, "flag_gems", SimpleNamespace(addmm=addmm, vendor_name="thead"))
    monkeypatch.setitem(
        sys.modules, "flag_gems.utils.matmul_precision", SimpleNamespace(float32_dot_precision=None)
    )
    monkeypatch.setitem(sys.modules, addmm.__module__, SimpleNamespace(addmm_rne=addmm))
    monkeypatch.setitem(
        sys.modules, "_test_ppu.ops.mm", SimpleNamespace(mm_rne=mm, round_matrix_rne=torch.round)
    )
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: 0)
    import graphcast_compat

    monkeypatch.delattr(graphcast_compat, "projection_rne", raising=False)
    monkeypatch.delitem(sys.modules, "graphcast_compat.projection_rne", raising=False)
    module = import_module("graphcast_compat.projection_rne")
    monkeypatch.setattr(module, "_tf32", lambda _: True)
    try:
        yield module
    finally:
        del graphcast_compat.projection_rne
        del sys.modules[module.__name__]


def test_pair_consumed_once_and_invalidated_on_write(routes):
    x = torch.randn(1, 3, 512)
    rx = x[0].round()
    routes._offer(x, rx)
    assert routes._take(x[0]) is rx and routes._take(x[0]) is None
    routes._offer(x, rx)
    x.add_(1)
    assert routes._take(x[0]) is None


@pytest.mark.parametrize("width", [512, 1024])
def test_projection_replays_and_keeps_unrounded_bias_gradient(routes, monkeypatch, width):
    monkeypatch.setattr(routes, "_PROJECTIONS", {(3, width)})
    monkeypatch.setattr(routes, "_WEIGHT_ONLY", (3, 1024))
    x, w, b = [
        torch.randn(*shape, requires_grad=True) for shape in ((1, 3, width), (512, width), (512,))
    ]
    if width == 512:
        routes._offer(x, x[0].round())
    # The 1024-column node input may be replayed without the original Cat.
    y = routes.project(x, w, b)
    calls = []
    monkeypatch.setattr(routes, "_round", lambda v: calls.append(v) or v.round())
    dy = torch.randn_like(y)
    y.backward(dy)
    assert len(calls) == 1
    torch.testing.assert_close(x.grad, dy.round() @ w.round())
    torch.testing.assert_close(w.grad, dy[0].round().T @ x[0].round())
    torch.testing.assert_close(b.grad, dy[0].sum(0))
