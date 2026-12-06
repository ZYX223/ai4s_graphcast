"""CPU tests of routing mechanics, not evidence of NPU kernel correctness."""
from types import SimpleNamespace
from pathlib import Path
import sys

import pytest
import torch
from torch.utils.checkpoint import checkpoint

from graphcast_compat.training_copy_routing import DeviceCopyMode, copy_route, from_environment


def tensor_device(name):
    return SimpleNamespace(device=torch.device(name))


@pytest.mark.parametrize("dst,src,route", [
    ("cuda:0", "cpu", "native_io"),
    ("cpu", "cuda:0", "native_io"),
    ("cuda:0", "cuda:1", "native_io"),
    ("cpu", "cpu", "native_cpu"),
    ("cuda:0", "cuda:0", "flaggems_device"),
])
def test_copy_boundary(dst, src, route):
    assert copy_route(tensor_device(dst), tensor_device(src), "cuda") == route


def test_mode_preserves_copy_alias_gradients_and_checkpoint():
    calls = []

    def implementation(dst, src, non_blocking=False):
        calls.append(torch.is_grad_enabled())
        return dst.copy_(src, non_blocking=non_blocking)

    # CPU stands in for the device only to test mode/Autograd mechanics.
    mode = DeviceCopyMode(implementation, lambda dst, src: True, device_type="cpu")
    x = torch.arange(6., requires_grad=True)

    def block(value):
        out = torch.empty_like(value)
        assert out.copy_(value) is out
        return out.square()

    with mode:
        checkpoint(block, x, use_reentrant=True).sum().backward()
    torch.testing.assert_close(x.grad, 2 * x.detach())
    assert len(calls) >= 2  # Initial forward and checkpoint replay.
    assert mode.counts["flaggems_device"] >= 2


def test_unsupported_device_copy_fails_closed():
    mode = DeviceCopyMode(lambda *a: pytest.fail("must not launch"),
                          lambda dst, src: False, device_type="cpu")
    with mode, pytest.raises(RuntimeError, match="unsupported device copy"):
        torch.empty(3).copy_(torch.ones(3))


def test_empty_and_exact_alias_are_not_kernel_coverage():
    mode = DeviceCopyMode(lambda *a: pytest.fail("no kernel required"),
                          lambda dst, src: True, device_type="cpu")
    x = torch.ones(3)
    with mode:
        assert x.copy_(x) is x
        torch.empty(0).copy_(torch.empty(0))
    assert mode.counts["flaggems_device"] == 0
    assert mode.counts["no_kernel"] == 2


@pytest.mark.parametrize("registered", [False, True])
def test_factory_handles_uninitialized_registrar_and_rejects_override(monkeypatch, registered):
    from graphcast_compat import backend
    monkeypatch.setattr(backend, "_activate_flaggems_source_root", lambda: Path(__file__).parent)
    for key, value in {"GRAPHCAST_FLAGOS_MODE": "flaggems", "GRAPHCAST_BACKEND": "ascend",
                       "GRAPHCAST_TRAINING_NATIVE_COPY_IO": "1",
                       "GRAPHCAST_FLAGGEMS_OPS": "fill_scalar_"}.items():
        monkeypatch.setenv(key, value)

    def copy_impl(dst, src, **kwargs):
        return dst

    def registrations():
        assert registered, "cannot query a registrar before initialization"
        return ["copy_"]

    gems = SimpleNamespace(__file__=__file__, copy_=copy_impl,
                           current_work_registrar=object() if registered else None,
                           all_registered_ops=registrations)
    monkeypatch.setitem(sys.modules, "flag_gems", gems)
    monkeypatch.setattr(sys.modules[__name__], "_can_use_triton", lambda d, s: True, raising=False)
    if registered:
        with pytest.raises(RuntimeError, match="globally overridden"):
            from_environment()
    else:
        assert isinstance(from_environment(), DeviceCopyMode)
