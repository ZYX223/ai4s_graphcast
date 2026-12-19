from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest
import torch

from graphcast_compat.precision import PrecisionLinear, _EdgeLinear, configure_model_precision
from graphcast_compat.recompute_flops import RecomputeFlopCounter, tracked_checkpoint


def test_precision_linear_keeps_fp32_storage_and_forward_contract() -> None:
    layer = PrecisionLinear(3, 2)
    inputs = torch.randn(4, 3, dtype=torch.float32)

    expected = torch.nn.functional.linear(inputs, layer.weight, layer.bias)
    actual = layer(inputs)

    assert layer.weight.dtype is torch.float32
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert configure_model_precision(layer, "fp32", fp8_backend="native") == 1


@pytest.mark.parametrize("precision", ["fp16", "bf16", "fp8"])
def test_training_precision_rejects_non_fp32_expansion(precision: str) -> None:
    with pytest.raises(ValueError, match="unsupported training precision"):
        configure_model_precision(PrecisionLinear(1, 1), precision)


def test_tracked_checkpoint_counts_only_backward_linear_replay() -> None:
    layer = PrecisionLinear(3, 2)
    inputs = torch.randn(4, 3, requires_grad=True)
    counter = RecomputeFlopCounter()

    with counter.track():
        output = tracked_checkpoint(layer, inputs)
        assert counter.recompute_flops == 0
        assert counter.recompute_linear_calls == 0
        output.sum().backward()

    assert counter.recompute_flops == 2 * 4 * 3 * 2
    assert counter.recompute_linear_calls == 1


def test_edge_backward_rounds_dy_once_and_keeps_raw_bias_gradient():
    calls = []

    def round_once(x):
        calls.append(x)
        return x.round()

    ops = SimpleNamespace(
        edge_inputs=lambda x, wt: (x.round(), wt.round()),
        route_addmm=lambda b, x, wt, *_: torch.addmm(b, x, wt),
        round_one=round_once,
        route_mm=torch.mm,
    )
    x, w, b = [
        torch.randn(*shape, requires_grad=True) for shape in [(1, 2, 1536), (512, 1536), (512,)]
    ]
    y = _EdgeLinear.apply(x, w, b, ops)
    dy = torch.randn_like(y)
    y.backward(dy)
    assert len(calls) == 1
    torch.testing.assert_close(x.grad, dy.round() @ w.round())
    torch.testing.assert_close(w.grad, dy[0].round().T @ x[0].round())
    torch.testing.assert_close(b.grad, dy[0].sum(dim=0))


@pytest.fixture
def matrix90(monkeypatch):
    """Exercise the real model routes with CPU tensors in place of MUSA kernels."""
    from graphcast_compat import training_backend

    def mm(a, b):
        return a @ b

    package = "_test_musa.ops"
    mm.__module__ = f"{package}.mm"
    native = SimpleNamespace(
        mm=mm,
        addmm=torch.addmm,
        cat=torch.cat,
        silu=torch.nn.functional.silu,
        registrar=lambda config, *, full_config_by_func: full_config_by_func,
    )
    common = SimpleNamespace(
        s5000_tf32=lambda *_: True,
        round_one=torch.round,
        round_pair=lambda a, b: (a.round(), b.round()),
        descriptor_mm=lambda *_: "descriptor",
        unit_scalars=lambda beta, alpha: beta == alpha == 1,
    )

    def with_rne(op):
        def apply(*args, with_rne):
            out = op(*args)
            return out, out.round() if with_rne else None

        return apply

    monkeypatch.setenv("S5000_MATRIX90", "1")
    monkeypatch.setenv("S5000_HYBRID_NATIVE_MATRIX", "1")
    monkeypatch.setitem(sys.modules, "flag_gems", native)
    monkeypatch.setattr(torch, "musa", SimpleNamespace(current_stream=lambda _: 0), raising=False)
    modules = {
        "gemm_common": common,
        "mm": SimpleNamespace(_mm_impl=mm),
        "addmm": SimpleNamespace(addmm_rne=torch.addmm),
        "cat": SimpleNamespace(_cat_impl=with_rne(torch.cat)),
        "silu": SimpleNamespace(_silu_impl=with_rne(native.silu)),
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, f"{package}.{name}", module)
    import graphcast_compat

    monkeypatch.delattr(graphcast_compat, "s5000_gemm", raising=False)
    monkeypatch.delitem(sys.modules, "graphcast_compat.s5000_gemm", raising=False)
    original = {name: [(name, getattr(native, name))] for name in ("mm", "addmm", "cat", "silu")}
    original["mm_out"] = [("mm.out", mm)]
    bindings = training_backend._s5000_registrar((), full_config_by_func=original)
    assert original["addmm"][0][1] is torch.addmm
    assert bindings["mm_out"] is original["mm_out"]
    ops = graphcast_compat.s5000_gemm
    try:
        for name in ("mm", "addmm", "cat", "silu"):
            assert bindings[name][0][1] is getattr(ops, name)
        yield ops
    finally:
        del graphcast_compat.s5000_gemm
        sys.modules.pop(ops.__name__)


@pytest.mark.parametrize("activation", ["silu", "cat"])
def test_matrix90_reuses_one_activation(matrix90, activation):
    ops = matrix90
    x = torch.randn(1, 5, 512)
    ops._ACTIVATIONS = (x.shape,)
    produce = (lambda: ops.silu(x)) if activation == "silu" else (lambda: ops.cat([x] * 3, -1))
    with torch.no_grad():
        raw = produce()
        a = raw.view(5, -1)
        w = torch.randn(512, a.size(1))
        b = torch.randn(512)
        for _ in range(2):
            torch.testing.assert_close(ops.addmm(b, a, w.T), torch.addmm(b, a.round(), w.round().T))
        assert ops.EDGE_COUNTS == {"offers": 1, "hits": 1}
        raw = produce()
        raw.add_(1)
        rounded, _ = ops.edge_inputs(raw.view(5, -1), w.T)
        torch.testing.assert_close(rounded, raw.view(5, -1).round())
        assert ops.EDGE_COUNTS == {"offers": 2, "hits": 1}
    with torch.inference_mode():
        produce()
        assert ops.EDGE_COUNTS == {"offers": 2, "hits": 1}


def test_matrix90_routes_match_native_matrix_contract(matrix90, monkeypatch):
    ops = matrix90
    monkeypatch.setattr(ops, "_native_out", lambda *_: "native")
    routed = set()
    with torch.device("meta"):
        for table, layout in ((ops._MM_NN, "NN"), (ops._MM_TN, "TN"), (ops._ADDMM_NT, "NT")):
            for m, k, n in table:
                a = torch.empty(k, m).T if layout == "TN" else torch.empty(m, k)
                if layout == "NT":
                    result = ops.route_addmm(torch.empty(n), a, torch.empty(n, k).T, 1, 1)
                else:
                    result = ops.route_mm(a, torch.empty(k, n))
                assert result in ("native", "descriptor")
                if result == "native":
                    routed.add((layout, m, k, n))
    assert routed == {
        case
        for rows in (131072, 327660)
        for case in (("NN", rows, 512, 1536), ("TN", 512, rows, 1536), ("NT", rows, 1536, 512))
    }
