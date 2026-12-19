from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

GRAPHCAST_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = GRAPHCAST_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from graphcast_compat import accelerator, backend  # noqa: E402


def test_hygon_fp32_uses_legacy_switches_without_mixing_precision_apis(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    matmul = SimpleNamespace(allow_tf32=True, fp32_precision="tf32")
    cudnn = SimpleNamespace(
        allow_tf32=True,
        conv=SimpleNamespace(fp32_precision="tf32"),
    )
    monkeypatch.setattr(
        backend.torch,
        "backends",
        SimpleNamespace(cuda=SimpleNamespace(matmul=matmul), cudnn=cudnn),
    )
    monkeypatch.setattr(
        backend.torch,
        "version",
        SimpleNamespace(hip="6.3.0", cuda=None),
    )

    mode = backend.configure_float32_math(False, "cuda")

    assert mode == "ieee_fp32"
    assert matmul.allow_tf32 is False
    assert cudnn.allow_tf32 is False
    assert matmul.fp32_precision == "tf32"
    assert cudnn.conv.fp32_precision == "tf32"


def test_ascend_fp32_disables_and_verifies_hf32(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    npu = SimpleNamespace(
        matmul=SimpleNamespace(allow_hf32=True),
        conv=SimpleNamespace(allow_hf32=True),
    )
    monkeypatch.setattr(backend, "_import_torch_npu", lambda: None)
    monkeypatch.setattr(backend.torch, "npu", npu, raising=False)

    mode = backend.configure_float32_math(False, "npu")

    assert mode == "ieee_fp32"
    assert npu.matmul.allow_hf32 is False
    assert npu.conv.allow_hf32 is False


@pytest.mark.parametrize("enabled", [True, False])
def test_musa_29_updates_matmul_switch_not_only_mudnn(monkeypatch, enabled):
    matmul = SimpleNamespace(allow_tf32=not enabled)
    mudnn = SimpleNamespace(allow_tf32=not enabled)
    monkeypatch.setattr(backend, "_import_torch_musa", lambda: None)
    monkeypatch.setattr(
        backend.torch,
        "backends",
        SimpleNamespace(
            musa=SimpleNamespace(matmul=matmul),
            mudnn=mudnn,
        ),
    )
    backend.configure_float32_math(enabled, "musa")
    assert matmul.allow_tf32 is enabled
    assert mudnn.allow_tf32 is enabled


def test_legacy_musa_can_use_its_existing_mudnn_switch(monkeypatch):
    mudnn = SimpleNamespace(allow_tf32=False)
    monkeypatch.setattr(backend, "_import_torch_musa", lambda: None)
    monkeypatch.setattr(backend.torch, "backends", SimpleNamespace(mudnn=mudnn))
    assert backend.configure_float32_math(True, "musa") == "tf32"
    assert mudnn.allow_tf32 is True


def test_configure_float32_math_delegates_resolved_backend(monkeypatch) -> None:
    observed: list[tuple[bool, str]] = []

    monkeypatch.setattr(
        accelerator,
        "resolve_accelerator_type",
        lambda requested: "musa",
    )
    monkeypatch.setattr(
        backend,
        "configure_float32_math",
        lambda enabled, device_type: observed.append((enabled, device_type)) or "tf32",
    )

    assert accelerator.configure_float32_math(True, "requested") == "tf32"
    assert observed == [(True, "musa")]
