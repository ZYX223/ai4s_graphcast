"""Training bridge to the target backend/YAML; no independent operator policy."""

import inspect
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from . import backend, precision
from .google_small import gather_node_features

DEFAULT_TRAINING_CONFIG = (
    Path(__file__).resolve().parents[2]
    / "configs/operators/policies/training/graphcast_training.yaml"
)


# Bound only while the 910C V16 adapter is active.
_grouped_index_add = None


def aggregate_edges(out, receivers, features):
    if _grouped_index_add is not None and out.device.type == "npu" and out.dtype == torch.float32:
        return _grouped_index_add(out, 1, receivers, features)
    return out.index_add_(1, receivers, features)


def gather_concat(edge, sender, receiver, senders, receivers):
    return torch.cat(
        [edge, gather_node_features(sender, senders), gather_node_features(receiver, receivers)],
        dim=-1,
    )


@dataclass(frozen=True)
class ReplacementRuntime:
    enabled: bool
    operators: tuple[str, ...]
    skipped: tuple[str, ...]
    metadata: dict[str, Any]


def replacement_resume_policy(replacement: dict[str, Any]) -> dict[str, Any]:
    """Keep stable policy/version identity separate from process observations.

    Rank-local devices, PID-derived recording paths, registration/export
    observations and incidental warnings stay in the complete evidence,
    never in an exact-resume equality check.
    """
    runtime = replacement["runtime"]
    stable_fields = (
        "backend",
        "device_type",
        "runtime_family",
        "chip",
        "flagos_mode",
        "flagos_status",
        "flagos_strict",
        "flaggems_variant",
        "flaggems_ops",
        "flaggems_ops_config",
        "flaggems_vendor",
        "flaggems_source_root",
        "flaggems_module_origin",
        "bishengir_opt_dir",
        "hygon_amdgcn_use_buffer_ops",
        "gather_backend",
        "flaggems_patched_ops",
        "versions",
    )
    return {
        **{name: replacement[name] for name in ("mode", "enabled", "operators", "skipped")},
        "runtime": {name: runtime.get(name) for name in stable_fields},
    }


def _projection_registrar(config, *, full_config_by_func, **options):
    from flag_gems.ops import _foreach_binary, _foreach_unary

    from .projection_rne import registrar

    # The pinned release exports these wrappers but only registers them on Hygon and MThreads.
    bindings = full_config_by_func.copy()
    wrappers = _foreach_binary.registered_wrappers()
    wrappers["_foreach_sqrt"] = _foreach_unary._foreach_sqrt
    for schema, fn in wrappers.items():
        if fn.__name__ in options["user_include_ops"]:
            bindings[fn.__name__] = [(schema, fn)]
    return registrar(config, full_config_by_func=bindings, **options)


def _s5000_registrar(config, *, full_config_by_func, **options):
    # Load the model routes after the selected FlagGems checkout is active.
    from .s5000_gemm import registrar

    return registrar(config, full_config_by_func=full_config_by_func, **options)


def enable_network_replacements_from_env(*, device):
    precision.projection = None
    mode = backend._flagos_mode()
    if mode not in ("off", "flaggems"):
        raise ValueError("training supports native or flaggems only")
    os.environ["FLAGOS_REPLACE"] = "1" if mode == "flaggems" else "0"
    requested = ()
    if mode == "flaggems":
        backend.configure_flagos_environment(
            mode=mode,
            strict=True,
            config=os.environ.get("GRAPHCAST_FLAGGEMS_CONFIG") or str(DEFAULT_TRAINING_CONFIG),
        )
        profile_name = backend._normalize_configured_backend_name(
            os.environ.get("GRAPHCAST_BACKEND")
        ) or backend._infer_backend_from_device(str(device))
        requested = backend._resolve_flaggems_ops(backend.BACKEND_PROFILES[profile_name])
        # The target training profile's layer_norm names the native ATen op.
        # Resolve before only_enable, then check actual dispatcher registration.
        routed = tuple("native_layer_norm" if op == "layer_norm" else op for op in requested)
        backend.configure_flagos_environment(ops=",".join(routed))
    else:
        backend.configure_flagos_environment(mode="off", ops="", variant="installed")
    if (
        mode == "flaggems"
        and str(device).split(":")[0] == "musa"
        and os.environ.get("S5000_HYBRID_NATIVE_MATRIX") == "1"
    ):
        runtime = backend.resolve_runtime_backend(str(device), registrar=_s5000_registrar)
    elif (
        mode == "flaggems"
        and profile_name in ("metax", "ptg")
        and os.environ.get("GRAPHCAST_RNE_PROJECTIONS") == "1"
    ):
        runtime = backend.resolve_runtime_backend(str(device), registrar=_projection_registrar)
    else:
        runtime = backend.resolve_runtime_backend(str(device))
    metadata = runtime.to_metadata()
    metadata["training_requested_ops"] = list(requested)
    metadata["forward_backward_coverage"] = "unverified"
    metadata["operator_sources"] = {}
    if mode == "flaggems":
        registered = {
            str(name).rsplit("::", 1)[-1].split(".", 1)[0] for name in runtime.flagos.registered_ops
        }
        missing = [op for op in routed if op not in registered]
        if missing:
            raise RuntimeError("FlagGems operators not registered: " + ", ".join(missing))
        module = sys.modules["flag_gems"]
        bindings = getattr(
            getattr(module, "current_work_registrar", None), "full_config_by_func", {}
        )
        for original, name in zip(requested, routed, strict=False):
            function = getattr(module, name, None)
            if function is None and name in bindings:
                function = bindings[name][0][1]
            try:
                source = inspect.getsourcefile(function) if callable(function) else None
            except TypeError:
                source = None
            metadata["operator_sources"][original] = {
                "registered_name": name,
                "module": getattr(function, "__module__", None),
                "file": source,
                "evidence": "exported_function_source" if source else "unavailable",
            }
    return ReplacementRuntime(mode == "flaggems", requested, (), metadata)
