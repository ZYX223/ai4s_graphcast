"""Bind training scopes in policy order. Import model and device code only in workers."""

from . import ascend910c, bw1101, ptg810e
from .common import ScopedRoutingAdapter


def copy():
    from graphcast_compat.training_copy_routing import from_environment

    return from_environment()


def layernorm():
    from graphcast_compat.training_layernorm_routing import ModelLayerNormRouting

    return ModelLayerNormRouting()


def record_operator(name):
    import torch

    if not name.startswith("aten."):
        name = "aten." + name.removeprefix("aten::")
    return torch.profiler.record_function("GC_OP/" + name)


def clip(torch, gems, metadata=None, *, annotation=None, device_type="cuda"):
    from graphcast_compat.training_clip_routing import ClipRouting

    routing = ClipRouting(torch, gems, annotation, device_type=device_type)
    return ScopedRoutingAdapter(routing, metadata)


def bind(reports, **factories):
    """Only construct requested scopes. Report paths belong to the caller's run layout."""
    factories = {"copy": copy, "layernorm": layernorm, **factories}
    adapters = []
    for name, path in reports:
        if name not in factories:
            raise ValueError(f"unknown training adapter: {name}")
        adapters.append((path, factories[name]()))
    return adapters


def pinned(names, output, **factories):
    reports = [(name, output / f"{name}-routing.json") for name in names]
    if any(path.exists() or path.is_symlink() for _, path in reports):
        raise ValueError("runtime adapter reports must not overwrite existing evidence")
    return bind(reports, **factories)


def automatic(platform, names, directory, torch, gems, metadata, *, annotation=None):
    factories = {"clip": lambda: clip(torch, gems, metadata, annotation=annotation)}
    if platform == "thead":
        factories["ptg_clip"] = lambda: ptg810e.clip_adapter(
            torch, gems, metadata, annotation=annotation
        )
    return bind(((name, directory / f"{name}.json") for name in names), **factories)


def matrix_backend(platform):
    return {"hygon": bw1101, "ascend910c": ascend910c}.get(platform)
