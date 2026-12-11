"""T-Head 810E training operator provenance, six clip routes and LayerNorm."""
import json
import os
from pathlib import Path
import sys
from uuid import uuid4

from training_profile import ROOT, digest, platform_operator_policies, verify_tree


def platform_adapters(platform, directory):
    """Validate operator provenance before entering any model or optimizer scope."""
    policy = platform_operator_policies()[platform]
    if (os.environ.get("GRAPHCAST_PLATFORM") != platform or os.environ.get("GRAPHCAST_FLAGOS_MODE") != "flaggems"
            or any(os.environ.get(k) != v for k, v in policy["environment"].items())):
        raise ValueError(f"{platform} operator environment mismatch")
    config = (ROOT / policy["operator_config"]).resolve()
    if (os.environ.get("GRAPHCAST_FLAGGEMS_OPS") or Path(os.environ["GRAPHCAST_FLAGGEMS_CONFIG"]).resolve() != config
            or digest(config) != policy["operator_config_sha256"]):
        raise ValueError(f"{platform} operator list mismatch")
    source_root = os.environ.get("GRAPHCAST_FLAGGEMS_SOURCE_ROOT")
    if not source_root:
        from importlib.util import find_spec
        spec = find_spec("flag_gems")
        if spec and spec.origin:
            source_root = Path(spec.origin).resolve().parents[2]
    if not source_root or not (Path(source_root) / "retest-source-manifest.json").is_file():
        raise ValueError(f"{platform} requires the tested FlagGems checkout; set --flaggems-source-root or machine.json flaggems_root")
    source = Path(source_root).resolve()
    manifest = source / "retest-source-manifest.json"
    if digest(manifest) != policy["source_manifest_sha256"]:
        raise ValueError(f"{platform} FlagGems source manifest mismatch")
    count = verify_tree(source, json.loads(manifest.read_text()))
    os.environ["GRAPHCAST_FLAGGEMS_SOURCE_ROOT"] = str(source)
    sys.path.insert(0, str(ROOT / "src"))
    from graphcast_compat import backend
    backend._activate_flaggems_source_root()
    import flag_gems
    import torch
    if Path(flag_gems.__file__).resolve() != source / "src/flag_gems/__init__.py":
        raise ValueError(f"{platform} loaded an unexpected FlagGems package")
    from graphcast_compat.accelerator import accelerator_module
    device = accelerator_module(os.environ["GRAPHCAST_ACCELERATOR_TYPE"])
    if device.device_count() != 1 or device.get_device_name(0) != policy["device_name"]:
        raise ValueError(f"{platform} requires a single visible {policy['device_name']}")
    from graphcast_compat.training_layernorm_routing import ModelLayerNormRouting
    # A fresh report pair on every invocation also supports resuming in the same directory.
    directory = directory / uuid4().hex
    adapters = []
    for name in policy["adapters"]:
        if name == "ptg_clip":
            from graphcast_compat.ptg_clip_routing import ClipRoutes
            routes = ClipRoutes(torch, flag_gems)
            adapter = ScopedClip(routes, dict(source_root=str(source), source_files_verified=count,
                                 source_manifest_sha256=policy["source_manifest_sha256"],
                                 actual_coverage="unverified"))
        elif name == "layernorm":
            adapter = ModelLayerNormRouting()
        else:
            raise ValueError("unknown training adapter: " + name)
        adapters.append((directory / (name + ".json"), adapter))
    return adapters


class ScopedClip:
    def __init__(self, routes, verification):
        self.routes = routes
        self.verification = verification

    def __enter__(self):
        return self.routes.install()

    def __exit__(self, *exc):
        self.routes.close()

    def metadata(self):
        return dict(self.routes.record(), **self.verification)
