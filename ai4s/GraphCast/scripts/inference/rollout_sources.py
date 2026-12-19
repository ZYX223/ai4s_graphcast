"""Portable inference source identities for CPU-only previews and actual rollouts."""

import hashlib
import json
from pathlib import Path

# The H100 Native reference depends on the shared forecast and timing code.
# Keep platform registration and FlagGems provenance in the local run identity.
NATIVE_SOURCES = (
    "src/graphcast_compat/__init__.py",
    "src/graphcast_compat/autoregressive_inference.py",
    "src/graphcast_compat/backend.py",
    "src/graphcast_compat/build_mesh.py",
    "src/graphcast_compat/assets/google_mesh6_vertices.npy",
    "src/graphcast_compat/data.py",
    "src/graphcast_compat/google_small.py",
    "src/graphcast_compat/graph.py",
    "src/graphcast_compat/inference_precision.py",
    "src/graphcast_compat/normalization.py",
    "scripts/platforms/rollout.py",
    "scripts/inference/run_operational_40step_inference.py",
    "scripts/inference/rollout_metrics.py",
    "scripts/inference/rollout_output.py",
)
_ROLLOUT_SOURCES = (
    "src/graphcast_operator_config.py",
    "src/graphcast_compat/training_layernorm_routing.py",  # 810E also uses it for inference.
    "scripts/platform_catalog.py",
    "scripts/platforms/common.py",
    "scripts/platforms/ascend910c.py",
    "scripts/platforms/ascend_mul_tuning.py",
    "scripts/platforms/ptg810e.py",
    "scripts/platforms/ppu_devices.py",
    "scripts/inference/launch_inference.py",
    "scripts/inference/operator_sources.py",
)


def _digest(contents):
    return hashlib.sha256(json.dumps(contents, sort_keys=True).encode()).hexdigest()


def source_fingerprints(project):
    """The local execution identity includes everything used for H100 comparison."""
    root = Path(project)

    def hashes(paths):
        return {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in paths}

    catalog = json.loads((root / "configs/platforms.json").read_text())
    recipe = catalog["recipes"]["inference"]["standard"]
    policy = json.loads((root / recipe["rollout_policy"]).read_text())
    timing = ("steps", "step_hours", "warmup_calls", "precision", "forward_flops_per_step")
    models = {}
    for name, spec in catalog["models"].items():
        models[name] = {
            k: spec[k] for k in ("platform", "rollout_platform", "backend", "infer", "mfu")
        }
        models[name]["hardware"] = catalog["platforms"][spec["platform"]]["hardware"]
    native = _digest(
        {
            "files": hashes((*NATIVE_SOURCES, recipe["workload"])),
            "timing": {key: policy[key] for key in timing},
            "model": models["H100"],
        }
    )
    local = _digest(
        {
            "native": native,
            "files": hashes(_ROLLOUT_SOURCES),
            "models": models,
            "operators": json.loads((root / catalog["operators_policy"]).read_text())["inference"],
        }
    )
    return {"project_sha256": local, "h100_source_sha256": native}
