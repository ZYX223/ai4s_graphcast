"""Shared device properties and isolated caches. No accelerator imports."""

import json
import os
from copy import deepcopy
from functools import cache
from pathlib import Path
from typing import NamedTuple


class Hardware(NamedTuple):
    device: str
    vendor: str
    label: str
    visibility: str
    allocator: str


def device_mask(visibility, requested, count):
    """An explicit mask can narrow the scheduler's allocation, never expand it."""
    inherited = os.environ.get(visibility)
    if requested is None:
        return inherited
    cards = [item.strip() for item in requested.split(",")]
    if not all(cards) or len(cards) != count or len(set(cards)) != count:
        raise ValueError(f"--physical-devices requires {count} distinct device IDs")
    if inherited is not None and not set(cards).issubset(map(str.strip, inherited.split(","))):
        raise ValueError(f"device {requested} is outside the allocation {visibility}={inherited}")
    return ",".join(cards)


CONFIGS = Path(__file__).resolve().parents[2] / "configs"
CATALOG = json.loads((CONFIGS / "platforms.json").read_text())
STANDARD = json.loads((CONFIGS.parent / CATALOG["operators_policy"]).read_text())


@cache
def operator_document(model):
    path = CATALOG["models"].get(model, {}).get("operators")
    return json.loads((CONFIGS.parent / path).read_text()) if path else {}


def merge_settings(base, override):
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = merge_settings(merged[key], value)
        else:
            merged[key] = value
    return merged


def deployment_environment(model, task, mode=None):
    """Describe the job to the operator without changing the worker environment."""
    settings = CATALOG["models"].get(model, {}).get("reference_environment")
    if not settings:
        return None
    result = {k: v for k, v in settings.items() if k not in ("training", "inference", "coverage")}
    result = merge_settings(result, settings.get(task, {}))
    if mode == "coverage":
        result = merge_settings(result, settings.get("coverage", {}))
    if "maca" in result:
        result["runtime"] = f"MACA {result['maca']}"
    return result


def reference_environment(model, task):
    """Check the imported MetaX modules, whose versions can differ from wheel metadata."""
    env = deployment_environment(model, task)
    if env and "maca" in env:
        # The rollout diagnostic uses these paths to locate the image's built-in runtimes.
        return {
            "image": env["image"],
            "maca": env["maca"],
            "mount": "/opt/conda",
            "maca_mount": "/opt/maca",
            "versions": {**env["versions"], **env["imported_versions"]},
        }


def mfu_peak(model):
    """Single TF32 denominator per physical device (one logical chip on 910C)."""
    spec = CATALOG["models"][model]["mfu"]
    return spec["peak_tflops"], spec["basis"]


def _build_recipes(catalog):
    recipes = deepcopy(catalog["recipes"])
    # The two tasks share field names but can select different operator implementations.
    for task, task_recipes in recipes.items():
        shared = task_recipes["standard"]
        shared["operators_policy"] = catalog["operators_policy"]
        shared["operators"] = STANDARD[task]
    training = recipes["training"]
    for row in training.values():
        if "model" in row:
            row["runtime_policy"] = catalog["models"][row["model"]]["operators"]
    for model in catalog["models"].values():
        if model["train"] == "standard" and model.get("operators"):
            training["standard"]["platforms"][model["platform"]]["operator_policy"] = model[
                "operators"
            ]
    return recipes


RECIPES = _build_recipes(CATALOG)
PLATFORMS = {name: Hardware(**row["hardware"]) for name, row in CATALOG["platforms"].items()}
DEFAULT_FAMILY = CATALOG["default_family"]


def _hardware_indexes(catalog):
    """Reject ambiguous names before either launcher selects a recipe or device."""
    families, models = catalog["platforms"], catalog["models"]
    names, vendors, rollouts = {}, {}, {}
    for family, row in families.items():
        model = row.get("model")
        if model is not None and models.get(model, {}).get("platform") != family:
            raise ValueError(f"{family}: invalid fallback model {model!r}")
        for alias in (row["hardware"]["vendor"], *row["backend_aliases"]):
            key = alias.lower()
            if key in vendors:
                raise ValueError(f"duplicate runtime backend alias {alias!r}")
            vendors[key] = family
    for model, spec in models.items():
        family = spec["platform"]
        if family not in families or spec["backend"] not in ("native", "flaggems"):
            raise ValueError(f"{model}: invalid platform or default backend")
        for alias in (model, *spec.get("aliases", ())):
            key = alias.lower()
            if key in names or (key in families and key != family):
                raise ValueError(f"ambiguous hardware model {alias!r}")
            names[key] = model
        rollout = spec["rollout_platform"]
        if rollout in rollouts:
            raise ValueError(f"duplicate rollout platform {rollout!r}")
        rollouts[rollout] = families[family]["hardware"]["vendor"]
    devices = {family: row["hardware"]["device"] for family, row in families.items()}
    defaults = catalog["default_family"]
    if set(defaults) != set(devices.values()):
        raise ValueError("each device type needs a default family")
    for device, family in defaults.items():
        if devices.get(family) != device:
            raise ValueError(f"invalid default family {family!r} for {device}")
    return names, vendors, rollouts


MODEL_NAMES, BACKEND_FAMILIES, ROLLOUT_BACKENDS = _hardware_indexes(CATALOG)


def canonical_model(value):
    return MODEL_NAMES.get(value.strip().lower()) if value else None


def configure_recipe_environment(env, recipe, source_root, output):
    """Pinned recipes must never inherit an unrelated ambient FlagGems tree."""
    env.update(recipe["environment"])
    env["GRAPHCAST_FLAGGEMS_SOURCE_ROOT"] = str(Path(source_root).resolve()) if source_root else ""
    for key, leaf in (
        ("FLAGGEMS_CACHE_DIR", "flaggems"),
        ("TRITON_CACHE_DIR", "triton"),
        ("XDG_CACHE_HOME", "xdg"),
    ):
        env[key] = str(output / "cache" / leaf)


class ScopedRoutingAdapter:
    """Context-manager wrapper for scoped routing helpers with exit metadata."""

    def __init__(self, routing, metadata=None):
        self.routing = routing
        self._metadata = dict(metadata or {})

    def __enter__(self):
        self.routing.install()
        return self

    def __exit__(self, *exc):
        self.routing.close()

    def metadata(self):
        return dict(self.routing.record(), **self._metadata)
