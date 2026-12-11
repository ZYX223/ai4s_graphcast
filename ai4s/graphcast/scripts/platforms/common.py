"""Shared device properties and isolated caches. No accelerator imports."""
import json
from pathlib import Path
from typing import NamedTuple


class Hardware(NamedTuple):
    device: str
    vendor: str
    label: str
    visibility: str
    allocator: str


CONFIGS = Path(__file__).resolve().parents[2] / "configs"
CATALOG = json.loads((CONFIGS / "platforms.json").read_text())
RECIPES = CATALOG["recipes"]
# The two tasks share field names but can select different operator implementations.
for task, recipes in RECIPES.items():
    shared = recipes["standard"]
    shared["operators"] = json.loads((CONFIGS.parent / shared["policy"]).read_text())[task]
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
    for key, leaf in (("FLAGGEMS_CACHE_DIR", "flaggems"), ("TRITON_CACHE_DIR", "triton"), ("XDG_CACHE_HOME", "xdg")):
        env[key] = str(output / "cache" / leaf)
