"""Public launch catalog and CPU-only previews of the selected operator policy."""
import hashlib
import json
from pathlib import Path
import re
import sys

from platforms.common import (
    BACKEND_FAMILIES, CATALOG, MODEL_NAMES, PLATFORMS, RECIPES, ROLLOUT_BACKENDS, canonical_model,
)
from platforms.rollout import COMPARISON_CONFIGS


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
from graphcast_operator_config import resolve_operator_selection


def family_model(platform):
    """Legacy family fallback for rollout and reporting. Never opt training into a recipe."""
    return CATALOG["platforms"].get(platform, {}).get("model")


def operator_backend(model, override=None):
    """An exact model supplies the default. Family-only launches keep Native."""
    return override or (CATALOG["models"][model]["backend"] if model else "native")


def resolve_hardware(*selectors):
    """Merge compatible family and exact-model declarations from the CLI and settings."""
    platform = model = None
    for value in filter(None, selectors):
        exact = canonical_model(value)
        family = CATALOG["models"][exact]["platform"] if exact else value.strip().lower()
        if family not in PLATFORMS:
            raise ValueError(f"unknown platform or model {value!r}")
        if (platform and platform != family) or (model and exact and model != exact):
            raise ValueError(f"conflicting hardware selections: {model or platform} and {value}")
        platform, model = family, exact or model
    return platform, model


def model_recipe(task, model):
    """Resolve the exact model's default; family-only launches use the shared recipe."""
    name = CATALOG["models"][model][{"training": "train", "inference": "infer"}[task]] if model else "standard"
    recipe = RECIPES[task].get(name)
    if recipe is None or recipe.get("model", model) != model:
        raise ValueError(f"{model} has an invalid default {task} recipe: {name}")
    return name


def task_settings(task, platform=None, *, model=None):
    recipe = RECIPES[task][model_recipe(task, model)]
    return {**recipe, **recipe.get("platforms", {}).get(platform, {})}


def platform_for_backend(vendor):
    return BACKEND_FAMILIES.get(vendor.strip().lower())


def default_operator_config(task, platform=None, *, model=None, mode=None, precision=None):
    operators = task_settings(task, platform, model=model if task == "inference" else None)["operators"]
    if task == "inference" and mode == "rollout" and model and operator_backend(model) == "flaggems":
        if precision in (None, "tf32"):
            return ROOT / operators["rollout_tf32_list"]
    return ROOT / operators.get("by_mode", {}).get(mode, operators["list"])


def training_recipes(platform=None):
    return {name: recipe for name, recipe in RECIPES["training"].items()
            if name != "standard" and (platform is None or
                CATALOG["models"][recipe["model"]]["platform"] == platform)}


def training_recipe_for_mode(model, mode):
    name = model_recipe("training", model)
    if name == "standard":
        return None
    modes = RECIPES["training"][name]["modes"]
    if mode not in modes:
        raise ValueError(f"{model} has no default recipe for {mode}; configured: {', '.join(modes)}")
    return name


def training_cli_modes():
    return tuple(dict.fromkeys(mode for recipe in RECIPES["training"].values()
                               for mode in recipe["modes"] if mode != "resume"))


def automatic_training_policy(platform):
    path = task_settings("training", platform).get("operator_policy")
    if path:
        return json.loads((ROOT / path).read_text())[platform]
    return None


def _bundled_lists(text):
    """The shipped YAML uses only block mappings, plain scalar values and lists."""
    lines = [line.partition("#")[0].rstrip() for line in text.splitlines()]
    lines = [line for line in lines if line.strip()]
    data = {}
    stack = [(-1, data)]
    for index, line in enumerate(lines):
        match = re.fullmatch(r"( *)(?:(\w+):(?: (\w+))?|- (\w+))", line)
        if not match:
            raise ValueError("unsupported syntax in bundled operator config")
        spaces, key, value, item = match.groups()
        level = len(spaces)
        while stack[-1][0] >= level:
            stack.pop()
        parent = stack[-1][1]
        if item and isinstance(parent, list):
            parent.append(item)
        elif key and isinstance(parent, dict):
            if value:
                parent[key] = int(value) if key == "version" else value
            else:
                next_line = lines[index + 1] if index + 1 < len(lines) else ""
                parent[key] = [] if next_line.startswith(spaces + "  - ") else {}
                stack.append((level, parent[key]))
        else:
            raise ValueError("unexpected nesting in bundled operator config")
    return data


def operator_selection_from_file(path, vendor, *, expected_sha256=None):
    content = path.read_bytes()
    if expected_sha256 is not None and hashlib.sha256(content).hexdigest() != expected_sha256:
        raise ValueError(f"operator config SHA256 mismatch: {path}")
    text = content.decode("utf-8")
    bundled = (default_operator_config("training"), default_operator_config("inference"),
               ROOT / "configs/operators/policies/training/graphcast_training_full.yaml",
               ROOT / RECIPES["inference"]["standard"]["operators"]["rollout_tf32_list"],
               *COMPARISON_CONFIGS)
    if path.resolve() in {item.resolve() for item in bundled}:
        data = _bundled_lists(text)
    else:
        try:
            data = json.loads(text)
        except ValueError:
            try:
                import yaml
            except ImportError:
                raise ValueError("custom YAML preview requires PyYAML") from None
            try:
                data = yaml.safe_load(text)
            except yaml.YAMLError as error:
                raise ValueError(str(error)) from error
    return resolve_operator_selection(data, vendor)


def operators_from_file(path, vendor, *, expected_sha256=None):
    return list(operator_selection_from_file(path, vendor, expected_sha256=expected_sha256).requested)


def platform_selection(task, plan, *, selected_platform):
    """Describe the resolved launch contract. Never query hardware or import the model."""
    env = plan["environment"]
    vendor = env["GRAPHCAST_BACKEND"].strip().lower()
    platform = selected_platform or platform_for_backend(vendor)
    if platform:
        vendor = PLATFORMS[platform].vendor
    profile = plan.get("training_profile", {})
    policy = plan.get("operator_policy", {})
    backend = plan["requested_backend"].strip().lower()
    model = plan.get("hardware_model") or family_model(selected_platform)
    name = (profile.get("name", "standard") if task == "training"
            else model_recipe(task, plan.get("hardware_model")))
    settings = task_settings(task, platform, model=plan.get("hardware_model") if task == "inference" else None)
    available = training_recipes(platform) if task == "training" else RECIPES[task]
    recipe = available[name] if profile else settings
    result = dict(platform=platform, model=model, mode=plan["mode"], recipe=name,
                  available_recipes=list(available), supported_modes=list(recipe["modes"]),
                  workload=recipe["workload"], policy_file=settings["operator_policy"] if policy else recipe["policy"],
                  adapters=profile.get("adapters", policy.get("adapters", [])),
                  operator_policy=backend, operator_config=None, requested_operators=[],
                  hardware_verified=False, actual_coverage="unverified")
    if backend != "flaggems":
        if backend != "native":
            result.update(supported_modes=[], requested_operators=None,
                          unresolved_reason="no operator integration for this execution mode")
        return result
    if policy:
        declared = automatic_training_policy(platform)
        result["scoped_operators"] = declared.get("scoped_operators", {})
    elif profile.get("scoped_operators"):
        result["scoped_operators"] = profile["scoped_operators"]
    if profile or policy:
        result["source_manifest_sha256"] = (profile.get("accepted_source_manifest_sha256")
                                            or policy.get("source_manifest_sha256"))
    explicit = [op.strip() for op in env["GRAPHCAST_FLAGGEMS_OPS"].split(",") if op.strip()]
    config = env["GRAPHCAST_FLAGGEMS_CONFIG"]
    result["operator_config"] = config
    if profile or policy:
        result["operator_policy"] = (profile or policy)["name"]
    elif explicit:
        result["operator_policy"] = "explicit-operators"
    else:
        result["operator_policy"] = "custom-config"
    if explicit:
        result["requested_operators"] = list(dict.fromkeys(explicit))
        if task == "inference":
            from inference.operator_sources import expected_sources
            if plan.get("mode") == "rollout":
                result["required_observed_operators"] = result["requested_operators"]
            result["operator_sources"] = expected_sources(result["requested_operators"], vendor=vendor)
        return result
    try:
        path = Path(config).expanduser()
        if task == "inference":
            path = ROOT / path
        path = path.resolve()
        result["operator_config"] = str(path)
        if (not policy and not plan.get("operator_config_overridden")
                and path == default_operator_config(task, platform, model=plan.get("hardware_model"), mode=plan.get("mode"),
                                                    precision=plan.get("requested_precision"))):
            result["operator_policy"] = task + "-default"
        known_vendor = vendor if platform or vendor == "cpu" else None
        selection = operator_selection_from_file(path, known_vendor)
        result["requested_operators"] = list(selection.requested)
        if task == "inference":
            from inference.operator_sources import expected_sources
            if plan.get("mode") == "rollout":
                result["required_observed_operators"] = list(selection.required_observed)
                if selection.historical_observed:
                    result["historical_observed_operators"] = list(selection.historical_observed)
            result["operator_sources"] = expected_sources(
                result["requested_operators"], env.get("GRAPHCAST_INFERENCE_SOURCE_PROFILE"), vendor=vendor)
            result["operator_config_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    except (OSError, ValueError, RuntimeError) as exc:
        if task == "inference" and env.get("GRAPHCAST_INFERENCE_SOURCE_PROFILE"):
            raise
        result.update(requested_operators=None, unresolved_reason=str(exc))
    return result
