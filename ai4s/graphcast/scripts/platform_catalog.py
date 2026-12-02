"""Public launch catalog and CPU-only previews of the selected operator policy."""
import hashlib
import json
from pathlib import Path
import re
import sys

from training.training_platform import PLATFORMS


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
from graphcast_operator_config import resolve_operator_selection

CATALOG = json.loads((ROOT / "configs/platforms.json").read_text())
MODEL_NAMES = {alias.lower(): name for name, spec in CATALOG["models"].items()
               for alias in (name, *spec.get("aliases", ()))}


def resolve_hardware(*selectors):
    """Merge compatible family and exact-model declarations from the CLI and settings."""
    platform = model = None
    for value in filter(None, selectors):
        key = value.strip().lower()
        exact = MODEL_NAMES.get(key)
        family = CATALOG["models"][exact]["platform"] if exact else key
        if family not in PLATFORMS:
            raise ValueError(f"unknown platform or model {value!r}")
        if (platform and platform != family) or (model and exact and model != exact):
            raise ValueError(f"conflicting hardware selections: {model or platform} and {value}")
        platform, model = family, exact or model
    return platform, model


def task_settings(task, platform=None):
    """Overlay only this task's platform settings on its common defaults."""
    row = CATALOG["platforms"].get(platform, {})
    return {**CATALOG[task], **row.get(task, {})}


def platform_for_backend(vendor):
    vendor = vendor.strip().lower()
    return next((name for name, fields in PLATFORMS.items()
                 if vendor == fields[1] or vendor in CATALOG["platforms"][name]["backend_aliases"]), None)


def default_operator_config(task, platform=None, *, model=None, mode=None):
    common = task_settings(task, platform)["operator_config"]
    if task == "inference" and model:
        overrides = CATALOG["models"][model].get("inference_operator_configs", {})
        return ROOT / overrides.get(mode, common)
    return ROOT / common


def training_recipes():
    recipes = {}
    for platform in CATALOG["platforms"]:
        for name, recipe in task_settings("training", platform).get("recipes", {}).items():
            if name in recipes:
                raise ValueError(f"duplicate training recipe: {name}")
            recipes[name] = recipe
    return recipes


def training_recipe_for_mode(model, mode):
    recipes = CATALOG["models"].get(model, {}).get("training_recipes")
    if recipes is None:
        return None
    if mode not in recipes:
        raise ValueError(f"{model} has no default recipe for {mode}; configured: {', '.join(recipes)}")
    return recipes[mode]


def training_cli_modes():
    modes = {}
    for platform in CATALOG["platforms"]:
        settings = task_settings("training", platform)
        modes.update(settings["modes"])
        for recipe in settings.get("recipes", {}).values():
            modes.update(recipe["modes"])
    return tuple(mode for mode in modes if mode != "resume")  # selected by --resume-checkpoint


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
    if path.resolve() in (default_operator_config("training"), default_operator_config("inference"),
                ROOT / "configs/flaggems/graphcast_training_full.yaml",
                ROOT / "configs/flaggems/graphcast_rollout.yaml",
                ROOT / "configs/flaggems/810e_np26_inference.yaml"):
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
        vendor = PLATFORMS[platform][1]
    row = CATALOG["platforms"].get(platform, {})
    profile = plan.get("training_profile", {})
    policy = plan.get("operator_policy", {})
    settings = task_settings(task, platform)
    available = settings.get("recipes", {}) if task == "training" else {}
    recipe = available.get(profile.get("name"), {})
    backend = plan["requested_backend"].strip().lower()
    result = dict(platform=platform, model=plan.get("hardware_model") or recipe.get("model", row.get("model") if selected_platform else None),
                  recipe=profile.get("name"), available_recipes=list(available),
                  supported_modes=list(recipe.get("modes", settings["modes"])),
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
        default_mode = plan.get("mode")
        if task == "inference" and default_mode == "rollout" and plan.get("requested_precision") != "tf32":
            default_mode = None
        if (not policy and not plan.get("operator_config_overridden")
                and path == default_operator_config(task, platform, model=plan.get("hardware_model"), mode=default_mode)):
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
        result.update(requested_operators=None, unresolved_reason=str(exc))
    return result
