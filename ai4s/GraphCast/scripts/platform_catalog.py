"""Public launch catalog and CPU-only previews of the selected operator policy."""

import hashlib
import json
import re
import sys
from functools import cache
from pathlib import Path

from platforms.common import (
    BACKEND_FAMILIES,
    CATALOG,
    PLATFORMS,
    RECIPES,
    canonical_model,
    merge_settings,
    operator_document,
)
from platforms.common import (
    MODEL_NAMES as MODEL_NAMES,
)
from platforms.common import (
    ROLLOUT_BACKENDS as ROLLOUT_BACKENDS,
)

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
from graphcast_operator_config import (  # noqa: E402
    expand_operator_config,
    resolve_operator_selection,
)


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
    name = (
        CATALOG["models"][model][{"training": "train", "inference": "infer"}[task]]
        if model
        else "standard"
    )
    recipe = RECIPES[task].get(name)
    if recipe is None or recipe.get("model", model) != model:
        raise ValueError(f"{model} has an invalid default {task} recipe: {name}")
    return name


def task_settings(task, platform=None, *, model=None):
    recipe = RECIPES[task][model_recipe(task, model)]
    override = recipe.get("platforms", {}).get(platform, {})
    merged = {**recipe, **override}
    if isinstance(recipe.get("operators"), dict) and isinstance(override.get("operators"), dict):
        merged["operators"] = merge_settings(recipe["operators"], override["operators"])
    if task == "inference" and model:
        operators = merged["operators"]
        configured = model_operators(model, task).get("fusions", {})
        merged["operators"] = dict(
            operators,
            fusions={
                name: {**operators["fusions"][name], **options}
                for name, options in configured.items()
            },
        )
    return merged


def platform_for_backend(vendor):
    return BACKEND_FAMILIES.get(vendor.strip().lower())


def default_operator_config(task, platform=None, *, model=None, mode=None, precision=None):
    operators = task_settings(task, platform, model=model if task == "inference" else None)[
        "operators"
    ]
    if (
        task == "inference"
        and mode in ("rollout", "coverage")
        and model
        and operator_backend(model) == "flaggems"
    ):
        if precision in (None, "tf32"):
            return ROOT / operators["rollout_tf32_list"]
    return ROOT / operators.get("by_mode", {}).get(mode, operators["list"])


def training_recipes(platform=None):
    return {
        name: recipe
        for name, recipe in RECIPES["training"].items()
        if name != "standard"
        and (platform is None or CATALOG["models"][recipe["model"]]["platform"] == platform)
    }


def training_recipe_for_mode(model, mode):
    name = model_recipe("training", model)
    if name == "standard":
        return None
    modes = RECIPES["training"][name]["modes"]
    if mode not in modes:
        raise ValueError(
            f"{model} has no default recipe for {mode}; configured: {', '.join(modes)}"
        )
    return name


def training_cli_modes():
    return tuple(
        dict.fromkeys(
            mode
            for recipe in RECIPES["training"].values()
            for mode in recipe["modes"]
            if mode != "resume"
        )
    )


def standard_training_modes(platform, backend):
    standard = RECIPES["training"]["standard"]
    settings = standard["platforms"].get(platform, {})
    return settings["modes"] if backend in settings else standard["modes"]


def model_operators(model, task):
    """Each accelerator has one operator policy per task."""
    doc = operator_document(model)
    if task == "training" and doc:
        return _training_policy(doc, model)
    return doc.get(task, {})


def _training_policy(doc, model):
    if set(doc) != {"training", "inference"}:
        raise ValueError(f"unsupported training policy keys in {model}")
    policy = dict(doc["training"])
    allowed = {
        "name",
        "device_name",
        "environment",
        "adapters",
        "scoped_operators",
        "native_cases",
        "native_dw",
        "files",
        "native_routes",
        "upstream_functions",
        "delegates",
        "extra_groups",
        "legacy_list",
        "fusions",
        "scopes",
    }
    unknown = set(policy) - allowed
    if unknown:
        raise ValueError(f"unsupported training policy keys in {model}: {sorted(unknown)}")
    policy["operator_config"] = RECIPES["training"]["standard"]["operators"]["full_list"]
    return policy


def automatic_training_policy(platform):
    if task_settings("training", platform).get("operator_policy"):
        return model_operators(family_model(platform), "training")
    return None


def _bundled_lists(text):
    """The shipped YAML uses only block mappings, plain scalar values and lists."""
    lines = [line.partition("#")[0].rstrip() for line in text.splitlines()]
    lines = [line for line in lines if line.strip()]
    data = {}
    stack = [(-1, data)]
    for index, line in enumerate(lines):
        match = re.fullmatch(r"( *)(?:(\w+):(?: ([\w./-]+))?|- (\w+))", line)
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


def _bundled_yaml(path):
    return path.suffix == ".yaml" and path.resolve().is_relative_to(
        ROOT / "configs/operators/policies"
    )


@cache
def _read_bundled_yaml(path):
    # The launcher selects operators and fingerprints the same bytes.
    raw = path.read_bytes()
    return _bundled_lists(raw.decode("utf-8")), hashlib.sha256(raw).hexdigest()


def _operator_digest(path):
    if _bundled_yaml(path):
        return _read_bundled_yaml(path)[1]
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_operator_doc(path):
    if _bundled_yaml(path):
        return _read_bundled_yaml(path)[0]
    text = path.read_text(encoding="utf-8")
    try:
        return json.loads(text)
    except ValueError:
        try:
            import yaml
        except ImportError:
            raise ValueError("custom YAML preview requires PyYAML") from None
        try:
            return yaml.safe_load(text)
        except yaml.YAMLError as error:
            raise ValueError(str(error)) from error


def operator_selection_from_file(path, vendor):
    data = expand_operator_config(
        _load_operator_doc(path), path.resolve().parent, _load_operator_doc
    )
    return resolve_operator_selection(data, vendor)


def operators_from_file(path, vendor):
    return list(operator_selection_from_file(path, vendor).requested)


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
    name = (
        profile.get("name", "standard")
        if task == "training"
        else model_recipe(task, plan.get("hardware_model"))
    )
    settings = task_settings(
        task, platform, model=plan.get("hardware_model") if task == "inference" else None
    )
    available = training_recipes(platform) if task == "training" else RECIPES[task]
    recipe = available[name] if profile else settings
    policy_file = recipe.get("runtime_policy") or recipe.get("operators_policy")
    if policy or (task == "inference" and backend == "flaggems" and plan.get("hardware_model")):
        policy_file = CATALOG["models"][model].get("operators", policy_file)
    modes = (
        standard_training_modes(platform, backend)
        if task == "training" and not profile
        else recipe["modes"]
    )
    result = {
        "platform": platform,
        "model": model,
        "mode": plan["mode"],
        "recipe": name,
        "available_recipes": list(available),
        "supported_modes": list(modes),
        "workload": recipe["workload"],
        "policy_file": policy_file,
        "adapters": profile.get("adapters", policy.get("adapters", [])),
        "operator_policy": backend,
        "operator_config": None,
        "requested_operators": [],
        "hardware_verified": False,
        "actual_coverage": "unverified",
    }
    if backend != "flaggems":
        if backend != "native":
            result.update(
                supported_modes=[],
                requested_operators=None,
                unresolved_reason="no operator integration for this execution mode",
            )
        return result
    if policy:
        declared = automatic_training_policy(platform)
        result["scoped_operators"] = declared.get("scoped_operators", {})
    elif profile.get("scoped_operators"):
        result["scoped_operators"] = profile["scoped_operators"]
    explicit = [op.strip() for op in env["GRAPHCAST_FLAGGEMS_OPS"].split(",") if op.strip()]
    config = env["GRAPHCAST_FLAGGEMS_CONFIG"]
    result["operator_config"] = config
    if profile or policy:
        result["operator_policy"] = (profile or policy)["name"]
    elif explicit:
        result["operator_policy"] = "explicit-operators"
    else:
        result["operator_policy"] = "custom-config"
    if platform and CATALOG["platforms"][platform].get("runtime_quirks"):
        result["runtime_quirks"] = dict(CATALOG["platforms"][platform]["runtime_quirks"])
    if explicit:
        result["requested_operators"] = list(dict.fromkeys(explicit))
        if profile or Path(config).is_file():
            result["operator_config_sha256"] = _operator_digest(Path(config))
        if task == "inference":
            result["required_observed_operators"] = result["requested_operators"]
        return result
    try:
        path = Path(config).expanduser()
        if task == "inference":
            path = ROOT / path
        path = path.resolve()
        result["operator_config"] = str(path)
        if (
            not policy
            and path
            == default_operator_config(
                task,
                platform,
                model=plan.get("hardware_model"),
                mode=plan["mode"],
                precision=plan["requested_precision"],
            ).resolve()
        ):
            result["operator_policy"] = task + "-default"
        elif env.get("GRAPHCAST_INFERENCE_SOURCE_PROFILE"):
            result["operator_policy"] = "inference-comparison"
        known_vendor = vendor if platform or vendor == "cpu" else None
        selection = operator_selection_from_file(path, known_vendor)
        result["requested_operators"] = list(selection.requested)
        result["operator_config_sha256"] = _operator_digest(path)
        if task == "inference":
            result["required_observed_operators"] = list(selection.required_observed)
            if selection.historical_observed:
                result["historical_observed_operators"] = list(selection.historical_observed)
    except (OSError, ValueError, RuntimeError) as exc:
        if policy or env.get("GRAPHCAST_INFERENCE_SOURCE_PROFILE"):
            raise
        result.update(requested_operators=None, unresolved_reason=str(exc))
    return result
