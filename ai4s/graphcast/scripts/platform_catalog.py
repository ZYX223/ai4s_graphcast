"""Public launch catalog and CPU-only previews of the selected operator policy."""
import hashlib
import json
from pathlib import Path
import re

from training.training_platform import PLATFORMS


ROOT = Path(__file__).resolve().parents[1]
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


def operators_from_file(path, vendor, *, expected_sha256=None):
    content = path.read_bytes()
    if expected_sha256 is not None and hashlib.sha256(content).hexdigest() != expected_sha256:
        raise ValueError(f"operator config SHA256 mismatch: {path}")
    text = content.decode("utf-8")
    if path in (default_operator_config("inference"),
                ROOT / "configs/flaggems/graphcast_rollout.yaml", ROOT / "configs/flaggems/810e_rollout.yaml",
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
    if not isinstance(data, dict):
        raise ValueError("operator profile must be a mapping")
    if data.get("version") == 1:
        variants = data.get("platform_ops", {})
        if not isinstance(variants, dict):
            raise ValueError("invalid platform operator lists")
        if vendor is None and variants:
            raise ValueError("backend selection is deferred to the worker")
        ops = variants.get(vendor, data.get("default_ops"))
        excluded = {}
    elif data.get("version") == 2:
        excluded = data.get("exclude_ops_by_backend", {})
        if vendor is None and excluded:
            raise ValueError("backend selection is deferred to the worker")
        ops = data.get("ops")
    else:
        raise ValueError("unsupported operator profile version")
    if not isinstance(ops, list) or not ops or not all(isinstance(op, str) and op.strip() for op in ops):
        raise ValueError("expected a nonempty operator list")
    ordered = dict.fromkeys(op.strip() for op in ops)
    if not isinstance(excluded, dict):
        raise ValueError("invalid backend exclusions")
    for name, names in excluded.items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError("invalid backend name in exclusions")
        if not isinstance(names, list) or any(not isinstance(op, str) or op.strip() not in ordered for op in names):
            raise ValueError("invalid excluded operator")
    omit = {op.strip() for op in excluded.get(vendor, [])}
    operators = [op for op in ordered if op not in omit]
    if not operators:
        raise ValueError("empty operator list after exclusions")
    return operators


def platform_selection(task, plan, *, selected_platform):
    """Describe the resolved launch contract. Never query hardware or import the model."""
    env = plan["environment"]
    vendor = env["GRAPHCAST_BACKEND"].strip().lower()
    platform = selected_platform or platform_for_backend(vendor)
    if platform:
        vendor = PLATFORMS[platform][1]
    row = CATALOG["platforms"].get(platform, {})
    settings = task_settings(task, platform)
    backend = plan["requested_backend"].strip().lower()
    result = dict(platform=platform, model=plan.get("hardware_model") or (row.get("model") if selected_platform else None),
                  recipe=None, available_recipes=[], supported_modes=list(settings["modes"]), adapters=[],
                  operator_policy=backend, operator_config=None, requested_operators=[],
                  hardware_verified=False, actual_coverage="unverified")
    if backend != "flaggems":
        if backend != "native":
            result.update(supported_modes=[], requested_operators=None,
                          unresolved_reason="no operator integration for this execution mode")
        return result
    explicit = [op.strip() for op in env["GRAPHCAST_FLAGGEMS_OPS"].split(",") if op.strip()]
    config = env["GRAPHCAST_FLAGGEMS_CONFIG"]
    result["operator_config"] = config
    if explicit:
        result["operator_policy"] = "explicit-operators"
    else:
        result["operator_policy"] = "custom-config"
    if explicit:
        result["requested_operators"] = list(dict.fromkeys(explicit))
        if task == "inference":
            from inference.operator_sources import expected_sources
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
        if (not plan.get("operator_config_overridden")
                and path == default_operator_config(task, platform, model=plan.get("hardware_model"), mode=default_mode)):
            result["operator_policy"] = task + "-default"
        known_vendor = vendor if platform or vendor == "cpu" else None
        result["requested_operators"] = operators_from_file(path, known_vendor)
        if task == "inference":
            from inference.operator_sources import expected_sources
            result["operator_sources"] = expected_sources(
                result["requested_operators"], env.get("GRAPHCAST_INFERENCE_SOURCE_PROFILE"), vendor=vendor)
            result["operator_config_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    except (OSError, ValueError, RuntimeError) as exc:
        result.update(requested_operators=None, unresolved_reason=str(exc))
    return result
