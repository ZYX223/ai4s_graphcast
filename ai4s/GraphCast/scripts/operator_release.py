"""Lightweight operator selection metadata and Git provenance recording (standard library only)."""

from __future__ import annotations

import hashlib
import json
import subprocess
from functools import cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def checksum(content):
    return hashlib.sha256(content).hexdigest()


def fingerprint(value):
    return checksum(json.dumps(value, sort_keys=True, separators=(",", ":")).encode())


def training_source_digest(*, adapters=False):
    # Offline report code and inference collectors do not execute in the Native worker.
    engine = ROOT / "scripts/training"
    sources = [
        engine / name
        for name in (
            "run_official_epoch_training.py",
            "matrix_diagnostics.py",
            "official_epoch_training_file_validation.py",
            "training_support.py",
        )
    ]
    sources.extend(engine.glob("epoch_*.py"))
    sources.extend(
        p
        for p in (ROOT / "src/graphcast_compat").glob("*.py")
        if "inference" not in p.name and not p.name.endswith("_coverage.py")
    )
    sources.append(ROOT / "src/graphcast_compat/assets/google_mesh6_vertices.npy")
    if adapters:
        sources.extend(
            p
            for p in (ROOT / "scripts/platforms").glob("*.py")
            if p.name not in {"rollout.py", "ppu_devices.py"}
        )
        sources.extend([engine / "pinned_formal38.py", ROOT / "src/graphcast_operator_config.py"])
    return fingerprint({str(p.relative_to(ROOT)): checksum(p.read_bytes()) for p in sources})


def release_identity(release):
    source = release["public_sources"]
    return {
        "selection_sha256": release["selection_sha256"],
        "commit": source["commit"],
        "package_sha256": source["package_sha256"],
    }


def matches_pin(identity, key):
    pinned = public_sources(key)
    return bool(identity and identity.get("selection_sha256")) and all(
        identity.get(k) == pinned[k] for k in ("commit", "package_sha256")
    )


def release_selection(task, plan, selection):
    env = plan["environment"]
    backend = plan["requested_backend"]
    identity = {
        "task": task,
        "mode": plan["mode"],
        "model": selection["model"],
        "platform": selection["platform"],
        "backend": backend,
        "recipe": None if selection["recipe"] == "standard" else selection["recipe"],
        "precision": plan.get("requested_precision"),
        "variant": env.get("GRAPHCAST_FLAGGEMS_VARIANT") if backend == "flaggems" else None,
        "operators": selection["requested_operators"],
        "adapters": selection.get("adapters", []),
        "scoped": selection.get("scoped_operators", {}),
        "runtime_policy": plan.get("operator_policy_sha256"),
    }
    if "operator_config_sha256" in selection:
        identity["yaml_sha256"] = selection["operator_config_sha256"]
    if task == "training" and backend == "flaggems":
        if plan["mode"] == "coverage":
            identity["mode"] = "train"
        identity.update(
            execution=plan["execution"],
            activation=plan.get("activation_policy"),
            schedule=plan["schedule_digest"],
            source=training_source_digest(adapters=True),
        )
    if task == "inference":
        # Instrumentation changes the run mode, not the operator selection.
        identity["mode"] = "rollout"
        identity["model_routes"] = [plan["rollout_route"]] if plan.get("rollout_route") else []
        identity["gather"] = env["GRAPHCAST_GATHER_MODE"]
        identity["execution"] = plan["rollout_execution"]
        identity["fusions"] = env["GRAPHCAST_ROLLOUT_FUSIONS"]
        identity["fuse_residual"] = env[
            "GRAPHCAST_FUSE_POST_LAYER_NORM_RESIDUAL"
        ].strip().lower() in ("1", "on", "yes", "true")
    return {
        "selection_sha256": fingerprint(identity),
        "task": task,
        "mode": plan["mode"],
        "platform": selection["platform"],
        "model": selection["model"],
        "backend": backend,
        "recipe": selection["recipe"],
        "yaml_sha256": identity.get("yaml_sha256"),
    }


def git_checkout(directory, *, marker=None):
    """Record Git commit and dirty state when directory is a Git checkout."""
    path = Path(directory)
    if not path.is_dir():
        return {"commit": None, "modified": None}

    def git(*args):
        return subprocess.run(
            ["git", "-C", str(path), *args], capture_output=True, text=True, check=True, timeout=10
        ).stdout.strip()

    try:
        if marker is not None:
            git("ls-files", "--error-unmatch", "--", marker)
        return {
            "commit": git("rev-parse", "HEAD"),
            "modified": bool(git("status", "--porcelain", "--", ".")),
        }
    except (OSError, subprocess.SubprocessError):
        return {"commit": None, "modified": None}


def graphcast_checkout():
    """Record a commit only if this really is a GraphCast checkout."""
    return git_checkout(ROOT, marker="README.md")


@cache
def source_catalog():
    return json.loads((ROOT / "configs/operators/sources.json").read_text())


def public_sources(key):
    pins = source_catalog()
    commit = pins["flaggems"].get(key)
    if not commit:
        raise ValueError(f"missing FlagGems source lock for {key}")
    group = pins["source_layers"][commit]
    urls = pins["repositories"]
    result = {
        "key": key,
        "package_sha256": group["package_sha256"],
        "repository": urls["fork"],
        "commit": commit,
        "base": {"repository": urls["official"], "commit": group["base"]},
        "overrides": [
            {
                "repository": urls["fork" if rev == commit else "official"],
                "commit": rev,
                "files": paths,
            }
            for rev, paths in group["overrides"].items()
        ],
    }

    if group.get("export_commit"):
        result["export_commit"] = True
    return result


def display_path(path):
    if not path:
        return None
    path = (ROOT / path).resolve()
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def _bindings(result, selection, policy, model_policy, source):
    """Resolve declared routes only. Device coverage requires a separate trace."""
    from platforms.common import STANDARD

    files = {**STANDARD["files"], **model_policy["files"]}

    def op(name):
        if name not in files:
            raise ValueError(f"missing operator source for {selection['model']}/{name}")
        binding = source(files[name])
        if upstream := model_policy.get("upstream_functions", {}).get(name):
            binding["upstream_function"] = upstream
        if delegates := model_policy.get("delegates", {}).get(name):
            binding["delegates_to"] = {symbol: source(file) for symbol, file in delegates.items()}
        if (
            name == "native_layer_norm"
            and "layer_norm" in files
            and files[name].endswith("/native_layer_norm.py")
        ):
            binding["delegates_to"] = {"layer_norm": source(files["layer_norm"])}
        for kind, guards in policy.get("guards", {}).get(files[name], {}).items():
            binding[kind] = [dict(guard, source=source(files[name])) for guard in guards]
        return binding

    ops = result["ops"] = {name: op(name) for name in result["requested"]}
    for route in model_policy.get("native_routes", []):
        for name, target in route["targets"].items():
            guard = {k: v for k, v in route.items() if k not in ("targets", "file")}
            guard["target"] = target
            guard["source"] = source(route.get("file", files[name]))
            ops[name].setdefault("native_routes", []).append(guard)
    for adapter in selection.get("adapters", ()):
        if adapter in policy.get("scopes", {}):
            calls = {**policy["scopes"][adapter], **model_policy.get("scopes", {}).get(adapter, {})}
            result.setdefault("scoped_ops", {})[adapter] = {
                "ops": {call: {name: op(name) for name in names} for call, names in calls.items()},
                "outside_guard": "original dispatch",
            }
            if paths := policy.get("scope_files", {}).get(adapter):
                result["scoped_ops"][adapter]["adapter_sources"] = [source(path) for path in paths]


def preview_operators(task, plan, selection):
    """Expose configured sources and routing decisions without claiming device execution."""
    release = plan["operator_release"]
    public = release.get("public_sources") or {}
    config = selection["operator_config"]
    from platform_catalog import model_operators, task_settings

    exact = plan.get("hardware_model") if task == "inference" else None
    policy = task_settings(task, selection.get("platform"), model=exact)["operators"]
    result = {
        "list": display_path(config),
        "sources": "configs/operators/sources.json" if public else None,
        "repository": public.get("repository"),
        "commit": public.get("commit"),
        "requested": list(selection.get("requested_operators") or ()),
        "ops": {},
        "fusions": {},
    }
    if selection.get("runtime_quirks"):
        result["runtime_quirks"] = dict(selection["runtime_quirks"])
    if release["backend"] != "flaggems":
        return result
    profile = plan.get("training_profile", {})
    for field in ("native_cases", "native_dw"):
        if field in profile:
            result[field] = profile[field]
    layers = {path: layer for layer in public.get("overrides", ()) for path in layer["files"]}

    def model_source(path):
        local = ROOT / path.removeprefix("ai4s/GraphCast/")
        checkout = release["graphcast"]
        return {
            "origin": "graphcast",
            "repository": pins["repositories"]["graphcast"],
            "commit": checkout["commit"],
            "modified": checkout["modified"],
            "file": path,
            "sha256": checksum(local.read_bytes()),
        }

    def source(path):
        if not path or not public:
            return None
        if path.startswith("ai4s/GraphCast/"):
            return model_source(path)
        layer = layers.get(path, public["base"])
        return {
            "origin": "official" if layer["repository"] == public["base"]["repository"] else "fork",
            "repository": layer["repository"],
            "commit": layer["commit"],
            "file": path,
        }

    pins = source_catalog()
    model_policy = {}
    if public:
        model_policy = model_operators(selection["model"], task)
        if model_policy.get("extra_groups"):
            result["extra_groups"] = model_policy["extra_groups"]
        _bindings(result, selection, policy, model_policy, source)
        if task == "training":
            from platforms.adapters import matrix_backend

            backend = matrix_backend(selection["platform"])
            if backend:
                backend.describe_routes(result["ops"], result, model_source)
    fusions = policy.get("fusions") or {}
    if task == "training":
        from training.epoch_arguments import use_mesh_gather_add

        fusions = {**fusions, **model_policy.get("fusions", {})}
        variant = plan.get("activation_policy", {}).get("variant")
        if not use_mesh_gather_add(
            variant, plan["execution"]["mesh_edge_input_projection"], plan["environment"]
        ):
            fusions.pop("gather_add_add")
    for name, route in fusions.items():
        if "adapter" in route and route["adapter"] not in selection.get("adapters", ()):
            continue
        env = route.get("enable_env")
        enabled = not env or plan["environment"].get(env, "").lower() in ("true", "on", "yes", "1")
        if task == "inference" and not env:
            enabled = name in plan["environment"]["GRAPHCAST_ROLLOUT_FUSIONS"].split(",")
        model = model_source(route["model_file"])
        model["callsite"] = route["callsite"]
        common = source(route.get("file"))
        vendor_file = route.get("vendor_file")
        implementation = source(vendor_file) or common
        result["fusions"][name] = {
            "enabled": enabled,
            "model": model,
            "implementation": implementation,
        }
        if env:
            result["fusions"][name]["enable_env"] = env
        if vendor_file and common and implementation != common:
            result["fusions"][name]["fallback"] = common
    return result


def bind_release(task, plan, *, selected_platform, dry_run):
    """Resolve one operator selection for both preview and execution."""
    from platform_catalog import platform_selection
    from platforms.common import deployment_environment

    selection = platform_selection(task, plan, selected_platform=selected_platform)
    if reference := deployment_environment(selection["model"], task, plan["mode"]):
        plan["reference_environment"] = reference
    release = release_selection(task, plan, selection)
    release["graphcast"] = graphcast_checkout()
    plan["operator_release"] = release
    if release["backend"] == "flaggems":
        _bind_sources(plan, release, dry_run)
    if dry_run:
        selection["operators"] = preview_operators(task, plan, selection)
        plan["platform_selection"] = selection


def _bind_sources(plan, release, dry_run):
    """Require exact sources for registered runs. Previews may precede preparation."""
    from graphcast_operator_config import verify_package

    task = release["task"]
    env = plan["environment"]
    env["GRAPHCAST_FLAGGEMS_PACKAGE_SHA256"] = ""
    env["GRAPHCAST_OPERATOR_IDENTITY"] = ""
    if task == "inference":
        name = env["GRAPHCAST_INFERENCE_SOURCE_PROFILE"].lower()
    else:
        name = (plan.get("training_profile") or plan.get("operator_policy", {})).get("name")
    source = env.get("GRAPHCAST_FLAGGEMS_SOURCE_ROOT")
    if source:
        root = Path(source).resolve()
        if root.exists() or not dry_run:
            if not (root / "src/flag_gems/__init__.py").is_file():
                raise ValueError(
                    f"FlagGems source tree missing: {root / 'src/flag_gems/__init__.py'}"
                )
            release["source_root"] = str(root)
            release["source_checkout"] = git_checkout(root)
    if name:
        registered = release["public_sources"] = public_sources(f"{task}/{name}")
        expected = registered["package_sha256"]
        env["GRAPHCAST_FLAGGEMS_PACKAGE_SHA256"] = expected
        env["GRAPHCAST_OPERATOR_IDENTITY"] = json.dumps(release_identity(release))
        release["source_verification"] = "pending"
        if not dry_run or release.get("source_root"):
            verify_package(source, expected)
            release["source_verification"] = "verified"
