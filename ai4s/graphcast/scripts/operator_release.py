"""Portable operator identities for both public launchers (standard library only)."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
from graphcast_operator_guard import verify_loaded_modules
from platforms.common import RECIPES
from training_source_catalog import pinned_runtime, training_manifest

LOCK_FORMAT = "graphcast.operator-lock.v1"


def checksum(content):
    return hashlib.sha256(content).hexdigest()


def fingerprint(value):
    return checksum(json.dumps(value, sort_keys=True, separators=(",", ":")).encode())


def training_sources(runtime):
    """Describe how to obtain sources from the same policy the worker enforces."""
    source = pinned_runtime(runtime)
    provenance = source.get("source_provenance", {})
    result = {"manifest_sha256": source.get("accepted_manifest_sha256", source.get("source_manifest_sha256"))}
    external = runtime.get("source_provenance", {})
    if "lock" in external:
        result["external_lock"] = external
    if "diagnostic_source" in runtime:
        result.update(requires_diagnostic_runtime=True, diagnostic_source=runtime["diagnostic_source"])
    if "base" in provenance:
        layers = [provenance["base"], *provenance["overlays"]]
        return dict(result, kind="pinned_git", repositories=[
            {k: layer[k] for k in ("repository", "commit", "snapshot", "manifest") if k in layer}
            for layer in layers])
    if "lock" in provenance:
        return dict(result, kind="pinned_external_recipe", external_lock=provenance)
    result.update(kind="source_archive", archive_profile=runtime.get("archive_profile"))
    if "base_manifest_sha256" in runtime:
        result.update(parent_manifest_sha256=runtime["base_manifest_sha256"],
                      overlay={k: runtime[k] for k in ("repository", "commit", "snapshot")})
    if runtime.get("diagnostics"):
        result["requires_diagnostic_runtime"] = True
    return result


def release_selection(task, plan, selection):
    env = plan["environment"]
    source = plan.get("training_source", {"kind": "runtime_selected"})
    bindings = selection.get("operator_sources", {})
    if task == "inference" and bindings:
        from inference.operator_sources import source_availability
        source = {"kind": "inference_bindings", **source_availability(bindings)}
    backend = plan["requested_backend"]
    if backend == "native":
        source = {"kind": "native"}
    identity = dict(task=task, mode=plan["mode"], model=selection["model"], platform=selection["platform"],
                    # Lock format v1 recorded the shared recipe as null.
                    backend=backend, recipe=None if selection["recipe"] == "standard" else selection["recipe"], precision=plan.get("requested_precision"),
                    variant=env.get("GRAPHCAST_FLAGGEMS_VARIANT") if backend == "flaggems" else None,
                    operators=selection["requested_operators"], adapters=selection.get("adapters", []),
                    scoped=selection.get("scoped_operators", {}), runtime_policy=plan.get("operator_policy_sha256"))
    config = selection.get("operator_config")
    if config and Path(config).is_file():
        identity["yaml_sha256"] = checksum(Path(config).read_bytes())
    if bindings:
        identity["bindings"] = {
            name: [(ref.get("reference"), ref.get("path"), ref.get("sha256"))
                   for ref in [record, *record.get("implementation_files", [])]]
            for name, record in bindings.items()}
    if task == "inference":
        from platforms.rollout import ROUTE_FLAGS
        flags = ROUTE_FLAGS | {"--fuse-post-layer-norm-residual"}
        identity["model_routes"] = [arg for arg in plan["launch_command"] if arg in flags]
        identity["gather"] = env["GRAPHCAST_GATHER_MODE"]
        identity["fuse_residual"] = env["GRAPHCAST_FUSE_POST_LAYER_NORM_RESIDUAL"].strip().lower() in ("1", "on", "yes", "true")
    return {"selection_sha256": fingerprint(identity), "task": task, "mode": plan["mode"],
            "platform": selection["platform"], "model": selection["model"], "backend": backend,
            "recipe": selection["recipe"], "yaml_sha256": identity.get("yaml_sha256"), "source": source}


def graphcast_checkout():
    """Record a commit only if this really is a GraphCast checkout."""
    def git(*args):
        return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True,
                              check=True, timeout=10).stdout.strip()
    try:
        git("ls-files", "--error-unmatch", "--", "README.md")
        return {"commit": git("rev-parse", "HEAD"), "modified": bool(git("status", "--porcelain", "--", "."))}
    except (OSError, subprocess.SubprocessError):
        return {"commit": None, "modified": None}


def integration_digest(task):
    """Bind the common model, dispatchers and task-specific worker code to this release."""
    entry = {"training": "train.sh", "inference": "infer.sh"}[task]
    scripts = ROOT / "scripts"
    paths = {scripts / name for name in (entry, "launch_settings.py", "platform_catalog.py", "operator_release.py")}
    paths.update((ROOT / "configs/platforms.json", ROOT / "configs/operators/policies/standard.json"))
    paths.add(ROOT / "configs/operators/sources.json")
    paths.update((ROOT / "configs/operators/provenance").glob(task + "_*.json"))
    for recipe in RECIPES[task].values():
        paths.update(ROOT / recipe[key] for key in ("workload", "policy", "rollout_policy") if key in recipe)
    paths.update(scripts.glob("training_source_catalog.py"))
    if task == "inference":
        # The 810E inference tree is assembled from a training source recipe.
        paths.update((ROOT / "configs/operators/provenance").glob("training_sources.json"))
    paths.update((ROOT / "tools").glob("prepare_operator_sources.py"))
    paths.update((ROOT / "tools").glob("prepare_flaggems_runtime.py"))
    for directory in (ROOT / "src", scripts / "platforms", scripts / task):
        paths.update(directory.rglob("*.py"))
    return fingerprint({p.relative_to(ROOT).as_posix(): checksum(p.read_bytes()) for p in paths})


def source_files(root):
    package = root / "src/flag_gems/__init__.py"
    if not package.is_file():
        raise ValueError(f"FlagGems source tree missing: {package}")
    files = {}
    for base in (root / "src", root / "conf"):
        if base.is_symlink():
            raise ValueError(f"portable source needs regular directories: {base.name}")
        for path in base.rglob("*"):
            rel = path.relative_to(root)
            if path.is_symlink():
                raise ValueError(f"portable source needs regular files: {rel}")
            if "__pycache__" in rel.parts or path.suffix in (".pyc", ".pyo"):
                if path.is_file():
                    raise ValueError(f"remove bytecode from the portable source: {rel}")
                continue
            if path.is_file():
                files[rel.as_posix()] = checksum(path.read_bytes())
    for name in ("setup.py", "pyproject.toml"):
        path = root / name
        if path.is_symlink():
            raise ValueError(f"portable source needs regular files: {name}")
        if path.is_file():
            files[name] = checksum(path.read_bytes())
    return files


def verify_records(expected, actual, *, exact=True):
    names = expected.keys() | actual.keys() if exact else expected.keys()
    for name in sorted(names):
        if expected.get(name) != actual.get(name) or name not in actual:
            raise ValueError(f"operator source differs: {name}")


def verify_policy_files(root, release, selected, files):
    # Historical trusted manifests are independent of anything written on this machine.
    expected = release["source"].get("manifest_sha256")
    if expected:
        manifest = root / "retest-source-manifest.json"
        runtime = {}
        if not manifest.is_file() and release["source"].get("parent_manifest_sha256"):
            from training.training_profile import load_profile

            _, runtime = load_profile(selected["recipe"])
            if runtime.get("accepted_manifest"):
                manifest = ROOT / runtime["accepted_manifest"]
        raw = manifest.read_bytes()
        if runtime.get("accepted_manifest"):
            raw = training_manifest(raw, runtime)
        if checksum(raw) != expected:
            raise ValueError(f"operator source manifest differs: {manifest}")
        verify_records(json.loads(raw), files)
    for record in selected.get("operator_sources", {}).values():
        refs = list(record.get("implementation_files", ()))
        if record["status"] == "pinned":
            refs.append(record)
        for ref in refs:
            if ref.get("kind") == "graphcast_adapter":
                path = ROOT / ref["path"]
                if checksum(path.read_bytes()) != ref["sha256"]:
                    raise ValueError(f"GraphCast adapter differs: {path}")
            else:
                verify_records({ref["path"]: ref["sha256"]}, files, exact=False)


def save_new(path, payload):
    """Publish a complete lock only once, including on concurrent exports."""
    path = Path(path).resolve()
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        temporary.write_bytes(payload)
        try:
            os.link(temporary, path)
        except FileExistsError:
            raise ValueError(f"operator lock already exists: {path}") from None
    finally:
        temporary.unlink(missing_ok=True)


REFERENCE_FORMAT = "graphcast.reference.v1"


def public_sources(reference):
    pins = json.loads((ROOT / "configs/operators/sources.json").read_text())
    commit = pins["flaggems"][reference.relative_to(ROOT).as_posix()]
    group = pins["source_layers"][commit]
    urls = pins["repositories"]
    return {
        "repository": urls["fork"], "commit": commit,
        "base": {"repository": urls["official"], "commit": group["base"]},
        "overrides": [
            {"repository": urls["fork" if rev == commit else "official"], "commit": rev, "files": paths}
            for rev, paths in group["overrides"].items()
        ],
    }


def reference_path(task, selection):
    model = selection.get("model")
    if not model:
        return None
    policy = selection.get("operator_policy")
    if policy == "native":
        if model != "H100":
            return None
        name = "h100"
    elif task == "inference":
        if model == "H100" or policy != "inference-default":
            return None
        name = model.lower()
    else:
        recipe = selection.get("recipe")
        name = recipe if recipe and recipe != "standard" else policy
        if name in (None, "training-default", "explicit-operators", "custom-config"):
            return None
    # This relative name is also the portable key in previously exported references.
    return ROOT / "configs/flaggems/locks" / task / (name + ".json")


def preview_operators(task, plan, selection):
    """Expose the selected list, its provenance and the validated source pin together."""
    release = plan["operator_release"]
    public = release.get("public_sources", {})
    config = selection["operator_config"]
    profile = plan.get("training_profile", {})
    from platform_catalog import task_settings
    exact = plan.get("hardware_model") if task == "inference" else None
    policy = task_settings(task, selection.get("platform"), model=exact)["operators"]
    runtime = {}
    if task == "training" and profile.get("operator_runtime"):
        from training.training_profile import load_profile
        _, runtime = load_profile(profile["name"])
    lock = release.get("reference_lock")
    result = {"list": display_path(config), "sources": None, "lock": display_path(lock),
              "repository": public.get("repository"), "commit": public.get("commit"),
              "ops": {}, "fusions": {}}
    if release["backend"] != "flaggems":
        return result
    result["sources"] = "configs/operators/sources.json" if public else None
    result["provenance"] = display_path(profile.get("operator_runtime") or policy["sources"])
    hashes = json.loads((ROOT / lock).read_text())["files"] if lock and public else {}
    layers = {path: layer for layer in public.get("overrides", ()) for path in layer["files"]}

    def source(path):
        if not path or path not in hashes:
            return None
        layer = layers.get(path, public.get("base"))
        return {"origin": "official" if layer["repository"] == public["base"]["repository"] else "fork",
                "repository": layer["repository"], "commit": layer["commit"],
                "file": path, "sha256": hashes[path]}

    pins = json.loads((ROOT / "configs/operators/sources.json").read_text())
    if task == "training" and public:
        from training.operator_bindings import training_bindings
        result["ops"], result["scoped_ops"] = training_bindings(
            ROOT, Path(lock).stem, pins, public, selection, runtime, plan["mode"], source)
    else:
        for name in selection.get("requested_operators") or ():
            record = selection.get("operator_sources", {}).get(name) or runtime.get("operator_imports", {}).get(name, {})
            item = source(record.get("path") or record.get("file"))
            if item and record.get("sha256") and record["sha256"] != item["sha256"]:
                raise ValueError(f"{name}: operator provenance disagrees with the source lock")
            if public and record.get("kind") == "graphcast_adapter":
                item = {key: record[key] for key in ("repository", "commit", "sha256")}
                item["origin"] = "graphcast"
                item["file"] = record["url"].split("/blob/" + record["commit"] + "/", 1)[1]
            result["ops"][name] = item
    if not policy.get("fusions"):
        return result
    for name, route in policy["fusions"].items():
        if "adapter" in route and route["adapter"] not in selection.get("adapters", ()):
            continue
        env = route.get("enable_env")
        enabled = not env or plan["environment"].get(env, "").lower() in ("true", "on", "yes", "1")
        model_file = route.get("model_file")
        if "worker_file" in route:
            mode = "short8" if plan["mode"] == "train" else plan["mode"]
            model_file = "/".join((runtime["diagnostic_source"]["snapshot"],
                                   runtime["diagnostics"][mode]["directory"], route["worker_file"]))
        model = {"origin": "graphcast", "repository": pins["repositories"]["graphcast"], "commit": pins["graphcast"],
                 "file": model_file, "callsite": route["callsite"]}
        common = source(route.get("file"))
        vendor_file = route.get("vendor_files", {}).get(plan["environment"]["GRAPHCAST_BACKEND"])
        implementation = source(vendor_file) or common
        if "model_implementation" in route:
            implementation = dict(origin=model["origin"], repository=model["repository"], commit=model["commit"],
                                  file=route["model_implementation"])
        result["fusions"][name] = dict(enabled=enabled, model=model, implementation=implementation)
        if env:
            result["fusions"][name]["enable_env"] = env
        if vendor_file and common and implementation != common:
            result["fusions"][name]["fallback"] = common
    return result


def display_path(path):
    if not path:
        return None
    path = (ROOT / path).resolve()
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def reference_mode(plan):
    return plan["mode"] + "/" + str(plan.get("requested_precision"))


def check_reference(lock, release, selection, plan, integration):
    if (lock.get("schema") != REFERENCE_FORMAT or lock.get("task") != release["task"]
            or lock.get("model") != selection["model"] or lock.get("policy") != selection["operator_policy"]
            or lock.get("selections", {}).get(reference_mode(plan)) != release["selection_sha256"]):
        raise ValueError("reference selection differs from this model, mode or operator policy")
    if lock.get("integration_sha256") != integration:
        raise ValueError("GraphCast integration source differs from the reference lock")
    files = lock.get("files")
    if release["backend"] == "native":
        if files != {} or lock.get("scope") != "native_selection_only":
            raise ValueError("invalid Native reference")
    elif (not files or lock.get("scope") != "portable_source"
          or fingerprint(files) != lock.get("source_tree_sha256")):
        raise ValueError("invalid reference source tree")


def bind_release(task, args, plan, selection):
    """Export checks local bytes. Replay verifies the selection and tree before launching."""
    release = release_selection(task, plan, selection)
    plan["operator_release"] = release
    env = plan["environment"]
    env["GRAPHCAST_OPERATOR_LOCK_SHA256"] = ""
    env["GRAPHCAST_OPERATOR_LOCK_FILE"] = ""
    supplied = args.operator_lock
    if release["backend"] == "flaggems":
        supplied = supplied or args.machine.get(task + "_operator_lock")
    writing = args.write_operator_lock
    reference = reference_path(task, selection)
    source = env.get("GRAPHCAST_FLAGGEMS_SOURCE_ROOT")
    automatic = not (writing or supplied)
    if automatic:
        # A vendor-only forecast does not select a model-specific set of bindings.
        if reference is None or (task == "inference" and not plan.get("hardware_model")):
            return
        supplied = reference
    if writing and supplied:
        raise ValueError("choose either an existing operator lock or a new lock")
    integration = integration_digest(task)
    if supplied:
        raw = Path(supplied).read_bytes()
        lock = json.loads(raw)
        if automatic or (isinstance(lock, dict) and lock.get("schema") == REFERENCE_FORMAT):
            if (automatic and reference_mode(plan) not in lock["selections"]
                    and plan.get("requested_precision") in ("bf16", "ieee_fp32")):
                release["reference_status"] = "unlisted_mode"
                return
            check_reference(lock, release, selection, plan, integration)
            release["reference_lock"] = (reference.relative_to(ROOT).as_posix() if automatic
                                         else str(Path(supplied).resolve()))
            if release["backend"] == "native":
                release["reference_status"] = "native_selection_only"
                return
            if reference and Path(supplied).resolve() == reference.resolve():
                release["public_sources"] = public_sources(reference)
            if automatic and (not source or (args.dry_run and not Path(source).is_dir())):
                release["reference_status"] = "source_required"
                if not args.dry_run:
                    raise ValueError("a locked FlagGems release requires a prepared --flaggems-source-root")
                return
            release["reference_status"] = "verified"
        elif (not isinstance(lock, dict) or lock.get("schema") != LOCK_FORMAT
                or lock.get("selection_sha256") != release["selection_sha256"]):
            raise ValueError("operator lock selection differs from this task, mode or policy")
        elif lock.get("integration_sha256") != integration:
            raise ValueError("GraphCast integration source differs from the operator lock")
    if release["backend"] != "flaggems" or selection.get("requested_operators") is None:
        raise ValueError("operator lock requires a resolved FlagGems selection")
    if not source:
        raise ValueError("operator lock requires an explicit FlagGems source root in settings or on the CLI")
    root = Path(source).resolve()
    files = source_files(root)
    verify_policy_files(root, release, selection, files)
    if writing:
        if Path(writing).resolve().is_relative_to(root):
            raise ValueError("store the operator lock outside the source root")
        lock = dict(schema=LOCK_FORMAT, **release, graphcast=graphcast_checkout(),
                    integration_sha256=integration, files=files)
        raw = (json.dumps(lock, sort_keys=True, indent=2) + "\n").encode()
        save_new(writing, raw)
    else:
        if not isinstance(lock.get("files"), dict) or not lock["files"]:
            raise ValueError("operator lock contains no source file hashes")
        verify_records(lock["files"], files)
    key = checksum(raw)
    env.update(GRAPHCAST_OPERATOR_LOCK_SHA256=key, GRAPHCAST_STRICT_FLAGOS="1", PYTHONDONTWRITEBYTECODE="1",
               GRAPHCAST_OPERATOR_LOCK_FILE=str(Path(supplied or writing).resolve()))
    release.update(lock_sha256=key, integration_sha256=integration,
                   verified_source_files=len(files), source_tree_sha256=fingerprint(files))
