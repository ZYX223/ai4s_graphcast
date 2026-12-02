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
from training_source_catalog import pinned_runtime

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
                    backend=backend, recipe=selection["recipe"], precision=plan.get("requested_precision"),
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
        flags = ("--np26-compat", "--feedback-mul-2d", "--fuse-post-layer-norm-residual")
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
    for directory in (ROOT / "src", scripts / task):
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
        if not manifest.is_file() and release["source"].get("parent_manifest_sha256"):
            manifest = ROOT / "tools/c550_reproduction/locks/flaggems-accepted.json"
        raw = manifest.read_bytes()
        if checksum(raw) != expected:
            raise ValueError(f"operator source manifest differs: {manifest}")
        verify_records(json.loads(raw), files)
    for record in selected.get("operator_sources", {}).values():
        refs = list(record.get("implementation_files", ()))
        if record["status"] == "pinned":
            refs.append(record)
        for ref in refs:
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
    if not (writing or supplied):
        return
    if release["backend"] != "flaggems" or selection.get("requested_operators") is None:
        raise ValueError("operator lock requires a resolved FlagGems selection")
    if writing and supplied:
        raise ValueError("choose either an existing operator lock or a new lock")
    lock = None
    integration = integration_digest(task)
    if supplied:
        raw = Path(supplied).read_bytes()
        lock = json.loads(raw)
        if (not isinstance(lock, dict) or lock.get("schema") != LOCK_FORMAT
                or lock.get("selection_sha256") != release["selection_sha256"]):
            raise ValueError("operator lock selection differs from this task, mode or policy")
        if lock.get("integration_sha256") != integration:
            raise ValueError("GraphCast integration source differs from the operator lock")
    source = env.get("GRAPHCAST_FLAGGEMS_SOURCE_ROOT")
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
