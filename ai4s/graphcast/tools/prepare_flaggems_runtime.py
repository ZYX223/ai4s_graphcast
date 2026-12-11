#!/usr/bin/env python3
"""Fetch and compose matched official/internal FlagGems source trees."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import importlib.util
import io
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

DEFAULT_COMMON_REMOTE = "https://github.com/flagos-adaptation-lab/flagos-common.git"
DEFAULT_COMMON_BRANCH = "zyx/flaggems-op-prcheck"
MANIFEST_RELATIVE_PATH = Path("patches/flaggems/runtime-candidate.yaml")
SUPPORTED_RUNTIME_ROOTS = {"src", "conf"}


class PreparationError(RuntimeError):
    """Raised when a runtime cannot be prepared without ambiguity."""


def _git_env(*, offline: bool) -> dict[str, str]:
    env = {**os.environ, "GIT_NO_REPLACE_OBJECTS": "1"}
    if offline:
        # Older Git versions do not recognize GIT_NO_LAZY_FETCH.
        env.update(GIT_NO_LAZY_FETCH="1", GIT_ALLOW_PROTOCOL="")
    return env


def _run_git(*args: str, cwd: Path | None = None, offline: bool = False,
             env: dict[str, str] | None = None) -> str:
    command = ["git"]
    if cwd is not None:
        command.extend(("-C", str(cwd)))
    command.extend(args)
    try:
        result = subprocess.run(
            command,
            check=True,
            capture_output=True,
            text=True,
            env={**_git_env(offline=offline), **(env or {})},
        )
    except subprocess.CalledProcessError as exc:
        detail = (exc.stderr or exc.stdout or "git command failed").strip()
        raise PreparationError(f"{' '.join(command)}: {detail}") from exc
    return result.stdout.strip()


def sync_repository(
    remote: str,
    branch: str,
    destination: Path,
    *,
    offline: bool,
    refresh: bool,
) -> str:
    """Clone or update one managed cache and return its resolved commit."""

    git_dir = destination / ".git"
    if destination.exists() and not git_dir.exists():
        if not refresh:
            raise PreparationError(f"cache is not a Git checkout: {destination}")
        shutil.rmtree(destination)

    if not destination.exists():
        if offline:
            raise PreparationError(f"offline cache is missing: {destination}")
        destination.parent.mkdir(parents=True, exist_ok=True)
        _run_git(
            "clone",
            "--depth",
            "1",
            "--single-branch",
            "--branch",
            branch,
            remote,
            str(destination),
        )
    elif not offline:
        _run_git("remote", "set-url", "origin", remote, cwd=destination)
        _run_git("fetch", "--depth", "1", "origin", branch, cwd=destination)
        _run_git("checkout", "--detach", "FETCH_HEAD", cwd=destination)
        _run_git("reset", "--hard", "FETCH_HEAD", cwd=destination)
        _run_git("clean", "-fdx", cwd=destination)

    return _run_git("rev-parse", "HEAD", cwd=destination)


def _require_string(mapping: dict[str, Any], key: str, context: str) -> str:
    value = mapping.get(key)
    if not isinstance(value, str) or not value.strip():
        raise PreparationError(f"{context}.{key} must be a non-empty string")
    return value.strip()


def _safe_relative_path(value: str, context: str) -> str:
    path = Path(value)
    if path.is_absolute() or ".." in path.parts or not path.parts:
        raise PreparationError(f"{context} is not a safe relative path: {value!r}")
    return path.as_posix()


def _commit_id(value: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{40}", value):
        raise PreparationError(f"expected a full 40-character Git commit, got {value!r}")
    return value


def _has_commit(repo: Path, commit: str) -> bool:
    if not ((repo / ".git").exists() or (repo / "objects").is_dir()):
        return False
    try:
        return _run_git("cat-file", "-t", commit, cwd=repo, offline=True) == "commit"
    except PreparationError:
        return False


def _pinned_repo(cache_root: Path, remote: str, commit: str, *, offline: bool,
                 legacy_name: str | None = None) -> Path:
    """Use existing objects read-only or fetch the exact commit into a separate bare cache."""
    _commit_id(commit)
    name = legacy_name or remote.rstrip("/").rsplit("/", 1)[-1].removesuffix(".git")
    if name in {"", ".", ".."}:
        raise PreparationError(f"invalid repository name: {name!r}")
    legacy = cache_root / name
    cache = cache_root / ".pinned"
    old_cache = cache / hashlib.sha256(remote.encode()).hexdigest()
    # One shallow store per revision also works when a recipe references several
    # nonconsecutive commits from the same repository. Older caches remain readable.
    repo = cache / (old_cache.name + "-" + commit)
    for existing in (repo, old_cache, legacy):
        if _has_commit(existing, commit):
            # Online runs must not lazily download objects into a user's partial clone.
            if existing == legacy and not offline and subprocess.run(
                ["git", "-C", str(legacy), "config", "--get-regexp",
                 r"^(extensions\.partialclone|remote\..*\.(promisor|partialclonefilter))$"],
                capture_output=True, env=_git_env(offline=True),
            ).returncode == 0:
                continue
            return existing
    if offline:
        raise PreparationError(f"offline cache is missing commit {commit} for {remote} under {cache_root}")
    cache.mkdir(parents=True, exist_ok=True)
    # Git publishes fetched objects/refs atomically. Serialize initialization and shallow-file updates.
    with repo.with_suffix(".lock").open("a") as mutex:
        fcntl.flock(mutex, fcntl.LOCK_EX)
        if not _has_commit(repo, commit):
            if not repo.exists():
                with tempfile.TemporaryDirectory(dir=cache) as tmp:
                    staged = Path(tmp) / "objects.git"
                    _run_git("init", "--bare", str(staged))
                    staged.rename(repo)
            _run_git("-c", "fetch.fsckObjects=true", "fetch", "--depth=1", "--no-tags",
                     "--no-recurse-submodules", "--", remote, f"{commit}:refs/pins/{commit}", cwd=repo)
            if not _has_commit(repo, commit):
                raise PreparationError(f"fetched object is not the locked commit {commit}: {remote}")
    return repo


def _checkout_snapshot(repo: Path, commit: str, destination: Path) -> None:
    """Create a private, detached checkout. Only its private index and worktree are modified."""
    # Host-specific smudge filters (e.g. LFS) may change bytes or contact the network.
    env = {"GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_COUNT": "0",
           "GIT_ATTR_NOSYSTEM": "1", "GIT_LFS_SKIP_SMUDGE": "1"}
    _run_git("init", "--template=", "--quiet", str(destination), offline=True, env=env)
    objects = _run_git("rev-parse", "--git-path", "objects", cwd=repo, offline=True)
    alternate = destination / ".git/objects/info/alternates"
    alternate.parent.mkdir(exist_ok=True)
    alternate.write_text(str((repo / objects).resolve()) + "\n", encoding="utf-8")
    _run_git("-c", "core.hooksPath=/dev/null", "-c", "core.autocrlf=false",
             "checkout", "--quiet", "--detach", _commit_id(commit), cwd=destination, offline=True, env=env)


def _check_destination(destination: Path, inputs) -> None:
    destination = destination.resolve()
    for source in inputs:
        source = source.resolve()
        if destination.is_relative_to(source) or source.is_relative_to(destination):
            raise PreparationError(f"runtime destination overlaps an input tree: {source}")


def load_runtime_manifest(common_root: Path) -> dict[str, Any]:
    """Load and validate the active runtime manifest from flagos-common."""

    try:
        import yaml
    except ImportError as exc:
        raise PreparationError("the official/internal runtime manifest requires PyYAML") from exc
    path = common_root / MANIFEST_RELATIVE_PATH
    if not path.is_file():
        raise PreparationError(f"runtime manifest is missing: {path}")
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise PreparationError(f"invalid runtime manifest {path}: {exc}") from exc
    if not isinstance(data, dict) or data.get("version") != 1:
        raise PreparationError(f"runtime manifest {path} must use version 1")

    upstream = data.get("upstream")
    if not isinstance(upstream, dict):
        raise PreparationError("runtime manifest upstream must be a mapping")
    repository = _require_string(upstream, "repository", "upstream")
    branch = _require_string(upstream, "branch", "upstream")

    overlays = data.get("overlays")
    if not isinstance(overlays, list) or not all(isinstance(item, str) for item in overlays):
        raise PreparationError("runtime manifest overlays must be a list of names")
    normalized_overlays = []
    for name in overlays:
        safe_name = _safe_relative_path(name, "overlay")
        if "/" in safe_name or safe_name.startswith("wip-"):
            raise PreparationError(f"runtime overlay is not eligible: {name}")
        normalized_overlays.append(safe_name)
    if len(set(normalized_overlays)) != len(normalized_overlays):
        raise PreparationError("runtime manifest contains duplicate overlays")

    roots = data.get("runtime_roots")
    if not isinstance(roots, list) or not roots:
        raise PreparationError("runtime_roots must be a non-empty list")
    normalized_roots = []
    for root in roots:
        if not isinstance(root, str) or root not in SUPPORTED_RUNTIME_ROOTS:
            raise PreparationError(f"unsupported runtime root: {root!r}")
        normalized_roots.append(root)

    allowed = data.get("allowed_overwrites", [])
    if not isinstance(allowed, list) or not all(isinstance(item, str) for item in allowed):
        raise PreparationError("allowed_overwrites must be a list of paths")
    normalized_allowed = {_safe_relative_path(item, "allowed overwrite") for item in allowed}

    return {
        "repository": repository,
        "branch": branch,
        "overlays": normalized_overlays,
        "runtime_roots": normalized_roots,
        "allowed_overwrites": normalized_allowed,
    }


def _resolve_manifest_file(
    common_root: Path,
    overlay_root: Path,
    manifest_name: str,
) -> tuple[Path, str]:
    normalized = _safe_relative_path(manifest_name.lstrip("*"), "manifest path")
    candidates = (
        (common_root / normalized, normalized),
        (overlay_root / normalized, f"{overlay_root.name}/{normalized}"),
    )
    for candidate, display in candidates:
        if candidate.is_file():
            return candidate, display
    raise PreparationError(
        f"manifest entry is missing for overlay {overlay_root.name}: {manifest_name}"
    )


def verify_overlay_manifest(common_root: Path, overlay_name: str) -> set[str]:
    """Verify all overlay hashes and return overlay-relative manifest paths."""

    overlay_root = common_root / "patches" / "flaggems" / overlay_name
    files_root = overlay_root / "files"
    manifest = overlay_root / "MANIFEST.sha256"
    if not files_root.is_dir() or not manifest.is_file():
        raise PreparationError(f"overlay {overlay_name} is missing files/ or MANIFEST.sha256")

    verified: set[str] = set()
    for line_number, raw_line in enumerate(
        manifest.read_text(encoding="utf-8").splitlines(), start=1
    ):
        line = raw_line.strip()
        if not line:
            continue
        fields = line.split(maxsplit=1)
        if len(fields) != 2 or len(fields[0]) != 64:
            raise PreparationError(f"invalid checksum entry in {manifest}:{line_number}")
        expected, manifest_name = fields
        source, display = _resolve_manifest_file(common_root, overlay_root, manifest_name.strip())
        actual = hashlib.sha256(source.read_bytes()).hexdigest()
        if actual != expected.lower():
            raise PreparationError(f"checksum mismatch for overlay {overlay_name}: {display}")
        try:
            overlay_relative = source.relative_to(overlay_root).as_posix()
        except ValueError:
            prefix = f"patches/flaggems/{overlay_name}/"
            common_relative = source.relative_to(common_root).as_posix()
            if not common_relative.startswith(prefix):
                raise PreparationError(
                    f"manifest entry escapes overlay {overlay_name}: {common_relative}"
                ) from None
            overlay_relative = common_relative[len(prefix) :]
        verified.add(overlay_relative)
    if not verified:
        raise PreparationError(f"overlay manifest is empty: {overlay_name}")
    return verified


def _copy_upstream(source: Path, destination: Path) -> None:
    shutil.copytree(
        source,
        destination,
        ignore=shutil.ignore_patterns(".git"),
    )


def _apply_overlays(
    common_root: Path,
    internal_root: Path,
    manifest: dict[str, Any],
) -> None:
    owners: dict[str, str] = {}
    allowed = manifest["allowed_overwrites"]
    for overlay_name in manifest["overlays"]:
        overlay_root = common_root / "patches" / "flaggems" / overlay_name
        files_root = overlay_root / "files"
        verified = verify_overlay_manifest(common_root, overlay_name)
        for runtime_root in manifest["runtime_roots"]:
            source_root = files_root / runtime_root
            if not source_root.exists():
                continue
            for source in sorted(path for path in source_root.rglob("*") if path.is_file()):
                relative = source.relative_to(files_root).as_posix()
                manifest_relative = f"files/{relative}"
                if manifest_relative not in verified:
                    raise PreparationError(
                        f"runtime file is not covered by {overlay_name} manifest: {relative}"
                    )
                previous = owners.get(relative)
                if previous is not None and relative not in allowed:
                    raise PreparationError(
                        f"undeclared overlay overwrite: {relative} ({previous} -> {overlay_name})"
                    )
                destination = internal_root / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, destination)
                owners[relative] = overlay_name


def _write_provenance(
    output_root: Path,
    runtime_destination: Path,
    *,
    common_remote: str,
    common_branch: str,
    common_commit: str,
    upstream_remote: str,
    upstream_branch: str,
    upstream_commit: str,
    overlays: list[str],
) -> None:
    values = {
        "FLAGOS_COMMON_REPOSITORY": common_remote,
        "FLAGOS_COMMON_BRANCH": common_branch,
        "FLAGOS_COMMON_RESOLVED_COMMIT": common_commit,
        "FLAGGEMS_UPSTREAM_REPOSITORY": upstream_remote,
        "FLAGGEMS_UPSTREAM_BRANCH": upstream_branch,
        "FLAGGEMS_UPSTREAM_RESOLVED_COMMIT": upstream_commit,
        "FLAGGEMS_OVERLAYS": ",".join(overlays),
        "FLAGGEMS_OFFICIAL_SOURCE_ROOT": str(
            (runtime_destination / "official" / "FlagGems").resolve()
        ),
        "FLAGGEMS_INTERNAL_SOURCE_ROOT": str(
            (runtime_destination / "internal" / "FlagGems").resolve()
        ),
    }
    content = "".join(f"{key}={shlex.quote(value)}\n" for key, value in values.items())
    (output_root / "PROVENANCE.env").write_text(content, encoding="utf-8")
    lock = {
        "version": 1,
        "common": {"repository": common_remote, "branch": common_branch, "commit": common_commit},
        "upstream": {"repository": upstream_remote, "branch": upstream_branch, "commit": upstream_commit},
    }
    (output_root / "runtime-lock.json").write_text(json.dumps(lock, indent=2) + "\n", encoding="utf-8")


def _load_runtime_lock(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, OSError) as exc:
        raise PreparationError(f"cannot read runtime lock {path}: {exc}") from exc
    if not isinstance(data, dict) or data.get("version") != 1:
        raise PreparationError("runtime lock must use version 1")
    for key in ("common", "upstream"):
        ref = data.get(key)
        if not isinstance(ref, dict):
            raise PreparationError(f"runtime lock is missing {key}")
        for field in ("repository", "branch", "commit"):
            _require_string(ref, field, key)
        _commit_id(ref["commit"])
    return data


def _replace_destination(staged: Path, destination: Path) -> None:
    backup = destination.with_name(f".{destination.name}.backup-{os.getpid()}")
    if backup.exists():
        shutil.rmtree(backup)
    had_destination = destination.exists()
    if had_destination:
        os.replace(destination, backup)
    try:
        os.replace(staged, destination)
    except Exception:
        if had_destination and backup.exists():
            os.replace(backup, destination)
        raise
    if backup.exists():
        shutil.rmtree(backup)


def compose_runtime(
    common_root: Path,
    upstream_root: Path,
    destination: Path,
    manifest: dict[str, Any],
    *,
    common_remote: str,
    common_branch: str,
    common_commit: str,
    upstream_commit: str,
) -> None:
    """Build both trees in a sibling directory and replace them together."""

    destination.parent.mkdir(parents=True, exist_ok=True)
    staged = Path(tempfile.mkdtemp(prefix=f".{destination.name}.staged-", dir=destination.parent))
    try:
        official = staged / "official" / "FlagGems"
        internal = staged / "internal" / "FlagGems"
        _copy_upstream(upstream_root, official)
        shutil.copytree(official, internal)
        _apply_overlays(common_root, internal, manifest)
        for root in (official, internal):
            if not (root / "src" / "flag_gems" / "__init__.py").is_file():
                raise PreparationError(f"FlagGems source tree is incomplete: {root}")
        _write_provenance(
            staged,
            destination,
            common_remote=common_remote,
            common_branch=common_branch,
            common_commit=common_commit,
            upstream_remote=manifest["repository"],
            upstream_branch=manifest["branch"],
            upstream_commit=upstream_commit,
            overlays=manifest["overlays"],
        )
        with destination.with_name(f".{destination.name}.lock").open("a") as mutex:
            fcntl.flock(mutex, fcntl.LOCK_EX)
            _replace_destination(staged, destination)
    except Exception:
        if staged.exists():
            shutil.rmtree(staged)
        raise


def prepare_runtime(
    *,
    common_remote: str,
    common_branch: str,
    cache_root: Path,
    destination: Path,
    offline: bool = False,
    refresh: bool = False,
    runtime_lock: Path | None = None,
) -> dict[str, Any]:
    """Synchronize sources, compose both variants, and return provenance data."""

    if offline and refresh:
        raise PreparationError("--offline and --refresh cannot be used together")
    cache_root = Path(cache_root).resolve()
    destination = Path(destination).absolute()
    _check_destination(destination, (cache_root / name for name in ("FlagGems", "flagos-common", ".pinned")))
    lock = _load_runtime_lock(Path(runtime_lock)) if runtime_lock is not None else None
    if lock and refresh:
        raise PreparationError("--refresh cannot be combined with --runtime-lock")
    if lock:
        common_remote, common_branch = lock["common"]["repository"], lock["common"]["branch"]

    def source(label, name, remote, branch):
        if lock:
            commit = lock[label]["commit"]
            repo = _pinned_repo(cache_root, remote, commit, offline=offline, legacy_name=name)
        else:
            repo = cache_root / name
            if offline:
                commit = sync_repository(remote, branch, repo, offline=True, refresh=False)
            else:
                # The original development caches track branches and require serialization.
                cache_root.mkdir(parents=True, exist_ok=True)
                with (cache_root / f".{name}.lock").open("a") as mutex:
                    fcntl.flock(mutex, fcntl.LOCK_EX)
                    commit = sync_repository(remote, branch, repo, offline=False, refresh=refresh)
        return repo, commit

    with tempfile.TemporaryDirectory(prefix="graphcast-flaggems-") as tmp:
        common, upstream = Path(tmp) / "common", Path(tmp) / "upstream"
        repo, common_commit = source("common", "flagos-common", common_remote, common_branch)
        _checkout_snapshot(repo, common_commit, common)
        manifest = load_runtime_manifest(common)
        if lock and any(lock["upstream"][key] != manifest[key] for key in ("repository", "branch")):
            raise PreparationError("runtime lock upstream disagrees with the pinned common manifest")
        repo, upstream_commit = source("upstream", "FlagGems", manifest["repository"], manifest["branch"])
        _checkout_snapshot(repo, upstream_commit, upstream)
        compose_runtime(
            common, upstream, destination, manifest, common_remote=common_remote,
            common_branch=common_branch, common_commit=common_commit, upstream_commit=upstream_commit,
        )
    return {
        "common_commit": common_commit,
        "upstream_commit": upstream_commit,
        "overlays": list(manifest["overlays"]),
        "destination": str(destination.resolve()),
    }


def load_training_runtime_policy() -> dict[str, Any]:
    root = Path(__file__).resolve().parents[1]
    # The two-directory legacy builder reproduces the original c03e archive.
    policy = json.loads((root / "configs/flaggems/training/c550_c03e.json").read_text())
    policy["accepted_manifest_sha256"] = policy.pop("historical_manifest_sha256")
    original = json.loads((root / policy["accepted_manifest"]).read_text())
    policy["overlay"] = {name: original[name] for name in policy["overlay"]}
    return policy


def _training_checks():
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("training_source_checks", root / "scripts/training/training_profile.py")
    checks = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(checks)
    return checks


def prepare_training_runtime(base_root: Path, common_root: Path, destination: Path) -> dict[str, Any]:
    """Compose c03e from a frozen project parent and pinned Git objects.

    This deliberately bypasses the inference manifest and upstream master. No
    checkout/reset, package installation, shared-tree replacement or GPU import.
    """
    checks = _training_checks()
    policy = load_training_runtime_policy()
    base_root, common_root = Path(base_root).resolve(), Path(common_root).resolve()
    raw_destination = Path(destination)
    if raw_destination.exists() or raw_destination.is_symlink():
        raise PreparationError(f"destination exists: {raw_destination}")
    destination = raw_destination.resolve()
    _check_destination(destination, (base_root, common_root))

    def blob(name):
        relative = _safe_relative_path(name, "snapshot member")
        try:
            return subprocess.check_output(["git", "-C", str(common_root), "show",
                f"{_commit_id(policy['commit'])}:{policy['snapshot']}/{relative}"],
                stderr=subprocess.PIPE, env=_git_env(offline=True))
        except subprocess.CalledProcessError as exc:
            raise PreparationError("pinned flagos-common object is unavailable: " + relative) from exc

    manifests = {}
    for kind in ("base", "accepted"):
        data = blob(kind.upper() + "_SOURCE_MANIFEST.json")
        if hashlib.sha256(data).hexdigest() != policy[kind + "_manifest_sha256"]:
            raise PreparationError(kind + " manifest drift")
        records = json.loads(data)
        if len(records) != policy["files"]:
            raise PreparationError(kind + " source count drift")
        manifests[kind] = (data, records)
    try:
        checks.verify_tree(base_root, manifests["base"][1])
    except (ValueError, OSError) as exc:
        raise PreparationError(str(exc)) from exc
    overlays = {}
    for name, expected in policy["overlay"].items():
        data = blob("files/" + name)
        if hashlib.sha256(data).hexdigest() != expected:
            raise PreparationError("overlay drift: " + name)
        overlays[name] = data
    destination.parent.mkdir(parents=True, exist_ok=True)
    staged = Path(tempfile.mkdtemp(prefix=f".{destination.name}.staged-", dir=destination.parent))
    try:
        for name in manifests["base"][1]:
            target = staged / name
            target.parent.mkdir(parents=True, exist_ok=True)
            # Copy audited files only: no .git, caches, logs or unlisted payloads.
            target.write_bytes(overlays.get(name, (base_root / name).read_bytes()))
        checks.verify_tree(staged, manifests["accepted"][1])
        (staged / "retest-source-manifest.json").write_bytes(manifests["accepted"][0])
        receipt = dict(profile="c550-c03e", common_commit=policy["commit"],
            base_manifest_sha256=policy["base_manifest_sha256"],
            accepted_manifest_sha256=policy["accepted_manifest_sha256"],
            source_files=policy["files"], overlay_files=len(overlays), destination=str(destination),
            gpu_work=False, hardware_validated=False)
        (staged / "training-runtime-provenance.json").write_text(json.dumps(receipt, indent=2) + "\n")
        _publish_source_tree(staged, destination)
        return receipt
    except (ValueError, OSError) as exc:
        raise PreparationError(str(exc)) from exc
    finally:
        if staged.exists():
            shutil.rmtree(staged)


def _publish_source_tree(staged: Path, destination: Path) -> None:
    try:
        destination.mkdir(exist_ok=False)
    except FileExistsError as exc:
        raise PreparationError(f"destination exists: {destination}") from exc
    try:
        staged.replace(destination)
    except OSError:
        destination.rmdir()
        raise


def _pinned_files(repo, commit, paths):
    """Read a group of blobs by immutable revision without checking out the repository."""
    names = [f"{commit}:{_safe_relative_path(path, 'Git file')}" for path in paths]
    result = subprocess.run(["git", "-C", str(repo), "cat-file", "--batch"],
                            input=("\n".join(names) + "\n").encode(), capture_output=True,
                            env=_git_env(offline=True))
    if result.returncode:
        raise PreparationError(f"cannot read {commit} from {repo}: {result.stderr.decode(errors='replace').strip()}")
    stream = io.BytesIO(result.stdout)
    for path in paths:
        header = stream.readline().split()
        if len(header) != 3 or header[1] != b"blob":
            raise PreparationError(f"missing pinned file {commit}:{path} in {repo}")
        size = int(header[2])
        data = stream.read(size)
        if len(data) != size or stream.read(1) != b"\n":
            raise PreparationError(f"incomplete Git object {commit}:{path}")
        yield data


def _metax_backward(original, merged):
    """Take only the merged backward entry. The same file also defines vendor forward."""
    import ast

    def entry(data):
        node, = (n for n in ast.parse(data).body
                 if isinstance(n, ast.FunctionDef) and n.name == "layer_norm_backward")
        return b"".join(data.splitlines(keepends=True)[node.lineno - 1:node.end_lineno])

    return original.replace(entry(original), entry(merged), 1)


def prepare_pinned_recipe(profile, cache_root, destination, offline):
    """Assemble a fresh source tree using the same repository locks as train.sh."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from training_source_catalog import METAX_LAYER_NORM, catalog_policy, training_manifest
    if profile in ("s5000-0e8", "s5000-dual80-ln", "910c-source-mm"):
        _, policy = _training_checks().load_profile(profile)
    else:
        name = "bw1101-mm-full-store" if profile == "bw1101-native-dw" else profile
        policy = catalog_policy(name)
    sources = policy["source_provenance"]
    base, overlays = sources["base"], sources["overlays"]
    (lock,) = [ref for ref in overlays if "manifest" in ref]

    if destination.exists() or destination.is_symlink():
        raise PreparationError(f"destination exists: {destination}")
    destination = destination.resolve()
    cache_root = Path(cache_root).resolve()
    refs = {(ref["repository"], _commit_id(ref["commit"])) for ref in (base, *overlays)}
    inputs = [cache_root / remote.rsplit("/", 1)[-1].removesuffix(".git") for remote, _ in refs]
    _check_destination(destination, [cache_root / ".pinned", *inputs])
    repos = {(url, rev): _pinned_repo(cache_root, url, rev, offline=offline) for url, rev in sorted(refs)}
    (raw,) = _pinned_files(repos[lock["repository"], lock["commit"]], lock["commit"], [lock["manifest"]])
    raw = training_manifest(raw, policy)
    records = json.loads(raw)
    assigned = [name for ref in overlays for name in ref["files"]]
    base_files = sorted(records.keys() - set(assigned))
    if (len(records) != policy["files"] or len(base_files) != base["matching_files"]
            or len(assigned) != len(records) - len(base_files)):
        raise PreparationError("training overlay paths differ from the pinned manifest")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".flaggems-source-", dir=destination.parent) as temp:
        staged = Path(temp) / "runtime"
        for ref in [dict(base, files=base_files), *overlays]:
            names = ref["files"]
            paths = [(Path(ref.get("snapshot", "")) / name).as_posix() for name in names]
            repo = repos[ref["repository"], ref["commit"]]
            for name, data in zip(names, _pinned_files(repo, ref["commit"], paths)):
                if name == METAX_LAYER_NORM and policy.get("metax_backward_sha256"):
                    common, = [r for r in overlays if "src/flag_gems/ops/layernorm.py" in r["files"]]
                    rev = common["commit"]
                    merged, = _pinned_files(repos[common["repository"], rev], rev, [name])
                    data = _metax_backward(data, merged)
                if hashlib.sha256(data).hexdigest() != records[name]:
                    raise PreparationError("source SHA256 mismatch: " + name)
                target = staged / _safe_relative_path(name, "training source")
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(data)
        (staged / "retest-source-manifest.json").write_bytes(raw)
        _publish_source_tree(staged, destination)
    return dict(profile=profile, destination=str(destination), source_files=len(records),
                common_commit=lock["commit"], accepted_manifest_sha256=policy["accepted_manifest_sha256"])


def reproduction_pins():
    path = Path(__file__).resolve().parents[1] / "configs/flaggems/sources/reproduction.json"
    return json.loads(path.read_text())


def prepare_training_diagnostics(profile, cache_root, destination, offline, reproduction_repo=None):
    """Reconstruct a relocatable worker package with the measured model source."""
    _, policy = _training_checks().load_profile(profile)
    bw = profile.startswith("bw1101-")
    model_key = "bw1101" if bw else profile
    catalog = Path(__file__).resolve().parents[1] / "configs/flaggems/sources/training_worker_sources.json"
    layers = json.loads(catalog.read_text())[model_key]
    cache_root, destination = Path(cache_root).resolve(), Path(destination).absolute()
    pins = reproduction_pins()
    worker_commit = _commit_id(pins["graphcast"])
    remote = pins["repositories"]["graphcast"]
    if any(layer["repository"] != remote for layer in layers):
        raise PreparationError("worker catalog must reference the public GraphCast repository")
    if reproduction_repo is not None:
        git_dir = _run_git("rev-parse", "--path-format=absolute", "--git-common-dir",
                           cwd=reproduction_repo, offline=True).strip()
        _check_destination(destination, [reproduction_repo, Path(git_dir)])
    _check_destination(destination, [cache_root / ".pinned", cache_root / "ai4s_graphcast"])
    if destination.exists() or destination.is_symlink():
        raise PreparationError(f"destination exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    counts = {}
    repos = {rev: reproduction_repo or _pinned_repo(cache_root, remote, rev, offline=offline)
             for rev in sorted({worker_commit, *(layer["commit"] for layer in layers)})}
    with tempfile.TemporaryDirectory(prefix=".bw-workers-", dir=destination.parent) as temp:
        staged = Path(temp) / "runtime"
        for layer in layers:
            records = layer["files"]
            commit, prefix = layer["commit"], layer["source_prefix"]
            repo = repos[commit]
            paths = [_safe_relative_path(prefix + name, "worker source") for name in records]
            for name, data in zip(records, _pinned_files(repo, commit, paths)):
                target = staged / _safe_relative_path(layer["destination_prefix"] + name, "worker member")
                if target.exists() or hashlib.sha256(data).hexdigest() != records[name]:
                    raise PreparationError(f"duplicate or changed worker source: {name}")
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(data)
        if bw:
            ref = policy["diagnostic_source"]
            if ref["repository"] != remote or ref["commit"] != worker_commit:
                raise PreparationError("BW diagnostic source differs from the public worker lock")
            repo, commit = repos[worker_commit], worker_commit
            snapshot = _safe_relative_path(ref["snapshot"], "diagnostic snapshot")
            model_manifest = None
        else:
            ref = policy["source_provenance"]
            raw = (staged / "adaptation" / ref["lock"]).read_bytes()
            if hashlib.sha256(raw).hexdigest() != ref["sha256"]:
                raise PreparationError("V16 worker source lock mismatch")
            lock = json.loads(raw)
            raw = (staged / "adaptation/provenance/training/ascend-v16-static-gather/model-manifest.json").read_bytes()
            if hashlib.sha256(raw).hexdigest() != lock["model"]["active_source_manifest_sha256"]:
                raise PreparationError("V16 model manifest mismatch")
            model_manifest = json.loads(raw)
        for mode, spec in policy.get("diagnostics", {}).items():
            directory = Path(_safe_relative_path(spec["directory"], "bundle directory")) / "bundle"
            prefix = Path(snapshot) / directory
            (manifest,) = _pinned_files(repo, commit, [(prefix / "bundle-manifest.json").as_posix()])
            if hashlib.sha256(manifest).hexdigest() != spec["manifest_sha256"]:
                raise PreparationError(f"{mode} diagnostic manifest mismatch")
            records = json.loads(manifest)
            bundle = staged / directory
            bundle.mkdir(parents=True)
            (bundle / "bundle-manifest.json").write_bytes(manifest)
            paths = [(prefix / _safe_relative_path(name, "diagnostic member")).as_posix() for name in records]
            for name, data in zip(records, _pinned_files(repo, commit, paths)):
                if hashlib.sha256(data).hexdigest() != records[name]:
                    raise PreparationError(f"{mode} diagnostic source mismatch: {name}")
                target = bundle / name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(data)
            counts[mode] = len(records)
            config = json.loads((bundle / "config.json").read_text())
            if model_manifest is not None and model_manifest != config["model_files"]:
                raise PreparationError("BW modes require different model sources")
            model_manifest = config["model_files"]
            if hashlib.sha256((staged / "profile_device_adapter.py").read_bytes()).hexdigest() != config["runtime_files"]["/workspace/graphcast-tf32/profile_device_adapter.py"]:
                raise PreparationError("BW device adapter mismatch")
        _training_checks().verify_tree(staged / "model", model_manifest)
        counts["model"] = len(model_manifest)
        _publish_source_tree(staged, destination)
    return dict(profile=profile, files=counts, destination=str(destination),
                worker_repository=remote, worker_commit=worker_commit, source_commits=sorted(repos))


def _parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parents[1]
    default_cache = Path(
        os.environ.get(
            "FLAGGEMS_CACHE_ROOT",
            Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "flagos",
        )
    )
    default_destination = Path(
        os.environ.get(
            "FLAGGEMS_RUNTIME_DEST",
            project_root / "third_party" / "flaggems-runtime",
        )
    )
    parser = argparse.ArgumentParser(description=__doc__)
    task = parser.add_mutually_exclusive_group()
    task.add_argument("--training-profile", choices=("c550-c03e", "c550-parent", "s5000-0e8", "s5000-dual80-ln", "s5000-matrix90",
        "910c-source-mm", "910c-v16-hybrid-mm", "810e-clip-six", "bw1101-mm-full-store",
        "bw1101-native-dw"), help="Rebuild the selected training FlagGems source from pinned Git objects")
    task.add_argument("--training-diagnostics", choices=("bw1101-mm-full-store", "bw1101-native-dw", "910c-v16-hybrid-mm"),
                      help="Prepare hash-verified model and worker sources for the external training recipe")
    parser.add_argument("--base-source", type=Path, help="Complete frozen project parent (not upstream master)")
    parser.add_argument("--common-root", type=Path, help="Read the C550 common commit from a local checkout")
    parser.add_argument("--reproduction-repo", type=Path, help="Local GraphCast Git repository for pinned training diagnostics")
    parser.add_argument("--runtime-lock", type=Path, help="Replay exact common and upstream commits from runtime-lock.json")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--refresh", action="store_true", help="rebuild damaged caches")
    mode.add_argument("--offline", action="store_true", help="reuse caches without network")
    parser.add_argument(
        "--common-remote",
        default=os.environ.get("FLAGOS_COMMON_REMOTE", DEFAULT_COMMON_REMOTE),
    )
    parser.add_argument(
        "--common-branch",
        default=os.environ.get("FLAGOS_COMMON_BRANCH", DEFAULT_COMMON_BRANCH),
    )
    parser.add_argument("--cache-root", type=Path, default=default_cache)
    parser.add_argument("--destination", type=Path, default=default_destination)
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    try:
        if args.reproduction_repo and not args.training_diagnostics:
            raise PreparationError("--reproduction-repo requires --training-diagnostics here")
        if args.runtime_lock and (args.training_profile or args.training_diagnostics):
            raise PreparationError("--runtime-lock and --training-profile select different source manifests")
        if args.training_diagnostics:
            if args.base_source or args.common_root or args.refresh:
                raise PreparationError("use --cache-root for the pinned diagnostic repository")
            result = prepare_training_diagnostics(args.training_diagnostics, args.cache_root, args.destination,
                                                  args.offline, args.reproduction_repo)
            print(json.dumps(result, indent=2))
            return 0
        if args.training_profile and not (args.training_profile == "c550-c03e" and (args.base_source or args.common_root)):
            if args.refresh or args.base_source or args.common_root:
                raise PreparationError("use --cache-root for the pinned source repositories")
            if args.training_profile == "c550-parent":
                result = prepare_pinned_recipe(args.training_profile, args.cache_root, args.destination, args.offline)
            else:
                from prepare_operator_sources import ROOT, build_reproduction, preview

                reference = ROOT / "configs/flaggems/locks/training" / (args.training_profile + ".json")
                policy = json.loads(reference.read_text())
                options = ["--platform", policy["model"]]
                if args.training_profile != "810e-clip-six":
                    options.extend(["--recipe", args.training_profile])
                plan = preview("train", options)
                selection, release = plan["platform_selection"], plan["operator_release"]
                if selection["operator_policy"] != args.training_profile:
                    raise PreparationError("training preparation selected a different operator policy")
                commit = release["public_sources"]["commit"]
                result = build_reproduction(None, commit, args.destination, release, selection,
                                            cache=args.cache_root, offline=args.offline)
                result.update(profile=args.training_profile, destination=str(args.destination), commit=commit)
                result["source_files"] = result["hashed_source_files"]
                result["accepted_manifest_sha256"] = release["source"]["manifest_sha256"]
                result["common_commit"] = next(ref["commit"] for ref in release["source"]["repositories"]
                                               if "manifest" in ref)
            print(json.dumps(result, indent=2))
            return 0
        if args.training_profile:
            if args.refresh:
                raise PreparationError("--refresh is not supported for the pinned C550 training runtime")
            if args.base_source is None or not args.base_source.is_dir():
                raise PreparationError("c550-c03e requires the frozen project parent via --base-source")
            common_root = args.common_root
            if common_root is None:
                policy = load_training_runtime_policy()
                common_root = _pinned_repo(args.cache_root, policy["repository"], policy["commit"],
                                           offline=args.offline)
            result = prepare_training_runtime(args.base_source, common_root, args.destination)
            print(json.dumps(result, indent=2))
            return 0
        if args.base_source is not None or args.common_root is not None:
            raise PreparationError("--base-source/--common-root require --training-profile")
        result = prepare_runtime(
            common_remote=args.common_remote,
            common_branch=args.common_branch,
            cache_root=args.cache_root,
            destination=args.destination,
            offline=args.offline,
            refresh=args.refresh,
            runtime_lock=args.runtime_lock,
        )
    except PreparationError as exc:
        print(f"error: {exc}", file=os.sys.stderr)
        return 2
    print(f"FlagGems runtimes prepared at {result['destination']}")
    print(f"flagos-common commit: {result['common_commit']}")
    print(f"FlagGems upstream commit: {result['upstream_commit']}")
    print(f"internal overlays: {','.join(result['overlays'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
