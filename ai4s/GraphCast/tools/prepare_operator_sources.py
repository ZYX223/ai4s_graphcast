"""Prepare one train or infer FlagGems source tree from configs/operators/sources.json."""

from __future__ import annotations

import argparse
import ast
import fcntl
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from operator_release import git_checkout  # noqa: E402

sys.path.insert(0, str(ROOT / "src"))
from graphcast_operator_config import verify_package  # noqa: E402


class PreparationError(RuntimeError):
    """Raised when a FlagGems source tree cannot be prepared cleanly."""


def _git_env(*, offline: bool) -> dict[str, str]:
    env = {**os.environ, "GIT_NO_REPLACE_OBJECTS": "1"}
    if offline:
        env.update(GIT_NO_LAZY_FETCH="1", GIT_ALLOW_PROTOCOL="")
    return env


def _run_git(*args: str, cwd: Path | None = None, offline: bool = False) -> str:
    command = ["git"]
    if cwd is not None:
        command.extend(("-C", str(cwd)))
    command.extend(args)
    try:
        result = subprocess.run(
            command, check=True, capture_output=True, text=True, env=_git_env(offline=offline)
        )
    except subprocess.CalledProcessError as exc:
        detail = (exc.stderr or exc.stdout or "git command failed").strip()
        raise PreparationError(f"{' '.join(command)}: {detail}") from exc
    return result.stdout.strip()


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


def _pinned_repo(cache_root: Path, remote: str, commit: str, *, offline: bool) -> Path:
    _commit_id(commit)
    name = remote.rstrip("/").rsplit("/", 1)[-1].removesuffix(".git")
    if name in {"", ".", ".."}:
        raise PreparationError(f"invalid repository name: {name!r}")
    legacy = cache_root / name
    cache = cache_root / ".pinned"
    old_cache = cache / hashlib.sha256(remote.encode()).hexdigest()
    repo = cache / (old_cache.name + "-" + commit)
    for existing in (repo, old_cache, legacy):
        if _has_commit(existing, commit):
            return existing
    if offline:
        raise PreparationError(
            f"offline cache is missing commit {commit} for {remote} under {cache_root}"
        )
    cache.mkdir(parents=True, exist_ok=True)
    with repo.with_suffix(".lock").open("a") as mutex:
        fcntl.flock(mutex, fcntl.LOCK_EX)
        if not _has_commit(repo, commit):
            if not repo.exists():
                with tempfile.TemporaryDirectory(dir=cache) as tmp:
                    staged = Path(tmp) / "objects.git"
                    _run_git("init", "--bare", str(staged))
                    staged.rename(repo)
            _run_git(
                "-c",
                "fetch.fsckObjects=true",
                "fetch",
                "--depth=1",
                "--no-tags",
                "--no-recurse-submodules",
                "--",
                remote,
                f"{commit}:refs/pins/{commit}",
                cwd=repo,
            )
            if not _has_commit(repo, commit):
                raise PreparationError(f"fetched object is not commit {commit}: {remote}")
    return repo


def _pinned_files(repo, commit, paths):
    names = [f"{commit}:{_safe_relative_path(path, 'Git file')}" for path in paths]
    result = subprocess.run(
        ["git", "-C", str(repo), "cat-file", "--batch"],
        input=("\n".join(names) + "\n").encode(),
        capture_output=True,
        env=_git_env(offline=True),
    )
    if result.returncode:
        raise PreparationError(
            f"cannot read {commit} from {repo}: {result.stderr.decode(errors='replace').strip()}"
        )
    stream = io.BytesIO(result.stdout)
    for path in paths:
        header = stream.readline().split()
        if len(header) != 3 or header[1] != b"blob":
            raise PreparationError(f"missing file {commit}:{path} in {repo}")
        size = int(header[2])
        data = stream.read(size)
        if len(data) != size or stream.read(1) != b"\n":
            raise PreparationError(f"incomplete Git object {commit}:{path}")
        yield data


def _check_destination(destination: Path, inputs) -> None:
    destination = destination.resolve()
    for source in inputs:
        source = source.resolve()
        if destination.is_relative_to(source) or source.is_relative_to(destination):
            raise PreparationError(f"runtime destination overlaps an input tree: {source}")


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


def preview(task, args):
    env = os.environ.copy()
    env.setdefault("PYTHON_BIN", sys.executable)
    result = subprocess.run(
        ["bash", str(ROOT / "scripts" / f"{task}.sh"), "--dry-run", *args],
        stdout=subprocess.PIPE,
        text=True,
        env=env,
        check=True,
    )
    return json.loads(result.stdout)


def verify_inference_helpers(root, model):
    helpers = {
        "C550": {"utils/matmul_precision.py": "round_tf32_rne"},
        "910C": {"ops/index_add.py": "_validate_index_add_args"},
        "S5000": {"ops/index_add.py": "_validate_index_add_args"},
    }
    package = root / "src/flag_gems"
    for name, symbol in helpers.get(model, {}).items():
        path = package / name
        if not path.is_file() or not any(
            isinstance(node, ast.FunctionDef) and node.name == symbol
            for node in ast.parse(path.read_bytes(), filename=str(path)).body
        ):
            raise ValueError(f"missing {symbol} in {path}")
    if model == "910C":
        path = package / "runtime/backend/_ascend/ops/__init__.py"
        if not any(
            isinstance(node, ast.ImportFrom)
            and node.module == "mul"
            and any(a.name == "mul" and a.asname in (None, "mul") for a in node.names)
            for node in ast.parse(path.read_bytes(), filename=str(path)).body
        ):
            raise ValueError(f"missing Ascend mul export in {path}")


def verify(root, release, selected):
    root = Path(root).resolve()
    package = root / "src/flag_gems/__init__.py"
    if not package.is_file():
        raise ValueError(f"FlagGems source tree missing: {package}")
    if release.get("task") == "inference" and selected.get("model"):
        verify_inference_helpers(root, selected["model"])
    receipt = {"source_checkout": git_checkout(root)}
    if expected := release.get("public_sources", {}).get("package_sha256"):
        receipt["package_sha256"] = verify_package(root, expected)
    return receipt


def _export_git_paths(repo, commit, target, prefix=""):
    candidates = [prefix + p for p in ("src", "conf", "pyproject.toml", "setup.py")]
    listing = _run_git("ls-tree", "-r", "-z", commit, "--", *candidates, cwd=repo, offline=True)
    names = []
    for row in listing.rstrip("\0").split("\0"):
        if not row:
            continue
        header, _, path = row.partition("\t")
        if not header.startswith(("100644 blob ", "100755 blob ")) or not path.startswith(prefix):
            continue
        names.append(path)
    if not names:
        raise ValueError(f"no FlagGems runtime files found in {commit}")
    for path, data in zip(names, _pinned_files(repo, commit, names), strict=False):
        file = target / _safe_relative_path(path[len(prefix) :], "runtime layer")
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(data)
    return len(names)


def build_from_sources(repo, commit, root, release, selected, *, cache=None, offline=False):
    """Export a pinned checkout or compose a legacy base and its overrides."""
    root.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root.parent, prefix=".flaggems-") as tmp:
        staged = Path(tmp) / "runtime"
        policy = release.get("public_sources", {})
        layers = policy.get("overrides", ())
        # A complete checkout preserves deletions, including file-to-package moves.
        if policy.get("export_commit"):
            layers = ()
            if repo is None:
                repo = _pinned_repo(cache, policy["repository"], commit, offline=offline)
        if repo is not None:
            _check_destination(root, [repo])
            _export_git_paths(repo, commit, staged)
            # A local Fork already contains its own layer. Keep the pinned upstream files.
            layers = [layer for layer in layers if layer["commit"] != commit]
        else:
            _check_destination(root, [cache / ".pinned", cache / "FlagGems"])
            base = policy["base"]
            base_repo = _pinned_repo(cache, base["repository"], base["commit"], offline=offline)
            _export_git_paths(base_repo, base["commit"], staged)
        for layer in layers:
            rev = layer["commit"]
            layer_repo = (
                repo
                if repo and _has_commit(repo, rev)
                else _pinned_repo(cache, layer["repository"], rev, offline=offline)
            )
            for name, data in zip(
                layer["files"], _pinned_files(layer_repo, rev, layer["files"]), strict=True
            ):
                target = staged / _safe_relative_path(name, "override file")
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(data)
        checked = verify(staged, release, selected)
        _publish_source_tree(staged, root)
        return checked


def prepare(args, launch):
    plan = preview(args.task, launch)
    release, selected = plan["operator_release"], plan["platform_selection"]
    info = {
        "release": release,
        "policy": selected["operator_policy"],
        "operators": selected["requested_operators"],
    }
    if release["backend"] == "native":
        if args.reproduction_repo:
            raise ValueError("Native does not use FlagGems sources")
        return dict(info, action="native")
    public = release.get("public_sources")
    if not public:
        raise ValueError(
            "preparation requires a registered platform/recipe entry in configs/operators/sources.json"
        )
    path = plan["environment"].get("GRAPHCAST_FLAGGEMS_SOURCE_ROOT")
    if not path:
        raise ValueError("set flaggems_source_root in settings or pass --flaggems-source-root")
    root = Path(path).resolve()
    commit = _commit_id(public["commit"])
    existing = release["source_verification"] == "verified"
    info.update(
        root=str(root),
        action="verify" if existing else "build",
        reproduction_commit=commit,
        reproduction_repo=str(args.reproduction_repo.resolve())
        if args.reproduction_repo
        else public["repository"],
    )
    if args.reproduction_repo and existing:
        raise ValueError("use a fresh destination for a local Git export")
    if args.dry_run:
        return dict(info, preview_only=True)
    if existing:
        # The launcher already verified the package digest.
        if release["task"] == "inference":
            verify_inference_helpers(root, selected["model"])
        checked = {
            "source_checkout": release["source_checkout"],
            "package_sha256": public["package_sha256"],
        }
    else:
        checked = build_from_sources(
            args.reproduction_repo,
            commit,
            root,
            release,
            selected,
            cache=args.cache_root,
            offline=args.offline,
        )
        release.update(
            source_verification="verified",
            source_root=str(root),
            source_checkout=checked["source_checkout"],
        )
    return dict(info, **checked, device_verified=False)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        allow_abbrev=False,
        epilog="Pass the same settings, model and workload arguments as train.sh or infer.sh.",
    )
    parser.add_argument("task", choices=("train", "infer"))
    parser.add_argument(
        "--reproduction-repo",
        type=Path,
        help="Export the selected FlagGems commit from a local Git repository",
    )
    parser.add_argument("--offline", action="store_true")
    cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "flagos"
    parser.add_argument(
        "--cache-root", type=Path, default=Path(os.environ.get("FLAGGEMS_CACHE_ROOT", cache))
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Preview without building or exporting"
    )
    args, launch = parser.parse_known_args()
    try:
        print(json.dumps(prepare(args, launch), indent=2))
    except subprocess.CalledProcessError as exc:
        return exc.returncode
    except (PreparationError, ValueError, OSError, KeyError, SyntaxError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    sys.exit(main())
