#!/usr/bin/env python3
"""Record a replayable source diff against the pinned official v5.4.0 tree."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "_correction_runtime_checker", ROOT / "scripts/validation/run_flaggems_training.py")
entry = importlib.util.module_from_spec(spec)
spec.loader.exec_module(entry)


def make_manifest(official, candidate, patch):
    baseline = entry.load_runtime_lock("official")
    before = entry.verify_runtime(official, baseline)
    after = entry.runtime_hashes(candidate)
    changes = {name: {"before_sha256": before.get(name), "after_sha256": after.get(name)}
               for name in sorted(before.keys() | after.keys()) if before.get(name) != after.get(name)}
    if not changes or not patch:
        raise ValueError("recorded corrections require changed runtime files and a nonempty diff")
    lock = {**baseline, "source_kind": "approved_v540_corrections",
        "runtime_files": len(after), "runtime_manifest_sha256": hashlib.sha256(json.dumps(
            after, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
        "baseline_runtime_manifest_sha256": baseline["runtime_manifest_sha256"],
        "patch_sha256": hashlib.sha256(patch).hexdigest(), "changes": changes}
    entry.validate_runtime_hashes(after, lock, baseline=baseline)
    return lock


def git(root, *args, expected=(0,)):
    result = subprocess.run(["git", "-C", str(root), *args], capture_output=True)
    if result.returncode not in expected:
        raise ValueError(result.stderr.decode(errors="replace"))
    return result.stdout


def source_diff(candidate):
    patch = git(candidate, "diff", "--binary", "--full-index", "HEAD")
    for encoded in git(candidate, "ls-files", "--others", "--exclude-standard", "-z").split(b"\0"):
        if encoded:
            name = encoded.decode()
            if (candidate / name).is_symlink():
                raise ValueError("refuse an untracked source symlink: " + name)
            patch += git(candidate, "diff", "--no-index", "--binary", "--full-index",
                         "--", "/dev/null", name, expected=(0, 1))
    return patch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--official", required=True, type=Path)
    parser.add_argument("--candidate", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    official, candidate = args.official.resolve(), args.candidate.resolve()
    baseline = entry.load_runtime_lock("official")
    for tree in (official, candidate):
        if (Path(git(tree, "rev-parse", "--show-toplevel").decode().strip()).resolve() != tree
                or git(tree, "rev-parse", "HEAD").decode().strip() != baseline["commit"]):
            parser.error("both trees must be rooted at the exact official v5.4.0 base commit")
    if git(official, "status", "--porcelain"):
        parser.error("official reference checkout must remain clean")
    patch = source_diff(candidate)
    lock = make_manifest(official, candidate, patch)
    if source_diff(candidate) != patch or entry.verify_runtime(candidate, lock) != entry.runtime_hashes(candidate):
        parser.error("candidate changed while recording; retry after edits stop")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    (args.output_dir / "corrections.patch").write_bytes(patch)
    (args.output_dir / "runtime-lock.json").write_text(json.dumps(lock, indent=2) + "\n")
    print(json.dumps(dict(runtime_files=lock["runtime_files"], changed_runtime_files=len(lock["changes"]),
                         patch_sha256=lock["patch_sha256"], output=str(args.output_dir.resolve()),
                         correctness="not_certified_by_source_identity", performance_eligible=False)))


if __name__ == "__main__":
    main()
