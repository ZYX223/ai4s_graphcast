"""Prepare one train or infer source tree using the public launcher's exact selection."""
import argparse
import ast
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from inference.operator_sources import catalog, expected_sources
from operator_release import checksum, fingerprint, source_files, verify_policy_files, verify_records
from prepare_flaggems_runtime import (
    PreparationError, _check_destination, _pinned_files, _pinned_repo,
    _publish_source_tree, _run_git, _safe_relative_path, prepare_pinned_recipe,
    _commit_id, reproduction_pins,
)


def preview(task, args):
    env = os.environ.copy()
    env.setdefault("PYTHON_BIN", sys.executable)
    result = subprocess.run(["bash", str(ROOT / "scripts" / f"{task}.sh"), "--dry-run", *args],
                            stdout=subprocess.PIPE, text=True, env=env, check=True)
    return json.loads(result.stdout)


def verify_inference_helpers(root, model):
    # These cross-file imports are absent from some otherwise compatible bases.
    helpers = {
        "C550": {"runtime/matmul_precision.py": "should_use_fast_float32_matmul",
                 "utils/triton_lang_extension.py": "round_to_tf32"},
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
        if not any(isinstance(node, ast.ImportFrom) and node.module == "mul"
                   and any(a.name == "mul" and a.asname in (None, "mul") for a in node.names)
                   for node in ast.parse(path.read_bytes(), filename=str(path)).body):
            raise ValueError(f"missing Ascend mul export in {path}")


def verify(root, release, selected):
    files = source_files(root)
    verify_policy_files(root, release, selected, files)
    sources = selected.get("operator_sources", {})
    if sources:
        verify_inference_helpers(root, selected.get("model"))
    # Stock MetaX 5.3.5 does not expose index_add_ or silu merely by adding their files.
    # Check the explicit imports used by the pinned package before publishing a tree.
    for op, ref in sources.items():
        path = Path(ref["path"])
        if path.parent.as_posix() != "src/flag_gems/runtime/backend/_metax/ops":
            continue
        init = root / path.parent / "__init__.py"
        imports = ast.walk(ast.parse(init.read_text(), filename=str(init)))
        if not any(isinstance(node, ast.ImportFrom) and node.module == path.stem
                   and any((alias.asname or alias.name) == op for alias in node.names)
                   for node in imports):
            raise ValueError(f"missing MetaX import for {op} in {init}; use the project inference base")
    mul = sources.get("mul", {})
    if mul.get("reference") == "upstream-ascend-mul":
        from inference.ascend_mul_tuning import ASCEND, tuning_sections
        tuning_sections(root / "src/flag_gems" / ASCEND / "tune_configs.yaml")
    if release.get("reference_lock"):
        reference = json.loads((ROOT / release["reference_lock"]).read_text())
        verify_records(reference["files"], files)
    digest = fingerprint(files)
    provenance = root / "inference-provenance.json"
    if provenance.exists() and json.loads(provenance.read_text())["source_tree_sha256"] != digest:
        raise ValueError(f"prepared inference tree differs from {provenance}")
    return dict(hashed_source_files=len(files), source_tree_sha256=digest)


def inference_pins(selected):
    """Resolve snapshot entries to byte-identical Git blobs. Model adapters stay in GraphCast."""
    pins = {}
    for row in selected["operator_sources"].values():
        for item in [row, *row.get("implementation_files", ())]:
            if item.get("kind") == "graphcast_adapter":
                continue
            path = _safe_relative_path(item["path"], "inference source")
            ref = next((r for r in [item, *item.get("identical_reference_files", ())]
                        if r.get("url") and r["sha256"] == item["sha256"]), None)
            if not ref or (path in pins and pins[path]["sha256"] != item["sha256"]):
                raise ValueError(f"missing or conflicting pinned Git source for {path}")
            pins[path] = ref
    return pins


def git_layer(name, cache, offline, target, only=None):
    """Copy only portable runtime blobs, without a checkout or Git filters."""
    ref = catalog()["references"][name]
    commit, prefix = ref["commit"], ref.get("prefix", "")
    repo = _pinned_repo(cache, ref["repository"] + ".git", commit, offline=offline)
    paths = [prefix + p for p in ("src", "conf", "pyproject.toml")]
    listing = _run_git("ls-tree", "-r", "-z", commit, "--", *paths, cwd=repo, offline=True)
    names = []
    for row in listing.rstrip("\0").split("\0"):
        header, _, path = row.partition("\t")
        if not header.startswith(("100644 blob ", "100755 blob ")) or not path.startswith(prefix):
            raise ValueError(f"unexpected runtime entry in {name}: {row}")
        names.append(path)
    if only is not None:
        wanted = [prefix + _safe_relative_path(p, "helper") for p in only]
        if not set(wanted).issubset(names):
            raise ValueError(f"missing runtime helper in {name}")
        names = wanted
    for path, data in zip(names, _pinned_files(repo, commit, names)):
        file = target / _safe_relative_path(path[len(prefix):], "runtime layer")
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(data)


def add_ascend_mul(target, name, cache, offline):
    # Only mul is backported. Keep the original mul_ and all other tuning entries.
    import yaml
    from inference.ascend_mul_tuning import ASCEND, SECTION_SHA256, tuning_sections

    ref = catalog()["references"][name]
    repo = _pinned_repo(cache, ref["repository"] + ".git", ref["commit"], offline=offline)
    path = Path("src/flag_gems") / ASCEND / "tune_configs.yaml"
    raw, = _pinned_files(repo, ref["commit"], [path.as_posix()])
    text = raw.decode()
    sections = [text[key.start_mark.index:value.end_mark.index].rstrip()
                for key, value in yaml.compose(text).value if key.value in SECTION_SHA256]
    config = target / path
    original = config.read_text(encoding="utf-8")
    if len(sections) != len(SECTION_SHA256) or SECTION_SHA256.keys() & yaml.safe_load(original).keys():
        raise ValueError("unexpected Ascend Mul tuning layout")
    config.write_text(original.rstrip() + "\n" + "\n".join(sections) + "\n", encoding="utf-8")
    tuning_sections(config)
    init = config.parent / "ops/__init__.py"
    with init.open("a", encoding="utf-8") as stream:
        stream.write('\nfrom .mul import mul\n__all__.append("mul")\n')


def build_inference(base, root, cache, offline, release, selected):
    # Use the union of the model's bindings so all default modes share one tree.
    model = selected.get("model")
    tree = catalog().get("runtime_trees", {}).get(model)
    if base is None and not tree:
        raise ValueError("no pinned inference tree for this model; supply --inference-base")
    _check_destination(root, [cache] if base is None else [base, cache])
    original = source_files(base) if base is not None else {}
    bindings = selected
    if tree and base is None:
        bindings = dict(operator_sources=expected_sources(catalog()["rollout_bindings"][model], model))
    pins = inference_pins(bindings)
    root.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root.parent, prefix=".inference-") as tmp:
        staged = Path(tmp) / "runtime"
        if base is None:
            if "training_tree" in tree:
                prepare_pinned_recipe(tree["training_tree"], cache, staged, offline)
                # The training manifest describes its own tree, not a later inference overlay.
                (staged / "retest-source-manifest.json").unlink()
            else:
                git_layer(tree["base"], cache, offline, staged)
                if "overlay" in tree:
                    git_layer(tree["overlay"], cache, offline, staged)
                for layer, paths in tree.get("helpers", {}).items():
                    git_layer(layer, cache, offline, staged, paths)
                if "mul_backport" in tree:
                    add_ascend_mul(staged, tree["mul_backport"], cache, offline)
            original = source_files(staged)
        else:
            for name, digest in original.items():
                target = staged / name
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(base / name, target)
                if checksum(target.read_bytes()) != digest:
                    raise ValueError(f"base changed during preparation: {name}")
        groups = {}
        public = release.get("public_sources")
        overrides = {path: layer for layer in public["overrides"] for path in layer["files"]} if public else {}
        for name, ref in pins.items():
            if public:
                layer = overrides.get(name, public["base"])
                groups.setdefault((layer["repository"], layer["commit"]), {})[name] = name
            else:
                prefix = catalog()["references"][ref["reference"]].get("prefix", "")
                groups.setdefault((ref["repository"], ref["commit"]), {})[name] = prefix + name
        resolved = {}
        for (remote, commit), paths in groups.items():
            repo = _pinned_repo(cache, remote.removesuffix(".git") + ".git", commit, offline=offline)
            blobs = _pinned_files(repo, commit, list(paths.values()))
            for name, data in zip(paths, blobs):
                if checksum(data) != pins[name]["sha256"]:
                    raise ValueError(f"inference Git blob differs: {name}")
                target = staged / name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(data)
                resolved[name] = f"{remote.removesuffix('.git')}/blob/{commit}/{paths[name]}"
        if bindings is not selected:
            verify(staged, {"source": {}}, bindings)
        checked = verify(staged, release, selected)
        provenance = dict(model=model, recipe=tree if base is None else None, base_sha256=fingerprint(original), **checked,
                          sources=resolved)
        (staged / "inference-provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
        _publish_source_tree(staged, root)
        return checked


def build_reproduction(repo, commit, root, release, selected, *, cache=None, offline=False):
    """Fetch unchanged files from their official commits and project changes from the Fork."""
    lock = json.loads((ROOT / release["reference_lock"]).read_text())
    manifest = "docs/graphcast/retest-source-manifest.json"
    if repo is not None:
        # An explicitly supplied local reproduction repo contains the complete pinned tree.
        groups = [(repo, commit, list(lock["files"]))]
        if release["source"].get("manifest_sha256"):
            groups[0][2].append(manifest)
        _check_destination(root, [repo])
    else:
        policy = release["public_sources"]
        remaining = set(lock["files"])
        groups = []
        _check_destination(root, [cache / ".pinned", cache / "FlagGems"])
        for layer in policy["overrides"]:
            names = layer["files"]
            if len(set(names)) != len(names) or not remaining.issuperset(names):
                raise ValueError("duplicate or unknown path in the operator source layers")
            remaining.difference_update(names)
            groups.append((layer["repository"], layer["commit"], names))
        base = policy["base"]
        groups.append((base["repository"], base["commit"], sorted(remaining)))
        if release["source"].get("manifest_sha256"):
            groups.append((policy["repository"], commit, [manifest]))
    root.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root.parent, prefix=".reproduction-") as tmp:
        staged = Path(tmp) / "runtime"
        for location, rev, paths in groups:
            git = repo if repo is not None else _pinned_repo(cache, location, rev, offline=offline)
            for name, data in zip(paths, _pinned_files(git, rev, paths), strict=True):
                target = staged / ("retest-source-manifest.json" if name == manifest else
                                   _safe_relative_path(name, "reference file"))
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(data)
        checked = verify(staged, release, selected)
        _publish_source_tree(staged, root)
        return checked


def prepare(args, launch):
    plan = preview(args.task, launch)
    release, selected = plan["operator_release"], plan["platform_selection"]
    info = dict(release=release, policy=selected["operator_policy"], operators=selected["requested_operators"])
    if release["backend"] == "native":
        if args.inference_base or args.write_operator_lock or args.reproduction_repo:
            raise ValueError("Native does not use FlagGems sources or locks")
        return dict(info, action="native")
    source = release["source"]
    if args.task == "train":
        if args.inference_base or source["kind"] != "pinned_git":
            raise ValueError("training preparation requires a pinned training policy and no inference base")
    elif not selected.get("operator_sources") or source.get("unresolved_operators"):
        raise ValueError("inference preparation requires a pinned model and operator list")
    path = plan["environment"].get("GRAPHCAST_FLAGGEMS_SOURCE_ROOT")
    if not path:
        raise ValueError(f"set {release['task']}_flaggems_source_root in settings or pass --flaggems-source-root")
    root = Path(path).resolve()
    info.update(root=str(root), action="verify" if root.exists() else "build")
    if args.inference_base and root.exists():
        raise ValueError("destination exists; omit --inference-base to verify it or choose a fresh directory")
    if args.reproduction_repo:
        if root.exists() or args.inference_base:
            raise ValueError("use a fresh destination and omit --inference-base for a reproduction export")
        commit = reproduction_pins()["flaggems"].get(release.get("reference_lock"))
        if not commit:
            raise ValueError("reproduction export requires an automatic reference lock")
        info.update(reproduction_commit=_commit_id(commit), reproduction_repo=str(args.reproduction_repo.resolve()))
    elif not args.inference_base and release.get("public_sources"):
        commit = release["public_sources"]["commit"]
        info.update(reproduction_commit=commit, reproduction_repo=release["public_sources"]["repository"])
    elif args.task == "infer" and not root.exists():
        info["inference_base"] = (str(args.inference_base.resolve()) if args.inference_base else
                                  catalog()["runtime_trees"].get(selected["model"]))
        if not info["inference_base"] and not args.dry_run:
            raise ValueError("supply --inference-base with a compatible full tree to build a new inference directory")
    if args.write_operator_lock and (args.write_operator_lock.exists() or
                                     args.write_operator_lock.resolve().is_relative_to(root) or
                                     (release.get("lock_sha256") and not release.get("reference_lock"))):
        raise ValueError("choose a fresh lock outside the source and omit any replay lock")
    if args.dry_run:
        return dict(info, preview_only=True)
    if args.inference_base and args.write_operator_lock:
        # Explicit legacy assemblies get a user lock. Never label them as the reference.
        release.pop("reference_lock", None)
        release["reference_status"] = "custom_base"
    if root.exists():
        checked = verify(root, release, selected)
    elif "reproduction_commit" in info:
        checked = build_reproduction(args.reproduction_repo, commit, root, release, selected,
                                     cache=args.cache_root, offline=args.offline)
    elif args.task == "train":
        root.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=root.parent, prefix=".training-") as tmp:
            staged = Path(tmp) / "runtime"
            prepare_pinned_recipe(info["policy"], args.cache_root, staged, args.offline)
            checked = verify(staged, release, selected)
            _publish_source_tree(staged, root)
    else:
        checked = build_inference(args.inference_base.resolve() if args.inference_base else None, root, args.cache_root, args.offline,
                                  release, selected)
    if release.get("reference_lock"):
        release["reference_status"] = "verified"
        info["reference_verified"] = True
    if args.write_operator_lock:
        locked = preview(args.task, [*launch, "--write-operator-lock", str(args.write_operator_lock)])
        actual = locked["operator_release"]
        if (actual["selection_sha256"] != release["selection_sha256"] or
                actual["source_tree_sha256"] != checked["source_tree_sha256"]):
            raise ValueError("selection or source changed during export; do not use this lock")
        info.update(lock=str(args.write_operator_lock.resolve()), lock_sha256=actual["lock_sha256"])
    return dict(info, **checked, device_verified=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False,
        epilog="Pass the same settings, model and workload arguments as train.sh or infer.sh.")
    parser.add_argument("task", choices=("train", "infer"))
    parser.add_argument("--inference-base", type=Path, help="Compatible full source for a fresh inference tree")
    parser.add_argument("--reproduction-repo", type=Path, help="Export the selected reference from a local FlagGems Git repository")
    parser.add_argument("--offline", action="store_true")
    cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "flagos"
    parser.add_argument("--cache-root", type=Path, default=Path(os.environ.get("FLAGGEMS_CACHE_ROOT", cache)))
    parser.add_argument("--write-operator-lock", type=Path)
    parser.add_argument("--dry-run", action="store_true", help="Preview without building or exporting")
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
