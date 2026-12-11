"""Resolve inference source references and attest the active registration before prediction."""
from functools import lru_cache
import hashlib
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys

from platforms.common import RECIPES

ROOT = Path(__file__).resolve().parents[2]
LOCK = ROOT / RECIPES["inference"]["standard"]["operators"]["sources"]


@lru_cache(maxsize=1)
def catalog():
    return json.loads(LOCK.read_text(encoding="utf-8"))


def file_reference(ref, path):
    source = catalog()["references"][ref]
    result = {k: v for k, v in source.items() if k not in {"files", "prefix"}}
    repo_path = source.get("prefix", "") + path
    result.update(reference=ref, path=path, sha256=source["files"][path])
    if "repository" in source:
        result["url"] = f"{source['repository']}/blob/{source['commit']}/{repo_path}"
    return result


def reference_candidates(op, vendor):
    aliases = {"index_add_": "index_add", "zero_": "zeros", "ne_scalar": "ne",
               "copy_": "copy", "fill_scalar_": "fill"}
    filename = aliases.get(op, op) + ".py"
    paths = [f"src/flag_gems/ops/{filename}"]
    if vendor:
        paths.append(f"src/flag_gems/runtime/backend/_{vendor}/ops/{filename}")
        if op == "native_layer_norm":
            paths.append(f"src/flag_gems/runtime/backend/_{vendor}/ops/layernorm.py")
    return [file_reference(name, path)
            for name, reference in catalog()["references"].items()
            for path in paths if path in reference["files"] and reference["kind"] != "run_snapshot"]


def _pinned_reference(ref, path):
    pinned = file_reference(ref, path)
    pinned["identical_reference_files"] = [
        file_reference(name, path) for name, other in catalog()["references"].items()
        if name != ref and other["files"].get(path) == pinned["sha256"]
    ]
    return pinned


def expected_sources(ops, profile=None, *, vendor=None):
    data = catalog()
    if profile and profile not in data["rollout_bindings"]:
        raise ValueError(f"unknown inference source profile {profile!r}")
    bindings = data["rollout_bindings"].get(profile, {})
    implementations = data.get("implementation_files", {}).get(profile, {})
    result = {}
    for op in ops:
        if op in bindings:
            ref, path = bindings[op]
            result[op] = {"status": "pinned", **_pinned_reference(ref, path)}
        elif profile:
            raise ValueError(f"{profile}: missing pinned inference source for {op}")
        else:
            result[op] = {"status": "resolve_at_runtime",
                          "reference_candidates": reference_candidates(op, vendor)}
        if op in implementations:
            result[op]["implementation_files"] = [_pinned_reference(ref, path) for ref, path in implementations[op]]
    return result


def source_availability(sources):
    """Summarize pinned sources independently of runtime registration and dispatch."""
    files = {}
    unresolved = []
    for op, plan in sources.items():
        pins = list(plan.get("implementation_files", ()))
        if plan["status"] == "pinned":
            pins.append(plan)
        else:
            unresolved.append(op)
        for pin in pins:
            files[pin["path"], pin["sha256"]] = pin
    snapshots = {}
    repository_files = 0
    for pin in files.values():
        if any(ref.get("url") for ref in (pin, *pin.get("identical_reference_files", ()))):
            repository_files += 1
        else:
            snapshots.setdefault(pin["snapshot"], []).append(pin["path"])
    return {
        "counts": dict(requested_operators=len(sources), pinned_operators=len(sources) - len(unresolved),
                       unresolved_operators=len(unresolved), repository_files=repository_files,
                       snapshot_only_files=len(files) - repository_files),
        "required_snapshots": {name: sorted(paths) for name, paths in snapshots.items()},
        "unresolved_operators": unresolved,
    }


def _source_file(file, package):
    file = file.resolve()
    digest = hashlib.sha256(file.read_bytes()).hexdigest()
    relative = "src/flag_gems/" + file.relative_to(package).as_posix() if file.is_relative_to(package) else None
    matches = [file_reference(name, relative) for name, ref in catalog()["references"].items()
               if ref["files"].get(relative) == digest]
    return dict(file=str(file), path=relative, sha256=digest, matches=matches,
                status="matched_reference" if matches else "unmatched_source")


def _registered_row(schema, fn, package, cache):
    row = {"schema": schema, "module": getattr(fn, "__module__", None),
           "function": getattr(fn, "__qualname__", None), "status": "source_unavailable"}
    try:
        origin = inspect.getsourcefile(fn)
    except (TypeError, ValueError):
        return row
    if not origin or Path(origin).suffix != ".py" or not Path(origin).is_file():
        return row
    file = Path(origin).resolve()
    if file not in cache:
        cache[file] = _source_file(file, package)
    row.update(cache[file])
    if (file == ROOT / "src/graphcast_compat/backend.py" and schema == "index.Tensor"
            and row["function"] == "_build_graphcast_ascend_index.<locals>.graphcast_index"):
        row.update(status="graphcast_adapter", path=file.relative_to(ROOT).as_posix())
    return row


def _check_index_route(selected, entries, package, plan):
    """The registered GraphCast closure must call the pinned Ascend functions."""
    if not entries or any(row["status"] != "graphcast_adapter" for row in entries):
        raise ValueError("index.Tensor requires the GraphCast dim-1 adapter")
    if len(plan.get("implementation_files", ())) != 1:
        raise ValueError("index.Tensor requires one pinned Ascend implementation")
    implementation = plan["implementation_files"][0]
    path = package / Path(implementation["path"]).relative_to("src/flag_gems")
    for (_, fn, *_), row in zip(selected, entries):
        bound = inspect.getclosurevars(fn).nonlocals
        for variable, name in (("index_wrapper", "index_wrapper"), ("original_index", "index")):
            target = bound.get(variable)
            if (not inspect.isfunction(target) or target.__qualname__ != name
                    or Path(target.__code__.co_filename).resolve() != path):
                raise ValueError(f"index.Tensor binds an unexpected {variable}")
        row["bound_implementation"] = implementation["path"]


def registered_sources(flag_gems, ops, *, profile=None, vendor=None, locked=False, require_registrar=False):
    """Inspect the registrar's filtered callables. Never infer device dispatch from registration."""
    expected = expected_sources(ops, profile, vendor=vendor)
    table = getattr(flag_gems, "FULL_CONFIG_BY_FUNC", {})
    package = Path(flag_gems.__file__).resolve().parent
    registrar = getattr(flag_gems, "current_work_registrar", None)
    active_config = getattr(registrar, "config", None)
    evidence = "registration_table_only" if active_config is None else "registrar_config"
    if active_config is None and require_registrar:
        raise ValueError("the selected FlagGems runtime does not expose the active registrar configuration")
    if active_config is not None:
        keys = getattr(registrar, "get_all_keys", None)
        active_keys = set(keys()) if callable(keys) else None
        active_config = [item for item in active_config if active_keys is None or item[0] in active_keys]
    cache = {}
    result = {}
    for op, plan in expected.items():
        selected = table.get(op, ())
        if active_config is not None:
            schemas = {item[0] for item in selected}
            selected = [item for item in active_config if item[0] in schemas or item[0] == op
                        or getattr(item[1], "__name__", None) == op]
        entries = [_registered_row(schema, fn, package, cache) for schema, fn, *_ in selected]
        if plan.get("kind") == "graphcast_adapter":
            _check_index_route(selected, entries, package, plan)
        if locked and (not entries or any(not row.get("path") for row in entries)):
            raise ValueError(f"{op}: registered callable is unavailable or outside the locked FlagGems package")
        if plan["status"] == "pinned":
            if not entries or any(row.get("path") != plan["path"] or row.get("sha256") != plan["sha256"]
                                  for row in entries):
                raise ValueError(f"{op}: registered source differs from {plan['reference']} {plan['path']}; found {entries}")
        result[op] = {"expected": plan, "registration_evidence": evidence, "registered": entries}
        for source in plan.get("implementation_files", ()):
            relative = Path(source["path"]).relative_to("src/flag_gems")
            file = (package / relative).resolve()
            actual = _source_file(file, package) if file.is_file() else {}
            if actual.get("path") != source["path"] or actual.get("sha256") != source["sha256"]:
                raise ValueError(f"{op}: implementation file differs from {source['reference']} {relative}")
            module_name = "flag_gems." + ".".join(relative.with_suffix("").parts)
            # Some releases load vendor modules via flag_gems.runtime._vendor.
            for name in dict.fromkeys((module_name, module_name.replace(".runtime.backend._", ".runtime._"))):
                loaded = sys.modules.get(name)
                if loaded is not None:
                    origin = getattr(loaded, "__file__", None)
                    if not origin or Path(origin).resolve() != file:
                        raise ValueError(f"{op}: loaded implementation origin differs from {source['path']}: {origin}")
                    actual.setdefault("loaded_modules", []).append(name)
            result[op].setdefault("verified_implementation_files", []).append(source["path"])
            result[op].setdefault("implementation_sources", []).append(actual)
    return result


def runtime_sources(runtime, profile=None):
    if runtime.flagos.mode != "flaggems":
        return {}
    module = sys.modules.get("flag_gems")
    locked = bool(os.environ.get("GRAPHCAST_OPERATOR_LOCK_SHA256"))
    status = getattr(runtime.flagos, "status", None)
    inactive = status in {"failed", "unsupported", "disabled", "not_implemented"}
    if inactive or module is None or not getattr(module, "__file__", None):
        if profile or locked:
            raise ValueError(f"cannot verify the selected FlagGems registration: {status or 'module unavailable'}")
        expected = expected_sources(runtime.flagos.requested_ops, vendor=runtime.profile.name)
        return {op: {"expected": plan, "registration_evidence": status if inactive else "module_unavailable",
                     "registered": []} for op, plan in expected.items()}
    if locked:
        source = os.environ.get("GRAPHCAST_FLAGGEMS_SOURCE_ROOT")
        if not source or Path(module.__file__).resolve() != Path(source).resolve() / "src/flag_gems/__init__.py":
            raise ValueError("loaded FlagGems package origin differs from the locked source root")
    return registered_sources(module, runtime.flagos.requested_ops, profile=profile, vendor=runtime.profile.name,
                              locked=locked, require_registrar=bool(profile or locked))


def operator_identity(runtime, sources, *, layernorm, feedback, fused_residual=False):
    """Bind timing and tracing to the same routing and implementation bytes across mounts."""
    registered = {}
    for name, row in sources.items():
        registered[name] = {
            "evidence": row.get("registration_evidence"),
            "schemas": [(entry["schema"], entry.get("module"), entry.get("function"), entry.get("path"), entry.get("sha256"))
                        for entry in row["registered"]],
            "implementations": [(item["path"], item["sha256"])
                                for item in row.get("implementation_sources", ())],
        }
    policy = dict(mode=runtime["flagos_mode"], requested=runtime.get("flaggems_ops"),
                  registered=registered, layernorm=layernorm, feedback=feedback, fused_residual=fused_residual,
                  operator_lock_sha256=runtime.get("operator_lock_sha256"), backend=runtime.get("backend"),
                  ascend_mul_tuning=runtime.get("ascend_mul_tuning"),
                  variant=runtime.get("flaggems_variant"), versions=runtime.get("versions"),
                  imported_versions=runtime.get("imported_versions"), init_sha256=runtime.get("flaggems_package_init_sha256"),
                  patched=runtime.get("flaggems_patched_ops"),
                  gather=runtime.get("gather_backend"), buffer_ops=runtime.get("hygon_amdgcn_use_buffer_ops"))
    return hashlib.sha256(json.dumps(policy, sort_keys=True).encode()).hexdigest()


def _git_commit(tracked_file):
    """Avoid attributing an unpacked source package to its enclosing experiment repository."""
    try:
        cmd = ["git", "-C", str(tracked_file.parent)]
        tracked = subprocess.run([*cmd, "ls-files", "--error-unmatch", "--", tracked_file.name],
                                 capture_output=True, timeout=3)
        if tracked.returncode == 0:
            result = subprocess.run([*cmd, "rev-parse", "--verify", "HEAD"], capture_output=True,
                                    text=True, timeout=3, check=True)
            return result.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return None


def inference_source_receipt(runtime, *, profile=None, layernorm=False, feedback=False, fused_residual=False):
    """Record the exact configuration and effective source evidence before the first model call."""
    active = runtime.flagos.mode == "flaggems"
    sources = runtime_sources(runtime, profile)
    metadata = {**runtime.to_metadata(), "flagos_mode": runtime.flagos.mode}
    config = os.environ.get("GRAPHCAST_FLAGGEMS_CONFIG") if active else None
    explicit_ops = active and any(op.strip() for op in os.environ.get("GRAPHCAST_FLAGGEMS_OPS", "").split(","))
    config_path = Path(config).expanduser() if config and not explicit_ops else None
    metadata.update(
        operator_selection=("explicit_operators" if explicit_ops else "config") if active else "native",
        graphcast_git_commit=_git_commit(ROOT / "README.md"),
        registration_source_profile=profile or None,
        fuse_post_layer_norm_residual=fused_residual,
        flaggems_ops_config_sha256=(hashlib.sha256(config_path.read_bytes()).hexdigest()
                                   if config_path and config_path.is_file() else None),
        operator_lock_sha256=os.environ.get("GRAPHCAST_OPERATOR_LOCK_SHA256") if active else None,
        operator_lock_file=os.environ.get("GRAPHCAST_OPERATOR_LOCK_FILE") if active else None,
        registered_operator_sources=sources,
    )
    module = sys.modules.get("flag_gems") if active else None
    historical = os.environ.get("GRAPHCAST_INFERENCE_HISTORICAL_REFERENCE")
    if active and profile and historical == profile:
        from inference.report_operator_reference import report_operator_reference
        metadata["historical_operator_reference"] = report_operator_reference(profile)
    if (profile == "910C" and feedback
            and sources.get("mul", {}).get("expected", {}).get("reference") == "upstream-ascend-mul"):
        from inference.ascend_mul_tuning import verify_ascend_mul
        metadata["ascend_mul_tuning"] = verify_ascend_mul(module)
    origin = getattr(module, "__file__", None)
    if origin:
        file = Path(origin).resolve()
        metadata.update(flaggems_module_origin=str(file), flaggems_git_commit=_git_commit(file),
                        flaggems_package_init_sha256=hashlib.sha256(file.read_bytes()).hexdigest() if file.is_file() else None)
    metadata["imported_versions"] = {
        name: str(mod.__version__) for name in ("torch", "triton", "flag_gems", "torch_npu", "torch_musa")
        if (mod := sys.modules.get(name)) is not None and getattr(mod, "__version__", None) is not None
    }
    metadata["operator_identity"] = operator_identity(metadata, sources, layernorm=layernorm, feedback=feedback,
                                                      fused_residual=fused_residual)
    return metadata
