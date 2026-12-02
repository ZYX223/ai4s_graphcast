"""Compare registration-table source files with immutable inference references."""
from functools import lru_cache
import hashlib
import inspect
import json
from pathlib import Path
import sys

LOCK = Path(__file__).resolve().parents[2] / "configs/flaggems/inference_sources.json"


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
    filename = {"index_add_": "index_add", "zero_": "zeros", "ne_scalar": "ne"}.get(op, op) + ".py"
    paths = [f"src/flag_gems/ops/{filename}"]
    if vendor:
        paths.append(f"src/flag_gems/runtime/backend/_{vendor}/ops/{filename}")
        if op == "native_layer_norm":
            paths.append(f"src/flag_gems/runtime/backend/_{vendor}/ops/layernorm.py")
    return [file_reference(name, path)
            for name, reference in catalog()["references"].items()
            for path in paths if path in reference["files"] and reference["kind"] != "run_snapshot"]


def expected_sources(ops, profile=None, *, vendor=None):
    data = catalog()
    bindings = data["rollout_bindings"].get(profile, {})
    implementations = data.get("implementation_files", {}).get(profile, {})
    result = {}
    for op in ops:
        if op in bindings:
            ref, path = bindings[op]
            result[op] = {"status": "pinned", **_pinned_reference(ref, path)}
        else:
            hint = data["unresolved"].get(profile, {}).get(op)
            result[op] = {"status": "resolve_at_runtime",
                          "reference_candidates": reference_candidates(op, vendor)}
            if hint:
                result[op]["historical_note"] = hint
        if op in implementations:
            result[op]["implementation_files"] = [_pinned_reference(ref, path) for ref, path in implementations[op]]
    return result


def _pinned_reference(ref, path):
    pinned = file_reference(ref, path)
    pinned["identical_reference_files"] = [
        file_reference(name, path) for name, other in catalog()["references"].items()
        if name != ref and other["files"].get(path) == pinned["sha256"]
    ]
    return pinned


def registered_sources(flag_gems, ops, *, profile=None, vendor=None):
    """Report implementation files by ATen overload before timing. This is not a device trace."""
    expected = expected_sources(ops, profile, vendor=vendor)
    table = getattr(flag_gems, "FULL_CONFIG_BY_FUNC", {})
    package = Path(flag_gems.__file__).resolve().parent
    cache = {}
    result = {}
    for op, plan in expected.items():
        entries = []
        for schema, fn, *_ in table.get(op, ()):
            module = sys.modules.get(getattr(fn, "__module__", ""))
            try:
                origin = inspect.getsourcefile(fn)
            except (TypeError, ValueError):
                origin = None
            origin = origin or getattr(module, "__file__", None)
            row = {"schema": schema, "module": getattr(fn, "__module__", None),
                   "function": getattr(fn, "__qualname__", None), "status": "source_unavailable"}
            if origin and Path(origin).suffix == ".py" and Path(origin).is_file():
                file = Path(origin).resolve()
                if file not in cache:
                    digest = hashlib.sha256(file.read_bytes()).hexdigest()
                    relative = ("src/flag_gems/" + file.relative_to(package).as_posix()
                                if file.is_relative_to(package) else None)
                    matches = [name for name, ref in catalog()["references"].items()
                               if ref["files"].get(relative) == digest]
                    status = "matched_reference" if matches else "unmatched_source"
                    if file == Path(__file__).resolve().parents[2] / "src/graphcast_compat/backend.py":
                        status = "graphcast_adapter"
                    cache[file] = dict(file=str(file), path=relative, sha256=digest,
                                       matches=[file_reference(name, relative) for name in matches], status=status)
                row.update(cache[file])
            entries.append(row)
        if plan["status"] == "pinned":
            if not entries or any(row.get("path") != plan["path"] or row.get("sha256") != plan["sha256"]
                                  for row in entries):
                raise ValueError(f"{op}: registered source differs from {plan['reference']} {plan['path']}; found {entries}")
        result[op] = {"expected": plan, "registered": entries}
        # A registered wrapper and the kernel it calls can live in different files.
        for source in plan.get("implementation_files", ()):
            relative = Path(source["path"]).relative_to("src/flag_gems")
            implementation = package / relative
            digest = hashlib.sha256(implementation.read_bytes()).hexdigest() if implementation.is_file() else None
            if digest != source["sha256"]:
                raise ValueError(f"{op}: implementation file differs from {source['reference']} {relative}")
            result[op].setdefault("verified_implementation_files", []).append(source["path"])
    return result


def runtime_sources(runtime, profile=None):
    if runtime.flagos.mode != "flaggems":
        return {}
    module = sys.modules.get("flag_gems")
    if module is None or not getattr(module, "__file__", None):
        if profile:
            raise ValueError("cannot verify the selected FlagGems source")
        return {}
    return registered_sources(module, runtime.flagos.requested_ops, profile=profile, vendor=runtime.profile.name)


def operator_identity(runtime, sources, *, layernorm, feedback):
    """Bind timing and tracing to the same routing and implementation bytes across mounts."""
    registered = {}
    for name, row in sources.items():
        registered[name] = {
            "schemas": [(entry["schema"], entry.get("function"), entry.get("sha256"))
                        for entry in row["registered"]],
            "implementations": [(item["path"], item["sha256"])
                                for item in row["expected"].get("implementation_files", ())],
        }
    policy = dict(mode=runtime["flagos_mode"], requested=runtime.get("flaggems_ops"),
                  registered=registered, layernorm=layernorm, feedback=feedback,
                  variant=runtime.get("flaggems_variant"), versions=runtime.get("versions"),
                  patched=runtime.get("flaggems_patched_ops"),
                  gather=runtime.get("gather_backend"), buffer_ops=runtime.get("hygon_amdgcn_use_buffer_ops"))
    return hashlib.sha256(json.dumps(policy, sort_keys=True).encode()).hexdigest()
