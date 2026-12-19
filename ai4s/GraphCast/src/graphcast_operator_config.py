"""Resolve a GraphCast operator profile without importing a device runtime."""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path
from typing import NamedTuple


def package_digest(root: Path) -> str:
    """Hash a composed Git export by relative path and bytes, independent of its location."""
    root = Path(root).resolve()
    package = root / "src/flag_gems"
    if (
        not (package / "__init__.py").is_file()
        or package.resolve() != package
        or (root / "src").is_symlink()
    ):
        raise ValueError(f"FlagGems source tree missing or redirected: {package}")
    files = {}
    for directory, dirs, names in os.walk(package):
        for name in dirs + names:
            path = Path(directory) / name
            if path.is_symlink():
                raise ValueError(f"linked FlagGems source: {path}")
        if "__pycache__" in dirs:
            dirs.remove("__pycache__")
        for name in names:
            path = Path(directory) / name
            files[path.relative_to(root).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest = json.dumps(files, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(manifest.encode()).hexdigest()


def verify_package(root, expected):
    if not root:
        raise ValueError("registered FlagGems recipes require a prepared --flaggems-source-root")
    actual = package_digest(Path(root))
    if actual != expected:
        raise ValueError(f"FlagGems source mismatch at {root}: expected {expected}, got {actual}")
    return actual


def verify_loaded_modules(python_root):
    """A preloaded module bypasses meta_path, even with an explicit source finder."""
    package = Path(python_root).resolve() / "flag_gems"
    # FlagGems also imports vendor packages by short names such as _metax.ops.
    namespaces = {"flag_gems"}
    for vendor in (package / "runtime/backend").glob("_*"):
        if vendor.is_dir() and not vendor.name.startswith("__"):
            namespaces.add(vendor.name)
    for name, module in tuple(sys.modules.items()):
        if module is None or name.partition(".")[0] not in namespaces:
            continue
        origin = getattr(module, "__file__", None)
        locations = list(getattr(module, "__path__", ()))
        if origin:
            locations.append(origin)
        if name == "flag_gems" and (
            not origin or Path(origin).resolve() != package / "__init__.py"
        ):
            raise ValueError(f"unexpected FlagGems package origin: {origin}")
        for location in locations:
            if not Path(location).resolve().is_relative_to(package):
                raise ValueError(f"unexpected FlagGems module origin: {name} at {location}")


def expand_operator_config(data, base_dir: Path, loader):
    """Resolve optional ``extends`` inheritance relative to ``base_dir``."""
    if not isinstance(data, dict) or not data.get("extends"):
        return data
    parent_ref = data["extends"]
    if not isinstance(parent_ref, str) or not parent_ref.strip():
        raise ValueError("extends must be a nonempty relative path")
    parent_path = (base_dir / parent_ref).resolve()
    parent = expand_operator_config(loader(parent_path), parent_path.parent, loader)
    if not isinstance(parent, dict):
        raise ValueError(f"parent operator profile must be a mapping: {parent_path}")
    merged = dict(parent)
    merged.update(
        {
            k: v
            for k, v in data.items()
            if k not in ("extends", "ops", "additional_ops_by_backend", "exclude_ops_by_backend")
        }
    )
    if "ops" in data:
        merged["ops"] = list(dict.fromkeys([*(parent.get("ops") or ()), *data["ops"]]))
    for key in ("additional_ops_by_backend", "exclude_ops_by_backend"):
        if key in data:
            combined = dict(parent.get(key) or {})
            for backend, ops in data[key].items():
                combined[backend] = list(dict.fromkeys([*(combined.get(backend) or ()), *ops]))
            merged[key] = combined
    return merged


class OperatorSelection(NamedTuple):
    requested: tuple[str, ...]
    required_observed: tuple[str, ...]
    historical_observed: tuple[str, ...] = ()


def _names(values):
    if not isinstance(values, list) or any(
        not isinstance(op, str) or not op.strip() for op in values
    ):
        raise ValueError("expected a list of nonempty operator names")
    return tuple(dict.fromkeys(op.strip() for op in values))


def _backend_map(data, key):
    values = data.get(key, {})
    if not isinstance(values, dict) or any(not isinstance(k, str) or not k.strip() for k in values):
        raise ValueError(f"{key} must be a mapping of backend names")
    return values


def resolve_operator_selection(data, vendor: str | None) -> OperatorSelection:
    """Return the ordered registrations and the calls the rollout log must contain."""
    if not isinstance(data, dict):
        raise ValueError("operator profile must be a mapping")
    version = data.get("version")
    exclusions = {}
    dispatch = {}
    historical = {}
    additions = {}
    if version == 1:
        variants = _backend_map(data, "platform_ops")
        if vendor is None and variants:
            raise ValueError("backend selection is deferred to the worker")
        base = _names(variants.get(vendor, data.get("default_ops")))
    elif version in (2, 3):
        base = _names(data.get("ops"))
        exclusions = _backend_map(data, "exclude_ops_by_backend")
        if version == 3:
            additions = {
                name: _names(ops)
                for name, ops in _backend_map(data, "additional_ops_by_backend").items()
            }
            dispatch = _backend_map(data, "required_dispatch")
            historical = _backend_map(data, "historical_dispatch")
        if vendor is None and (exclusions or additions or dispatch or historical):
            raise ValueError("backend selection is deferred to the worker")
    else:
        raise ValueError(f"unsupported operator profile version {version!r}")
    if not base:
        raise ValueError("expected a nonempty operator list")

    def ordered_ops(backend):
        extra = additions.get(backend, additions.get("default", ()))
        return tuple(dict.fromkeys(base + extra))

    for backend, omitted in exclusions.items():
        unknown = set(_names(omitted)).difference(ordered_ops(backend))
        if unknown:
            raise ValueError(
                f"exclusion {sorted(unknown)!r} for {backend} is not present in shared ops"
            )
    omit = _names(exclusions.get(vendor, []))
    requested = tuple(op for op in ordered_ops(vendor) if op not in omit)
    if not requested:
        raise ValueError("empty operator list after exclusions")

    def dispatch_ops(rule):
        ops = requested if rule == "all" else _names(rule)
        if not ops or not set(ops).issubset(requested):
            raise ValueError("dispatch rule must be a nonempty subset of requested operators")
        return ops

    required = dispatch_ops(dispatch.get(vendor, dispatch.get("default", "all")))
    comparison = dispatch_ops(historical[vendor]) if vendor in historical else ()
    return OperatorSelection(requested, required, comparison)


def frontend_call_check(operators, counts):
    """Count operator types with a positive frontend call count in this run."""
    counts = counts if isinstance(counts, dict) else {}
    missing = []
    status = "passed"
    for op in operators:
        n = counts.get(op)
        if type(n) is not int or n < 0:
            status = "unverified"
            missing.append(op)
        elif n == 0:
            missing.append(op)
    if missing and status == "passed":
        status = "failed_missing_ops"
    return {
        "status": status,
        "hits": len(operators) - len(missing),
        "total": len(operators),
        "missing_ops": missing,
    }
