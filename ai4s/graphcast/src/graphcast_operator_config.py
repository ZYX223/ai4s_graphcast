"""Resolve a GraphCast operator profile without importing a device runtime."""

from __future__ import annotations

from typing import NamedTuple


class OperatorSelection(NamedTuple):
    requested: tuple[str, ...]
    required_observed: tuple[str, ...]
    historical_observed: tuple[str, ...] = ()


def _names(values):
    if not isinstance(values, list) or any(not isinstance(op, str) or not op.strip() for op in values):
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
            additions = {name: _names(ops) for name, ops in
                         _backend_map(data, "additional_ops_by_backend").items()}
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
            raise ValueError(f"exclusion {sorted(unknown)!r} for {backend} is not present in shared ops")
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
    return dict(status=status, hits=len(operators) - len(missing), total=len(operators), missing_ops=missing)
