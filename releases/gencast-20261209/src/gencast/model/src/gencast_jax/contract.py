"""Pure-Python contract and asset inventory for official GenCast JAX runs."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping


EXPECTED_UPSTREAM_COMMIT = "08cf73625c9d12bd9aaa038868bcb2fe488f2a22"
EXPECTED_JAX_VERSION = "0.4.34"
EXPECTED_PRESSURE_LEVELS = (
    50,
    100,
    150,
    200,
    250,
    300,
    400,
    500,
    600,
    700,
    850,
    925,
    1000,
)
EXPECTED_CHECKPOINT = "GenCast 0p25deg <2019.npz"
EXPECTED_DATASETS = {
    1: "source-era5_date-2019-03-29_res-0.25_levels-13_steps-01.nc",
    3: "source-era5_date-2019-03-29_res-0.25_levels-13_steps-01.nc",
    30: "source-era5_date-2019-03-29_res-0.25_levels-13_steps-01.nc",
}
EXPECTED_FORCING_VARIABLES = (
    "year_progress_sin",
    "year_progress_cos",
    "day_progress_sin",
    "day_progress_cos",
)
EXPECTED_STATS = (
    "diffs_stddev_by_level.nc",
    "mean_by_level.nc",
    "min_by_level.nc",
    "stddev_by_level.nc",
)


class ContractError(ValueError):
    """The selected configuration or asset set violates the fixed contract."""


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ContractError(f"expected a JSON object: {path}")
    return value


def validate_contract(config: Mapping[str, Any]) -> None:
    implementation = config.get("implementation", {})
    model = config.get("model", {})
    rollout = config.get("rollout", {})
    attention = config.get("gpu_attention", {})
    runtime = config.get("runtime", {})
    checks = {
        "implementation.version": (implementation.get("version"), "0.2"),
        "implementation.upstream_commit": (
            implementation.get("upstream_commit"),
            EXPECTED_UPSTREAM_COMMIT,
        ),
        "model.checkpoint_name": (
            model.get("checkpoint_name"),
            EXPECTED_CHECKPOINT,
        ),
        "model.initialization_source": (
            model.get("initialization_source"),
            "era5",
        ),
        "model.latitude_points": (model.get("latitude_points"), 721),
        "model.longitude_points": (model.get("longitude_points"), 1440),
        "model.pressure_levels_hpa": (
            tuple(model.get("pressure_levels_hpa", ())),
            EXPECTED_PRESSURE_LEVELS,
        ),
        "model.output_channels": (model.get("output_channels"), 84),
        "rollout.allowed_steps": (
            tuple(rollout.get("allowed_steps", ())),
            (1, 3, 30),
        ),
        "rollout.step_hours": (rollout.get("step_hours"), 12),
        "rollout.ensemble_members": (rollout.get("ensemble_members"), 1),
        "rollout.rng_scheme": (
            rollout.get("rng_scheme"),
            "fold_in(PRNGKey(seed), ensemble_member_index=0)",
        ),
        "gpu_attention.attention_type": (
            attention.get("attention_type"),
            "triblockdiag_mha",
        ),
        "gpu_attention.mask_type": (attention.get("mask_type"), "full"),
        "gpu_attention.mandatory": (attention.get("mandatory"), True),
        "runtime.jax_api_version": (
            runtime.get("jax_api_version"),
            EXPECTED_JAX_VERSION,
        ),
        "runtime.devices_per_member": (runtime.get("devices_per_member"), 1),
        "runtime.default_matmul_precision": (
            runtime.get("default_matmul_precision"),
            "highest",
        ),
        "runtime.allowed_matmul_precision": (
            tuple(runtime.get("allowed_matmul_precision", ())),
            ("default", "highest", "tensorfloat32"),
        ),
        "runtime.default_parameter_binding": (
            runtime.get("default_parameter_binding"),
            "closed",
        ),
        "runtime.allowed_parameter_binding": (
            tuple(runtime.get("allowed_parameter_binding", ())),
            ("closed", "dynamic"),
        ),
        "runtime.default_dpm_loop_lower_binding": (
            runtime.get("default_dpm_loop_lower_binding"),
            "static",
        ),
        "runtime.allowed_dpm_loop_lower_binding": (
            tuple(runtime.get("allowed_dpm_loop_lower_binding", ())),
            ("static", "dynamic"),
        ),
        "runtime.default_rollout_state_residency": (
            runtime.get("default_rollout_state_residency"),
            "device",
        ),
        "runtime.allowed_rollout_state_residency": (
            tuple(runtime.get("allowed_rollout_state_residency", ())),
            ("device", "host"),
        ),
        "runtime.output_format": (runtime.get("output_format"), "zarr"),
    }
    mismatches = {
        name: {"actual": actual, "expected": expected}
        for name, (actual, expected) in checks.items()
        if actual != expected
    }
    if mismatches:
        raise ContractError(f"invalid official GenCast contract: {mismatches}")


def validate_asset_manifest(manifest: Mapping[str, Any]) -> None:
    objects = manifest.get("objects")
    cases = manifest.get("cases")
    if not isinstance(objects, Mapping) or not isinstance(cases, Mapping):
        raise ContractError("asset manifest requires object and case mappings")
    expected_cases = {
        "1": "era5_steps_01",
        "3": "era5_steps_01",
        "30": "era5_steps_01",
    }
    for steps, data_role in expected_cases.items():
        roles = cases.get(steps)
        if not isinstance(roles, list):
            raise ContractError(f"asset manifest has no case for {steps} steps")
        required_roles = {
            "era5_checkpoint",
            data_role,
            "diffs_stddev_by_level",
            "mean_by_level",
            "min_by_level",
            "stddev_by_level",
        }
        if set(roles) != required_roles:
            raise ContractError(
                f"asset case {steps} roles are {roles}, expected {sorted(required_roles)}"
            )
        for role in roles:
            record = objects.get(role)
            if not isinstance(record, Mapping):
                raise ContractError(f"asset role is missing: {role}")
            for key in ("relative_path", "url", "size_bytes", "md5_hex"):
                if key not in record:
                    raise ContractError(f"asset {role} is missing {key}")

    checkpoint_name = Path(str(objects["era5_checkpoint"]["relative_path"])).name
    if checkpoint_name != EXPECTED_CHECKPOINT:
        raise ContractError(f"unexpected ERA5 checkpoint: {checkpoint_name}")
    for steps_text, role in expected_cases.items():
        steps = int(steps_text)
        filename = Path(str(objects[role]["relative_path"])).name
        if filename != EXPECTED_DATASETS[steps]:
            raise ContractError(f"unexpected {steps}-step ERA5 dataset: {filename}")


def resolve_assets(
    asset_root: Path,
    manifest: Mapping[str, Any],
    steps: int,
) -> dict[str, dict[str, Any]]:
    validate_asset_manifest(manifest)
    if steps not in EXPECTED_DATASETS:
        raise ContractError(f"steps must be one of {sorted(EXPECTED_DATASETS)}")
    resolved: dict[str, dict[str, Any]] = {}
    for role in manifest["cases"][str(steps)]:
        record = dict(manifest["objects"][role])
        relative = Path(str(record["relative_path"]))
        if relative.is_absolute() or ".." in relative.parts:
            raise ContractError(f"unsafe relative asset path for {role}: {relative}")
        record["path"] = str(asset_root / relative)
        resolved[role] = record
    return resolved


def inspect_assets(
    resolved: Mapping[str, Mapping[str, Any]],
    verification: str = "none",
) -> dict[str, dict[str, Any]]:
    if verification not in {"none", "size", "md5"}:
        raise ContractError(f"unknown asset verification mode: {verification}")
    inventory: dict[str, dict[str, Any]] = {}
    for role, expected in resolved.items():
        path = Path(str(expected["path"]))
        record: dict[str, Any] = {
            "path": str(path),
            "exists": path.is_file(),
            "expected_size_bytes": int(expected["size_bytes"]),
            "expected_md5_hex": str(expected["md5_hex"]),
            "verification": verification,
        }
        if path.is_file():
            record["actual_size_bytes"] = path.stat().st_size
            record["size_matches"] = (
                record["actual_size_bytes"] == record["expected_size_bytes"]
            )
            if verification == "md5":
                digest = hashlib.md5()  # nosec B324: GCS transport integrity only.
                with path.open("rb") as handle:
                    for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
                        digest.update(block)
                record["actual_md5_hex"] = digest.hexdigest()
                record["md5_matches"] = (
                    record["actual_md5_hex"] == record["expected_md5_hex"]
                )
        inventory[role] = record
    return inventory


def verification_failures(
    inventory: Mapping[str, Mapping[str, Any]],
    verification: str,
) -> list[str]:
    failures = [role for role, record in inventory.items() if not record["exists"]]
    if verification in {"size", "md5"}:
        failures.extend(
            role
            for role, record in inventory.items()
            if record["exists"] and not record.get("size_matches", False)
        )
    if verification == "md5":
        failures.extend(
            role
            for role, record in inventory.items()
            if record["exists"] and not record.get("md5_matches", False)
        )
    return sorted(set(failures))


def semantic_asset_roles(steps: int) -> tuple[str, str]:
    if steps in EXPECTED_DATASETS:
        return "era5_checkpoint", "era5_steps_01"
    raise ContractError(f"unsupported rollout length: {steps}")
