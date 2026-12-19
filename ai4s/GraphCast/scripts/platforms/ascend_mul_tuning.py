"""Verify the Ascend Mul implementation and rollout tuning tables."""

import hashlib
import inspect
import json
from pathlib import Path

import yaml

# FlagGems 367d19367880eaf8843449abe11db4cfb7d47e03. Section digests use
# compact, sorted-key JSON of each YAML value, preserving candidate order.
ASCEND = Path("runtime/backend/_ascend")
MUL_SOURCE = ASCEND / "ops/mul.py"
MUL_SHA256 = "3d4269688e13ba1f3dda7160a95223010c39cbbcd9fd47ce3dfe0bcb4721519b"
UNIFIED_MUL_SHA256 = "607b1855fd706eed9d446b747de6711c207ed3f524c9fd4d54bef0c676b06363"
SECTION_SHA256 = {
    "mul_flat": "a55e51a62be7863ca0d64730481de7100680e7e927bb96685520b1349d7e9e2c",
    "mul_broadcast_tiled": "8030c104c4c71873930d7d7a26be49e5a274358c80aa4936f08408b5699c964d",
}


def tuning_sections(path):
    with path.open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    result = {}
    for key, expected in SECTION_SHA256.items():
        rows = config.get(key) if isinstance(config, dict) else None
        if not isinstance(rows, list):
            raise ValueError(f"910C Ascend Mul tuning section is missing or invalid: {key}")
        encoded = json.dumps(rows, sort_keys=True, separators=(",", ":")).encode("utf-8")
        digest = hashlib.sha256(encoded).hexdigest()
        if digest != expected:
            raise ValueError(f"910C Ascend Mul tuning section differs from official 367d193: {key}")
        result[key] = {"entries": len(rows), "sha256": digest}
    return result


def verify_ascend_mul(flag_gems):
    """Check the active package exports independently of the registrar and inspect the two YAML keys."""
    package = Path(flag_gems.__file__).resolve().parent
    exports = {}
    for name in ("mul", "mul_"):
        fn = inspect.unwrap(getattr(flag_gems, name, None))
        if not inspect.isfunction(fn) or fn.__name__ != name:
            raise ValueError(f"910C FlagGems export is missing or renamed: {name}")
        actual = Path(inspect.getfile(fn)).resolve()
        if not actual.is_relative_to(package):
            raise ValueError(f"910C FlagGems export is outside the active package: {name}")
        relative = actual.relative_to(package)
        digest = hashlib.sha256(actual.read_bytes()).hexdigest()
        if name == "mul" and (
            relative != MUL_SOURCE or digest not in (MUL_SHA256, UNIFIED_MUL_SHA256)
        ):
            raise ValueError("910C mul must export the official Ascend or unified implementation")
        if name == "mul_" and (
            relative == MUL_SOURCE or digest in (MUL_SHA256, UNIFIED_MUL_SHA256)
        ):
            raise ValueError("910C mul_ was replaced by the official Ascend backport")
        exports[name] = {
            "path": f"src/flag_gems/{relative.as_posix()}",
            "sha256": digest,
            "function": name,
        }
    relative = ASCEND / "tune_configs.yaml"
    path = (package / relative).resolve(strict=True)
    if not path.is_relative_to(package):
        raise ValueError("910C Ascend tuning config is outside the active package")
    return {
        "tuning_config": f"src/flag_gems/{relative.as_posix()}",
        "sections": tuning_sections(path),
        "exports": exports,
    }
