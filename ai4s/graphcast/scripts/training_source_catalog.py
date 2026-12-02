"""Resolve a training source inventory independently of machine paths."""
import json
from pathlib import Path

CATALOG = Path(__file__).resolve().parents[1] / "configs/flaggems/training_sources.json"


def catalog_policy(name):
    return json.loads(CATALOG.read_text(encoding="utf-8"))[name]


def pinned_runtime(runtime):
    name = runtime.get("git_source_profile")
    if not name:
        return runtime
    source = catalog_policy(name)
    expected = runtime.get("accepted_manifest_sha256", runtime.get("source_manifest_sha256"))
    if expected and expected != source["accepted_manifest_sha256"]:
        raise ValueError(f"training source catalog disagrees with {name}")
    return source
