"""Resolve a training source inventory independently of machine paths."""
import hashlib
import json
from pathlib import Path

from platforms.common import RECIPES

METAX_LAYER_NORM = "src/flag_gems/runtime/backend/_metax/ops/layernorm.py"
CATALOG = Path(__file__).resolve().parents[1] / RECIPES["training"]["standard"]["operators"]["sources"]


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


def training_manifest(raw, policy):
    """Derive the current manifest from a pinned historical inventory.

    Update the common module and, on MetaX, its vendor backward. Preserve
    ordering and formatting so both the input and output have fixed identities.
    """
    expected = policy["accepted_manifest_sha256"]
    original = policy.get("historical_manifest_sha256", expected)
    if hashlib.sha256(raw).hexdigest() != original:
        raise ValueError("historical training manifest SHA256 mismatch")
    if original != expected:
        old = b"78ff9b1465ba3af3aa68713abc8789e9869305b1a3e923b7f17e248297ee188a"
        new = b"ffaaade8511e0240427165d609e115aee648b76d57a2717966a8a545dc33b2e0"
        if json.loads(raw)["src/flag_gems/ops/layernorm.py"] != old.decode() or raw.count(old) != 1:
            raise ValueError("unexpected historical LayerNorm binding")
        raw = raw.replace(old, new)
    if "metax_backward_sha256" in policy:
        previous = json.loads(raw)[METAX_LAYER_NORM].encode()
        raw = raw.replace(previous, policy["metax_backward_sha256"].encode())
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError("derived training manifest SHA256 mismatch")
    return raw
