"""CPU-only checks for the historical 910C Mul registration and tuning identity."""

import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "ascend_mul_tuning", ROOT / "scripts/platforms/ascend_mul_tuning.py"
)
tuning = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tuning)


def config(meta):
    return {"META": meta, "num_stages": 3, "num_warps": 4}


def module(path, source):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(source)
    spec = importlib.util.spec_from_file_location("standalone_mul_example", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def backport(tmp_path, monkeypatch):
    base = tmp_path / "src/flag_gems"
    official = module(base / tuning.MUL_SOURCE, "def mul(a,b): return a*b\ndef mul_(a,b): pass\n")
    generic = module(base / "ops/mul.py", "def mul_(a,b): return a\n")
    monkeypatch.setattr(
        tuning, "MUL_SHA256", hashlib.sha256(Path(official.__file__).read_bytes()).hexdigest()
    )
    rows = {
        "mul_flat": [config({"BLOCK_SIZE": 2**p}) for p in range(6, 15)],
        "mul_broadcast_tiled": [
            config({"BLOCK_M": 2**m, "BLOCK_N": 2**n})
            for m in range(10)
            for n in range(5, 13)
            if m + n <= 14
        ],
        "unrelated": [{"META": {"BLOCK_SIZE": 3}}],
    }
    path = base / tuning.ASCEND / "tune_configs.yaml"
    path.write_text(yaml.safe_dump(rows))
    return (
        SimpleNamespace(__file__=str(base / "__init__.py"), mul=official.mul, mul_=generic.mul_),
        official,
        rows,
        path,
    )


def test_only_the_two_sections_are_pinned(backport):
    package, _, rows, path = backport
    report = tuning.verify_ascend_mul(package)
    assert report["sections"] == {
        "mul_flat": {"entries": 9, "sha256": tuning.SECTION_SHA256["mul_flat"]},
        "mul_broadcast_tiled": {
            "entries": 52,
            "sha256": tuning.SECTION_SHA256["mul_broadcast_tiled"],
        },
    }
    assert report["exports"]["mul_"]["path"] == "src/flag_gems/ops/mul.py"
    rows["unrelated"] = {"other": [1, 2, 3]}
    path.write_text(json.dumps(rows))
    assert tuning.verify_ascend_mul(package) == report


@pytest.mark.parametrize("key", ["mul_flat", "mul_broadcast_tiled"])
@pytest.mark.parametrize("change", ["missing", "reordered", "field"])
def test_rejects_section_drift(backport, key, change):
    package, _, rows, path = backport
    if change == "missing":
        del rows[key]
    elif change == "reordered":
        rows[key].reverse()
    else:
        rows[key][0]["num_stages"] = 1
    path.write_text(yaml.safe_dump(rows))
    with pytest.raises(ValueError, match=key):
        tuning.verify_ascend_mul(package)


def test_unified_mul_keeps_the_same_tuning_and_generic_inplace(backport, monkeypatch):
    package, _, _, _ = backport
    monkeypatch.setattr(tuning, "UNIFIED_MUL_SHA256", tuning.MUL_SHA256)
    monkeypatch.setattr(tuning, "MUL_SHA256", "standalone")
    exports = tuning.verify_ascend_mul(package)["exports"]
    assert exports["mul"]["sha256"] == tuning.UNIFIED_MUL_SHA256
    assert exports["mul_"]["path"] == "src/flag_gems/ops/mul.py"


def test_rejects_inplace_export_from_official_backport(backport):
    package, official, _, _ = backport
    package.mul_ = official.mul_
    with pytest.raises(ValueError, match="mul_ was replaced"):
        tuning.verify_ascend_mul(package)


def test_rejects_changed_official_source(backport):
    package, official, _, _ = backport
    file = Path(official.__file__)
    file.write_text(file.read_text() + "# changed\n")
    with pytest.raises(ValueError, match="must export the official"):
        tuning.verify_ascend_mul(package)
