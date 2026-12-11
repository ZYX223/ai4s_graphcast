"""Historical report receipts remain separate from current operator selection."""
import hashlib
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from inference.report_operator_reference import report_operator_reference


@pytest.mark.parametrize("model,commit,addmm,full,total,core,partial,uncounted", [
    ("C550", "ef885d5", "candidate-v2", 12, 14, 7, ["copy_"], ["fill_"]),
    ("S5000", "6f18d99", "project-flaggems-0518e51", 13, 14, 7, [], ["_copy_from"]),
    ("BW1101", "eb626ff", "project-flaggems-0518e51", 12, 14, 7, [], ["copy_", "fill_"]),
    ("910C", "3881483", "project-flaggems-0518e51", 10, 12, 6, [], ["cat", "copy_"]),
    ("810e", "ef885d5", "candidate-v2", 13, 14, 7, ["copy_"], []),
])
def test_published_operator_configuration(model, commit, addmm, full, total, core, partial, uncounted):
    row = report_operator_reference(model)
    for doc in row["documents"].values():
        assert doc["url"].endswith("/blob/9c79b34b655a8b583a2cbe4049a175d99e3ca380/" + doc["path"])
        assert hashlib.sha256((ROOT.parents[1] / doc["path"]).read_bytes()).hexdigest() == doc["sha256"]
    assert row["model_source"]["base_commit"] == "c97b15036effc33721848561a6323d22513cd418"
    assert row["model_source"]["isolated_commit"].startswith(commit)
    assert row["official_base"]["commit"] == "a7620cc191a0b42e040194622c5758b22a7a25dc"
    assert row["project_addmm_archive"]["url"].endswith("/patches/flaggems/wip-addmm-triton-only")
    assert row["operators"]["addmm"]["reference"] == addmm
    coverage = row["historical_coverage"]
    assert (coverage["full_types"], coverage["native_types"], coverage["core_hits"]) == (full, total, core)
    assert coverage["partial"] == partial and coverage["uncounted"] == uncounted
    assert len(set(coverage["fully_covered"])) == full
    assert set(coverage["fully_covered"]).isdisjoint(partial + uncounted)
    assert len(set(coverage["fully_covered"]) & set(coverage["core_operators"])) == core
    assert row["operators"]["ordinary_layer_norm"]["path"] == "src/flag_gems/ops/layernorm.py"


def test_910c_main_table_adopts_mul_and_excludes_experimental_cat():
    historical = report_operator_reference("910c")
    ops = historical["operators"]
    assert ops["mul"]["commit"] == "367d19367880eaf8843449abe11db4cfb7d47e03"
    assert ops["mul"]["device_kernel_calls"] == 400 and ops["mul"]["feedback_view"] == "[N,C]"
    assert ops["cat"]["path"].endswith("_ascend/ops/cat.py")
    assert ops["cat"]["device_route"] == "slice_assignment_native_copy"
    assert ops["cat"]["excluded_trial"]["commit"] == "72b2a1a38b476df9bec0b20e8a498c1e4756d199"
    assert ops["copy_"]["device_route"] == "native"


def test_810e_separates_archived_addmm_from_later_imports():
    row = report_operator_reference("PPU-ZW810E")
    historical = row["operators"]["addmm"]
    later = row["later_173_source"]["addmm"]
    assert historical["snapshot"].endswith("/candidate-v2")
    assert later["reference"] == "810e-source-rows"
    assert later["snapshot"].endswith("/source-rows") and "actual-imports.json" in later["evidence"]
    assert later["sha256"] == "411863b6552d988f654f1306f103cee1969c1335ba84176a20c2fe66e9db75a9"
    assert row["later_173_source"]["ordinary_layer_norm"]["sha256"] != row["operators"]["ordinary_layer_norm"]["sha256"]
    assert historical.get("sha256") != later["sha256"]
    assert report_operator_reference("H100") is None
    json.dumps(row)
