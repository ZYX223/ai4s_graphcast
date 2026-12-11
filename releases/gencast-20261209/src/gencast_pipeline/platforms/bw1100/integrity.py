"""Fail closed if official model or numerical runtime bytes have changed."""

from gencast_pipeline.common.artifacts import load_json, sha256
from gencast_pipeline.platforms.bw1100.environment import (
    MODEL,
    ROOT,
    RUNTIME,
    RUNTIME_SHA,
)
from gencast.infer.bw1100.official import verify_source

FLAGTREE_CONFIG = ROOT / "configs/infer/bw1100-flagtree.json"
FLAGTREE_ROOT = ROOT / "native/bw1100/flagtree"


def verify_runtime() -> dict:
    manifest_path = RUNTIME / "runtime-manifest.json"
    if sha256(manifest_path) != RUNTIME_SHA:
        raise RuntimeError("Runtime revision changed")
    manifest = load_json(manifest_path)
    for relative, expected in manifest["files"].items():
        if sha256(RUNTIME / relative) != expected:
            raise RuntimeError("Runtime bytes changed: " + relative)
    return manifest


def verify_model() -> dict:
    return verify_source(MODEL, ROOT / "source-manifest.json")


def verify_flagtree_assets() -> dict:
    """Verify the separately versioned FlagTree code object and its audit API."""
    config = load_json(FLAGTREE_CONFIG)
    for relative, expected in config["files"].items():
        if sha256(ROOT / relative) != expected:
            raise RuntimeError("FlagTree source or artifact changed: " + relative)
    receipt = load_json(FLAGTREE_ROOT / "compile-a2/compiled.json")
    if sha256(FLAGTREE_ROOT / "compile-a2/qk.hsaco") != receipt["hsaco_sha256"]:
        raise RuntimeError("FlagTree HSACO differs from its compiler receipt")
    return config


def verify_qualification(
    directory, hcu: int, flagtree_qk: str = "off", deterministic: str = "off"
) -> None:
    names = ["selected/result.json", "fp32/result.json"]
    if flagtree_qk == "off":
        names.append("layout.json")
    reports = {name: load_json(directory / name) for name in names}
    if not all(
        report.get("passed") is True
        and report.get("GPU_executed") is True
        and int(report["physical_hcu"]) == hcu
        for report in reports.values()
    ):
        raise RuntimeError("Same-card actual qualification did not complete")
    if not all(
        report["jax"].split("+")[0] == "0.6.0"
        and report["jaxlib"].split("+")[0] == "0.6.0"
        for report in reports.values()
    ):
        raise RuntimeError("Actual gate versions differ")

    selected = reports["selected/result.json"]
    if flagtree_qk == "on":
        verify_flagtree_assets()
        receipt = load_json(FLAGTREE_ROOT / "compile-a2/compiled.json")
        if not (
            selected.get("status") == "PASSED"
            and selected.get("flagTree_QK_HCU_launches") == 6
            and selected.get("hsaco_sha256") == receipt["hsaco_sha256"]
            and selected.get("instruction_kinds") == ["v_mmac_f32_16x16x8_tf32"]
            and selected.get("runtime_manifest_sha256") == RUNTIME_SHA
            and len(selected.get("witnesses", [])) == 6
            and all(witness.get("passed") for witness in selected["witnesses"])
        ):
            raise RuntimeError("FlagTree qualification contract differs")
    else:
        for name in ("selected/result.json", "layout.json"):
            if reports[name]["runtime_manifest_sha256"] != RUNTIME_SHA:
                raise RuntimeError("Qualification runtime mismatch")
