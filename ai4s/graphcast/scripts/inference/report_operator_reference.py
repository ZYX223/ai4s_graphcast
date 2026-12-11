"""Operator configurations documented in the October 2026 GraphCast inference tables."""
if __package__ == "scripts.inference":
    from ..platforms.common import canonical_model
else:
    from platforms.common import canonical_model

from .operator_sources import catalog, file_reference


REPORT_COMMIT = "9c79b34b655a8b583a2cbe4049a175d99e3ca380"
REPORT_ROOT = f"https://github.com/ZYX223/ai4s_graphcast/blob/{REPORT_COMMIT}"
DOCUMENTS = {
    "performance": ("docs/graphcast-inference-performance-20261021.md",
                    "f2d76aeaa8e46769e95d0babb3bab21de2de4b6973f589561aa51f39c9e59632"),
    "coverage": ("docs/graphcast-inference-operator-coverage-20261021.md",
                 "e591639e3d3a5d3263f6d82349cf0044c2fff88808de113217f8cccd64dcdf1e"),
    "workbook": ("docs/graphcast-operators-and-coverage-20261023.xlsx",
                 "4b815e76d94dc6ff1cefce978f17d9ccc292e9260593870676ba4ae25cc140b9"),
}
MODEL_REPO = "https://github.com/flagos-adaptation-lab/flagos-graphcast-adaptation"
BASE_COMMIT = "c97b15036effc33721848561a6323d22513cd418"
SHARED_COMMIT = "ef885d531400f189faeba522197f260c35461207"
CORE = ("addmm", "cat", "native_layer_norm", "index_add_", "silu", "index", "add")
AUXILIARY = ("mul", "abs", "eq", "ne", "all")
# From the device-time workbook. The AddMM/SiLU group also contains ordinary AddMM calls.
FUSIONS = {
    "S5000": ("silu_to_tf32_fp16", "add_add_silu_to_tf32_fp16", "post_layer_norm_residual"),
    "910C": ("add_add_silu",),
    "BW1101": ("add_add_silu", "gather_gather_add_silu", "post_layer_norm_residual"),
}
# Isolated model revision, backend, full non-core operators, partial and uncounted types.
HISTORICAL_RESULTS = {
    "C550": (SHARED_COMMIT, "metax", AUXILIARY, ["copy_"], ["fill_"]),
    "S5000": ("6f18d99e198b3176a14c6647b1a3c54c0537aac9", "mthreads", ("zero_", *AUXILIARY), [], ["_copy_from"]),
    "910C": ("38814839d1a3f93cdf18d84f9e41e7c069408c37", "ascend", ("zero_", "mul", "all", "isfinite"), [], ["cat", "copy_"]),
    "BW1101": ("eb626ffc40599417d4381b6e8a1b19071a341605", "hygon", AUXILIARY, [], ["copy_", "fill_"]),
    "PPU-ZW810E": (SHARED_COMMIT, None, ("fill_", *AUXILIARY), ["copy_"], []),
}


def report_operator_reference(model):
    """Return the published domestic configuration for this model, or None for other hardware."""
    model = canonical_model(model)
    if model not in HISTORICAL_RESULTS:
        return None
    commit, backend, auxiliary, partial, uncounted = HISTORICAL_RESULTS[model]
    core_hits = [name for name in CORE if name not in uncounted]
    full = [*core_hits, *auxiliary]
    refs = catalog()["references"]
    upstream = refs["upstream-5.3.5"]
    common = refs["project-ascend-add"]
    common_url = f"{common['repository']}/tree/{common['commit']}/patches/flaggems/wip-addmm-triton-only"
    ops = {"cat": file_reference("upstream-5.3.5", "src/flag_gems/ops/cat.py"),
           "ordinary_layer_norm": file_reference("upstream-5.3.5", "src/flag_gems/ops/layernorm.py")}
    result = {
        "documents": {key: dict(path=path, sha256=sha, url=f"{REPORT_ROOT}/{path}")
                      for key, (path, sha) in DOCUMENTS.items()},
        "source_table": dict(catalog()["source_table"]),
        "model_source": dict(repository=MODEL_REPO, base_commit=BASE_COMMIT,
                             base_url=f"{MODEL_REPO}/tree/{BASE_COMMIT}", isolated_commit=commit),
        "official_base": dict(version="v5.3.5", repository=upstream["repository"], commit=upstream["commit"],
                              url=f"{upstream['repository']}/tree/{upstream['commit']}"),
        "project_addmm_archive": dict(repository=common["repository"], commit=common["commit"], url=common_url),
        "operators": ops,
        "historical_fusions": list(FUSIONS.get(model, ())),
        "historical_mixed_kernel_groups": ["addmm / addmm_silu"] if model in {"910C", "BW1101"} else [],
        "historical_coverage": dict(fully_covered=full, partial=list(partial), uncounted=list(uncounted),
                                    full_types=len(full), native_types=len(full) + len(partial) + len(uncounted),
                                    core_hits=len(core_hits), core_types=len(CORE), core_operators=list(CORE)),
    }
    if model == "PPU-ZW810E":
        # The October table identifies the frozen source. The 173 import receipt is dated November.
        ops["addmm"] = dict(reference="candidate-v2", snapshot=refs["candidate-v2"]["snapshot"])
        result["later_173_source"] = {
            "addmm": file_reference("810e-source-rows", "src/flag_gems/ops/addmm.py"),
            "ordinary_layer_norm": file_reference("810e-source-rows", "src/flag_gems/ops/layernorm.py"),
        }
        return result

    path = f"src/flag_gems/runtime/backend/_{backend}/ops/"
    addmm_ref = "candidate-v2" if model == "C550" else "project-flaggems-0518e51"
    ops["addmm"] = file_reference(addmm_ref, path + "addmm.py")
    index_add_ref = "project-flaggems-0518e51" if model == "BW1101" else "candidate-v2"
    ops["index_add_"] = file_reference(index_add_ref, path + "index_add.py")
    if model == "910C":
        result["model_source"]["additional_changes"] = "isolated candidate-project with 2D feedback for official Mul"
        ops["add"] = file_reference("project-ascend-add", path + "add.py")
        ops["mul"] = dict(file_reference("upstream-ascend-mul", path + "mul.py"),
                          export="mul", tuning=["mul_flat", "mul_broadcast_tiled"], feedback_view="[N,C]",
                          device_kernel="mul_broadcast_tiled_kernel", device_kernel_calls=400)
        cat_trial = "72b2a1a38b476df9bec0b20e8a498c1e4756d199"
        ops["cat"] = dict(file_reference("upstream-5.3.5", path + "cat.py"),
                          device_route="slice_assignment_native_copy",
                          excluded_trial=dict(commit=cat_trial, url=f"{upstream['repository']}/blob/{cat_trial}/{path}cat.py"))
        ops["copy_"] = {"device_route": "native", "reason": "recursive candidate implementation"}
    return result
