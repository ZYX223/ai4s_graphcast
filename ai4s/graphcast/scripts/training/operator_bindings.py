"""Describe the registrations and conditional dispatch in a pinned training release."""

import json


def training_bindings(root, reference, pins, public, selection, runtime, mode, source):
    catalog = json.loads((root / "configs/operators/provenance/training_bindings.json").read_text())
    if catalog["reviewed_commits"].get(reference) != public["commit"]:
        raise ValueError(f"{reference}: training operator bindings require review for {public['commit']}")
    files = {**catalog["common"], **catalog["models"].get(selection["model"], {}),
             **catalog["recipes"].get(reference, {})}

    def locked(path):
        item = source(path)
        if item is None:
            raise ValueError(f"{reference}: training operator file outside the source lock: {path}")
        return item

    def binding(name):
        if name not in files:
            raise ValueError(f"{reference}: missing training operator binding: {name}")
        return locked(files[name])

    ops = {name: binding(name) for name in selection["requested_operators"]}
    for name, imported in runtime.get("operator_imports", {}).items():
        if name in ops and (ops[name]["file"], ops[name]["sha256"]) != (imported["file"], imported["sha256"]):
            raise ValueError(f"{reference}: {name} disagrees with the pinned training import")

    # C550 preserves its vendor forward in the same file as the official backward function.
    for name, upstream in catalog["upstream_functions"].get(reference, {}).items():
        ops[name]["upstream_function"] = {**public["base"], **upstream, "origin": "official"}

    def model_file(path):
        return {"origin": "graphcast", "repository": pins["repositories"]["graphcast"],
                "commit": pins["graphcast"], "file": path}

    for record in catalog["native_routes"]:
        if reference not in record["recipes"]:
            continue
        for name in record["operators"]:
            route = {k: v for k, v in record.items() if k not in ("operators", "recipes", "file")}
            route["source"] = locked(record.get("file", files[name]))
            ops[name].setdefault("native_routes", []).append(route)

    adapters = selection["adapters"]
    worker_bundle = None
    if "feature_fusion" in adapters:
        job = "short8" if mode == "train" else mode
        worker_bundle = f'{runtime["diagnostic_source"]["snapshot"]}/{runtime["diagnostics"][job]["directory"]}/bundle'
    v16 = "hybrid_mm" in adapters
    if v16:
        archive = runtime["source_provenance"]["source_prefix"] + "tools/training/experiments/ascend_v16_hybrid_mm/archive"
        for name in ("mm", "addmm"):
            ops[name]["native_routes"] = [{
                "target": f"aten.{name}.default (NPU native-functional)",
                "shapes_mkn": [case.split(":")[1] for case in runtime["native_cases"] if case.startswith(name + ":")],
                "when": "Same NPU, plain strided FP32, zero offsets, A row-major; " +
                        ("B row-major." if name == "mm" else "B stride (1,K), contiguous vector bias, alpha=beta=1."),
                "source": model_file(f"{archive}/hybrid_mm_routing_r2.py"),
            }]
    if "native_dw" in adapters:
        dw = runtime["native_dw"]
        ops["mm"]["native_routes"] = [{
            "target": "aten.mm.default (boxed native CUDA/HIP kernel)",
            "shapes_mkn": [f'{dw["m"]}x{k}x{dw["n"]}' for k in dw["k"]],
            "when": f'{dw["autograd_node"]} with grad disabled, TF32 enabled, plain FP32 on the same GPU, '
                    f'zero offsets, A stride (1,{dw["m"]}), B stride ({dw["n"]},1).',
            "source": {**model_file(f'{worker_bundle}/{dw["file"]}'), "sha256": dw["sha256"]},
        }]

    # A registered public operator can delegate some inputs back to ATen.
    fallbacks = {
        "src/flag_gems/ops/copy.py": ("copy_", "aten.copy_.default", "Overlapping writes or cases sent to redispatch by copy_."),
        "src/flag_gems/runtime/backend/_ascend/ops/index.py": (
            "index", "aten.index.Tensor", "Unsupported transpose-to-front or non-adjacent advanced indexing."),
    }
    for path, (name, target, when) in fallbacks.items():
        if name in ops and ops[name]["file"] == path:
            ops[name]["native_routes"] = [{"target": target, "when": when, "source": locked(path)}]

    if "mul" in ops and ops["mul"]["file"] in (
        "src/flag_gems/ops/mul.py", "src/flag_gems/runtime/backend/_hygon/ops/mul.py"
    ):
        ops["mul"]["native_routes"] = [{
            "target": "aten.mul.Tensor / aten.mul.out", "when": "Broadcast multiply on a different device type.",
            "source": binding("mul"),
        }]
    for name in ("index_add", "index_add_"):
        if name in ops and selection["model"] in ("910C", "BW1101"):
            ops[name]["native_suboperations"] = [{
                "target": "aten.aminmax.default", "when": "Index bounds check only.", "source": binding(name),
            }]
    if files.get("native_layer_norm") == "src/flag_gems/ops/native_layer_norm.py" and "native_layer_norm" in ops:
        ops["native_layer_norm"]["delegates_to"] = {"layer_norm": locked("src/flag_gems/ops/layernorm.py")}

    scoped = {}
    for adapter, cases in catalog["scopes"].items():
        if adapter not in adapters:
            continue
        module = "ptg_clip" if adapter == "ptg_clip" else "training_" + adapter
        path = f"ai4s/graphcast/src/graphcast_compat/{module}_routing.py"
        if adapter == "clip" and worker_bundle:
            path = f"{worker_bundle}/coverage_extension.py"
        if adapter == "clip" and v16:
            path = f"{archive}/coverage_extension_npu.py"
        scoped[adapter] = {
            "source": model_file(path),
            "ops": {schema: {name: binding(name) for name in names} for schema, names in cases.items()},
            "outside_guard": ("CPU and cross-device I/O use native copy; unsupported same-NPU compute is rejected."
                              if adapter == "copy" else "Use the original dispatcher outside the gradient clip guard."),
        }
    if v16:
        # These worker-local compositions do not register their names through the operator YAML.
        scoped["project"] = {
            "source": model_file(f"{archive}/project_routes_v13.py"),
            "ops": {schema: {name: binding(name) for name in names}
                    for schema, names in catalog["project_ops"].items()},
            "outside_guard": "clone and slice_backward use the listed copy/fill paths outside the fast layout; "
                             "stack uses cat for 2–4 tensors and copies otherwise; foreach sqrt delegates outside AdamW's guard.",
        }
    return ops, scoped
