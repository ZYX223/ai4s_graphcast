"""Release matrix through the public shell entries. No model or accelerator imports."""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FORK_REVISION = "b4edff38"
# Golden prefixes cover ordered (op, origin, path, pinned commit), independently
# recovered from the published mappings. GraphCast adapters run from this checkout.
# model: TF32 peak, inference revision, TF32 rollout mapping
MODELS = {
    "H100": (480.61, None, "4f53cda18c2baa0c"),
    "C550": (132.49, FORK_REVISION, "f102ba4bc8e1c83f"),
    "BW1101": (170.3936, FORK_REVISION, "54f85864802f3f93"),
    "PPU-ZW810E": (59.81, FORK_REVISION, "4940e4656362b673"),
    "S5000": (224.07, FORK_REVISION, "c9a5f107183400ae"),
    "910C": (182.565, FORK_REVISION, "83fee3b7f311d79b"),
}
# Each row exercises the only shipping training recipe for that model.
TRAIN = [
    ("H100", "standard", "train resume short8", None, "", "4f53cda18c2baa0c"),
    (
        "PPU-ZW810E",
        "standard",
        "train resume short8 coverage",
        FORK_REVISION,
        "ptg_clip layernorm",
        "4bfe2c5cc83c89f9",
    ),
    (
        "C550",
        "c550-c03e",
        "train resume short8 coverage",
        FORK_REVISION,
        "clip layernorm",
        "524e2270cedecd07",
    ),
    (
        "BW1101",
        "bw1101-native-dw",
        "train resume short8 coverage",
        FORK_REVISION,
        "feature_fusion native_dw layernorm clip",
        "69b0cee3cf1f337c",
    ),
    (
        "910C",
        "910c-v16-hybrid-mm",
        "train resume short8 coverage",
        FORK_REVISION,
        "copy layernorm clip project hybrid_mm",
        "c057e0c731a911ae",
    ),
    (
        "S5000",
        "s5000-matrix90",
        "train resume short8 coverage",
        FORK_REVISION,
        "layernorm",
        "2a4ea23ab07d0c9e",
    ),
]


def preview(task, model, args, revision, digest):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("GRAPHCAST_", "FLAGOS_"))}
    env["PYTHON_BIN"] = sys.executable
    cmd = ["bash", f"scripts/{task}.sh", "--platform", model, "--dry-run", *args]
    plan = json.loads(subprocess.check_output(cmd, cwd=ROOT, env=env, timeout=30))
    selection = plan["platform_selection"]
    assert selection["model"] == model and selection["actual_coverage"] == "unverified"
    assert plan["requested_backend"] == ("native" if model == "H100" else "flaggems")
    operators = selection["operators"]
    assert (operators["commit"] or "")[:8] == (revision or "")
    if revision:
        release = plan["operator_release"]
        assert release["source_verification"] == "pending"
        assert len(release["public_sources"]["package_sha256"]) == 64
    ops = operators["ops"]
    assert set(ops) == set(selection["requested_operators"])
    ordered = [
        (
            n,
            ops[n]["origin"],
            ops[n]["file"],
            ops[n]["commit"] if ops[n]["origin"] != "graphcast" else None,
        )
        for n in selection["requested_operators"]
    ]
    assert hashlib.sha256(json.dumps(ordered).encode()).hexdigest()[:16] == digest
    if model == "C550":
        assert ops["addmm"]["file"] == "src/flag_gems/runtime/backend/_metax/ops/addmm.py"
        assert "symbol" not in ops["addmm"]
        assert ops["index_add_"]["file"] == "src/flag_gems/runtime/backend/_metax/ops/index_add.py"
        assert (
            ops["index_add_"]["delegates_to"]["index_add_"]["file"]
            == "src/flag_gems/ops/index_add.py"
        )
    if model == "PPU-ZW810E":
        addmm = ops["addmm"]
        assert addmm["file"] == "src/flag_gems/runtime/backend/_thead/ops/addmm.py"
        kernel = addmm["delegates_to"]["addmm_kernel"]
        assert kernel["file"] == "src/flag_gems/ops/addmm.py"
        assert kernel["commit"] == addmm["commit"] == operators["commit"]
    return plan, selection, operators


@pytest.mark.parametrize(
    "model,recipe,mode,revision,adapters,digest",
    [
        (model, recipe, mode, rev, adapters, digest)
        for model, recipe, modes, rev, adapters, digest in TRAIN
        for mode in modes.split()
    ],
)
def test_train(model, recipe, mode, revision, adapters, digest):
    args = ["--resume-checkpoint", "cp36.pt"] if mode == "resume" else ["--mode", mode]
    plan, selected, operators = preview("train", model, args, revision, digest)
    assert (plan["mode"], selected["recipe"], selected["adapters"]) == (
        mode,
        recipe,
        adapters.split(),
    )
    assert mode in selected["supported_modes"]
    if revision:
        assert (
            operators["list"] == "configs/operators/policies/training/graphcast_training_full.yaml"
        )
    assert (plan["mp"], plan["dp"], plan["global_batch_size"]) == (1, 1, 2)
    assert plan["requested_precision"] == "tf32_hf32"
    argv = plan["engine_argv"]
    assert "--save-rollout-inputs-on-cpu" not in argv
    assert float(argv[argv.index("--peak-tflops-per-device") + 1]) == (
        495 if model == "H100" else MODELS[model][0]
    )
    assert selected["available_recipes"] == ([] if recipe == "standard" else [recipe])
    variant = {"H100": "h100-v2", "PPU-ZW810E": "mesh4", "C550": "mesh4"}.get(model, recipe)
    assert argv[argv.index("--training-variant") + 1] == variant
    assert argv[argv.index("--single-step-rollout-checkpoint") + 1] == "disabled"
    projection = argv[argv.index("--mesh-edge-input-projection") + 1]
    assert projection == ("factorized" if model != "H100" else "concatenated")
    expected = {
        "variant": variant,
        "retain_last_lead": True,
        "long_rollout_grid2mesh_checkpoint": False,
        "long_rollout_mesh_group": 1 if model in ("910C", "BW1101") else 4,
        "reuse_windows": model in ("H100", "S5000", "BW1101"),
    }
    if model == "BW1101":
        expected.update(
            mesh_steps_retained=15,
            mesh_step_checkpoint_replay=[16],
            grid2mesh_stage_checkpoint=True,
            single_step_rollout_checkpoint=False,
            stack_on_cpu=True,
            silu_xw=True,
        )
    assert plan["activation_policy"] == expected
    if mode == "resume":
        assert argv[argv.index("--resume-training-checkpoint") + 1] == "cp36.pt"
        assert argv[argv.index("--init-mode") + 1] == "checkpoint"
        assert "--init-checkpoint" not in argv and "--allow-pretrained-era5-init" not in argv
        assert "sampling" not in plan
    if mode == "coverage":
        control = plan["native_control"]
        assert control["reuse_policy"] == "auto"
        command = control["launch_command"]
        engine = str(ROOT / "scripts/training/run_official_epoch_training.py")
        expected = argv.copy()
        if model == "910C":
            expected.append("--save-rollout-inputs-on-cpu")
        for flag in ("--run-dir", "--save-checkpoint"):
            index = expected.index(flag) + 1
            assert "native-control" in Path(command[command.index(flag) + 1]).parts
            expected[index] = command[command.index(flag) + 1]
        assert command[command.index(engine) + 1 :] == expected
        assert control["environment"]["GRAPHCAST_FLAGOS_MODE"] == "off"
        assert control["environment"]["GRAPHCAST_FLAGGEMS_SOURCE_ROOT"] == ""
        assert not any(
            Path(arg).name in {"training_adapters.py", "pinned_formal38.py", "short8.py"}
            for arg in command
        )
    else:
        assert "native_control" not in plan
    if mode in ("short8", "coverage"):
        short = [1, 1, 1, 6, 6, 6, 12, 12]
        expected = short if mode == "short8" else [1, *range(1, 13)]
        sampling = plan["sampling"]
        assert sampling["rollout_budget"] == expected
        assert sampling["min_updates"] == sampling["max_updates"] == len(expected)
        assert sampling["timed_steps"] == ([2, 3, 5, 6, 7, 8] if mode == "short8" else [])
        assert sampling.get("profiled_steps", []) == (
            list(range(2, 14)) if mode == "coverage" else []
        )
        assert not sampling["checkpoint_written"]
        assert plan["stop_at_update"] == len(expected) and not plan["formal_mfu_eligible"]
    else:
        assert plan["stop_at_update"] == 38
    fusions = {n for n, route in operators["fusions"].items() if route["enabled"]}
    assert fusions == (
        {"cat_rne", "silu_rne", "gather_add_add"}
        if "native_dw" in adapters
        else {"cat_rne", "silu_rne", "gather_add_add", "backward_dy_reuse"}
        if recipe == "s5000-matrix90"
        else {"gather_add_add", "cat_rne_pair", "silu_rne_pair", "backward_dy_reuse"}
        if model == "C550"
        else {
            "gather_add_add",
            "cat_rne_pair",
            "silu_rne_pair",
            "backward_dy_reuse",
            "projection_xw_reuse",
        }
        if model == "PPU-ZW810E"
        else {"index_add_grouped_", "gather_add_add"}
        if "project" in adapters
        else set()
    )
    if model in ("C550", "PPU-ZW810E"):
        routes = operators["fusions"]
        for name in ("cat_rne_pair", "silu_rne_pair"):
            assert routes[name]["implementation"]["file"] == f"src/flag_gems/fused/{name}.py"
            assert routes[name]["implementation"]["commit"] == operators["commit"]
            assert routes[name]["model"]["file"].endswith("/projection_rne.py")
        if model == "PPU-ZW810E":
            assert operators["ops"]["mm"]["delegates_to"]["mm_rne"]["file"].endswith(
                "/_thead/ops/mm.py"
            )
    if "gather_add_add" in fusions:
        impl = operators["fusions"]["gather_add_add"]["implementation"]
        assert impl["origin"] == "fork" and impl["commit"] == operators["commit"]
        if model == "910C":
            assert impl["file"].endswith("/_ascend/ops/gather_gather_add.py")
            grouped = operators["fusions"]["index_add_grouped_"]["implementation"]
            assert grouped["file"] == operators["ops"]["index_add_"]["file"]
        elif model == "S5000":
            assert impl["file"].endswith("/_mthreads/ops/gather_gather_add.py")
            assert (
                operators["fusions"]["gather_add_add"]["fallback"]["file"]
                == "src/flag_gems/fused/gather_gather_add.py"
            )
        else:
            assert impl["file"] == "src/flag_gems/fused/gather_gather_add.py"
    if recipe == "s5000-matrix90":
        routes = operators["fusions"]
        for name in ("cat_rne", "silu_rne"):
            assert routes[name]["implementation"]["commit"] == operators["commit"]
            assert routes[name]["model"]["file"].endswith("/s5000_gemm.py")
        reuse = routes["backward_dy_reuse"]["implementation"]
        assert reuse["origin"] == "graphcast" and reuse["file"].endswith("/s5000_gemm.py")
    assert set(operators.get("scoped_ops", {})) == set(selected["adapters"]) & {
        "clip",
        "ptg_clip",
        "copy",
        "project",
    }
    if "ptg_clip" in selected["adapters"]:
        assert operators["ops"]["native_layer_norm"]["file"].endswith("/_thead/ops/layernorm.py")
        assert operators["ops"]["layer_norm_backward"]["file"] == "src/flag_gems/ops/layernorm.py"
        assert set(selected["scoped_operators"]["ptg_clip"]) <= set(
            operators["scoped_ops"]["ptg_clip"]["ops"]
        )
    if "clip" in selected["adapters"] or "ptg_clip" in selected["adapters"]:
        key = "ptg_clip" if "ptg_clip" in selected["adapters"] else "clip"
        scope = operators["scoped_ops"][key]
        assert scope["adapter_sources"][0]["file"].endswith("/training_clip_routing.py")
        norm = scope["ops"]["aten._foreach_norm.Scalar"]
        if model == "910C":
            assert norm["_foreach_norm"]["origin"] == "official"
            assert norm["_foreach_norm"]["file"].endswith("/ops/_foreach_reduction.py")
        else:
            assert set(norm) == {"vector_norm"}
    if model in ("C550", "BW1101", "PPU-ZW810E"):
        assert operators["extra_groups"] == ["index_bounds", "neg", "foreach_official"]
        ops = operators["ops"]
        assert "foreach_norm" not in ops
        assert all(ops[k]["origin"] == "official" for k in ("ge_scalar", "lt_scalar", "neg"))
        batch = {k: v for k, v in ops.items() if k.startswith("_foreach_")}
        assert len(batch) == 7
        for name, source in batch.items():
            module = "_foreach_unary" if name == "_foreach_sqrt" else "_foreach_binary"
            assert (
                source["origin"] == "official"
                and source["file"] == f"src/flag_gems/ops/{module}.py"
            )
    if recipe == "bw1101-native-dw":
        assert selected["scoped_operators"] == {"clip": ["foreach_norm"]}
        assert ops["addmm"]["file"].endswith("/_hygon/ops/addmm/addmm.py")
        for name in ("cat_rne", "silu_rne"):
            route = operators["fusions"][name]
            assert route["implementation"]["file"].endswith(f"/_hygon/ops/{name}.py")
            assert route["implementation"]["commit"] == operators["commit"]
    elif "foreach" in operators.get("extra_groups", []):
        assert model == "S5000"
        ops = operators["ops"]
        batch = {k for k in ops if k.startswith("_foreach_")}
        assert len(batch) == 8 and "_foreach_norm" in batch
        for name in batch | {"layer_norm_backward", "zero_"}:
            assert ops[name]["origin"] == "official"
        assert ops["_foreach_norm"]["file"].endswith("/_mthreads/ops/_foreach_norm.py")
        assert ops["pow_tensor_scalar"]["origin"] == "fork"
    if recipe == "910c-v16-hybrid-mm":
        project = operators["scoped_ops"]["project"]
        assert [Path(f["file"]).stem for f in project["adapter_sources"]] == ["ascend910c"]
        assert project["ops"]["aten.stack.default"]["stack"]["origin"] == "official"
        assert project["ops"]["aten.clone.default"]["clone"]["origin"] == "official"
        assert project["ops"]["aten.slice_backward.default"]["slice_backward"]["file"].endswith(
            "/_ascend/ops/slice_backward.py"
        )
        sqrt = project["ops"]["aten._foreach_sqrt.default"]["_foreach_sqrt"]
        assert sqrt["origin"] == "official" and sqrt["file"].endswith("/ops/_foreach_unary.py")
    matrix = {
        name: [
            shape
            for route in binding.get("native_routes", [])
            for shape in route.get("shapes_mkn", [])
        ]
        for name, binding in operators["ops"].items()
        if name in ("mm", "addmm")
    }
    if model == "C550":
        assert matrix == {
            "mm": ["512x131072x512", "512x131072x1536", "512x327660x512", "512x327660x1536"],
            "addmm": [],
        }
        assert operators["ops"]["index_add_"]["commit"] == operators["commit"]
    elif "native_dw" in adapters:
        assert plan["activation_policy"]["mesh_steps_retained"] == 15
        assert matrix == {"mm": ["512x131072x1536"], "addmm": []}
    elif "hybrid_mm" in adapters:
        assert matrix == {"mm": ["131072x512x1536"], "addmm": ["131072x1536x512", "131072x512x512"]}
    elif recipe == "s5000-matrix90":
        assert len(matrix["mm"]) == 4 and len(matrix["addmm"]) == 2
        for name in matrix:
            for route in operators["ops"][name]["native_routes"]:
                assert route["source"]["file"].endswith("/s5000_gemm.py")
    else:
        assert not any(matrix.values())


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("mode", ("rollout", "coverage"))
def test_infer(model, mode):
    peak, revision, rollout = MODELS[model]
    args = ["--case", "configs/workloads/inference/retest-case.example.json", "--mode", mode]
    plan, selected, operators = preview("infer", model, args, revision, rollout)
    assert selected["recipe"] == "standard"
    assert plan["mode"] == mode
    assert selected["supported_modes"] == ["rollout", "coverage"]
    assert plan["requested_precision"] == "tf32"
    assert plan["peak_tflops_per_device"] == peak
    cmd = plan["launch_command"]
    assert float(cmd[cmd.index("--peak-tflops-per-device") + 1]) == peak
    assert ("--coverage-dir" in cmd) == (mode == "coverage")
    assert ("native_control" in plan) == (mode == "coverage" and model != "H100")
    if "native_control" in plan:
        assert plan["native_control"]["reuse_policy"] == "auto"
    for target, flag in (("910C", "--feedback-mul-2d"), ("PPU-ZW810E", "--np26-compat")):
        assert (flag in cmd) == (model == target)
    enabled = {op for op, route in operators["fusions"].items() if route["enabled"]}
    expected = {
        "BW1101": {
            "addmm_silu",
            "add_add_silu",
            "gather_gather_add_silu",
            "post_layer_norm_residual",
        },
        "S5000": {
            "silu_addmm",
            "add_add_silu_addmm",
            "post_layer_norm_residual",
            "addmm_silu_addmm",
            "gather_gather_add_silu_addmm",
        },
        "910C": {"addmm_silu", "add_add_silu", "post_layer_norm_residual"},
    }
    assert enabled == expected.get(model, set())
    if model == "BW1101":
        addmm = operators["ops"]["addmm"]
        assert addmm["commit"] == operators["commit"]
        assert addmm["file"].endswith("/_hygon/ops/addmm/addmm.py")
        assert operators["fusions"]["addmm_silu"]["implementation"]["file"].endswith(
            "/_hygon/ops/addmm_silu.py"
        )
        assert plan["environment"]["HIPBLASLT_ALLOW_TF32"] == "1"
    for name in enabled:
        source = operators["fusions"][name]["implementation"]
        if model in ("BW1101", "910C", "S5000") and name == "post_layer_norm_residual":
            assert source["origin"] == "official"
        else:
            assert source["origin"] == "fork" and source["commit"] == operators["commit"]
    if model == "C550":
        assert operators["fusions"] == {}
    elif revision:
        fusion = operators["fusions"]["post_layer_norm_residual"]
        if model == "PPU-ZW810E":
            assert (
                operators["ops"]["native_layer_norm"]["file"]
                == "src/flag_gems/ops/native_layer_norm.py"
            )
            assert (
                fusion["implementation"]["file"]
                == "src/flag_gems/fused/post_layer_norm_residual.py"
            )
        elif model == "BW1101":
            assert (
                fusion["implementation"]["file"]
                == "src/flag_gems/fused/post_layer_norm_residual.py"
            )
            assert "fallback" not in fusion
            for name, folder in (
                ("add_add_silu", "fused"),
                ("gather_gather_add_silu", "runtime/backend/_hygon/ops"),
            ):
                assert (
                    operators["fusions"][name]["implementation"]["file"]
                    == f"src/flag_gems/{folder}/{name}.py"
                )
        elif model == "910C":
            assert operators["ops"]["index"]["origin"] == "official"
            assert operators["ops"]["index"]["file"].endswith("/_ascend/ops/index.py")
            assert (
                fusion["implementation"]["file"]
                == "src/flag_gems/fused/post_layer_norm_residual.py"
            )
            assert "fallback" not in fusion
            for name in ("addmm_silu", "add_add_silu"):
                binding = operators["fusions"][name]
                assert binding["implementation"]["file"].endswith(f"/_ascend/ops/{name}.py")
                assert binding["fallback"]["file"] == f"src/flag_gems/fused/{name}.py"
        elif model == "S5000":
            assert (
                fusion["implementation"]["file"]
                == "src/flag_gems/fused/post_layer_norm_residual.py"
            )
            assert "fallback" not in fusion
            for name in enabled - {"post_layer_norm_residual"}:
                implementation = operators["fusions"][name]["implementation"]
                assert implementation["file"].endswith(f"/_mthreads/ops/{name}.py")
                common = operators["fusions"][name]["fallback"]
                assert common["file"] == f"src/flag_gems/fused/{name}.py"
                assert common["commit"] == operators["commit"]
                assert implementation["commit"] == operators["commit"]
        else:
            assert (
                fusion["implementation"]["file"] == "src/flag_gems/fused/post_layernorm_residual.py"
            )


@pytest.mark.parametrize("model", ["C550", "PPU-ZW810E"])
@pytest.mark.parametrize("args", [["--mode", "short8"], ["--resume-checkpoint", "old-mesh4.pt"]])
def test_mesh4_concatenated_comparison(model, args):
    plan = json.loads(
        subprocess.check_output(
            [
                "bash",
                "scripts/train.sh",
                "--platform",
                model,
                *args,
                "--mesh-edge-input-projection",
                "concatenated",
                "--dry-run",
            ],
            cwd=ROOT,
            env=dict(os.environ, PYTHON_BIN=sys.executable),
            timeout=30,
        )
    )
    assert plan["activation_policy"]["variant"] == "mesh4"
    assert plan["execution"]["mesh_edge_input_projection"] == "concatenated"
    assert "gather_add_add" not in plan["platform_selection"]["operators"]["fusions"]
