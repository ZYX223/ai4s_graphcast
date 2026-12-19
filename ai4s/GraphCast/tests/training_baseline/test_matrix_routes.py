"""Exercise the real planner, engine argument parser and adapters without starting training."""

import hashlib
import json
from contextlib import ExitStack, contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
BW = "bw1101-native-dw"
V16 = "910c-v16-hybrid-mm"


@pytest.fixture(autouse=True)
def paths(monkeypatch):
    for folder in ("src", "scripts", "scripts/training"):
        monkeypatch.syspath_prepend(str(ROOT / folder))
    for key in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"):
        monkeypatch.delenv(key, raising=False)


@pytest.mark.parametrize("recipe", [BW, V16])
@pytest.mark.parametrize("mode", ["train", "short8", "coverage"])
def test_matrix_modes(recipe, mode, tmp_path, capsys):
    import epoch_arguments
    import run_training
    from operator_release import public_sources

    out = tmp_path / "out"
    run_training.main(["--recipe", recipe, "--mode", mode, "--output-dir", str(out), "--dry-run"])
    plan = json.loads(capsys.readouterr().out)
    selection = plan["platform_selection"]
    assert selection["supported_modes"] == ["train", "resume", "short8", "coverage"]
    assert selection["actual_coverage"] == "unverified" and not out.exists()
    ops = selection["operators"]
    assert ops["commit"] == public_sources("training/" + recipe)["commit"]
    if recipe == V16:
        assert len(ops["requested"]) == 39 and "neg" in ops["requested"]
        assert selection["scoped_operators"] == {"copy": ["copy_"]}
        assert "copy_" not in ops["requested"]
        assert selection["adapters"] == ["copy", "layernorm", "clip", "project", "hybrid_mm"]
        assert ops["native_cases"] == [
            "addmm:131072x1536x512",
            "addmm:131072x512x512",
            "mm:131072x512x1536",
        ]
        fusion = ops["fusions"]["index_add_grouped_"]
        adapter = "src/graphcast_compat/training_backend.py"
    else:
        fusion = ops["fusions"]["cat_rne"]
        adapter = "scripts/platforms/bw1101_rne.py"
        assert "native_dw" in selection["adapters"]
        assert len(ops["requested"]) == 46
        assert ops["native_dw"] == {
            "autograd_node": "AddmmBackward0",
            "m": 512,
            "n": 1536,
            "k": [131072],
        }
    route = ops["ops"]["mm"]["native_routes"][0]["source"]
    filename = "ascend910c_hybrid_mm.py" if recipe == V16 else "bw1101_native_dw.py"
    assert route["file"] == "ai4s/GraphCast/scripts/platforms/" + filename
    assert route["origin"] == "graphcast"
    assert route["commit"] == plan["operator_release"]["graphcast"]["commit"]
    assert (
        route["sha256"]
        == hashlib.sha256((ROOT / "scripts/platforms" / filename).read_bytes()).hexdigest()
    )
    assert fusion["enabled"]
    assert fusion["model"]["file"] == "ai4s/GraphCast/" + adapter
    assert fusion["model"]["sha256"] == hashlib.sha256((ROOT / adapter).read_bytes()).hexdigest()
    argv = plan["engine_argv"]
    assert plan["launch_command"][-len(argv) :] == argv
    options = epoch_arguments.parse_args(argv)
    assert options.profile_hotspots == (mode == "coverage")
    assert options.stop_after_global_step == plan["stop_at_update"]
    if mode == "train":
        assert not options.diagnostic_mode and options.stop_after_global_step == 38
        assert "sampling" not in plan and "native_control" not in plan
        return

    import matrix_diagnostics as diag

    from graphcast_compat.training_schedule import TrainingSchedule

    original = TrainingSchedule.from_dict(plan["schedule"])
    schedule = diag.diagnostic_schedule(original, options)
    budget = [1, 1, 1, 6, 6, 6, 12, 12]
    if mode == "coverage":
        budget = [1, *range(1, 13)]
    assert plan["formal_mfu_eligible"] is False and plan["sampling"]["rollout_budget"] == budget
    values = [schedule.value_for_update(i) for i in range(options.stop_after_global_step)]
    assert [v.rollout_steps for v in values] == budget
    prefix = 2 if mode == "coverage" else 3
    assert values[:prefix] == [original.value_for_update(i) for i in range(prefix)]
    assert all(v.learning_rate == 3e-7 for v in values[prefix:])
    rows = [
        {
            "step": i,
            "optimizer_step": i,
            "rollout_steps": r,
            "grad_ok": True,
            "loss": 1.0,
            "global_batch_size": 2,
            "global_micro_batch_size": 1,
            "gradient_accumulation_steps": 2,
            "valid_sample_count": 2,
            "inference_only": False,
            "end_to_end_step_seconds": r + 1,
            "training_flops": diag.per_lead_flops(
                options.mesh_edge_input_projection == "factorized"
            )
            * r,
        }
        for i, r in enumerate(budget, 1)
    ]
    if mode == "coverage":
        assert (options.profile_wait, options.profile_warmup, options.profile_active) == (1, 0, 12)
        control = plan["native_control"]
        assert control["environment"]["GRAPHCAST_FLAGOS_MODE"] == "off"
        assert control["environment"]["GRAPHCAST_FLAGGEMS_SOURCE_ROOT"] == ""
        assert any("native-control/run" in a for a in control["launch_command"])
        assert not any("pinned_formal38.py" in a for a in control["launch_command"])
        with pytest.raises(ValueError, match="profiler records"):
            diag.finish(options, rows, dict.fromkeys(range(2, 13)))
        assert (
            diag.finish(options, rows, dict.fromkeys(range(2, 14)))["actual_coverage"]
            == "unverified"
        )
    else:
        assert options.peak_tflops_per_device == (182.565 if recipe == V16 else 170.3936)
        result = diag.finish(options, rows, {})["prediction"]
        assert result["actual_updates"] == len(budget) and not result["formal_mfu_eligible"]
        assert result["diagnostic_model_mfu_pct"] == pytest.approx(
            29434.23636529152 / 208 / options.peak_tflops_per_device * 100
        )
        rows[6]["end_to_end_step_seconds"] *= 1.25
        unstable = diag.finish(options, rows, {})["prediction"]
        assert unstable["actual_updates"] == 8
        assert not unstable["curve_gate_passed"] and unstable["conditional_mfu_pct"] is None
        rows[-1]["loss"] = float("nan")
        with pytest.raises(ValueError, match="nonfinite"):
            diag.finish(options, rows, {})


@pytest.mark.parametrize("model", ["C550", "810E", "S5000", "BW1101", "910C"])
def test_coverage_uses_matching_engine_and_isolated_native_control(model, tmp_path, monkeypatch):
    import epoch_arguments
    import run_training
    import training_runners
    import training_support

    args = run_training.parser().parse_args(
        ["--platform", model, "--mode", "coverage", "--output-dir", str(tmp_path / "out")]
    )
    plan, runner = run_training.plan_training(args)
    control = plan["native_control"]
    monkeypatch.setattr(
        training_support,
        "resolve_accelerator_type",
        lambda: plan["environment"]["GRAPHCAST_ACCELERATOR_TYPE"],
    )
    engine = str(ROOT / "scripts/training/run_official_epoch_training.py")
    cmd = control["launch_command"]
    for env, argv, fused in [
        (plan["environment"], plan["engine_argv"], True),
        (control["environment"], cmd[cmd.index(engine) + 1 :], False),
    ]:
        parsed = epoch_arguments.parse_args(argv)
        assert parsed.diagnostic_mode == "coverage" and parsed.profile_hotspots
        assert parsed.save_rollout_inputs_on_cpu == (model == "910C" and not fused)
        assert parsed.stop_after_global_step == 13 and parsed.profile_active == 12
        config = training_support.profile_config(parsed, run_dir=Path(parsed.run_dir), rank=0)
        assert not config.with_flops and not config.record_shapes
        assert config.trace_only == (model != "910C")
        assert (
            epoch_arguments.use_mesh_gather_add(
                parsed.training_variant, parsed.mesh_edge_input_projection, env
            )
            is fused
        )
    assert not control["environment"]["GRAPHCAST_FLAGGEMS_OPS"]
    assert control["environment"]["FLAGOS_REPLACE"] == "0"
    if model == "S5000":
        assert control["environment"]["S5000_MATRIX90"] == "0"

    calls = []

    def capture(command, *, env):
        calls.append((command, env["GRAPHCAST_FLAGOS_MODE"]))
        return 3

    monkeypatch.setattr(training_runners.subprocess, "call", capture)
    assert runner._replace(execute=lambda *_: 2).run(args, plan) == 2
    assert calls == []
    successful = runner._replace(execute=lambda *_: 0)
    args.check_profile = True
    assert successful.run(args, plan) == 0 and not calls
    args.check_profile = False
    assert successful.run(args, plan) == 3
    assert calls == [(cmd, "off")]

    recorded = []
    monkeypatch.setattr(training_runners.subprocess, "call", lambda *a, **kw: 0)
    monkeypatch.setattr(
        "coverage_capture.save_capture", lambda plan, root: recorded.append((plan, root))
    )
    assert successful.run(args, plan) == 0
    assert recorded == [(plan, tmp_path / "out")]


@pytest.mark.parametrize("model", ["H100", "810E", "C550", "S5000", "BW1101", "910C"])
def test_resume_uses_the_same_optimizer_course_and_operators(model):
    import epoch_arguments
    import run_training

    def plan(*extra):
        args = run_training.parser().parse_args(["--platform", model, *extra])
        return run_training.plan_training(args)

    fresh, worker = plan("--pretrained-checkpoint", "init.pt")
    resume, resumed_worker = plan("--resume-checkpoint", "cp36.pt")
    assert worker == resumed_worker
    for field in (
        "schedule_digest",
        "environment",
        "activation_policy",
        "execution",
        "requested_backend",
    ):
        assert resume[field] == fresh[field]
    parsed = epoch_arguments.parse_args(resume["engine_argv"])
    assert parsed.resume_training_checkpoint == "cp36.pt" and not parsed.init_checkpoint
    assert parsed.init_mode == "checkpoint" and parsed.stop_after_global_step == 38
    assert not parsed.diagnostic_mode and not parsed.profile_hotspots


def test_h100_short8_matches_reference_and_does_not_request_flaggems():
    import epoch_arguments
    import matrix_diagnostics
    import run_training

    from graphcast_compat.training_schedule import TrainingSchedule

    args = run_training.parser().parse_args(["--platform", "H100", "--mode", "short8"])
    plan, _ = run_training.plan_training(args)
    parsed = epoch_arguments.parse_args(plan["engine_argv"])
    assert parsed.training_variant == "h100-v2" and parsed.peak_tflops_per_device == 495
    assert plan["environment"]["GRAPHCAST_FLAGOS_MODE"] == "off"
    schedule = matrix_diagnostics.diagnostic_schedule(
        TrainingSchedule.from_dict(plan["schedule"]), parsed
    )
    assert [schedule.value_for_update(i).rollout_steps for i in range(8)] == [
        1,
        1,
        1,
        6,
        6,
        6,
        12,
        12,
    ]


@pytest.mark.parametrize(
    "model,extra",
    [
        ("H100", ["--mode", "coverage"]),
        ("810E", ["--backend", "native", "--mode", "coverage"]),
        ("810E", ["--mode", "coverage", "--flaggems-ops", "mm"]),
        ("C550", ["--mode", "coverage", "--resume-checkpoint", "cp.pt"]),
        ("S5000", ["--mode", "coverage", "--max-updates", "8"]),
        ("H100", ["--mode", "short8", "--resume-checkpoint", "cp.pt"]),
    ],
)
def test_diagnostics_require_the_matching_fresh_recipe(model, extra):
    import run_training

    with pytest.raises(SystemExit) as exc:
        run_training.main(["--platform", model, *extra, "--dry-run"])
    assert exc.value.code == 2


def test_routing_is_scoped_and_requires_actual_hits(tmp_path):
    from pinned_formal38 import verify_receipts
    from platforms import bw1101
    from platforms.bw1101 import FeatureFusion

    class Model:
        def _message_step(self):
            return 1

        def _edge_chunk(self):
            return 2

    @contextmanager
    def mode(counts, annotation):
        counts["calls"] = counts.get("calls", 0) + 1
        yield

    original = Model._message_step
    with FeatureFusion(Model, mode) as adapter:
        assert Model()._message_step() + Model()._edge_chunk() == 3
    assert adapter.metadata()["counts"] == {"calls": 2} and Model._message_step is original
    (tmp_path / "feature_fusion-routing.json").write_text(
        '{"counts":{"xw_forward":2,"xw_backward":2,"cat_fused":2,"addmm_paired":2,"mesh_retained":15,"mesh_checkpointed":1}}'
    )
    (tmp_path / "native_dw-routing.json").write_text(
        '{"native_calls_by_K":{"327660":3,"131072":0}}'
    )
    with pytest.raises(ValueError, match="native_dw"):
        verify_receipts(tmp_path, {"native_dw": {"k": [327660, 131072]}}, bw1101)


@pytest.mark.parametrize("mode", ["train", "short8", "coverage"])
def test_strict15_only_changes_native_dw_replay(mode, monkeypatch, capsys):
    import run_training

    def plan(recipe):
        run_training.main(["--recipe", recipe, "--mode", mode, "--dry-run"])
        return json.loads(capsys.readouterr().out)

    selected = plan(BW)
    assert selected["activation_policy"]["mesh_steps_retained"] == 15
    assert selected["activation_policy"]["mesh_step_checkpoint_replay"] == [16]
    monkeypatch.setenv("GRAPHCAST_BW1101_STRICT15", "0")
    assert plan(BW)["activation_policy"] == selected["activation_policy"]


def test_strict15_real_mesh_checkpoint_boundary(monkeypatch):
    import torch
    from platforms.bw1101 import retain_mesh_steps

    from graphcast_compat import training_model

    model = training_model.GoogleSmallCompatibleModel
    original = model._run_graphnet_stage
    calls, checkpoints, counts = [], [], {}

    class Graph:
        message_passing_steps = 16
        node_types = ("nodes",)
        edge_types = ("mesh",)

        def __call__(self, nodes, edges, indices, **kw):
            calls.append((kw["step_start"], kw["checkpoint_chunks"]))
            return {"nodes": nodes["nodes"] * 1.01 + edges["mesh"]}, edges

    checkpoint = training_model.tracked_checkpoint

    def record(fn, *args):
        checkpoints.append(len(calls))
        return checkpoint(fn, *args)

    monkeypatch.setattr(training_model, "tracked_checkpoint", record)

    def run():
        x = torch.tensor(1.0, requires_grad=True)
        y = torch.tensor(0.5, requires_grad=True)
        nodes, _ = model._run_graphnet_stage(
            Graph(),
            {"nodes": x},
            {"mesh": y},
            {},
            checkpoint_stage=True,
            checkpoint_chunks=True,
            checkpoint_per_step=True,
        )
        nodes["nodes"].backward()
        return nodes["nodes"].item(), x.grad.item(), y.grad.item()

    reference = run()
    assert checkpoints == list(range(16))
    calls.clear()
    checkpoints.clear()
    with retain_mesh_steps(model, torch, counts):
        assert run() == reference
        assert checkpoints == [15]
        assert calls[:16] == [(i, i == 15) for i in range(16)]
        with torch.no_grad():
            model._run_graphnet_stage(
                Graph(),
                {"nodes": torch.ones(1)},
                {"mesh": torch.ones(1)},
                {},
                step_end=1,
                checkpoint_stage=True,
                checkpoint_chunks=True,
            )
        assert calls[-1] == (0, True)
        assert counts == {"mesh_retained": 15, "mesh_checkpointed": 1}
    assert model._run_graphnet_stage is original


def test_strict15_requires_observed_mesh_counts(tmp_path):
    from pinned_formal38 import verify_receipts
    from platforms import bw1101
    from training.training_profile import load_profile

    _, policy = load_profile(BW)
    (tmp_path / "native_dw-routing.json").write_text(
        '{"native_calls_by_K":{"327660":0,"131072":2}}'
    )
    counts = {
        "xw_forward": 2,
        "xw_backward": 2,
        "cat_fused": 2,
        "addmm_paired": 2,
        "mesh_retained": 14,
        "mesh_checkpointed": 1,
    }
    report = tmp_path / "feature_fusion-routing.json"
    report.write_text(json.dumps({"counts": counts}))
    with pytest.raises(ValueError, match="mesh checkpoint ratio"):
        verify_receipts(tmp_path, policy, bw1101)
    counts["mesh_retained"] = 15
    report.write_text(json.dumps({"counts": counts}))
    verify_receipts(tmp_path, policy, bw1101)


def test_platform_routes_match_the_pinned_shapes(monkeypatch):
    from platforms import ascend910c, ascend910c_hybrid_mm, bw1101, bw1101_native_dw
    from training.training_profile import load_profile

    _, policy = load_profile(BW)
    gems = SimpleNamespace(mm=json.loads)
    routing = bw1101.weight_gradients(policy, gems).routing
    assert isinstance(routing, bw1101_native_dw.NativeDW) and routing.mm is json
    assert routing.counts == {327660: 0, 131072: 0}
    with pytest.raises(ValueError, match="native dW shapes"):
        bw1101.weight_gradients({"native_dw": {"k": [327660]}}, gems)

    _, policy = load_profile(V16)
    monkeypatch.setattr(ascend910c_hybrid_mm, "HybridMatrixRouting", lambda gems, method: method)
    assert ascend910c.hybrid_matrix(policy, gems).routing == "native-functional"
    with pytest.raises(ValueError, match="native matrix shapes"):
        ascend910c.hybrid_matrix({"native_cases": []}, gems)


@pytest.fixture
def grouped_add(monkeypatch):
    import sys

    monkeypatch.setitem(
        sys.modules, "flag_gems.ops._foreach_unary", SimpleNamespace(_foreach_sqrt=object())
    )
    module = SimpleNamespace(index_add_grouped_=lambda *args: args)
    monkeypatch.setitem(sys.modules, "flag_gems.runtime.backend._ascend.ops.index_add", module)


def test_v16_graph_fusion_is_scoped_to_the_worker(grouped_add):
    import torch
    from platforms.ascend910c import project_routes

    from graphcast_compat import training_backend as backend

    device = SimpleNamespace(type="npu")
    edge = SimpleNamespace(device=device, dtype=torch.float32)
    with ExitStack() as stack:
        project_routes(stack, torch, SimpleNamespace(slice_backward=object()))
        assert backend.aggregate_edges(edge, 1, 2) == (edge, 1, 1, 2)
        # Even with the adapter active, ordinary tensors still use PyTorch.
        indices = torch.tensor([0, 0])
        out = torch.zeros(1, 1, 1)
        assert backend.aggregate_edges(out, indices, torch.ones(1, 2, 1)) is out
        assert out.item() == 2
    assert backend._grouped_index_add is None


def test_v16_unified_copy_routes_keep_layout_and_counts(grouped_add):
    import torch
    from platforms.ascend910c import project_routes

    gems = SimpleNamespace(
        clone=torch.clone,
        slice_backward=torch.ops.aten.slice_backward.default,
        cat=torch.cat,
        stack=torch.stack,
        copy_=torch.Tensor.copy_,
    )
    x = torch.arange(12.0).reshape(3, 4).t().requires_grad_()
    with ExitStack() as stack:
        routes = project_routes(stack, torch, gems).routing
        clone = routes.implementations["clone"](x, memory_format=torch.preserve_format)
        assert clone.is_contiguous() and clone.data_ptr() != x.data_ptr()
        torch.testing.assert_close(clone, x)
        clone.sum().backward()
        torch.testing.assert_close(x.grad, torch.ones_like(x))
        restored = routes.implementations["slice_backward"](clone, [5, 3], 0, 0, 4, 1)
        torch.testing.assert_close(restored, torch.cat((clone, torch.zeros(1, 3))))
        for values, dim in (
            ([x] * 3, 1),
            ([x] * 8, -1),
            ([x.sum()] * 8, 0),
            ([x, x.double()] * 3, -2),
        ):
            actual = routes.implementations["stack"](values, dim)
            torch.testing.assert_close(actual, torch.stack(values, dim))
        assert routes.record()["calls"] == {"clone": 1, "slice_backward": 1, "stack": 4}


@pytest.mark.parametrize(
    "recipe_name,expected",
    [
        (BW, ["feature_fusion", "native_dw", "layernorm", "clip"]),
        (V16, ["copy", "layernorm", "clip", "project", "hybrid_mm"]),
        ("s5000-matrix90", ["layernorm"]),
    ],
)
def test_pinned_worker_binds_only_selected_scopes(recipe_name, expected, tmp_path, monkeypatch):
    import sys

    import pinned_formal38 as worker
    from platforms import adapters, ascend910c, bw1101

    from graphcast_compat import training_adapters

    recipe, policy = worker.load_profile(recipe_name)
    defaults = worker.profile_defaults(recipe, policy)
    for key, value in recipe["environment"].items():
        monkeypatch.setenv(key, value)
    monkeypatch.setenv("GRAPHCAST_FLAGOS_MODE", "flaggems")
    monkeypatch.setenv("GRAPHCAST_FLAGGEMS_CONFIG", defaults["flaggems_config"])
    monkeypatch.setenv("GRAPHCAST_FLAGGEMS_OPS", defaults["flaggems_ops"])
    monkeypatch.setattr(worker, "verify_single_device", lambda *args: None)
    monkeypatch.setattr(worker, "import_verified_flaggems", lambda *args, **kwargs: (None, {}))
    monkeypatch.setattr(adapters, "clip", lambda *args, **kwargs: "clip")
    monkeypatch.setattr(adapters, "copy", lambda: "copy")
    monkeypatch.setattr(adapters, "layernorm", lambda: "layernorm")
    graph = SimpleNamespace(_run_graphnet_stage=object())
    original = graph._run_graphnet_stage
    model = SimpleNamespace(GoogleSmallCompatibleModel=graph)
    monkeypatch.setitem(sys.modules, "graphcast_compat", SimpleNamespace(training_model=model))
    mlp = SimpleNamespace(forward=original)
    monkeypatch.setitem(
        sys.modules, "graphcast_compat.google_small", SimpleNamespace(HaikuStyleMLP=mlp)
    )
    monkeypatch.setitem(
        sys.modules, "platforms.bw1101_silu", SimpleNamespace(fused_mlp=lambda counts: object())
    )
    fusion = SimpleNamespace(counts={})
    monkeypatch.setattr(bw1101, "feature_fusion", lambda model, annotation: fusion)
    monkeypatch.setattr(bw1101, "weight_gradients", lambda policy, gems: "native_dw")
    monkeypatch.setattr(ascend910c, "project_routes", lambda *args: "project")
    monkeypatch.setattr(ascend910c, "hybrid_matrix", lambda policy, gems: "hybrid_mm")

    def observe(entry, argv, bound):
        assert entry == worker.ENGINE
        assert (graph._run_graphnet_stage is not original) == (recipe_name == BW)
        assert (mlp.forward is not original) == (recipe_name == BW)
        return bound

    monkeypatch.setattr(training_adapters, "run_with_adapters", observe)
    monkeypatch.setattr(sys, "path", sys.path.copy())
    bound = worker.run_worker(recipe_name, tmp_path, [])
    assert mlp.forward is original and graph._run_graphnet_stage is original
    assert bound == [
        (tmp_path / f"{name}-routing.json", fusion if name == "feature_fusion" else name)
        for name in expected
    ]


def test_pinned_adapter_rejects_wrong_route_and_preserves_reports(tmp_path):
    from platforms import adapters

    with pytest.raises(ValueError, match="native_dw"):
        adapters.pinned(["native_dw"], tmp_path)
    report = tmp_path / "layernorm-routing.json"
    report.write_text("original")
    with pytest.raises(ValueError, match="overwrite"):
        adapters.pinned(["layernorm"], tmp_path)
    assert report.read_text() == "original"


@pytest.mark.parametrize("model", ["C550", "BW1101", "810E", "S5000", "910C"])
def test_coverage_pilot_reuses_only_matching_native(model, tmp_path, monkeypatch):
    import coverage_capture as capture
    import epoch_arguments
    import matrix_diagnostics
    import run_training
    import training_runners

    from graphcast_compat.training_schedule import TrainingSchedule

    corpus = tmp_path / "manifest.json"
    corpus.write_text('{"shards":[{"path":"a.nc"}]}')
    shard = tmp_path / "a.nc"
    shard.write_bytes(b"era5")
    old, new = tmp_path / "base", tmp_path / "next"

    def launch(root, *options):
        args = run_training.parser().parse_args(
            [
                "--platform",
                model,
                "--corpus",
                str(corpus),
                "--mode",
                "coverage",
                "--output-dir",
                str(root),
                *options,
            ]
        )
        plan, runner = run_training.plan_training(args)
        capture.prepare_native(plan)
        return args, plan, runner

    _, baseline, _ = launch(old, "--coverage-pilot")
    opts = epoch_arguments.parse_args(baseline["engine_argv"])
    schedule = matrix_diagnostics.diagnostic_schedule(
        TrainingSchedule.from_dict(baseline["schedule"]), opts
    )
    assert [
        schedule.value_for_update(i).rollout_steps for i in range(opts.stop_after_global_step)
    ] == [1, 1, 5, 12]
    assert opts.profile_active == 3 and baseline["sampling"]["profiled_steps"] == [2, 3, 4]
    native = old / "native-control"
    profile = native / "run/processes/from_00000001/rank_0/hotspot_profile"
    profile.mkdir(parents=True)

    def write_run(folder, mode, version=1):
        folder.mkdir(parents=True, exist_ok=True)
        metrics = [
            {
                "step": i,
                "rollout_steps": r,
                "operator_mode": mode,
                "grad_ok": True,
                "origins_by_rank": [[i]],
                "learning_rate": 3e-7,
                "global_batch_size": 2,
                "gradient_accumulation_steps": 2,
            }
            for i, r in enumerate([1, 1, 5, 12], 1)
        ]
        (folder / "summary.json").write_text(
            json.dumps({"status": "DIAGNOSTIC", "profiled_steps": [2, 3, 4], "metrics": metrics})
        )
        (folder / "environment.json").write_text(
            json.dumps({"hostname": "node", "version": version})
        )
        (folder / "run_config.json").write_text(json.dumps({"operator_replacement": mode}))

    write_run(native / "run", "torch_native")
    trace = profile / "trace.json"
    for name in ("trace.json", "trace_cycle_002.json", "trace_cycle_003.json"):
        (profile / name).write_bytes(b"test")
    (old / "capture.json").write_text(
        json.dumps(
            {
                "native_identity": baseline["native_identity"],
                "native_files": capture.capture_files(native),
            }
        )
    )
    monkeypatch.setattr(capture, "save_capture", lambda *a: None)
    calls = []
    monkeypatch.setattr(
        training_runners.subprocess, "call", lambda *a, **kw: calls.append(a[0]) or 0
    )

    def auto(name, *options, version=1):
        root = tmp_path / name
        args, candidate, runner = launch(root, *options)
        write_run(root / "run", "flaggems", version)
        assert runner._replace(execute=lambda *_: 0).run(args, candidate) == 0
        return root / "native-control"

    hit = auto("hit", "--coverage-pilot")
    assert hit.is_symlink() and hit.samefile(native) and not calls
    auto("full")
    auto("new-env", "--coverage-pilot", version=2)
    auto("forced", "--coverage-pilot", "--fresh-native")
    assert len(calls) == 3

    reuse = ["--reuse-native", str(old)]
    with pytest.raises(ValueError, match="schedule differ"):
        launch(new, *reuse)
    args, candidate, runner = launch(new, "--coverage-pilot", *reuse)
    new.mkdir()
    assert runner._replace(execute=lambda *_: 0).run(args, candidate) == 0
    assert (new / "native-control").samefile(native) and len(calls) == 3
    trace.write_bytes(b"corrupted")
    assert not auto("damaged", "--coverage-pilot").is_symlink() and len(calls) == 4
    with pytest.raises(ValueError, match="files changed"):
        launch(new, "--coverage-pilot", *reuse)
    shard.write_bytes(b"unrelated")
    with pytest.raises(ValueError, match="inputs"):
        launch(new, "--coverage-pilot", *reuse)
