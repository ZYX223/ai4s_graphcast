"""Shared MP1 recipe, actual same-device gradients, and epoch-loop coverage."""

import json
import sys
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts/training"))

from test_canonical_cpu_integration import command, inputs  # noqa: E402
from test_canonical_cpu_integration import cpu_fixture as cpu_fixture  # noqa: E402
from test_canonical_entry import run  # noqa: E402

from graphcast_compat.recompute_flops import tracked_reentrant_checkpoint  # noqa: E402
from graphcast_compat.training_model import (  # noqa: E402
    GoogleSmallCompatibleModel,
    GoogleSmallConfig,
)

PLATFORMS = {
    "h100": ("nvidia", "cuda", "CUDA_VISIBLE_DEVICES"),
    "ascend910c": ("ascend", "npu", "ASCEND_RT_VISIBLE_DEVICES"),
    "hygon": ("hygon", "cuda", "HIP_VISIBLE_DEVICES"),
    "mthreads": ("mthreads", "musa", "MUSA_VISIBLE_DEVICES"),
    "metax": ("metax", "cuda", "CUDA_VISIBLE_DEVICES"),
    "thead": ("ptg", "cuda", "CUDA_VISIBLE_DEVICES"),
}


@pytest.mark.parametrize("platform", PLATFORMS)
@pytest.mark.parametrize("backend", ["native", "flaggems"])
def test_single_device_recipe_reaches_engine_without_platform_drift(platform, backend):
    vendor, device, visibility = PLATFORMS[platform]
    result = run(
        "--platform", platform, "--backend", backend, "--physical-devices", "8", "--devices", "0"
    )
    assert result.returncode == 0, result.stderr
    row = json.loads(result.stdout)
    assert row["rank_device_groups"] == [[0]]
    assert (row["mp"], row["dp"], row["global_batch_size"], row["micro_batch_size_per_rank"]) == (
        1,
        1,
        2,
        1,
    )
    assert row["requested_backend"] == backend
    assert row["environment"]["GRAPHCAST_BACKEND"] == vendor
    assert row["environment"]["GRAPHCAST_ACCELERATOR_TYPE"] == device
    assert row["launch_command"][4:6] == ["--nproc-per-node", "1"]
    assert row["training_mfu"] is None
    assert row["accumulation_steps"] == 2
    assert row["requested_precision"] == "tf32_hf32"
    assert row["storage_dtype"] == "float32"
    assert row["environment"][visibility] == "8"
    assert row["environment"]["FLAGOS_REPLACE"] == ("0" if backend == "native" else "1")
    import run_official_epoch_training as engine

    args = engine.parse_args(row["engine_argv"])
    assert args.mp_devices_per_replica == args.data_parallel_replicas == 1
    assert args.mesh_size is None
    # Literal recipe, independently taken from the qualified 910C MP1 run.
    expected = {
        "edge_chunk_size": 8192,
        "mesh_edge_chunk_size": 8192,
        "grid_node_chunk_size": 4096,
        "loss_grid_chunk_size": 65536,
        "mesh_split_step": 16,
        "mesh_checkpoint_granularity": "step",
        "mesh_edge_input_projection": "concatenated",
        "rollout_checkpoint_implementation": "reentrant",
        "gradient_sync": "manual",
        "grid2mesh_stage_checkpoint": "enabled",
        "mesh2grid_stage_checkpoint": "enabled",
        "single_step_rollout_checkpoint": "enabled",
    }
    if platform in ("h100", "thead"):
        # Both archived formal commands used these chunk sizes and staged graph inputs.
        expected.update(
            edge_chunk_size=131072,
            mesh_edge_chunk_size=524288,
            grid_node_chunk_size=16384,
            mesh2grid_stage_checkpoint="disabled",
        )
        assert (args.seed, args.edge_gather_group_size, args.resident_training_inputs) == (
            27,
            4,
            "enabled",
        )
        assert args.init_mode == "checkpoint"
    if (platform, backend) in {("h100", "native"), ("thead", "flaggems")}:
        expected.update(single_step_rollout_checkpoint="disabled")
    if (platform, backend) == ("thead", "flaggems"):
        expected.update(mesh_edge_input_projection="factorized")
    for key, value in expected.items():
        assert row["execution"][key] == value, key
        assert getattr(args, key) == value, key


@pytest.mark.parametrize("platform", PLATFORMS)
def test_explicit_checkpoint_override_still_wins(platform):
    result = run(
        "--platform", platform, "--mp", "1", "--rollout-checkpoint-implementation", "non_reentrant"
    )
    assert result.returncode == 0, result.stderr
    row = json.loads(result.stdout)
    assert row["execution"]["rollout_checkpoint_implementation"] == "non_reentrant"
    argv = row["engine_argv"]
    assert argv[argv.index("--rollout-checkpoint-implementation") + 1] == "non_reentrant"


def test_mp1_ddp_guard_does_not_silently_switch_checkpoint():
    assert run("--mp", "1", "--gradient-sync", "ddp").returncode != 0
    result = run(
        "--mp",
        "1",
        "--gradient-sync",
        "ddp",
        "--rollout-checkpoint-implementation",
        "non_reentrant",
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("outer", [False, True])
def test_colocated_checkpointed_stages_match_all_gradients_and_updates(outer):
    torch.manual_seed(27)
    model = GoogleSmallCompatibleModel(
        GoogleSmallConfig(
            mesh_size=0,
            latent_size=4,
            hidden_layers=1,
            gnn_msg_steps=2,
            node_input_dim=6,
            edge_input_dim=4,
            output_dim=3,
            mesh2grid_edge_chunk_size=8,
            mesh_edge_chunk_size=8,
            grid_node_chunk_size=4,
        )
    )
    model.init_graph(
        latitudes=np.array([-45.0, 0.0, 45.0]), longitudes=np.array([0.0, 90.0, 180.0, 270.0])
    )
    reference = deepcopy(model).double().train()
    candidate = model.double().train()
    device = torch.device("cpu")
    candidate.configure_four_stage_pipeline(
        device,
        device,
        device,
        device,
        split_step=2,
        activation_checkpoint=True,
        checkpoint_mesh_per_step=True,
        checkpoint_grid2mesh_stage=True,
        checkpoint_mesh2grid_stage=True,
    )
    optimizers = [torch.optim.SGD(m.parameters(), lr=0.001) for m in (reference, candidate)]
    for _ in range(2):
        source = torch.randn(1, 12, 3, dtype=torch.double, requires_grad=True)
        copied = source.detach().clone().requires_grad_()
        for optimizer in optimizers:
            optimizer.zero_grad(set_to_none=True)
        expected = reference(source)
        actual = tracked_reentrant_checkpoint(candidate, copied) if outer else candidate(copied)
        torch.testing.assert_close(actual, expected, rtol=1e-9, atol=1e-10)
        expected.square().mean().backward()
        actual.square().mean().backward()
        for left, right in zip(
            (source, *reference.parameters()), (copied, *candidate.parameters()), strict=True
        ):
            assert (left.grad is None) == (right.grad is None)
            if left.grad is not None:
                torch.testing.assert_close(left.grad, right.grad, rtol=1e-8, atol=1e-9)
        for optimizer in optimizers:
            optimizer.step()
        for left, right in zip(reference.parameters(), candidate.parameters(), strict=True):
            torch.testing.assert_close(left, right, rtol=1e-8, atol=1e-9)


def test_mp1_dp2_is_not_silently_enabled():
    assert run("--mp", "1", "--dp", "2").returncode != 0


def test_single_device_uses_real_epoch_loop(cpu_runner, tmp_path, monkeypatch):
    from graphcast_compat.distributed_training import DistributedContext

    monkeypatch.setattr(
        DistributedContext,
        "from_environment",
        classmethod(lambda cls, **kw: cls(0, 0, 1, 1, 1, (0,), "gloo", True, "cpu")),
    )
    argv = command(inputs(tmp_path), tmp_path / "single", stop=2)
    argv[argv.index("--mp-devices-per-replica") + 1] = "1"
    assert cpu_runner.train(argv) == 0
    checkpoint = torch.load(tmp_path / "single/checkpoints/step_00000002.pt", weights_only=False)
    assert checkpoint["optimizer_state"]["state"]


@pytest.mark.parametrize("variant,group", [("910c-v16-hybrid-mm", 1), ("mesh4", 4)])
def test_mesh_replay_and_long_grid_stage(cpu_runner, tmp_path, monkeypatch, variant, group):
    from graphcast_compat.distributed_training import DistributedContext

    monkeypatch.setattr(
        DistributedContext,
        "from_environment",
        classmethod(lambda cls, **kw: cls(0, 0, 1, 1, 1, (0,), "gloo", True, "cpu")),
    )
    stage = GoogleSmallCompatibleModel._run_graphnet_stage
    grid, mesh = [], set()

    def record(graphnet, nodes, edges, indices, **kw):
        if "grid2mesh" in edges:
            grid.append((kw["checkpoint_stage"], kw["checkpoint_chunks"]))
        if "mesh" in edges and "checkpoint_group" in kw:
            mesh.add((grid[-1], kw["checkpoint_per_step"], kw["checkpoint_group"]))
        return stage(graphnet, nodes, edges, indices, **kw)

    monkeypatch.setattr(GoogleSmallCompatibleModel, "_run_graphnet_stage", staticmethod(record))
    # The small CPU course reaches its first two-lead update at step 5.
    argv = command(inputs(tmp_path), tmp_path / variant, stop=5)
    argv[argv.index("--mp-devices-per-replica") + 1] = "1"
    argv[argv.index("--mesh-split-step") + 1] = "2"
    argv += [
        "--training-variant",
        variant,
        "--mesh-checkpoint-granularity",
        "step",
        "--single-step-rollout-checkpoint",
        "disabled",
    ]
    assert cpu_runner.train(argv) == 0
    assert mesh == {((True, True), True, 1), ((False, True), True, group)}
