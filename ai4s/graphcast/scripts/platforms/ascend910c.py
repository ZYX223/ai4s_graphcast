"""Ascend training defaults, V16 launch and rollout options."""
import os
from pathlib import Path
import sys

from .common import configure_recipe_environment

ROLLOUT_FLAG = "--feedback-mul-2d"


def training_defaults(args, values, env):
    env["ASCEND_LAUNCH_BLOCKING"] = os.environ.get("GRAPHCAST_ASCEND_LAUNCH_BLOCKING", "1")
    if env["ASCEND_LAUNCH_BLOCKING"] not in ("0", "1"):
        raise ValueError("GRAPHCAST_ASCEND_LAUNCH_BLOCKING must be 0 or 1")
    values.update(edge_chunk_size=8192, grid_node_chunk_size=4096,
        mesh_edge_chunk_size=8192, loss_grid_chunk_size=65536,
        single_step_rollout_checkpoint="enabled", rollout_checkpoint_implementation="reentrant",
        mesh_split_step=16, mesh_checkpoint_granularity="stage",
        grid2mesh_stage_device="output", grid2mesh_node_stage_device="output",
        mesh2grid_node_stage_device="mesh_second", mesh2grid_decoder_stage_device="mesh_second",
        mesh2grid_stage_checkpoint="enabled")
    if args.mp == 4 and args.dp == 1:
        # Limit mesh replay to one message step instead of keeping all
        # sixteen steps' chunk activations live on mesh_first.
        values.update(edge_chunk_size=131072, grid_node_chunk_size=65536,
            mesh_edge_chunk_size=32768, mesh_checkpoint_granularity="step")


def configure_sampling(args, values):
    from ascend_v16 import ROLLOUTS

    if args.max_updates is not None or args.profile_hotspots or args.resume_checkpoint:
        raise ValueError("V16 diagnostics control their own schedule and profiling")
    timing = args.mode == "short8"
    rollouts = ROLLOUTS if timing else (1, *range(1, 13))
    values.update(stop_after_global_step=len(rollouts), checkpoint_every_steps=10000)
    return dict(rollout_budget=list(rollouts), min_updates=len(rollouts), max_updates=len(rollouts),
                timed_steps=[2, 3, 5, 6, 7, 8] if timing else [], curve_prediction_only=timing)


def configure_worker(args, plan, recipe, policy):
    from ascend_v16 import NAME, SHARD_SHA, WORKER

    if (args.resume_checkpoint or args.profile_hotspots or sys.flags.optimize or os.getenv("PYTHONOPTIMIZE")
            or args.mode == "train" and args.max_updates != 38
            or any(os.environ.get(k, v) != v for k, v in
                   (("WORLD_SIZE", "1"), ("LOCAL_WORLD_SIZE", "1"), ("RANK", "0"), ("LOCAL_RANK", "0")))):
        raise ValueError("V16 requires one rank, original weights and the selected mode's fixed schedule")
    out = Path(args.output_dir).resolve()
    env = plan["environment"]
    configure_recipe_environment(env, recipe, args.flaggems_source_root, out)
    argv = plan["engine_argv"]
    argv[argv.index("--run-dir") + 1] = str(out / "run")
    argv[argv.index("--save-checkpoint") + 1] = str(out / "run/final_checkpoint.pt")
    argv.extend(["--profile-wait", "1", "--profile-warmup", "0" if args.mode == "coverage" else "1",
                 "--profile-active", "12" if args.mode == "coverage" else "1",
                 "--profile-repeat", "1", "--profile-top-k", "1000"])
    if args.mode == "coverage":
        argv.append("--profile-hotspots")
    plan["launch_command"] = [sys.executable, "-m", "torch.distributed.run", "--standalone",
                              "--nproc-per-node", "1", str(WORKER), str(out / "launch.json")]
    plan["training_profile"] = dict(name=NAME, adapters=recipe["adapters"], native_cases=policy["native_cases"],
                                    source_provenance=policy["source_provenance"], input_sha256=recipe["input_sha256"],
                                    shard_sha256=SHARD_SHA, hardware_validated=False)
    return plan
