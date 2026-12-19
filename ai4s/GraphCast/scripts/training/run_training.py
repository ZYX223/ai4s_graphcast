#!/usr/bin/env python3
"""Formal FP32-storage training entry. Help/dry-run use only the standard library."""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from coverage_reuse import configure_reuse  # noqa: E402
from epoch_arguments import TRAINING_VARIANTS  # noqa: E402
from launch_settings import add_launch_options, flaggems_source_root, launch_summary  # noqa: E402
from matrix_diagnostics import native_control  # noqa: E402
from operator_release import bind_release, fingerprint  # noqa: E402
from platform_catalog import default_operator_config, training_cli_modes  # noqa: E402
from platforms.common import DEFAULT_FAMILY, PLATFORMS, mfu_peak  # noqa: E402
from training.training_platform import platform_policy  # noqa: E402
from training.training_profile import (  # noqa: E402
    FORMAL38,
    PROFILES,
    TrainingArgumentParser,
    validate_profile_arguments,
)
from training_runners import select_training_runner  # noqa: E402


def parser():
    p = TrainingArgumentParser(description=__doc__, allow_abbrev=False)
    add_launch_options(p)
    p.add_argument(
        "--mode",
        choices=training_cli_modes(),
        default="train",
        help="Training course, R1/R6/R12 timing, or independent device coverage (recipe dependent)",
    )
    p.add_argument(
        "--coverage-pilot",
        action="store_true",
        help="Profile only R1, R5 and R12 after one warm-up",
    )
    p.add_argument(
        "--training-profile",
        "--recipe",
        choices=tuple(PROFILES),
        help="Select a named training operator recipe",
    )
    p.add_argument(
        "--check-profile",
        action="store_true",
        help="Read-only CPU source/input preflight; do not start training",
    )
    p.add_argument("--config", default=str(ROOT / FORMAL38["model_config"]))
    p.add_argument("--corpus")
    p.add_argument("--stats")
    checkpoints = p.add_mutually_exclusive_group()
    checkpoints.add_argument("--pretrained-checkpoint", help="Converted PyTorch model state dict")
    checkpoints.add_argument(
        "--resume-checkpoint", help="Optimizer-boundary checkpoint plus SHA256 sidecar"
    )
    p.add_argument("--output-dir", default="training-output")
    p.add_argument("--device-type", choices=tuple(DEFAULT_FAMILY), default=None)
    p.add_argument("--devices", help="All contiguous logical device indices, e.g. 0,1,2,3")
    p.add_argument(
        "--mp",
        type=int,
        default=1,
        help="Devices per model replica (default: 1; use 2 or 4 explicitly for multi-device training)",
    )
    p.add_argument("--dp", type=int, default=1)
    p.add_argument(
        "--global-batch-size", type=int, default=FORMAL38["arguments"]["global_batch_size"]
    )
    microbatch = p.add_mutually_exclusive_group()
    microbatch.add_argument(
        "--micro-batch-size-per-rank",
        type=int,
        default=1,
        help="Samples per DP rank per forward/backward",
    )
    microbatch.add_argument(
        "--micro-batch-size",
        dest="micro_batch_size_per_rank",
        type=int,
        default=argparse.SUPPRESS,
        help="Compatibility alias for --micro-batch-size-per-rank",
    )
    p.add_argument(
        "--precision", choices=("fp32",), default="fp32", help="Parameter/activation/loss storage"
    )
    p.add_argument("--tensor-core", choices=("enabled", "disabled"), default="enabled")
    p.add_argument(
        "--flaggems-config",
        help="Explicit training allowlist; overrides automatic platform operators",
    )
    p.add_argument(
        "--flaggems-ops", default=None, help="Optional explicit training allowlist override"
    )
    p.add_argument(
        "--flaggems-variant", choices=("installed", "official", "internal"), default="installed"
    )
    for phase in ("warmup", "one-step", "curriculum"):
        count = FORMAL38["arguments"][phase.replace("-", "_") + "_updates"]
        p.add_argument(f"--{phase}-updates", type=int, default=count, help=argparse.SUPPRESS)
    p.add_argument(
        "--max-updates",
        type=int,
        help="Stop at this absolute optimizer step; does not change schedule identity",
    )
    p.add_argument("--checkpoint-every", type=int, default=20)
    for name in (
        "mesh-split-step",
        "edge-chunk-size",
        "grid-node-chunk-size",
        "mesh-edge-chunk-size",
        "loss-grid-chunk-size",
    ):
        p.add_argument("--" + name, type=int)
    p.add_argument("--split-cache-max-gib", type=float)
    p.add_argument("--edge-gather-group-size", type=int, default=1)
    p.add_argument(
        "--resident-training-inputs", choices=("enabled", "disabled"), default="disabled"
    )
    p.add_argument("--data-prefetch-depth", type=int, choices=(0, 1))
    p.add_argument("--gradient-sync", choices=("manual", "ddp"))
    p.add_argument("--mesh-checkpoint-granularity", choices=("auto", "stage", "step"))
    p.add_argument(
        "--mesh-edge-input-projection",
        choices=("concatenated", "factorized"),
        help="Mesh first-layer projection (default from the training recipe)",
    )
    p.add_argument("--rollout-checkpoint-implementation", choices=("non_reentrant", "reentrant"))
    for name in (
        "grid2mesh-stage-device",
        "grid2mesh-node-stage-device",
        "mesh2grid-stage-device",
        "mesh2grid-node-stage-device",
        "mesh2grid-decoder-stage-device",
    ):
        choices = ("primary", "mesh_first", "mesh_second", "output")
        if "-node-" in name:
            choices += ("stage",)
        p.add_argument("--" + name, choices=choices)
    for name in (
        "grid2mesh-stage-checkpoint",
        "mesh2grid-stage-checkpoint",
        "single-step-rollout-checkpoint",
    ):
        p.add_argument("--" + name, choices=("enabled", "disabled"))
    p.add_argument("--training-start", default="")
    p.add_argument("--training-end", default="")
    p.add_argument("--peak-tflops-per-device", type=float, default=0.0)
    p.add_argument("--peak-tflops-source", default="unavailable")
    p.add_argument("--profile-hotspots", action="store_true")
    p.add_argument("--seed", type=int, default=FORMAL38["arguments"]["seed"])
    return p


def resolve_contract(args):
    """Return the launch contract for validation tools that use the Python entry."""
    contract, _ = plan_training(args)
    return contract


def plan_training(args):
    if args.coverage_pilot and args.mode != "coverage":
        raise ValueError("--coverage-pilot requires --mode coverage")
    settings = args.machine
    args.flaggems_source_root = flaggems_source_root(args, args.backend)
    args.corpus = args.corpus or settings.get("corpus")
    args.stats = args.stats or settings.get("stats_dir")
    if not args.resume_checkpoint and not args.pretrained_checkpoint:
        args.pretrained_checkpoint = settings.get("initial_checkpoint")
    profile_data = validate_profile_arguments(args) if args.training_profile else ()
    if args.edge_gather_group_size < 1:
        raise ValueError("edge_gather_group_size must be positive")
    if args.resident_training_inputs == "enabled" and args.mp != 1:
        raise ValueError("resident training graph staging currently requires MP=1")
    if (args.mp, args.dp) not in {(1, 1), (2, 1), (2, 2), (4, 1), (4, 2)}:
        raise ValueError("formal training supports MP=1/DP=1, or MP=2 or 4 with DP=1 or 2")
    for name in (
        "global_batch_size",
        "micro_batch_size_per_rank",
        "warmup_updates",
        "one_step_updates",
        "curriculum_updates",
        "checkpoint_every",
    ):
        if getattr(args, name) <= 0:
            raise ValueError(name + " must be positive")
    if args.seed < 0 or (args.max_updates is not None and args.max_updates <= 0):
        raise ValueError("seed must be non-negative and max-updates positive")
    global_micro_batch_size = args.micro_batch_size_per_rank * args.dp
    if args.global_batch_size % global_micro_batch_size:
        raise ValueError("global batch size must be divisible by DP * local micro-batch size")
    gradient_accumulation_steps = args.global_batch_size // global_micro_batch_size
    for field in ("warmup_updates", "one_step_updates", "curriculum_updates"):
        if getattr(args, field) != FORMAL38["arguments"][field]:
            raise ValueError(
                "the public training course requires 6 warmup, 10 one-step and 22 curriculum updates"
            )
    if args.max_updates is not None and args.max_updates > FORMAL38["default_max_updates"]:
        raise ValueError("--max-updates exceeds the 38-update course")
    if not math.isfinite(args.peak_tflops_per_device) or args.peak_tflops_per_device < 0:
        raise ValueError("peak must be finite and non-negative")
    if args.peak_tflops_per_device > 0 and args.peak_tflops_source in (
        "",
        "unknown",
        "unavailable",
    ):
        raise ValueError("a positive peak requires --peak-tflops-source")
    devices = list(range(args.mp * args.dp))
    if args.devices and [int(i) for i in args.devices.split(",")] != devices:
        raise ValueError("--devices must be contiguous logical indices starting at zero")
    execution, env = platform_policy(args)
    if (
        args.hardware_model
        and args.hardware_model.lower() not in env["GRAPHCAST_PLATFORM_LABEL"].lower()
    ):
        env["GRAPHCAST_PLATFORM_LABEL"] = args.hardware_model
    platform = env["GRAPHCAST_PLATFORM"]
    mode, runner = select_training_runner(args, platform)
    for key, value in execution.items():
        if isinstance(value, float | int) and (not math.isfinite(value) or value < 0):
            raise ValueError(key + " must be finite and non-negative")
    env.update(
        GRAPHCAST_FLAGOS_MODE="off" if args.backend == "native" else "flaggems",
        FLAGOS_REPLACE="0" if args.backend == "native" else "1",
        GRAPHCAST_FLAGGEMS_CONFIG=args.flaggems_config
        or str(default_operator_config("training", platform)),
        GRAPHCAST_FLAGGEMS_OPS=args.flaggems_ops or "",
        GRAPHCAST_FLAGGEMS_VARIANT=args.flaggems_variant,
        GRAPHCAST_STRICT_FLAGOS="1",
    )
    # Direct standalone import avoids Torch/data through the package initializer.
    spec = importlib.util.spec_from_file_location(
        "_canonical_schedule", ROOT / "src/graphcast_compat/training_schedule.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    raw = json.loads((ROOT / "configs/workloads/training/official_2_to_12.json").read_text())
    for phase, count in zip(
        raw["phases"],
        (args.warmup_updates, args.one_step_updates, args.curriculum_updates),
        strict=False,
    ):
        phase["updates"] = count
    raw["phases"][2]["rollout"]["every_updates"] = args.curriculum_updates // 11
    schedule = module.TrainingSchedule.from_dict(raw)
    initial_checkpoint = args.pretrained_checkpoint
    if (
        (args.training_profile or args.reference_execution)
        and not args.resume_checkpoint
        and not initial_checkpoint
    ):
        # Preview the required initialization honestly; real preflight rejects
        # absent assets before this placeholder can reach the training engine.
        initial_checkpoint = "<initial-checkpoint>"
    values = dict(
        config=args.config,
        stats_dir=args.stats or "<stats>",
        corpus_manifest=args.corpus or "<corpus>",
        dataset_kind="era5",
        training_stage="era5_pretrain",
        global_batch_size=args.global_batch_size,
        global_micro_batch_size=global_micro_batch_size,
        data_parallel_replicas=args.dp,
        mp_devices_per_replica=args.mp,
        rollout_steps=12,
        rollout_checkpoint_segments=12,
        tensor_core=args.tensor_core,
        precision="fp32",
        init_mode="checkpoint" if initial_checkpoint or args.resume_checkpoint else "random",
        schedule_recipe="official_2_to_12",
        warmup_updates=args.warmup_updates,
        training_updates=args.one_step_updates,
        updates=args.curriculum_updates,
        run_dir=args.output_dir,
        save_checkpoint=str(Path(args.output_dir) / "final_checkpoint.pt"),
        checkpoint_every_steps=args.checkpoint_every,
        stop_after_global_step=args.max_updates or 0,
        seed=args.seed,
        peak_tflops_per_device=args.peak_tflops_per_device,
        peak_tflops_source=args.peak_tflops_source,
        training_start=args.training_start,
        training_end=args.training_end,
        edge_gather_group_size=args.edge_gather_group_size,
        resident_training_inputs=args.resident_training_inputs,
        **execution,
    )
    native = getattr(args, "native_execution", {})
    variant = (
        profile_data[0].get("variant") if profile_data else getattr(args, "reference_variant", None)
    )
    if variant:
        values["training_variant"] = variant
    if args.hardware_model and args.tensor_core == "enabled":
        peak, basis = mfu_peak(args.hardware_model)
        if native:
            peak, basis = native["peak_tflops"], native["basis"]
            env.update(JAX_PLATFORMS="cpu", PYTORCH_ALLOC_CONF="expandable_segments:True")
        if args.training_profile and args.peak_tflops_per_device not in (0, peak):
            raise ValueError(f"{mode} requires {args.training_profile} peak {peak}")
        if not args.peak_tflops_per_device:
            values.update(peak_tflops_per_device=peak, peak_tflops_source=basis)
    sampling = runner.configure_sampling(args, values) if runner.configure_sampling else None
    argv = [
        item for key, value in values.items() for item in ("--" + key.replace("_", "-"), str(value))
    ]
    argv += ["--formal", "--activation-checkpoint"]
    if initial_checkpoint:
        argv += ["--init-checkpoint", initial_checkpoint, "--allow-pretrained-era5-init"]
    if args.resume_checkpoint:
        argv += ["--resume-training-checkpoint", args.resume_checkpoint]
    if mode == "coverage":
        argv += [
            "--profile-hotspots",
            "--profile-wait",
            "1",
            "--profile-warmup",
            "0",
            "--profile-active",
            str(len(sampling["profiled_steps"])),
            "--profile-repeat",
            "1",
            "--profile-top-k",
            "1000",
        ]
    elif args.profile_hotspots:
        argv += ["--profile-hotspots"]
    command = [sys.executable]
    if "RANK" not in os.environ:
        command += ["-m", "torch.distributed.run", "--standalone", "--nproc-per-node", str(args.dp)]
    command += [str(Path(__file__).resolve().with_name("run_official_epoch_training.py"))] + argv
    contract = {
        "mp": args.mp,
        "dp": args.dp,
        "rank_device_groups": [devices[r * args.mp : (r + 1) * args.mp] for r in range(args.dp)],
        "global_batch_size": args.global_batch_size,
        "local_batch_size": args.global_batch_size // args.dp,
        "micro_batch_size_per_rank": args.micro_batch_size_per_rank,
        "global_micro_batch_size": global_micro_batch_size,
        "gradient_accumulation_steps": gradient_accumulation_steps,
        # Preserve existing dry-run consumers; checkpoint field names are unchanged.
        "canonical_micro_batch_size": global_micro_batch_size,
        "accumulation_steps": gradient_accumulation_steps,
        "storage_dtype": "float32",
        "requested_precision": "tf32_hf32" if args.tensor_core == "enabled" else "ieee_fp32",
        "resolved_precision": "unverified",
        "requested_backend": args.backend,
        "resolved_backend": "unverified",
        "forward_backward_coverage": "unverified",
        "training_mfu": None,
        "schedule": schedule.to_dict(),
        "schedule_digest": schedule.digest,
        "stop_at_update": min(
            values["stop_after_global_step"] or schedule.total_updates, schedule.total_updates
        ),
        "epoch_policy": "trajectory_with_replacement_per_optimizer_update",
        "execution": execution,
        "environment": env,
        "engine_argv": argv,
        "launch_command": command.copy(),
    }
    if variant:
        contract["activation_policy"] = dict(
            variant=variant,
            retain_last_lead=True,
            long_rollout_grid2mesh_checkpoint=False,
            **TRAINING_VARIANTS[variant],
        )
    contract = runner.configure_worker(args, contract, *profile_data)
    if mode == "coverage":
        # Start the original engine without the platform adapter wrapper.
        contract["native_control"] = native_control(
            command,
            env,
            Path(args.output_dir).resolve() / "native-control",
            model=args.hardware_model,
        )
    contract.update(
        mode=mode,
        platform=platform,
        hardware_model=args.hardware_model,
        peak_tflops_per_device=values["peak_tflops_per_device"],
        peak_tflops_source=values["peak_tflops_source"],
        device_mask=env.get(PLATFORMS[platform].visibility),
        inputs={
            "corpus": args.corpus,
            "stats": args.stats,
            "checkpoint": args.resume_checkpoint or args.pretrained_checkpoint,
        },
        output_dir=args.output_dir,
    )
    if profile_data:
        recipe, runtime = profile_data
        contract["training_profile"]["operator_runtime"] = recipe["operator_runtime"]
        contract["operator_policy_sha256"] = fingerprint(
            {
                "adapters": recipe["adapters"],
                "environment": recipe["environment"],
                "runtime": runtime,
            }
        )
    if sampling:
        contract.update(
            sampling=sampling,
            formal_mfu_eligible=False,
            stop_at_update=min(contract["stop_at_update"], sampling["max_updates"]),
        )
    configure_reuse(args, contract, "native-control")
    return contract, runner


def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    try:
        contract, runner = plan_training(args)
        bind_release(
            "training", contract, selected_platform=contract["platform"], dry_run=args.dry_run
        )
        if args.dry_run:
            print(json.dumps(contract, sort_keys=True))
            return 0
        if not args.check_profile:
            if "native_control" in contract:
                from coverage_capture import prepare_native

                prepare_native(contract)
            print(launch_summary(contract), flush=True)
        return runner.run(args, contract)
    except (ValueError, OSError, KeyError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
