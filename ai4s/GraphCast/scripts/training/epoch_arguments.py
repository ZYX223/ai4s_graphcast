"""Run complete, exactly resumable GraphCast training on compatible devices.

Training tensors use the colleague-provided PyTorch compatibility layer first.
Window extraction calls the pinned DeepMind ``data_utils`` implementation.
Only multi-shard indexing, PyTorch autograd, DP/MP execution, and observability
remain as FlagOS integration code.
"""

from __future__ import annotations

import argparse
import math
import os

PLATFORM_LABEL = os.environ.get("GRAPHCAST_PLATFORM_LABEL", "H100")
TRAINING_VARIANTS = {
    "bw1101-native-dw": {"long_rollout_mesh_group": 1, "reuse_windows": True},
    "mesh4": {"long_rollout_mesh_group": 4, "reuse_windows": False},
    "h100-v2": {"long_rollout_mesh_group": 4, "reuse_windows": True},
    "s5000-matrix90": {"long_rollout_mesh_group": 4, "reuse_windows": True},
    "910c-v16-hybrid-mm": {"long_rollout_mesh_group": 1, "reuse_windows": False},
}


def use_mesh_gather_add(variant, projection, env):
    if projection != "factorized" or env.get("GRAPHCAST_FLAGOS_MODE") == "off":
        return False
    if variant in ("bw1101-native-dw", "910c-v16-hybrid-mm"):
        return env.get("GRAPHCAST_FLAGOS_MODE") == "flaggems"
    if env.get("GRAPHCAST_ACCELERATOR_TYPE") == "musa":
        return env.get("S5000_MATRIX90") == "1"
    return variant == "mesh4" and env.get("GRAPHCAST_ACCELERATOR_TYPE") == "cuda"


OFFICIAL_2_TO_12_RECIPE = "official_2_to_12"
CURRICULUM_ROLLOUT_START = 2
CURRICULUM_ROLLOUT_END = 12
CURRICULUM_STAGE_COUNT = CURRICULUM_ROLLOUT_END - CURRICULUM_ROLLOUT_START + 1
DEFAULT_WARMUP_UPDATES = 1_000
DEFAULT_TRAINING_UPDATES = 299_000
# The published 2-to-12 autoregressive curriculum used 11,000 updates: 1,000
# consecutive updates at each rollout horizon from 2 through 12.
DEFAULT_FINETUNE_UPDATES = 11_000
# Historical direct-engine default. The public launcher supplies its own course.
DEFAULT_EFFECTIVE_GLOBAL_BATCH_SIZE = 16


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--stats-dir", required=True)
    parser.add_argument("--corpus-manifest", required=True)
    parser.add_argument(
        "--dataset-kind",
        choices=("era5", "hres"),
        required=True,
    )
    parser.add_argument(
        "--training-stage",
        choices=("era5_pretrain", "hres_finetune"),
        required=True,
    )
    parser.add_argument("--training-start", default="")
    parser.add_argument("--training-end", default="")
    parser.add_argument(
        "--split-cache-max-gib",
        type=float,
        default=0.0,
        help=(
            "maximum host GiB used to preload dynamic frames reachable by "
            "the selected training split; 0 preserves lazy NetCDF streaming"
        ),
    )
    parser.add_argument(
        "--data-prefetch-depth",
        type=int,
        choices=(0, 1),
        default=0,
        help=(
            "host-side update prefetch depth; 0 disables prefetch and 1 "
            "uses one CPU producer with one outstanding update"
        ),
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=1,
        help=(
            "epoch count for manifest schedules; official_2_to_12 derives "
            "the required epoch count from its update budgets"
        ),
    )
    global_batch = parser.add_mutually_exclusive_group()
    global_batch.add_argument(
        "--global-batch-size",
        type=int,
        default=DEFAULT_EFFECTIVE_GLOBAL_BATCH_SIZE,
        help=(
            "effective global mini-batch per optimizer update; the portable "
            "launcher defaults to 16 while the published GraphCast value "
            "is 32"
        ),
    )
    global_batch.add_argument(
        "--batch-size",
        dest="global_batch_size",
        type=int,
        default=argparse.SUPPRESS,
        help="Compatibility alias for --global-batch-size",
    )
    global_micro_batch = parser.add_mutually_exclusive_group()
    global_micro_batch.add_argument(
        "--global-micro-batch-size",
        type=int,
        default=1,
        help=(
            "global batch materialized at once before gradient accumulation; "
            "it must be divisible by DP so each replica receives the same "
            "number of full-grid samples"
        ),
    )
    global_micro_batch.add_argument(
        "--micro-batch-size",
        dest="global_micro_batch_size",
        type=int,
        default=argparse.SUPPRESS,
        help="Compatibility alias for --global-micro-batch-size (all DP ranks, not per rank)",
    )
    parser.add_argument(
        "--rollout-steps",
        type=int,
        default=12,
        help=(
            "maximum corpus trajectory; official_2_to_12 keeps this at 12 "
            "and slices one-step phases from the same window"
        ),
    )
    parser.add_argument("--training-variant", choices=tuple(TRAINING_VARIANTS))
    parser.add_argument("--rollout-checkpoint-segments", type=int, default=12)
    parser.add_argument(
        "--rollout-checkpoint-implementation",
        choices=("non_reentrant", "reentrant"),
        default="non_reentrant",
        help=(
            "outer autoregressive checkpoint implementation; model-internal "
            "stage and chunk checkpoints remain non-reentrant"
        ),
    )
    parser.add_argument(
        "--single-step-rollout-checkpoint",
        choices=("enabled", "disabled"),
        default="enabled",
        help=(
            "retain or skip the redundant outer rollout checkpoint when the "
            "active official phase has exactly one lead; model-internal "
            "activation checkpointing remains enabled"
        ),
    )
    parser.add_argument("--data-parallel-replicas", type=int, default=1)
    parser.add_argument("--mp-devices-per-replica", type=int, default=4)
    parser.add_argument(
        "--gradient-sync",
        choices=("manual", "ddp"),
        default="ddp",
        help=(
            "ddp uses PyTorch DistributedDataParallel; "
            "manual preserves the historical explicit averaging path"
        ),
    )
    parser.add_argument("--mesh-split-step", type=int, default=8)
    parser.add_argument(
        "--mesh-edge-input-projection",
        choices=("concatenated", "factorized"),
        default="concatenated",
    )
    parser.add_argument(
        "--mesh-checkpoint-granularity",
        choices=("auto", "stage", "step"),
        default="auto",
        help=(
            "activation-recompute boundary for each Mesh PP partition; "
            "auto preserves the established platform default, while step "
            "lowers peak memory without changing model math"
        ),
    )
    parser.add_argument(
        "--grid2mesh-stage-device",
        choices=("primary", "mesh_first", "mesh_second", "output"),
        default="primary",
        help=(
            "execution-only PP placement for the complete Grid-to-Mesh "
            "module; raw ERA5 inputs are transferred before this stage and "
            "the model graph, parameters and operation order are unchanged"
        ),
    )
    parser.add_argument(
        "--grid2mesh-node-stage-device",
        choices=(
            "stage",
            "primary",
            "mesh_first",
            "mesh_second",
            "output",
        ),
        default="stage",
        help=(
            "execution-only PP placement for the Grid-to-Mesh grid-node "
            "processor; stage keeps it with the complete adapter"
        ),
    )
    parser.add_argument(
        "--grid2mesh-stage-checkpoint",
        choices=("enabled", "disabled"),
        default="enabled",
        help=(
            "place one non-reentrant activation checkpoint around the "
            "complete Grid-to-Mesh stage; disabling only this outer "
            "boundary retains the existing chunk checkpoints"
        ),
    )
    parser.add_argument(
        "--mesh2grid-stage-device",
        choices=("output", "primary", "mesh_first", "mesh_second"),
        default="output",
        help=(
            "execution-only PP placement for the Mesh-to-Grid processor; "
            "the final decoder remains on the output stage and this option "
            "does not change model parameters or tensor math"
        ),
    )
    parser.add_argument(
        "--mesh2grid-node-stage-device",
        choices=(
            "stage",
            "output",
            "primary",
            "mesh_first",
            "mesh_second",
        ),
        default="stage",
        help=(
            "execution-only PP placement for the Mesh-to-Grid grid-node "
            "processor; stage keeps it with the edge processor, while "
            "output streams the existing node chunks to the decoder stage"
        ),
    )
    parser.add_argument(
        "--mesh2grid-decoder-stage-device",
        choices=("output", "primary", "mesh_first", "mesh_second"),
        default="output",
        help=(
            "execution-only PP placement for the final Mesh-to-Grid "
            "decoder; existing grid-node chunks are streamed to this "
            "stage without changing parameters, values, or operation order"
        ),
    )
    parser.add_argument(
        "--mesh2grid-stage-checkpoint",
        choices=("enabled", "disabled"),
        default="disabled",
        help=(
            "place one existing non-reentrant activation checkpoint around "
            "the complete Mesh-to-Grid stage; this preserves tensor math "
            "and parameters while trading recomputation for peak memory"
        ),
    )
    parser.add_argument(
        "--mesh-edge-chunk-size",
        type=int,
        default=0,
        help=(
            "execution-only Mesh edge MLP chunk size; 0 keeps the model "
            "config value and a positive value preserves all edges and "
            "residual states while bounding the temporary concatenation"
        ),
    )
    parser.add_argument(
        "--edge-chunk-size",
        type=int,
        default=0,
        help=(
            "execution-only edge MLP chunk size; 0 keeps the model config "
            "value and a smaller positive value reduces activation peak "
            "without changing model parameters, graph, or training samples"
        ),
    )
    parser.add_argument(
        "--grid-node-chunk-size",
        type=int,
        default=0,
        help=(
            "execution-only regular-grid node MLP chunk size; 0 keeps the "
            "model config value and a smaller positive value reduces "
            "activation peak without changing parameters, graph, or samples"
        ),
    )
    parser.add_argument(
        "--loss-grid-chunk-size",
        type=int,
        default=0,
        help=(
            "execution-only number of full-resolution grid nodes reduced "
            "at once by the weighted training loss; 0 preserves the "
            "single full-grid reduction"
        ),
    )
    parser.add_argument("--edge-gather-group-size", type=int, default=1)
    parser.add_argument(
        "--resident-training-inputs",
        choices=("enabled", "disabled"),
        default="disabled",
        help="Opt-in single-device immutable batch/graph staging before checkpoint replay",
    )
    parser.add_argument("--activation-checkpoint", action="store_true")
    parser.add_argument("--precision", choices=("fp32",), default="fp32")
    parser.add_argument(
        "--tensor-core",
        choices=("enabled", "disabled"),
        default="enabled",
    )
    parser.add_argument("--peak-tflops-per-device", type=float, default=0.0)
    parser.add_argument("--peak-tflops-source", default="unavailable")
    parser.add_argument(
        "--init-mode",
        choices=("random", "checkpoint"),
        required=True,
    )
    parser.add_argument("--init-checkpoint", default="")
    parser.add_argument(
        "--allow-pretrained-era5-init",
        action="store_true",
        help="Allow explicit model-only pretrained initialization for a new ERA5 run; optimizer and schedule start fresh.",
    )
    parser.add_argument("--resume-training-checkpoint", default="")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--schedule-recipe",
        choices=("manifest", OFFICIAL_2_TO_12_RECIPE),
        default="manifest",
        help=(
            "manifest preserves the existing external schedule; "
            "official_2_to_12 enables the built-in one-step warmup/training "
            "followed by the official 2-to-12 autoregressive curriculum"
        ),
    )
    parser.add_argument(
        "--schedule-manifest",
        default="",
        help="required only when --schedule-recipe=manifest",
    )
    parser.add_argument(
        "--warmup-updates",
        type=int,
        default=DEFAULT_WARMUP_UPDATES,
        help=(
            "optimizer updates in the one-step linear warmup phase "
            f"(default: {DEFAULT_WARMUP_UPDATES})"
        ),
    )
    parser.add_argument(
        "--training-updates",
        type=int,
        default=DEFAULT_TRAINING_UPDATES,
        help=(
            "optimizer updates in the one-step half-cosine training phase "
            f"(default: {DEFAULT_TRAINING_UPDATES})"
        ),
    )
    parser.add_argument(
        "--updates",
        "--finetune-updates",
        dest="finetune_updates",
        type=int,
        default=DEFAULT_FINETUNE_UPDATES,
        help=(
            "optimizer updates shared equally across rollout horizons 2 "
            "through 12 in autoregressive fine-tuning; must be divisible "
            f"by {CURRICULUM_STAGE_COUNT} "
            f"(default: {DEFAULT_FINETUNE_UPDATES}); "
            "--finetune-updates is a descriptive alias"
        ),
    )
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--save-checkpoint", required=True)
    parser.add_argument("--checkpoint-every-steps", type=int, default=20)
    parser.add_argument("--keep-last", type=int, default=3)
    parser.add_argument("--stop-after-global-step", type=int, default=0)
    parser.add_argument("--validation-corpus-manifest", default="")
    parser.add_argument(
        "--validation-mode",
        choices=("quick", "full"),
        default="full",
    )
    parser.add_argument("--validation-steps", type=int, default=2)
    parser.add_argument("--lat-start", type=int, default=0)
    parser.add_argument("--lat-count", type=int, default=0)
    parser.add_argument("--lon-start", type=int, default=0)
    parser.add_argument("--lon-count", type=int, default=0)
    parser.add_argument("--mesh-size", type=int, default=None)
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--formal", action="store_true")
    parser.add_argument("--diagnostic-mode", choices=("short8", "coverage"), help=argparse.SUPPRESS)
    parser.add_argument("--save-rollout-inputs-on-cpu", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--profile-hotspots", action="store_true")
    parser.add_argument("--profile-wait", type=int, default=1)
    parser.add_argument("--profile-warmup", type=int, default=1)
    parser.add_argument("--profile-active", type=int, default=4)
    parser.add_argument("--profile-repeat", type=int, default=1)
    parser.add_argument("--profile-top-k", type=int, default=1000)
    parser.add_argument("--profile-with-stack", action="store_true")
    parser.add_argument("--profile-staging-dir", default="")
    args = parser.parse_args(argv)
    validate_args(args)
    return args


def validate_args(args: argparse.Namespace) -> None:
    if args.edge_gather_group_size < 1:
        raise ValueError("edge_gather_group_size must be positive")
    if args.resident_training_inputs == "enabled" and args.mp_devices_per_replica != 1:
        raise ValueError("resident training graph staging currently requires MP=1")
    # Each DP replica owns one complete model on one, two or four devices.
    # The global micro-batch may contain one or more samples per replica; the
    # launcher validates divisibility and derives gradient accumulation.
    allowed_topologies = {(1, 1), (1, 2), (2, 2), (1, 4), (2, 4)}
    selected_topology = (
        args.data_parallel_replicas,
        args.mp_devices_per_replica,
    )
    topology_description = " or ".join(f"DP={dp}, MP={mp}" for dp, mp in sorted(allowed_topologies))
    for name in (
        "epochs",
        "global_batch_size",
        "global_micro_batch_size",
        "rollout_steps",
        "data_parallel_replicas",
        "mp_devices_per_replica",
        "checkpoint_every_steps",
        "keep_last",
        "validation_steps",
        "warmup_updates",
        "training_updates",
        "finetune_updates",
    ):
        if int(getattr(args, name)) <= 0:
            raise ValueError(f"--{name.replace('_', '-')} must be positive")
    if args.rollout_checkpoint_segments < 0:
        raise ValueError("--rollout-checkpoint-segments must be non-negative")
    if args.mesh_edge_chunk_size < 0:
        raise ValueError("--mesh-edge-chunk-size must be non-negative")
    if args.edge_chunk_size < 0:
        raise ValueError("--edge-chunk-size must be non-negative")
    if args.grid_node_chunk_size < 0:
        raise ValueError("--grid-node-chunk-size must be non-negative")
    if args.loss_grid_chunk_size < 0:
        raise ValueError("--loss-grid-chunk-size must be non-negative")
    if not math.isfinite(args.split_cache_max_gib) or args.split_cache_max_gib < 0.0:
        raise ValueError("--split-cache-max-gib must be finite and non-negative")
    if args.gradient_sync == "ddp" and args.rollout_checkpoint_implementation == "reentrant":
        raise ValueError("DDP requires non_reentrant rollout checkpointing")
    if args.grid2mesh_stage_checkpoint == "enabled" and not args.activation_checkpoint:
        raise ValueError("--grid2mesh-stage-checkpoint=enabled requires --activation-checkpoint")
    if args.mesh2grid_stage_checkpoint == "enabled" and not args.activation_checkpoint:
        raise ValueError("--mesh2grid-stage-checkpoint=enabled requires --activation-checkpoint")
    if args.global_batch_size % args.data_parallel_replicas:
        raise ValueError("global batch size must be divisible by DP replicas")
    if args.global_micro_batch_size % args.data_parallel_replicas:
        raise ValueError("global micro-batch size must be divisible by DP replicas")
    if args.global_batch_size % args.global_micro_batch_size:
        raise ValueError("effective global batch size must be divisible by micro-batch size")
    if args.stop_after_global_step < 0:
        raise ValueError("--stop-after-global-step must be non-negative")
    if getattr(args, "diagnostic_mode", None) and args.schedule_recipe != OFFICIAL_2_TO_12_RECIPE:
        raise ValueError("diagnostics require the built-in training course")
    if args.schedule_recipe == "manifest":
        if not args.schedule_manifest:
            raise ValueError("--schedule-manifest is required when --schedule-recipe=manifest")
        if args.global_micro_batch_size != args.global_batch_size:
            raise ValueError(
                "manifest epoch schedules currently require "
                "--global-micro-batch-size to equal --global-batch-size"
            )
    elif args.schedule_manifest:
        raise ValueError(
            "--schedule-manifest cannot be combined with the built-in official_2_to_12 recipe"
        )
    if args.schedule_recipe == OFFICIAL_2_TO_12_RECIPE and args.training_stage != "era5_pretrain":
        raise ValueError(
            "official_2_to_12 is the ERA5 base-training recipe; "
            "HRES adaptation must use its separately approved schedule"
        )
    if args.schedule_recipe == OFFICIAL_2_TO_12_RECIPE:
        if selected_topology not in allowed_topologies:
            raise ValueError(
                f"the {PLATFORM_LABEL} full-model training topology must be {topology_description}"
            )
        if args.rollout_steps != 12:
            raise ValueError(
                "official_2_to_12 requires --rollout-steps=12 because that "
                "is the maximum trajectory stored by the corpus"
            )
        if args.mesh_size is not None:
            raise ValueError(
                "official_2_to_12 forbids --mesh-size overrides; "
                "reduced-budget runs must keep the complete operational model"
            )
        if not args.activation_checkpoint:
            raise ValueError(
                "official_2_to_12 full-model training requires --activation-checkpoint"
            )
        if args.rollout_checkpoint_segments != args.rollout_steps:
            raise ValueError(
                "official_2_to_12 requires one gradient-checkpoint segment per maximum rollout step"
            )
        if any(
            value != 0
            for value in (
                args.lat_start,
                args.lat_count,
                args.lon_start,
                args.lon_count,
            )
        ):
            raise ValueError(
                "official_2_to_12 forbids spatial crops; reduced-budget runs "
                "must not reduce the full global model/grid"
            )
    if (
        args.schedule_recipe == OFFICIAL_2_TO_12_RECIPE
        and args.finetune_updates % CURRICULUM_STAGE_COUNT
    ):
        raise ValueError(
            "--updates must be divisible by "
            f"{CURRICULUM_STAGE_COUNT} so rollout horizons "
            f"{CURRICULUM_ROLLOUT_START} through "
            f"{CURRICULUM_ROLLOUT_END} receive equal update budgets"
        )
    if args.allow_pretrained_era5_init and (
        args.init_mode != "checkpoint"
        or args.training_stage != "era5_pretrain"
        or args.resume_training_checkpoint
    ):
        raise ValueError(
            "--allow-pretrained-era5-init requires a new ERA5 checkpoint-initialized run"
        )
    if args.resume_training_checkpoint:
        if args.init_checkpoint:
            raise ValueError("exact resume and model-only initialization are mutually exclusive")
    elif args.init_mode == "checkpoint" and not args.init_checkpoint:
        raise ValueError("checkpoint initialization requires --init-checkpoint")
    elif args.init_mode == "random" and args.init_checkpoint:
        raise ValueError("--init-checkpoint requires checkpoint initialization")
    if args.training_stage == "era5_pretrain" and args.dataset_kind != "era5":
        raise ValueError("ERA5 pretraining requires an ERA5 corpus")
    if args.training_stage == "hres_finetune" and args.dataset_kind != "hres":
        raise ValueError("HRES fine-tuning requires an HRES corpus")
    if not math.isfinite(args.peak_tflops_per_device) or args.peak_tflops_per_device < 0:
        raise ValueError("--peak-tflops-per-device must be finite and non-negative")
    if args.peak_tflops_per_device > 0 and args.peak_tflops_source in (
        "",
        "unavailable",
        "unknown",
    ):
        raise ValueError("a positive peak requires --peak-tflops-source")
    if args.formal:
        if args.epochs < 1:
            raise ValueError("formal training requires a positive data cycle")
        if args.global_micro_batch_size < args.data_parallel_replicas:
            raise ValueError("formal training requires at least one sample per DP replica")
        if args.rollout_steps != 12:
            raise ValueError("formal training requires a 12-step rollout")
        if selected_topology not in allowed_topologies:
            raise ValueError(f"formal {PLATFORM_LABEL} topology must be {topology_description}")
        if any(
            value != 0
            for value in (
                args.lat_start,
                args.lat_count,
                args.lon_start,
                args.lon_count,
            )
        ):
            raise ValueError("formal training forbids a spatial crop")
        if (
            not args.resume_training_checkpoint
            and args.training_stage == "era5_pretrain"
            and args.init_mode != "random"
            and not args.allow_pretrained_era5_init
        ):
            raise ValueError("formal ERA5 pretraining must start from the fixed seed")
        if (
            not args.resume_training_checkpoint
            and args.training_stage == "hres_finetune"
            and args.init_mode != "checkpoint"
        ):
            raise ValueError("formal HRES adaptation requires an ERA5 checkpoint")
