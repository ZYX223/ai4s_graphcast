"""Training-only platform policies adapted from b7667b4 train_pipeline.sh."""

import os

if __package__ == "scripts.training":
    from ..platforms import TRAINING_DEFAULTS
    from ..platforms.common import DEFAULT_FAMILY, PLATFORMS
else:
    from platforms import TRAINING_DEFAULTS
    from platforms.common import DEFAULT_FAMILY, PLATFORMS


def training_platform(args):
    return args.platform or DEFAULT_FAMILY[args.device_type or "cuda"]


def platform_policy(args):
    platform = training_platform(args)
    device, backend, label, visibility, allocator = PLATFORMS[platform]
    if args.device_type and args.device_type != device:
        raise ValueError("--platform and --device-type disagree")
    env = {
        "GRAPHCAST_PLATFORM": platform,
        "GRAPHCAST_PLATFORM_LABEL": label,
        "GRAPHCAST_ACCELERATOR_TYPE": device,
        "GRAPHCAST_BACKEND": backend,
        allocator: os.environ.get(allocator, "expandable_segments:True"),
    }
    if visibility in os.environ:
        env[visibility] = os.environ[visibility]
    if args.physical_devices:
        cards = args.physical_devices.split(",")
        if len(cards) != args.mp * args.dp or len(set(cards)) != len(cards):
            raise ValueError("--physical-devices must select exactly MP * DP distinct cards")
        env[visibility] = args.physical_devices
    values = {
        "gradient_sync": "manual" if args.mp in (1, 4) else "ddp",
        "mesh_split_step": 8,
        "mesh_checkpoint_granularity": "auto",
        "mesh_edge_input_projection": "concatenated",
        "edge_chunk_size": 131072,
        "grid_node_chunk_size": 131072,
        "mesh_edge_chunk_size": 0,
        "loss_grid_chunk_size": 0,
        "grid2mesh_stage_device": "primary",
        "grid2mesh_node_stage_device": "stage",
        "grid2mesh_stage_checkpoint": "enabled",
        "mesh2grid_stage_device": "output",
        "mesh2grid_node_stage_device": "stage",
        "mesh2grid_decoder_stage_device": "output",
        "mesh2grid_stage_checkpoint": "disabled",
        "single_step_rollout_checkpoint": "disabled",
        "rollout_checkpoint_implementation": "non_reentrant",
        "split_cache_max_gib": 16.0,
        "data_prefetch_depth": 1,
    }
    if platform in TRAINING_DEFAULTS:
        TRAINING_DEFAULTS[platform](args, values, env)
    if args.mp in (1, 2):
        values.update(
            edge_chunk_size=8192,
            grid_node_chunk_size=4096,
            mesh_edge_chunk_size=8192,
            loss_grid_chunk_size=65536,
            mesh_split_step=8,
            mesh_checkpoint_granularity="step",
            rollout_checkpoint_implementation="non_reentrant",
            grid2mesh_stage_device="primary",
            grid2mesh_node_stage_device="stage",
            mesh2grid_stage_device="output",
            mesh2grid_node_stage_device="primary",
            mesh2grid_decoder_stage_device="primary",
            mesh2grid_stage_checkpoint="enabled",
            single_step_rollout_checkpoint="enabled",
        )
        if args.mp == 1:
            # Share the same single-device recipe across all accelerator backends.
            values.update(mesh_split_step=16, rollout_checkpoint_implementation="reentrant")
    for key in values:
        override = getattr(args, key, None)
        if override is not None:
            values[key] = override
    if (
        values["gradient_sync"] == "ddp"
        and values["rollout_checkpoint_implementation"] == "reentrant"
    ):
        raise ValueError("DDP requires non_reentrant rollout checkpointing")
    return values, env
