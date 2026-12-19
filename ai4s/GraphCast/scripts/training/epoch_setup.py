"""Stage 1 & 2 of the canonical training engine: runtime/contract setup and model/optimizer init."""

from __future__ import annotations

import json
import math
import os
import random
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
from epoch_arguments import TRAINING_VARIANTS, use_mesh_gather_add
from epoch_reporting import STEP_HEADER, TrainingProgress


def initialize_distributed_and_contract(runner: Any, args: Any, state: Any) -> None:
    """Initialize distributed context, operator replacements, corpus, and resume contract."""
    if args.training_variant == "h100-v2":
        from graphcast_compat.h100_input import disable_process_thp

        disable_process_thp()
    run_dir = state.run_dir
    startup_started = state.startup_started
    schedule, schedule_source = runner.resolve_training_schedule(args)
    first_schedule_value = schedule.value_for_update(0)
    if first_schedule_value.rollout_steps > args.rollout_steps:
        raise ValueError("schedule rollout exceeds the dataset rollout window")
    tensor_core_enabled = args.tensor_core == "enabled"
    math_mode = runner.configure_float32_math(tensor_core_enabled)
    runner._rank_zero_progress(
        "official_graphcast_init",
        stage="run_contract",
        status="ready",
        elapsed_s=f"{time.perf_counter() - startup_started:.3f}",
    )
    stage_started = time.perf_counter()
    runner._rank_zero_progress(
        "official_graphcast_init",
        stage="distributed_context",
        status="start",
        data_parallel_replicas=args.data_parallel_replicas,
        model_parallel_devices=args.mp_devices_per_replica,
    )
    context = runner.DistributedContext.from_environment(
        dp_replicas=args.data_parallel_replicas,
        mp_devices_per_replica=args.mp_devices_per_replica,
    )
    state.context = context
    serial_musa_backward = context.accelerator_type == "musa" and context.mp_devices_per_replica > 1
    prewarmed_collective_devices = context.prewarm_device_collectives()
    runner._rank_zero_progress(
        "official_graphcast_init",
        rank=context.rank,
        stage="distributed_context",
        status="ready",
        tensor_backend=context.backend,
        object_backend=context.object_collective_backend,
        object_group_expected_peers=context.world_size - 1,
        devices=",".join(str(index) for index in context.device_indices),
        prewarmed_collective_devices=prewarmed_collective_devices,
        backward_execution=("serial_musa" if serial_musa_backward else "runtime_default"),
        elapsed_s=f"{time.perf_counter() - stage_started:.3f}",
    )
    if context.is_primary:
        runner._write_state_marker(run_dir, "RUNNING")
    context.barrier()
    rank_dir = run_dir / f"rank_{context.rank}"
    rank_dir.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.deterministic:
        torch.use_deterministic_algorithms(True)
        if context.accelerator_type == "cuda":
            torch.backends.cudnn.benchmark = False
    runner.reset_peak_memory(context.device_indices)
    input_device = runner.accelerator_device(
        context.device_indices[0],
        context.accelerator_type,
    )
    mesh_first_device = input_device
    secondary_device = runner.accelerator_device(
        context.device_indices[0 if args.mp_devices_per_replica == 1 else 1],
        context.accelerator_type,
    )
    # MP=1/2 aliases the four logical stages onto one/two physical devices.
    output_device = secondary_device
    if args.mp_devices_per_replica == 4:
        mesh_first_device = runner.accelerator_device(
            context.device_indices[1],
            context.accelerator_type,
        )
        secondary_device = runner.accelerator_device(
            context.device_indices[2],
            context.accelerator_type,
        )
        output_device = runner.accelerator_device(
            context.device_indices[3],
            context.accelerator_type,
        )
    flagos_runtime = runner.enable_network_replacements_from_env(device=input_device)
    if args.formal and flagos_runtime.skipped:
        raise ValueError(
            "formal training cannot skip unknown FlagOS operators: "
            + ",".join(flagos_runtime.skipped)
        )
    operator_mode = "flaggems" if flagos_runtime.enabled else "torch_native"
    operator_replacement = {
        "mode": operator_mode,
        "enabled": flagos_runtime.enabled,
        "operators": list(flagos_runtime.operators),
        "skipped": list(flagos_runtime.skipped),
        "runtime": flagos_runtime.metadata,
    }
    runner._rank_zero_progress(
        "official_graphcast_init",
        rank=context.rank,
        stage="operator_replacement",
        status="ready",
        mode=operator_mode,
        operators=(",".join(flagos_runtime.operators) if flagos_runtime.operators else "none"),
        skipped=(",".join(flagos_runtime.skipped) if flagos_runtime.skipped else "none"),
    )
    runner.json_dump(
        rank_dir / "topology.json",
        {
            "rank": context.rank,
            "world_size": context.world_size,
            "device_indices": list(context.device_indices),
            "input_device": str(input_device),
            "mesh_first_device": str(mesh_first_device),
            "secondary_device": str(secondary_device),
            "output_device": str(output_device),
            "tensor_collective_backend": context.backend,
            "object_collective_backend": (context.object_collective_backend),
            "operator_replacement": operator_replacement,
        },
    )

    stage_started = time.perf_counter()
    runner._rank_zero_progress(
        "official_graphcast_init",
        rank=context.rank,
        stage="dataset",
        status="start",
        split_start=args.training_start or "manifest_start",
        split_end=args.training_end or "manifest_end",
        max_rollout=args.rollout_steps,
    )
    dataset = runner.OfficialTrainingCorpus(
        args.corpus_manifest,
        config_path=args.config,
        rollout_steps=args.rollout_steps,
        split_start=args.training_start or None,
        split_end=args.training_end or None,
        lat_start=args.lat_start,
        lat_count=args.lat_count,
        lon_start=args.lon_start,
        lon_count=args.lon_count,
        split_cache_max_gib=args.split_cache_max_gib,
        reuse_windows=bool(args.training_variant)
        and TRAINING_VARIANTS[args.training_variant]["reuse_windows"],
    )
    state.dataset = dataset
    manifest = dataset.manifest
    if (
        manifest.dataset_kind != args.dataset_kind
        or manifest.training_stage != args.training_stage
        or manifest.data_role != "train"
    ):
        raise ValueError("training corpus role disagrees with --dataset-kind/--training-stage")
    runner.validate_formal_dataset(dataset, formal=args.formal)
    available_windows_by_rollout = {
        rollout: dataset.window_count_for_rollout(rollout)
        for rollout in range(1, args.rollout_steps + 1)
    }
    microbatch_plan = runner.MicrobatchPlan.create(
        global_batch_size=args.global_batch_size,
        micro_batch_size=args.global_micro_batch_size,
    )
    local_batch_size = context.local_batch_size(global_batch_size=microbatch_plan.micro_batch_size)
    initial_plan = runner.EpochPlan.create(
        dataset.window_indices,
        epoch=0,
        seed=args.seed,
        global_batch_size=args.global_batch_size,
        shuffle=True,
    )
    target_optimizer_updates = (
        schedule.total_updates if args.schedule_recipe == runner.OFFICIAL_2_TO_12_RECIPE else None
    )
    if target_optimizer_updates is not None:
        # EpochPlan is retained only as an exact-resume cursor container.
        # Official batches ignore its ordering and are sampled with
        # replacement by optimizer-update index.
        training_epoch_limit = math.ceil(target_optimizer_updates / initial_plan.optimizer_steps)
        run_mode = "official_2_to_12_updates"
    else:
        training_epoch_limit = args.epochs
        run_mode = "epoch_rehearsal"
    planned_optimizer_updates = (
        target_optimizer_updates
        if target_optimizer_updates is not None
        else training_epoch_limit * initial_plan.optimizer_steps
    )
    schedule_phase_updates = tuple(phase["updates"] for phase in schedule.to_dict()["phases"])
    runner._rank_zero_progress(
        "official_graphcast_init",
        rank=context.rank,
        stage="dataset",
        status="ready",
        windows=len(dataset.window_indices),
        windows_by_rollout=",".join(
            f"{rollout}:{count}" for rollout, count in (available_windows_by_rollout.items())
        ),
        sampling=(
            "with_replacement"
            if target_optimizer_updates is not None
            else "without_replacement_epoch"
        ),
        global_batch_size=args.global_batch_size,
        global_micro_batch_size=microbatch_plan.micro_batch_size,
        local_micro_batch_size=local_batch_size,
        gradient_accumulation_steps=(microbatch_plan.accumulation_steps),
        planned_updates=planned_optimizer_updates,
        split_cache_enabled=dataset.split_cache_status["enabled"],
        split_cache_loaded_bytes=dataset.split_cache_status["loaded_bytes"],
        split_cache_preload_s=(f"{dataset.split_cache_status['preload_seconds']:.6f}"),
        split_cache_reason=dataset.split_cache_status["reason"],
        data_prefetch_depth=args.data_prefetch_depth,
        elapsed_s=f"{time.perf_counter() - stage_started:.3f}",
    )
    resume_contract = {
        "graph_topology_version": runner.CANONICAL_GRAPH_TOPOLOGY_VERSION,
        "training_stage": args.training_stage,
        "dataset_kind": args.dataset_kind,
        "corpus_index": str(manifest.path),
        "config": str(Path(args.config).expanduser().resolve()),
        "stats_dir": str(Path(args.stats_dir).expanduser().resolve()),
        "validation_corpus_index": (
            str(Path(args.validation_corpus_manifest).expanduser().resolve())
            if args.validation_corpus_manifest
            else None
        ),
        "schedule_digest": schedule.digest,
        "schedule_recipe": args.schedule_recipe,
        "schedule_source": schedule_source,
        "target_optimizer_updates": target_optimizer_updates,
        "official_data_utils_reference": (dataset.official_data_utils_reference),
        "target_materialization": ("two_inputs_plus_active_target_lead_times_before_load"),
        "available_windows_by_rollout": {
            str(key): value for key, value in (available_windows_by_rollout.items())
        },
        "precision": "fp32",
        "tensor_core_enabled": tensor_core_enabled,
        "global_batch_size": args.global_batch_size,
        "global_micro_batch_size": microbatch_plan.micro_batch_size,
        "local_micro_batch_size": local_batch_size,
        "gradient_accumulation_steps": (microbatch_plan.accumulation_steps),
        "training_sampling": (
            "trajectory_with_replacement_per_optimizer_update"
            if target_optimizer_updates is not None
            else "deterministic_without_replacement_epoch"
        ),
        "data_parallel_replicas": context.dp_replicas,
        "mp_devices_per_replica": context.mp_devices_per_replica,
        "gradient_sync": args.gradient_sync,
        "operator_replacement": runner.replacement_resume_policy(operator_replacement),
        "rollout_steps": args.rollout_steps,
        "rollout_checkpoint_segments": (args.rollout_checkpoint_segments),
        "rollout_checkpoint_implementation": (args.rollout_checkpoint_implementation),
        "single_step_rollout_checkpoint": (args.single_step_rollout_checkpoint),
        "mesh_split_step": args.mesh_split_step,
        "mesh_checkpoint_granularity": (args.mesh_checkpoint_granularity),
        "grid2mesh_stage_device": args.grid2mesh_stage_device,
        "grid2mesh_node_stage_device": (args.grid2mesh_node_stage_device),
        "grid2mesh_stage_checkpoint": (args.grid2mesh_stage_checkpoint),
        "mesh2grid_stage_device": args.mesh2grid_stage_device,
        "mesh2grid_node_stage_device": (args.mesh2grid_node_stage_device),
        "mesh2grid_decoder_stage_device": (args.mesh2grid_decoder_stage_device),
        "mesh2grid_stage_checkpoint": (args.mesh2grid_stage_checkpoint),
        "mesh_edge_chunk_size_override": args.mesh_edge_chunk_size,
        "edge_chunk_size_override": args.edge_chunk_size,
        "grid_node_chunk_size_override": args.grid_node_chunk_size,
        "loss_grid_chunk_size": args.loss_grid_chunk_size,
        "activation_checkpoint": args.activation_checkpoint,
        "seed": args.seed,
        "progress_unit": ("optimizer_update" if target_optimizer_updates is not None else "epoch"),
        "internal_data_cycle_limit": training_epoch_limit,
        "requested_epochs": (None if target_optimizer_updates is not None else args.epochs),
        "training_start": args.training_start,
        "training_end": args.training_end,
        "lat_start": args.lat_start,
        "lat_count": args.lat_count,
        "lon_start": args.lon_start,
        "lon_count": args.lon_count,
        "mesh_size": args.mesh_size,
        "deterministic": args.deterministic,
        "validation_mode": args.validation_mode,
        "validation_steps": args.validation_steps,
    }
    # Keep existing concatenated checkpoints resumable. The opt-in algebra
    # change must still be recorded and must not silently cross exact resume.
    if args.training_variant:
        resume_contract["training_variant"] = args.training_variant
    if args.mesh_edge_input_projection != "concatenated":
        resume_contract["mesh_edge_input_projection"] = args.mesh_edge_input_projection
    # Optional execution policies are part of exact resume identity; do not
    # retrofit their metadata into pre-existing checkpoints.
    if args.edge_gather_group_size != 1:
        resume_contract["edge_gather_group_size"] = args.edge_gather_group_size
    if args.resident_training_inputs != "disabled":
        resume_contract["resident_training_inputs"] = args.resident_training_inputs
    if context.is_primary:
        runner.write_immutable_json(
            run_dir / "run_config.json",
            {
                "schema_version": 1,
                "run_mode": run_mode,
                "backward_execution": (
                    "serial_musa" if serial_musa_backward else "runtime_default"
                ),
                "corpus_index": str(manifest.path),
                "schedule_recipe": args.schedule_recipe,
                "schedule_source": schedule_source,
                "source_priority": [
                    "operator_handoff_graphcast_compat",
                    "pinned_deepmind_weathernext",
                    "flagos_torch_distributed_glue",
                ],
                "data_pipeline": {
                    # Measurements change on every reopen; full status is
                    # preserved in the per-rank invocation observations.
                    "split_cache": {"max_gib": args.split_cache_max_gib},
                    "data_prefetch": {
                        "depth": args.data_prefetch_depth,
                        "producer_count": (1 if args.data_prefetch_depth == 1 else 0),
                        "worker_device": "cpu",
                        "accelerator_transfer_thread": "training_main",
                    },
                },
                "resume_contract": resume_contract,
            },
        )
        runner.write_immutable_json(
            run_dir / "schedule.json",
            {
                **schedule.to_dict(),
                "schedule_digest": schedule.digest,
                "source_manifest": schedule_source,
            },
        )
        runner.write_immutable_json(
            run_dir / "environment.json",
            runner._environment_contract(context),
        )
    context.barrier()
    state.available_windows_by_rollout = available_windows_by_rollout
    state.context = context
    state.dataset = dataset
    state.first_schedule_value = first_schedule_value
    state.initial_plan = initial_plan
    state.input_device = input_device
    state.local_batch_size = local_batch_size
    state.manifest = manifest
    state.math_mode = math_mode
    state.mesh_first_device = mesh_first_device
    state.microbatch_plan = microbatch_plan
    state.operator_mode = operator_mode
    state.operator_replacement = operator_replacement
    state.output_device = output_device
    state.planned_optimizer_updates = planned_optimizer_updates
    state.rank_dir = rank_dir
    state.resume_contract = resume_contract
    state.run_mode = run_mode
    state.schedule = schedule
    state.schedule_phase_updates = schedule_phase_updates
    state.secondary_device = secondary_device
    state.serial_musa_backward = serial_musa_backward
    state.target_optimizer_updates = target_optimizer_updates
    state.tensor_core_enabled = tensor_core_enabled
    state.training_epoch_limit = training_epoch_limit


def initialize_model_and_optimizer(runner: Any, args: Any, state: Any) -> None:
    """Load initial/resume checkpoint, construct model/pipeline/optimizer, and start profiler."""
    context = state.context
    dataset = state.dataset
    initial_plan = state.initial_plan
    input_device = state.input_device
    local_batch_size = state.local_batch_size
    manifest = state.manifest
    math_mode = state.math_mode
    mesh_first_device = state.mesh_first_device
    operator_replacement = state.operator_replacement
    output_device = state.output_device
    planned_optimizer_updates = state.planned_optimizer_updates
    resume_contract = state.resume_contract
    run_dir = state.run_dir
    schedule = state.schedule
    secondary_device = state.secondary_device
    serial_musa_backward = state.serial_musa_backward
    startup_started = state.startup_started
    target_optimizer_updates = state.target_optimizer_updates
    tensor_core_enabled = state.tensor_core_enabled
    training_epoch_limit = state.training_epoch_limit
    resume_payload = None
    init_state = None
    initial_lineage: dict[str, Any]
    if args.resume_training_checkpoint:
        resume_payload = runner.load_resume_checkpoint(
            args.resume_training_checkpoint,
            resume_contract=resume_contract,
        )
        cursor = runner.TrainingCursor.from_dict(resume_payload["cursor"])
        if cursor.epoch >= training_epoch_limit:
            raise ValueError("resume checkpoint already completed all data cycles")
        if (
            target_optimizer_updates is not None
            and cursor.global_optimizer_step >= target_optimizer_updates
        ):
            raise ValueError("resume checkpoint already completed the update recipe")
        resume_plan = runner.EpochPlan.create(
            dataset.window_indices,
            epoch=cursor.epoch,
            seed=args.seed,
            global_batch_size=args.global_batch_size,
            shuffle=True,
        )
        resume_plan.validate_cursor(cursor.next_batch_index)
        if cursor.epoch_plan_digest != resume_plan.digest:
            raise ValueError("resume checkpoint EpochPlan disagrees")
        init_state = resume_payload["model_state"]
        metadata = resume_payload["metadata"]
        initial_lineage = dict(metadata.get("initial_lineage", {}))
    else:
        cursor = runner.TrainingCursor(
            epoch=0,
            next_batch_index=0,
            global_optimizer_step=0,
            epoch_plan_digest=initial_plan.digest,
        )
        if args.init_mode == "checkpoint":
            (
                init_state,
                init_metadata,
                init_sha256,
            ) = runner.load_model_only_checkpoint(
                args.init_checkpoint,
                formal=args.formal,
                training_stage=args.training_stage,
                tensor_core_enabled=tensor_core_enabled,
            )
            initial_lineage = {
                "mode": "model_only_checkpoint",
                "checkpoint": str(Path(args.init_checkpoint).expanduser().resolve()),
                "checkpoint_sha256": init_sha256,
                "metadata": init_metadata,
            }
        else:
            initial_lineage = {
                "mode": "pytorch_seeded_random",
                "seed": args.seed,
            }

    stage_started = time.perf_counter()
    runner._rank_zero_progress(
        "official_graphcast_init",
        rank=context.rank,
        stage="model",
        status="start",
        mesh_size=args.mesh_size or "config_default",
        activation_checkpoint=args.activation_checkpoint,
        rollout_checkpoint_segments=args.rollout_checkpoint_segments,
        single_step_rollout_checkpoint=(args.single_step_rollout_checkpoint),
    )
    config = runner.GoogleSmallConfig.from_yaml(args.config)
    if args.mesh_size is not None:
        config = replace(config, mesh_size=args.mesh_size)
    if args.mesh_edge_chunk_size:
        config = replace(
            config,
            mesh_edge_chunk_size=args.mesh_edge_chunk_size,
        )
    if args.edge_chunk_size:
        config = replace(
            config,
            mesh2grid_edge_chunk_size=args.edge_chunk_size,
        )
    if args.grid_node_chunk_size:
        config = replace(
            config,
            grid_node_chunk_size=args.grid_node_chunk_size,
        )
    if args.schedule_recipe == runner.OFFICIAL_2_TO_12_RECIPE:
        runner.validate_full_operational_model_config(config)
    stats = runner.load_normalization_stats(args.stats_dir)
    model = runner.GoogleSmallCompatibleModel(config)
    if args.training_variant:
        model.long_rollout_mesh_group = TRAINING_VARIANTS[args.training_variant][
            "long_rollout_mesh_group"
        ]
    model.mesh_gnn.edge_input_projection_mode = args.mesh_edge_input_projection
    model.mesh_gnn.fuse_projected_rows = use_mesh_gather_add(
        args.training_variant, args.mesh_edge_input_projection, os.environ
    )
    for graphnet in (model.grid2mesh_gnn, model.mesh_gnn, model.mesh2grid_gnn):
        graphnet.edge_gather_group_size = args.edge_gather_group_size
    if init_state is not None:
        model.load_state_dict(init_state, strict=True)
    model.init_graph(
        latitudes=dataset.latitudes,
        longitudes=dataset.longitudes,
    )
    runner.configure_model_precision(model, "fp32")
    model.configure_four_stage_pipeline(
        input_device,
        mesh_first_device,
        secondary_device,
        output_device,
        split_step=args.mesh_split_step,
        activation_checkpoint=args.activation_checkpoint,
        checkpoint_mesh_per_step=(args.mesh_checkpoint_granularity == "step"),
        grid2mesh_stage_device=args.grid2mesh_stage_device,
        grid2mesh_node_stage_device=(args.grid2mesh_node_stage_device),
        checkpoint_grid2mesh_stage=(args.grid2mesh_stage_checkpoint == "enabled"),
        mesh2grid_stage_device=args.mesh2grid_stage_device,
        mesh2grid_node_stage_device=(args.mesh2grid_node_stage_device),
        mesh2grid_decoder_stage_device=(args.mesh2grid_decoder_stage_device),
        checkpoint_mesh2grid_stage=(args.mesh2grid_stage_checkpoint == "enabled"),
    )
    model.train()
    unroll = runner.EpochAutoregressiveModule(
        model,
        checkpoint_segments=args.rollout_checkpoint_segments,
        retain_last=bool(args.training_variant),
        checkpoint_single_step=(args.single_step_rollout_checkpoint == "enabled"),
        checkpoint_implementation=(args.rollout_checkpoint_implementation),
        save_rollout_inputs_on_cpu=args.save_rollout_inputs_on_cpu,
        loss_grid_chunk_size=args.loss_grid_chunk_size,
        resident_training_inputs=args.resident_training_inputs == "enabled",
    )
    wrapped_unroll = context.wrap_ddp(unroll) if args.gradient_sync == "ddp" else unroll
    next_schedule_value = schedule.value_for_update(cursor.global_optimizer_step)
    optimizer = runner.build_graphcast_adamw(
        model,
        lr=next_schedule_value.learning_rate,
    )
    if resume_payload is not None:
        optimizer.load_state_dict(resume_payload["optimizer_state"])
        runner._set_learning_rate(
            optimizer,
            next_schedule_value.learning_rate,
        )
        rng_states = resume_payload["rng_states_by_rank"]
        if len(rng_states) != context.world_size:
            raise ValueError("resume RNG rank count disagrees")
        runner.restore_rng_state(
            rng_states[context.rank],
            cuda_device_indices=context.device_indices,
            accelerator_type=context.accelerator_type,
        )

    runner._rank_zero_progress(
        "official_graphcast_init",
        rank=context.rank,
        stage="model",
        status="ready",
        elapsed_s=f"{time.perf_counter() - stage_started:.3f}",
    )
    stage_started = time.perf_counter()
    runner._rank_zero_progress(
        "official_graphcast_init",
        rank=context.rank,
        stage="replica_initialization",
        status="start",
    )
    replica_count = (
        context.world_size
        if args.gradient_sync == "ddp"
        else runner.validate_initial_replica_state(context, model)
    )
    runner._rank_zero_progress(
        "official_graphcast_init",
        rank=context.rank,
        stage="replica_initialization",
        status="ready",
        replicas=replica_count,
        elapsed_s=f"{time.perf_counter() - stage_started:.3f}",
    )
    forward_flops_local = model.estimate_forward_linear_flops(batch_size=local_batch_size)
    forward_flops_global = int(context.global_sum(float(forward_flops_local)))
    one_lead_training_flops = forward_flops_global * 3
    graph_contract = {
        **model.graph_topology_contract(),
        "local_batch_size_for_flops": local_batch_size,
        "forward_linear_flops_local": forward_flops_local,
        "data_parallel_replicas": context.world_size,
        "forward_linear_flops_global": forward_flops_global,
        "one_lead_training_flops_global": one_lead_training_flops,
    }
    if args.schedule_recipe == runner.OFFICIAL_2_TO_12_RECIPE:
        runner.validate_canonical_operational_graph_contract(graph_contract)
    graph_contracts = context.gather_objects(graph_contract)
    if any(candidate != graph_contracts[0] for candidate in graph_contracts[1:]):
        raise RuntimeError(
            f"data-parallel ranks initialized different graph contracts: {graph_contracts}"
        )
    if context.is_primary:
        runner.write_immutable_json(
            run_dir / "graph_contract.json",
            graph_contract,
        )
    runner._rank_zero_progress(
        "official_graphcast_init",
        rank=context.rank,
        stage="graph_contract",
        status="ready",
        grid_nodes=graph_contract["grid_nodes"],
        mesh_nodes=graph_contract["mesh_nodes"],
        grid2mesh_edges=graph_contract["grid2mesh_edges"],
        mesh_edges=graph_contract["mesh_edges"],
        mesh2grid_edges=graph_contract["mesh2grid_edges"],
        forward_flops_global=forward_flops_global,
    )
    recompute_counter = runner.RecomputeFlopCounter()
    segment_start_step = cursor.global_optimizer_step + 1
    metrics_path = run_dir / "metrics" / f"segment_{segment_start_step:08d}.jsonl"
    # Only a verified checkpoint may supply the prefix absent from a fresh directory.
    state.metric_offset = 0
    if (
        resume_payload is not None
        and target_optimizer_updates is not None
        and not any(metrics_path.parent.glob("segment_*.jsonl"))
    ):
        state.metric_offset = cursor.global_optimizer_step
    if context.is_primary and metrics_path.exists():
        raise FileExistsError(f"metric segment already exists: {metrics_path}")
    context.barrier()
    # Segment-specific evidence must survive metric-list rewrites at
    # profiling/finalization. Hash real state/data outside update timing.
    from graphcast_compat.training_diagnostics import initial_state, segment_start_record

    states_by_rank = context.gather_objects(initial_state(model, optimizer, context.rank))
    runtime_by_rank = context.gather_objects({"rank": context.rank, **operator_replacement})
    if context.is_primary:
        start_record = segment_start_record(
            start_optimizer_step=cursor.global_optimizer_step,
            states_by_rank=states_by_rank,
            runtime_by_rank=runtime_by_rank,
            resume_contract=resume_contract,
            resolved_precision=math_mode,
            manifest=manifest,
            optimizer=runner.graphcast_optimizer_metadata(lr=next_schedule_value.learning_rate),
            per_variable_weights=runner.PER_VARIABLE_WEIGHTS,
            execution_policy={
                "data_prefetch_depth": args.data_prefetch_depth,
                "split_cache_max_gib": args.split_cache_max_gib,
                "backward_execution": "serial_musa" if serial_musa_backward else "runtime_default",
            },
        )
        if operator_replacement["enabled"] and (
            identity := os.environ.get("GRAPHCAST_OPERATOR_IDENTITY")
        ):
            start_record["operator_identity"] = json.loads(identity)
        runner.write_immutable_json(metrics_path.with_suffix(".start.json"), start_record)
        total = min(
            args.stop_after_global_step or planned_optimizer_updates, planned_optimizer_updates
        )
        state.progress = TrainingProgress(total, start_record)
    context.barrier()
    profiler_run_dir = run_dir / "processes" / f"from_{segment_start_step:08d}"
    runner._atomic_json_dump(
        profiler_run_dir / f"rank_{context.rank}" / "runtime.json",
        {
            "schema_version": 1,
            "rank": context.rank,
            "segment_start_optimizer_step": segment_start_step,
            "operator_replacement": operator_replacement,
            "split_cache": dataset.split_cache_status,
        },
    )
    if context.is_primary:
        runner._atomic_json_dump(
            profiler_run_dir / "process.json",
            {
                "schema_version": 1,
                "segment_start_optimizer_step": segment_start_step,
                "resume_training_checkpoint": (
                    str(Path(args.resume_training_checkpoint).expanduser().resolve())
                    if args.resume_training_checkpoint
                    else None
                ),
                "argv": sys.argv,
                "pid": os.getpid(),
                "started_at_unix": time.time(),
            },
        )
        runner._write_heartbeat(
            run_dir,
            state="RUNNING",
            global_optimizer_step=cursor.global_optimizer_step,
            epoch=cursor.epoch,
            next_batch_index=cursor.next_batch_index,
        )
    context.barrier()
    profiler = runner.HotspotProfiler(
        runner.profile_config(
            args,
            run_dir=profiler_run_dir,
            rank=context.rank,
        ),
        input_device,
    )
    metrics: list[dict[str, Any]] = []
    checkpoint_record: dict[str, Any] | None = None
    stopped = False
    if context.is_primary:
        print(
            f"READY  init={time.perf_counter() - startup_started:.2f}s  first_step={segment_start_step}",
            flush=True,
        )
        print(STEP_HEADER, flush=True)
    profiler.start()
    state.checkpoint_record = checkpoint_record
    state.config = config
    state.cursor = cursor
    state.forward_flops_global = forward_flops_global
    state.initial_lineage = initial_lineage
    state.metrics = metrics
    state.metrics_path = metrics_path
    state.model = model
    state.one_lead_training_flops = one_lead_training_flops
    state.optimizer = optimizer
    state.profiler = profiler
    state.profiler_run_dir = profiler_run_dir
    state.recompute_counter = recompute_counter
    state.stats = stats
    state.stopped = stopped
    state.wrapped_unroll = wrapped_unroll
