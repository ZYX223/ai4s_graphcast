"""Stage 3 of the canonical training engine: epoch loop, microbatch accumulation, and boundaries."""

from __future__ import annotations

import json
import math
import sys
import time
from contextlib import nullcontext
from dataclasses import replace
from functools import partial
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch


def _accumulate_update_microbatches(runner: Any, args: Any, state: Any, step_ctx: Any) -> None:
    """Prefetch/stage inputs and run forward/backward accumulation for one optimizer update."""
    config = state.config
    context = state.context
    data_prefetcher = state.data_prefetcher
    dataset = state.dataset
    input_device = state.input_device
    microbatch_plan = state.microbatch_plan
    optimizer = state.optimizer
    planned_optimizer_updates = state.planned_optimizer_updates
    profiler = state.profiler
    recompute_counter = state.recompute_counter
    schedule = state.schedule
    serial_musa_backward = state.serial_musa_backward
    stats = state.stats
    target_optimizer_updates = state.target_optimizer_updates
    training_epoch_limit = state.training_epoch_limit
    wrapped_unroll = state.wrapped_unroll
    active_rollout_steps = step_ctx.active_rollout_steps
    allow_replacement = step_ctx.allow_replacement
    batch_index = step_ctx.batch_index
    current_data_request = step_ctx.current_data_request
    epoch = step_ctx.epoch
    global_positions = step_ctx.global_positions
    global_sample_weights = step_ctx.global_sample_weights
    global_step = step_ctx.global_step
    plan = step_ctx.plan
    update_started = time.perf_counter()
    local_data_load_seconds = 0.0
    local_sample_seconds = 0.0
    local_batch_prepare_seconds = 0.0
    local_prefetch_wait_seconds = 0.0
    local_prefetch_worker_seconds = 0.0
    local_prefetch_worker_sample_seconds = 0.0
    local_prefetch_worker_prepare_seconds = 0.0
    local_prefetch_request_seconds = 0.0
    local_input_stage_seconds = 0.0
    optimizer.zero_grad(set_to_none=True)
    recompute_counter.reset()
    global_valid = 0
    global_loss_numerator = 0.0
    lead_loss_numerator: np.ndarray | None = None
    variable_loss_numerator: np.ndarray | None = None
    variable_names: tuple[str, ...] | None = None
    provenance_chunks: list[list[dict[str, Any]]] = []

    prepared_update: runner.PreparedOfficialUpdate | None = None
    if data_prefetcher is not None:
        prefetch_wait_started = time.perf_counter()
        prepared_update = data_prefetcher.take(current_data_request.key)
        staged = state.upload.stage(prepared_update) if state.upload else None
        local_prefetch_wait_seconds = time.perf_counter() - prefetch_wait_started
        local_data_load_seconds += local_prefetch_wait_seconds
        if (
            prepared_update.key != current_data_request.key
            or prepared_update.rollout_steps != active_rollout_steps
        ):
            raise RuntimeError("prefetched data disagrees with the active training update")
        expected_part_indices = tuple(part.index for part in microbatch_plan.parts)
        prepared_part_indices = tuple(part.index for part in prepared_update.microbatches)
        if prepared_part_indices != expected_part_indices:
            raise RuntimeError(
                "prefetched microbatch order differs from the gradient-accumulation plan"
            )
        local_prefetch_worker_seconds = prepared_update.worker_seconds
        local_prefetch_worker_sample_seconds = sum(
            part.sample_seconds for part in prepared_update.microbatches
        )
        local_prefetch_worker_prepare_seconds = sum(
            part.batch_prepare_seconds for part in prepared_update.microbatches
        )
        request_started = time.perf_counter()
        next_data_request = runner._next_official_update_data_request(
            current_global_step=global_step,
            current_epoch=epoch,
            current_batch_index=batch_index,
            current_plan=plan,
            training_epoch_limit=training_epoch_limit,
            planned_optimizer_updates=(planned_optimizer_updates),
            target_optimizer_updates=(target_optimizer_updates),
            stop_after_global_step=(args.stop_after_global_step),
            dataset=dataset,
            schedule=schedule,
            seed=args.seed,
            global_batch_size=args.global_batch_size,
            microbatch_plan=microbatch_plan,
            rank=context.rank,
            replicas=context.dp_replicas,
        )
        if next_data_request is not None:
            data_prefetcher.submit(
                next_data_request.key,
                next_data_request,
            )
        local_prefetch_request_seconds = time.perf_counter() - request_started

    for part_offset, part in enumerate(microbatch_plan.parts):
        part_positions = global_positions[part.batch_slice]
        part_weights = global_sample_weights[part.batch_slice]
        if prepared_update is None:
            data_started = time.perf_counter()
            sample_started = time.perf_counter()
            sample = dataset.sample_indices(
                window_indices=part_positions,
                sample_weights=part_weights,
                rank=context.rank,
                replicas=context.dp_replicas,
                target_rollout_steps=active_rollout_steps,
                allow_replacement=allow_replacement,
            )
            local_sample_seconds += time.perf_counter() - sample_started
            if sample.rollout_steps != active_rollout_steps:
                raise RuntimeError("materialized target horizon disagrees with schedule")
            batch_prepare_started = time.perf_counter()
            batch = runner.prepare_autoregressive_batch(
                sample.inputs,
                sample.targets,
                sample.forcings,
                config=config,
                stats=stats,
                input_device=input_device,
                per_variable_weights=runner.PER_VARIABLE_WEIGHTS,
                sample_weights=sample.sample_weights,
            )
            local_batch_prepare_seconds += time.perf_counter() - batch_prepare_started
            local_data_load_seconds += time.perf_counter() - data_started
            sample_local_valid_count = sample.valid_sample_count
            sample_global_valid_count = sample.global_valid_sample_count
            microbatch_provenance = runner.sample_provenance(
                sample,
                rollout_steps=active_rollout_steps,
            )
        else:
            prepared_part = prepared_update.microbatches[part_offset]
            sample_metadata = prepared_part.sample_metadata
            batch = prepared_part.batch
            if sample_metadata.global_window_indices != tuple(
                part_positions
            ) or sample_metadata.global_sample_weights != tuple(
                float(value) for value in part_weights
            ):
                raise RuntimeError(
                    "prefetched sample order or weights differ from the active training plan"
                )
            input_stage_started = time.perf_counter()
            if staged:
                batch, ready = staged.pop(0)
                torch.cuda.current_stream().wait_event(ready)
            else:
                batch = replace(
                    batch, initial_input_features=batch.initial_input_features.to(input_device)
                )
            input_stage_seconds = time.perf_counter() - input_stage_started
            local_input_stage_seconds += input_stage_seconds
            local_data_load_seconds += input_stage_seconds
            sample_local_valid_count = sample_metadata.valid_sample_count
            sample_global_valid_count = sample_metadata.global_valid_sample_count
            microbatch_provenance = sample_metadata.provenance
        current_variable_names = ()
        if variable_names is None:
            variable_names = current_variable_names
        elif variable_names != current_variable_names:
            raise RuntimeError("target variable order changed between micro-batches")
        context.barrier()
        runner.synchronize(context.device_indices)
        with profiler.record(f"graphcast/official_autoregressive_update/microbatch_{part.index}"):
            synchronization = (
                wrapped_unroll.no_sync()
                if args.gradient_sync == "ddp"
                and part.index + 1 < microbatch_plan.accumulation_steps
                else nullcontext()
            )
            with synchronization, recompute_counter.track():
                (
                    local_loss,
                    lead_tensor,
                    variable_tensor,
                ) = wrapped_unroll(batch)
                replica_scale = runner.loss_scale_for_valid_samples(
                    local_valid_count=(sample_local_valid_count),
                    global_valid_count=(sample_global_valid_count),
                    replicas=context.dp_replicas,
                )
                accumulation_scale = (
                    sample_global_valid_count / args.global_batch_size
                    if target_optimizer_updates is not None
                    else 1.0
                )
                # Multi-device MUSA autograd worker execution
                # was unstable in full-model training runs.
                with (
                    torch.autograd.set_multithreading_enabled(False)
                    if serial_musa_backward
                    else nullcontext()
                ):
                    (local_loss * replica_scale * accumulation_scale).backward()
        # Close every full-grid microbatch's accelerator work
        # before the next official data extraction/materialize
        # interval starts. Without this fence, asynchronous
        # pipeline work can be charged to the following
        # data_load_seconds interval (observed on MUSA), making
        # the derived compute/system denominator invalid.
        runner.synchronize(context.device_indices)

        micro_global_valid = sample_global_valid_count
        micro_global_loss = (
            context.global_sum(float(local_loss.detach().item()) * sample_local_valid_count)
            / micro_global_valid
        )
        micro_lead_losses = np.asarray(
            runner._weighted_distributed_tensor(
                lead_tensor,
                local_valid_count=(sample_local_valid_count),
                global_valid_count=micro_global_valid,
                context=context,
            ),
            dtype=np.float64,
        )
        micro_variable_losses = np.asarray(
            runner._weighted_distributed_tensor(
                variable_tensor,
                local_valid_count=(sample_local_valid_count),
                global_valid_count=micro_global_valid,
                context=context,
            ),
            dtype=np.float64,
        )
        global_valid += micro_global_valid
        global_loss_numerator += micro_global_loss * micro_global_valid
        if lead_loss_numerator is None:
            lead_loss_numerator = np.zeros_like(micro_lead_losses)
        if variable_loss_numerator is None:
            variable_loss_numerator = np.zeros_like(micro_variable_losses)
        lead_loss_numerator += micro_lead_losses * micro_global_valid
        variable_loss_numerator += micro_variable_losses * micro_global_valid
        provenance_chunks.append(context.gather_objects(microbatch_provenance))
        del (
            batch,
            local_loss,
            lead_tensor,
            variable_tensor,
        )
        if prepared_update is None:
            del sample
    step_ctx.global_loss_numerator = global_loss_numerator
    step_ctx.global_valid = global_valid
    step_ctx.lead_loss_numerator = lead_loss_numerator
    step_ctx.local_batch_prepare_seconds = local_batch_prepare_seconds
    step_ctx.local_data_load_seconds = local_data_load_seconds
    step_ctx.local_input_stage_seconds = local_input_stage_seconds
    step_ctx.local_prefetch_request_seconds = local_prefetch_request_seconds
    step_ctx.local_prefetch_wait_seconds = local_prefetch_wait_seconds
    step_ctx.local_prefetch_worker_prepare_seconds = local_prefetch_worker_prepare_seconds
    step_ctx.local_prefetch_worker_sample_seconds = local_prefetch_worker_sample_seconds
    step_ctx.local_prefetch_worker_seconds = local_prefetch_worker_seconds
    step_ctx.local_sample_seconds = local_sample_seconds
    step_ctx.provenance_chunks = provenance_chunks
    step_ctx.update_started = update_started
    step_ctx.variable_loss_numerator = variable_loss_numerator
    step_ctx.variable_names = variable_names


def _step_optimizer_and_time(runner: Any, args: Any, state: Any, step_ctx: Any) -> None:
    """Synchronize gradients, clip, step optimizer, and compute rank/global timing partitions."""
    context = state.context
    data_prefetcher = state.data_prefetcher
    model = state.model
    optimizer = state.optimizer
    profiler = state.profiler
    target_optimizer_updates = state.target_optimizer_updates
    global_loss_numerator = step_ctx.global_loss_numerator
    global_valid = step_ctx.global_valid
    lead_loss_numerator = step_ctx.lead_loss_numerator
    local_batch_prepare_seconds = step_ctx.local_batch_prepare_seconds
    local_data_load_seconds = step_ctx.local_data_load_seconds
    local_input_stage_seconds = step_ctx.local_input_stage_seconds
    local_prefetch_wait_seconds = step_ctx.local_prefetch_wait_seconds
    local_prefetch_worker_seconds = step_ctx.local_prefetch_worker_seconds
    local_sample_seconds = step_ctx.local_sample_seconds
    update_started = step_ctx.update_started
    variable_loss_numerator = step_ctx.variable_loss_numerator
    variable_names = step_ctx.variable_names
    if (
        global_valid <= 0
        or lead_loss_numerator is None
        or variable_loss_numerator is None
        or variable_names is None
    ):
        raise RuntimeError("optimizer update accumulated no valid samples")
    if target_optimizer_updates is not None and global_valid != args.global_batch_size:
        raise RuntimeError(
            "official with-replacement update did not materialize the complete global batch"
        )
    synchronized_gradient_count = (
        context.synchronize_gradients(model)
        if args.gradient_sync == "manual"
        else sum(p.grad is not None for p in model.parameters())
    )
    if not math.isfinite(global_loss_numerator):
        raise FloatingPointError("non-finite GraphCast update loss")
    # Global-norm clipping already rejects non-finite gradients.
    # Avoid three device-to-host reductions for every parameter.
    grad_norm_before_clip = runner.clip_graphcast_gradients(model)
    grad_ok = True
    with profiler.record("graphcast/optimizer"):
        optimizer.step()
    runner.synchronize(context.device_indices)
    local_end_to_end_seconds = time.perf_counter() - update_started
    # Reduce each rank's non-data duration directly.  Taking
    # max(end-to-end) - max(data) mixes two independently
    # selected ranks and can collapse to zero on asynchronous
    # vendor runtimes even though every rank completed a full
    # forward/backward/gradient-sync/optimizer update.
    local_step_seconds = local_end_to_end_seconds - local_data_load_seconds
    if local_step_seconds <= 0.0:
        raise RuntimeError(
            "invalid local training timing partition: "
            f"rank={context.rank} "
            f"data_s={local_data_load_seconds:.9f} "
            f"e2e_s={local_end_to_end_seconds:.9f} "
            f"compute_s={local_step_seconds:.9f}"
        )
    global_data_load_seconds = context.global_max_seconds(local_data_load_seconds)
    end_to_end_seconds = context.global_max_seconds(local_end_to_end_seconds)
    step_seconds = context.global_max_seconds(local_step_seconds)
    if data_prefetcher is None:
        local_data_other_seconds = max(
            0.0,
            local_data_load_seconds - local_sample_seconds - local_batch_prepare_seconds,
        )
    else:
        local_data_other_seconds = max(
            0.0,
            local_data_load_seconds - local_prefetch_wait_seconds - local_input_stage_seconds,
        )
    local_prefetch_overlap_seconds = max(
        0.0,
        local_prefetch_worker_seconds - local_prefetch_wait_seconds,
    )
    step_ctx.end_to_end_seconds = end_to_end_seconds
    step_ctx.global_data_load_seconds = global_data_load_seconds
    step_ctx.grad_norm_before_clip = grad_norm_before_clip
    step_ctx.grad_ok = grad_ok
    step_ctx.local_data_other_seconds = local_data_other_seconds
    step_ctx.local_end_to_end_seconds = local_end_to_end_seconds
    step_ctx.local_prefetch_overlap_seconds = local_prefetch_overlap_seconds
    step_ctx.local_step_seconds = local_step_seconds
    step_ctx.step_seconds = step_seconds
    step_ctx.synchronized_gradient_count = synchronized_gradient_count


def _record_update_metrics(runner: Any, args: Any, state: Any, step_ctx: Any) -> None:
    """Write timing/metric JSONL rows, print progress, advance profiler, and update cursor."""
    available_windows_by_rollout = state.available_windows_by_rollout
    context = state.context
    data_prefetcher = state.data_prefetcher
    dataset = state.dataset
    forward_flops_global = state.forward_flops_global
    local_batch_size = state.local_batch_size
    metrics = state.metrics
    metrics_path = state.metrics_path
    microbatch_plan = state.microbatch_plan
    one_lead_training_flops = state.one_lead_training_flops
    operator_mode = state.operator_mode
    operator_replacement = state.operator_replacement
    planned_optimizer_updates = state.planned_optimizer_updates
    profiler = state.profiler
    rank_dir = state.rank_dir
    recompute_counter = state.recompute_counter
    run_dir = state.run_dir
    schedule_phase_updates = state.schedule_phase_updates
    target_optimizer_updates = state.target_optimizer_updates
    active_rollout_steps = step_ctx.active_rollout_steps
    batch_index = step_ctx.batch_index
    end_to_end_seconds = step_ctx.end_to_end_seconds
    epoch = step_ctx.epoch
    global_data_load_seconds = step_ctx.global_data_load_seconds
    global_loss_numerator = step_ctx.global_loss_numerator
    global_step = step_ctx.global_step
    global_valid = step_ctx.global_valid
    grad_norm_before_clip = step_ctx.grad_norm_before_clip
    grad_ok = step_ctx.grad_ok
    lead_loss_numerator = step_ctx.lead_loss_numerator
    local_batch_prepare_seconds = step_ctx.local_batch_prepare_seconds
    local_data_load_seconds = step_ctx.local_data_load_seconds
    local_data_other_seconds = step_ctx.local_data_other_seconds
    local_end_to_end_seconds = step_ctx.local_end_to_end_seconds
    local_input_stage_seconds = step_ctx.local_input_stage_seconds
    local_prefetch_overlap_seconds = step_ctx.local_prefetch_overlap_seconds
    local_prefetch_request_seconds = step_ctx.local_prefetch_request_seconds
    local_prefetch_wait_seconds = step_ctx.local_prefetch_wait_seconds
    local_prefetch_worker_prepare_seconds = step_ctx.local_prefetch_worker_prepare_seconds
    local_prefetch_worker_sample_seconds = step_ctx.local_prefetch_worker_sample_seconds
    local_prefetch_worker_seconds = step_ctx.local_prefetch_worker_seconds
    local_sample_seconds = step_ctx.local_sample_seconds
    local_step_seconds = step_ctx.local_step_seconds
    plan = step_ctx.plan
    provenance_chunks = step_ctx.provenance_chunks
    schedule_value = step_ctx.schedule_value
    step_seconds = step_ctx.step_seconds
    synchronized_gradient_count = step_ctx.synchronized_gradient_count
    variable_loss_numerator = step_ctx.variable_loss_numerator
    variable_names = step_ctx.variable_names
    runner.append_jsonl(
        rank_dir / "timing.jsonl",
        {
            "step": global_step,
            "rank": context.rank,
            "rollout_steps": active_rollout_steps,
            "sample_seconds": local_sample_seconds,
            "batch_prepare_seconds": (local_batch_prepare_seconds),
            "data_other_seconds": local_data_other_seconds,
            "prefetch_enabled": (data_prefetcher is not None),
            "prefetch_depth": args.data_prefetch_depth,
            "prefetch_wait_seconds": (local_prefetch_wait_seconds),
            "prefetch_request_seconds": (local_prefetch_request_seconds),
            "prefetch_worker_seconds": (local_prefetch_worker_seconds),
            "prefetch_worker_sample_seconds": (local_prefetch_worker_sample_seconds),
            "prefetch_worker_prepare_seconds": (local_prefetch_worker_prepare_seconds),
            "prefetch_overlap_seconds": (local_prefetch_overlap_seconds),
            "input_stage_seconds": (local_input_stage_seconds),
            "data_total_seconds": local_data_load_seconds,
            "non_data_system_seconds": local_step_seconds,
            "end_to_end_step_seconds": (local_end_to_end_seconds),
            "timing_definition": ("local_rank_wall_clock_with_device_fences"),
        },
    )
    local_peak_memory = runner.memory_by_device(context.device_indices)
    peak_allocated_gib = context.global_max_seconds(
        max(float(value["allocated_gib"]) for value in local_peak_memory.values())
    )
    peak_reserved_gib = context.global_max_seconds(
        max(float(value["reserved_gib"]) for value in local_peak_memory.values())
    )
    global_loss = global_loss_numerator / global_valid
    lead_losses = (lead_loss_numerator / global_valid).tolist()
    variable_values = (variable_loss_numerator / global_valid).tolist()
    variable_matrix = np.asarray(
        variable_values,
        dtype=np.float64,
    ).reshape(active_rollout_steps, len(variable_names))
    recompute_flops = int(context.global_sum(float(recompute_counter.recompute_flops)))
    origins = runner.merge_microbatch_provenance(provenance_chunks)
    active_training_flops = (
        active_rollout_steps * one_lead_training_flops * microbatch_plan.accumulation_steps
    )
    useful_training_flops = active_training_flops * global_valid / args.global_batch_size
    if context.is_primary:
        metric = {
            "step": global_step,
            "optimizer_step": global_step,
            "progress_unit": "optimizer_update",
            "data_cycle": epoch,
            "epoch": epoch,
            "epoch_batch_index": batch_index,
            "epoch_plan_digest": plan.digest,
            "training_sampling": (
                "trajectory_with_replacement_per_optimizer_update"
                if target_optimizer_updates is not None
                else "deterministic_without_replacement_epoch"
            ),
            "loss": global_loss,
            "lead_losses": lead_losses,
            "per_variable_lead_losses": {
                name: variable_matrix[:, index].tolist()
                for index, name in enumerate(variable_names)
            },
            "learning_rate": (schedule_value.learning_rate),
            "schedule_phase": schedule_value.phase_name,
            "schedule_phase_index": (schedule_value.phase_index + 1),
            "schedule_phase_count": len(schedule_phase_updates),
            "schedule_phase_update": (schedule_value.phase_update_index + 1),
            "schedule_phase_updates_total": (schedule_phase_updates[schedule_value.phase_index]),
            "planned_optimizer_updates": (planned_optimizer_updates),
            "grad_ok": grad_ok,
            "gradient_check": "clip_global_norm",
            "grad_norm_before_clip": (grad_norm_before_clip),
            "synchronized_gradient_count": (synchronized_gradient_count),
            "gradient_sync_mode": (
                "ddp"
                if args.gradient_sync == "ddp"
                else ("manual_deterministic_all_parameter_replica_average")
            ),
            "operator_mode": operator_mode,
            "flagos_replacement": (operator_replacement),
            "step_seconds": step_seconds,
            "data_load_seconds": global_data_load_seconds,
            "end_to_end_step_seconds": end_to_end_seconds,
            "rank0_data_breakdown": {
                "sample_seconds": local_sample_seconds,
                "batch_prepare_seconds": (local_batch_prepare_seconds),
                "data_other_seconds": (local_data_other_seconds),
                "prefetch_enabled": (data_prefetcher is not None),
                "prefetch_depth": args.data_prefetch_depth,
                "prefetch_wait_seconds": (local_prefetch_wait_seconds),
                "prefetch_request_seconds": (local_prefetch_request_seconds),
                "prefetch_worker_seconds": (local_prefetch_worker_seconds),
                "prefetch_worker_sample_seconds": (local_prefetch_worker_sample_seconds),
                "prefetch_worker_prepare_seconds": (local_prefetch_worker_prepare_seconds),
                "prefetch_overlap_seconds": (local_prefetch_overlap_seconds),
                "input_stage_seconds": (local_input_stage_seconds),
                "rank": context.rank,
            },
            "step_seconds_definition": (
                "maximum_across_ranks_of_local_e2e_minus_"
                "local_data; includes forward_backward_"
                "gradient_sync_optimizer_and_device_fences"
            ),
            "data_load_seconds_definition": (
                (
                    "maximum_across_ranks_of_foreground_"
                    "prefetch_wait_and_input_device_staging_"
                    "wall_time; request_planning_and_"
                    "worker_sample_prepare_is_reported_"
                    "separately"
                )
                if data_prefetcher is not None
                else (
                    "maximum_across_ranks_of_sample_batch_"
                    "prepare_and_local_bookkeeping_wall_time; "
                    "not_pure_storage_io"
                )
            ),
            "samples_per_second": (global_valid / end_to_end_seconds),
            "updates_per_second": (1.0 / end_to_end_seconds),
            "peak_allocated_gib_per_device": (peak_allocated_gib),
            "peak_reserved_gib_per_device": (peak_reserved_gib),
            "peak_memory_gib_by_local_device": (local_peak_memory),
            "training_flops": useful_training_flops,
            "model_forward_flops_global": (
                forward_flops_global * active_rollout_steps * microbatch_plan.accumulation_steps
            ),
            "recompute_flops": recompute_flops,
            "inference_only": False,
            "global_batch_size": args.global_batch_size,
            "global_micro_batch_size": (microbatch_plan.micro_batch_size),
            "local_micro_batch_size": local_batch_size,
            "gradient_accumulation_steps": (microbatch_plan.accumulation_steps),
            "valid_sample_count": global_valid,
            "padded_sample_count": (args.global_batch_size - global_valid),
            "data_parallel_replicas": (context.dp_replicas),
            "mp_devices_per_replica": (context.mp_devices_per_replica),
            "rollout_steps": active_rollout_steps,
            "eligible_window_count": (available_windows_by_rollout[active_rollout_steps]),
            "dataset_rollout_steps": args.rollout_steps,
            "materialized_source_time_steps": (active_rollout_steps + 2),
            "target_materialization": ("two_inputs_plus_active_target_lead_times_before_load"),
            "official_data_utils_reference": (dataset.official_data_utils_reference),
            "origins_by_rank": origins,
        }
        # System MFU/HFU and achieved TFLOP/s are available
        # immediately. Kernel-busy MFU is added after the
        # bounded profiler trace has been finalized.
        runner.enrich_step_metrics(
            [metric],
            profiled_steps={},
            device_count=(context.participating_device_count),
            peak_tflops_per_device=(args.peak_tflops_per_device),
        )
        runner.validate_metric(metric)
        metric["mfu_self_check"] = True
        metrics.append(metric)
        runner.append_jsonl(metrics_path, metric)
        print(state.progress.row(metric), flush=True)
    profiler.step()
    profile_capture_complete = profiler.stop_if_trace_ready()
    cursor = runner.TrainingCursor(
        epoch=epoch,
        next_batch_index=batch_index + 1,
        global_optimizer_step=global_step,
        epoch_plan_digest=plan.digest,
    )
    if context.is_primary:
        runner._write_heartbeat(
            run_dir,
            state="RUNNING",
            global_optimizer_step=global_step,
            epoch=epoch,
            next_batch_index=batch_index + 1,
        )
    step_ctx.profile_capture_complete = profile_capture_complete
    state.cursor = cursor


def _finalize_update_boundary(runner: Any, args: Any, state: Any, step_ctx: Any) -> bool:
    """Save periodic/stop checkpoints, postprocess profile captures, and signal loop exit."""
    checkpoint_record = state.checkpoint_record
    context = state.context
    cursor = state.cursor
    initial_lineage = state.initial_lineage
    metrics = state.metrics
    metrics_path = state.metrics_path
    model = state.model
    optimizer = state.optimizer
    profiler = state.profiler
    profiler_run_dir = state.profiler_run_dir
    resume_contract = state.resume_contract
    run_dir = state.run_dir
    schedule = state.schedule
    target_optimizer_updates = state.target_optimizer_updates
    training_epoch_limit = state.training_epoch_limit
    batch_index = step_ctx.batch_index
    epoch = step_ctx.epoch
    global_step = step_ctx.global_step
    plan = step_ctx.plan
    profile_capture_complete = step_ctx.profile_capture_complete
    schedule_value = step_ctx.schedule_value
    final_by_update_recipe = (
        target_optimizer_updates is not None and global_step == target_optimizer_updates
    )
    final_by_epoch = (
        target_optimizer_updates is None
        and epoch == training_epoch_limit - 1
        and batch_index == plan.optimizer_steps - 1
    )
    final = final_by_update_recipe or final_by_epoch
    diagnostic = getattr(args, "diagnostic_mode", None)
    should_stop = (
        args.stop_after_global_step > 0 and global_step >= args.stop_after_global_step and not final
    )
    should_checkpoint = (
        final
        or should_stop
        or profile_capture_complete
        or global_step % args.checkpoint_every_steps == 0
    )
    if should_checkpoint and not diagnostic:
        checkpoint_record = runner.save_validated_training_checkpoint(
            args=args,
            context=context,
            model=model,
            optimizer=optimizer,
            schedule=schedule,
            applied_schedule_value=schedule_value,
            cursor=cursor,
            epoch_plan=plan,
            run_dir=run_dir,
            resume_contract=resume_contract,
            initial_lineage=initial_lineage,
            final=final,
        )
    if profile_capture_complete:
        profile_postprocess_mode = (
            "torch_npu_msprof_sqlite"
            if context.accelerator_type == "npu"
            else "torch_profiler_trace_json"
        )
        profile_postprocess_source = (
            "torch_npu raw capture -> msprof SQLite"
            if context.accelerator_type == "npu"
            else (f"torch.profiler {context.accelerator_type} trace JSON")
        )
        runner._rank_zero_progress(
            "official_graphcast_profile",
            rank=context.rank,
            update=global_step,
            status="postprocess_start",
            mode=profile_postprocess_mode,
        )
        if context.is_primary:
            runner._write_heartbeat(
                run_dir,
                state="PROFILE_POSTPROCESSING",
                global_optimizer_step=global_step,
                epoch=epoch,
                next_batch_index=batch_index + 1,
            )
        profiler.postprocess_ready_profiles(
            expected_devices=tuple(str(index) for index in context.device_indices)
        )
        boundary_profiles_by_rank = context.gather_objects(
            profiler.profiled_steps(
                expected_devices=tuple(str(index) for index in context.device_indices)
            )
        )
        if context.is_primary:
            boundary_profiles = runner.merge_profiled_steps(
                boundary_profiles_by_rank,
                expected_devices=tuple(
                    str(index) for index in range(context.participating_device_count)
                ),
            )
            boundary_profiles_by_global_step = {
                int(metrics[local_step - 1]["step"]): profile
                for local_step, profile in (boundary_profiles.items())
                if 0 < local_step <= len(metrics)
            }
            runner.enrich_step_metrics(
                metrics,
                profiled_steps=(boundary_profiles_by_global_step),
                device_count=(context.participating_device_count),
                peak_tflops_per_device=(args.peak_tflops_per_device),
            )
            for boundary_metric in metrics:
                runner.validate_metric(boundary_metric)
                boundary_metric["mfu_self_check"] = True
            metrics_path.write_text(
                "".join(json.dumps(row, sort_keys=True) + "\n" for row in metrics),
                encoding="utf-8",
            )
            runner._atomic_json_dump(
                profiler_run_dir / "profile_ready.json",
                {
                    "schema_version": 1,
                    "status": "OK",
                    "global_updates": sorted(boundary_profiles_by_global_step),
                    "local_updates": sorted(boundary_profiles),
                    "device_count": (context.participating_device_count),
                    "source": (profile_postprocess_source),
                    "postprocess_mode": (profile_postprocess_mode),
                },
            )
        context.barrier()
        if context.is_primary:
            runner._write_heartbeat(
                run_dir,
                state="RUNNING",
                global_optimizer_step=global_step,
                epoch=epoch,
                next_batch_index=batch_index + 1,
            )
        runner._rank_zero_progress(
            "official_graphcast_profile",
            rank=context.rank,
            update=global_step,
            status="postprocess_complete",
            mode=profile_postprocess_mode,
        )
    state.checkpoint_record = checkpoint_record
    if should_stop:
        state.stopped = True
        return True
    if final_by_update_recipe:
        state.update_recipe_complete = True
        return True
    return False


def run_epoch_loop(runner: Any, args: Any, state: Any) -> None:
    """Run the official training epoch and optimizer update loop."""
    config = state.config
    context = state.context
    dataset = state.dataset
    microbatch_plan = state.microbatch_plan
    optimizer = state.optimizer
    schedule = state.schedule
    stats = state.stats
    target_optimizer_updates = state.target_optimizer_updates
    training_epoch_limit = state.training_epoch_limit
    data_prefetcher = state.data_prefetcher
    state.upload = None
    try:
        if args.data_prefetch_depth == 1:
            prepare = runner.prepare_autoregressive_batch
            if args.training_variant in ("s5000-matrix90", "bw1101-native-dw"):
                prepare = partial(prepare, stack_on_cpu=True)
            producer = runner.OfficialUpdateCpuProducer(
                dataset=dataset,
                config=config,
                stats=stats,
                per_variable_weights=runner.PER_VARIABLE_WEIGHTS,
                prepare_batch=prepare,
            )
            if args.training_variant == "h100-v2":
                from graphcast_compat.h100_input import PrefetchUpload, pooled_producer

                producer = pooled_producer(producer)
                state.upload = PrefetchUpload()
            state.data_prefetcher = data_prefetcher = runner.DepthOneCpuPrefetcher(
                producer,
                thread_name=(f"graphcast-data-prefetch-rank-{context.rank}"),
            )
        for epoch in range(state.cursor.epoch, training_epoch_limit):
            plan = runner.EpochPlan.create(
                dataset.window_indices,
                epoch=epoch,
                seed=args.seed,
                global_batch_size=args.global_batch_size,
                shuffle=True,
            )
            batch_start = state.cursor.next_batch_index if epoch == state.cursor.epoch else 0
            if epoch == state.cursor.epoch and state.cursor.epoch_plan_digest != plan.digest:
                raise ValueError("active EpochPlan digest disagrees")
            for batch_index in range(
                batch_start,
                plan.optimizer_steps,
            ):
                schedule_value = schedule.value_for_update(state.cursor.global_optimizer_step)
                active_rollout_steps = schedule_value.rollout_steps
                if not 1 <= active_rollout_steps <= args.rollout_steps:
                    raise ValueError("schedule rollout must fit inside the dataset rollout window")
                global_step = state.cursor.global_optimizer_step + 1
                if context.is_primary and active_rollout_steps >= 6:
                    print(
                        f"RUNNING {global_step}/{state.progress.total}  R{active_rollout_steps}",
                        flush=True,
                    )
                runner._set_learning_rate(
                    optimizer,
                    schedule_value.learning_rate,
                )
                if target_optimizer_updates is not None:
                    global_positions = dataset.replacement_indices(
                        update_index=state.cursor.global_optimizer_step,
                        batch_size=args.global_batch_size,
                        seed=args.seed,
                        target_rollout_steps=active_rollout_steps,
                    )
                    global_sample_weights = (1.0,) * args.global_batch_size
                    allow_replacement = True
                else:
                    planned = plan.batches[batch_index]
                    global_positions = planned.window_indices
                    global_sample_weights = planned.sample_weights
                    allow_replacement = False

                current_data_request = runner._official_update_data_request(
                    global_step=global_step,
                    epoch=epoch,
                    batch_index=batch_index,
                    rollout_steps=active_rollout_steps,
                    rank=context.rank,
                    replicas=context.dp_replicas,
                    allow_replacement=allow_replacement,
                    global_positions=global_positions,
                    global_sample_weights=global_sample_weights,
                    microbatch_plan=microbatch_plan,
                )
                if data_prefetcher is not None and not data_prefetcher.has_pending:
                    # Only the first update reaches this path.  Every later
                    # update is submitted before the preceding update's
                    # accelerator work starts.
                    data_prefetcher.submit(
                        current_data_request.key,
                        current_data_request,
                    )

                step_ctx = SimpleNamespace(
                    epoch=epoch,
                    batch_index=batch_index,
                    plan=plan,
                    global_step=global_step,
                    schedule_value=schedule_value,
                    active_rollout_steps=active_rollout_steps,
                    allow_replacement=allow_replacement,
                    global_positions=global_positions,
                    global_sample_weights=global_sample_weights,
                    current_data_request=current_data_request,
                )
                _accumulate_update_microbatches(runner, args, state, step_ctx)
                _step_optimizer_and_time(runner, args, state, step_ctx)
                _record_update_metrics(runner, args, state, step_ctx)
                if _finalize_update_boundary(runner, args, state, step_ctx):
                    break
            if state.stopped or state.update_recipe_complete:
                break
    finally:
        active_exception = sys.exc_info()[0] is not None
        try:
            if state.data_prefetcher is not None:
                state.data_prefetcher.close()
        finally:
            state.profiler.stop(suppress_errors=active_exception)
