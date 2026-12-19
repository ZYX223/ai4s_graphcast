"""Stage 4 of the canonical training engine: profiling merge, stop handling, and final report."""

from __future__ import annotations

import json
import math
from typing import Any


def collect_profiles_and_handle_stop(runner: Any, args: Any, state: Any) -> bool:
    """Merge hotspot profiles into step metrics and emit STOPPED summary on controlled stop."""
    checkpoint_record = state.checkpoint_record
    context = state.context
    cursor = state.cursor
    manifest = state.manifest
    metrics = state.metrics
    metrics_path = state.metrics_path
    planned_optimizer_updates = state.planned_optimizer_updates
    profiler = state.profiler
    run_dir = state.run_dir
    schedule = state.schedule
    stopped = state.stopped
    local_profiles = profiler.profiled_steps(
        expected_devices=tuple(str(index) for index in context.device_indices)
    )
    profiles_by_rank = context.gather_objects(local_profiles)
    merged_local_profiles = (
        runner.merge_profiled_steps(
            profiles_by_rank,
            expected_devices=tuple(
                str(index) for index in range(context.participating_device_count)
            ),
        )
        if args.profile_hotspots and context.is_primary
        else {}
    )
    if context.is_primary:
        profiled_by_global_step = {
            int(metrics[local_step - 1]["step"]): profile
            for local_step, profile in merged_local_profiles.items()
            if 0 < local_step <= len(metrics)
        }
        runner.enrich_step_metrics(
            metrics,
            profiled_steps=profiled_by_global_step,
            device_count=context.participating_device_count,
            peak_tflops_per_device=args.peak_tflops_per_device,
        )
        for metric in metrics:
            runner.validate_metric(metric)
            metric["mfu_self_check"] = True
            if metric.get("busy_profiled"):
                mfu_busy_text = "N/A" if metric["mfu_busy"] is None else f"{metric['mfu_busy']:.6f}"
                mfu_sys_text = "N/A" if metric["mfu_sys"] is None else f"{metric['mfu_sys']:.6f}"
                hfu_sys_text = "N/A" if metric["hfu_sys"] is None else f"{metric['hfu_sys']:.6f}"
                mfu_e2e_text = "N/A" if metric["mfu_e2e"] is None else f"{metric['mfu_e2e']:.6f}"
                print(
                    "official_graphcast_profile "
                    f"update={metric['step']}/"
                    f"{planned_optimizer_updates} "
                    f"stage={metric['schedule_phase_index']}/"
                    f"{metric['schedule_phase_count']} "
                    f"phase={metric['schedule_phase']} "
                    f"phase_update="
                    f"{metric['schedule_phase_update']}/"
                    f"{metric['schedule_phase_updates_total']} "
                    f"rollout={metric['rollout_steps']} "
                    f"profile_wall_ms="
                    f"{metric['profile_step_wall_ms']:.3f} "
                    f"device_busy_ms="
                    f"{metric['device_busy_ms']:.3f} "
                    f"total_device_busy_ms="
                    f"{metric['total_device_busy_ms']:.3f} "
                    f"device_sys_ms="
                    f"{metric['device_sys_ms']:.3f} "
                    f"total_device_sys_ms="
                    f"{metric['total_device_sys_ms']:.3f} "
                    f"tflops={metric['achieved_tflops']:.6f} "
                    f"mfu_busy={mfu_busy_text} "
                    f"mfu_sys={mfu_sys_text} "
                    f"hfu_sys={hfu_sys_text} "
                    f"mfu_e2e={mfu_e2e_text}",
                    flush=True,
                )
        metrics_path.write_text(
            "".join(json.dumps(row, sort_keys=True) + "\n" for row in metrics),
            encoding="utf-8",
        )
    context.barrier()

    if stopped:
        diagnostic = getattr(args, "diagnostic_mode", None)
        if checkpoint_record is None and not diagnostic:
            raise RuntimeError("controlled stop has no checkpoint")
        if context.is_primary:
            all_metrics = runner.read_metric_segments(run_dir, first_step=state.metric_offset + 1)
            summary = {
                "status": "STOPPED",
                "reason": "controlled_optimizer_boundary_stop",
                "completed_optimizer_steps": (cursor.global_optimizer_step),
                "cursor": cursor.to_dict(),
                "latest_checkpoint": checkpoint_record,
                "metrics": all_metrics,
                "corpus_index": str(manifest.path),
                "schedule_digest": schedule.digest,
            }
            if diagnostic:
                from matrix_diagnostics import finish

                steps = (
                    profiler.trace_steps if profiler.config.trace_only else profiled_by_global_step
                )
                summary.update(finish(args, all_metrics, steps))
            runner._atomic_json_dump(run_dir / "summary.json", summary)
            status = "DIAGNOSTIC" if diagnostic else "STOPPED"
            print(
                f"{status}  step={cursor.global_optimizer_step}  report={run_dir / 'summary.json'}",
                flush=True,
            )
            runner._write_heartbeat(
                run_dir,
                state="STOPPED",
                global_optimizer_step=cursor.global_optimizer_step,
                epoch=cursor.epoch,
                next_batch_index=cursor.next_batch_index,
            )
            runner._write_state_marker(
                run_dir,
                "STOPPED",
                global_optimizer_step=cursor.global_optimizer_step,
                checkpoint=checkpoint_record,
            )
        context.barrier()
        return True
    return False


def evaluate_and_write_final_summary(runner: Any, args: Any, state: Any) -> None:
    """Run final validation, verify replicated model hashes, and write summary/report/status."""
    available_windows_by_rollout = state.available_windows_by_rollout
    checkpoint_record = state.checkpoint_record
    config = state.config
    context = state.context
    cursor = state.cursor
    dataset = state.dataset
    first_schedule_value = state.first_schedule_value
    initial_lineage = state.initial_lineage
    initial_plan = state.initial_plan
    input_device = state.input_device
    local_batch_size = state.local_batch_size
    manifest = state.manifest
    math_mode = state.math_mode
    microbatch_plan = state.microbatch_plan
    model = state.model
    operator_mode = state.operator_mode
    operator_replacement = state.operator_replacement
    run_dir = state.run_dir
    run_mode = state.run_mode
    schedule = state.schedule
    stats = state.stats
    target_optimizer_updates = state.target_optimizer_updates
    tensor_core_enabled = state.tensor_core_enabled
    training_epoch_limit = state.training_epoch_limit
    wrapped_unroll = state.wrapped_unroll
    validation = runner.evaluate_validation(
        args=args,
        context=context,
        wrapped_unroll=wrapped_unroll,
        base_model=model,
        config=config,
        stats=stats,
        input_device=input_device,
    )
    context.barrier()
    (
        final_model_hash,
        final_model_hashes,
    ) = runner.validated_replicated_model_hashes(context, model)
    memory_by_rank = context.gather_objects(runner.memory_by_device(context.device_indices))
    if context.is_primary:
        all_metrics = runner.read_metric_segments(run_dir, first_step=state.metric_offset + 1)
        if target_optimizer_updates is None:
            coverage = runner._coverage_summary(
                all_metrics,
                epochs=training_epoch_limit,
                expected_windows=dataset.window_count,
            )
            coverage_accepted = coverage["all_epochs_complete"]
        else:
            coverage = runner._replacement_sampling_summary(
                all_metrics,
                available_windows_by_rollout=(available_windows_by_rollout),
                global_batch_size=args.global_batch_size,
                target_optimizer_updates=target_optimizer_updates - state.metric_offset,
            )
            coverage_accepted = coverage["sampling_self_check"]
        validation_complete = not args.validation_corpus_manifest or (
            validation is not None and validation.get("validation_self_check") is True
        )
        profile_complete = not args.profile_hotspots or any(
            bool(row.get("busy_profiled")) for row in all_metrics
        )
        expected_steps = (
            target_optimizer_updates
            if target_optimizer_updates is not None
            else sum(
                runner.EpochPlan.create(
                    dataset.window_indices,
                    epoch=epoch,
                    seed=args.seed,
                    global_batch_size=args.global_batch_size,
                    shuffle=True,
                ).optimizer_steps
                for epoch in range(training_epoch_limit)
            )
        )
        accepted = (
            len(all_metrics) == expected_steps - state.metric_offset
            and cursor.global_optimizer_step == expected_steps
            and coverage_accepted
            and all(row["grad_ok"] for row in all_metrics)
            and all(row["mfu_self_check"] for row in all_metrics)
            and all(math.isfinite(float(row["loss"])) for row in all_metrics)
            and profile_complete
            and validation_complete
            and checkpoint_record is not None
            and checkpoint_record.get("final") is True
        )
        averages = {}
        for name in (
            "mfu_busy",
            "mfu_sys",
            "hfu_sys",
            "mfu_e2e",
        ):
            values = [float(row[name]) for row in all_metrics if row.get(name) is not None]
            averages[f"average_{name}"] = sum(values) / len(values) if values else None
        timing_totals = {
            "compute_wall_seconds": sum(float(row["step_seconds"]) for row in all_metrics),
            "data_load_wall_seconds": sum(float(row["data_load_seconds"]) for row in all_metrics),
            "end_to_end_wall_seconds": sum(
                float(row["end_to_end_step_seconds"]) for row in all_metrics
            ),
            "compute_device_seconds": sum(
                float(row["step_seconds"]) * context.participating_device_count
                for row in all_metrics
            ),
            "end_to_end_device_seconds": sum(
                float(row["end_to_end_step_seconds"]) * context.participating_device_count
                for row in all_metrics
            ),
            "profiled_device_busy_seconds": sum(
                float(row["total_device_busy_ms"]) / 1.0e3
                for row in all_metrics
                if row.get("total_device_busy_ms") is not None
            ),
            "profiled_updates": [
                int(row["step"]) for row in all_metrics if row.get("busy_profiled")
            ],
        }
        summary = {
            "status": "OK" if accepted else "FAIL",
            "run_mode": run_mode,
            "run_dir": str(run_dir),
            "training_stage": args.training_stage,
            "dataset_kind": args.dataset_kind,
            "corpus_index": str(manifest.path),
            "training_window_count": dataset.window_count,
            "training_window_count_by_rollout": {
                str(key): value for key, value in (available_windows_by_rollout.items())
            },
            "progress_unit": (
                "optimizer_update" if target_optimizer_updates is not None else "epoch"
            ),
            "training_sampling": (
                "trajectory_with_replacement_per_optimizer_update"
                if target_optimizer_updates is not None
                else "deterministic_without_replacement_epoch"
            ),
            "internal_data_cycle_limit": training_epoch_limit,
            "epochs": (None if target_optimizer_updates is not None else training_epoch_limit),
            "requested_epochs": (None if target_optimizer_updates is not None else args.epochs),
            "optimizer_steps_per_epoch": (
                None if target_optimizer_updates is not None else initial_plan.optimizer_steps
            ),
            "target_optimizer_updates": target_optimizer_updates,
            "completed_optimizer_steps": (cursor.global_optimizer_step),
            "global_batch_size": args.global_batch_size,
            "global_micro_batch_size": (microbatch_plan.micro_batch_size),
            "local_micro_batch_size": local_batch_size,
            "gradient_accumulation_steps": (microbatch_plan.accumulation_steps),
            "data_parallel_replicas": context.dp_replicas,
            "mp_devices_per_replica": (context.mp_devices_per_replica),
            "gradient_sync": args.gradient_sync,
            "operator_replacement": operator_replacement,
            "participating_device_count": (context.participating_device_count),
            "rollout_steps": args.rollout_steps,
            "rollout_steps_semantics": (
                "maximum_dataset_horizon; active horizon is recorded per metric"
            ),
            "rollout_checkpoint_segments": (args.rollout_checkpoint_segments),
            "rollout_checkpoint_implementation": (args.rollout_checkpoint_implementation),
            "single_step_rollout_checkpoint": (args.single_step_rollout_checkpoint),
            "precision": "fp32",
            "tensor_core_enabled": tensor_core_enabled,
            "tensor_core_math_mode": math_mode,
            "peak_tflops_per_device": args.peak_tflops_per_device,
            "peak_tflops_source": args.peak_tflops_source,
            "optimizer": runner.graphcast_optimizer_metadata(lr=first_schedule_value.learning_rate),
            "schedule": schedule.to_dict(),
            "schedule_digest": schedule.digest,
            "source_priority": [
                "operator_handoff_graphcast_compat",
                "pinned_deepmind_weathernext",
                "flagos_torch_distributed_glue",
            ],
            "data_pipeline": {
                "split_cache": dataset.split_cache_status,
                "data_prefetch": {
                    "depth": args.data_prefetch_depth,
                    "producer_count": (1 if args.data_prefetch_depth == 1 else 0),
                    "worker_device": "cpu",
                    "accelerator_transfer_thread": "training_main",
                },
                "timing_files": [
                    str(run_dir / f"rank_{rank}/timing.jsonl") for rank in range(context.world_size)
                ],
            },
            "coverage": coverage,
            "metrics": all_metrics,
            "metrics_segments": [
                str(path) for path in sorted((run_dir / "metrics").glob("segment_*.jsonl"))
            ],
            "timing_totals": timing_totals,
            "mfu_self_check": all(row["mfu_self_check"] for row in all_metrics),
            **averages,
            "average_mfu": averages["average_mfu_sys"],
            "average_mfu_model_sys": (averages["average_mfu_sys"]),
            "validation": validation,
            "validation_complete": validation_complete,
            "profile_complete": profile_complete,
            "saved_checkpoint": checkpoint_record["path"],
            "checkpoint_sha256": checkpoint_record["sha256"],
            "initial_lineage": initial_lineage,
            "model_state_sha256": final_model_hash,
            "model_state_sha256_by_rank": final_model_hashes,
            "accelerator_memory_by_rank": memory_by_rank,
        }
        if args.resume_training_checkpoint:
            summary.update(formal_mfu_eligible=False, metrics_first_step=state.metric_offset + 1)
        runner._atomic_json_dump(run_dir / "summary.json", summary)
        runner._atomic_json_dump(run_dir / "validation.json", validation)
        if validation is not None:
            runner._atomic_json_dump(
                run_dir / "validation" / f"epoch_{cursor.epoch:04d}.json",
                validation,
            )
            runner._atomic_json_dump(
                run_dir / "checkpoints/best.json",
                {
                    "checkpoint": checkpoint_record["path"],
                    "checkpoint_sha256": checkpoint_record["sha256"],
                    "metric": "full_validation_mean_loss",
                    "value": validation["mean_loss"],
                },
            )
        report = [
            f"# {runner.PLATFORM_LABEL} GraphCast Training",
            "",
            f"- status: `{summary['status']}`",
            f"- stage: `{args.training_stage}`",
            f"- math mode: `{math_mode}`",
            f"- operator mode: `{operator_mode}`",
            (f"- progress unit: `{summary['progress_unit']}`"),
            f"- internal data cycles touched: `{cursor.epoch + 1}`",
            f"- optimizer steps: `{cursor.global_optimizer_step}`",
            f"- schedule recipe: `{args.schedule_recipe}`",
            f"- unique windows: `{dataset.window_count}`",
            (f"- coverage accepted: `{coverage_accepted}`"),
            f"- checkpoint: `{checkpoint_record['path']}`",
            f"- checkpoint sha256: `{checkpoint_record['sha256']}`",
            "",
        ]
        (run_dir / "report.md").write_text(
            "\n".join(report),
            encoding="utf-8",
        )
        runner._write_state_marker(
            run_dir,
            "COMPLETED" if accepted else "FAILED",
            global_optimizer_step=cursor.global_optimizer_step,
            checkpoint=checkpoint_record,
        )
        runner._write_heartbeat(
            run_dir,
            state="COMPLETED" if accepted else "FAILED",
            global_optimizer_step=cursor.global_optimizer_step,
            epoch=cursor.epoch,
            next_batch_index=cursor.next_batch_index,
        )
        if not accepted:
            raise RuntimeError("training completion invariants failed")
        print(state.progress.summary(all_metrics), flush=True)
        print(f"REPORT  {run_dir / 'summary.json'}", flush=True)
