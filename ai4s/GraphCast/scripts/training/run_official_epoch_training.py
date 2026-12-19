#!/usr/bin/env python3
# Epoch stages access the imports through runner = sys.modules[__name__].
# ruff: noqa: F401
"""Run complete, exactly resumable GraphCast training on compatible devices.

Training tensors use the colleague-provided PyTorch compatibility layer first.
Window extraction calls the pinned DeepMind ``data_utils`` implementation.
Only multi-shard indexing, PyTorch autograd, DP/MP execution, and observability
remain as FlagOS integration code.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import random
import socket
import sys
import time
import traceback
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"
SCRIPT_ROOT = Path(__file__).resolve().parent
for import_root in (SRC_ROOT, SCRIPT_ROOT):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

# Keep the engine API used by standalone callers and the sparse sampler.
from epoch_arguments import (  # noqa: E402, F401
    CURRICULUM_ROLLOUT_END,
    CURRICULUM_ROLLOUT_START,
    CURRICULUM_STAGE_COUNT,
    DEFAULT_EFFECTIVE_GLOBAL_BATCH_SIZE,
    DEFAULT_FINETUNE_UPDATES,
    DEFAULT_TRAINING_UPDATES,
    DEFAULT_WARMUP_UPDATES,
    OFFICIAL_2_TO_12_RECIPE,
    PLATFORM_LABEL,
    parse_args,
    validate_args,
)
from epoch_reporting import (  # noqa: E402
    _acquire_run_lock,
    _atomic_json_dump,
    _coverage_summary,
    _rank_zero_progress,
    _release_run_lock,
    _replacement_sampling_summary,
    _write_heartbeat,
    _write_state_marker,
)
from official_epoch_training_file_validation import (  # noqa: E402
    load_model_only_checkpoint,
    load_resume_checkpoint,
    load_schedule_manifest,
    read_metric_segments,
    save_validated_training_checkpoint,
    validate_initial_replica_state,
    validated_replicated_model_hashes,
    write_immutable_json,
)
from training_support import (  # noqa: E402
    PER_VARIABLE_WEIGHTS,
    append_jsonl,
    configure_float32_math,
    json_dump,
    memory_by_device,
    profile_config,
    reset_peak_memory,
    synchronize,
    validate_formal_dataset,
    validate_metric,
)

from graphcast_compat.accelerator import (  # noqa: E402
    accelerator_device,
    accelerator_environment,
)
from graphcast_compat.autoregressive_training import (  # noqa: E402
    autoregressive_loss,
    prepare_autoregressive_batch,
    stage_autoregressive_batch,
)
from graphcast_compat.data_prefetch import (  # noqa: E402
    DepthOneCpuPrefetcher,
    OfficialMicrobatchDataRequest,
    OfficialUpdateCpuProducer,
    OfficialUpdateDataKey,
    OfficialUpdateDataRequest,
    PreparedOfficialUpdate,
    training_sample_provenance,
)
from graphcast_compat.distributed_training import (  # noqa: E402
    DistributedContext,
    loss_scale_for_valid_samples,
    merge_profiled_steps,
)
from graphcast_compat.epoch_plan import EpochPlan  # noqa: E402
from graphcast_compat.gradient_accumulation import (  # noqa: E402
    MicrobatchPlan,
)
from graphcast_compat.graph import (  # noqa: E402
    CANONICAL_GRAPH_TOPOLOGY_VERSION,
    validate_canonical_operational_graph_contract,
)
from graphcast_compat.hotspot_profiler import HotspotProfiler  # noqa: E402
from graphcast_compat.normalization import (  # noqa: E402
    load_normalization_stats,
)
from graphcast_compat.official_training_corpus import (  # noqa: E402
    OfficialTrainingCorpus,
)
from graphcast_compat.precision import configure_model_precision  # noqa: E402
from graphcast_compat.profiled_mfu import (  # noqa: E402
    enrich_step_metrics,
)
from graphcast_compat.recompute_flops import RecomputeFlopCounter  # noqa: E402
from graphcast_compat.training_backend import (  # noqa: E402
    enable_network_replacements_from_env,
    replacement_resume_policy,
)
from graphcast_compat.training_model import (  # noqa: E402
    GoogleSmallCompatibleModel,
    GoogleSmallConfig,
)
from graphcast_compat.training_recipe import (  # noqa: E402
    build_graphcast_adamw,
    clip_graphcast_gradients,
    graphcast_optimizer_metadata,
    validate_full_operational_model_config,
)
from graphcast_compat.training_schedule import (  # noqa: E402
    TrainingSchedule,
)
from graphcast_compat.training_state import (  # noqa: E402
    TrainingCursor,
    restore_rng_state,
)


def resolve_training_schedule(
    args: argparse.Namespace,
) -> tuple[TrainingSchedule, str]:
    """Resolve the immutable schedule and its provenance string.

    The built-in recipe keeps a 12-step dataset window throughout the run.
    Warmup and one-step training consume only lead 1 from that window; the
    fine-tuning phase consumes 2, 3, ..., 12 leads in sequence, assigning the
    same number of updates to every horizon. This preserves one
    corpus/checkpoint contract while changing the active backpropagation
    horizon at documented phase boundaries.
    """

    if args.schedule_recipe == "manifest":
        path = Path(args.schedule_manifest).expanduser().resolve()
        return load_schedule_manifest(path), str(path)
    updates_per_rollout = args.finetune_updates // CURRICULUM_STAGE_COUNT
    schedule = TrainingSchedule.from_dict(
        {
            "schema_version": 1,
            "name": OFFICIAL_2_TO_12_RECIPE,
            "phases": [
                {
                    "name": "one_step_warmup",
                    "updates": args.warmup_updates,
                    "learning_rate": {
                        "kind": "linear",
                        "start": 0.0,
                        "end": 1.0e-3,
                    },
                    "rollout": {"kind": "constant", "value": 1},
                },
                {
                    "name": "one_step_half_cosine",
                    "updates": args.training_updates,
                    "learning_rate": {
                        "kind": "half_cosine",
                        "start": 1.0e-3,
                        "end": 0.0,
                    },
                    "rollout": {"kind": "constant", "value": 1},
                },
                {
                    "name": "rollout_curriculum_2_to_12",
                    "updates": args.finetune_updates,
                    "learning_rate": {
                        "kind": "constant",
                        "value": 3.0e-7,
                    },
                    "rollout": {
                        "kind": "increment",
                        "start": CURRICULUM_ROLLOUT_START,
                        "every_updates": updates_per_rollout,
                        "maximum": CURRICULUM_ROLLOUT_END,
                    },
                },
            ],
        }
    )
    if getattr(args, "diagnostic_mode", None):
        from matrix_diagnostics import diagnostic_schedule

        return diagnostic_schedule(schedule, args), f"diagnostic:{args.diagnostic_mode}"
    return schedule, f"builtin:{OFFICIAL_2_TO_12_RECIPE}"


def _environment_contract(context: DistributedContext) -> dict[str, Any]:
    accelerator = accelerator_environment(
        participating_device_count=context.participating_device_count,
        accelerator_type=context.accelerator_type,
    )
    return {
        "schema_version": 1,
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "python": sys.version,
        "torch": torch.__version__,
        "cuda_runtime": getattr(torch.version, "cuda", None),
        "cudnn": (
            torch.backends.cudnn.version()
            if context.accelerator_type == "cuda" and torch.backends.cudnn.is_available()
            else None
        ),
        **accelerator,
        "distributed_backend": context.backend,
        "object_collective_backend": context.object_collective_backend,
    }


# 模型、loss 与张量辅助函数
def _set_learning_rate(
    optimizer: torch.optim.Optimizer,
    learning_rate: float,
) -> None:
    for group in optimizer.param_groups:
        group["lr"] = learning_rate


class EpochAutoregressiveModule(torch.nn.Module):
    """Expose complete loss tensors through one DDP forward."""

    def __init__(
        self,
        model: GoogleSmallCompatibleModel,
        *,
        checkpoint_segments: int,
        checkpoint_single_step: bool,
        retain_last: bool = False,
        checkpoint_implementation: str = "non_reentrant",
        save_rollout_inputs_on_cpu: bool = False,
        loss_grid_chunk_size: int = 0,
        resident_training_inputs: bool = False,
    ):
        super().__init__()
        self.model = model
        self.checkpoint_segments = checkpoint_segments
        self.checkpoint_single_step = checkpoint_single_step
        self.retain_last = retain_last
        self.checkpoint_implementation = checkpoint_implementation
        self.save_rollout_inputs_on_cpu = save_rollout_inputs_on_cpu
        self.loss_grid_chunk_size = loss_grid_chunk_size
        self.resident_training_inputs = resident_training_inputs

    def forward(
        self,
        batch: Any,
        *,
        collect_variable_diagnostics: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.resident_training_inputs:
            device = batch.initial_input_features.device
            # This forward is inside update timing: staging is not hidden in setup.
            if isinstance(self.model, GoogleSmallCompatibleModel):
                self.model.stage_static_graph(device)
            batch = stage_autoregressive_batch(
                batch,
                input_device=device,
                output_device=device,
                dtype=batch.initial_input_features.dtype,
            )
        active_checkpoint_segments = (
            self.checkpoint_segments
            if self.checkpoint_single_step or batch.rollout_steps != 1
            else 0
        )
        result = autoregressive_loss(
            self.model,
            batch,
            checkpoint_segments=active_checkpoint_segments,
            retain_last=self.retain_last,
            checkpoint_implementation=self.checkpoint_implementation,
            save_rollout_inputs_on_cpu=self.save_rollout_inputs_on_cpu,
            loss_grid_chunk_size=self.loss_grid_chunk_size,
            collect_variable_diagnostics=collect_variable_diagnostics,
        )
        # Per-variable diagnostics are available through autoregressive_loss,
        # but are not needed for the optimizer's weighted scalar loss.
        per_variable = (
            torch.stack(tuple(result.per_variable_lead_losses.values()), dim=1)
            if result.per_variable_lead_losses
            else result.lead_losses.new_empty((batch.rollout_steps, 0))
        )
        return result.loss, result.lead_losses, per_variable


def sample_provenance(
    sample: Any,
    *,
    rollout_steps: int | None = None,
) -> dict[str, Any]:
    return training_sample_provenance(
        sample,
        rollout_steps=rollout_steps,
    )


def merge_microbatch_provenance(
    chunks: list[list[dict[str, Any]]],
) -> list[dict[str, Any]]:
    """Merge per-rank provenance from sequential gradient micro-batches."""

    if not chunks:
        raise ValueError("micro-batch provenance must be non-empty")
    rank_count = len(chunks[0])
    if rank_count <= 0 or any(len(chunk) != rank_count for chunk in chunks):
        raise ValueError("micro-batch provenance rank counts differ")
    list_fields = (
        "local_window_indices",
        "global_window_indices",
        "sample_weights",
        "global_sample_weights",
        "reference_datetimes",
        "target_datetimes",
        "target_datetimes_by_sample",
    )
    count_fields = (
        "valid_sample_count",
        "padded_sample_count",
        "global_valid_sample_count",
        "global_padded_sample_count",
    )
    merged = []
    for rank_index in range(rank_count):
        rows = [chunk[rank_index] for chunk in chunks]
        value = dict(rows[0])
        for field in list_fields:
            value[field] = [item for row in rows for item in row[field]]
        for field in count_fields:
            value[field] = sum(int(row[field]) for row in rows)
        merged.append(value)
    return merged


def _weighted_distributed_tensor(
    values: torch.Tensor,
    *,
    local_valid_count: int,
    global_valid_count: int,
    context: DistributedContext,
) -> list[float]:
    return [
        context.global_sum(float(value) * local_valid_count) / global_valid_count
        for value in values.detach().cpu().reshape(-1)
    ]


# 完整验证与样本覆盖率
def _validation_dataset(
    args: argparse.Namespace,
) -> OfficialTrainingCorpus | None:
    if not args.validation_corpus_manifest:
        return None
    dataset = OfficialTrainingCorpus(
        args.validation_corpus_manifest,
        config_path=args.config,
        rollout_steps=args.rollout_steps,
        lat_start=args.lat_start,
        lat_count=args.lat_count,
        lon_start=args.lon_start,
        lon_count=args.lon_count,
    )
    index = dataset.manifest
    if (
        index.dataset_kind != "hres"
        or index.training_stage != "validation"
        or index.data_role != "validation"
    ):
        dataset.close()
        raise ValueError("validation corpus role is invalid")
    return dataset


def evaluate_validation(
    *,
    args: argparse.Namespace,
    context: DistributedContext,
    wrapped_unroll: torch.nn.Module,
    base_model: GoogleSmallCompatibleModel,
    config: GoogleSmallConfig,
    stats: Any,
    input_device: torch.device,
) -> dict[str, Any] | None:
    resolved = _validation_dataset(args)
    if resolved is None:
        return None
    validation = resolved
    validate_formal_dataset(validation, formal=args.formal)
    plan = EpochPlan.create(
        validation.window_indices,
        epoch=0,
        seed=args.seed,
        # Evaluation has no optimizer update and therefore does not need to
        # materialize the training effective global batch. Reuse the bounded
        # global micro-batch so the complete model/grid remains unchanged.
        global_batch_size=args.global_micro_batch_size,
        shuffle=False,
    )
    step_count = (
        plan.optimizer_steps
        if args.validation_mode == "full"
        else min(args.validation_steps, plan.optimizer_steps)
    )
    rows = []
    variable_names: tuple[str, ...] | None = None
    base_model.eval()
    try:
        with torch.no_grad():
            for batch_index in range(step_count):
                planned = plan.batches[batch_index]
                sample = validation.sample_indices(
                    window_indices=planned.window_indices,
                    sample_weights=planned.sample_weights,
                    rank=context.rank,
                    replicas=context.dp_replicas,
                )
                batch = prepare_autoregressive_batch(
                    sample.inputs,
                    sample.targets,
                    sample.forcings,
                    config=config,
                    stats=stats,
                    input_device=input_device,
                    per_variable_weights=PER_VARIABLE_WEIGHTS,
                    sample_weights=sample.sample_weights,
                )
                if variable_names is None:
                    variable_names = tuple(batch.target_channel_slices)
                synchronize(context.device_indices)
                started = time.perf_counter()
                loss, lead_tensor, variable_tensor = wrapped_unroll(
                    batch, collect_variable_diagnostics=True
                )
                synchronize(context.device_indices)
                seconds = context.global_max_seconds(time.perf_counter() - started)
                local_valid = sample.valid_sample_count
                global_valid = sample.global_valid_sample_count
                global_loss = (
                    context.global_sum(float(loss.detach().item()) * local_valid) / global_valid
                )
                lead_losses = _weighted_distributed_tensor(
                    lead_tensor,
                    local_valid_count=local_valid,
                    global_valid_count=global_valid,
                    context=context,
                )
                flattened_variables = _weighted_distributed_tensor(
                    variable_tensor,
                    local_valid_count=local_valid,
                    global_valid_count=global_valid,
                    context=context,
                )
                variable_matrix = np.asarray(
                    flattened_variables,
                    dtype=np.float64,
                ).reshape(args.rollout_steps, -1)
                origins = context.gather_objects(sample_provenance(sample))
                if context.is_primary:
                    rows.append(
                        {
                            "batch_index": batch_index,
                            "loss": global_loss,
                            "lead_losses": lead_losses,
                            "per_variable_lead_losses": {
                                name: variable_matrix[:, index].tolist()
                                for index, name in enumerate(variable_names or ())
                            },
                            "seconds": seconds,
                            "valid_sample_count": global_valid,
                            "padded_sample_count": (sample.global_padded_sample_count),
                            "origins_by_rank": origins,
                        }
                    )
                del batch, loss, lead_tensor, variable_tensor, sample
    finally:
        validation.close()
        base_model.train()
    if not context.is_primary:
        return None
    total_valid = sum(row["valid_sample_count"] for row in rows)
    mean_loss = sum(row["loss"] * row["valid_sample_count"] for row in rows) / total_valid
    valid_indices = [
        index
        for row in rows
        for origin in row["origins_by_rank"]
        for index, weight in zip(
            origin["local_window_indices"],
            origin["sample_weights"],
            strict=True,
        )
        if weight > 0.0
    ]
    result = {
        "dataset": str(validation.path),
        "data_role": "validation",
        "mode": args.validation_mode,
        "batching": "bounded_global_micro_batch_without_gradient",
        "global_batch_size": args.global_micro_batch_size,
        "training_effective_global_batch_size": args.global_batch_size,
        "optimizer_updates": 0,
        "gradient_enabled": False,
        "steps": rows,
        "mean_loss": float(mean_loss),
        "valid_sample_count": total_valid,
        "padded_sample_count": sum(row["padded_sample_count"] for row in rows),
        "unique_window_count": len(set(valid_indices)),
        "duplicate_valid_count": len(valid_indices) - len(set(valid_indices)),
        "coverage": (len(set(valid_indices)) / validation.window_count),
        "validation_self_check": (
            math.isfinite(mean_loss)
            and (
                args.validation_mode != "full"
                or (
                    len(set(valid_indices)) == validation.window_count
                    and len(valid_indices) == validation.window_count
                )
            )
        ),
    }
    if not result["validation_self_check"]:
        raise RuntimeError("validation coverage or finite-loss check failed")
    return result


def _official_update_data_request(
    *,
    global_step: int,
    epoch: int,
    batch_index: int,
    rollout_steps: int,
    rank: int,
    replicas: int,
    allow_replacement: bool,
    global_positions: tuple[int, ...] | list[int],
    global_sample_weights: tuple[float, ...] | list[float],
    microbatch_plan: MicrobatchPlan,
) -> OfficialUpdateDataRequest:
    """Freeze one update's existing sampling plan for the CPU producer."""

    return OfficialUpdateDataRequest(
        key=OfficialUpdateDataKey(
            global_step=global_step,
            epoch=epoch,
            batch_index=batch_index,
            rollout_steps=rollout_steps,
            rank=rank,
            replicas=replicas,
            allow_replacement=allow_replacement,
            microbatches=tuple(
                OfficialMicrobatchDataRequest(
                    index=part.index,
                    window_indices=tuple(global_positions[part.batch_slice]),
                    sample_weights=tuple(global_sample_weights[part.batch_slice]),
                )
                for part in microbatch_plan.parts
            ),
        ),
    )


def _next_official_update_data_request(
    *,
    current_global_step: int,
    current_epoch: int,
    current_batch_index: int,
    current_plan: EpochPlan,
    training_epoch_limit: int,
    planned_optimizer_updates: int,
    target_optimizer_updates: int | None,
    stop_after_global_step: int,
    dataset: OfficialTrainingCorpus,
    schedule: TrainingSchedule,
    seed: int,
    global_batch_size: int,
    microbatch_plan: MicrobatchPlan,
    rank: int,
    replicas: int,
) -> OfficialUpdateDataRequest | None:
    """Derive the next request without advancing the training cursor."""

    if current_global_step >= planned_optimizer_updates:
        return None
    if stop_after_global_step > 0 and current_global_step >= stop_after_global_step:
        return None
    if current_batch_index + 1 < current_plan.optimizer_steps:
        next_epoch = current_epoch
        next_batch_index = current_batch_index + 1
        next_plan = current_plan
    elif current_epoch + 1 < training_epoch_limit:
        next_epoch = current_epoch + 1
        next_batch_index = 0
        next_plan = EpochPlan.create(
            dataset.window_indices,
            epoch=next_epoch,
            seed=seed,
            global_batch_size=global_batch_size,
            shuffle=True,
        )
    else:
        return None

    # ``value_for_update`` and replacement sampling both take a zero-based
    # optimizer-update index.  The current one-based global step is exactly
    # the next update's zero-based index.
    next_schedule_value = schedule.value_for_update(current_global_step)
    next_rollout_steps = next_schedule_value.rollout_steps
    if target_optimizer_updates is not None:
        next_positions = dataset.replacement_indices(
            update_index=current_global_step,
            batch_size=global_batch_size,
            seed=seed,
            target_rollout_steps=next_rollout_steps,
        )
        next_weights = (1.0,) * global_batch_size
        allow_replacement = True
    else:
        planned = next_plan.batches[next_batch_index]
        next_positions = planned.window_indices
        next_weights = planned.sample_weights
        allow_replacement = False
    return _official_update_data_request(
        global_step=current_global_step + 1,
        epoch=next_epoch,
        batch_index=next_batch_index,
        rollout_steps=next_rollout_steps,
        rank=rank,
        replicas=replicas,
        allow_replacement=allow_replacement,
        global_positions=next_positions,
        global_sample_weights=next_weights,
        microbatch_plan=microbatch_plan,
    )


# 分布式真实训练主流程
# 分布式真实训练主流程
def train(argv: list[str] | None = None) -> int:
    from types import SimpleNamespace

    from epoch_finalize import (
        collect_profiles_and_handle_stop,
        evaluate_and_write_final_summary,
    )
    from epoch_loop import run_epoch_loop
    from epoch_setup import (
        initialize_distributed_and_contract,
        initialize_model_and_optimizer,
    )

    args = parse_args(argv)
    run_dir = Path(args.run_dir).expanduser().resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    startup_started = time.perf_counter()
    _rank_zero_progress(
        "official_graphcast_init",
        stage="run_contract",
        status="start",
        run_dir=run_dir,
    )
    state = SimpleNamespace(
        run_dir=run_dir,
        startup_started=startup_started,
        context=None,
        dataset=None,
        run_lock=None,
        data_prefetcher=None,
        update_recipe_complete=False,
    )
    runner = sys.modules[__name__]
    stage = "setup"
    try:
        state.run_lock = _acquire_run_lock(run_dir)
        initialize_distributed_and_contract(runner, args, state)
        initialize_model_and_optimizer(runner, args, state)
        stage = "training"
        if args.diagnostic_mode == "coverage":
            from matrix_diagnostics import coverage_scopes

            with coverage_scopes(torch):
                run_epoch_loop(runner, args, state)
        else:
            run_epoch_loop(runner, args, state)
        stage = "finalize"
        if collect_profiles_and_handle_stop(runner, args, state):
            return 0
        evaluate_and_write_final_summary(runner, args, state)
        state.context.barrier()
        return 0
    except Exception as error:
        failure_rank = int(os.environ.get("RANK", "0"))
        failure_payload = {
            "rank": failure_rank,
            "error_type": type(error).__name__,
            "error": str(error),
            "traceback": traceback.format_exc(),
        }
        _atomic_json_dump(
            run_dir / f"failure_rank_{failure_rank:05d}.json",
            failure_payload,
        )
        print(failure_payload["traceback"], file=sys.stderr, flush=True)
        completed = state.cursor.global_optimizer_step if hasattr(state, "cursor") else 0
        print(
            f"FAILED  stage={stage}  rank={failure_rank}  completed={completed}  "
            f"{type(error).__name__}: {error}",
            file=sys.stderr,
            flush=True,
        )
        _write_state_marker(
            run_dir,
            "FAILED",
            rank=failure_rank,
            error_type=type(error).__name__,
            error=str(error),
        )
        if failure_rank == 0:
            _atomic_json_dump(
                run_dir / "failure.json",
                failure_payload,
            )
            _write_heartbeat(
                run_dir,
                state="FAILED",
                global_optimizer_step=0,
            )
        raise
    finally:
        try:
            if state.dataset is not None:
                state.dataset.close()
            if state.context is not None:
                state.context.close(synchronize=sys.exc_info()[0] is None)
        finally:
            _release_run_lock(state.run_lock)


# 程序入口
def _main() -> int:
    exit_code = int(train())
    bypass_static_destructors = os.environ.get(
        "GRAPHCAST_BYPASS_STATIC_DESTRUCTORS_ON_SUCCESS", ""
    ).strip().lower() in {"1", "true", "yes", "on"}
    if (
        os.environ.get("GRAPHCAST_ACCELERATOR_TYPE", "").lower() == "musa"
        or bypass_static_destructors
    ):
        # torch_musa 2.5 can raise ``std::system_error`` from a C++ static
        # destructor after a successful run has already written its summary
        # and checkpoints.  The explicit opt-in covers NCCL-compatible vendor
        # runtimes with the same post-success teardown defect. Flush Python
        # output, then bypass only that destructor path. Exceptions raised by
        # ``train()`` still follow the normal traceback and non-zero exit path.
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(exit_code)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(_main())
