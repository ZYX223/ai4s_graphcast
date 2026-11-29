"""Full-model short training, one precision and rollout horizon per process.

Each process resumes its own trajectory. Recompilation and cache lifetime cannot
make later horizons retain earlier executables. rocBLAS SGEMM/GEMM_EX precision
is selected at runtime; JAX differentiates the original floating-point model.
"""

import argparse
import dataclasses
import gc
import hashlib
import importlib.metadata as md
import json
import pickle
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from graphcast import checkpoint

from graphcast_bench.data.transfer import to_device
from graphcast_bench.model import remat as remat_policy
from graphcast_bench.model.loss import make_loss
from graphcast_bench.platforms.runtime import Precision, Runtime
from graphcast_bench.training import recipe
from graphcast_bench.training.checkpoint import (
    snapshot_state,
    tree_digest,
    verify_reload,
)
from graphcast_bench.training.checkpointing import CheckpointWriter
from graphcast_bench.training.resume import validate_resume
from graphcast_bench.training.curriculum import select_updates
from graphcast_bench.training.diagnostics import comparison, flatten, tree_numpy
from graphcast_bench.training.microbatches import two_microbatch_grads
from graphcast_bench.training.warmup import run_warmup
from graphcast_bench.training.profiling import (
    capture_stage,
    update_interval,
    finish_stage,
)
from graphcast_bench.progress import emit
from graphcast_bench.training.telemetry import TrainingMonitor
from graphcast_bench.delivery.options import TRAINING_DEFAULTS, positive_integer
from graphcast_bench.platforms.context import context_arguments

FROZEN_TRAIN_SHA256 = "77df16253040abf114c6ca24cd024d907e5489de29a8a7800671a0c5b09e1969"


def save_report(output, name, obj):
    p = output / name
    q = p.with_suffix(p.suffix + ".tmp")
    q.write_text(json.dumps(obj, indent=2) + "\n")
    q.replace(p)


def record_update_diagnostics(row, params, grads, previous_flat, args, context):
    """Inspect completed gradients/state without advancing the optimizer."""
    update_number, learning_rate = row["update"], row["lr"]
    output = context.output
    grad_host = tree_numpy(grads)
    flat = flatten(grad_host)
    assert np.isfinite(flat).all() and np.isfinite(row["loss"])
    row["gradient_norm"] = float(
        np.sqrt(
            sum(
                float(np.square(x.astype(np.float64)).sum())
                for x in jax.tree.leaves(grad_host)
            )
        )
    )
    assert row["gradient_norm"] > 0
    row["gradient_groups"] = {
        k: float(
            np.sqrt(
                sum(
                    float(np.square(v.astype(np.float64)).sum()) for v in group.values()
                )
            )
        )
        for k, group in grad_host.items()
    }
    current_flat = flatten(tree_numpy(params))
    assert np.isfinite(current_flat).all()
    row["parameter_update"] = comparison(current_flat, previous_flat)
    if learning_rate == 0:
        assert row["parameter_update"]["max_abs"] == 0
    else:
        assert row["parameter_update"]["max_abs"] > 0
    row["gradient_sha256"] = hashlib.sha256(flat.tobytes()).hexdigest()
    if args.mode == "fp32":
        np.save(output / ("gradient-%02d.npy" % update_number), flat, allow_pickle=False)
    else:
        ref = (
            Path(context.debug["fp32_reference"] or (output / "no-fp32-reference"))
            / ("fp32-r%02d" % args.rollout)
            / ("gradient-%02d.npy" % update_number)
        )
        if ref.exists():
            row["gradient_vs_fp32"] = comparison(flat, np.load(ref, mmap_mode="r"))
    return current_flat


def run_update(
    update_spec,
    params,
    optimizer_state,
    previous_flat,
    *,
    args,
    context,
    get_batch,
    precision,
    loss_and_grad,
    average_gradients,
    apply_optimizer,
    device,
    report,
    save,
    monitor,
):
    """Stage two microbatches and apply one optimizer update.

    Both gradient evaluations use the same incoming parameters. Average their
    gradients, advance parameters/state once, and record diagnostics afterward.
    Return the new parameters, optimizer state and host snapshot for the next
    update's parameter-change check. Keep buffer releases at their current sites.
    """
    row = dict(update_spec)
    update_number = row["update"]
    learning_rate = row["lr"]
    row["device_before_sample"] = monitor.sample()["device_sample"]
    input_start = time.perf_counter()
    emit(
        "Training",
        "update={} | horizon={} | prepare two microbatches".format(update_number, args.rollout),
    )
    host_batches = [get_batch(s) for s in row["starts"]]
    row["batch_sha256"] = [tree_digest(b) for b in host_batches]
    device_batches = [to_device(host_batches[0])]
    jax.block_until_ready(device_batches)
    row["input_preparation_and_h2d_seconds"] = time.perf_counter() - input_start
    emit(
        "Training",
        "update={} | executing | input_staging_s={:.3f}".format(
            update_number, row["input_preparation_and_h2d_seconds"]
        ),
    )
    gemm_before = precision.counts()
    precision.select(args.mode, "update-%02d" % update_number)
    with update_interval(update_number, jax.profiler) as interval:
        update_start = time.perf_counter()
        loss0, grads0, loss1, grads1, stream_audit = two_microbatch_grads(
            params,
            device_batches,
            host_batches[1],
            loss_and_grad,
            to_device,
            jax.block_until_ready,
            lambda phase: precision.select(args.mode, phase),
            device.memory_stats,
        )
        del host_batches
        optimizer_start = time.perf_counter()
        precision.select(args.mode, "accumulation-optimizer")
        grads = average_gradients(grads0, grads1)
        params, optimizer_state = apply_optimizer(
            params, optimizer_state, grads, jnp.float32(learning_rate)
        )
        jax.block_until_ready((params, optimizer_state, grads, loss0, loss1))
        update_seconds = time.perf_counter() - update_start
    row.update(
        forward_backward_microbatch_seconds=stream_audit[
            "forward_backward_microbatch_seconds"
        ],
        accumulation_optimizer_seconds=time.perf_counter() - optimizer_start,
        loss=(float(loss0) + float(loss1)) * 0.5,
        micro_losses=[float(loss0), float(loss1)],
        synchronized_update_seconds=update_seconds,
        trace_begin_ns=interval["trace_begin_ns"],
        trace_end_ns=interval["trace_end_ns"],
        gemm=precision.delta(gemm_before),
        jax_memory=device.memory_stats(),
    )
    row["streamed_input_audit"] = stream_audit
    row["second_microbatch_h2d_seconds"] = stream_audit["second_microbatch_h2d_seconds"]
    row["compute_phase_sync_seconds"] = (
        sum(row["forward_backward_microbatch_seconds"])
        + row["accumulation_optimizer_seconds"]
    )
    if args.mode == "rne_xf32":
        assert (
            row["gemm"]["calls"] > 0 and row["gemm"]["rounded"] == row["gemm"]["calls"]
        ), row["gemm"]
    previous_flat = record_update_diagnostics(
        row, params, grads, previous_flat, args, context
    )
    row["device_after_sample"] = monitor.sample()["device_sample"]
    report["rows"].append(row)
    save("report.json", report)
    emit(
        "Training",
        "update={} | horizon={} | loss={:.8g} | gradient_norm={:.6g} | synchronized_s={:.3f}".format(
            update_number, args.rollout, row["loss"], row["gradient_norm"], update_seconds
        ),
    )
    del device_batches, loss0, loss1, grads0, grads1, grads
    gc.collect()
    return params, optimizer_state, previous_flat


def parse_arguments(argv):
    """Validate stage controls before importing data or allocating model state."""
    p = argparse.ArgumentParser()
    p.add_argument("--mode", required=True)
    p.add_argument("--rollout", type=int, required=True)
    p.add_argument("--resume", default="")
    p.add_argument("--limit", type=int, default=38)
    p.add_argument(
        "--warmup-iters", type=int, default=TRAINING_DEFAULTS["warmup_iters"]
    )
    p.add_argument("--save-every", type=int, default=None)
    p.add_argument("--tiny", action="store_true")
    p.add_argument("--preflight", action="store_true")
    args = p.parse_args(argv)
    positive_integer("warmup_iters", args.warmup_iters)
    if args.save_every is not None:
        positive_integer("save_every", args.save_every)
    return args


def _initial_report(
    *,
    args,
    context,
    device,
    bus,
    model_config,
    weights,
    source,
    initial_params_digest,
    initial_opt_digest,
    initial_batch_digest,
    candidate=None,
):
    """Describe the initial state; do not compile or advance training.

    Keep report provenance tied to this runner, including its source hash.
    The installed candidate supplies precision metadata before the first save.
    Without a candidate, retain the standalone runner's original metadata.
    """
    report = dict(
        schema="graphcast.training38.v1",
        status="compiling",
        mode=args.mode,
        rollout=args.rollout,
        warmup_iters=args.warmup_iters,
        tiny=args.tiny,
        preflight=args.preflight,
        device=dict(
            index=context.device["index"],
            pci=bus.value.decode(),
            driver_name=device.device_kind,
            user_name="H100" if args.mode == "tf32" else "BW1100",
        ),
        model=dataclasses.asdict(model_config),
        task=dataclasses.asdict(weights.task_config),
        versions={n: md.version(n) for n in ["jax", "jaxlib", "dm-haiku", "optax"]},
        data_sha256=source["sha256"],
        scope="Short mechanics/numerics test on a small real HRES example; not convergence or weather-skill validation",
        precision=(
            "FP32 arrays/states; H100 TF32 without explicit RNE"
            if args.mode == "tf32"
            else "FP32 arrays/states; rocBLAS SGEMM/GEMM_EX both operands RNE + XF32 for forward/backward/recomputation; no producer fusion"
        ),
        initial_params_sha256=initial_params_digest,
        initial_optimizer_sha256=initial_opt_digest,
        initial_batch_sha256=initial_batch_digest,
        seed=27,
        baseline_modified=False,
        source_revision="08cf73625c9d12bd9aaa038868bcb2fe488f2a22",
        remat_policy_file=remat_policy.__file__,
        remat_policy_sha256=hashlib.sha256(
            Path(remat_policy.__file__).read_bytes()
        ).hexdigest(),
        optimizer=dict(
            name="AdamW",
            betas=[0.9, 0.95],
            eps=1e-8,
            matrix_decay=0.1,
            clip_global_norm=32,
            accumulation=2,
        ),
        rows=[],
    )
    report["input_staging"] = dict(
        mode="sequential_microbatches",
        frozen_trainer_sha256=FROZEN_TRAIN_SHA256,
        candidate_trainer_sha256=hashlib.sha256(
            Path(__file__).read_bytes()
        ).hexdigest(),
        synchronized_update_scope="Includes second microbatch H2D and input release/diagnostics; compare compute_phase_sync_seconds separately",
        input_preparation_scope="Host preparation for both fixed batches plus first H2D only",
        mfu_scope="All formal-update GPU compute kernels interval union; H2D copies excluded; useful FLOPs unchanged",
    )
    report["training_capture_format"] = (
        "xspace" if context.debug["trace"] else "disabled"
    )
    if candidate is not None:
        # Keep the old description for existing readers, while every saved report
        # identifies the installed path (including reports from interrupted runs).
        report["precision_legacy"] = report["precision"]
        report["precision"] = candidate["precision"]
        report["rne_lowering_candidate"] = candidate
    return report


def _restore_training_state(path, *, mode, data_sha256, plan, tiny):
    """Validate a checkpoint and return its saved host state to main.

    Check committed evidence before unpickling, then verify state digests and
    configuration. Main retains this dictionary while unpacking params,
    opt_state and updates, preserving ownership of the restored host arrays.
    """
    predecessor = validate_resume(path)
    with open(path, "rb") as f:
        saved = pickle.load(f)
    assert saved["updates"] == predecessor["rows"][-1]["update"]
    assert (
        tree_digest(saved["params"])
        == predecessor["checkpoint_reload"]["params_sha256"]
    )
    assert (
        tree_digest(saved["opt_state"])
        == predecessor["checkpoint_reload"]["optimizer_sha256"]
    )
    assert saved["mode"] == mode and saved["data_sha256"] == data_sha256
    assert saved["plan"] == plan and saved["tiny"] == tiny
    return saved


def _compile_gradient(loss_apply, params, example, *, rollout, output, report):
    """Compile this horizon's loss/gradient and record compilation evidence.

    Return the executable used by both warmup and formal updates. Report fields
    are written in place so main can preserve partial evidence after a failure;
    its compile-only branch decides whether execution proceeds to warmup.
    """
    compile_started = time.perf_counter()
    emit(
        "Compile",
        "Training horizon={} | compiling gradient executable".format(rollout),
    )
    # Differentiate the full rollout before the RNE lowering hook runs.
    loss_and_grad = jax.jit(jax.value_and_grad(loss_apply)).lower(params, example).compile()
    report["compile_seconds"] = time.perf_counter() - compile_started
    report["compiled_memory_analysis"] = str(loss_and_grad.memory_analysis())
    (output / "optimized-hlo.txt").write_text(loss_and_grad.as_text())
    emit(
        "Compile",
        "Gradient executable ready | seconds={:.3f}".format(
            report["compile_seconds"]
        ),
    )
    (output / "compiled-hlo-proto.pb").write_bytes(
        loss_and_grad.memory_analysis().serialized_hlo_proto
    )
    return loss_and_grad


def _build_update_functions(optimizer):
    """Return JIT callables for two-gradient averaging and one optimizer update.

    Construction does not execute an update; warmup triggers compilation later.
    Averaging donates its first gradient tree, and the optimizer step donates
    params/state. Main supplies copies during warmup and live state in run_update.
    """
    average_gradients = jax.jit(
        lambda x, y: jax.tree.map(lambda a, b: (a + b) * 0.5, x, y),
        donate_argnums=(0,),
    )

    def apply(params, optimizer_state, grads, lr):
        updates, optimizer_state = optimizer.update(grads, optimizer_state, params)
        params = jax.tree.map(lambda p, u: p + lr * u, params, updates)
        return params, optimizer_state

    apply_optimizer = jax.jit(apply, donate_argnums=(0, 1))
    return average_gradients, apply_optimizer


def _save_final_state(
    params, optimizer_state, *, checkpoints, update_number, args, context, report
):
    """Commit final state and append reload/parameter diagnostics to report.

    Called after formal capture ends; no parameter update occurs here. Preserve
    already-recorded fields if later diagnostics fail. Main marks completion
    only after this function returns and owns monitoring/exception cleanup.
    """
    output = context.output
    committed = checkpoints.save(params, optimizer_state, update_number, final=True)
    report["checkpoint_reload"] = committed["checkpoint_reload"]
    report["checkpoint_sha256"] = committed["checkpoint_sha256"]
    params_host = tree_numpy(params)
    report["final_params_sha256"] = hashlib.sha256(
        flatten(params_host).tobytes()
    ).hexdigest()
    if args.mode == "rne_xf32":
        ref = (
            Path(context.debug["fp32_reference"] or (output / "no-fp32-reference"))
            / ("fp32-r%02d" % args.rollout)
            / "checkpoint.pkl"
        )
        if ref.exists():
            with ref.open("rb") as f:
                ref = pickle.load(f)
            report["parameters_vs_fp32"] = comparison(
                flatten(params_host), flatten(ref["params"])
            )


def main(argv=None, context=None, *, candidate=None):
    """Run one horizon: restore, compile, warm up, update, then checkpoint."""
    if context is None:
        context, argv = context_arguments(argv)
    context.require_kind("training")
    output = context.output

    def save(name, obj):
        save_report(output, name, obj)

    args = parse_arguments(argv)
    device = jax.devices()[0]
    assert len(jax.devices()) == 1
    runtime = Runtime(context)
    bus = runtime.bus
    started = time.perf_counter()
    assert bus.value.decode().lower() == context.device["pci"]
    jax.config.update("jax_compilation_cache_dir", str(output / "cache"))
    jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)
    # Load the fixed checkpoint and select this horizon's two-microbatch plan.
    with (context.path("assets") / "assets/jax_weights.npz").open("rb") as f:
        weights = checkpoint.load(
            f, __import__("graphcast.graphcast", fromlist=["CheckPoint"]).CheckPoint
        )
    from graphcast_bench.data.training import prepare_training_data

    model_config, source, plan, stats, get_batch = prepare_training_data(
        weights,
        args.rollout,
        context.path("training_data"),
        context.path("assets"),
        args.tiny,
        args.preflight,
    )
    save("sample-plan.json", plan)
    loss_fn = make_loss(model_config, weights.task_config, stats)

    def loss_apply(params, batch):
        loss, model_state = loss_fn.apply(params, {}, jax.random.PRNGKey(27), *batch)
        assert not model_state
        return loss

    control = Precision(context)
    control.select(args.mode, "initialization")
    # Resume state is validated before selecting or compiling formal updates.
    first = next(r for r in plan if r["rollout"] == args.rollout)
    example = get_batch(first["starts"][0])
    params = weights.params
    if args.tiny:
        params, _ = loss_fn.init(jax.random.PRNGKey(27), *example)
    optimizer = recipe.optimizer(params)
    optimizer_state = optimizer.init(params)
    completed = 0
    if args.resume:
        saved = _restore_training_state(
            args.resume, mode=args.mode, data_sha256=source["sha256"], plan=plan, tiny=args.tiny
        )
        params, optimizer_state, completed = saved["params"], saved["opt_state"], saved["updates"]
    selected = select_updates(plan, args.rollout, completed, args.limit)
    checkpoints = CheckpointWriter(
        output,
        args.mode,
        source["sha256"],
        plan,
        args.tiny,
        args.rollout,
        args.save_every,
        snapshot_state,
        verify_reload,
        preflight=args.preflight,
    )
    initial_params_digest = tree_digest(params)
    initial_opt_digest = tree_digest(optimizer_state)
    initial_batch_digest = tree_digest(example)
    params, optimizer_state = jax.device_put((params, optimizer_state))
    example = to_device(example)
    # Metadata construction stays outside all per-update capture intervals.
    report = _initial_report(
        args=args,
        context=context,
        device=device,
        bus=bus,
        model_config=model_config,
        weights=weights,
        source=source,
        initial_params_digest=initial_params_digest,
        initial_opt_digest=initial_opt_digest,
        initial_batch_digest=initial_batch_digest,
        candidate=candidate,
    )
    save("report.json", report)
    monitor = TrainingMonitor(context, device.memory_stats)
    monitor.start()
    primary_error = None
    try:
        loss_and_grad = _compile_gradient(
            loss_apply, params, example, rollout=args.rollout, output=output, report=report
        )
        if context.debug["compile_only"]:
            report["status"] = "compiled_only"
            save("report.json", report)
            return
        control.select(args.mode, "warmup")
        average_gradients, apply_optimizer = _build_update_functions(optimizer)
        emit(
            "Warmup",
            "horizon={} | iterations={} | formal state is preserved".format(
                args.rollout, args.warmup_iters
            ),
        )
        # Warmup uses state copies; formal updates start from the restored state.
        run_warmup(
            loss_and_grad,
            average_gradients,
            lambda p, s, g: apply_optimizer(p, s, g, jnp.float32(0)),
            params,
            optimizer_state,
            example,
            args.warmup_iters,
            lambda tree: jax.device_put(tree_numpy(tree)),
            jax.block_until_ready,
        )
        del example
        gc.collect()
        report["status"] = "running"
        save("report.json", report)
        previous_flat = flatten(tree_numpy(params))
        # Per-update intervals exclude diagnostics and periodic checkpoint saves.
        with capture_stage(output, runtime, context.debug["trace"], jax.profiler):
            for row0 in selected:
                update_number = row0["update"]
                params, optimizer_state, previous_flat = run_update(
                    row0,
                    params,
                    optimizer_state,
                    previous_flat,
                    args=args,
                    context=context,
                    get_batch=get_batch,
                    precision=control,
                    loss_and_grad=loss_and_grad,
                    average_gradients=average_gradients,
                    apply_optimizer=apply_optimizer,
                    device=device,
                    report=report,
                    save=save,
                    monitor=monitor,
                )
                if update_number != selected[-1]["update"]:
                    if checkpoints.save(params, optimizer_state, update_number) is not None:
                        report["checkpointing"] = checkpoints.summary()
                        save("report.json", report)
        # Commit the final state only after the selected updates complete.
        _save_final_state(
            params,
            optimizer_state,
            checkpoints=checkpoints,
            update_number=selected[-1]["update"],
            args=args,
            context=context,
            report=report,
        )
        report["status"] = "completed"
    except BaseException as e:
        primary_error = e
        emit(
            "Training",
            "horizon={} failed: {}: {}".format(args.rollout, type(e).__name__, e),
            "ERROR",
        )
        report.update(status="failed", error=repr(e))
        raise
    finally:
        finish_stage(report, monitor, checkpoints, save, started, primary_error)


if __name__ == "__main__":
    main()
