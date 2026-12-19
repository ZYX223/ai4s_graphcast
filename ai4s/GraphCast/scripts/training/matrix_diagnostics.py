"""Shared short8 timing, workload checks and independent R1–R12 coverage."""

import json
import math
from dataclasses import replace
from pathlib import Path
from statistics import mean

COVERAGE_ROLLOUTS = (1, *range(1, 13))
PILOT_ROLLOUTS = (1, 1, 5, 12)
ROLLOUTS = (1, 1, 1, 6, 6, 6, 12, 12)
WARMUP_STEPS = (1, 4)
TIMED_STEPS = (2, 3, 5, 6, 7, 8)
CHECKPOINT_INTERVAL = 10000
PAIR_GATE_PCT = 5.0


def per_lead_flops(factorized):
    # Two samples, forward and backward, two endpoint projections over 16 Mesh layers.
    baseline = 173142566854656
    if not factorized:
        return baseline
    return baseline - 2 * 3 * 16 * 2 * (327660 - 40962) * (2 * 512 * 512)


def validate_row(row, step, rollout, *, factorized=False):
    required = {
        "step": step,
        "optimizer_step": step,
        "rollout_steps": rollout,
        "grad_ok": True,
        "global_batch_size": 2,
        "global_micro_batch_size": 1,
        "gradient_accumulation_steps": 2,
        "valid_sample_count": 2,
        "inference_only": False,
    }
    if any(row.get(k) != v for k, v in required.items()):
        raise ValueError("unexpected diagnostic update or workload")
    for key in ("loss", "end_to_end_step_seconds", "training_flops"):
        x = row.get(key)
        if isinstance(x, bool) or not isinstance(x, int | float) or not math.isfinite(x):
            raise ValueError("nonfinite metric")
    if row["end_to_end_step_seconds"] <= 0 or not math.isclose(
        row["training_flops"], per_lead_flops(factorized) * rollout, rel_tol=1e-9
    ):
        raise ValueError("invalid time or workload FLOPs")


def read_declared_segments(run_dir, steps, rollouts, *, factorized=False):
    if not steps or len(steps) != len(rollouts) or steps != list(range(steps[0], steps[-1] + 1)):
        raise ValueError("invalid declared range")
    rows = []
    for path in sorted((Path(run_dir) / "metrics").glob("segment_*.jsonl")):
        rows.extend(json.loads(line) for line in path.read_text().splitlines() if line.strip())
    if len(rows) != len(steps) or not all(
        isinstance(r, dict) and type(r.get("optimizer_step")) is int for r in rows
    ):
        raise ValueError("missing, duplicate or invalid rows")
    rows.sort(key=lambda r: r["optimizer_step"])
    for row, step, r in zip(rows, steps, rollouts, strict=False):
        validate_row(row, step, r, factorized=factorized)
    return rows


def pair_spread(times):
    if len(times) != 2 or any(not math.isfinite(t) or t <= 0 for t in times):
        raise ValueError("invalid sample pair")
    return (max(times) - min(times)) / mean(times) * 100


def evaluate(rows, *, peak=None, factorized=False):
    """Prespecified endpoint model; never a full-course validation claim."""
    from platforms.common import RECIPES, mfu_peak

    if peak is None:
        peak, _ = mfu_peak("C550")
    if not math.isfinite(peak) or peak <= 0:
        raise ValueError("invalid prediction peak")
    if len(rows) != len(ROLLOUTS):
        raise ValueError("incomplete bounded sample")
    for i, row in enumerate(rows):
        validate_row(row, i + 1, ROLLOUTS[i], factorized=factorized)
    t = [r["end_to_end_step_seconds"] for r in rows]
    p1, p6, p12 = t[1:3], t[4:6], t[-2:]
    s1, s6, s12 = map(mean, (p1, p6, p12))
    slope = (s12 - s1) / 11
    intercept = s1 - slope
    first = t[0] - s1
    total = 38 * intercept + 170 * slope + first
    assert abs(total - (25 * s1 + 12 * s12 + t[0])) < 1e-8
    middle = intercept + 6 * slope
    residual = (s6 - middle) / middle * 100
    spreads = {str(r): pair_spread(p) for r, p in [(1, p1), (6, p6), (12, p12)]}
    gate = (
        total > 0
        and min(intercept + r * slope for r in range(1, 13)) > 0
        and abs(residual) <= 5
        and max(spreads.values()) <= PAIR_GATE_PCT
    )
    # Keep the original course numerator for comparisons after projection splitting.
    useful_tflops = 29434.23636529152
    raw = useful_tflops / total / peak * 100
    h100 = RECIPES["training"]["standard"]["platforms"]["h100"]["native"]["reference_mfu_percent"]
    return {
        "numerator_tflops": useful_tflops,
        "mesh_factorized": factorized,
        "model_tflops": per_lead_flops(factorized) * 170 / 1e12,
        "h100_reference_mfu_pct": h100,
        "r1_mean_seconds": s1,
        "r6_mean_seconds": s6,
        "r12_mean_seconds": s12,
        "predicted_r6_seconds": middle,
        "r6_residual_pct": residual,
        "pair_spreads_pct": spreads,
        "r12_timed_steps": [rows[-2]["step"], rows[-1]["step"]],
        "first_update_excess_seconds": first,
        "slope_seconds_per_r": slope,
        "intercept_seconds": intercept,
        "predicted_total_seconds": total,
        "diagnostic_model_mfu_pct": raw,
        "conditional_mfu_pct": raw if gate else None,
        "conditional_h100_ratio_pct": raw / h100 * 100 if gate else None,
        "curve_gate_passed": gate,
        "all_update_seconds": sum(t),
        "actual_updates": len(t),
        "first_long_pair_spread_pct": spreads["12"],
        "omitted_third_long_update": len(rows) == 8,
        "validated_mfu_prediction": None,
        "formal_mfu_eligible": False,
        "first_r12_may_contain_switch_overhead": True,
        "state_transfer_validated": False,
        "sensitivity_is_confidence_interval": False,
    }


class Schedule:
    def __init__(self, original, rollouts=ROLLOUTS, prefix=3):
        self.original = original
        self.rollouts = rollouts
        self.prefix = prefix

    def __getattr__(self, name):
        return getattr(self.original, name)

    def value_for_update(self, index):
        if type(index) is not int or not 0 <= index < len(self.rollouts):
            raise ValueError("outside bounded sampling sequence")
        value = self.original.value_for_update(index)
        if index < self.prefix:
            return value
        return replace(
            value,
            update_index=index,
            phase_index=2,
            phase_name="np43_single_process_r" + str(self.rollouts[index]),
            phase_update_index=index - self.prefix,
            learning_rate=3e-7,
            rollout_steps=self.rollouts[index],
        )


def configure_sampling(args, values, *, intercept_engine=False):
    if args.max_updates is not None or args.profile_hotspots or args.resume_checkpoint:
        raise ValueError(
            f"{args.mode} requires fresh initialization and controls stopping and profiling"
        )
    timing = args.mode == "short8"
    if not args.training_profile:
        if not args.reference_execution or not getattr(args, "reference_variant", None):
            raise ValueError(f"{args.mode} requires the single-device reference training policy")
        for key, expected in args.reference_defaults.items():
            if getattr(args, key) != expected:
                raise ValueError(f"{args.mode} requires {key}={expected}")

    # The C550 worker intercepts the original course and final checkpoint in process.
    if not intercept_engine:
        values["diagnostic_mode"] = args.mode
    checkpoint = "final_checkpoint.pt" if intercept_engine else "FORBIDDEN-new-checkpoint.pt"
    run = Path(args.output_dir).resolve() / "run"
    rollouts = (
        ROLLOUTS if timing else (PILOT_ROLLOUTS if args.coverage_pilot else COVERAGE_ROLLOUTS)
    )
    count = len(rollouts)
    values.update(
        stop_after_global_step=count,
        checkpoint_every_steps=CHECKPOINT_INTERVAL,
        run_dir=str(run),
        save_checkpoint=str(run / checkpoint),
    )
    sampling = {
        "rollout_budget": list(rollouts),
        "min_updates": count,
        "max_updates": count,
        "timed_steps": list(TIMED_STEPS) if timing else [],
        "curve_prediction_only": timing,
        "checkpoint_written": False,
    }
    if intercept_engine:
        sampling["warmup_steps"] = list(WARMUP_STEPS)
    else:
        sampling["profiled_steps"] = [] if timing else list(range(2, count + 1))
    return sampling


def native_control(argv, env, output, *, model):
    """Use a separate, adapter-free worker for the coverage denominator."""
    for flag, path in (
        ("--run-dir", output / "run"),
        ("--save-checkpoint", output / "FORBIDDEN.pt"),
    ):
        argv[argv.index(flag) + 1] = str(path)
    native = dict(
        env,
        GRAPHCAST_FLAGOS_MODE="off",
        FLAGOS_REPLACE="0",
        GRAPHCAST_FLAGGEMS_OPS="",
        GRAPHCAST_FLAGGEMS_CONFIG="",
        GRAPHCAST_FLAGGEMS_SOURCE_ROOT="",
        GRAPHCAST_FLAGGEMS_PACKAGE_SHA256="",
        GRAPHCAST_TRAINING_NATIVE_COPY_IO="0",
        GRAPHCAST_V13_PATHS="",
        TRITON_CACHE_DIR=str(output / "cache/triton"),
        XDG_CACHE_HOME=str(output / "cache/xdg"),
        FLAGGEMS_CACHE_DIR=str(output / "cache/flaggems"),
    )
    if env["GRAPHCAST_ACCELERATOR_TYPE"] == "musa":
        native.update(S5000_MATRIX90="0", S5000_STATIC_INDICES="0", S5000_HYBRID_NATIVE_MATRIX="0")
    if model == "910C":
        # Keeping the outer replay inputs on device exhausted Native memory at R9.
        argv.append("--save-rollout-inputs-on-cpu")
    return {"launch_command": argv, "environment": native}


def coverage_rollouts(args):
    return PILOT_ROLLOUTS if args.profile_active == len(PILOT_ROLLOUTS) - 1 else COVERAGE_ROLLOUTS


def diagnostic_schedule(parent, args):
    timing = args.diagnostic_mode == "short8"
    rollouts = ROLLOUTS if timing else coverage_rollouts(args)
    if (
        args.resume_training_checkpoint
        or args.init_mode != "checkpoint"
        or parent.total_updates != 38
        or args.schedule_recipe != "official_2_to_12"
        or args.profile_hotspots == timing
        or args.stop_after_global_step != len(rollouts)
    ):
        raise ValueError("diagnostic schedule requires the fixed fresh course and profiling policy")
    if timing and args.peak_tflops_per_device <= 0:
        raise ValueError("short8 requires a positive peak")
    if not timing and (
        args.profile_wait,
        args.profile_warmup,
        args.profile_active,
        args.profile_repeat,
    ) != (1, 0, len(rollouts) - 1, 1):
        raise ValueError("coverage requires one trace per selected rollout after warm-up")
    return Schedule(parent, rollouts, prefix=3 if timing else 2)


def finish(args, rows, profiles):
    """Fail closed on incomplete samples. Coverage requires independent device attribution."""
    count = args.stop_after_global_step
    if len(rows) != count:
        raise ValueError("incomplete diagnostic updates")
    summary = {"status": "DIAGNOSTIC", "reason": args.diagnostic_mode, "formal_mfu_eligible": False}
    if args.diagnostic_mode == "short8":
        summary["prediction"] = evaluate(
            rows,
            peak=args.peak_tflops_per_device,
            factorized=args.mesh_edge_input_projection == "factorized",
        )
    else:
        rollouts = coverage_rollouts(args)
        for step, row in enumerate(rows, 1):
            validate_row(
                row,
                step,
                rollouts[step - 1],
                factorized=args.mesh_edge_input_projection == "factorized",
            )
        if set(profiles) != set(range(2, len(rollouts) + 1)):
            raise ValueError("incomplete coverage profiler records")
        summary.update(profiled_steps=sorted(profiles), actual_coverage="unverified")
    return summary


def coverage_scopes(torch):
    from torch.utils._python_dispatch import TorchDispatchMode

    class OperatorScopes(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            with torch.profiler.record_function("GC_OP/" + str(func)):
                return func(*args, **(kwargs or {}))

    return OperatorScopes()
