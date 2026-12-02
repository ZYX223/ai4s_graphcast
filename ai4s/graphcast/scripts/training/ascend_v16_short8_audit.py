"""Compare a completed V16 short8 directory with the frozen H100 eight updates."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import mean
import sys

from ascend_v16 import NAME, ROLLOUTS

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/c550_reproduction/harness/short8"))
from sampling_contract import pair_spread, read_declared_segments, validate_row

H100_SHORT8_SHA = "0b5cbe4a59d15f7ab07afef84cb0db4ae0cec351d509fc3789852b14b7ff2448"


def r12_timing(rows):
    """Return measured single-rank components for steps 7 and 8, including signed deltas."""
    fields = ("end_to_end_step_seconds", "step_seconds", "data_load_seconds")
    samples = []
    for row in rows:
        sample = {"step": row["step"]}
        for field in fields:
            value = row.get(field)
            if value is not None and (not math.isfinite(value) or value < 0):
                raise ValueError(f"invalid {field} at step {row['step']}")
            sample[field] = value
        samples.append(sample)
    first, second = samples
    delta = {key: second[key] - first[key] if None not in (first[key], second[key]) else None
             for key in fields}
    return {"samples": samples, "step_8_minus_7_seconds": delta}


def compare(rows, reference):
    if len(rows) != 8 or len(reference) != 8:
        raise ValueError("expected exactly eight updates on each platform")
    for step, (row, ref, rollout) in enumerate(zip(rows, reference, ROLLOUTS), 1):
        for item in (row, ref):
            validate_row(item, step, rollout)
            if not math.isfinite(item["grad_norm_before_clip"]):
                raise ValueError(f"nonfinite gradient at step {step}")
        for key in ("learning_rate", "origins_by_rank", "epoch_plan_digest", "training_flops"):
            if row[key] != ref[key]:
                raise ValueError(f"unmatched {key} at step {step}")
    times = [r["end_to_end_step_seconds"] for r in rows]
    pairs = {"R1": times[1:3], "R6": times[4:6], "R12": times[6:8]}
    means = {k: mean(v) for k, v in pairs.items()}
    spreads = {k: pair_spread(v) for k, v in pairs.items()}
    fitted_r6 = means["R1"] + 5 * (means["R12"] - means["R1"]) / 11
    residual = 100 * (means["R6"] / fitted_r6 - 1)
    failed_checks = [f"{rollout}_pair_spread" for rollout, value in spreads.items() if value > 5]
    if abs(residual) > 5:
        failed_checks.append("R6_interpolation_residual")
    stable = not failed_checks
    total = times[0] + 25 * means["R1"] + 12 * means["R12"]
    mfu = 100 * 29434.23636529152 / total / 182.565
    loss_difference = 100 * sum(abs(r["loss"] - h["loss"]) for r, h in zip(rows, reference)) / sum(
        abs(h["loss"]) for h in reference)
    return dict(updates=8, e2e_step_seconds=times, pair_mean_seconds=means, pair_spread_pct=spreads,
                timing_gate_failures=failed_checks, r12_timing=r12_timing(rows[6:8]),
                r6_residual_pct=residual, loss_l1_difference_pct=loss_difference,
                loss_within_five_percent=loss_difference <= 5, timing_curve_passed=stable,
                predicted_course_seconds=total if stable else None, predicted_mfu_pct=mfu if stable else None,
                predicted_relative_h100_pct=100 * mfu / 10.058595199 if stable else None,
                formal_mfu_eligible=False)


def audit(output, reference_file):
    plan = json.loads((output / "launch-plan.json").read_text())
    if plan["mode"] != "short8" or plan["training_profile"]["name"] != NAME or plan["stop_at_update"] != 8:
        raise ValueError("expected the V16 short8 run")
    route = json.loads((output / "hybrid-matrix-routing.json").read_text())
    if (route["method"] != "native-functional" or set(route["native_cases"]) != set(plan["training_profile"]["native_cases"])
            or not all(n > 0 for n in route["native_cases"].values())):
        raise ValueError("missing executed native routes")
    ref = reference_file.read_bytes()
    if hashlib.sha256(ref).hexdigest() != H100_SHORT8_SHA:
        raise ValueError("H100 short8 reference mismatch")
    rows = read_declared_segments(output / "run", list(range(1, 9)), list(ROLLOUTS))
    result = compare(rows, json.loads(ref)["all_metrics"])
    context = output / "short8-timing-context.json"
    result["timing_context"] = json.loads(context.read_text()) if context.is_file() else None
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("h100_short8", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.output, args.h100_short8), indent=2, allow_nan=False))
