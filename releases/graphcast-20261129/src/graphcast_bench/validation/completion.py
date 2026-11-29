"""Check evidence completion independently of profiler/child exit status.

Passing means an execution is complete, not that cross-platform accuracy or
performance passed. The H100 comparisons are a separate acceptance step.
"""

import hashlib
import json
import math
from pathlib import Path

from graphcast_bench.delivery.options import resolve_options
from graphcast_bench.training.resume import validate_resume
from .traces import validate_jax_trace

GRAPH_SHA = "5654cd00383186ba94a8a150fbe5682e405c41aac2747117af5abb10ef9bbc95"
TRAINING_GRAPH_SHA = "cd4dc305505debbdd7460dc0652f09d08c18731fad860016e32ba34df4865e1d"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text())


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def valid_times(values, count):
    return len(values) == count and all(math.isfinite(v) and v > 0 for v in values)


def validate_predictions(path):
    import numpy as np
    import xarray as xr

    # Only frame count and weather data matter here; avoid timedelta dtype conflicts.
    with xr.open_dataset(path, decode_timedelta=False) as prediction:
        require(bool(prediction.data_vars) and prediction.sizes.get("time") == 1,
                "Missing final-step prediction")
        require(all(np.isfinite(v.values).all() for v in prediction.data_vars.values()),
                "Non-finite saved prediction")


def _validate_common(root, action):
    """Check worker exit, report identity and the frozen graph/regular3 evidence.

    Resolve the worker's output layout before either workload-specific check.
    Return paths, workload kind, graph identity and the parsed report.
    """
    root = Path(root)
    require(
        action in ("single", "full40", "inference", "training-smoke", "training-stage"),
        "Unknown validation action",
    )
    require((root / "python-exit-code.txt").read_text().strip() == "0", "Python failed")
    is_training = action in ("training-smoke", "training-stage")
    graph_sha = TRAINING_GRAPH_SHA if is_training else GRAPH_SHA
    run = root if is_training else root / "run"
    report = read(run / "report.json")
    require(report["status"] == "completed", "Inner model report is incomplete")
    require(report["mode"] == "rne_xf32", "Wrong precision path")
    graph = [
        json.loads(line)
        for line in (root / "reference-graph-audit.jsonl").read_text().splitlines()
        if line.strip()
    ]
    require(bool(graph), "Missing actual static graph restore audit")
    require(
        all(
            x["payload_sha256"] == graph_sha
            and x["all_static_graph_arrays_verified"] is True
            and x["grid2mesh_edges"] == 1618746
            for x in graph
        ),
        "Wrong reference graph",
    )
    regular = read(run / "regular3-audit.json")
    require(
        regular["status"] == "verified" and regular["selected_trace_calls"] > 0,
        "Missing regular3 topology proof",
    )
    return root, is_training, graph_sha, run, report


def _validate_inference(run, report, action, inference):
    """Check rollout order, optimization coverage, outputs and capture boundaries.

    This checks execution evidence; H100 output comparisons are performed by the
    separate inference-comparison validator.
    """
    if action == "inference":
        require(inference is not None and all(value is not None for value in inference.values()),
                "Missing explicit inference expectations")
        values = resolve_options("infer", "bw1100", inference)["inference"]
    else:
        values = resolve_options(action, "bw1100")["inference"]
    steps, repeats = values["steps"], values["repeats"]
    warmup_steps, scope = values["warmup_steps"], values["warmup_scope"]
    warmup_rounds = 1 if scope == "once" else repeats
    require(
        report["xla_mode"] == "fl_only" and report["variant"] == "fused", "Wrong backend or RNE variant"
    )
    require(
        (report["measured_steps"], report["repeats"], report["warmup_steps"], report.get("warmup_scope", "per-repeat"))
        == (steps, repeats, warmup_steps, scope),
        "Unexpected measurement configuration",
    )
    require(len(report["rows"]) == repeats, "Missing rollout rounds")
    verdict = read(run / "integration-verdict.json")
    require(
        verdict.get("status") == "passed"
        and verdict.get("all_optimization_audits_saved") is True,
        "Integration did not complete",
    )
    require(not (run / "integration-failure.json").exists(), "Recorded integration failure")
    ln = read(run / "optimization-audit.json")
    mesh = read(run / "mesh-gather-audit.json")
    require(
        ln["status"] == "traced" and ln["trace_modules"] == 43, "LayerNorm coverage mismatch"
    )
    require(
        mesh["status"] == "traced"
        and mesh["actual_replacements"] == mesh["expected_replacements"] == 16,
        "Mesh coverage mismatch",
    )
    require(
        len(mesh["entries"]) == 16
        and all(x["all_edges_exactly_once"] is True for x in mesh["entries"]),
        "Mesh coverage not exact",
    )
    hook = read(run / "hook-audit.json")
    require(
        set(hook["seen"]) == set(hook["expected"]) and len(set(hook["seen"])) == 79,
        "RNE producer coverage mismatch",
    )
    audit = read(run / "step-audit.json")
    require(len(audit) == repeats * steps + warmup_rounds * warmup_steps,
            "Missing warmup/formal step audits")
    require(
        all(
            (x["native_calls"], x["rounded_calls"], x["fused_activation_calls"]) == (84, 84, 79)
            for x in audit
        ),
        "GEMM RNE actual-call mismatch",
    )
    for index, row in enumerate(report["rows"], 1):
        require(row["round"] == index and row["mode"] == "rne_xf32", "Wrong round identity")
        require(valid_times(row["apply_seconds"], steps), "Missing finite measured times")
        require(
            sha(run / row["run"] / "prediction.nc") == row["output_sha256"],
            "Prediction checksum mismatch",
        )
    if action == "inference":
        require(report.get("profile_only") is True, "Custom inference requires formal capture")
        require(len(report["warmups"]) == warmup_rounds and all(
            valid_times(row["seconds"], warmup_steps) for row in report["warmups"]),
            "Missing warmup timing evidence")
        expected_audits = []
        for index, row in enumerate(report["rows"]):
            if scope == "per-repeat" or index == 0:
                expected_audits.extend((row["run"] + "-warmup", i) for i in range(1, warmup_steps + 1))
            expected_audits.extend((row["run"], i) for i in range(1, steps + 1))
            validate_predictions(run / row["run"] / "prediction.nc")
        require([(row["label"], row["step"]) for row in audit] == expected_audits,
                "Step audits do not follow requested warmup/formal order")
        validate_jax_trace(run / "jax-trace", ["graphcast-inference-" + row["run"] for row in report["rows"]])
    if action in ("full40", "inference") and report.get("profile_only"):
        capture = read(run / "capture-ranges.json")
        require(
            len(capture) == repeats
            and all(
                x["measured_steps"] == steps and x["monotonic_end_ns"] > x["monotonic_start_ns"]
                for x in capture
            ),
            "Missing formal capture boundaries",
        )
        if action == "inference":
            require([x["label"] for x in capture] == [row["run"] for row in report["rows"]],
                    "Capture order does not match formal rounds")


def _validate_training(
    run, report, action, expected_updates, expected_rollout, predecessor,
    warmup_iters, check_trace,
):
    """Check update continuity, restored state, gradients and precision-path audits.

    Losses must be finite here; comparing them with H100 is a separate check.
    Keep predecessor validation ahead of per-update and checkpoint checks.
    """
    if action == "training-smoke":
        expected_updates = [1, 2]
        expected_rollout = 1
    else:
        require(
            bool(expected_updates) and expected_rollout in range(1, 13),
            "Missing explicit training stage expectations",
        )
        require(
            predecessor is not None or (expected_rollout == 1 and expected_updates[0] == 1),
            "Missing predecessor",
        )
        if predecessor is not None:
            predecessor = Path(predecessor)
            pr = validate_resume(predecessor)
            require(
                pr["rows"][-1]["update"] + 1 == expected_updates[0],
                "Non-contiguous predecessor",
            )
            require(
                report["initial_params_sha256"] == pr["checkpoint_reload"]["params_sha256"]
                and report["initial_optimizer_sha256"]
                == pr["checkpoint_reload"]["optimizer_sha256"],
                "Parameters/optimizer not restored from predecessor",
            )
    require(
        report["rollout"] == expected_rollout
        and [x["update"] for x in report["rows"]] == list(expected_updates),
        "Training stage update sequence mismatch",
    )
    if warmup_iters is not None:
        require(report.get("warmup_iters", 1) == warmup_iters, "Training warmup iteration mismatch")
    if check_trace:
        from .training_trace import validate_training_trace
        labels = ["train-update-%02d" % i for i in expected_updates]
        if list((run / "jax-trace").rglob("*.xplane.pb")):
            trace = validate_training_trace(run / "jax-trace", labels,
                                            [row["gemm"]["calls"] for row in report["rows"]])
            (run / "training-trace-summary.json").write_text(json.dumps(trace, indent=2) + "\n")
        else:
            # Historical/fixture evidence retains its former basic JSON check;
            # this fallback is never a complete GPU-active performance result.
            if report.get("training_capture_format") == "xspace":
                raise ValueError("Missing original XSpace for this training worker")
            from .training_trace import validate_legacy_trace
            validate_legacy_trace(run / "jax-trace", labels)
    require(
        report["checkpoint_reload"]["status"] == "passed", "Optimizer/parameter reload incomplete"
    )
    require(
        sha(run / "checkpoint.pkl") == report["checkpoint_sha256"], "Checkpoint checksum mismatch"
    )
    if action == "training-smoke":
        require(
            report["rows"][0]["lr"] == 0 and report["rows"][1]["lr"] > 0,
            "No first nonzero learning-rate update",
        )
    for row in report["rows"]:
        require(
            math.isfinite(row["loss"])
            and math.isfinite(row["gradient_norm"])
            and row["gradient_norm"] > 0,
            "Nonfinite loss/gradient",
        )
        require(
            len(row["micro_losses"]) == 2
            and all(math.isfinite(v) for v in row["micro_losses"]),
            "Incomplete accumulation",
        )
        require(
            row["gemm"]["calls"] > 0 and row["gemm"]["rounded"] == row["gemm"]["calls"],
            "Training RNE coverage incomplete",
        )
        change = row["parameter_update"]["max_abs"]
        require(
            math.isfinite(change) and (change == 0 if row["lr"] == 0 else change > 0),
            "Parameter update incomplete",
        )
    for name in [
        "layernorm-stats-audit.json",
        "training-mesh-audit.json",
        "final-mesh-audit.json",
        "g2m-mesh-audit.json",
    ]:
        a = read(run / name)
        require(
            a["status"] in ("traced", "verified") and bool(a["entries"]),
            "Training optimization audit incomplete: " + name,
        )
    proof = read(run / "warmup-rne-proof.json")
    require(
        proof["status"] == "passed" and proof["warmup_gemm_calls"] > 0,
        "Missing synchronized warmup RNE proof",
    )
    lowering = [
        json.loads(line)
        for line in (run / "lowering.jsonl").read_text().splitlines()
        if line.strip()
    ]
    require(any(row["selected"] for row in lowering), "Missing post-AD RNE lowering coverage")
    manifest = read(run / "candidate-manifest.json")
    require(manifest["environment"]["XLA_MODE"] == "fl_only", "Wrong training backend")


def validate(root, action, expected_updates=None, expected_rollout=None, predecessor=None,
             inference=None, warmup_iters=None, check_trace=False):
    """Validate execution completeness; do not grant accuracy/performance approval.

    Shared evidence is required first, followed by exactly one workload branch.
    Return the original execution verdict after every applicable check passes.
    """
    root, is_training, graph_sha, run, report = _validate_common(root, action)
    if not is_training:
        _validate_inference(run, report, action, inference)
    else:
        _validate_training(
            run, report, action, expected_updates, expected_rollout, predecessor,
            warmup_iters, check_trace,
        )
    return dict(
        status="execution_complete",
        action=action,
        reference_graph_sha256=graph_sha,
        cross_platform_accuracy="not_evaluated_by_this_check",
        performance="raw_traces_require_analysis",
    )


def main(argv=None):
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("action")
    p.add_argument("--updates")
    p.add_argument("--rollout", type=int)
    p.add_argument("--predecessor", type=Path)
    p.add_argument("--steps", type=int)
    p.add_argument("--repeats", type=int)
    p.add_argument("--warmup-steps", type=int)
    p.add_argument("--warmup-scope", choices=("once", "per-repeat"))
    p.add_argument("--warmup-iters", type=int)
    p.add_argument("--check-trace", action="store_true")
    a = p.parse_args(argv)
    root = a.root
    action = a.action
    try:
        result = validate(
            root,
            action,
            expected_updates=[int(x) for x in a.updates.split(",")] if a.updates else None,
            expected_rollout=a.rollout,
            predecessor=a.predecessor,
            inference=dict(steps=a.steps, repeats=a.repeats, warmup_steps=a.warmup_steps,
                           warmup_scope=a.warmup_scope) if action == "inference" else None,
            warmup_iters=a.warmup_iters,
            check_trace=a.check_trace,
        )
    except Exception as e:
        (root / "completion-validation.json").write_text(
            json.dumps(dict(status="incomplete_or_failed", error=repr(e)), indent=2) + "\n"
        )
        raise
    (root / "completion-validation.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))
