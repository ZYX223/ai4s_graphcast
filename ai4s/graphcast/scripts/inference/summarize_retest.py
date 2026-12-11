"""Join three unprofiled forecasts, their fixed-reference diagnostics and paired device traces."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src/graphcast_compat"))
from operator_coverage import build_report, sha256

sys.path.insert(0, str(ROOT / "scripts"))
from platform_catalog import PLATFORMS, RECIPES, default_operator_config, operator_selection_from_file, resolve_hardware
from graphcast_operator_config import frontend_call_check

POLICY = json.loads((ROOT / RECIPES["inference"]["standard"]["rollout_policy"]).read_text())
H100 = POLICY["h100_native_reference"]


def read(path):
    return json.loads(path.read_text())


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def run_contract(report, *, h100_native=False):
    source, runtime = report["source"], report["runtime"]
    workload, precision, metrics = report["workload"], report["precision"], report["measurement"]
    profile = workload["model_execution_profile"]
    platform = profile["platform"]
    inputs = {name: source[name + "_sha256"] for name in ("config", "weights", "inputs", "rollout_forcings", "target_template")}
    inputs.update({"stats/" + key: item["sha256"] for key, item in source["normalization_stats"].items()})
    require(inputs == H100["inputs"], "inputs, weights, config or statistics differ from the frozen H100 case")
    require(report["schema"] == "graphcast.operational_rollout.v2" and report["status"] == "passed"
            and report["execution_id"], "expected a completed rollout with execution identity")
    if h100_native:
        require(platform == "h100" and profile["name"] == "baseline" and runtime["backend"] == "nvidia"
                and runtime["flagos_mode"] == "off" and "H100" in runtime["device_name"].upper(),
                "reference requires a measured NVIDIA H100 Native baseline")
    else:
        require(platform != "h100" and profile["name"] == "domestic-v1" and runtime["flagos_mode"] == "flaggems",
                "candidate requires a domestic FlagGems rollout")
    require(runtime["backend"] == profile["runtime_backend"], "wrong execution profile")
    require(metrics["performance_eligible"] is True and metrics["finite"] is True
            and not report["diagnostics"].get("coverage") and not report["diagnostics"].get("trajectory"),
            "timing requires a finite, unprofiled run without trajectory export")
    require(workload["device_count"] == 1 and workload["warmup_excluded_from_e2e"] is True
            and workload["final_output_d2h_included_in_e2e"] is True, "wrong single-device E2E timing contract")
    for key in ("steps", "step_hours", "warmup_calls"):
        require(workload[key] == POLICY[key], f"wrong {key} for the 40-step benchmark")
    require(precision["requested"] == "tf32" and precision["effective"] == "fast_fp32"
            and precision["float32_math_mode"] == ("hf32" if platform == "910c" else "tf32"), "wrong precision")
    require(metrics["forward_flops_per_step"] == POLICY["forward_flops_per_step"]
            and metrics["peak_tflops_per_device"] == POLICY["tf32_peak_tflops_per_device"][platform],
            "workload FLOPs or peak differs from the agreed inference basis")
    require(math.isfinite(metrics["e2e_seconds"]) and metrics["e2e_seconds"] > 0, "invalid E2E time")
    execution = {k: workload[k] for k in ("model_execution_profile", "edge_input_projection",
                 "mesh2grid_full_grid_fast_path", "index_add_execution", "grid2mesh_edge_chunk_size",
                 "mesh2grid_edge_chunk_size")}
    contract = dict(platform=platform, inputs=inputs, steps=workload["steps"], step_hours=workload["step_hours"],
                    warmup_calls=workload["warmup_calls"], precision=precision["requested"],
                    float32_math_mode=precision["float32_math_mode"], device=runtime["device"], execution_profile=execution,
                    torch_version=runtime["torch_version"], gather_backend=runtime["gather_backend"],
                    source_sha256=source["project_sha256"])
    require(runtime["operator_identity"] and contract["source_sha256"], "missing code or operator identity")
    return contract, runtime["operator_identity"]


def frontend_dispatch(reports, platform):
    """Recheck each timing run against the shared rollout policy, including older reports."""
    family, model = resolve_hardware(platform)
    path = default_operator_config("inference", family, model=model, mode="rollout")
    selection = operator_selection_from_file(path, PLATFORMS[family].vendor)
    rows = []
    for report in reports:
        dispatch = report["runtime"].get("flaggems_dispatch")
        counts = dispatch.get("counts") if isinstance(dispatch, dict) else None
        row = dict(execution_id=report["execution_id"],
                   common=frontend_call_check(selection.required_observed, counts))
        if selection.historical_observed:
            row["historical_dispatch"] = frontend_call_check(selection.historical_observed, counts)
        rows.append(row)
    return rows


def timing_result(times, platform, reference):
    seconds = statistics.median(times)
    peak = POLICY["tf32_peak_tflops_per_device"][platform]
    percent = 100 * POLICY["steps"] * POLICY["forward_flops_per_step"] / 1e12 / seconds / peak
    h100_percent = reference["mfu_percent"]
    relative = 100 * percent / h100_percent
    return dict(e2e_seconds=times, median_e2e_seconds=seconds, peak_tflops_per_device=peak,
                peak_basis=POLICY["peak_basis"][platform], mfu_percent=percent,
                relative_h100_mfu_percent=relative, h100_mfu_percent=h100_percent,
                h100_reference=reference["id"], h100_summary_sha256=reference["sha256"], passed=relative >= 80)


def accuracy_rows(diagnostics, measured, reference=None):
    if reference:
        expected = set(reference["predictions"])
        digest_baseline = reference["sha256"]
        require(diagnostics["schema"] == "graphcast.h100_tf32_diagnostics.v1"
                and diagnostics["baseline"]["sha256"] == digest_baseline, "accuracy requires the same frozen H100 TF32 reference")
    else:
        expected = {"jax_fp32_no_bf16", "pytorch_gpu"}
        digest_baseline = H100["baseline_npz_sha256"]
        require(diagnostics["schema"] == "graphcast.fixed_baseline_diagnostics.v1"
                and diagnostics["baseline"]["sha256"] == digest_baseline
                and diagnostics["baseline"]["metadata_sha256"] == H100["baseline_metadata_sha256"],
                "calibration requires the qualified FP32 pair and metadata")
    rows = diagnostics["runs"]
    require(len(rows) == len(measured) and {r["inputs"]["run_report_sha256"] for r in rows} == set(measured),
            "accuracy reports and the three timing runs do not match")
    results = []
    for r in rows:
        digest = r["inputs"]["run_report_sha256"]
        require(r["inputs"]["prediction_sha256"] == measured[digest]["artifacts"]["prediction"]["sha256"]
                and r["inputs"]["baseline_sha256"] == digest_baseline, "prediction or baseline mismatch")
        comparisons = {v["reference"]: {k: v[k] for k in ("overall_mean_percent", "z500_percent")} for v in r["comparisons"]}
        require(len(r["comparisons"]) == len(expected) and set(comparisons) == expected,
                "all distinct reference executions are required")
        if reference:
            require(all(v["prediction_sha256"] == reference["predictions"][v["reference"]] for v in r["comparisons"]),
                    "H100 prediction mismatch")
        within = all(math.isfinite(x) and 0 <= x < 5 for v in comparisons.values() for x in v.values())
        results.append(dict(execution_id=measured[digest]["execution_id"], report_sha256=digest,
                            comparisons=comparisons, passed=within and r["acceptance_passed"] is True
                            and r["provenance_verified"] is True and r["reference_qualified"] is True))
    return results


def read_three_runs(directories, *, h100_native=False):
    measured = {}
    for directory in directories:
        data = (directory / "report.json").read_bytes()
        measured[hashlib.sha256(data).hexdigest()] = json.loads(data)
    reports = list(measured.values())
    require(len(reports) == len({r["execution_id"] for r in reports}) == POLICY["measured_runs"],
            "three independent executions required")
    contract, operator = run_contract(reports[0], h100_native=h100_native)
    require(all(run_contract(r, h100_native=h100_native) == (contract, operator) for r in reports[1:]),
            "timing runs differ in workload, source or operators")
    return measured, contract, operator


def measured_h100(root):
    measured, contract, operator = read_three_runs([root / f"r{i}" for i in (1, 2, 3)], h100_native=True)
    diagnostic_bytes = (root / "accuracy/summary.json").read_bytes()
    rows = accuracy_rows(json.loads(diagnostic_bytes), measured)
    require(all(row["passed"] for row in rows), "H100 accuracy must pass both references in every run")
    times = [r["measurement"]["e2e_seconds"] for r in measured.values()]
    seconds = statistics.median(times)
    peak = POLICY["tf32_peak_tflops_per_device"]["h100"]
    mfu = 100 * POLICY["steps"] * POLICY["forward_flops_per_step"] / 1e12 / seconds / peak
    return dict(schema="graphcast.h100_native_retest.v1", report_hashes=list(measured),
                accuracy_summary_sha256=hashlib.sha256(diagnostic_bytes).hexdigest(),
                accuracy=rows, e2e_seconds=times, median_e2e_seconds=seconds,
                peak_tflops_per_device=peak, mfu_percent=mfu, contract=contract, operator_identity=operator)


def freeze_h100(root):
    result = measured_h100(root)
    output = root / "h100-reference.json"
    with output.open("x") as stream:
        stream.write(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return output


def select_reference(path, source_sha256):
    if path is None:  # The CLI requires an explicit --historical-h100.
        return dict(id=H100["id"], sha256=H100["summary_sha256"], mfu_percent=100 * H100["mfu_fraction"])
    data = path.read_bytes()
    reference = measured_h100(path.parent)
    require(json.loads(data) == reference, "frozen H100 reference differs from its timing or accuracy evidence")
    require(reference["contract"]["source_sha256"] == source_sha256, "H100 and candidate source revisions differ")
    # The original qualification summary links runs by report digest, not by execution ID.
    predictions = {}
    for i, digest in enumerate(reference["report_hashes"], 1):
        report_path = path.parent / f"r{i}/report.json"
        report_bytes = report_path.read_bytes()
        require(hashlib.sha256(report_bytes).hexdigest() == digest, "H100 report changed")
        report = json.loads(report_bytes)
        predictions[report["execution_id"]] = report["artifacts"]["prediction"]["sha256"]
    return dict(id="h100-native-retest", sha256=hashlib.sha256(data).hexdigest(),
                mfu_percent=reference["mfu_percent"], predictions=predictions)


def summarize(args):
    require(not args.output.exists(), "output directory already exists")
    measured, contract, operator = read_three_runs(args.timing)
    reports = list(measured.values())
    reference = select_reference(args.h100_reference, contract["source_sha256"])
    manifest = read(args.flaggems / "capture.json")
    require(manifest["runtime"]["operator_identity"] == operator
            and all(manifest["contract"].get(k) == v for k, v in contract.items()),
            "FlagGems capture differs from timed code, inputs, precision or operator routing")
    diagnostics = read(args.accuracy)
    accuracy = accuracy_rows(diagnostics, measured, reference if args.h100_reference else None)
    performance = timing_result([r["measurement"]["e2e_seconds"] for r in reports], contract["platform"], reference)
    coverage = build_report(args.native, args.flaggems, args.output / "coverage", rules=args.rules)
    dispatch = frontend_dispatch(reports, contract["platform"])
    passed = (all(row["common"]["status"] == "passed" for row in dispatch)
              and all(row["passed"] for row in accuracy) and performance["passed"] and coverage["coverage_passed"] is True)
    result = dict(accuracy_policy=("h100_native_tf32_3x3" if args.h100_reference else "historical_dual_fp32"),
                  platform=contract["platform"], model_source_sha256=contract["source_sha256"],
                  operator_identity=operator, performance=performance, accuracy=accuracy, frontend_dispatch=dispatch,
                  accuracy_summary_sha256=sha256(args.accuracy), coverage={key: coverage[key] for key in
                  ("covered_type_count", "denominator_count", "full_coverage_percent", "partial_type_count",
                   "presence_coverage_percent", "acceptance_status", "coverage_passed", "unattributed_kernels")},
                  coverage_summary_sha256=sha256(args.output / "coverage/coverage_summary.json"), passed=passed)
    (args.output / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    if sys.argv[1:2] == ["h100"]:
        h100_parser = argparse.ArgumentParser(description="Freeze the H100 Native timing and dual-reference evidence.")
        h100_parser.add_argument("--runs", type=Path, required=True, help="Directory containing r1, r2, r3 and accuracy")
        h100_args = h100_parser.parse_args(sys.argv[2:])
        try:
            print(freeze_h100(h100_args.runs))
        except (KeyError, ValueError, OSError, TypeError) as error:
            h100_parser.exit(2, f"H100 reference error: {error}\n")
        return 0
    basis = parser.add_mutually_exclusive_group(required=True)
    basis.add_argument("--h100-reference", type=Path, help="Frozen h100-reference.json from this revision")
    basis.add_argument("--historical-h100", action="store_true", help="Explicit comparison with the historical reference")
    parser.add_argument("--timing", type=Path, nargs=3, required=True, metavar="RUN_DIR")
    for name in ("accuracy", "native", "flaggems", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--rules", type=Path, help="Optional reviewed operator mappings bound to both traces")
    try:
        result = summarize(parser.parse_args())
    except (KeyError, ValueError, OSError, TypeError) as error:
        parser.exit(2, f"Retest evidence error: {error}\n")
    print(json.dumps(result, indent=2))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
