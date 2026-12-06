#!/usr/bin/env python3
"""Audit an aligned training segment against the fixed H100 Native reference.

Reuses the team's ratio-of-sums loss metric, not a per-step percentage average.
Platform/runtime differences are explicitly listed; all other source, data,
initialization and sampled-update evidence must match. A prefix is preliminary.
Passing this loss check alone never approves operator coverage or performance.
"""
import argparse
from decimal import Decimal, localcontext
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location(
    "_training_loss_diagnostic", ROOT / "scripts/training/diagnose_training_loss.py")
diagnostic = importlib.util.module_from_spec(spec)
spec.loader.exec_module(diagnostic)
spec = importlib.util.spec_from_file_location(
    "_training_runtime_checker", Path(__file__).with_name("run_flaggems_training.py"))
runtime_checker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runtime_checker)

UPDATE_FIELDS = (
    "origins_by_rank", "epoch_plan_digest", "epoch", "epoch_batch_index",
    "data_cycle", "eligible_window_count", "global_batch_size",
    "global_micro_batch_size", "gradient_accumulation_steps", "learning_rate",
    "training_sampling", "rollout_steps", "schedule_phase", "schedule_phase_update",
    "valid_sample_count", "padded_sample_count", "training_flops", "model_forward_flops_global",
)
PLATFORM_FIELDS = {"runtime.0." + name for name in ("backend", "chip", "device_type", "runtime_family")}
PLATFORM_FIELDS.update("runtime.0.versions." + name for name in diagnostic.COMMON_RUNTIME_VERSION_FIELDS)
REFERENCE_FILES = {"source-pre.json", "run/metrics/segment_00000001.start.json",
                   "run/metrics/segment_00000001.jsonl"}
SOURCE_MANIFEST = "docs/training-native-baseline-20261012.source-sha256.json"


def read(path):
    return json.loads(Path(path).read_text())


def pinned_reference(reference):
    lock = read(ROOT / "configs/flaggems/h100_training_reference.json")
    files = lock.get("archive_files", {})
    if (lock.get("schema") != "graphcast.h100_training_reference.v1"
            or not isinstance(lock.get("title"), str) or not lock["title"].strip()
            or lock.get("source_manifest") != SOURCE_MANIFEST
            or not isinstance(files, dict) or set(files) != REFERENCE_FILES):
        raise ValueError("invalid fixed H100 reference pin configuration")
    for name, expected in files.items():
        if (not isinstance(expected, str) or len(expected) != 64
                or any(c not in "0123456789abcdef" for c in expected)
                or hashlib.sha256((reference / name).read_bytes()).hexdigest() != expected):
            raise ValueError("fixed reference archive content differs: " + name)
    expected_segments = {Path(name).name for name in files if name.startswith("run/metrics/")}
    if {path.name for path in (reference / "run/metrics").glob("segment_*")} != expected_segments:
        raise ValueError("unexpected segment files in fixed reference archive")
    manifest = read(ROOT / lock["source_manifest"])
    if read(reference / "source-pre.json") != manifest:
        raise ValueError("fixed reference source differs from selected model source manifest")
    return lock, manifest


def report_counts(routing, label):
    if not isinstance(routing, dict) or not isinstance(routing.get("counts"), dict):
        raise ValueError(label + " routing report requires a counts object")
    counts = routing["counts"]
    if any(type(value) is not int or value < 0 for value in counts.values()):
        raise ValueError(label + " routing counts must be non-negative integers")
    if "exit_code" in routing and (type(routing["exit_code"]) is not int or routing["exit_code"] != 0):
        raise ValueError(label + " routing report records unsuccessful exit")
    if "exit_method" in routing and routing["exit_method"] not in ("return", "sys.exit", "os._exit"):
        raise ValueError(label + " routing report records unsuccessful exit method")
    for values in (routing, counts):
        for key in ("restoration_conflicts", "scope_conflicts"):
            if key in values and (type(values[key]) is not int or values[key] != 0):
                raise ValueError(label + " routing changed outside its scope")
    return counts


def observed_device_copy(candidate, source):
    for path in (candidate / "calls").glob("rank_*.jsonl"):
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            for call in json.loads(line).get("calls", []):
                if (call.get("function") == "copy_" and call.get("source") == source
                        and type(call.get("calls")) is int and call["calls"] > 0
                        and call.get("device") != "cpu"):
                    return True
    return False


def adapter_reports(candidate, plan, hashes, updates):
    evidence = {"layernorm": "not_selected", "copy": "not_selected"}
    device_copy_calls = None
    for kind, selection in (("layernorm", "layernorm_routing"), ("copy", "copy_routing")):
        if plan.get(selection) is None:
            continue
        if plan.get("flaggems_runtime") is None:
            raise ValueError(kind + " routing selected without an official FlagGems runtime")
        path = candidate / (kind + "-routing.json")
        if not path.is_file():
            if updates == 38:
                raise ValueError("missing " + kind + " routing report for full acceptance")
            evidence[kind] = "missing_report_prefix_diagnostic_only"
            continue
        routing = read(path)
        counts = report_counts(routing, kind)
        if kind == "layernorm":
            if (routing.get("route") != "model_layernorm_non_normalized_prefix_reshape"
                    or routing.get("normalized_shape_unchanged") is not True
                    or routing.get("parameters_unchanged") is not True
                    or routing.get("operator_registration_unchanged") is not True
                    or routing.get("count_kind") != "module_forward_calls_not_kernel_counts"
                    or type(routing.get("adapted_modules")) is not int or routing["adapted_modules"] <= 0
                    or counts.get("successful_calls", 0) <= 0):
                raise ValueError("selected model LayerNorm routing adapter did not execute correctly")
            evidence[kind] = "reported_module_calls_not_kernel_certification"
        else:
            if (routing.get("route") != "torch_dispatch_mode_not_global_registration"
                    or routing.get("count_kind") != "successful_dispatch_calls_not_kernel_counts"
                    or routing.get("cross_device_counts_as_flaggems") is not False):
                raise ValueError("invalid copy routing boundary or count kind")
            root = plan.get("environment_overrides", {}).get("GRAPHCAST_FLAGGEMS_SOURCE_ROOT")
            source = routing.get("source")
            if not isinstance(root, str) or not isinstance(source, str):
                raise ValueError("copy routing source is not recorded in official source lock")
            try:
                root_path, source_path = Path(root), Path(source)
                relative = source_path.relative_to(root_path)
            except ValueError as error:
                raise ValueError("copy routing source is outside official source lock") from error
            if (not root_path.is_absolute() or not source_path.is_absolute()
                    or ".." in relative.parts or not str(relative).startswith("src/flag_gems/")
                    or str(relative) not in hashes):
                raise ValueError("copy routing source is outside official source lock")
            device_copy_calls = counts.get("flaggems_device", 0)
            if observed_device_copy(candidate, source) and device_copy_calls == 0:
                raise ValueError("positive copy trace disagrees with device dispatch count")
            evidence[kind] = "reported_dispatch_calls_not_kernel_certification"
    return evidence, device_copy_calls


def audit(candidate, reference, *, updates=38):
    """Candidate is the integration launch directory; reference is an archived run."""
    if not 1 <= updates <= 38:
        raise ValueError("updates must be between 1 and 38")
    candidate, reference = Path(candidate), Path(reference)
    reference_lock, source_manifest = pinned_reference(reference)
    plan, exit_record = read(candidate / "launch.json"), read(candidate / "exit.json")
    if exit_record.get("returncode") != 0 or exit_record.get("source_unchanged") is not True:
        raise ValueError("candidate did not finish successfully with unchanged source")
    frozen = {"ai4s/graphcast/" + name: value for name, value in plan["frozen_source_sha256"].items()}
    if frozen != source_manifest:
        raise ValueError("frozen model/recipe source differs from fixed H100 reference")
    requested = plan.get("contract", {}).get("requested_backend")
    if requested not in ("native", "flaggems"):
        raise ValueError("unknown requested training backend")
    if requested == "flaggems" and not isinstance(plan.get("flaggems_runtime"), dict):
        raise ValueError("FlagGems training requires trusted runtime/source evidence")
    if requested == "native" and plan.get("flaggems_runtime") is not None:
        raise ValueError("Native training cannot declare a FlagGems compute runtime")
    hashes = {}
    if plan["flaggems_runtime"] is not None:
        selected = plan["flaggems_runtime"]
        selection = plan.get("flaggems_runtime_selection", "official")
        names = {"official": "training_runtime.json", "corrections": "training_runtime_v540_corrections.json"}
        if selection not in names or selected != read(ROOT / "configs/flaggems" / names[selection]):
            raise ValueError("runtime lock differs from the trusted selected v5.4.0 source")
        expected_kind = "official" if selection == "official" else "approved_v540_corrections"
        if selected.get("source_kind", "official") != expected_kind:
            raise ValueError("runtime selection disagrees with source kind")
        hashes = plan.get("flaggems_source_sha256") or {}
        runtime_checker.validate_runtime_hashes(
            hashes, selected, baseline=read(ROOT / "configs/flaggems/training_runtime.json"))
    adapter_evidence, device_copy_calls = adapter_reports(candidate, plan, hashes, updates)
    current = diagnostic.load_loss_file(candidate / "run")
    baseline = diagnostic.load_loss_file(reference / "run")
    steps = list(range(1, updates + 1))
    if sorted(current) != steps or not set(steps) <= baseline.keys():
        raise ValueError("incomplete/duplicate/unexpected optimizer updates")
    completion = "COMPLETED" if updates == 38 else "STOPPED"
    if read(candidate / "run" / completion).get("global_optimizer_step") != updates:
        raise ValueError("completion checkpoint disagrees with requested updates")
    if read(candidate / "run/summary.json").get("status") != ("OK" if updates == 38 else "STOPPED"):
        raise ValueError("training summary is not successful")
    horizons = ([1] * 16 + [r for r in range(2, 13) for _ in range(2)])[:updates]
    differences = {}
    for step, horizon in zip(steps, horizons):
        a, b = current[step], baseline[step]
        missing, mismatches = set(), set()
        diagnostic._check_source_runtime(a, "candidate", missing, mismatches)
        diagnostic._check_source_runtime(b, "reference", missing, mismatches)
        if missing or mismatches:
            raise ValueError("invalid runtime/sample evidence: " + repr(sorted(missing | mismatches)))
        for row in (a, b):
            values = row["fields"]
            if values.get("grad_ok") is not True or not math.isfinite(values["grad_norm_before_clip"]):
                raise ValueError("nonfinite gradient at update " + str(step))
            if (values.get("participating_device_count") != 1
                    or values.get("valid_sample_count") != 2 or values.get("rollout_steps") != horizon):
                raise ValueError("single-device batch/curriculum mismatch")
        if b["fields"]["operator_mode"] != "torch_native":
            raise ValueError("reference must use Native operators")
        if a["fields"]["operator_mode"] != ("torch_native" if requested == "native" else requested):
            raise ValueError("candidate operator mode disagrees with launch contract")
        for name in UPDATE_FIELDS:
            if name not in a["fields"] or name not in b["fields"] or a["fields"][name] != b["fields"][name]:
                raise ValueError(f"update {step} workload differs: {name}")
        indexes = (a["run"].get("corpus_index_sha256"), b["run"].get("corpus_index_sha256"))
        if any(not isinstance(value, str) or not value for value in indexes):
            raise ValueError("missing corpus index content metadata")
        if indexes[0] != indexes[1]:
            raise ValueError("corpus index content differs")
        contexts = diagnostic.source_context(a["run"]), diagnostic.source_context(b["run"])
        for name in contexts[0].keys() | contexts[1].keys():
            left, right = contexts[0].get(name), contexts[1].get(name)
            if any(value is None or isinstance(value, str) and value == ""
                   or isinstance(value, (list, dict)) and not value for value in (left, right)):
                raise ValueError("missing comparison context metadata: " + name)
            if left != right:
                if name not in PLATFORM_FIELDS:
                    raise ValueError("non-platform comparison context differs: " + name)
                differences[name] = dict(reference=right, candidate=left)
        if a["run"]["resolved_precision"] not in ("tf32", "hf32") or b["run"]["resolved_precision"] != "tf32":
            raise ValueError("expected TF32/HF32 request with fixed H100 TF32 reference")
    with localcontext() as context:
        context.prec = 50
        numerator = sum(abs(Decimal(str(current[s]["loss"])) - Decimal(str(baseline[s]["loss"]))) for s in steps)
        denominator = sum(abs(Decimal(str(baseline[s]["loss"]))) for s in steps)
        if denominator <= 0:
            raise ValueError("zero-magnitude reference cannot define relative loss")
        percent = numerator / denominator * 100
    passed = percent <= 5
    full = updates == 38
    return dict(schema="graphcast.h100_training_loss_audit.v1", updates=updates,
                status=("passed_loss_only" if passed else "failed_loss") if full else "preliminary_prefix_only",
                source_and_workload_verified=True, full_curriculum=full,
                fixed_reference_title=reference_lock["title"],
                fixed_reference_archive_sha256=reference_lock["archive_files"],
                selected_source_manifest=reference_lock["source_manifest"],
                flaggems_source_kind=(plan["flaggems_runtime"].get("source_kind", "official")
                                     if plan["flaggems_runtime"] is not None else None),
                layernorm_adapter_evidence=adapter_evidence["layernorm"],
                copy_adapter_evidence=adapter_evidence["copy"],
                adapter_reports_complete="missing_report_prefix_diagnostic_only" not in adapter_evidence.values(),
                copy_flaggems_device_calls=device_copy_calls,
                native_io_counts_as_operator_coverage=False,
                metric="sum(abs(candidate-reference))/sum(abs(reference))*100",
                relative_loss_percent=str(percent), threshold_percent=5,
                metric_passed=passed, formal_loss_gate_passed=passed and full,
                intentional_platform_differences=differences,
                precision_evidence="model_request_only_see_kernel_audit",
                operator_coverage="not_certified_by_scalar_loss",
                performance_eligible=False, weather_skill="not_evaluated")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("candidate", type=Path)
    p.add_argument("--reference", required=True, type=Path)
    p.add_argument("--updates", type=int, default=38)
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    try:
        result = audit(args.candidate, args.reference, updates=args.updates)
    except (ValueError, KeyError, OSError, diagnostic.DiagnosticError) as exc:
        print("training audit failed: " + str(exc), file=sys.stderr)
        return 2
    with args.output.open("x") as output:
        json.dump(result, output, indent=2, allow_nan=False)
    print(json.dumps(result, allow_nan=False))
    return 0 if result["formal_loss_gate_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
