"""Audit paired training traces offline and publish per-rollout device coverage."""

import argparse
import json
import sqlite3
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src/graphcast_compat"), str(ROOT / "src")]
from operator_coverage import (  # noqa: E402
    COUNTING_BASIS,
    TYPE_METRICS,
    coverage_passed,
    sha256,
    type_coverage,
    write_coverage,
    write_retest_summary,
)


def window(row):
    r = row["r"]
    direct, matched, missing = set(row["direct"]), row["matched"], set(row["missing"])
    hits = direct | matched.keys()
    denominator = hits | missing
    if (
        not denominator
        or hits & missing
        or len(hits) != row["covered"]
        or len(denominator) != row["total"]
        or not direct <= row["hits"].keys()
    ):
        raise ValueError(f"R{r} audit sets disagree with coverage counts")

    details = []
    for op in sorted(denominator):
        evidence = row["hits"].get(op, {})
        count = sum(evidence.values())
        observed = row["mixed"][op][1] if op in row["mixed"] else count
        status = "partial" if op in row["mixed"] else "covered"
        if op in missing:
            # Absence of positive attribution does not prove a native launch.
            status, observed = "undetermined", row.get("observed", {}).get(op)
        elif op in matched:
            # Equivalent child operations share the parent's launches.
            evidence = {"replacement": matched[op]}
        details.append(
            {
                "operator_id": "aten::" + op,
                "status": status,
                "type_presence_hit": op in hits,
                "observed_kernel_events": observed,
                "flagos_kernel_events": count,
                "evidence": evidence,
                "rollout_steps": r,
            }
        )

    metrics = type_coverage(details)
    unknown = sum(row["native_unattributed"].values()) + sum(row["native_outside"].values())
    n, d = len(hits), len(denominator)
    return dict(
        rollout_steps=r,
        **metrics,
        native_unassigned_events=unknown,
        conservative_percent=100 * n / (d + unknown),
        coverage_passed=coverage_passed(metrics, unassigned_native=unknown),
        native_trace_sha256=row["native_hash"],
        flagos_trace_sha256=row["candidate_hash"],
    ), details


def publish(records, platform, output, *, manifest=None, audit_steps=None):
    windows, mapping = [], []
    for row in records:
        result, details = window(row)
        windows.append(result)
        mapping.extend(details)
    steps = [w["rollout_steps"] for w in windows]
    if not steps or steps != sorted(set(steps)) or not set(steps) <= set(range(1, 13)):
        raise ValueError("expected distinct R1–R12 windows in order")
    complete = len(steps) == 12
    passed = sum(w["coverage_passed"] for w in windows)
    minimum = min(windows, key=lambda w: w["presence_coverage_percent"])
    coverage = dict(
        counting_basis=COUNTING_BASIS,
        **{key: minimum[key] for key in TYPE_METRICS},
        acceptance_status="evaluated" if complete else "partial_windows",
        window_count=len(steps),
        passed_windows=passed,
        coverage_passed=passed == 12 if complete else None,
        minimum_rollout_steps=minimum["rollout_steps"],
    )
    if manifest:
        if "flaggems_files" not in manifest:
            coverage.update(acceptance_status="unverified", coverage_passed=None)
        audit_steps = output / "audit-steps.json"
        output.mkdir(parents=True, exist_ok=False)
        audit_steps.write_text(json.dumps(records, indent=2) + "\n")
    report = dict(
        schema="graphcast.training_operator_coverage.v1",
        platform=platform,
        audit_steps_sha256=sha256(audit_steps),
        windows=windows,
        **coverage,
    )
    if manifest:
        report["operator_release"] = manifest["release"]
        report["kernel_sources"] = manifest["symbols"]
    write_coverage(output / "coverage", report, mapping)
    return write_retest_summary(
        output,
        platform=platform,
        scope="training_operator_coverage",
        coverage=coverage,
        passed=coverage["coverage_passed"],
    )


def summarize(args):
    if args.output.exists():
        raise ValueError("output directory already exists")
    if args.audit_steps:
        if not args.platform or args.preview:
            raise ValueError("use --platform with --audit-steps, --preview with --capture")
        return publish(
            json.loads(args.audit_steps.read_bytes()),
            args.platform,
            args.output,
            audit_steps=args.audit_steps,
        )
    from coverage_capture import audit, capture_manifest

    from graphcast_operator_config import verify_package

    if args.preview:
        # Earlier paired runs saved the verified launch preview outside the run directory.
        plan = json.loads(args.preview.read_bytes())
        release = plan["operator_release"]
        verify_package(release["source_root"], release["public_sources"]["package_sha256"])
        manifest = capture_manifest(plan, args.capture)
    else:
        manifest = json.loads((args.capture / "capture.json").read_bytes())
    platform = manifest["platform"]
    if args.platform and args.platform.lower() != platform.lower():
        raise ValueError("platform differs from capture")
    records = audit(args.capture, manifest, archived=bool(args.preview))
    return publish(records, platform, args.output, manifest=manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--capture", type=Path, help="Output directory of train.sh --mode coverage")
    source.add_argument("--audit-steps", type=Path, help="Previously audited per-R records")
    parser.add_argument("--platform", help="Hardware model for archived audits")
    parser.add_argument("--preview", type=Path, help="Verified launch preview for legacy captures")
    parser.add_argument("--output", type=Path, required=True, help="New report directory")
    args = parser.parse_args()
    try:
        result = summarize(args)
    except (
        KeyError,
        ValueError,
        OSError,
        TypeError,
        RuntimeError,
        sqlite3.Error,
        subprocess.CalledProcessError,
    ) as error:
        parser.exit(2, f"Coverage evidence error: {error}\n")
    print(json.dumps(result, indent=2))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
