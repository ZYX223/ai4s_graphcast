"""Shared coverage report files and offline analysis of paired inference captures.

No Torch or GPU dependency. Raw events are never discarded for missing operator
names/shapes. Unknown provenance is not classified as Native or FlagOS by guess.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import re
from collections import defaultdict
from pathlib import Path

if __package__:
    from . import ascend_inference_coverage as ascend
else:
    import ascend_inference_coverage as ascend

WINDOW = "graphcast.coverage.measured_rollout"
MARKER = "graphcast.coverage.flaggems_jit:"
PROVIDERS = {"flaggems", "flagtree", "flagcx"}
CORE_OPS = {
    "aten::" + name
    for name in ("addmm", "cat", "native_layer_norm", "index_add_", "silu", "index", "add")
}
DEVICE_CATEGORIES = {
    "kernel",
    "gpu_kernel",
    "hip_kernel",
    "musa_kernel",
    "npu_kernel",
    "ai_core",
    "ai_cpu",
    "ai_vector_core",
    "communication",
}
MEMORY_CATEGORIES = {"gpu_memcpy", "gpu_memset", "memcpy", "memset", "memory"}
HOST_CATEGORIES = {
    "cpu_op",
    "user_annotation",
    "python_function",
    "cuda_runtime",
    "cuda_driver",
    "hip_runtime",
    "hip_driver",
    "musa_runtime",
    "privateuse1_runtime",
    "npu_runtime",
    "gpu_user_annotation",
}
CONTRACT_KEYS = {
    "platform",
    "device",
    "steps",
    "step_hours",
    "warmup_calls",
    "precision",
    "float32_math_mode",
    "execution_profile",
    "inputs",
    "source_sha256",
    "torch_version",
    "gather_backend",
    "record_shapes",
}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def normalize_aten(name):
    name = name.replace("aten.", "aten::", 1)
    if not name.startswith("aten::"):
        raise ValueError(f"Not an ATen API: {name}")
    # Overloads/shapes collapse; in-place APIs remain separate.
    return name.split(".", 1)[0]


def normalize_kernel(name):
    # Do not strip numeric compiler suffixes or C++ templates indiscriminately.
    name = re.sub(r"(_kernel)_kernel_(?:rank|device)_\d+$", r"\1", name.strip())
    return re.sub(r"_(?:rank|device)_\d+$", "", name)


def _duration(event):
    value = event.get("dur")
    if isinstance(value, float | int) and math.isfinite(value) and value >= 0:
        return float(value)
    return None


def _stamp(event):
    value = event.get("ts")
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def _ascend_events(events):
    """Adapt CANN hardware lanes and explicit torch_to_npu flow links.

    The raw file is unchanged. Derived launch points encode existing flow IDs;
    they are not timed operations. Overlap-analysis lanes are never kernels.
    """
    hardware = {
        e.get("pid")
        for e in events
        if e.get("ph") == "M"
        and e.get("name") == "process_name"
        and e.get("args", {}).get("name") == "Ascend Hardware"
    }
    if not hardware:
        return events
    devices = {
        e.get("pid"): str(e.get("args", {}).get("labels"))
        for e in events
        if e.get("pid") in hardware and e.get("name") == "process_labels"
    }
    starts, ends = defaultdict(list), defaultdict(list)
    for e in events:
        if e.get("cat") == "async_npu" and e.get("name") == "torch_to_npu":
            if e.get("ph") == "s":
                starts[str(e.get("id"))].append(e)
            elif e.get("ph") == "f":
                ends[str(e.get("id"))].append(e)
    destinations = defaultdict(list)
    launches = []
    for key, values in ends.items():
        if len(values) != 1 or len(starts[key]) != 1:
            continue
        end, start = values[0], starts[key][0]
        correlation = "cann-flow:" + key
        destinations[(end.get("pid"), end.get("tid"), end.get("ts"))].append(correlation)
        launches.append(
            {
                **start,
                "ph": "X",
                "dur": 0,
                "cat": "npu_runtime",
                "name": "coverage.derived_torch_to_npu",
                "args": {"correlation": correlation},
            }
        )
    adapted = []
    for e in events:
        if e.get("pid") not in hardware or e.get("ph") != "X":
            adapted.append(e)
            continue
        args = dict(e.get("args", {}))
        args["device"] = devices.get(e["pid"], "npu-pid:" + str(e["pid"]))
        task = str(args.get("Task Type", "")).upper()
        cat = (
            "npu_kernel"
            if task.startswith("KERNEL_")
            else ("memcpy" if task.startswith("MEMCPY") else "unrecognized_npu_task")
        )
        links = destinations.get((e.get("pid"), e.get("tid"), e.get("ts")), [])
        if len(links) == 1:
            args["correlation"] = links[0]
        adapted.append({**e, "cat": cat, "args": args})
    return adapted + launches


def _arg(event, *names):
    args = event.get("args", {})
    for name in names:
        if name in args:
            return str(args[name])
    return None


def _cpu_index(events):
    """Parent chains for nested host ranges, plus launch correlation indices."""
    threads = defaultdict(list)
    correlations = defaultdict(list)
    externals = defaultdict(list)
    for index, event in enumerate(events):
        cat = str(event.get("cat", "")).lower()
        if event.get("ph") != "X" or cat in DEVICE_CATEGORIES | MEMORY_CATEGORIES:
            continue
        if _stamp(event) is None or _duration(event) is None:
            continue
        threads[(event.get("pid"), event.get("tid"))].append(index)
        correlation = _arg(event, "correlation", "Correlation ID", "correlation_id")
        if correlation is not None:
            correlations[correlation].append(index)
        external = _arg(event, "External id", "External Id", "external_id")
        if external is not None and str(event.get("name", "")).startswith("aten::"):
            externals[external].append(index)
    parents = {}
    for indices in threads.values():
        stack = []
        for index in sorted(indices, key=lambda i: (_stamp(events[i]), -_duration(events[i]))):
            event = events[index]
            end = _stamp(event) + _duration(event)
            while stack:
                parent = events[stack[-1]]
                if _stamp(parent) <= _stamp(event) and end <= _stamp(parent) + _duration(parent):
                    break
                stack.pop()
            parents[index] = stack[-1] if stack else None
            stack.append(index)
    return parents, correlations, externals


def _ancestors(index, parents):
    result = []
    while index is not None:
        result.append(index)
        index = parents.get(index)
    return result


def parse_trace(payload, capture, *, msprof=None):
    """Chrome complete events in one measured window/rank; durations in us."""
    events = payload.get("traceEvents", []) if isinstance(payload, dict) else payload
    if not isinstance(events, list):
        raise ValueError("Expected Chrome traceEvents array")
    events = _ascend_events(events)
    # Kineto may mirror a host record_function on the device timeline. That
    # gpu_user_annotation is neither a second capture window nor a kernel.
    windows = [
        e
        for e in events
        if e.get("ph") == "X"
        and e.get("name") == WINDOW
        and e.get("cat") in {"user_annotation", "cpu_op"}
    ]
    if len(windows) != 1 or _stamp(windows[0]) is None or _duration(windows[0]) is None:
        raise ValueError("Expected one bounded measured-rollout window")
    window = windows[0]
    start, end = _stamp(window), _stamp(window) + _duration(window)
    parents, correlations, externals = _cpu_index(events)
    grouped = ascend.grouped_launches(events, parents, msprof, MARKER) if msprof else {}
    rows, excluded_memory, suspect = [], 0, []
    evidence = capture.get("jit_launch_evidence", {})
    for index, event in enumerate(events):
        if event.get("ph") != "X":
            continue
        cat = "npu_kernel" if index in grouped else str(event.get("cat", "")).lower()
        if cat in MEMORY_CATEGORIES:
            excluded_memory += 1
            continue
        if cat not in DEVICE_CATEGORIES:
            # Preserve the raw trace and refuse completeness for unknown device categories.
            if "device" in event.get("args", {}) and cat not in HOST_CATEGORIES:
                suspect.append(index)
            continue
        if cat == "communication" and _arg(event, "device") is None:
            # A generic communication range may be a CPU API duration. Do not
            # include it as device time without device identity.
            suspect.append(index)
            continue
        ts = _stamp(event)
        if ts is not None and not start <= ts <= end:
            continue
        duration = _duration(event)
        crossing = ts is None or (duration is not None and ts + duration > end + 1e-3)
        launch = None
        correlation = _arg(event, "correlation", "Correlation ID", "correlation_id")
        matches = correlations.get(correlation, [])
        if len(matches) == 1:
            launch = matches[0]
        if launch is None:
            external = _arg(event, "External id", "External Id", "external_id")
            matches = externals.get(external, [])
            if len(matches) == 1:
                launch = matches[0]
        chain = _ancestors(grouped.get(index, launch), parents)
        aten = next(
            (events[i] for i in chain if str(events[i].get("name", "")).startswith("aten::")), None
        )
        markers = [
            str(events[i].get("name", ""))[len(MARKER) :]
            for i in chain
            if str(events[i].get("name", "")).startswith(MARKER)
        ]
        raw = ascend.ADDMM if index in grouped else str(event.get("name") or "")
        proof = next(
            (
                key
                for key in markers
                if key in evidence
                and evidence[key].get("provider") == "flaggems"
                and evidence[key].get("source_sha256")
                and evidence[key].get("evidence_kind")
                in {"source_attested_jit_launch", "source_attested_cached_jit_launch"}
                # LibEntry pre-hooks can issue unrelated native kernels. Only
                # the named, attested JIT kernel is proof of FlagGems execution.
                and evidence[key].get("kernel_function")
                and re.match(re.escape(evidence[key]["kernel_function"]) + r"(?:_|$)", raw)
            ),
            None,
        )
        if index in grouped and (
            not proof or proof != markers[0] or evidence[proof]["kernel_function"] != raw
        ):
            suspect.append(index)
            continue
        normalized = normalize_kernel(raw) if raw else f"unattributed:event:{index}"
        if aten:
            kind, operator = "aten", normalize_aten(aten["name"])
        else:
            # Direct JIT launches have no ATen parent. Keep them separate from ATen coverage.
            kind = "triton" if proof else "unattributed"
            operator = "kernel::" + normalized
        rows.append(
            {
                "event_id": index,
                "operator_id": operator,
                "operator_kind": kind,
                "execution_operator": aten["name"] if aten else "",
                "kernel_name": raw,
                "normalized_kernel": normalized,
                "normalization_basis": "cann_task_jit"
                if index in grouped
                else ("aten_api" if aten else "exact_name_device_rank_suffix_only"),
                "compile_module": "",
                "device": _arg(event, "device") or str(event.get("pid")),
                "rank": capture["rank"],
                "duration_us": duration,
                "input_shapes": aten.get("args", {}).get("Input Dims", []) if aten else [],
                "provider": "flaggems" if proof else "unknown",
                "evidence": proof or "",
                "window_boundary_issue": crossing,
                "missing_kernel_name": not bool(raw),
            }
        )
    devices = sorted({r["device"] for r in rows})
    return rows, {
        "kernel_events": len(rows),
        "excluded_memory_events": excluded_memory,
        "observed_devices": devices,
        "timing_complete": bool(rows) and all(r["duration_us"] is not None for r in rows),
        "unrecognized_device_events": suspect,
        "device_capture_usable": bool(rows)
        and len(devices) == 1
        and not suspect
        and not any(r["window_boundary_issue"] or r["missing_kernel_name"] for r in rows),
    }


def matches_native(capture, device_type, contract):
    return (
        capture["mode"] == "native"
        and capture["rank"] == 0
        and capture["device_type"] == device_type
        and capture["contract"] == contract
    )


def verified_manifest(directory, *, native_for=None):
    directory = Path(directory)
    capture = json.loads((directory / "capture.json").read_text())
    if (
        not isinstance(capture, dict)
        or capture.get("schema") != "graphcast.inference_coverage_capture.v1"
    ):
        raise ValueError("Unsupported capture schema")
    if not capture.get("collection_finished") or not capture.get("model_finite"):
        raise ValueError("Incomplete/failed inference capture")
    if capture.get("performance_eligible") is not False or capture.get("execution") != "eager":
        raise ValueError("Expected a diagnostic-only eager capture")
    if not CONTRACT_KEYS.issubset(capture.get("contract", {})):
        raise ValueError("Capture is missing paired-run contract fields")
    # Compare small manifests before hashing multi-GB traces from older runs.
    if native_for is not None and not matches_native(
        capture, native_for["device_type"], native_for["contract"]
    ):
        return None
    trace = directory / capture["trace_file"]
    if trace.resolve().parent != directory.resolve() or sha256(trace) != capture["trace_sha256"]:
        raise ValueError("Trace location or SHA256 mismatch")
    return capture


def load_capture(directory):
    capture = verified_manifest(directory)
    trace = Path(directory) / capture["trace_file"]
    msprof = None
    if (
        capture["device_type"] == "npu"
        and capture["mode"] == "flagos"
        and "msprof_sha256" in capture
    ):
        msprof = Path(directory) / "msprof.db"
        if sha256(msprof) != capture["msprof_sha256"]:
            raise ValueError("CANN profiling database SHA256 mismatch")
    rows, audit = parse_trace(json.loads(trace.read_text()), capture, msprof=msprof)
    if msprof:
        audit["msprof_sha256"] = capture["msprof_sha256"]
        audit["cann_linked_addmm_events"] = sum(
            r["normalization_basis"] == "cann_task_jit" for r in rows
        )
    return capture, rows, audit


def _reviewed_evidence(record, root):
    evidence = record.get("evidence", {})
    if not evidence.get("description") or not evidence.get("path") or not evidence.get("sha256"):
        raise ValueError("Manual rules require a description and SHA256-bound evidence file")
    path = root / evidence["path"]
    if sha256(path) != evidence["sha256"]:
        raise ValueError("Manual evidence SHA256 mismatch")
    return "manual:" + evidence["sha256"]


def apply_rules(native, flagos, rules_path, captures):
    """Explicit human-reviewed normalizations/providers/fusions; never name guessing."""
    if rules_path is None:
        return []
    path = Path(rules_path)
    rules = json.loads(path.read_text())
    if rules.get("trace_sha256") != [c["trace_sha256"] for c in captures]:
        raise ValueError("Review rules must bind both exact trace hashes in Native/FlagOS order")
    seen = set()
    for rule in rules.get("kernels", []):
        side, kernel = rule["side"], rule["kernel_name"]
        if side not in {"native", "flagos"} or (side, kernel) in seen:
            raise ValueError("Invalid or duplicate kernel rule")
        seen.add((side, kernel))
        proof = _reviewed_evidence(rule, path.parent)
        selected = [
            r for r in (native if side == "native" else flagos) if r["kernel_name"] == kernel
        ]
        if not selected:
            raise ValueError("Review rule does not match a captured kernel")
        for row in selected:
            kind = rule.get("operator_kind", row["operator_kind"])
            if kind not in {
                "aten",
                "custom",
                "backend",
                "torch_compile",
                "communication",
                "triton",
                "unattributed",
            }:
                raise ValueError("Invalid reviewed operator kind")
            normalized = rule.get("normalized_kernel", row["normalized_kernel"])
            if not normalized:
                raise ValueError("Normalized kernel must not be empty")
            if kind == "aten":
                operator = normalize_aten(rule.get("execution_operator", row["execution_operator"]))
            elif kind == "torch_compile":
                module = rule.get("compile_module")
                if not module:
                    raise ValueError("Inference compile kernels require compile_module")
                operator = f"compile::{module}::{normalized}"
            elif kind == "communication":
                api = rule.get("execution_operator")
                if not api:
                    raise ValueError("Communication identity requires API + kernel")
                operator = f"communication::{api}::{normalized}"
            else:
                operator = "kernel::" + normalized
            provider = rule.get("provider", row["provider"])
            if provider not in PROVIDERS | {"native", "unknown"}:
                raise ValueError("Invalid reviewed provider")
            if side == "native" and provider in PROVIDERS:
                raise ValueError("Native denominator must not load a FlagOS provider")
            row.update(
                operator_kind=kind,
                operator_id=operator,
                normalized_kernel=normalized,
                provider=provider,
                evidence=proof,
                normalization_basis="reviewed_exact_rule",
                compile_module=rule.get("compile_module", ""),
            )
    mappings = []
    denominator = {r["operator_id"] for r in native}
    for fusion in rules.get("fusions", []):
        proof = _reviewed_evidence(fusion, path.parent)
        selected = [r for r in flagos if r["kernel_name"] == fusion["kernel_name"]]
        if not selected or any(r["provider"] != "flaggems" for r in selected):
            raise ValueError("Fusion requires verified FlagGems kernel provenance")
        targets = set(fusion["baseline_operator_ids"])
        if not targets or not targets.issubset(denominator):
            raise ValueError("Fusion targets must exist in the Native denominator")
        mappings.append(
            {
                "kernel_name": fusion["kernel_name"],
                "baseline_operator_ids": sorted(targets),
                "evidence": proof,
            }
        )
    return mappings


def aggregate(rows):
    """Each device kernel contributes once; CPU inclusive timings are not summed."""
    groups = {}
    time_valid = bool(rows) and all(r["duration_us"] is not None for r in rows)
    total = sum(r["duration_us"] for r in rows) if time_valid else None
    for row in rows:
        key = tuple(
            row[k]
            for k in ("operator_id", "operator_kind", "kernel_name", "provider", "device", "rank")
        )
        if key not in groups:
            groups[key] = {
                k: row[k]
                for k in row
                if k
                not in {
                    "event_id",
                    "duration_us",
                    "input_shapes",
                    "window_boundary_issue",
                    "missing_kernel_name",
                }
            }
            groups[key].update(count=0, kernel_time_us=0.0, input_shapes=set(), evidence=set())
        current = groups[key]
        current["count"] += 1
        if row["duration_us"] is None:
            current["kernel_time_us"] = None
        elif current["kernel_time_us"] is not None:
            current["kernel_time_us"] += row["duration_us"]
        current["input_shapes"].add(json.dumps(row["input_shapes"], sort_keys=True))
        if row["evidence"]:
            current["evidence"].add(row["evidence"])
    result = []
    for key in sorted(groups):
        row = groups[key]
        value = (
            100 * row["kernel_time_us"] / total
            if total and row["kernel_time_us"] is not None
            else None
        )
        row["kernel_time_percent_raw"] = value
        row["kernel_time_percent(%)"] = (
            "unavailable" if value is None else "<0.01" if 0 < value < 0.01 else f"{value:.2f}"
        )
        row["input_shapes"] = sorted(row["input_shapes"])
        row["evidence"] = sorted(row["evidence"])
        result.append(row)
    return result, total


COUNTING_BASIS = "Native device operator types with verified FlagGems presence or reviewed replacement; mixed counted once"
TYPE_METRICS = (
    "denominator_count",
    "presence_type_count",
    "covered_type_count",
    "partial_type_count",
    "coverage_percent",
    "presence_coverage_percent",
    "full_coverage_percent",
)


def type_coverage(details):
    """One row per Native type. A mixed type contributes once to the primary score."""
    total = len(details)
    hits = sum(row["type_presence_hit"] for row in details)
    full = sum(row["status"] == "covered" for row in details)
    percent = 100 * hits / total if total else None
    return {
        "denominator_count": total,
        "presence_type_count": hits,
        "covered_type_count": full,
        "partial_type_count": hits - full,
        "coverage_percent": percent,
        "presence_coverage_percent": percent,
        "full_coverage_percent": 100 * full / total if total else None,
        "undetermined_type_count": sum(row["status"] == "undetermined" for row in details),
        "uncovered_type_count": sum(row["status"] == "uncovered" for row in details),
    }


def coverage_passed(metrics, *, unassigned_native=0):
    # Training also checks the lower bound if each unresolved event is a new Native type.
    return 5 * metrics["presence_type_count"] > 4 * (
        metrics["denominator_count"] + unassigned_native
    )


def compare(native, flagos, fusions=()):
    denominator = {r["operator_id"] for r in native}
    by_op = defaultdict(list)
    fusion_kernels = {m["kernel_name"] for m in fusions}
    for row in flagos:
        if row["kernel_name"] not in fusion_kernels:
            by_op[row["operator_id"]].append(row)
    mapped = defaultdict(list)
    for mapping in fusions:
        for target in mapping["baseline_operator_ids"]:
            mapped[target].append(mapping["evidence"])
    details = []
    for operator in sorted(denominator):
        rows = by_op[operator]
        covered = [r for r in rows if r["provider"] == "flaggems"]
        uncertain = [r for r in rows if r["provider"] != "flaggems"]
        hit = bool(covered or mapped[operator])
        status = (
            "covered"
            if hit
            else "uncovered"
            if rows and all(r["provider"] == "native" for r in rows)
            else "undetermined"
        )
        if hit and uncertain:
            status = "partial"
        details.append(
            {
                "operator_id": operator,
                "status": status,
                "type_presence_hit": hit,
                "observed_kernel_events": len(rows),
                "flagos_kernel_events": len(covered),
                "evidence": sorted({r["evidence"] for r in covered} | set(mapped[operator])),
            }
        )
    summary = {
        **type_coverage(details),
        "core_target_hits": sum(
            d["type_presence_hit"] and d["operator_id"] in CORE_OPS for d in details
        ),
        "core_target_count": 7,
        "core_targets_absent_from_baseline": sorted(CORE_OPS - denominator),
        "candidate_only_operator_ids": sorted({r["operator_id"] for r in flagos} - denominator),
        "counting_basis": COUNTING_BASIS,
    }
    return summary, details


def _write_csv(path, rows):
    with path.open("x", newline="") as stream:
        if not rows:
            return
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    k: json.dumps(v, ensure_ascii=False) if isinstance(v, list | dict) else v
                    for k, v in row.items()
                }
            )


def build_report(native_dir, flagos_dir, output_dir, *, rules=None):
    a, native, native_audit = load_capture(native_dir)
    b, flagos, flagos_audit = load_capture(flagos_dir)
    if a["mode"] != "native" or b["mode"] != "flagos":
        raise ValueError("Expected Native denominator and FlagOS candidate, in that order")
    if (
        a["contract"] != b["contract"]
        or a["rank"] != b["rank"]
        or a["device_type"] != b["device_type"]
    ):
        raise ValueError(
            "Paired captures differ in workload/source/precision/platform/rank contract"
        )
    if any(r["provider"] in PROVIDERS for r in native):
        raise ValueError("Native trace contains FlagOS JIT launch evidence")
    if (
        a["device_type"] == "npu"
        and a["contract"]["execution_profile"].get("index_add_execution") == "inline"
    ):
        ascend.align_index_add(native, flagos)
    fusions = apply_rules(native, flagos, rules, [a, b])
    summary, details = compare(native, flagos, fusions)
    eligible = native_audit["device_capture_usable"] and flagos_audit["device_capture_usable"]
    if not eligible:
        summary["coverage_percent"] = summary["presence_coverage_percent"] = summary[
            "full_coverage_percent"
        ] = None
    unassigned = sorted(
        {r["kernel_name"] for r in native + flagos if r["operator_kind"] == "unattributed"}
    )
    contract = a["contract"]
    formal_window = (
        contract["steps"],
        contract["step_hours"],
        contract["warmup_calls"],
        contract["precision"],
    ) == (40, 6, 3, "tf32")
    verified = (
        eligible
        and not unassigned
        and a["device_type"] != "cpu"
        and bool(summary["denominator_count"])
        and formal_window
    )
    native_table, native_time = aggregate(native)
    flagos_table, flagos_time = aggregate(flagos)
    summary.update(
        schema="graphcast.inference_operator_coverage.v3",
        contract=a["contract"],
        device_capture_usable=eligible,
        status="diagnostic_only" if eligible else "incomplete_device_capture",
        unattributed_kernels=unassigned,
        coverage_passed=coverage_passed(summary) if verified else None,
        formal_rollout_window=formal_window,
        acceptance_status="evaluated" if verified else "pending_comparable_device_evidence",
        performance_eligible=False,
        native_kernel_time_us=native_time,
        flagos_kernel_time_us=flagos_time,
        native_capture_audit=native_audit,
        flagos_capture_audit=flagos_audit,
        native_trace_sha256=a["trace_sha256"],
        flagos_trace_sha256=b["trace_sha256"],
        review_rules_sha256=sha256(rules) if rules else None,
        provenance={
            "native_runtime": a["runtime"],
            "flagos_runtime": b["runtime"],
            "jit_launch_evidence": b.get("jit_launch_evidence", {}),
        },
    )
    output = write_coverage(output_dir, summary, details)
    _write_csv(output / "native_operator_list.csv", native_table)
    _write_csv(output / "flagos_operator_list.csv", flagos_table)
    (output / "fusion_mapping.json").write_text(json.dumps(fusions, indent=2) + "\n")
    return summary


def write_coverage(output_dir, summary, details):
    """Store the same primary files for both tasks, without changing how they score."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=False)
    _write_csv(output / "coverage_mapping.csv", details)
    (output / "coverage_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    return output


def write_retest_summary(output, **result):
    result["coverage_summary_sha256"] = sha256(output / "coverage/coverage_summary.json")
    with (output / "summary.json").open("x") as stream:
        stream.write(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result
