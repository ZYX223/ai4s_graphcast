#!/usr/bin/env python3
"""Compare two GenCast Zarr predictions with the GraphCast 5% rule.

The GraphCast rule is applied independently at each requested forecast lead:

  mean(abs(candidate - reference)) / mean(abs(reference)) * 100

It is evaluated for six atmospheric variables at thirteen pressure levels.  A
lead passes only when both the unweighted mean of its 78 percentages and its
geopotential 500 hPa percentage are strictly less than five percent.  Forecast
leads are never averaged together.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import sys
from datetime import datetime, timezone
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import xarray as xr

SCHEMA = "gencast.graphcast5_comparison.v1"
THRESHOLD_PERCENT = 5.0
DEFAULT_REFERENCE_LABEL = "H100"
DEFAULT_CANDIDATE_LABEL = "BW1100"
DEFAULT_LEAD_HOURS = tuple(range(12, 361, 12))
LEVELS_HPA = (50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000)
VARIABLES = {
    "u_component_of_wind": "U",
    "v_component_of_wind": "V",
    "geopotential": "P",
    "temperature": "T",
    "specific_humidity": "Q",
    "vertical_velocity": "W",
}


class ComparisonError(ValueError):
    """Raised when two prediction stores do not satisfy the comparison contract."""


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--reference-zarr", type=Path, required=True, help="reference prediction.zarr"
    )
    parser.add_argument(
        "--candidate-zarr", type=Path, required=True, help="candidate prediction.zarr"
    )
    parser.add_argument(
        "--reference-label",
        default=DEFAULT_REFERENCE_LABEL,
        help=f"reference platform label used in reports; default: {DEFAULT_REFERENCE_LABEL}",
    )
    parser.add_argument(
        "--candidate-label",
        default=DEFAULT_CANDIDATE_LABEL,
        help=f"candidate platform label used in reports; default: {DEFAULT_CANDIDATE_LABEL}",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--lead-hours",
        default=",".join(str(value) for value in DEFAULT_LEAD_HOURS),
        help="comma-separated physical forecast leads; default: all 30 leads from 12 to 360 hours",
    )
    parser.add_argument(
        "--threshold-percent",
        type=float,
        default=THRESHOLD_PERCENT,
        help="strict upper bound for both overall and Z500 percentages",
    )
    return parser.parse_args(argv)


def normalize_platform_label(value: str, option: str) -> str:
    label = value.strip()
    if not label:
        raise ComparisonError(f"{option} must not be empty")
    if "\n" in label or "\r" in label:
        raise ComparisonError(f"{option} must be a single line")
    return label


def labeled_metric(reference_label: str, candidate_label: str) -> str:
    return (
        f"mean(abs({candidate_label}-{reference_label})) / "
        f"mean(abs({reference_label})) * 100"
    )


def parse_lead_hours(value: str) -> tuple[int, ...]:
    try:
        leads = tuple(int(item.strip()) for item in value.split(",") if item.strip())
    except ValueError as error:
        raise ComparisonError(f"invalid --lead-hours value: {value!r}") from error
    if not leads or any(lead <= 0 for lead in leads):
        raise ComparisonError("lead hours must contain positive integers")
    if len(set(leads)) != len(leads):
        raise ComparisonError("lead hours must be unique")
    return leads


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def zarr_metadata(path: Path) -> dict[str, Any]:
    metadata_path = path / ".zmetadata"
    if not metadata_path.is_file():
        raise ComparisonError(f"consolidated Zarr metadata is missing: {metadata_path}")
    return {
        "path": str(path.resolve()),
        "consolidated_metadata": str(metadata_path.resolve()),
        "consolidated_metadata_sha256": sha256(metadata_path),
        "consolidated_metadata_bytes": metadata_path.stat().st_size,
    }


def open_prediction(path: Path) -> xr.Dataset:
    if not path.is_dir():
        raise ComparisonError(f"prediction Zarr directory does not exist: {path}")
    try:
        return xr.open_zarr(path, consolidated=True)
    except Exception as error:  # xarray/zarr expose several backend exception types.
        raise ComparisonError(f"cannot open prediction Zarr {path}: {error}") from error


def _time_values_to_hours(coordinate: xr.DataArray) -> np.ndarray:
    values = np.asarray(coordinate.values)
    if np.issubdtype(values.dtype, np.timedelta64):
        hours = values / np.timedelta64(1, "h")
    elif np.issubdtype(values.dtype, np.number):
        units = str(coordinate.attrs.get("units", "")).lower().strip()
        factors = {
            "hours": 1.0,
            "hour": 1.0,
            "h": 1.0,
            "seconds": 1.0 / 3600.0,
            "second": 1.0 / 3600.0,
            "s": 1.0 / 3600.0,
        }
        if units not in factors:
            raise ComparisonError(
                f"numeric time coordinate requires hours or seconds units, got {units!r}"
            )
        hours = values.astype(np.float64) * factors[units]
    else:
        raise ComparisonError(f"unsupported time coordinate dtype: {values.dtype}")
    hours = np.asarray(hours, dtype=np.float64).reshape(-1)
    if not np.isfinite(hours).all():
        raise ComparisonError("time coordinate contains non-finite values")
    return hours


def lead_indices(
    dataset: xr.Dataset, requested: Sequence[int], label: str
) -> dict[int, int]:
    if "time" not in dataset.coords:
        raise ComparisonError(f"{label} has no time coordinate")
    hours = _time_values_to_hours(dataset.coords["time"])
    if hours.size != int(dataset.sizes.get("time", -1)):
        raise ComparisonError(
            f"{label} time coordinate size differs from its time dimension"
        )
    if len(np.unique(hours)) != hours.size:
        raise ComparisonError(f"{label} contains duplicate forecast leads")
    result: dict[int, int] = {}
    for lead in requested:
        matches = np.flatnonzero(np.isclose(hours, lead, atol=1.0e-9, rtol=0.0))
        if matches.size != 1:
            raise ComparisonError(
                f"{label} must contain exactly one +{lead}h forecast, found {matches.size}"
            )
        result[lead] = int(matches[0])
    return result


def _coordinate_values(dataset: xr.Dataset, name: str, label: str) -> np.ndarray:
    if name not in dataset.coords:
        raise ComparisonError(f"{label} is missing coordinate {name!r}")
    values = np.asarray(dataset.coords[name].values)
    if values.size == 0:
        raise ComparisonError(f"{label} coordinate {name!r} is empty")
    return values


def _compare_numeric_coordinate(
    reference: xr.Dataset,
    candidate: xr.Dataset,
    name: str,
    *,
    expected: Sequence[int] | None = None,
    atol: float = 1.0e-6,
) -> None:
    ref = _coordinate_values(reference, name, "reference")
    cand = _coordinate_values(candidate, name, "candidate")
    if ref.shape != cand.shape or not np.allclose(ref, cand, atol=atol, rtol=0.0):
        raise ComparisonError(
            f"coordinate {name!r} differs between reference and candidate"
        )
    if expected is not None:
        expected_values = np.asarray(expected, dtype=np.float64)
        if ref.shape != expected_values.shape or not np.allclose(
            ref.astype(np.float64), expected_values, atol=atol, rtol=0.0
        ):
            raise ComparisonError(
                f"coordinate {name!r} does not equal the required values"
            )


def validate_layout(reference: xr.Dataset, candidate: xr.Dataset) -> None:
    _compare_numeric_coordinate(reference, candidate, "lat")
    _compare_numeric_coordinate(reference, candidate, "lon")
    _compare_numeric_coordinate(
        reference, candidate, "level", expected=LEVELS_HPA, atol=0.0
    )

    for label, dataset in (("reference", reference), ("candidate", candidate)):
        for singleton in ("sample", "batch"):
            if singleton in dataset.sizes and dataset.sizes[singleton] != 1:
                raise ComparisonError(
                    f"{label} {singleton!r} dimension must have size 1, got {dataset.sizes[singleton]}"
                )
        for name in VARIABLES:
            if name not in dataset.data_vars:
                raise ComparisonError(f"{label} is missing required variable {name!r}")
            variable = dataset[name]
            required_dims = {"time", "level", "lat", "lon"}
            missing = required_dims - set(variable.dims)
            if missing:
                raise ComparisonError(
                    f"{label}/{name} is missing dimensions {sorted(missing)}"
                )

    for name in VARIABLES:
        ref_units = reference[name].attrs.get("units")
        cand_units = candidate[name].attrs.get("units")
        if ref_units != cand_units:
            raise ComparisonError(
                f"variable {name!r} units differ: reference={ref_units!r}, candidate={cand_units!r}"
            )


def _select_field(dataset: xr.Dataset, name: str, time_index: int) -> np.ndarray:
    array = dataset[name]
    selectors: dict[str, int] = {"time": time_index}
    for dimension in ("sample", "batch"):
        if dimension in array.dims:
            selectors[dimension] = 0
    selected = array.isel(selectors, drop=True)
    remaining = set(selected.dims)
    expected = {"level", "lat", "lon"}
    if remaining != expected:
        raise ComparisonError(
            f"{name!r} has unsupported dimensions after selection: {selected.dims}"
        )
    values = np.asarray(selected.transpose("level", "lat", "lon").values)
    expected_shape = (len(LEVELS_HPA), dataset.sizes["lat"], dataset.sizes["lon"])
    if values.shape != expected_shape:
        raise ComparisonError(
            f"{name!r} has shape {values.shape}, expected {expected_shape} after selection"
        )
    return values


def _datetime_for_lead(dataset: xr.Dataset, time_index: int) -> str | None:
    if "datetime" not in dataset.coords:
        return None
    coordinate = dataset.coords["datetime"]
    selectors: dict[str, int] = {}
    if "time" in coordinate.dims:
        selectors["time"] = time_index
    if "batch" in coordinate.dims:
        selectors["batch"] = 0
    if "sample" in coordinate.dims:
        selectors["sample"] = 0
    values = np.asarray(coordinate.isel(selectors, drop=True).values).reshape(-1)
    if values.size != 1:
        raise ComparisonError(
            "datetime coordinate does not resolve to one value per forecast lead"
        )
    return str(values[0])


def _metrics(reference: np.ndarray, candidate: np.ndarray) -> dict[str, float | int]:
    ref = np.asarray(reference, dtype=np.float64)
    cand = np.asarray(candidate, dtype=np.float64)
    if ref.shape != cand.shape:
        raise ComparisonError(f"field shapes differ: {ref.shape} vs {cand.shape}")
    if not np.isfinite(ref).all() or not np.isfinite(cand).all():
        raise ComparisonError("required atmospheric field contains NaN or Inf")
    difference = cand - ref
    absolute = np.abs(difference)
    denominator = float(np.mean(np.abs(ref)))
    if not math.isfinite(denominator) or denominator <= 0.0:
        raise ComparisonError("reference mean absolute value is zero or non-finite")
    mae = float(np.mean(absolute))
    sum_sq_difference = float(np.sum(np.square(difference), dtype=np.float64))
    sum_sq_reference = float(np.sum(np.square(ref), dtype=np.float64))
    relative_l2 = (
        math.sqrt(sum_sq_difference) / math.sqrt(sum_sq_reference)
        if sum_sq_reference > 0.0
        else math.inf
    )
    return {
        "values": int(ref.size),
        "reference_mean_abs": denominator,
        "mae": mae,
        "rmse": float(math.sqrt(sum_sq_difference / ref.size)),
        "max_abs": float(np.max(absolute)),
        "bias": float(np.mean(difference)),
        "relative_l2": float(relative_l2),
        "relative_error_percent": float(mae / denominator * 100.0),
    }


def compare(
    reference: xr.Dataset,
    candidate: xr.Dataset,
    *,
    leads: Sequence[int],
    threshold_percent: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    validate_layout(reference, candidate)
    ref_indices = lead_indices(reference, leads, "reference")
    cand_indices = lead_indices(candidate, leads, "candidate")
    details: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []

    for lead in leads:
        ref_datetime = _datetime_for_lead(reference, ref_indices[lead])
        cand_datetime = _datetime_for_lead(candidate, cand_indices[lead])
        if ref_datetime != cand_datetime:
            raise ComparisonError(
                f"forecast datetime differs at +{lead}h: {ref_datetime!r} vs {cand_datetime!r}"
            )
        lead_rows: list[dict[str, Any]] = []
        for name, label in VARIABLES.items():
            ref_values = _select_field(reference, name, ref_indices[lead])
            cand_values = _select_field(candidate, name, cand_indices[lead])
            for level_index, level in enumerate(LEVELS_HPA):
                row: dict[str, Any] = {
                    "lead_hours": lead,
                    "valid_datetime": ref_datetime,
                    "variable": name,
                    "label": label,
                    "level_hpa": level,
                    **_metrics(ref_values[level_index], cand_values[level_index]),
                }
                row["under_threshold"] = (
                    row["relative_error_percent"] < threshold_percent
                )
                lead_rows.append(row)
        if len(lead_rows) != len(VARIABLES) * len(LEVELS_HPA):
            raise AssertionError("internal error: expected 78 rows per forecast lead")
        overall = float(np.mean([row["relative_error_percent"] for row in lead_rows]))
        z500 = next(
            row
            for row in lead_rows
            if row["variable"] == "geopotential" and row["level_hpa"] == 500
        )
        worst = max(lead_rows, key=lambda row: row["relative_error_percent"])
        summaries.append(
            {
                "lead_hours": lead,
                "valid_datetime": ref_datetime,
                "overall_mean_percent": overall,
                "z500_percent": z500["relative_error_percent"],
                "metrics_within_limits": (
                    overall < threshold_percent
                    and z500["relative_error_percent"] < threshold_percent
                ),
                "worst_layer": {
                    key: worst[key]
                    for key in (
                        "variable",
                        "label",
                        "level_hpa",
                        "relative_error_percent",
                        "mae",
                        "rmse",
                        "max_abs",
                        "relative_l2",
                    )
                },
            }
        )
        details.extend(lead_rows)
    return details, summaries


def write_csv(path: Path, details: Iterable[Mapping[str, Any]]) -> None:
    rows = list(details)
    columns = (
        "lead_hours",
        "valid_datetime",
        "variable",
        "label",
        "level_hpa",
        "values",
        "reference_mean_abs",
        "mae",
        "rmse",
        "max_abs",
        "bias",
        "relative_l2",
        "relative_error_percent",
        "under_threshold",
    )
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def markdown_report(report: Mapping[str, Any]) -> str:
    methodology = report["methodology"]
    reference_label = report["reference"].get("label", DEFAULT_REFERENCE_LABEL)
    candidate_label = report["candidate"].get("label", DEFAULT_CANDIDATE_LABEL)
    metric = labeled_metric(reference_label, candidate_label)
    lines = [
        f"# GenCast {reference_label} 与 {candidate_label} GraphCast 5% 口径核验",
        "",
        f"- 状态：`{'PASS' if report['acceptance_passed'] else 'FAIL'}`",
        f"- {reference_label}参考：`{report['reference']['path']}`",
        f"- {candidate_label}候选：`{report['candidate']['path']}`",
        f"- 时效：`{report['lead_hours']}`",
        f"- 阈值：总体与Z500均严格小于 `{methodology['threshold_percent']}%`",
        f"- 明细：`{report['detail_records']}` 条（每个时效78条）",
        "",
        "## 方法",
        "",
        "每个高空变量、每个气压层使用：",
        "",
        f"`{metric}`",
        "",
        "六个高空变量乘十三层的78个百分数等权平均得到该时效的总体值；",
        "每个时效单独判定，不跨时效平均。全部请求时效均通过时，整组核验通过。",
        "RMSE、最大绝对误差和相对L2仅作为辅助诊断。",
        "",
        "## 分时效结果",
        "",
        "| 时效 | 总体/% | Z500/% | 最差变量层 | 最差值/% | 判定 |",
        "|---:|---:|---:|---|---:|:---:|",
    ]
    for item in report["leads"]:
        worst = item["worst_layer"]
        lines.append(
            f"| +{item['lead_hours']}h | {item['overall_mean_percent']:.8g} | "
            f"{item['z500_percent']:.8g} | {worst['variable']}@{worst['level_hpa']}hPa | "
            f"{worst['relative_error_percent']:.8g} | "
            f"{'PASS' if item['metrics_within_limits'] else 'FAIL'} |"
        )
    lines.extend(
        [
            "",
            "## 输出",
            "",
            "- `summary.json`：方法、输入绑定、每时效汇总和最终判定。",
            "- `details.csv`：逐时效、逐变量、逐气压层的完整指标。",
            "- `REPORT.md`：本报告。",
            "",
        ]
    )
    return "\n".join(lines)


def run(args: argparse.Namespace) -> int:
    leads = parse_lead_hours(args.lead_hours)
    reference_label = normalize_platform_label(
        args.reference_label, "--reference-label"
    )
    candidate_label = normalize_platform_label(
        args.candidate_label, "--candidate-label"
    )
    if not math.isfinite(args.threshold_percent) or args.threshold_percent <= 0.0:
        raise ComparisonError("threshold percent must be finite and positive")
    output_dir = args.output_dir.resolve()
    if output_dir.exists():
        raise ComparisonError(f"output directory already exists: {output_dir}")

    reference_path = args.reference_zarr.resolve()
    candidate_path = args.candidate_zarr.resolve()
    reference_info = zarr_metadata(reference_path)
    candidate_info = zarr_metadata(candidate_path)
    reference_info["label"] = reference_label
    candidate_info["label"] = candidate_label
    with open_prediction(reference_path) as reference, open_prediction(
        candidate_path
    ) as candidate:
        details, summaries = compare(
            reference,
            candidate,
            leads=leads,
            threshold_percent=args.threshold_percent,
        )

    acceptance_passed = all(item["metrics_within_limits"] for item in summaries)
    report: dict[str, Any] = {
        "schema": SCHEMA,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "passed" if acceptance_passed else "failed",
        "acceptance_passed": acceptance_passed,
        "reference": reference_info,
        "candidate": candidate_info,
        "lead_hours": list(leads),
        "variables": list(VARIABLES),
        "pressure_levels_hpa": list(LEVELS_HPA),
        "detail_records": len(details),
        "methodology": {
            "threshold_percent": args.threshold_percent,
            "comparison": "strict_less_than",
            "metric": "mean(abs(candidate-reference))/mean(abs(reference))*100",
            "metric_with_labels": labeled_metric(reference_label, candidate_label),
            "spatial_weight": "uniform",
            "aggregation": "equal_mean_of_78_variable_level_percentages_per_lead",
            "gates": "overall_and_geopotential_500hpa_for_every_requested_lead",
            "lead_aggregation": "none",
            "weather_skill": "not_evaluated",
        },
        "leads": summaries,
    }

    output_dir.mkdir(parents=True, exist_ok=False)
    write_csv(output_dir / "details.csv", details)
    report["details_csv_sha256"] = sha256(output_dir / "details.csv")
    (output_dir / "summary.json").write_text(
        json.dumps(
            report, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False
        )
        + "\n",
        encoding="utf-8",
    )
    (output_dir / "REPORT.md").write_text(markdown_report(report), encoding="utf-8")
    print(
        json.dumps(
            {
                "status": report["status"],
                "acceptance_passed": acceptance_passed,
                "detail_records": len(details),
                "output_dir": str(output_dir),
            },
            ensure_ascii=False,
        )
    )
    return 0 if acceptance_passed else 1


def main(argv: Sequence[str] | None = None) -> int:
    try:
        return run(parse_args(argv))
    except (ComparisonError, OSError, KeyError, TypeError) as error:
        print(f"comparison input/output error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
