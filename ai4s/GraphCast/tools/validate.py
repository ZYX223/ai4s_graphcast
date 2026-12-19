#!/usr/bin/env python3
"""Check GraphCast assets and environments, or evaluate existing runs offline."""

import argparse
import importlib
import json
import os
import platform
import subprocess
import sys
from contextlib import redirect_stdout
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [
    str(ROOT / p) for p in (".", "scripts", "scripts/training", "src", "src/graphcast_compat")
]
from operator_coverage import sha256  # noqa: E402
from operator_release import matches_pin, release_identity  # noqa: E402
from platforms.common import CATALOG, PLATFORMS, mfu_peak  # noqa: E402

from scripts.inference import summarize_retest as forecast  # noqa: E402
from scripts.training import diagnose_training_loss as loss  # noqa: E402
from scripts.training.epoch_reporting import formal_performance  # noqa: E402
from scripts.training.matrix_diagnostics import read_declared_segments  # noqa: E402
from tools.prepare_operator_sources import preview  # noqa: E402

ASSETS = ROOT / "configs/assets"
MODELS = {PLATFORMS[spec["platform"]].vendor: name for name, spec in CATALOG["models"].items()}


def read(path):
    return json.loads(path.read_bytes())


def write(path, result):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


def environment(args):
    plan = preview(args.task, ["--settings", str(args.settings)])
    release = plan["operator_release"]
    if not plan["hardware_model"]:
        raise ValueError("select an exact hardware model in the settings file")
    env = plan.get("reference_environment") or {}
    source = release.get("public_sources")
    result = {
        "platform": plan["hardware_model"],
        "backend": release["backend"],
        "image": env.get("image"),
        "source_verification": release.get("source_verification"),
        "commit": source and source["commit"],
    }
    if args.dry_run:
        return dict(result, status="planned", expected=env)
    if source and release["source_verification"] != "verified":
        raise ValueError("prepare the pinned FlagGems source directory first")

    os.environ.update(plan["environment"])
    versions = env.get("versions", {})
    expected = {**env.get("packages", {}), **versions}
    actual = {
        name: metadata.version(name)
        for name in expected
        if not (name == "triton" and "flagtree" in versions)
    }
    modules = {}
    for name in sorted({"torch", *versions} - {"flagtree"}):
        module = importlib.import_module(name)
        modules[name] = {"version": str(module.__version__), "path": module.__file__}
    if "flagtree" in versions:
        actual["triton"] = modules["triton"]["version"]
    if env:
        expected["python"] = env["python"]
        actual["python"] = platform.python_version()
    for name, value in modules.items():
        if name in versions:
            expected[name + ".import"] = env.get("imported_versions", {}).get(name, versions[name])
            actual[name + ".import"] = value["version"]
    if source:
        from training.training_profile import import_verified_flaggems

        gems, _ = import_verified_flaggems(release["source_root"], "unexpected FlagGems import")
        result["flaggems"] = gems.__file__
    differences = {
        k: {"expected": v, "actual": actual[k]} for k, v in expected.items() if actual[k] != v
    }
    return dict(result, modules=modules, differences=differences, passed=not differences)


def machine_files(settings, manifest, dry_run):
    from inference.launch_inference import ROLLOUT_FIELDS
    from launch_settings import machine_settings, read_path_config

    config = machine_settings(argparse.Namespace(settings=settings, platform=None))
    case = read_path_config(config["inference_case_file"], ROLLOUT_FIELDS)
    corpus = Path(config["corpus"])
    for name in manifest:
        folder, _, filename = name.partition("/")
        if folder == "corpora":
            yield name, corpus
        elif folder == "official_era5":
            if dry_run:
                yield name, corpus.parent.parent / name
            else:
                (shard,) = read(corpus)["shards"]
                yield name, corpus.parent / shard["path"]
        elif folder == "stats":
            yield name, Path(config["stats_dir"]) / filename
        elif folder == "inference":
            yield name, Path(case[Path(filename).stem])
        elif name == "weights.pt":
            for path in dict.fromkeys((config["initial_checkpoint"], config["inference_weights"])):
                yield name, Path(path)


def verify(path, entry):
    if path.stat().st_size != entry["size"]:
        raise ValueError(f"size mismatch: {path}")
    if sha256(path) != entry["sha256"]:
        raise ValueError(f"SHA-256 mismatch: {path}")


def inputs(args):
    if not (args.data or args.reference or args.settings):
        raise ValueError("provide --data, --settings or --reference")
    files = []
    if args.data or args.settings:
        manifest = read(ASSETS / "inputs.json")
        paths = (
            machine_files(args.settings, manifest, args.dry_run)
            if args.settings
            else ((name, args.data / name) for name in manifest)
        )
        files.extend((path, manifest[key]) for key, path in paths)
    if args.reference:
        files.extend(
            (args.reference / key, entry) for key, entry in read(ASSETS / "h100.json").items()
        )
    if not args.dry_run:
        for path, entry in files:
            verify(path, entry)
    return {
        "files": [str(path) for path, _ in files],
        "count": len(files),
        "status": "planned" if args.dry_run else "verified",
    }


def registration(runtime):
    # Install prefixes can differ between the timing and profiling containers.
    root = runtime["flaggems_source_root"].rstrip("/") + "/"
    sources = {
        name: {**entry, "file": (entry["file"] or "").removeprefix(root)}
        for name, entry in runtime["operator_sources"].items()
    }
    return {
        "backend": runtime["backend"],
        "versions": runtime["versions"],
        "operator_sources": sources,
        "training_requested_ops": set(runtime["training_requested_ops"]),
        "flaggems_registered_ops": set(runtime["flaggems_registered_ops"]),
    }


def check_registration(timed, profiled, rows, release):
    identity = release_identity(release)
    if timed.get("operator_identity") != identity or profiled.get("operator_identity") != identity:
        raise ValueError("training and coverage require matching source and operator identities")
    if not matches_pin(identity, release["public_sources"]["key"]):
        raise ValueError("training and coverage require the pinned FlagGems release")
    if (
        timed["resolved_precision"] != profiled["resolved_precision"]
        or timed["corpus_index_sha256"] != profiled["corpus_index_sha256"]
        or loss.source_context(timed) != loss.source_context(profiled)
    ):
        raise ValueError("training and coverage differ in inputs, precision or execution policy")
    expected = registration(timed["runtime_by_rank"][0]["runtime"])
    runtimes = [profiled["runtime_by_rank"][0]["runtime"]]
    runtimes.extend(row["flagos_replacement"]["runtime"] for row in rows)
    for runtime in runtimes:
        for key, value in registration(runtime).items():
            if value != expected[key]:
                raise ValueError(f"training and coverage differ in {key}")


def training(args):
    ref = loss.load_h100_reference()
    baseline = args.reference / "training/loss"
    diagnostic = loss.compare_losses(
        args.run,
        baseline,
        start_step=ref["start_step"],
        end_step=ref["end_step"],
        threshold=ref["threshold_percent"],
        h100_reference=True,
    )
    start = read(args.run / "metrics/segment_00000001.start.json")
    backend = start["runtime_by_rank"][0]["runtime"]["backend"]
    model = MODELS[backend]
    factorized = start["resume_contract"].get("mesh_edge_input_projection") == "factorized"
    rows = read_declared_segments(
        args.run,
        diagnostic["evaluated_steps"],
        [r[0] for r in ref["updates"]],
        factorized=factorized,
    )
    summary = read(args.run / "summary.json")
    peak = mfu_peak(model)[0]
    if (
        len(list((args.run / "metrics").glob("segment_*.jsonl"))) != 1
        or summary["status"] != "OK"
        or not summary["profile_complete"]
        or summary["metrics"] != rows
        or summary["completed_optimizer_steps"] != len(rows)
        or summary["participating_device_count"] != 1
        or any(
            r["busy_profiled"]
            or r["aggregate_peak_tflops"] != peak
            or not r["flagos_replacement"]["enabled"]
            for r in rows
        )
    ):
        raise ValueError(
            "expected one complete unprofiled FlagGems training run with the registered peak"
        )
    performance = formal_performance(rows, peak, sum(r["end_to_end_step_seconds"] for r in rows))
    accuracy = {
        key: diagnostic[key]
        for key in (
            "status",
            "mean_step_relative_percent",
            "max_step_relative_percent",
            "threshold_percent",
            "reference_log_sha256",
            "comparison_issues",
        )
    }
    result = {
        "platform": model,
        "accuracy": accuracy,
        "performance": performance,
        "passed": performance["passed"] and diagnostic["status"] == "passed",
    }
    if args.coverage:
        from scripts.training.summarize_retest import summarize

        capture = read(args.coverage / "run/summary.json")
        profiled = read(args.coverage / "run/metrics/segment_00000001.start.json")
        release = read(args.coverage / "capture.json")["release"]
        check_registration(start, profiled, rows + capture["metrics"], release)
        result["operator_identity"] = start["operator_identity"]
        audit = summarize(
            argparse.Namespace(
                output=args.output / "audit",
                capture=args.coverage,
                platform=model,
                preview=None,
                audit_steps=None,
            )
        )
        result["coverage"] = audit["coverage"]
        result["coverage_summary_sha256"] = audit["coverage_summary_sha256"]
        result["passed"] = result["passed"] and audit["passed"] is True
    write(args.output / "accuracy/summary.json", diagnostic)
    return result


def inference(args):
    from scripts.inference import diagnose_inference

    key = "inference/h100-reference.json"
    frozen = args.reference / key
    verify(frozen, read(ASSETS / "h100.json")[key])
    runs = [args.run / f"r{i}" for i in (1, 2, 3)]
    accuracy = args.output / "accuracy"
    argv = [item for run in runs for item in ("--run-dir", str(run))]
    with redirect_stdout(sys.stderr):
        status = diagnose_inference.main(
            argv + ["--h100-reference", str(frozen), "--output-dir", str(accuracy)]
        )
    if status == 2:
        raise ValueError("invalid forecast evidence")
    report = accuracy / "summary.json"
    if args.coverage:
        return forecast.summarize(
            argparse.Namespace(
                timing=runs,
                accuracy=report,
                h100_reference=frozen,
                output=args.output / "audit",
                native=args.coverage / "native/trace",
                flaggems=args.coverage / "flaggems/trace",
                rules=args.rules,
            )
        )
    return forecast.evaluate_runs(runs, report, frozen)[1]


def evaluate(args):
    if args.dry_run:
        expected = "training/loss" if args.command == "train" else "inference/h100-reference.json"
        return {
            "status": "planned",
            "task": args.command,
            "run": str(args.run),
            "reference": str(args.reference / expected),
            "coverage": str(args.coverage) if args.coverage else None,
            "output": str(args.output),
        }
    if args.output.exists():
        raise ValueError(f"output directory already exists: {args.output}")
    result = training(args) if args.command == "train" else inference(args)
    if not args.coverage:
        result["coverage"] = {"acceptance_status": "unverified", "coverage_passed": None}
        result["metrics_passed"] = result["passed"]
        result["passed"] = None
    write(args.output / "summary.json", result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, handler in (
        ("env", environment),
        ("inputs", inputs),
        ("train", evaluate),
        ("infer", evaluate),
    ):
        cmd = commands.add_parser(name)
        cmd.set_defaults(handler=handler)
        cmd.add_argument(
            "--dry-run", action="store_true", help="Preview only, without running checks"
        )
        if name == "env":
            cmd.add_argument("--task", choices=("train", "infer"), required=True)
            cmd.add_argument("--settings", type=Path, required=True)
        elif name == "inputs":
            data = cmd.add_mutually_exclusive_group()
            data.add_argument("--data", type=Path)
            data.add_argument("--settings", type=Path)
            cmd.add_argument("--reference", type=Path)
        else:
            for option in ("run", "reference", "output"):
                cmd.add_argument("--" + option, type=Path, required=True)
            cmd.add_argument("--coverage", type=Path, help="Paired device capture directory")
            if name == "infer":
                cmd.add_argument(
                    "--rules", type=Path, help="Reviewed coverage rules for the trace pair"
                )
    args = parser.parse_args(argv)
    if args.command == "infer" and args.rules and not args.coverage:
        parser.error("--rules requires --coverage")
    try:
        result = args.handler(args)
    except (
        ValueError,
        KeyError,
        OSError,
        RuntimeError,
        ImportError,
        subprocess.CalledProcessError,
    ) as error:
        parser.exit(2, f"Validation error: {error}\n")
    print(json.dumps(result, indent=2, allow_nan=False))
    return 1 if result.get("metrics_passed", result.get("passed")) is False else 0


if __name__ == "__main__":
    raise SystemExit(main())
