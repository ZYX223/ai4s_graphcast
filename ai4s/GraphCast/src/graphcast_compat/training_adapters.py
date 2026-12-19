#!/usr/bin/env python3
"""Run the unchanged trainer/observer under scoped, audited model adapters."""

import argparse
import json
import os
import runpy
import sys
from contextlib import ExitStack
from importlib import import_module
from pathlib import Path
from uuid import uuid4

PROFILE_WORKERS = {"c550-c03e": "platforms.c550"}


def platform_adapters(platform, directory, *, profile=False):
    """Build scoped adapters declared by a platform's training operator policy."""
    from platforms.adapters import automatic, record_operator
    from training.training_profile import (
        ROOT,
        automatic_training_policy,
        import_verified_flaggems,
        platform_training_ops,
        verify_single_device,
        verify_source_root,
    )

    policy = automatic_training_policy(platform)
    if policy is None:
        raise ValueError(f"no automatic training operator policy registered for {platform}")
    if (
        os.environ.get("GRAPHCAST_PLATFORM") != platform
        or os.environ.get("GRAPHCAST_FLAGOS_MODE") != "flaggems"
        or any(os.environ.get(k) != v for k, v in policy.get("environment", {}).items())
    ):
        raise ValueError(f"{platform} operator environment mismatch")
    config = (ROOT / policy["operator_config"]).resolve()
    if (
        os.environ.get("GRAPHCAST_FLAGGEMS_OPS") != platform_training_ops(platform, policy)
        or Path(os.environ["GRAPHCAST_FLAGGEMS_CONFIG"]).resolve() != config
    ):
        raise ValueError(f"{platform} operator list mismatch")
    source = verify_source_root(os.environ.get("GRAPHCAST_FLAGGEMS_SOURCE_ROOT") or None)
    if source is not None:
        os.environ["GRAPHCAST_FLAGGEMS_SOURCE_ROOT"] = str(source)
    sys.path.insert(0, str(ROOT / "src"))
    flag_gems, _ = import_verified_flaggems(
        source, f"{platform} loaded an unexpected FlagGems package"
    )
    verify_single_device(
        os.environ["GRAPHCAST_ACCELERATOR_TYPE"], policy.get("device_name"), label=platform
    )
    import torch

    # A fresh report directory per invocation also supports resuming in the same run dir.
    report_dir = directory / uuid4().hex
    meta = {"source_root": str(source) if source else None, "actual_coverage": "unverified"}
    return automatic(
        platform,
        policy.get("adapters", ()),
        report_dir,
        torch,
        flag_gems,
        meta,
        annotation=record_operator if profile else None,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--copy-report", type=Path)
    parser.add_argument("--layernorm-report", type=Path)
    parser.add_argument("--clip-report", type=Path)
    parser.add_argument("--training-profile", choices=tuple(PROFILE_WORKERS))
    parser.add_argument(
        "--platform-operators", help="Operator policy selected by the unified training entry"
    )
    parser.add_argument("--operator-reports", type=Path)
    parser.add_argument("entry", type=Path)
    parser.add_argument("training_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    scripts = Path(__file__).resolve().parents[2] / "scripts"
    allowed = {
        scripts / "training/run_official_epoch_training.py",
        scripts / "validation/trace_training_flaggems.py",
    }
    if args.entry.resolve() not in allowed:
        parser.error("only the canonical trainer or its call observer is supported")
    if args.training_profile or args.platform_operators:
        sys.path[:0] = [str(scripts / "training"), str(scripts)]
    if args.platform_operators or args.operator_reports:
        if not (args.platform_operators and args.operator_reports) or any(
            (args.training_profile, args.clip_report, args.layernorm_report, args.copy_report)
        ):
            parser.error("platform operators require their own report directory and adapter policy")
        adapters = platform_adapters(
            args.platform_operators,
            args.operator_reports,
            profile="--profile-hotspots" in args.training_args,
        )
        return run_with_adapters(args.entry, args.training_args, adapters)
    if args.clip_report is not None and not args.training_profile:
        parser.error("clip routing requires a named training profile")
    if not args.training_profile and args.copy_report is None and args.layernorm_report is None:
        parser.error("at least one explicit runtime adapter/report is required")
    reports = [
        path
        for path in (args.copy_report, args.layernorm_report, args.clip_report)
        if path is not None
    ]
    if len({path.resolve() for path in reports}) != len(reports):
        parser.error("runtime adapter report paths must be distinct")
    if any(path.exists() or path.is_symlink() for path in reports):
        parser.error("runtime adapter reports must not overwrite existing evidence")
    if args.training_profile:
        worker = import_module(PROFILE_WORKERS[args.training_profile])
        with ExitStack() as scope:
            adapters = worker.worker_adapters(args, scope, parser)
            return run_with_adapters(args.entry, args.training_args, adapters)

    sys.path.insert(0, str(scripts))
    from platforms.adapters import bind

    reports = (("copy", args.copy_report), ("layernorm", args.layernorm_report))
    adapters = bind((name, path) for name, path in reports if path is not None)
    return run_with_adapters(args.entry, args.training_args, adapters)


def run_with_adapters(entry, training_args, adapters):
    """Enter the declared scopes in order and flush their reports at worker exit."""
    old_argv, original_exit = sys.argv, os._exit
    attempted = set()

    def flush_reports(exit_method, exit_code):
        failures = []
        for path, adapter in adapters:
            if path in attempted:
                continue
            attempted.add(path)
            try:
                payload = dict(adapter.metadata(), exit_method=exit_method, exit_code=exit_code)
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("x", encoding="utf-8") as report:
                    json.dump(payload, report, indent=2)
                    report.flush()
            except Exception as error:
                failures.append(error)
        if failures:
            raise failures[0]

    def exit_with_reports(status):
        try:
            flush_reports("os._exit", status)
        except Exception as error:
            print(
                f"runtime adapter report failed before os._exit: {error}",
                file=sys.stderr,
                flush=True,
            )
            status = status if isinstance(status, int) and status else 1
        # Preserve the canonical MUSA static-destructor bypass. Do not turn
        # this into SystemExit or unwind the real training context here.
        return original_exit(status)

    try:
        sys.argv = [str(entry), *training_args]
        os._exit = exit_with_reports
        with ExitStack() as scope:
            for _, adapter in adapters:
                scope.enter_context(adapter)
            runpy.run_path(str(entry), run_name="__main__")
    finally:
        error = sys.exc_info()[1]
        os._exit = original_exit
        sys.argv = old_argv
        if isinstance(error, SystemExit):
            flush_reports("sys.exit", error.code)
        else:
            flush_reports(
                "exception" if error is not None else "return", None if error is not None else 0
            )


if __name__ == "__main__":
    main()
