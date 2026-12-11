"""Consistent task-container lifecycle for formal runs and interactive debugging."""

import json
from pathlib import Path
import subprocess
import sys

from gencast_pipeline.common.artifacts import utc_now, write_json


def add_container_option(parser) -> None:
    parser.add_argument(
        "--keep-container",
        action="store_true",
        help=(
            "Keep a successful task container running for interactive debugging. "
            "Failed containers are always stopped and preserved."
        ),
    )


def container_policy(args) -> str:
    return "persistent" if args.keep_container else "ephemeral"


def container_policy_metadata(args) -> dict:
    return {
        "container_policy": container_policy(args),
        "container_on_success": (
            "keep-running" if args.keep_container else "stop-and-remove"
        ),
        "container_on_failure": "stop-and-preserve",
        "container_restart_policy": "no",
    }


def _run(command: list[str]) -> dict:
    completed = subprocess.run(command, text=True, capture_output=True)
    return {
        "command": command,
        "returncode": completed.returncode,
        "stdout": completed.stdout.strip(),
        "stderr": completed.stderr.strip(),
    }


def finalize_container(
    container: str,
    run_dir: Path,
    *,
    keep_container: bool,
    succeeded: bool,
) -> dict:
    """Release formal containers without deleting bind-mounted run artifacts."""
    report = {
        "container": container,
        "succeeded": succeeded,
        "keep_container": keep_container,
        "at_utc": utc_now(),
        "stop": None,
        "remove": None,
    }
    if keep_container and succeeded:
        report["status"] = "RETAINED_RUNNING_FOR_DEBUG"
    else:
        report["stop"] = _run(["docker", "stop", "--time", "30", container])
        if succeeded:
            if report["stop"]["returncode"] == 0:
                report["remove"] = _run(["docker", "rm", container])
            report["status"] = (
                "RELEASED"
                if report["remove"] and report["remove"]["returncode"] == 0
                else "CLEANUP_FAILED"
            )
        else:
            report["status"] = (
                "STOPPED_AND_PRESERVED_FOR_DEBUG"
                if report["stop"]["returncode"] == 0
                else "CLEANUP_FAILED"
            )
    write_json(Path(run_dir) / "container-lifecycle.json", report)
    if report["status"] == "CLEANUP_FAILED":
        print(
            "Container cleanup failed; inspect before retrying: "
            + json.dumps(report, ensure_ascii=False),
            file=sys.stderr,
        )
    return report
