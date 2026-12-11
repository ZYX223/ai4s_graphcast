"""Consistent, human-readable output directories for one training or inference task."""

from __future__ import annotations

from datetime import datetime
import re
from pathlib import Path

from gencast_pipeline.common.artifacts import utc_now, write_json

TASKS = ("infer", "train")
PLATFORMS = ("h100", "bw1100")
NAME_PATTERN = re.compile(r"^(infer|train)_(h100|bw1100)_QK_(\d{4})_(\d{2})$")


def next_task_dir(outputs: Path, task: str, platform: str) -> Path:
    """Return the next MMDD_NN directory name without reserving it."""
    if task not in TASKS or platform not in PLATFORMS:
        raise ValueError("Unsupported task or platform")
    outputs = Path(outputs)
    date = datetime.now().strftime("%m%d")
    prefix = f"{task}_{platform}_QK_{date}_"
    sequences = []
    if outputs.exists():
        for path in outputs.iterdir():
            match = NAME_PATTERN.fullmatch(path.name)
            if match and path.name.startswith(prefix):
                sequences.append(int(match.group(4)))
    sequence = max(sequences, default=0) + 1
    return outputs / f"{prefix}{sequence:02d}"


def reserve_task_dir(
    outputs: Path,
    task: str,
    platform: str,
    requested: Path | None = None,
) -> Path:
    """Atomically reserve a task directory and create its four standard children."""
    outputs = Path(outputs)
    outputs.mkdir(parents=True, exist_ok=True)
    if requested is not None:
        requested = Path(requested)
        match = NAME_PATTERN.fullmatch(requested.name)
        if (
            requested.parent != outputs
            or not match
            or match.group(1) != task
            or match.group(2) != platform
        ):
            raise ValueError("Task directory must be a direct, correctly named outputs child")
        requested.mkdir(exist_ok=False)
        task_dir = requested
    else:
        while True:
            task_dir = next_task_dir(outputs, task, platform)
            try:
                task_dir.mkdir()
                break
            except FileExistsError:
                continue
    for name in ("logs", "profile", "runs"):
        (task_dir / name).mkdir()
    (task_dir / "runs/_runtime/home").mkdir(parents=True)
    (task_dir / "runs/_runtime/tmp").mkdir(parents=True)
    (task_dir / "runs/_runtime/cache").mkdir(parents=True)
    return task_dir


def adopt_task_dir(outputs: Path, task: str, platform: str, task_dir: Path) -> Path:
    """Validate a directory reserved by a parent pipeline process."""
    task_dir = Path(task_dir)
    match = NAME_PATTERN.fullmatch(task_dir.name)
    if (
        task_dir.parent != Path(outputs)
        or not match
        or match.group(1) != task
        or match.group(2) != platform
        or not all((task_dir / name).is_dir() for name in ("logs", "profile", "runs"))
    ):
        raise ValueError("Invalid or uninitialized task directory")
    return task_dir


def write_task_config(task_dir: Path, plan: dict, task: str, run_id: str) -> None:
    """Publish immutable launch settings separately from mutable run status."""
    config = {key: value for key, value in plan.items() if key != "status"}
    from gencast_pipeline.delivery import RELEASE
    from gencast_pipeline.common.artifacts import sha256
    config["release_sha256"] = sha256(RELEASE / "release.json")
    flagtree = config.get("flagtree_qk", "on" if config.get("qk_backend") == "flagtree" else "off")
    deterministic = config.get("deterministic", config.get("deterministic_flag", False))
    config.update(
        schema="gencast.execution.config.v1",
        task=task,
        execution_directory=task_dir.name,
        run_id=run_id,
        created_at_utc=utc_now(),
        deterministic=deterministic is True or deterministic == "on",
        flagos=flagtree == "on",
        flagtree_qk=flagtree,
        artifacts={
            "status": "status.json",
            "logs": "logs/",
            "profile": "profile/",
            "runs": f"runs/{run_id}/",
        },
    )
    write_json(Path(task_dir) / "configs.json", config)


def write_task_status(execution_dir: Path, status: str, **fields) -> None:
    """Atomically publish the latest lifecycle state at the task root."""
    payload = {
        "schema": "gencast.execution.status.v1",
        "status": status,
        "execution_directory": Path(execution_dir).name,
        "updated_at_utc": utc_now(),
        **fields,
    }
    write_json(Path(execution_dir) / "status.json", payload)
