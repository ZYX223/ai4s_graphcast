"""Run the BW1100 QK-training recipe on one qualified HCU.

Default behavior is a dry-run. Training starts only with ``--execute``.
"""

import argparse
import fcntl
import json
import math
import os
from pathlib import Path

from gencast_pipeline.delivery import LOCKS
import re
import shutil
import subprocess
import time
import traceback

from gencast_pipeline.common.artifacts import load_json, sha256, utc_now, write_json
from gencast_pipeline.common.containers import (
    add_container_option,
    container_policy_metadata,
    finalize_container,
)
from gencast_pipeline.common.run_layout import (
    next_task_dir,
    reserve_task_dir,
    write_task_config,
    write_task_status,
)
from gencast_pipeline.platforms.bw1100.environment import (
    NATIVE_LIBRARY,
    OUTPUTS,
    ROOT,
    create_training_container,
    exec_python,
)
from gencast_pipeline.platforms.bw1100.integrity import verify_model, verify_runtime
from gencast_pipeline.platforms.bw1100.resources import snapshot

TRAIN_CONFIG = ROOT / "configs/train/bw1100.json"
LIBRARY_SHA = "d5c17186cfa4b46d304f083b6800d3d87954da35c210b67bd760e15dfc911002"


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--hcu", type=int, default=9)
    result.add_argument("--run-id", "--run", dest="run_id", default="qk-train-060-a1")
    result.add_argument("--recipe", choices=("smoke6", "official200"), default="smoke6")
    result.add_argument("--flagtree-qk", choices=("off", "on"), default="off")
    result.add_argument("--deterministic", choices=("off", "on"), default="off")
    result.add_argument("--steps", type=int)
    result.add_argument("--warmup", type=int)
    result.add_argument("--learning-rate", type=float)
    result.add_argument("--resume", type=Path)
    add_container_option(result)
    result.add_argument("--execute", action="store_true")
    return result


def verify_training_sources(config: dict) -> None:
    manifest = load_json(ROOT / "gencast/train/bw1100/model-manifest.json")
    for relative, expected in manifest["files"].items():
        if sha256(ROOT / "gencast/train/bw1100/model" / relative) != expected:
            raise RuntimeError("Training model source changed: " + relative)
    for relative, expected in config["source_sha256"].items():
        if sha256(ROOT / relative) != expected:
            raise RuntimeError("Training entry or audit source changed: " + relative)
    if sha256(NATIVE_LIBRARY) != LIBRARY_SHA:
        raise RuntimeError("Private XF32 library changed")
    verify_model()
    verify_runtime()


def main(argv=None) -> int:
    args = parser().parse_args(argv)
    if args.recipe == "official200":
        from gencast_pipeline.platforms.bw1100 import official200_runner

        return official200_runner.main(args)
    if args.flagtree_qk != "off" or args.deterministic != "off":
        raise ValueError("smoke6 qualifies only --flagtree-qk off --deterministic off")
    args.steps = 6 if args.steps is None else args.steps
    args.warmup = 3 if args.warmup is None else args.warmup
    args.learning_rate = 1e-6 if args.learning_rate is None else args.learning_rate
    if not re.fullmatch(r"[a-z0-9-]{1,45}", args.run_id):
        raise ValueError(
            "Run ID must contain only lowercase letters, digits and hyphens"
        )
    if not 0 <= args.warmup < args.steps <= 50:
        raise ValueError("Require 0 <= warmup < steps <= 50")
    if not 0 < args.learning_rate <= 1e-4:
        raise ValueError("Learning rate must be 0 < lr <= 1e-4")

    task_dir = next_task_dir(OUTPUTS, "train", "bw1100")
    run_dir = task_dir / "runs" / args.run_id
    container = "zym-train-qk060-bw1100-" + args.run_id
    resume_args = []
    if args.resume:
        resume = args.resume.resolve(strict=True).relative_to(ROOT)
        resume_args = ["--resume", "/aligned/" + str(resume)]
    plan = {
        "status": "PLAN_ONLY",
        "task": "train",
        "platform": "bw1100",
        "recipe": "smoke6",
        "root": str(ROOT),
        "task_dir": str(task_dir),
        "run": str(run_dir),
        "container": container,
        "physical_hcu": args.hcu,
        "steps": args.steps,
        "timing_warmup": args.warmup,
        "learning_rate": args.learning_rate,
        "resume": str(args.resume) if args.resume else None,
        "device_count": 1,
        "jax_wheel_build": "20261109",
        "jax_base": "0.6.0",
        "jaxlib_base": "0.6.0",
        "qk_backend": "rocblas",
        "deterministic": False,
        "precision": "FP32 default; QK-forward-only XF32 bilateral RNE; backward FP32 STE",
        "deterministic_ops_flag": False,
        "profile": False,
        **container_policy_metadata(args),
    }
    if not args.execute:
        print(json.dumps(plan, indent=2))
        return 0

    task_dir = reserve_task_dir(OUTPUTS, "train", "bw1100")
    run_dir = task_dir / "runs" / args.run_id
    plan.update(task_dir=str(task_dir), run=str(run_dir))
    write_task_config(task_dir, plan, "train", args.run_id)
    card = (LOCKS / f"gencast-hcu{args.hcu}.lock").open("a+")
    try:
        fcntl.flock(card, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        write_task_status(task_dir, "WAITING", reason="Physical HCU advisory lock held")
        return 20
    if run_dir.exists():
        raise RuntimeError("Preserve existing run; choose a new run ID")

    config = load_json(TRAIN_CONFIG)
    verify_training_sources(config)
    samples = []
    for index in range(3):
        current = snapshot(args.hcu, "standard")
        samples.append(current)
        if not current["passed"] or current["MemAvailable_bytes"] < 160 * 2**30:
            write_task_status(task_dir, "WAITING", phase="resource_gate", samples=samples)
            return 20
        if index < 2:
            time.sleep(3)
    if shutil.disk_usage(task_dir).free < 10 * 2**30:
        raise RuntimeError("Insufficient workspace disk space")

    run_dir.mkdir(parents=True)
    write_json(run_dir / "launch.json", plan)
    write_json(run_dir / "resource-gate.json", {"samples": samples})
    state = {
        "status": "STARTING",
        "host_pid": os.getpid(),
        "container": container,
        "physical_hcu": args.hcu,
    }

    def pulse(**updates):
        state.update(at_utc=utc_now(), **updates)
        heartbeat = run_dir / "output/heartbeat.json"
        if heartbeat.exists():
            try:
                state["inner"] = load_json(heartbeat)
            except (OSError, ValueError):
                pass
        write_json(run_dir / "heartbeat.json", state)
        write_task_status(task_dir, run=str(run_dir), **state)

    def phase(label: str, command: list[str], cpu: bool = False):
        with (task_dir / "logs" / f"{label}.log").open("xb") as log:
            child = subprocess.Popen(
                exec_python(container, *command, cpu=cpu),
                stdout=log,
                stderr=subprocess.STDOUT,
            )
            pulse(status="RUNNING", phase=label, child_pid=child.pid)
            while child.poll() is None:
                time.sleep(10)
                pulse()
        if child.returncode:
            raise RuntimeError(f"{label} failed rc={child.returncode}")

    container_run = "/aligned/outputs/train/runs/" + args.run_id
    created = False
    succeeded = False
    try:
        create = create_training_container(container, args.hcu, task_dir)
        write_json(run_dir / "container-create.json", {"command": create})
        subprocess.run(create, check=True, capture_output=True)
        created = True
        subprocess.run(["docker", "start", container], check=True, capture_output=True)
        phase(
            "cpu-runtime",
            [
                "/aligned/audits/train/runtime_contract.py",
                "--runtime-root",
                "/aligned/gencast/infer/runtime",
                "--real-jax",
            ],
            cpu=True,
        )
        phase(
            "gpu-micro",
            [
                "/aligned/audits/train/precision_gradient_gate.py",
                "--output",
                container_run + "/micro-gate.json",
            ],
        )
        current = snapshot(args.hcu, "standard")
        write_json(run_dir / "post-micro-gate.json", current)
        if not current["passed"]:
            raise RuntimeError("Card not idle after micro gate; training not started")
        phase(
            "training",
            [
                "/aligned/gencast/train/train.py",
                "--run",
                args.run_id,
                "--steps",
                args.steps,
                "--warmup",
                args.warmup,
                "--lr",
                args.learning_rate,
                *resume_args,
            ],
        )
        summary = load_json(run_dir / "output/summary.json")
        mfu = summary.get("MFU_percent")
        if (
            summary["status"] != "COMPLETED"
            or not isinstance(mfu, (int, float))
            or not math.isfinite(mfu)
        ):
            raise RuntimeError("Completed measurement/MFU missing")
        write_json(
            run_dir / "HOST_COMPLETED.json",
            {
                "status": "COMPLETED",
                "summary_sha256": sha256(run_dir / "output/summary.json"),
                "completed_updates": summary["steps"],
                "MFU_percent": mfu,
                "mean_update_seconds": summary["mean_update_seconds"],
            },
        )
        pulse(status="COMPLETED", phase="COMPLETED")
        succeeded = True
    except BaseException as error:
        write_json(
            run_dir / "HOST_FAILED.json",
            {
                "error": repr(error),
                "traceback": traceback.format_exc(),
            },
        )
        pulse(status="FAILED", error=repr(error))
        raise
    finally:
        if created:
            subprocess.run(
                [
                    "docker",
                    "exec",
                    container,
                    "chown",
                    "-R",
                    f"{os.getuid()}:{os.getgid()}",
                    container_run,
                ],
                capture_output=True,
            )
            finalize_container(
                container,
                run_dir,
                keep_container=args.keep_container,
                succeeded=succeeded,
            )
        write_json(
            run_dir / "final-resource-snapshot.json", snapshot(args.hcu, "standard")
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
