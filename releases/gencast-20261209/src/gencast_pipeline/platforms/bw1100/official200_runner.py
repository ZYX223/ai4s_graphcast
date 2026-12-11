"""Host orchestration for the T-B1/T-B2 official 200-update recipe."""

from __future__ import annotations

import fcntl
import json
import math
import os
from pathlib import Path

from gencast_pipeline.delivery import LOCKS, REFERENCE, REFERENCE_PATHS
from performance.train_compare import compare
import re
import shutil
import subprocess
import time
import traceback

from gencast.train.official_policy import STEPS, TIMING_WARMUP, metadata
from gencast_pipeline.common.artifacts import load_json, sha256, utc_now, write_json
from gencast_pipeline.common.containers import (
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
    AUDITS,
    MODEL,
    NATIVE_LIBRARY,
    OUTPUTS,
    ROOT,
    RUNTIME,
    TRAIN,
    create_training_container,
    exec_python,
)
from gencast_pipeline.platforms.bw1100.numerics import OFFICIAL200_XLA_FLAGS
from gencast_pipeline.platforms.bw1100.resources import snapshot
from gencast_pipeline.platforms.bw1100.train_runner import verify_training_sources

POLICY = ROOT / "gencast/train/official_policy.py"
FLAGTREE = ROOT / "native/bw1100/flagtree"
RECIPE_CONFIG = ROOT / "configs/train/official200.json"


def verify_official_sources(flagtree_qk: str) -> None:
    config = load_json(RECIPE_CONFIG)
    verify_training_sources(load_json(ROOT / "configs/train/bw1100.json"))
    files = config["shared_files"] | config["platform_files"]["bw1100"]
    if flagtree_qk == "on":
        files |= config["flagtree_files"]
    for relative, expected in files.items():
        if sha256(ROOT / relative) != expected:
            raise RuntimeError("Official200 source or artifact changed: " + relative)


def official_mounts(flagtree_qk: str, task_dir: Path) -> list[str]:
    runtime = task_dir / "runs/_runtime"
    mounts = [
        (TRAIN, "/train", True),
        (TRAIN / "model", "/project", True),
        (task_dir / "runs", "/train/runs", False),
        (runtime / "home", "/train/home", False),
        (runtime / "tmp", "/train/tmp", False),
        (runtime / "cache", "/train/cache", False),
        (POLICY, "/train/official_policy.py", True),
        (
            AUDITS / "train/verify_training_precision.py",
            "/train/verify_training_precision.py",
            True,
        ),
        (RUNTIME, "/qk/runtime", True),
        (ROOT / "source-manifest.json", "/qk/source-manifest.json", True),
        (NATIVE_LIBRARY, "/qk/native/libgencast_selective_xf32_ffi.so", True),
        (AUDITS / "fixtures/cpu-vertex-gate.json", "/qk/bw/cpu-vertex-gate.json", True),
    ]
    if flagtree_qk == "on":
        mounts.extend(
            [
                (RUNTIME / "flagtree_backend.py", "/qk_ft/flagtree_backend.py", True),
                (
                    FLAGTREE / "libgencast_flagtree_qk_ffi.so",
                    "/qk_ft/native/libgencast_flagtree_qk_ffi.so",
                    True,
                ),
                (FLAGTREE / "compile-a2", "/qk_ft/compile-a2", True),
            ]
        )
    return [
        argument
        for source, destination, readonly in mounts
        for argument in ("-v", f"{source}:{destination}:{'ro' if readonly else 'rw'}")
    ]


def create_official_container(
    name: str, hcu: int, flagtree_qk: str, task_dir: Path
) -> list[str]:
    command = create_training_container(name, hcu, task_dir)
    insertion = command.index("--entrypoint")
    command[insertion:insertion] = official_mounts(flagtree_qk, task_dir)
    return command


def check_flagtree_gate(run_dir: Path, hcu: int) -> None:
    report = load_json(run_dir / "micro-gate.json")
    build = load_json(FLAGTREE / "compile-a2/compiled.json")
    if not (
        report.get("status") == "PASSED"
        and report.get("passed") is True
        and report.get("GPU_executed") is True
        and int(report["physical_hcu"]) == hcu
        and report.get("flagTree_QK_HCU_launches") == 6
        and report.get("hsaco_sha256") == build["hsaco_sha256"]
        and report.get("instruction_kinds") == ["v_mmac_f32_16x16x8_tf32"]
        and all(witness["passed"] for witness in report["witnesses"])
    ):
        raise RuntimeError("Same-card FlagTree XF32 qualification failed")


def main(args) -> int:
    if args.deterministic != "off":
        raise ValueError(
            "Official200 training currently qualifies only --deterministic off"
        )
    if args.resume:
        raise ValueError(
            "Official200 starts a fresh optimizer; --resume is not qualified"
        )
    if any(
        value is not None for value in (args.steps, args.warmup, args.learning_rate)
    ):
        raise ValueError(
            "Official200 fixes steps=200, warmup=3 and the published LR schedule"
        )
    if not re.fullmatch(r"[a-z0-9-]{1,45}", args.run_id):
        raise ValueError(
            "Run ID must contain only lowercase letters, digits and hyphens"
        )

    backend = "flagtree" if args.flagtree_qk == "on" else "rocblas"
    task_dir = next_task_dir(OUTPUTS, "train", "bw1100")
    run_dir = task_dir / "runs" / args.run_id
    container = "zym-gencast-train200-bw1100-" + args.run_id
    plan = {
        "status": "PLAN_ONLY",
        "task": "train",
        "platform": "bw1100",
        "recipe": "official200",
        "experiment": "T-B2" if backend == "flagtree" else "T-B1",
        "task_dir": str(task_dir),
        "run": str(run_dir),
        "container": container,
        "physical_hcu": args.hcu,
        "steps": STEPS,
        "timing_warmup": TIMING_WARMUP,
        "optimizer_recipe": metadata(),
        "qk_backend": backend,
        "deterministic": False,
        "xla_mode": "native",
        "xla_flags": OFFICIAL200_XLA_FLAGS,
        "jax_wheel_build": "20261109",
        "jax_base": "0.6.0",
        "jaxlib_base": "0.6.0",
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
    if shutil.disk_usage(task_dir).free < 12 * 2**30:
        raise RuntimeError("Insufficient workspace disk space")

    verify_official_sources(args.flagtree_qk)
    samples = []
    for index in range(3):
        current = snapshot(args.hcu, "standard")
        samples.append(current)
        if not current["passed"] or current["MemAvailable_bytes"] < 160 * 2**30:
            write_task_status(task_dir, "WAITING", phase="resource_gate", samples=samples)
            return 20
        if index < 2:
            time.sleep(3)

    run_dir.mkdir(parents=True)
    write_json(run_dir / "launch.json", plan)
    write_json(run_dir / "resource-gate.json", {"samples": samples})
    state = {
        "status": "STARTING",
        "host_pid": os.getpid(),
        "container": container,
        "physical_hcu": args.hcu,
        "qk_backend": backend,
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

    def phase(
        label: str, command: list[str], *, training_flags: bool, cpu: bool = False
    ):
        environment = {"XLA_MODE": "native", "TRAIN_QK_BACKEND": backend}
        if training_flags:
            environment["XLA_FLAGS"] = OFFICIAL200_XLA_FLAGS
        with (task_dir / "logs" / f"{label}.log").open("xb") as log:
            child = subprocess.Popen(
                exec_python(container, *command, cpu=cpu, extra_env=environment),
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
            pulse(status="RUNNING", phase=label, child_pid=child.pid)
            while child.poll() is None:
                time.sleep(10)
                pulse()
        if child.returncode:
            raise RuntimeError(f"{label} failed rc={child.returncode}")

    container_run = "/train/runs/" + args.run_id
    created = False
    succeeded = False
    try:
        create = create_official_container(container, args.hcu, args.flagtree_qk, task_dir)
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
            training_flags=False,
            cpu=True,
        )
        if backend == "flagtree":
            phase(
                "gpu-flagtree-qualification",
                [
                    "/aligned/audits/qualify_flagtree.py",
                    "--library",
                    "/qk_ft/native/libgencast_flagtree_qk_ffi.so",
                    "--compiled-dir",
                    "/qk_ft/compile-a2",
                    "--output",
                    container_run + "/micro-gate.json",
                ],
                training_flags=True,
            )
            check_flagtree_gate(run_dir, args.hcu)
        else:
            phase(
                "gpu-rocblas-qualification",
                [
                    "/aligned/audits/train/precision_gradient_gate.py",
                    "--output",
                    container_run + "/micro-gate.json",
                ],
                training_flags=False,
            )
        current = snapshot(args.hcu, "standard")
        write_json(run_dir / "post-micro-gate.json", current)
        if not current["passed"]:
            raise RuntimeError(
                "Card not idle after qualification; training not started"
            )
        phase(
            "training",
            [
                "/train/official_train.py",
                "--run",
                args.run_id,
            ],
            training_flags=True,
        )
        summary_path = run_dir / "output/summary.json"
        summary = load_json(summary_path)
        if not (
            summary.get("status") == "COMPLETED"
            and summary.get("steps") == STEPS
            and summary.get("final_optimizer_step") == STEPS
            and summary.get("qk_backend") == backend
            and math.isfinite(summary.get("mean_update_seconds", float("nan")))
            and math.isfinite(summary.get("MFU_percent", float("nan")))
        ):
            raise RuntimeError(
                "Training did not deliver 200 verified updates and timing"
            )
        comparison = compare(summary, load_json(REFERENCE / REFERENCE_PATHS["official200"] / "summary.json"))
        write_json(run_dir / "vs-h100-loss.json", comparison)
        if not comparison["passed"]:
            raise ValueError("Training loss exceeds the frozen T-H1 interval threshold")
        write_json(
            run_dir / "HOST_COMPLETED.json",
            {
                "status": "COMPLETED",
                "recipe": "official200",
                "backend": backend,
                "hcu": args.hcu,
                "steps": STEPS,
                "summary_sha256": sha256(summary_path),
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
