"""Bind catalog runner IDs to training workers. CPU-only at import."""

import os
import subprocess
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import NamedTuple

import matrix_diagnostics
import pinned_formal38
from platform_catalog import standard_training_modes, training_recipes
from platforms import TRAINING_SETUP, c550
from training.training_profile import FORMAL38, configure_standard_worker, verify_course_inputs


def launch_engine(args, plan):
    if args.reference_execution:
        verify_course_inputs(args, FORMAL38["input_sha256"])
    if not args.corpus or not args.stats:
        raise ValueError("real training requires --corpus and --stats")
    if getattr(args, "native_execution", None):
        for key in (
            "NVIDIA_TF32_OVERRIDE",
            "TORCH_ALLOW_TF32_CUBLAS_OVERRIDE",
            "CUDA_LAUNCH_BLOCKING",
        ):
            os.environ.pop(key, None)
    os.environ.update(plan["environment"])
    setup = TRAINING_SETUP.get(plan["platform"])
    if setup:
        setup()
    return subprocess.call(plan["launch_command"])


class TrainingRunner(NamedTuple):
    configure_worker: Callable
    execute: Callable
    configure_sampling: Callable | None = None

    def run(self, args, plan):
        result = self.execute(args, plan)
        if result or args.check_profile or "native_control" not in plan:
            return result
        from coverage_capture import save_capture, verify_native
        from coverage_reuse import find_native, link_native, native_candidates

        root = Path(args.output_dir)
        target = root / "native-control"
        control = plan["native_control"]
        candidates = native_candidates(control, target, "capture.json")
        if candidates:
            source, files = find_native(
                candidates, partial(verify_native, identity=plan["native_identity"], current=root)
            )
            if source:
                control["reuse_from"] = str(source)
                plan["native_files"] = files
        if source := control.get("reuse_from"):
            link_native(source, target)
        else:
            print("COLLECT Native", flush=True)
            result = subprocess.call(
                control["launch_command"], env={**os.environ, **control["environment"]}
            )
        if result == 0:
            save_capture(plan, root)
        return result


STANDARD = TrainingRunner(configure_standard_worker, launch_engine)
PINNED = TrainingRunner(
    pinned_formal38.configure_worker, partial(pinned_formal38.execute, launch=launch_engine)
)
C550 = TrainingRunner(c550.configure_worker, partial(c550.execute, launch=launch_engine))

RUNNERS = {
    "standard": STANDARD,
    "standard-diagnostic": STANDARD._replace(
        configure_sampling=matrix_diagnostics.configure_sampling
    ),
    "pinned-formal38": PINNED,
    "matrix-diagnostic": PINNED._replace(configure_sampling=matrix_diagnostics.configure_sampling),
    "c550": C550,
    "c550-coverage": C550._replace(configure_sampling=matrix_diagnostics.configure_sampling),
    "c550-short8": C550._replace(
        configure_worker=partial(c550.configure_worker, short8=True),
        configure_sampling=partial(matrix_diagnostics.configure_sampling, intercept_engine=True),
    ),
}


def select_training_runner(args, platform):
    mode = args.mode
    if args.resume_checkpoint:
        if mode != "train":
            raise ValueError(f"{mode} requires fresh initialization; remove --resume-checkpoint")
        mode = "resume"
    if args.training_profile:
        recipe = training_recipes(platform).get(args.training_profile)
        if recipe is None:
            raise ValueError(f"recipe {args.training_profile} does not belong to {platform}")
        modes = recipe["modes"]
    else:
        modes = standard_training_modes(args.platform, args.backend)
    if mode not in modes:
        if not args.training_profile and not args.hardware_model:
            recipes = training_recipes(platform if args.platform else None)
            candidates = [name for name, spec in recipes.items() if mode in spec["modes"]]
            if candidates:
                raise ValueError(f"{mode} requires --recipe " + " or --recipe ".join(candidates))
        raise ValueError(
            f"{args.training_profile or platform} does not support {mode}; "
            f"supported modes: {', '.join(modes)}"
        )
    runner_id = modes[mode]
    if not isinstance(runner_id, str) or runner_id not in RUNNERS:
        raise ValueError(f"unknown training runner {runner_id!r} for {platform}/{mode}")
    if args.training_profile and runner_id in ("standard", "standard-diagnostic"):
        raise ValueError(
            f"recipe {args.training_profile} needs a runner that binds its operator sources"
        )
    if not args.training_profile and runner_id not in ("standard", "standard-diagnostic"):
        raise ValueError(f"runner {runner_id} requires a named recipe")
    return mode, RUNNERS[runner_id]
