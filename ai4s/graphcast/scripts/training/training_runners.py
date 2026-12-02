"""Bind catalog runner IDs to the existing training workers. CPU-only at import."""
from functools import partial
import os
import subprocess
from typing import Callable, NamedTuple, Optional

import ascend_v16
import bw1101_diagnostic
import c550
import pinned_formal38
import short8
from platform_catalog import task_settings, training_recipes
from training_profile import FORMAL38, configure_standard_worker, verify_course_inputs


def launch_engine(args, plan):
    if args.reference_execution:
        verify_course_inputs(args, FORMAL38["input_sha256"])
    if not args.corpus or not args.stats:
        raise ValueError("real training requires --corpus and --stats")
    os.environ.update(plan["environment"])
    if plan["platform"] == "mthreads":
        import resource
        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        if soft < 65536:
            resource.setrlimit(resource.RLIMIT_NOFILE, (min(65536, hard) if hard >= 0 else 65536, hard))
    return subprocess.call(plan["launch_command"])


class TrainingRunner(NamedTuple):
    configure_worker: Callable
    execute: Callable
    configure_sampling: Optional[Callable] = None
    accepts_diagnostic_runtime: bool = False


RUNNERS = {
    "ascend-v16": TrainingRunner(ascend_v16.configure_worker, ascend_v16.execute, accepts_diagnostic_runtime=True),
    "ascend-v16-diagnostic": TrainingRunner(ascend_v16.configure_worker, ascend_v16.execute,
                                            ascend_v16.configure_sampling, accepts_diagnostic_runtime=True),
    "standard": TrainingRunner(configure_standard_worker, launch_engine),
    "pinned-formal38": TrainingRunner(pinned_formal38.configure_worker, partial(pinned_formal38.execute, launch=launch_engine)),
    "c550": TrainingRunner(c550.configure_worker, partial(c550.execute, launch=launch_engine)),
    "c550-short8": TrainingRunner(partial(c550.configure_worker, short8=True),
                                  partial(c550.execute, launch=launch_engine),
                                  short8.configure_sampling),
    "bw1101-formal": TrainingRunner(bw1101_diagnostic.configure_worker, bw1101_diagnostic.execute,
                                   accepts_diagnostic_runtime=True),
    "bw1101-diagnostic": TrainingRunner(bw1101_diagnostic.configure_worker, bw1101_diagnostic.execute,
                                       bw1101_diagnostic.configure_sampling, accepts_diagnostic_runtime=True),
}


def select_training_runner(args, platform):
    mode = args.mode
    if args.resume_checkpoint:
        if mode != "train":
            raise ValueError(f"{mode} requires fresh initialization; remove --resume-checkpoint")
        mode = "resume"
    settings = task_settings("training", platform)
    if args.training_profile:
        recipe = settings.get("recipes", {}).get(args.training_profile)
        if recipe is None:
            raise ValueError(f"recipe {args.training_profile} does not belong to {platform}")
        modes = recipe["modes"]
    else:
        modes = settings["modes"]
    if mode not in modes:
        if not args.training_profile and not args.hardware_model:
            recipes = settings.get("recipes", {}) if args.platform else training_recipes()
            candidates = [name for name, spec in recipes.items() if mode in spec["modes"]]
            if candidates:
                raise ValueError(f"{mode} requires --recipe " + " or --recipe ".join(candidates))
        raise ValueError(f"{args.training_profile or platform} does not support {mode}; "
                         f"supported modes: {', '.join(modes)}")
    runner_id = modes[mode]
    if not isinstance(runner_id, str) or runner_id not in RUNNERS:
        raise ValueError(f"unknown training runner {runner_id!r} for {platform}/{mode}")
    if args.training_profile and runner_id == "standard":
        raise ValueError(f"recipe {args.training_profile} needs a runner that binds its operator sources")
    if not args.training_profile and runner_id != "standard":
        raise ValueError(f"runner {runner_id} requires a named recipe")
    runner = RUNNERS[runner_id]
    if args.diagnostic_runtime and not runner.accepts_diagnostic_runtime:
        raise ValueError(f"--diagnostic-runtime is unsupported by {args.training_profile or platform}/{mode}")
    return mode, runner
