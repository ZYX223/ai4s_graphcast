"""BW1101 training and diagnostic launch plans."""
import os
from pathlib import Path
import sys

from .common import configure_recipe_environment

TRAINING = Path(__file__).resolve().parents[1] / "training"


def configure_sampling(args, values):
    from training_profile import load_profile

    if args.mode not in ("short8", "coverage"):
        raise ValueError("the BW1101 writeback recipe supports short8 and coverage")
    if (args.max_updates is not None or args.resume_checkpoint or args.profile_hotspots
            or args.physical_devices not in (None, "0") or args.peak_tflops_per_device
            or args.peak_tflops_source != "unavailable" or sys.flags.optimize
            or os.environ.get("PYTHONOPTIMIZE") or os.environ.get("WORLD_SIZE", "1") != "1"
            or os.environ.get("RANK", "0") != "0"):
        raise ValueError("BW diagnostic requires original initialization, schedule, physical 0 and one rank")
    timing = args.mode == "short8"
    rollouts = [1, 1, 1, 6, 6, 6, 12, 12, 12] if timing else [1, *range(1, 13)]
    out = Path(args.output_dir).resolve()
    values.update(stop_after_global_step=len(rollouts), checkpoint_every_steps=10000,
                  run_dir=str(out / "run"), save_checkpoint=str(out / "FORBIDDEN-new-checkpoint.pt"))
    # Keep the frozen engine cap of nine. The native-dW sampler always stops at eight.
    _, runtime = load_profile(args.training_profile)
    budget = runtime["diagnostics"][args.mode].get("max_updates", len(rollouts))
    return dict(rollout_budget=rollouts[:budget], min_updates=8 if timing else 13, max_updates=budget,
                curve_prediction_only=timing, checkpoint_written=False)


def configure_worker(args, contract, recipe, runtime):
    output = Path(args.output_dir).resolve()
    env = contract["environment"]
    configure_recipe_environment(env, recipe, args.flaggems_source_root, output)
    formal = args.mode == "train"
    if formal:
        if (args.max_updates != 38 or args.profile_hotspots or args.physical_devices not in (None, "0")
                or sys.flags.optimize or os.environ.get("PYTHONOPTIMIZE")
                or any(os.environ.get(k, v) != v for k, v in
                       (("WORLD_SIZE", "1"), ("LOCAL_WORLD_SIZE", "1"), ("RANK", "0"), ("LOCAL_RANK", "0")))):
            raise ValueError("BW writeback train requires a fresh single-rank 38-update course on physical 0")
        argv = contract["engine_argv"]
        argv[argv.index("--run-dir") + 1] = str(output / "run")
        argv[argv.index("--save-checkpoint") + 1] = str(output / "run/final_checkpoint.pt")
    # The short8 bundle pins the writeback source, model and numerical adapters.
    # Only the diagnostics use its sampling worker.
    spec = runtime["diagnostics"]["short8" if formal else args.mode]
    package = args.diagnostic_runtime.resolve() if args.diagnostic_runtime else Path("<diagnostic-runtime>")
    bundle = package / spec["directory"] / "bundle"
    worker = TRAINING / "bw1101_formal.py" if formal else bundle / "worker.py"
    contract["launch_command"] = [sys.executable, "-S", str(bundle / "bootstrap.py"),
                                  str(worker), "--plan", str(output / "launch.json")]
    # The public launcher also supplies a reference lock without a CLI flag.
    if (args.flaggems_source_root or getattr(args, "operator_lock", None)
            or (getattr(args, "machine", None) or {}).get("training_operator_lock")):
        contract["launch_command"].insert(3, str(TRAINING / "locked_worker.py"))
    contract["training_profile"] = dict(name=args.training_profile, adapters=recipe["adapters"],
        accepted_source_manifest_sha256=runtime["accepted_manifest_sha256"],
        diagnostic_manifest_sha256=spec["manifest_sha256"], hardware_validated=False)
    if "native_dw" in runtime:
        contract["training_profile"]["native_dw"] = runtime["native_dw"]
    return contract
