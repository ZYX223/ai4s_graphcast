"""Run the frozen C550 sparse sampler around the current public training adapter."""
import json
import os
from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parents[2]
REPRODUCTION = ROOT / "tools/c550_reproduction"
HARNESS = REPRODUCTION / "harness/short8"
TEMPLATE = REPRODUCTION / "templates/short8/plan-template.json"
ADAPTER = ROOT / "src/graphcast_compat/training_adapters.py"


def configure_sampling(args, engine):
    if args.resume_checkpoint or args.max_updates is not None or args.profile_hotspots:
        raise ValueError("short8 requires fresh initialization, automatic stopping and unprofiled timings")
    if args.peak_tflops_per_device or args.peak_tflops_source != "unavailable":
        raise ValueError("short8 requires the fixed C550/H100 reference used by the predictor")
    if os.environ.get("WORLD_SIZE", "1") != "1" or os.environ.get("RANK", "0") != "0":
        raise ValueError("short8 requires one training rank")
    if sys.flags.optimize or os.environ.get("PYTHONOPTIMIZE"):
        raise ValueError("short8 requires Python assertions enabled")

    template = json.loads(TEMPLATE.read_text())
    # Both the preview and the real worker use the independent sampler's schedule.
    rollouts = runpy.run_path(str(HARNESS / "sampling_contract.py"))["ROLLOUTS"]
    run_dir = Path(args.output_dir).resolve() / "run"
    original = template["command"]
    engine.update(run_dir=str(run_dir), save_checkpoint=str(run_dir / "final_checkpoint.pt"),
                  stop_after_global_step=template["requested_updates"],
                  checkpoint_every_steps=int(original[original.index("--checkpoint-every-steps") + 1]))
    return dict(rollout_budget=list(rollouts), min_updates=template["min_updates"],
                max_updates=template["requested_updates"], timed_steps=template["timed_steps"],
                warmup_steps=template["warmup_steps"], checkpoint_written=False,
                curve_prediction_only=True)


def run_worker(output, adapter_args):
    # The sampler intercepts the canonical engine inside the same Clip/LN scopes
    # used by ordinary training. It reads metrics from output/run at finalization.
    if not adapter_args or Path(adapter_args[0]).resolve() != ADAPTER:
        raise ValueError("short8 requires the public training adapter")
    from training_profile import ENGINE_PATH, public_engine_sources, verify_tree

    template = json.loads(TEMPLATE.read_text())
    sources = public_engine_sources(template["runner_sha256"])
    verify_tree(ROOT, sources, reject_unlisted=False)
    sys.path.insert(0, str(HARNESS))
    import sampling_runtime

    plan = dict(model=str(ROOT), output_dir=str(output), runner_sha256=sources[ENGINE_PATH],
                checkpoint_sha256=template["checkpoint_sha256"], comparison_scope=template["comparison_scope"])

    def finish():
        sampling_runtime.finalize()
        if not (output / "prediction.json").is_file():
            raise RuntimeError("short8 exited without a complete prediction record")

    previous_argv = sys.argv
    previous_run_path = runpy.run_path
    previous_exit = os._exit
    worker_pid = os.getpid()
    try:
        sampling_runtime.bind(plan)
        # Some vendor configurations hard-exit from inside the engine. Preserve
        # that status, including failures, while still finishing successful runs.
        def exit_with_result(code):
            if code == 0 and os.getpid() == worker_pid:
                try:
                    finish()
                except BaseException:
                    import traceback
                    traceback.print_exc()
                    sys.stderr.flush()
                    code = 1
            previous_exit(code)

        os._exit = exit_with_result
        sys.argv = list(adapter_args)
        try:
            runpy.run_path(str(ADAPTER), run_name="__main__")
        except SystemExit as exc:
            if exc.code not in (None, 0):
                raise
        finish()
    finally:
        sys.argv = previous_argv
        runpy.run_path = previous_run_path
        os._exit = previous_exit
        sys.path.remove(str(HARNESS))


if __name__ == "__main__":
    run_worker(Path(sys.argv[1]), sys.argv[2:])
