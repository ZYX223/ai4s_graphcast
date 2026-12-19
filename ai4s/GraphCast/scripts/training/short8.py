"""Run the C550 sparse sampler around the current public training adapter."""

import hashlib
import importlib.util
import json
import os
import runpy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from matrix_diagnostics import (
    CHECKPOINT_INTERVAL,
    PAIR_GATE_PCT,
    ROLLOUTS,
    TIMED_STEPS,
    WARMUP_STEPS,
    Schedule,
    evaluate,
    pair_spread,
    read_declared_segments,
    validate_row,
)
from training.training_profile import FORMAL38, ROOT

STATE = {}
ADAPTER = ROOT / "src/graphcast_compat/training_adapters.py"


def sampling_plan(output):
    return {
        "model": str(ROOT),
        "output_dir": str(output),
        "checkpoint_sha256": FORMAL38["input_sha256"]["initial"],
        "comparison_scope": "NP43 single process R1x3 R6x3 R12x2, no checkpoint writes or reloads",
    }


class Controller:
    def __init__(self, runner, completion=None):
        self.runner = runner
        self.completion = completion
        self.args = None
        self.rows = []
        self.initial_load_count = 0
        self.decision = None
        bindings = {
            "resolve_training_schedule": self.resolve,
            "append_jsonl": self.append,
            "read_metric_segments": self.read,
            "load_model_only_checkpoint": self.load,
            "load_resume_checkpoint": self.no_resume,
            "save_validated_training_checkpoint": self.finish,
        }
        self.originals = {k: getattr(runner, k) for k in bindings}
        for name, fn in bindings.items():
            setattr(runner, name, fn)

    def resolve(self, args):
        required = {
            "schedule_recipe": "official_2_to_12",
            "warmup_updates": 6,
            "training_updates": 10,
            "finetune_updates": 22,
            "stop_after_global_step": len(ROLLOUTS),
            "checkpoint_every_steps": CHECKPOINT_INTERVAL,
            "resume_training_checkpoint": "",
            "global_batch_size": 2,
            "global_micro_batch_size": 1,
            "seed": 27,
            "profile_hotspots": False,
            "gradient_sync": "manual",
            "data_parallel_replicas": 1,
        }
        for key, want in required.items():
            if getattr(args, key) != want:
                raise ValueError("sampling contract mismatch: " + key)
        self.args = args
        self.factorized = args.mesh_edge_input_projection == "factorized"
        original, source = self.originals["resolve_training_schedule"](args)
        return Schedule(original), source

    def load(self, *a, **kw):
        if self.initial_load_count:
            raise ValueError("repeated model initialization")
        result = self.originals["load_model_only_checkpoint"](*a, **kw)
        self.initial_load_count += 1
        return result

    def no_resume(self, *a, **kw):
        raise ValueError("single process has no intermediate checkpoint reload")

    def append(self, path, value):
        is_metric = Path(path).parent.name == "metrics" and Path(path).name.startswith("segment_")
        if is_metric:
            step = len(self.rows) + 1
            if step > len(ROLLOUTS):
                raise ValueError("sample budget exceeded")
            validate_row(value, step, ROLLOUTS[step - 1], factorized=self.factorized)
        result = self.originals["append_jsonl"](path, value)
        if is_metric:
            self.rows.append(dict(value))
            if len(self.rows) == len(ROLLOUTS):
                spread = pair_spread([r["end_to_end_step_seconds"] for r in self.rows[-2:]])
                self.decision = {
                    "pair_spread_pct": spread,
                    "threshold_pct": PAIR_GATE_PCT,
                    "stable": spread <= PAIR_GATE_PCT,
                    "timed_r12_steps": [r["step"] for r in self.rows[-2:]],
                    "actual_updates": len(self.rows),
                    "extra_third_long_update": False,
                    "all_samples_preserved": True,
                }
        return result

    def read(self, run_dir):
        if self.decision is None or len(self.rows) != self.args.stop_after_global_step:
            raise ValueError("incomplete sampling boundary")
        rows = read_declared_segments(
            run_dir,
            list(range(1, len(self.rows) + 1)),
            ROLLOUTS[: len(self.rows)],
            factorized=self.factorized,
        )
        keys = (
            "step",
            "optimizer_step",
            "rollout_steps",
            "end_to_end_step_seconds",
            "step_seconds",
            "data_load_seconds",
            "loss",
            "grad_ok",
            "global_batch_size",
            "global_micro_batch_size",
            "gradient_accumulation_steps",
            "valid_sample_count",
            "inference_only",
            "training_flops",
            "learning_rate",
            "grad_norm_before_clip",
            "sample_indices",
            "sample_provenance",
        )
        if any(
            any(a.get(k) != b.get(k) for k in keys) for a, b in zip(rows, self.rows, strict=False)
        ):
            raise ValueError("on-disk metrics differ from observed metrics")
        return rows

    def finish(self, **kw):
        step = kw["cursor"].global_optimizer_step
        if (
            self.initial_load_count != 1
            or self.decision is None
            or step != len(self.rows)
            or step != self.args.stop_after_global_step
            or kw["final"]
        ):
            raise ValueError("unexpected checkpoint boundary")
        if self.completion:
            self.completion(kw, self)
        return {
            "path": None,
            "sha256": None,
            "checkpoint_written": False,
            "reason": "NP43 single-process diagnostic",
            "actual_total_optimizer_step": step,
            "actual_new_optimizer_updates": step,
            "formal_mfu_eligible": False,
        }

    def close(self):
        for name, fn in self.originals.items():
            setattr(self.runner, name, fn)


def bind(plan):
    runner_path = Path(plan["model"]) / "scripts/training/run_official_epoch_training.py"
    original = runpy.run_path

    def dispatch(path, *a, **kw):
        if Path(path).resolve() != runner_path.resolve():
            return original(path, *a, **kw)
        if STATE:
            raise RuntimeError("runner may execute only once")
        spec = importlib.util.spec_from_file_location("np43_frozen_runner", runner_path)
        runner = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = runner
        spec.loader.exec_module(runner)
        out = Path(plan["output_dir"])

        def completion(kw, ctl):
            import torch

            model, optimizer = kw["model"], kw["optimizer"]
            params = list(model.parameters())
            states = optimizer.state_dict()["state"]
            if not all(bool(torch.isfinite(p.detach()).all()) for p in params):
                raise FloatingPointError("nonfinite parameter")
            if not all(
                bool(torch.isfinite(v).all())
                for r in states.values()
                for v in r.values()
                if isinstance(v, torch.Tensor)
            ):
                raise FloatingPointError("nonfinite optimizer")
            steps = sorted({float(r["step"]) for r in states.values()})
            end = len(ctl.rows)
            if len(params) != 264 or len(states) != 256 or steps != [float(end)]:
                raise RuntimeError("wrong update counts")
            final, hashes = runner.validated_replicated_model_hashes(kw["context"], model)
            (out / "final-state.json").write_text(
                json.dumps(
                    {
                        "parameter_count": 264,
                        "optimizer_state_count": 256,
                        "optimizer_steps": steps,
                        "all_parameters_finite": True,
                        "all_optimizer_finite": True,
                        "final_model_hash": final,
                        "rank_hashes": hashes,
                        "initial_lineage": kw["initial_lineage"],
                        "checkpoint_written": False,
                        "initial_load_count": ctl.initial_load_count,
                        "resume_load_count": 0,
                        "decision": ctl.decision,
                        "measured_outside_update_e2e": True,
                    },
                    indent=2,
                )
            )

        ctl = Controller(runner, completion)
        STATE.update(controller=ctl, plan=plan, finalized=False)
        (out / "sampling-contract.json").write_text(
            json.dumps(
                {
                    "scope": plan["comparison_scope"],
                    "runner_sha256": hashlib.sha256(runner_path.read_bytes()).hexdigest(),
                    "actual_step_budget": list(range(1, len(ROLLOUTS) + 1)),
                    "rollout_budget": list(ROLLOUTS),
                    "min_updates": len(ROLLOUTS),
                    "max_updates": len(ROLLOUTS),
                    "pair_gate_pct": PAIR_GATE_PCT,
                    "r1_learning_rates": [0.0, 0.0002, 0.0004],
                    "long_r_learning_rate": 3e-7,
                    "init": "original model-only checkpoint, one load",
                    "checkpoint_sha256": plan["checkpoint_sha256"],
                    "input_selection": "unchanged replacement_indices with actual zero-based update indices; never pretend late-course state",
                    "r12_rule": "use updates 7 and 8, reject prediction if unstable",
                    "r1_timed": TIMED_STEPS[:2],
                    "r6_timed": TIMED_STEPS[2:4],
                    "discarded_priming": WARMUP_STEPS,
                    "all_costs_counted": True,
                    "prefetch": "unchanged depth1, prefetch costs stay in wall time",
                    "no_new_checkpoint": True,
                    "no_resume": True,
                    "formal_mfu_eligible": False,
                },
                indent=2,
            )
        )
        try:
            raise SystemExit(runner._main())
        finally:
            ctl.close()
            runpy.run_path = original

    runpy.run_path = dispatch


def finalize():
    if not STATE or STATE["finalized"]:
        return
    plan = STATE["plan"]
    out = Path(plan["output_dir"])
    path = out / "run/summary.json"
    if not path.exists():
        return
    ctl = STATE["controller"]
    summary = json.loads(path.read_text())
    rows = summary["metrics"]
    end = len(ctl.rows)
    if (
        summary["status"] != "STOPPED"
        or summary["completed_optimizer_steps"] != end
        or len(rows) != end
    ):
        raise RuntimeError("incorrect diagnostic stop")
    if list(out.rglob("*.pt")) or not (out / "final-state.json").is_file():
        raise RuntimeError("checkpoint or final-state violation")
    summary["parent_schedule_digest"] = summary.pop("schedule_digest")
    summary.update(
        np43_diagnostic=True,
        actual_new_optimizer_updates=end,
        formal_mfu_eligible=False,
        sampling_contract="sampling-contract.json",
        checkpoint_written=False,
    )
    path.write_text(json.dumps(summary, indent=2))
    (out / "sparse-window.json").write_text(
        json.dumps(
            {
                "all_metrics": rows,
                "decision": ctl.decision,
                "actual_new_optimizer_updates": end,
                "actual_cursor": summary["cursor"],
                "initial_load_count": ctl.initial_load_count,
                "validated_mfu_prediction": None,
                "full_course_mfu": None,
                "state_transfer_validated": False,
            },
            indent=2,
        )
    )
    (out / "prediction.json").write_text(
        json.dumps(evaluate(rows, factorized=ctl.factorized), indent=2)
    )
    STATE["finalized"] = True


def run_worker(output, adapter_args):
    # The sampler intercepts the canonical engine inside the same Clip/LN scopes
    # used by ordinary training. It reads metrics from output/run at finalization.
    if not adapter_args or Path(adapter_args[0]).resolve() != ADAPTER:
        raise ValueError("short8 requires the public training adapter")

    def finish():
        finalize()
        if not (output / "prediction.json").is_file():
            raise RuntimeError("short8 exited without a complete prediction record")

    previous_argv = sys.argv
    previous_run_path = runpy.run_path
    previous_exit = os._exit
    worker_pid = os.getpid()
    try:
        bind(sampling_plan(output))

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


if __name__ == "__main__":
    run_worker(Path(sys.argv[1]), sys.argv[2:])
