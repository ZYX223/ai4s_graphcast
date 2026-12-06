"""Process-local representative-R profiling, never a formal course result."""
from dataclasses import replace
import hashlib
import importlib.util
from pathlib import Path
import runpy
import sys


class Schedule:
    def __init__(self, original, rollout):
        self.original, self.rollout = original, rollout

    def __getattr__(self, name):
        return getattr(self.original, name)

    def value_for_update(self, index):
        return replace(self.original.value_for_update(index), rollout_steps=self.rollout)


def bind(plan):
    rollout = plan.get('diagnostic_rollout')
    if rollout is None:
        return lambda: None
    if (rollout not in (6, 12) or plan['requested_updates'] != 3
            or not (plan['profile_enabled'] or plan.get('diagnostic_timing')) or plan['declared_formal_window']):
        raise ValueError('Representative-R profiling requires three nonformal updates')
    path = Path(plan['model']) / 'scripts/training/run_official_epoch_training.py'
    expected = plan['diagnostic_runner_sha256']
    original = runpy.run_path
    used = []

    def dispatch(target, *args, **kwargs):
        if Path(target).resolve() != path.resolve():
            return original(target, *args, **kwargs)
        if used or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError('Repeated or changed frozen trainer')
        used.append(True)
        spec = importlib.util.spec_from_file_location('npu_representative_r_runner', path)
        runner = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = runner
        spec.loader.exec_module(runner)
        resolve = runner.resolve_training_schedule

        def representative_schedule(args):
            schedule, source = resolve(args)
            return Schedule(schedule, rollout), source

        runner.resolve_training_schedule = representative_schedule
        try:
            raise SystemExit(runner._main())
        finally:
            runner.resolve_training_schedule = resolve

    runpy.run_path = dispatch

    def close():
        runpy.run_path = original

    return close
