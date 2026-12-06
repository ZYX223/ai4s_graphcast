"""Run one controlled V15-based arm on the already locked 910C chip."""

import argparse
import hashlib
import json
import math
import os
import signal
import subprocess
import time
from pathlib import Path

import profile_integrity as integrity


ROOT = Path(__file__).resolve().parent
REFERENCE = Path('/tmp/zyx-v12-c1-opt-20261118T0925Z/r3/original-harness/reference.json')


def make_plan(args):
    template = json.loads((ROOT / 'V15_TRAINING_TEMPLATE.json').read_text())
    old_out = template['output_dir']
    old_model = template['model']
    out = ROOT / 'runs' / args.label
    model = ROOT / 'model-r3' if args.arm != 'frozen-v15' else Path(old_model)

    def relocate(value):
        if isinstance(value, str):
            return value.replace(old_out, str(out)).replace(old_model + '/', str(model) + '/')
        if isinstance(value, dict):
            return {relocate(k): relocate(v) for k, v in value.items()}
        if isinstance(value, list):
            return [relocate(v) for v in value]
        return value

    plan = relocate(template)
    contract = json.loads((ROOT / 'CONTRACT.json').read_text())
    switches = dict(zip(contract['switch_order'], contract['arms'].get(args.arm, [0, 0])))
    plan['environment'].update({k: str(v) for k, v in switches.items()})
    plan.update(
        model=str(model), source_root=str(ROOT), output_dir=str(out),
        requested_updates=args.updates, timed_steps=list(range(1, args.updates + 1)),
        learning_rate_warmup_included=list(range(1, min(args.updates, 6) + 1)),
        peak_tflops_per_logical_chip=365.13,
        comparison_contract='V15-R3 same training; original weights and data; fixed 365.13 TFLOPS',
        profile_enabled=args.profile, declared_formal_window=args.updates == 38,
        observer='Level0 and phase attribution' if args.profile else 'none',
        diagnostic_timing=args.rollout == 12 and not args.profile,
        diagnostic_rollout=12 if args.rollout == 12 else None,
        representative_rollout=args.rollout, profile_active_updates=[3] if args.profile else [],
        repetition=1,
        arm=args.arm, candidate_id=f'V15-R3:{args.arm}', cache_seed_copy=None,
        acceptance_status='FORMAL_38_SINGLE_PROCESS' if args.updates == 38 else 'DIAGNOSTIC_ONLY',
    )
    if model != Path(old_model):
        manifest_path = ROOT / (model.name + '-manifest.json')
        manifest = json.loads(manifest_path.read_text())
        plan.update(model_manifest=str(manifest_path), model_manifest_sha256=integrity.sha(manifest_path),
                    fusion_source_sha256=manifest['src/graphcast_compat/graph_index_fusion_v10.py'])
    trainer = model / 'scripts/training/run_official_epoch_training.py'
    plan['diagnostic_runner_sha256'] = integrity.sha(trainer)
    command = plan['command']
    command[command.index('--stop-after-global-step') + 1] = str(args.updates)
    if args.profile:
        command.append('--profile-hotspots')
    return plan


def seed_cache(plan, out, seed):
    import shutil

    if not seed:
        # Exploratory arms start with exactly the same content-addressed Triton
        # cache from the verified V15 runtime. Own38 requires an own-arm seed.
        original = Path('/tmp/zyx-v15-zero-creation-20261120/runs/own-full38-v15-r3')
        prior = json.loads((original / 'launch.json').read_text())
        done = json.loads((original / 'exit.json').read_text())
        assert done['returncode'] == 0
        assert prior['device_visibility'] == plan['device_visibility']
        assert prior['expected_manifest_sha256'] == plan['expected_manifest_sha256']
        assert prior['new_source'] == plan['new_source']
        origin = original / 'cache/triton'
        dest = out / 'cache/triton'
        files = {str(p.relative_to(origin)): integrity.sha(p) for p in origin.rglob('*') if p.is_file()}
        assert files
        shutil.copytree(origin, dest)
        assert all(integrity.sha(dest / name) == sha for name, sha in files.items())
        plan['shared_diagnostic_triton_seed'] = dict(
            seed=str(origin), files=len(files),
            sha256=hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest(),
            scope='Identical byte seed for all short diagnostic arms only. Training restarts from original weights.')
        return
    seed = (ROOT / 'runs' / seed).resolve()
    assert seed.is_relative_to(ROOT / 'runs')
    previous = json.loads((seed / 'launch.json').read_text())
    assert json.loads((seed / 'exit.json').read_text())['returncode'] == 0
    for key in ('arm', 'model_manifest_sha256', 'expected_manifest_sha256', 'diagnostic_runner_sha256',
                'input_file_sha256', 'runner_sha256'):
        assert previous[key] == plan[key], ('compilation cache identity', key)
    assert all(previous['environment'].get(k) == plan['environment'].get(k) for k in (
        'GRAPHCAST_OPT_FEEDBACK', 'GRAPHCAST_OPT_STATIC_GATHER',
        'GRAPHCAST_FLAGGEMS_OPS', 'PYTHONPATH', 'GEMS_VENDOR', 'TRITON_ALL_BLOCKS_PARALLEL'))
    shutil.copytree(seed / 'cache', out / 'cache')
    cache_files = sorted(p for p in (seed / 'cache').rglob('*') if p.is_file())
    receipt = {str(p.relative_to(seed / 'cache')): integrity.sha(p) for p in cache_files}
    assert receipt and all(integrity.sha(out / 'cache' / name) == sha for name, sha in receipt.items())
    plan['cache_seed_copy'] = dict(seed=str(seed), files=len(receipt),
                                   sha256=hashlib.sha256(json.dumps(receipt, sort_keys=True).encode()).hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arm', required=True, choices=['frozen-v15', 'baseline', 'index', 'copy', 'combined'])
    parser.add_argument('--label', required=True)
    parser.add_argument('--rollout', type=int, choices=[1, 12], default=1)
    parser.add_argument('--updates', type=int, choices=[3, 38], default=3)
    parser.add_argument('--profile', action='store_true')
    parser.add_argument('--seed-cache')
    args = parser.parse_args()
    if args.updates == 38 and (args.rollout != 1 or args.profile or not args.seed_cache):
        parser.error('38-step run uses the original curriculum, without profiling, with an own-arm cache seed')
    if not args.label.replace('-', '').replace('_', '').isalnum():
        parser.error('Invalid label')
    plan = make_plan(args)
    env = dict(os.environ, **plan['environment'])
    assert env['ASCEND_RT_VISIBLE_DEVICES'] == plan['device_visibility'] == '14'
    out = Path(plan['output_dir'])
    out.mkdir(parents=True, exist_ok=False)
    integrity.root, integrity.plan = ROOT, plan
    integrity.ref = json.loads(REFERENCE.read_text())
    plan['runner_sha256'] = {name: integrity.sha(ROOT / name) for name in (
        'run_ablation_r3.py', 'training_worker_v15.py', 'profile_worker_v15.py', 'profile_integrity.py',
        'profile_bind.py', 'diagnostic_rollout.py', 'coverage_extension_npu.py', 'project_routes_v13.py')}
    plan['source_verification_before'] = integrity.verify()
    seed_cache(plan, out, args.seed_cache)
    (out / 'launch.json').write_text(json.dumps(plan, indent=2) + '\n')
    worker = 'profile_worker_v15.py' if args.profile else 'training_worker_v15.py'
    command = plan['command'][:6] + [str(ROOT / worker), '--plan', str(out / 'launch.json')]
    start = time.time()
    print('TRAINING_START', args.label, args.arm, args.rollout, flush=True)
    with (out / 'training.log').open('x') as log:
        child = subprocess.Popen(command, cwd=plan['model'], env=env, stdout=log,
                                 stderr=subprocess.STDOUT, start_new_session=True)
        while child.poll() is None:
            if (ROOT / 'HALT-device').exists() or time.time() - start > 5800:
                os.killpg(child.pid, signal.SIGTERM)
                try:
                    child.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL)
                break
            time.sleep(2)
        rc = child.wait()
    record = dict(returncode=rc, started=start, ended=time.time(), actual_command=command,
                  source_verification_after=integrity.verify())
    (out / 'exit.json').write_text(json.dumps(record, indent=2) + '\n')
    if rc == 0:
        summary = json.loads((out / 'run/summary.json').read_text())
        metrics = summary['metrics']
        assert summary['completed_optimizer_steps'] == len(metrics) == args.updates
        assert [m['step'] for m in metrics] == list(range(1, args.updates + 1))
        expected = [args.rollout] * 3 if args.updates == 3 else [1] * 16 + [n for n in range(2, 13) for _ in range(2)]
        assert [m['rollout_steps'] for m in metrics] == expected
        assert all(m['grad_ok'] and math.isfinite(m['loss']) for m in metrics)
        if args.profile:
            cases = json.loads((out / 'cases.json').read_text())
            assert cases['status'] == 'complete' and cases['completed_optimizer_steps'] == 3
            (out / 'diagnostic-validation.json').write_text(json.dumps(dict(
                record, source_unchanged=True, loss=[m['loss'] for m in metrics], grad_ok=True, updates=3), indent=2))
        seconds = sum(m['end_to_end_step_seconds'] for m in metrics)
        flops = sum(m['training_flops'] for m in metrics) / 1e12
        if args.updates == 38:
            assert abs(flops - 29434.23636529152) < 1e-8
        result = dict(arm=args.arm, rollout=args.rollout, step_seconds=[m['end_to_end_step_seconds'] for m in metrics],
                      losses=[m['loss'] for m in metrics], updates=args.updates, e2e_seconds=seconds,
                      useful_tflops=flops, mfu_percent=100 * flops / seconds / 365.13 if args.updates == 38 else None,
                      profile_enabled=args.profile, source=record['source_verification_after'])
        (out / 'timing-window.json').write_text(json.dumps(result, indent=2) + '\n')
        print(json.dumps({k: v for k, v in result.items() if k != 'source'}), flush=True)
    print('TRAINING_EXIT', args.label, rc, flush=True)
    raise SystemExit(rc)


if __name__ == '__main__':
    main()
