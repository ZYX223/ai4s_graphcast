"""Run index-on control or hybrid training with preserved model/runtime sources."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import time

import profile_integrity as integrity
from run_ablation_r3 import REFERENCE, ROOT, make_plan


def write(out, name, payload):
    (out / name).write_text(json.dumps(payload, indent=2) + '\n')


def seed_triton(plan, out, args):
    # For diagnostics, copy the previously measured index-on run's exact Triton
    # bytes to each fresh workspace.  Formal own38 uses an independent R1
    # preparation from that arm, including its own routing policy and method.
    origin = (ROOT / 'runs' / args.seed_cache).resolve()
    assert origin.is_relative_to(ROOT / 'runs')
    donor = json.loads((origin / 'launch.json').read_text())
    done = json.loads((origin / 'exit.json').read_text())
    assert done['returncode'] == 0 and donor['arm'] == 'index' and donor['requested_updates'] == 3
    for key in ('model_manifest_sha256', 'expected_manifest_sha256', 'diagnostic_runner_sha256',
                'device_visibility', 'input_file_sha256'):
        assert donor[key] == plan[key], ('seed identity', key)
    for key in ('GRAPHCAST_OPT_STATIC_GATHER', 'GRAPHCAST_OPT_FEEDBACK', 'GRAPHCAST_FLAGGEMS_OPS',
                'PYTHONPATH', 'TRITON_ALL_BLOCKS_PARALLEL', 'GEMS_VENDOR'):
        assert donor['environment'][key] == plan['environment'][key], ('seed environment', key)
    if args.updates == 38:
        assert donor['representative_rollout'] == 1 and args.rollout == 1
        for key in ('matrix_policy', 'matrix_method', 'runner_sha256'):
            assert donor[key] == plan[key], ('own-arm seed identity', key)
    origin = origin / 'cache/triton'
    dest = out / 'cache/triton'
    files = {str(p.relative_to(origin)): integrity.sha(p) for p in origin.rglob('*') if p.is_file()}
    assert files
    shutil.copytree(origin, dest)
    assert all(integrity.sha(dest / name) == digest for name, digest in files.items())
    plan['cache_seed_copy'] = dict(seed=str(origin), files=len(files),
                                   sha256=hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--policy', choices=['control', 'hybrid'], required=True)
    parser.add_argument('--label', required=True)
    parser.add_argument('--rollout', type=int, choices=[1, 12], default=12)
    parser.add_argument('--updates', type=int, choices=[3, 38], default=3)
    parser.add_argument('--seed-cache', required=True)
    parser.add_argument('--qualification', default='hybrid-mm-functional-qual1126')
    args = parser.parse_args()
    for label in (args.label, args.seed_cache, args.qualification):
        if not label.replace('-', '').replace('_', '').isalnum():
            parser.error('Invalid artifact label')
    args.arm, args.profile = 'index', False
    plan = make_plan(args)
    out = Path(plan['output_dir'])
    env = dict(os.environ, **plan['environment'])
    assert env['ASCEND_RT_VISIBLE_DEVICES'] == plan['device_visibility'] == '14'
    assert env['GRAPHCAST_OPT_STATIC_GATHER'] == '1' and env['GRAPHCAST_OPT_FEEDBACK'] == '0'
    plan.update(matrix_policy=args.policy, matrix_method=None, observer='none',
                comparison_contract='Index-on fixed FP32/HF32 GraphCast; native bypass only for qualified shape/layout signatures')
    if args.policy == 'hybrid':
        qual = ROOT / 'operator' / args.qualification
        done = json.loads((qual / 'done.json').read_text())
        assert done['qualified'] == 5
        plan.update(matrix_method=done['method'], qualification_sha256=integrity.sha(qual / 'qualification.json'))
    plan['runner_sha256'] = {name: integrity.sha(ROOT / name) for name in (
        'run_hybrid_mm_ablation_r2.py', 'training_worker_hybrid_mm_r2.py', 'hybrid_mm_routing_r2.py',
        'run_ablation_r3.py', 'training_worker_v15.py', 'profile_integrity.py', 'diagnostic_rollout.py',
        'coverage_extension_npu.py', 'project_routes_v13.py')}
    out.mkdir(parents=True, exist_ok=False)
    integrity.root, integrity.plan = ROOT, plan
    integrity.ref = json.loads(REFERENCE.read_text())
    plan['source_verification_before'] = integrity.verify()
    seed_triton(plan, out, args)
    write(out, 'launch.json', plan)
    command = plan['command'][:6] + [str(ROOT / 'training_worker_hybrid_mm_r2.py'), '--plan', str(out / 'launch.json')]
    started = time.time()
    print('MATRIX_TRAINING_START', args.label, args.policy, args.rollout, flush=True)
    with (out / 'training.log').open('x') as log:
        child = subprocess.Popen(command, cwd=plan['model'], env=env, stdout=log,
                                 stderr=subprocess.STDOUT, start_new_session=True)
        while child.poll() is None:
            if (ROOT / 'HALT-device').exists() or time.time() - started > 5800:
                os.killpg(child.pid, signal.SIGTERM)
                try:
                    child.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL)
                break
            time.sleep(2)
        rc = child.wait()
    record = dict(returncode=rc, started=started, ended=time.time(), actual_command=command,
                  source_verification_after=integrity.verify())
    write(out, 'exit.json', record)
    if rc == 0:
        route = json.loads((out / 'hybrid-matrix-routing.json').read_text())
        if args.policy == 'hybrid':
            assert route['method'] == plan['matrix_method']
            assert all(route['route_counts'].get(f'{op}_{implementation}', 0) > 0
                       for op in ('mm', 'addmm') for implementation in ('flaggems', 'native')), route
        else:
            assert not route['native_cases']
        summary = json.loads((out / 'run/summary.json').read_text())
        metrics = summary['metrics']
        assert summary['completed_optimizer_steps'] == len(metrics) == args.updates
        assert [m['step'] for m in metrics] == list(range(1, args.updates + 1))
        expected = [args.rollout] * 3 if args.updates == 3 else [1] * 16 + [n for n in range(2, 13) for _ in range(2)]
        assert [m['rollout_steps'] for m in metrics] == expected
        assert all(m['grad_ok'] and math.isfinite(m['loss']) for m in metrics)
        seconds = sum(m['end_to_end_step_seconds'] for m in metrics)
        flops = sum(m['training_flops'] for m in metrics) / 1e12
        if args.updates == 38:
            assert abs(flops - 29434.23636529152) < 1e-8
        result = dict(arm='index', matrix_policy=args.policy, matrix_method=plan['matrix_method'], rollout=args.rollout,
                      step_seconds=[m['end_to_end_step_seconds'] for m in metrics], losses=[m['loss'] for m in metrics],
                      updates=args.updates, e2e_seconds=seconds, useful_tflops=flops, profile_enabled=False,
                      mfu_percent=100 * flops / seconds / 365.13 if args.updates == 38 else None,
                      route_counts=route['route_counts'], native_cases=route['native_cases'])
        write(out, 'timing-window.json', result)
        print(json.dumps(result), flush=True)
    print('MATRIX_TRAINING_EXIT', args.label, rc, flush=True)
    raise SystemExit(rc)


if __name__ == '__main__':
    main()
