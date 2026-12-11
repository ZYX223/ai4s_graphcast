"""Run the dated BW1100 presets. Each stage has its own process and an exclusive GPU check."""
import json
import tempfile
from pathlib import Path

from .catalog import read, sha256
from .devices import select
from .replay_container import Session, overlay


def write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')


def inference(session, options):
    # Each stage produces predictions on the GPU, then checks the saved frames on the CPU.
    settings = options['inference']
    stages = [1, settings['steps']] if options['recipe'] == 'full40' else [1]
    sampling_args = ['--warmup-steps', str(settings['warmup_steps']), '--repeats', str(settings['repeats'])]
    for steps in stages:
        stage = session.output / ('single' if steps == 1 else 'full40')
        stage.mkdir()
        mounts = [
            (session.linear, '/probe', 'ro'),
            (session.engine / 'inference', '/experiment', 'ro'),
            (session.engine / 'validation', '/validation', 'ro'),
            (stage, '/out', 'rw'),
            (session.assets['model'] / 'weights.npz', '/weights.npz', 'ro'),
        ]
        env = read(session.config / 'inference-env.json')
        env.update(
            ROCR_VISIBLE_DEVICES=str(session.device['index']),
            EXPECTED_PCI=session.device['pci'],
            PYTHONPATH='/release/src:/release/third_party/graphcast:/probe:/experiment:/validation',
        )
        print('Inference: {} step(s), {} rounds; {}'.format(steps, settings['repeats'], stage), flush=True)
        command = session.command(
            stage, mounts, env,
            ['/experiment/predictor.py', stage.name, 'merged', str(steps)] + sampling_args, True, '/probe',
        )
        session.launch(stage, command)

        cpu = dict(JAX_PLATFORMS='cpu', GC_VARIANT=env['GC_VARIANT'], PYTHONPATH=env['PYTHONPATH'])
        session.validate(stage, session.command(stage, mounts, cpu, ['/validation/verify.py', str(steps)] + sampling_args))
        result = read(stage / 'verified.json')
        if not result['all_internal_pass']:
            raise ValueError('H100 inference accuracy check failed')
        print('Verified +{} h: GPU active {:.3f} s, overall {:.4f}%, Z500 {:.4f}%'.format(
            steps * 6, result['gpu_active_s'], result['max_overall_percent'], result['max_z500_percent'],
        ), flush=True)


def training(session, stages, memory_fractions):
    root = session.output
    material = session.assets['training_programs']
    # Each run writes to its own copy of the compiled programs.
    overlay(session.engine / 'training', root)
    overlay(session.engine / 'validation', root / 'validation')
    overlay(session.config / 'training', root)
    for name in ('cache', 'artifacts', 'edge-artifacts'):
        overlay(material / name, root / name)
    from shutil import copyfile
    for name in ('training_ffi.so', 'warm-inventory.json'):
        copyfile(str(material / name), str(root / name))
    write(root / 'card.json', session.device)

    # The predecessor identifies the checkpoint; the horizon identifies the compiled program.
    pinned = read(session.config / 'training/cache-paths.json')
    schedule = []
    for stage in stages:
        h = stage['horizon']
        schedule.append(dict(
            tag='r%02d' % h,
            horizon=h,
            previous=schedule[-1]['tag'] if schedule else None,
            first=stage['updates'][0],
            last=stage['updates'][-1],
            jax_path=pinned[str(h)],
            memory_fraction=memory_fractions[str(h)],
        ))
    write(root / 'schedule.json', schedule)

    mounts = [(root, '/experiment', 'rw'), (session.linear, '/frozen', 'ro')]
    env = dict(PYTHONPATH='/experiment:/frozen:/release/src:/release/third_party/graphcast')
    cpu = dict(
        JAX_PLATFORMS='cpu',
        OPENBLAS_NUM_THREADS='1',
        PYTHONPATH='/experiment/validation:/experiment:/release/src:/release/third_party/graphcast',
    )
    for spec in schedule:
        tag = spec['tag']
        stage = root / tag
        stage.mkdir()
        scratch = stage / 'tmp-host'
        scratch.mkdir(mode=0o700)
        target = spec['jax_path']
        if not target.startswith('/experiment/') or '..' in Path(target).parts:
            raise ValueError('Invalid persistent cache mount')
        (root / Path(target).relative_to('/experiment')).mkdir(parents=True, exist_ok=True)
        cache = root / 'cache/jax' / ('h%02d' % spec['horizon'])
        print('Training {}: updates {}..{}; {}'.format(tag, spec['first'], spec['last'], stage), flush=True)
        command = session.command(
            stage, mounts + [(cache, target, 'rw'), (scratch, '/tmp', 'rw')], env,
            ['/experiment/stage.py', tag], True,
        )
        session.launch(stage, command)
        session.validate(stage, session.command(
            stage, mounts, cpu, ['/experiment/validation/verify_stage.py', tag],
        ))

    if schedule[-1]['last'] == 38:
        session.validate(root, session.command(root, mounts, cpu, ['/experiment/validation/final_report.py']))
        result = read(root / 'full38-result.json')
        if not result['loss_5pct_passed']:
            raise ValueError('38-update loss exceeds the frozen H100 threshold')
        print('Verified 38 updates. GPU active {:.3f} s, MFU {:.4f}%, loss error {:.5f}%'.format(
            result['bw_active_s'], result['bw_mfu_pct'], result['loss_error_pct'],
        ), flush=True)


def run(release, plan, environment, args, work, output):
    if output is None:
        parent = work / 'runs' / release.name
        parent.mkdir(parents=True, exist_ok=True)
        output = Path(tempfile.mkdtemp(prefix=plan['case'] + '-' + plan['workload'] + '-', dir=str(parent)))
    print('Results: ' + str(output), flush=True)
    device, = select('bw1100', 1, args.devices)
    write(output / 'context.json', dict(
        plan=plan, device=device, release_sha256=sha256(release / 'release.json'),
    ))
    session = Session(release, plan, environment, output, device)
    code = 1
    try:
        if plan['kind'] == 'inference':
            inference(session, plan['run_options'])
        else:
            training(session, plan['run_options']['training']['stages'], plan['training_memory_fractions'])
        code = 0
    finally:
        (output / 'exit-code.txt').write_text(str(code) + '\n')
        session.restore_owner()
    return code
