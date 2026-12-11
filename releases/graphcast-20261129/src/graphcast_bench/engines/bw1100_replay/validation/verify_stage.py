"""Validate one independent XSpace capture and the adjacent training checkpoints."""
import math
import sys
from pathlib import Path


def measured_rows(report, loss, labels, physical, trace, stage, horizon, proof):
    from evidence_utils import read

    rows = []
    for update, paired, label in zip(report['rows'], loss['rows'], labels):
        number = update['update']
        gradient = update['gradient_norm']
        delta = update['parameter_update']['max_abs']
        assert math.isfinite(gradient) and gradient > 0
        assert math.isfinite(delta) and (delta > 0 if update['lr'] else delta == 0)
        assert len(update['micro_losses']) == 2 and all(map(math.isfinite, update['micro_losses']))

        kernels, active = physical[label]
        assert math.isclose(active, trace['gpu_active_seconds'][label], rel_tol=0, abs_tol=1e-9)
        native = sum(n for k, n in kernels.items() if k.startswith('Cijk') and k != 'Cijk_S_PostGSU')
        hybrid = read(stage / ('hybrid-update-%02d.json' % number))
        assert update['gemm'] == hybrid['native'] == dict(calls=native, rounded=native)
        assert native == 2 * proof['warmup_gemm_calls'] > 0
        for prefix, symbol in [('dW/', 'training_gemm'), ('dW/', 'sum_partials'), ('forward/', 'tiny_kernel')]:
            expected = sum(n for k, n in hybrid['logical'].items() if k.startswith(prefix))
            assert kernels[symbol] == expected, (number, symbol)
        rows.append(dict(
            update=number, h=horizon, loss_bw=update['loss'], loss_ref=paired['reference_loss'],
            relative_loss_pct=paired['relative_error_percent'], gpu_active_s=active,
            sync_s=update['synchronized_update_seconds'], native_gemms=native,
        ))
    return rows


def verify_model_path(stage, horizon):
    from evidence_utils import read

    manifest = read(stage / 'candidate-manifest.json')
    assert manifest['environment']['XLA_MODE'] == 'fl_only'
    targets = [('decoder-ln-audit.json', 'encoder_edges_mesh2grid_layer_norm'),
               ('second-edge-ln-audit.json', 'processor_edges_0_mesh2grid_layer_norm')]
    for filename, target in targets:
        audit = read(stage / filename)
        assert audit == dict(target='mesh2grid_gnn/~_networks_builder/' + target, shape=[3114720, 1, 512], tile=32), audit
    for name, modules in [('node', 16), ('cross', 2)]:
        audit = read(stage / (name + '-projection-audit.json'))
        assert audit['horizon'] == horizon and len(set(audit['modules'])) == modules
        assert min(audit['native_hlo_gemms'].values()) > 0
    if horizon == 12:
        assert read(stage / 'aot-loaded.json')['worker'] == 'second_edge_worker'


def main(tag):
    from cache_proof import verify_reload
    from evidence_utils import admission, intervals, read, root, sha, write
    from graphcast_bench.training.resume import validate_resume
    from graphcast_bench.validation.completion import _validate_common
    from graphcast_bench.validation.training_loss import compare_reports, REFERENCE_SHA
    from graphcast_bench.validation.training_trace import validate_training_trace

    run = root / tag
    stage = run / 'stage'
    spec = next(row for row in read(root / 'schedule.json') if row['tag'] == tag)
    horizon = spec['horizon']
    expected = list(range(spec['first'], spec['last'] + 1))
    for filename, digest in read(root / 'model-lock.json').items():
        assert sha(root / filename) == digest, filename
    peak = admission(run)
    report = _validate_common(stage, 'training-stage')[-1]
    assert report['rollout'] == horizon and report['warmup_iters'] == 1
    assert [row['update'] for row in report['rows']] == expected
    assert not report['tiny'] and not report['preflight']

    checkpoint = validate_resume(stage / 'checkpoint.pkl')
    assert checkpoint['checkpoint_reload']['optimizer_counters'] == [expected[-1]]
    if spec['previous']:
        prior = validate_resume(root / spec['previous'] / 'stage/checkpoint.pkl')
        for tree in ('params', 'optimizer'):
            assert report['initial_' + tree + '_sha256'] == prior['checkpoint_reload'][tree + '_sha256']

    reference = Path('/reference')
    manifest = reference / 'REFERENCE.json'
    assert sha(manifest) == REFERENCE_SHA
    ref = reference / ('training/full38/r%02d/report.json' % horizon)
    meta, = [row for row in read(manifest)['training']['reports'] if Path(row['path']).parent.name == ref.parent.name]
    assert sha(ref) == meta['sha256']
    loss = compare_reports(report, read(ref))

    verify_model_path(stage, horizon)
    proof = read(stage / 'warmup-rne-proof.json')
    assert proof['status'] == 'passed'
    labels = ['train-update-%02d' % number for number in expected]
    trace = validate_training_trace(stage / 'jax-trace', labels)
    physical = intervals(Path(trace['trace']), 'train-update-')
    rows = measured_rows(report, loss, labels, physical, trace, stage, horizon, proof)
    write(run / 'verified.json', dict(
        tag=tag, horizon=horizon, updates=expected, rows=rows, peak_gib=peak,
        report_sha256=sha(stage / 'report.json'), checkpoint_sha256=report['checkpoint_sha256'],
        reference_sha256=meta['sha256'], trace_sha256=trace['trace_sha256'],
        pci=read(run / 'admission.json')['pci'], comparison=loss,
    ))
    print('Verified h%d, updates %d..%d, GPU active %.3fs, interval loss %.4f%%' % (
        horizon, expected[0], expected[-1], sum(row['gpu_active_s'] for row in rows), loss['loss_error_percent'],
    ), flush=True)
    verify_reload(run, spec)


if __name__ == '__main__':
    main(sys.argv[1])
