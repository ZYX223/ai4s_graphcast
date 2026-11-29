"""Validate one independent XSpace capture and the adjacent training checkpoints."""
import math
import sys
from pathlib import Path
from evidence_utils import admission, intervals, read, root, sha, write
from graphcast_bench.training.resume import validate_resume
from graphcast_bench.validation.completion import _validate_common
from graphcast_bench.validation.training_loss import compare_reports, REFERENCE_ID, REFERENCE_SHA
from graphcast_bench.validation.training_trace import validate_training_trace

tag = sys.argv[1]
run = root/tag
stage = run/'stage'
spec = next(x for x in read(root/'schedule.json') if x['tag'] == tag)
h = spec['horizon']
expected = list(range(spec['first'], spec['last']+1))
for filename, digest in read(root/'model-lock.json').items():
    assert sha(root/filename) == digest, filename
peak = admission(run)
report = _validate_common(stage,'training-stage')[-1]
assert report['rollout'] == h and report['warmup_iters'] == 1
assert [r['update'] for r in report['rows']] == expected
ckpt = validate_resume(stage/'checkpoint.pkl')
assert ckpt['checkpoint_reload']['optimizer_counters'] == [expected[-1]]
if spec['previous']:
    prior = validate_resume(root/spec['previous']/'stage/checkpoint.pkl')
    for tree in ('params','optimizer'):
        assert report['initial_'+tree+'_sha256'] == prior['checkpoint_reload'][tree+'_sha256']
reference = Path('/reference')
manifest = reference/'reference'/REFERENCE_ID/'REFERENCE.json'
assert sha(manifest) == REFERENCE_SHA
ref = reference/('training/r%02d/report.json'%h)
meta, = [row for row in read(manifest)['training']['reports'] if Path(row['path']).parent.name == ref.parent.name]
assert sha(ref) == meta['sha256']
loss = compare_reports(report,read(ref))
assert read(stage/'candidate-manifest.json')['environment']['XLA_MODE'] == 'fl_only'
assert not report['tiny'] and not report['preflight']
for filename, target in [('decoder-ln-audit.json', 'encoder_edges_mesh2grid_layer_norm'),('second-edge-ln-audit.json','processor_edges_0_mesh2grid_layer_norm')]:
    audit = read(stage/filename)
    assert audit == dict(target='mesh2grid_gnn/~_networks_builder/'+target,shape=[3114720,1,512],tile=32), audit
for name, modules in [('node',16),('cross',2)]:
    audit = read(stage/(name+'-projection-audit.json'))
    assert audit['horizon'] == h and len(set(audit['modules'])) == modules and min(audit['native_hlo_gemms'].values()) > 0
if h == 12:
    assert read(stage/'aot-loaded.json')['worker'] == 'second_edge_worker'
proof = read(stage/'warmup-rne-proof.json')
assert proof['status'] == 'passed'
labels = ['train-update-%02d'%u for u in expected]
trace = validate_training_trace(stage/'jax-trace',labels)
physical = intervals(Path(trace['trace']),'train-update-')
rows = []
for b,paired,label in zip(report['rows'],loss['rows'],labels):
    u = b['update']
    assert math.isfinite(b['gradient_norm']) and b['gradient_norm']>0
    delta = b['parameter_update']['max_abs']
    assert math.isfinite(delta) and (delta>0 if b['lr'] else delta==0)
    assert len(b['micro_losses'])==2 and all(map(math.isfinite,b['micro_losses']))
    kernels, active = physical[label]
    assert math.isclose(active,trace['gpu_active_seconds'][label],rel_tol=0,abs_tol=1e-9)
    native = sum(n for k,n in kernels.items() if k.startswith('Cijk') and k!='Cijk_S_PostGSU')
    hybrid=read(stage/('hybrid-update-%02d.json'%u))
    assert b['gemm']==hybrid['native']==dict(calls=native,rounded=native)
    assert native==2*proof['warmup_gemm_calls']>0
    for prefix,symbol in [('dW/', 'training_gemm'),('dW/', 'sum_partials'),('forward/', 'tiny_kernel')]:
        assert kernels[symbol]==sum(n for k,n in hybrid['logical'].items() if k.startswith(prefix)),(u,symbol)
    rows.append(dict(update=u,h=h,loss_bw=b['loss'],loss_ref=paired['reference_loss'],relative_loss_pct=paired['relative_error_percent'],
                     gpu_active_s=active,sync_s=b['synchronized_update_seconds'],native_gemms=native))
write(run/'verified.json',dict(tag=tag,horizon=h,updates=expected,rows=rows,peak_gib=peak,
     report_sha256=sha(stage/'report.json'),checkpoint_sha256=report['checkpoint_sha256'],reference_sha256=meta['sha256'],
     trace_sha256=trace['trace_sha256'],pci=read(run/'admission.json')['pci'],comparison=loss))
print('Verified h%d, updates %d..%d, GPU active %.3fs, interval loss %.4f%%'%(h,expected[0],expected[-1],sum(r['gpu_active_s'] for r in rows),loss['loss_error_percent']),flush=True)
from cache_proof import verify_reload
verify_reload(run,spec)
