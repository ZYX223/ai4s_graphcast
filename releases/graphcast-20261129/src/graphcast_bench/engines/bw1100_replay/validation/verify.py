"""Recompute GPU-active, compare saved outputs with each frozen reference, audit routing."""
from collections import Counter
import hashlib
import json
from math import isclose
import os
from pathlib import Path
from statistics import median
import sys

import verify_full40 as frozen
from graphcast_bench.validation.inference_comparison import compare_frames, load_frame, reference_files, check_sha

read = frozen.read
out = Path('/out')
probe = Path('/probe')
steps = int(sys.argv[1])
node = os.environ['GC_VARIANT'] in ('mesh16-decoder','mesh16-decoder-encoder')
decoder = os.environ['GC_VARIANT'] in ('mesh16-decoder','mesh16-decoder-encoder')
encoder_reuse = os.environ['GC_VARIANT'] == 'mesh16-decoder-encoder'
original = read(probe/'cases.json')
counts = {r['id']:r['occurrences'] for r in original}
if node:
    counts['327660_1536_512'] -= 16
    counts['327660_512_512'] += 16
    counts['40962_512_512'] += 32
if decoder:
    counts['3114720_1536_512'] -= 1
    counts['3114720_512_512'] += 1
    counts['40962_512_512'] += 1
    counts['1038240_512_512'] += 1
if encoder_reuse:
    counts['1618746_1536_512'] -= 1
    counts['1618746_512_512'] += 1
    counts['1038240_512_512'] += 1
    counts['40962_512_512'] += 1
step = out / f'steps-{steps}'
admission = read(out/'admission.json')
assert (out/'exit-code').read_text().strip() == '0' and not (out/'resource-interruption.json').exists()
assert admission['release_sha256'] == frozen.digest(Path('/release/release.json')), 'Wrong release at GPU admission'
assert admission['mode'] == 'exclusive at admission' and not admission['owners']
samples = [json.loads(l) for l in (out/'device-samples.jsonl').read_text().splitlines()]
assert samples and any(s['processes'] for s in samples) and all('error' not in s and all(p['own'] for p in s['processes']) for s in samples)
case = dict(read(Path('/release/configs/case.json')), lead_hours=steps*6)
prepared = Path('/materials/cases/operational-025deg-13l-b1/v1/prepared-inference')
for path, sha in case['assets'].items():
    check_sha(prepared/path, sha)
ref_report, refs = reference_files(Path('/reference'), steps)
assert ref_report['original_case_sha256'] == case['source_case_sha256'] and ref_report['data']==read(prepared/'manifest.json')
assert ref_report['mode']=='tf32' and ref_report['router_build'] is None
report = read(step/'report.json')
assert len(report['rounds'])==3 and report['steps']==steps and report['pci']==admission['pci']
assert read(out/'route.json')['reference']=='h100-earth-tf32-20261103-v1'
route = read(out/'route.json')['shapes']
assert route == read(probe/'routing.json')['merged']
frozen.STEPS=steps
expected=Counter()
for shape,variant in route.items():
    rec=read(probe/f'build-{shape}-{variant}/compiled/compiled.json')
    expected[rec['kernel_name']]+=counts[shape]
    if rec.get('round_block'): expected['round_input_kernel']+=counts[shape]
audit=read(step/'audit.json')
assert len(audit)==3*(5+steps)
for r in audit:
    assert r['native']==0 and r['custom']==counts and r['stream_rne']=={'3114720_1536_512':counts['3114720_1536_512']}
assert len(read(out/'coverage.json')) == 84
assert read(out/'mesh-audit.json')['actual_replacements']==16
timings = []
pairs = []
for result in report['rounds']:
    idx = result['round']
    for label,length in [(f'warm-{idx}',5),(f'round-{idx}',steps)]:
        seq=[r for r in audit if r['label']==label]
        assert [r['step'] for r in seq]==list(range(1,length+1))
    assert isclose(sum(r['seconds'] for r in seq), result['predictor_seconds'])
    measurement = frozen.gpu_time(out,idx,expected)
    assert 0 < measurement['gpu_active_s'] <= result['rollout_seconds']
    timings.append(dict(result, **measurement))
    pred=step/f'prediction-{idx}.nc'
    with load_frame(pred,case) as a:
        for j,path,_ in refs:
            with load_frame(path,case) as b:
                metric=compare_frames(a,b,case)
                assert len(metric['layers'])==78 and metric['internal_under_5_percent']
                pairs.append(dict(bw=idx,h100=j,overall_percent=metric['overall_mean_percent'],z500_percent=metric['z500_percent']))
s=median(r['gpu_active_s'] for r in timings)
def flops(c):
    return steps*sum(2*r['archive_rows']*r['K']*r['N']*c[r['id']] for r in original)
base=flops({r['id']:r['occurrences'] for r in original})
own=flops(counts)
summary=dict(variant=os.environ['GC_VARIANT'],steps=steps,pci=admission['pci'],card=admission['card'],rounds=timings,
             logical_linear_per_step=84,triton_gemm_per_step=sum(counts.values()),native_gemm_per_step=0,
             reference='h100-earth-tf32-20261103-v1',accuracy=pairs,all_internal_pass=True,
             max_overall_percent=max(p['overall_percent'] for p in pairs),max_z500_percent=max(p['z500_percent'] for p in pairs),
             gpu_active_s=s,predictor_s=median(x['predictor_seconds'] for x in timings),rollout_s=median(x['rollout_seconds'] for x in timings),
             fixed_flops=base,own_flops=own,fixed_mfu_percent=100*base/(s*170.3936e12),own_mfu_percent=100*own/(s*170.3936e12))
if steps==40:
    h100=read(Path('/reference/reference/h100-earth-tf32-20261103-v1/REFERENCE.json'))
    raw=read(Path('/reference')/h100['inference']['timing']['path'])
    assert raw['useful_flops_per_40_steps']==base
    summary['h100_mfu_percent']=raw['median_mfu_percent']
    summary['relative_fixed_mfu_percent']=100*summary['fixed_mfu_percent']/raw['median_mfu_percent']
(out/'verified.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
print({k:v for k,v in summary.items() if k not in ('rounds','accuracy')},flush=True)
