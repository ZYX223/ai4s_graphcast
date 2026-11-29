"""Compare the measured, uninterrupted parameter trajectory with the eight-update estimate."""
from pathlib import Path
import csv
import math
from evidence_utils import read, root, sha, write
from graphcast_bench.validation.loss_metrics import aggregate_comparisons
from graphcast_bench.validation.training_loss import REFERENCE_ID

schedule=read(root/'schedule.json')
stages=[read(root/x['tag']/'verified.json') for x in schedule]
assert len(stages)==12 and {x['pci'] for x in stages}=={read(root/'card.json')['pci']}
rows=[r for stage in stages for r in stage['rows']]
assert [r['update'] for r in rows]==list(range(1,39))
loss=aggregate_comparisons([s['comparison'] for s in stages],expected_updates=list(range(1,39)))
assert loss['trajectory_verified']
estimate=read(root/'result-80.json')
assert estimate['valid'] and estimate['reference']==REFERENCE_ID
assert sha(root/'frozen-h100-summary.json')=='1d85bc10ce1e8f51f45d9d0fe12d3f6c2404a35fe4f59d94e8254a1c181b9cbc'
h100=read(root/'frozen-h100-summary.json')
t_nv=h100['gpu_kernel_seconds']
assert math.isclose(t_nv,estimate['h100_full38_active_s']) and h100['completed_updates']==38
flops=estimate['fixed_useful_flops']
t=math.fsum(x['gpu_active_s'] for x in rows)
bw=100*flops/(estimate['bw_peak']*t)
nv=100*flops/(estimate['h100_peak']*t_nv)
relative=bw/nv*100
te=estimate['estimated_full38_gpu_active_s']
maxrow=max(rows,key=lambda r:r['relative_loss_pct'])
out=dict(status='completed',case=estimate['case'],scope=estimate['clock'],reference=REFERENCE_ID,updates=len(rows),
    card=read(root/'card.json'),fixed_useful_flops=flops,bw_peak_flops_s=estimate['bw_peak'],h100_peak_flops_s=estimate['h100_peak'],
    bw_active_s=t,h100_active_s=t_nv,estimated_active_s=te,actual_minus_estimate_s=t-te,actual_minus_estimate_percent=100*(t/te-1),
    bw_mfu_pct=bw,h100_mfu_pct=nv,relative_mfu_pct=relative,estimated_relative_mfu_pct=estimate['relative_fixed_workload_mfu_pct'],
    actual_minus_estimate_pp=relative-estimate['relative_fixed_workload_mfu_pct'],relative_target_pct=80,margin_pp=relative-80,
    relative_target_met=relative>=80,bw_rewritten_mfu_pct=100*estimate['rewritten_useful_flops']/(estimate['bw_peak']*t),
    loss_error_pct=loss['loss_error_percent'],loss_5pct_passed=loss['metric_passed'],max_relative_loss_pct=maxrow['relative_loss_pct'],
    max_relative_loss_update=maxrow['update'],last_update=rows[-1],peak_gib=max(s['peak_gib'] for s in stages),
    synchronized_s=math.fsum(r['sync_s'] for r in rows),per_stage=[dict(h=s['horizon'],updates=s['updates'],active_s=sum(r['gpu_active_s'] for r in s['rows']),peak_gib=s['peak_gib'],trace_sha256=s['trace_sha256'],report_sha256=s['report_sha256'],checkpoint_sha256=s['checkpoint_sha256']) for s in stages])
write(root/'loss-full38.json',loss)
with (root/'updates.csv').open('w') as f:
    writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
from compile_share import analyze
compile_report = analyze()
out['compile_wall_detail'] = 'compile-wall.json'
write(root/'full38-result.json',out)
print({k:v for k,v in out.items() if k!='per_stage'})
