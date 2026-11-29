"""Report compile/setup wall time with two explicit end-to-end boundaries."""
from pathlib import Path
from evidence_utils import read, write, root
import math

def analyze():
    stages=[]
    prior_exit=None
    for spec in read(root/'schedule.json'):
        run=root/spec['tag']; stage=run/'stage'
        r=read(stage/'report.json')
        a=read(run/'admission.json')['time']
        end=(run/'exit-code').stat().st_mtime
        assert (run/'exit-code').read_text().strip()=='0' and r['status']=='completed'
        compile_s=r['compile_seconds']
        wall_s=end-a
        assert 0<compile_s<=r['total_main_seconds']<=wall_s
        stages.append(dict(h=spec['horizon'],from_update=spec['first'],to_update=spec['last'],
            kind='trace + lower + checked AOT load' if spec['horizon']==12 else 'trace + lower + verified JAX cache load',
            compile_phase_s=compile_s,worker_main_s=r['total_main_seconds'],launch_to_exit_s=wall_s,
            launch_to_exit_share_pct=100*compile_s/wall_s,admission_ts=a,container_exit_ts=end,
            interval_since_prev_s=(a-prior_exit if prior_exit else 0),
            cached_loss_programs=[p.name for p in sorted((root/'cache/jax'/('h%02d'%spec['horizon'])).glob('jit_loss_apply-*-cache'))]))
        prior_exit=end
    total=stages[-1]['container_exit_ts']-stages[0]['admission_ts']
    active_jobs=math.fsum(x['launch_to_exit_s'] for x in stages)
    comp=math.fsum(x['compile_phase_s'] for x in stages)
    aot=read(root/read(root/'schedule.json')[-1]['tag']/'stage/aot-timing.json')
    assert abs(active_jobs+sum(x['interval_since_prev_s'] for x in stages)-total)<0.001
    report=dict(horizons=stages,sequenced_wall_s=total,job_wall_sum_s=active_jobs,
        interstage_s=total-active_jobs,compile_phase_total_s=comp,
        compile_fraction_of_sequenced_wall_pct=100*comp/total,
        compile_fraction_of_job_wall_pct=100*comp/active_jobs,
        first11_trace_lower_cache_load_s=comp-stages[-1]['compile_phase_s'],
        first11_fraction_of_sequenced_wall_pct=100*(comp-stages[-1]['compile_phase_s'])/total,
        h12_trace_lower_load_s=stages[-1]['compile_phase_s'],h12_aot_breakdown=aot,
        h12_other_trace_lower_and_setup_s=stages[-1]['compile_phase_s']-aot['checked_aot_call_s'],
        scope='Start of first guarded container launch through final training container exit; includes intermediate admission, checkpoint validation, and interruptions between stage containers. GPU active and E2E are separate.')
    write(root/'compile-wall.json',report)
    return report
