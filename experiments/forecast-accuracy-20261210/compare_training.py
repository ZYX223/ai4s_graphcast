"""Add SFNO-style per-update diagnostics to the release's existing paired loss records."""
import argparse
import csv
import importlib.util
import json
import math
from pathlib import Path


def summarize(rows):
    values = []
    for i,(step, bw, nv) in enumerate(rows,1):
        if step != i or not all(map(math.isfinite,(bw,nv))):
            raise ValueError('Invalid update or reference loss at update %d' % i)
        relative = (100*abs(bw-nv)/abs(nv) if nv else (0.0 if bw==0 else None))
        values.append(dict(update=i,candidate=bw,reference=nv,relative_pct=relative))
    if not values:
        raise ValueError('Empty update interval')
    # JSON null denotes a nonzero candidate against a zero reference (unbounded error).
    worst=max(values,key=lambda r:float('inf') if r['relative_pct'] is None else r['relative_pct'])
    denom=sum(abs(r['reference']) for r in values)
    errors=[r['relative_pct'] for r in values if r['relative_pct'] is not None]
    return dict(count=len(values),interval_pct=100*sum(abs(r['candidate']-r['reference']) for r in values)/denom if denom else None,
                mean_pct=sum(errors)/len(values) if len(errors)==len(values) else None,
                unbounded_updates=[r['update'] for r in values if r['relative_pct'] is None],
                max_pct=worst['relative_pct'],worst_update=worst['update'],within5=sum(e<=5 for e in errors),
                rows=values)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('delivery',type=Path); p.add_argument('gencast_bw_source',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args(); base=a.delivery
    gc=base/'releases/graphcast-20261129/results/optimized-20261129/training/updates.csv'
    with gc.open() as f:
        records=list(csv.DictReader(f))
    if len(records)!=38 or [int(r['h']) for r in records]!=[1]*16+[h for h in range(2,13) for _ in range(2)]:
        raise ValueError('Unexpected GraphCast full38 schedule')
    results={'graphcast_full38':summarize((int(r['update']),float(r['loss_bw']),float(r['loss_ref'])) for r in records)}
    latest=json.loads((base/'results/graphcast-1a-20261209/current.json').read_text())
    if len(latest['rows'])!=16: raise ValueError('Incomplete h1')
    results['graphcast_latest_h1']=summarize((r['update'],r['candidate_loss'],r['reference_loss']) for r in latest['rows'])
    module=importlib.util.spec_from_file_location('gencast_losses',base/'releases/gencast-20261209/src/performance/train_compare.py')
    gate=importlib.util.module_from_spec(module);module.loader.exec_module(gate)
    ref=json.loads((base/'references/h100/gencast-025deg-13l-b1/v1/training/official200/summary.json').read_text())
    for route in ('flagtree-a2','rocblas'):
        bw=json.loads((a.gencast_bw_source/route/'runs/qk-official-200/output/summary.json').read_text())
        gate.compare(bw,ref)
        results['gencast_'+route]=summarize((a['update'],a['loss'],b['loss']) for a,b in zip(bw['updates'],ref['updates']))
    with a.output.open('x') as f: json.dump(results,f,indent=2,allow_nan=False)
    for k,v in results.items():print(k,{a:b for a,b in v.items() if a!='rows'})


if __name__=='__main__':main()
