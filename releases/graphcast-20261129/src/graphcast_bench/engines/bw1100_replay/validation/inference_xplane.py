"""Physical kernel timing from full native XSpace, with named rollout ranges."""
import argparse,collections,csv,hashlib,json,re,statistics,sys
from pathlib import Path

def union(rows):
 total=0;end=None
 for a,b in sorted(rows):
  if b<a:raise ValueError('Reversed interval')
  total+=max(0,b-max(a,end if end is not None else a));end=max(b,end if end is not None else b)
 return total

def capture(space,label):
 if space.errors:raise ValueError(list(space.errors))
 devices=[p for p in space.planes if p.name.startswith('/device:GPU:')]
 if len(devices)!=1:raise ValueError('Expected one GPU plane')
 ranges=[]
 for p in space.planes:
  if p.name!='/host:CPU':continue
  ids={k for k,v in p.event_metadata.items() if v.name=='graphcast-inference-'+label}
  for line in p.lines:
   for e in line.events:
    if e.metadata_id in ids:
     a=line.timestamp_ns+e.offset_ps//1000;ranges.append((a,a+e.duration_ps//1000))
 if len(ranges)!=1:raise ValueError('Missing or duplicate named rollout annotation')
 lo,hi=ranges[0];result=dict(range_ns=[lo,hi],kernels=[],copies=[],outside_kernels=[])
 p=devices[0]
 for line in p.lines:
  if not line.name.startswith('Stream #'):continue
  for e in line.events:
   name=p.event_metadata[e.metadata_id].name;a=line.timestamp_ns+e.offset_ps//1000;b=a+e.duration_ps//1000
   category='copies' if name.lower().startswith(('memcpy','memset')) else 'kernels'
   if lo<=a and b<=hi:result[category].append((a,b,name))
   elif a<hi and lo<b:raise ValueError('Event straddles rollout capture boundary: '+name)
   elif category=='kernels':result['outside_kernels'].append((a,b,name))
 if not result['kernels']:raise ValueError('No physical kernels within rollout')
 return result

def main():
 from tensorflow.tsl.profiler.protobuf import xplane_pb2
 p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--output',type=Path,required=True);p.add_argument('--flagtree-log',type=Path);a=p.parse_args()
 if (a.root/'python-exit-code.txt').read_text().strip()!='0':raise ValueError('Failed model process')
 report=json.loads((a.root/'run/report.json').read_text());steps=report['measured_steps'];rounds=report['repeats']
 if report['status']!='completed' or (steps,rounds) not in ((1,1),(40,3)):raise ValueError('Incomplete/unexpected model workload')
 rows=[];events=[];summaries=[]
 for row in report['rows']:
  paths=list((a.root/'run/jax-trace'/row['run']).rglob('*.xplane.pb'))
  if len(paths)!=1:raise ValueError('Missing/ambiguous round trace')
  raw=paths[0].read_bytes();space=xplane_pb2.XSpace();space.ParseFromString(raw);r=capture(space,row['run'])
  kernels=r['kernels'];counts=collections.Counter(n for _,_,n in kernels)
  gemms=sum(c for n,c in counts.items() if n.startswith('Cijk_'))
  mx=sum(c for n,c in counts.items() if n.startswith('Cijk_') and '_MX_' in n)
  rne=sum(c for n,c in counts.items() if 'round_rne' in n)
  if (gemms,mx,rne)!=(84*steps,81*steps,89*steps):raise ValueError('Actual GEMM/XF32/RNE trace count mismatch: '+str((gemms,mx,rne)))
  if r['outside_kernels']:raise ValueError('Unexpected compute outside formal rollout annotation')
  calls=[json.loads(l) for l in (a.root/'gemm.jsonl').read_text().splitlines() if l.strip()]
  calls=[c for c in calls if c['label']==row['run']]
  if len(calls)!=gemms or not all(c['mode']==1 and c['rne_inputs'] is True and c['status']==0 for c in calls):raise ValueError('RNE/rocBLAS log not consistent with actual trace')
  counts_api=dict(collections.Counter(c['api'] for c in calls))
  gpu=union((x,y) for x,y,_ in kernels)/1e9;copy=union((x,y) for x,y,_ in r['copies'])/1e9
  rows.append(dict(round=row['round'],steps=steps,gpu_kernel_union_seconds=gpu,gpu_kernel_sum_seconds=sum(y-x for x,y,_ in kernels)/1e9,
    memcpy_memset_union_seconds=copy,apply_sum_seconds=row['apply_sum_seconds'],rollout_wall_seconds=row['rollout_wall_seconds'],
    kernel_events=len(kernels),rocblas_gemm=gemms,xf32_mx=mx,fp32_k4_fallback=gemms-mx,rne_kernel_events=rne,api_counts=counts_api,
    trace=str(paths[0]),trace_sha256=hashlib.sha256(raw).hexdigest(),trace_warnings=list(space.warnings),annotation_ns=r['range_ns']))
  for begin,end,name in kernels:events.append(dict(round=row['round'],start_ns=begin,end_ns=end,duration_ns=end-begin,kernel=name))
  for name,count in counts.items():
   durations=[b-a for a,b,n in kernels if n==name]
   summaries.append(dict(round=row['round'],kernel=name,calls=count,total_ms=sum(durations)/1e6,mean_ms=statistics.mean(durations)/1e6))
 if len(rows)!=rounds:raise ValueError('Missing rounds')
 proof={}
 if a.flagtree_log:
  log=a.flagtree_log.read_text();compiled=set(re.findall(r'XLA_FLAGTREE_COMPILATION_SEMANTIC_CONTRACT_PASS kernel=([\w.]+)',log))
  actual={e['kernel'] for e in events};matched=actual&compiled
  if not matched:raise ValueError('No executed kernels matched actual FlagTree compilation audit')
  proof=dict(log=str(a.flagtree_log),sha256=hashlib.sha256(log.encode()).hexdigest(),executed_names_with_compilation_contract=sorted(matched),scope='Matched actual physical kernel names to FlagTree compilation logs; not blanket coverage of all kernels')
 output=dict(status='validated',rows=rows,flagtree_proof=proof,
  gpu_kernel_union_median_seconds=statistics.median(r['gpu_kernel_union_seconds'] for r in rows),
  apply_sum_median_seconds=statistics.median(r['apply_sum_seconds'] for r in rows),rollout_wall_median_seconds=statistics.median(r['rollout_wall_seconds'] for r in rows),
  timing='Full raw XSpace; physical stream kernels within named formal-rollout annotation; integer-ns interval union. Copies/memsets separate; warmup, compilation, writing excluded.',
  limitation='Single-step timing is screening only. CPU work overlaps GPU; wall minus kernel is not CPU-only time. No MFU or formal normalized efficiency claim.')
 a.output.mkdir(exist_ok=False,parents=True)
 (a.output/'summary.json').write_text(json.dumps(output,indent=2)+'\n')
 for name,data in [('kernel-events.csv',events),('kernel-details.csv',summaries),('rounds.csv',rows)]:
  with (a.output/name).open('w') as f:
   w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
 print(json.dumps({k:v for k,v in output.items() if k not in ('rows','flagtree_proof')},indent=2))

if __name__=='__main__':main()
