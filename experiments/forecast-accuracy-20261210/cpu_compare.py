"""Run the offline field comparison in the pinned package Python. No GPU device is requested."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

p=argparse.ArgumentParser()
p.add_argument('model', choices=['graphcast','gencast'])
for key in ('reference','candidate','output'): p.add_argument(key,type=Path)
p.add_argument('--hours',type=int,nargs='+')
a=p.parse_args()
release=Path('/recovery/graphcast-delivery/releases/gencast-20261209')
sys.path.insert(0,str(release/'src'))
from gencast_pipeline import delivery as d
code=Path(__file__).resolve().parent
a.output.parent.mkdir(parents=True,exist_ok=True)
cmd=['docker','run','--rm','--network=none','--user',str(__import__('os').getuid())+':'+str(__import__('os').getgid()),
     '-e','PYTHONPATH=/gencast-deps','-e','OPENBLAS_NUM_THREADS=1','-e','OMP_NUM_THREADS=1','-e','PYTHONDONTWRITEBYTECODE=1',
     '-e','PYTHONWARNINGS=ignore::FutureWarning','-v',str(d.ENVIRONMENT/'conda-env')+':'+d.PREFIX+':ro','-v',str(d.OVERLAY)+':/gencast-deps:ro',
     '-v',str(code)+':/accuracy:ro','-v',str(a.reference.resolve(strict=True))+':/ref:ro',
     '-v',str(a.candidate.resolve(strict=True))+':/bw:ro','-v',str(a.output.parent.resolve())+':/results:rw',
     '--entrypoint',d.PREFIX+'/bin/python',d.IMAGE,'-Bu','/accuracy/compare_leads.py',a.model,'/ref','/bw','/results/'+a.output.name]
if a.hours:cmd+=['--hours']+[str(h) for h in a.hours]
record=a.output.parent/(a.output.name+'-inputs.json')
with record.open('x') as f:json.dump(dict(reference=str(a.reference),candidate=str(a.candidate),command=cmd),f,indent=2)
subprocess.run(cmd,check=True)
