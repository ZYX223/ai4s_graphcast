"""CPU preflight and a single bounded diagnostic worker; never restart."""
import argparse,datetime,hashlib,json,os,subprocess,time
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('arm',choices=['native','candidate']);p.add_argument('--preflight-only',action='store_true');a=p.parse_args()
root=Path(__file__).resolve().parent;c=json.loads((root/'config.json').read_text())
plan=json.loads((root/(a.arm+'-plan.json')).read_text());out=Path(plan['output_dir'])
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()
def verify(inputs=True):
    from path_contract import validate_output_paths
    validate_output_paths(plan)
    source=Path(plan['new_source']);manifest=source/'retest-source-manifest.json'
    assert sha(manifest)==c['source_manifest_sha256']
    rows=json.loads(manifest.read_text());assert len(rows)==2985
    for rel,digest in rows.items():assert sha(source/rel)==digest,rel
    for rel,digest in c['model_files'].items():assert sha(Path(plan['model'])/rel)==digest,rel
    for path,digest in c['runtime_files'].items():assert sha(path)==digest,path
    if inputs:
        for path,digest in plan['input_file_sha256'].items():assert sha(path)==digest,path
    return dict(at=datetime.datetime.now().astimezone().isoformat(),source_manifest_sha256=c['source_manifest_sha256'],source_files=len(rows),model_files=len(c['model_files']),inputs_verified=inputs)
if a.preflight_only:
    f=root.parent/(a.arm+'-preflight.json');assert not f.exists();f.write_text(json.dumps(verify(),indent=2));raise SystemExit(0)
assert not out.exists();out.mkdir();
from cache_seed import seed_cache
seed_cache(c,plan,out)
before=verify(inputs=False);(out/'launch.json').write_text(json.dumps(plan,indent=2))
env=dict(os.environ);env.update(plan['environment']);env.pop('PYTHONPATH',None)
cmd=['/usr/bin/python3','-S',str(root/'bootstrap.py'),str(root/'worker.py'),'--plan',str(out/'launch.json')]
env.update(RANK='0',LOCAL_RANK='0',WORLD_SIZE='1',LOCAL_WORLD_SIZE='1',MASTER_ADDR='127.0.0.1',MASTER_PORT=str(c['master_port']))
(out/'run.started').write_text(datetime.datetime.now().astimezone().isoformat())
started=time.time()
with (out/'training.log').open('x') as log:
    z=subprocess.run(['timeout','--signal=TERM','--kill-after=30s',str(c['worker_timeout_seconds'])+'s',*cmd],cwd=plan['model'],env=env,stdout=log,stderr=subprocess.STDOUT)
record=dict(returncode=z.returncode,started_unix=started,ended_unix=time.time(),actual_command=cmd,before=before)
try:record['after']=verify(inputs=False)
except BaseException as e:record['source_after_error']=repr(e)
(out/'exit.json').write_text(json.dumps(record,indent=2))
if z.returncode:raise SystemExit(z.returncode)
assert 'after' in record
assert json.loads((out/'timing-complete.json').read_text())['actual_updates'] in (8,9)
