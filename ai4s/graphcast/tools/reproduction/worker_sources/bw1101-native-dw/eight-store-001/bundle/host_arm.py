"""Immutable task identity, fresh host resource gate, private lock and bounded exec."""
import datetime,fcntl,hashlib,json,os,subprocess,sys,time,traceback
from pathlib import Path
from launch_guards import hygon
root=Path(__file__).resolve().parent;c=json.loads((root/'config.json').read_text());arm=sys.argv[1]
assert arm=='candidate';task=root.parent;out=task/(arm+'-host');out.mkdir(exist_ok=False)
def write(name,d): (out/name).write_text(json.dumps(d,indent=2))
def checked(cmd,timeout=90):
    p=subprocess.run(cmd,capture_output=True,text=True,timeout=timeout)
    assert p.returncode==0,(cmd,p.returncode,p.stdout,p.stderr)
    return p.stdout
lock=(task/'gpu.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
write('host.started',dict(epoch=time.time(),at=datetime.datetime.now().astimezone().isoformat(),pid=os.getpid()))
rc=1
try:
    for name,digest in json.loads((root/'bundle-manifest.json').read_text()).items():
        assert hashlib.sha256((root/name).read_bytes()).hexdigest()==digest,name
    owner=json.loads((task/(arm+'-owner.json')).read_text())
    assert owner['platform']=='hygon' and owner['verified'] is True and owner['owner_user_id']=='b15a206c-335a-4add-92e5-45ab3575606a'
    assert 0<=time.time()-owner['verified_epoch']<=3600 and owner['assignment_source']
    actual=json.loads(checked(['docker','inspect',c['container']]))[0]
    assert actual['Id']==c['container_id'] and actual['Image']==c['image_id'] and actual['State']['Running']
    assert sorted(actual['Mounts'],key=lambda x:x['Destination'])==sorted(c['mounts'],key=lambda x:x['Destination'])
    assert __import__('shutil').disk_usage(task).free>20*1024**3,'insufficient independent cache storage'
    write('environment.json',dict(container_id=actual['Id'],image_id=actual['Image'],mounts=actual['Mounts'],verified_epoch=time.time()))
    subprocess.run(['docker','exec',c['container'],'python3','-S',c['inside_bundle']+'/run_arm.py',arm,'--preflight-only'],check=True,timeout=600,stdout=open(out/'preflight.log','x'),stderr=subprocess.STDOUT)
    assert time.time()-owner['verified_epoch']<=3600,'owner record expired during CPU preflight'
    raw=checked(['/usr/local/hyhal/bin/hy-smi','--showpids','--showuse','--showmeminfo','vram','--showbus'])
    health=checked(['/usr/local/hyhal/bin/hy-smi','-d','0','--healthcheck'])
    (out/'host-smi.txt').write_text(raw);(out/'host-health.txt').write_text(health)
    matches=[]
    for n in Path('/sys/class/kfd/kfd/topology/nodes').iterdir():
        if not(n/'gpu_id').exists():continue
        props=dict(x.split(None,1) for x in (n/'properties').read_text().splitlines() if len(x.split(None,1))==2)
        if props.get('location_id')=='1280' and props.get('domain')=='0':matches.append(int((n/'gpu_id').read_text()))
    assert matches==[7876],matches
    proc=Path('/sys/class/kfd/kfd/proc');pids={p.name for p in proc.iterdir() if p.name.isdigit()}
    maps={pid:(proc/pid/'mem').read_text() for pid in pids};assert pids=={p.name for p in proc.iterdir() if p.name.isdigit()}
    write('kfd-maps.json',maps);gate=hygon(raw,health,maps,7876);gate['epoch']=time.time();write('gpu-gate.json',gate);assert gate['allowed'],gate
    write('gpu-dispatch.json',dict(epoch=time.time(),arm=arm,scope='8/9-update short timing; prediction only; no profiler or full38',owner_user_id=owner['owner_user_id']))
    z=subprocess.run(['timeout','--signal=TERM','--kill-after=30s',str(c['worker_timeout_seconds']+150)+'s','docker','exec',c['container'],'python3','-S',c['inside_bundle']+'/run_arm.py',arm],stdout=open(out/'container.log','x'),stderr=subprocess.STDOUT)
    rc=z.returncode
except BaseException:
    (out/'failure.txt').write_text(traceback.format_exc());raise
finally:
    write('host.exit.json',dict(returncode=rc,epoch=time.time(),at=datetime.datetime.now().astimezone().isoformat()))
    (out/'host.rc').write_text(str(rc)+'\n')
raise SystemExit(rc)
