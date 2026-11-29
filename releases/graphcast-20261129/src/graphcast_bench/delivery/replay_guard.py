"""Exclusive admission and KFD monitoring for a single paired GraphCast run."""
import datetime
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from graphcast_bench.delivery import devices

KFD = Path('/sys/class/kfd/kfd')



def gpu_id(pci):
    link = Path('/dev/dri/by-path/pci-' + pci + '-render').resolve(strict=True)
    for node in (KFD/'topology/nodes').iterdir():
        props = dict(line.split(None, 1) for line in (node/'properties').read_text().splitlines())
        if 'renderD' + props.get('drm_render_minor', '') == link.name:
            return (node/'gpu_id').read_text().strip()
    raise RuntimeError('Cannot identify physical GPU')


def read_number(path):
    try:
        return int(path.read_text().strip())
    except FileNotFoundError:
        return None


def sample(gid, cid, known_own=None):
    rows = []
    for process in (KFD/'proc').iterdir():
        if not process.name.isdigit():
            continue
        used = read_number(process/('vram_'+gid))
        cu = read_number(process/('stats_'+gid)/'cu_occupancy')
        if not used and not cu:
            continue
        pid = int(process.name)
        proc_dir = Path('/proc')/process.name
        try:
            start_tick = (proc_dir/'stat').read_text().rsplit(')',1)[1].split()[19]
        except (FileNotFoundError, ProcessLookupError):
            start_tick = None
        try:
            own = bool(cid) and cid in (proc_dir/'cgroup').read_text()
        except (FileNotFoundError, ProcessLookupError):
            own = False
        if known_own is not None:
            if own and start_tick is not None:
                known_own[pid] = start_tick
            elif pid in known_own:
                # Kernel teardown can clear cgroup membership before KFD releases
                # VRAM. A live reused PID has a different start tick.
                own = start_tick is None or known_own[pid] == start_tick
        rows.append(dict(pid=pid,own=own,vram_bytes=used,cu=cu))
    return dict(time=time.time(),processes=rows)


def admission(selected, gid, release):
    card, = selected
    index, pci = card['index'], card['pci']
    manifest = release / 'release.json'
    proc = devices.bw_guard().probe_processes()
    raw = json.loads(subprocess.check_output(['/opt/hyhal/bin/hy-smi','--showuse','--showmeminfo','vram','--json']))
    row = raw['card'+str(index)]
    owners = [int(pid) for pid,cards in proc['by_pid'].items() if index in cards]
    devices.admit('bw1100', selected)
    samples = [sample(gid, '')]
    if not proc['known'] or proc.get('unknown_pids') or owners or any(s['processes'] for s in samples):
        raise RuntimeError('No exclusive device admission on card {}'.format(index))
    return dict(mode='exclusive at admission',card=index,pci=pci,gpu_id=gid,owners=owners,
                time=time.time(),initial=row,samples=samples,
                release_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest())


def run_exclusive(cmd, run, selected, release):
    gid = gpu_id(selected[0]['pci'])
    name = cmd[cmd.index('--name')+1]
    admission_path=run/'admission.json'
    record=admission(selected,gid,release)
    admission_path.write_text(json.dumps(record,indent=2))
    print('START',name,'card',record['card'],'shared with',record['owners'],flush=True)
    stopped = False
    with (run/'output.log').open('w') as log, (run/'device-samples.jsonl').open('w',1) as out:
        job=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT)
        cid=''
        known_own = {}
        try:
            while job.poll() is None:
                if not cid:
                    probe=subprocess.run(['docker','inspect','--format','{{.Id}}',name],stdout=subprocess.PIPE,stderr=subprocess.DEVNULL)
                    if probe.returncode==0: cid=probe.stdout.decode().strip()
                try:
                    s=sample(gid,cid,known_own)
                except OSError as exc:
                    s=dict(time=time.time(),error=str(exc))
                out.write(json.dumps(s)+'\n')
                if cid and not stopped:
                    peers = [p for p in s.get('processes', []) if not p['own']]
                    if peers or 'error' in s:
                        stopped = True
                        (run/'resource-interruption.json').write_text(json.dumps(s, indent=2))
                        # cid is the immutable ID of the container created for this run.
                        subprocess.run(['docker','stop','-t','2',cid], check=False,
                                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                time.sleep(.5)
        except BaseException:
            # This stage has a unique container name. Stop only the container we started.
            subprocess.run(['docker', 'stop', '-t', '2', cid or name], check=False,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            if job.poll() is None:
                job.terminate()
            job.wait()
            (run/'exit-code').write_text(str(job.returncode)+'\n')
            raise
    if stopped and job.returncode == 0:
        (run/'child-exit-code').write_text('0\n')
        (run/'exit-code').write_text('75\n')
        return 75
    (run/'exit-code').write_text(str(job.returncode)+'\n')
    print('END',name,job.returncode,flush=True)
    return job.returncode
