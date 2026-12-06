"""Fail-closed parsing of recorded vendor SMI formats; no device imports."""
import json
import re
from pathlib import Path

SCOPE = 'CP38 R12 111-window evaluation'
ASCEND_HOSTS = tuple('910c-' + str(i) for i in range(108, 112))

def pci(value):
    m = re.fullmatch(r'0{4,8}:([0-9a-f]{2}):([0-9a-f]{2})\.([0-7])', value.lower())
    assert m, ('unknown PCI', value)
    return '0000:' + ':'.join(m.groups()[:2]) + '.' + m[3]

def owner(record, platform, now):
    assert record['platform'] == platform and record['scope'] == SCOPE
    assert record['verified'] is True and record['assignment_source'] and record['verified_at']
    assert re.fullmatch(r'user://[0-9a-f-]{36}', record['owner_user_id'])
    assert 0 <= now - record['verified_epoch'] <= 3600

def canonical_mounts(value):
    assert len({x['Destination'] for x in value}) == len(value)
    return sorted((json.dumps(x, sort_keys=True) for x in value))

def reject_existing(path):
    for name in ('host.attempt','host.started','host.rc','outer.rc','run.started','exit.json',
                 'container.log','validation.json','validation-audit.json'):
        assert not (Path(path)/name).exists(), ('inspect existing attempt', name)

def c550(raw, physical, expected_pci):
    assert raw.count('| Process:') == 1
    dev, procs = raw.split('| Process:', 1)
    pattern = r'\|\s*(\d+)\s+MetaX C550\s*\|\s*(\d+)\s+Off\s*\|\s*(\S+)\s*\|\s*(\d+)%\s+Disabled\s*\|\n\|\s*(\d+)W\s*/\s*(\d+)W\s*\|\s*(\d+)C\s+P\d+\s*\|\s*(\d+)/65536 MiB\s*\|\s*(\w+)\s*\|'
    rows = re.findall(pattern, dev)
    assert len(rows) == 8 and {int(x[0]) for x in rows} == set(range(8))
    assert all(x[0] == x[1] for x in rows)
    target = next(x for x in rows if int(x[0]) == physical)
    assert pci(target[2]) == pci(expected_pci)
    pids, none = [], False
    for line in procs.splitlines()[1:]:
        t = line.strip().strip('|').strip()
        if not t or set(t) <= set('+-= ') or t.startswith(('GPU ', 'Usage(MiB)', 'End of Log')): continue
        if t == 'no process found':
            assert not none; none = True; continue
        m = re.fullmatch(r'(\d+)\s+(\d+)\s+.+\s+(\d+)', t)
        assert m and 0 <= int(m[1]) < 8 and int(m[2]) > 0, ('unknown process row', t)
        pids.append((int(m[1]), int(m[2])))
    assert (none and not pids) or (pids and not none)
    resident = [p for d,p in pids if d == physical]
    healthy = target[8] == 'Available' and 0 < int(target[6]) < 80 and 0 < int(target[4]) <= int(target[5])
    return dict(allowed=healthy and int(target[3]) == 0 and int(target[7]) <= 1024 and not resident,
                healthy=healthy, physical_gpu=physical, pci=pci(target[2]), process_count=len(resident),
                target_pids=resident, memory_mib=int(target[7]), temperature_c=int(target[6]),
                utilization_percent=int(target[3]), health_scope='SMI Available/temperature/power; unsupported fields not inferred')

def hygon(raw, health, kfd_maps, gpu_id):
    assert not re.search(r'Error|Unable to open', raw + health)
    def field(pattern):
        rows = re.findall(pattern, raw, re.M)
        assert len(rows) == 8 and {int(x[0]) for x in rows} == set(range(8))
        return dict((int(k),v) for k,v in rows)
    buses=field(r'^HCU\[(\d+)\]\s*:\s*PCI Bus:\s*(\S+)')
    util=field(r'^HCU\[(\d+)\]\s*:\s*HCU use \(%\):\s*([\d.]+)\s*$')
    used=field(r'^HCU\[(\d+)\]\s*:\s*vram Total Used Memory \(MiB\):\s*(\d+)\s*$')
    assert pci(buses[0]) == '0000:05:00.0'
    rows=re.findall(r'^HCU\[0\]\s*:\s*Bus Id\s*:\s*(\S+)\s*:\s*(\S+)\s*$',health,re.M)
    assert len(rows)==1 and pci(rows[0][0])=='0000:05:00.0', 'missing health identity'
    pids=[]
    blocks=raw.split('PID:')[1:]
    assert bool(blocks) != ('No KFD PIDs currently running!' in raw), 'ambiguous process inventory'
    for b in blocks:
        m=re.match(r'\s*(\d+)',b); indices=re.search(r'HCU Index:\s*([^\n]*)',b)
        assert m and indices and indices[1].strip(), 'unmapped resident PID'
        ids=re.findall(r"['\"](\d+)['\"]",indices[1]);assert ids and all(0<=int(x)<8 for x in ids)
        if '0' in ids:pids.append(int(m[1]))
    for pid,mapping in kfd_maps.items():
        assert str(pid).isdigit() and isinstance(mapping,str) and mapping.strip(), 'unknown KFD map'
        if re.search(r'map to gpu:\s*0x0*'+format(gpu_id,'x')+r'\b',mapping,re.I):pids.append(int(pid))
    pids=sorted(set(pids));healthy=rows[0][1]=='Healthy'
    return dict(allowed=healthy and float(util[0])==0 and int(used[0])<=2 and not pids,
                healthy=healthy,physical_gpu=0,pci='0000:05:00.0',process_count=len(pids),target_pids=pids,
                memory_mib=int(used[0]),utilization_percent=float(util[0]),kfd_gpu_id=gpu_id,
                health_scope='hy-smi healthcheck plus host KFD mappings')

def ascend(raw):
    assert raw.count('Process id') == 1
    dev, procs=raw.split('Process id',1)
    pattern=r'\|\s*(\d+)\s+Ascend910\s*\|\s*(\S+)\s*\|\s*(?:[\d.]+|-)\s+(\d+)\s+[^\n]+\n\|\s*(\d+)\s+(\d+)\s*\|\s*(\S+)\s*\|\s*(\d+)\s+\d+\s*/\s*\d+\s+(\d+)\s*/\s*65536\s*\|'
    rows=re.findall(pattern,dev)
    assert len(rows)==16 and {int(x[4]) for x in rows}==set(range(16)), 'incomplete physical inventory'
    result={}
    for card,health,temp,chip,phy,bus,util,mem in rows:
        card,chip,phy=int(card),int(chip),int(phy)
        assert 0<=card<8 and chip in (0,1) and phy==2*card+chip
        result[phy]=dict(card=card,chip=chip,pci=pci(bus),healthy=health=='OK' and 0<int(temp)<80,
                         temperature_c=int(temp),utilization_percent=int(util),memory_mib=int(mem),pids=[])
    none=set();seen=set()
    for line in procs.splitlines()[1:]:
        t=line.strip().strip('|').strip()
        if not t or set(t)<=set('+-= '):continue
        m=re.fullmatch(r'No running processes found in NPU (\d+)',t)
        if m:
            card=int(m[1]);assert card not in none;none.add(card);continue
        m=re.fullmatch(r'(\d+)\s+(\d+)\s*\|\s*(\d+)\s*\|\s*[^|]+\|\s*\d+',t)
        assert m, ('unknown NPU process row',t)
        card,chip,pid=map(int,m.groups());assert 0<=card<8 and chip in (0,1) and pid>0
        seen.add(card);result[2*card+chip]['pids'].append(pid)
    assert none.isdisjoint(seen) and none|seen==set(range(8)), 'incomplete/ambiguous NPU processes'
    return result

def ascend_pair(inventory, physical, expected_pci):
    a=inventory[physical];b=inventory[physical^1];assert a['pci']==pci(expected_pci)
    resident=sorted(set(a['pids']+b['pids']));healthy=a['healthy'] and b['healthy']
    allowed=healthy and not resident and all(x['utilization_percent']==0 and x['memory_mib']<5000 for x in (a,b))
    return dict(allowed=allowed,healthy=healthy,physical_gpu=physical,pci=a['pci'],sibling_physical=physical^1,
                sibling_pci=b['pci'],process_count=len(resident),target_pids=resident,card_devices=[a,b],
                health_scope='both physical chips: NPU-SMI OK/temperature/processes/utilization/HBM')

def fleet(record, now, host, physical, expected_pci):
    assert 0<=now-record['epoch']<=120 and set(record['hosts'])==set(ASCEND_HOSTS)
    inventories={h:ascend(text) for h,text in record['hosts'].items()}
    assert host in inventories
    return ascend_pair(inventories[host],physical,expected_pci)
