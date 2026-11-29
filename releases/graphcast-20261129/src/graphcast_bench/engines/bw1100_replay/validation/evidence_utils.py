"""Independently reconcile the guarded run, XSpace streams, FFI counts and H100 reference."""
from collections import Counter
from pathlib import Path
import hashlib
import json
import math
import sys

from graphcast_bench.validation import completion
from graphcast_bench.validation.loss_metrics import compare_loss_rows
from graphcast_bench.validation.training_loss import REFERENCE_ID, REFERENCE_SHA
from graphcast_bench.validation.training_trace import xspace_type, interval_union, validate_training_trace
from graphcast_bench.training.resume import validate_resume

root=Path('/experiment')
def read(path):
    return json.loads(path.read_text())
def write(path,obj):
    path.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def intervals(trace, prefix):
    space=xspace_type()()
    space.ParseFromString(trace.read_bytes())
    assert not space.errors and not any(any(w in msg.lower() for w in ('drop','lost','truncat')) for msg in space.warnings)
    host,=[p for p in space.planes if p.name=='/host:CPU']
    gpu,=[p for p in space.planes if p.name.startswith('/device:GPU:')]
    ranges={}
    for line in host.lines:
        for ev in line.events:
            name=host.event_metadata[ev.metadata_id].name
            if name.startswith(prefix):
                assert name not in ranges and ev.duration_ps>0
                start=line.timestamp_ns*1000+ev.offset_ps
                ranges[name]=(start,start+ev.duration_ps)
    events=[]
    for line in gpu.lines:
        if line.name.startswith('Stream #'):
            for ev in line.events:
                name=gpu.event_metadata[ev.metadata_id].name
                if not name.lower().startswith(('memcpy','memset')):
                    start=line.timestamp_ns*1000+ev.offset_ps
                    events.append((start,start+ev.duration_ps,name))
    result={}
    for label,(a,b) in ranges.items():
        inside=[e for e in events if e[0]>=a and e[1]<=b]
        assert inside,label
        result[label]=(Counter(n for x,y,n in inside),interval_union([(x,y) for x,y,n in inside])/1e12)
    return result


def admission(run):
    assert (run/'exit-code').read_text().strip() == '0'
    assert not (run/'resource-interruption.json').exists()
    record=read(run/'admission.json')
    assert record['mode']=='exclusive at admission' and not record['owners']
    assert record['release_sha256']==sha(Path('/release/release.json'))
    samples=[json.loads(s) for s in (run/'device-samples.jsonl').read_text().splitlines()]
    assert samples and all('error' not in s and all(p['own'] for p in s['processes']) for s in samples)
    return max(sum(p['vram_bytes'] or 0 for p in s['processes']) for s in samples)/2**30

