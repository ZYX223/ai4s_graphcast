"""Fingerprint compiled training programs and distinguish cache reloads from backend compilation."""
import json
from pathlib import Path
from evidence_utils import read, root, sha, write


def flagtree_files():
    cache = root/'cache/flagtree-locked'
    return {str(p.relative_to(cache)):sha(p) for p in sorted(cache.rglob('*'))
            if p.is_file() and p.name.endswith(('.hsaco','.metadata.txt'))}


def compile_workers(stage, start, end):
    workers = []
    for path in (stage/'tmp').rglob('events.jsonl'):
        for line in path.read_text().splitlines():
            event = json.loads(line)
            if event['kind'] == 'request_completed':
                assert event['rc'] == 0, event
                workers.append(event)
    return dict(during_load=sum(start <= w['monotonic_s'] <= end for w in workers),
                after_load=sum(w['monotonic_s'] > end for w in workers), total=len(workers))


def jax_program(stage, horizon):
    lookup = read(stage/'jax-lookup.json')
    assert lookup['key'].startswith('jit_loss_apply-')
    cache = root/'cache/jax'/('h%02d'%horizon)
    path = cache/(lookup['key']+'-cache')
    return dict(key=lookup['key'], sha256=sha(path), bytes=path.stat().st_size), lookup


def verify_reload(run, spec):
    stage = run/'stage'
    h = spec['horizon']
    pinned = read(root/'warm-inventory.json')['programs'][str(h)]
    cfg = read(stage/'launch.json')['environment']
    for k,v in dict(GC_CACHE_PRIME='0', GC_JAX_CACHE=spec['jax_path'], COLD_ARM='buffers',
                    XLA_FLAGTREE_CACHE_NAMESPACE='gc-two-ln-buffers-r1',
                    XLA_FLAGTREE_CACHE_DIR='/experiment/cache/flagtree-locked', XLA_MODE='fl_only').items():
        assert cfg[k] == v, (k,cfg.get(k))
    timing = read(stage/'cold-timing.json')
    assert not any('jit_loss_apply' in b['name'] for b in timing['backend'])
    assert read(stage/'constant-buffer-manifest.json')['rows'] == pinned['buffers']
    if h == 12:
        program = root/'cache/aot/h12'
        receipt = read(program/'h12-executable.json')
        assert read(stage/'aot-loaded.json') == receipt
        assert receipt['bytes_sha'] == sha(program/'h12-executable.bin') == pinned['program']['sha256']
        window, = read(stage/'aot-timing.json')['native_deserialize_intervals']
        mode = 'checked AOT load'
    else:
        program, lookup = jax_program(stage,h)
        assert lookup['hit'] and program == pinned['program']
        window = lookup['start'],lookup['end']
        mode = 'JAX persistent cache hit'
    workers = compile_workers(stage,*window)
    write(run/'cache-verified.json',dict(horizon=h,mode=mode,program_sha256=pinned['program']['sha256'],
          gradient_backend_compiles=0,setup_s=timing['total_s'],deserialize_s=window[1]-window[0],
          flagtree_worker_requests=workers,flagtree_namespace=cfg['XLA_FLAGTREE_CACHE_NAMESPACE']))
