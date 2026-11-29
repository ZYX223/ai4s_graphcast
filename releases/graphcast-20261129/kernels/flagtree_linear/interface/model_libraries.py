"""AOT-build the shape-bound XLA FFI handlers without reserving a GPU."""
from pathlib import Path
import hashlib,json
from candidate import compile_handler
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def descriptor(source,shape,variant):
    receipt=json.loads((source/'compiled.json').read_text())
    if receipt['plan']['name'] != variant:
        raise ValueError('Kernel plan/variant mismatch')
    return dict(receipt,variant='shape_'+shape)
def inputs(base,source,meta):
    source_lock = {'receipt':digest(source/'compiled.json'),'interface':digest(base/'candidate.py'),'call':digest(base/'linear_call.py'),'plan':digest(base/'linear_plan.py'),
            'cpp':digest(base/('slab_ffi.cpp' if meta.get('chunk_rows') else 'linear_ffi.cpp'))}
    if meta.get('round_block'):
        source_lock['round_ffi'] = digest(base/'round_ffi.inc')
    return source_lock
if __name__=='__main__':
    r=Path('/probe'); cases=json.loads((r/'cases.json').read_text())
    for case in cases:
        shape=case['id']
        for file in sorted(r.glob('build-'+shape+'-*/compiled/compiled.json')):
            variant=json.loads(file.read_text())['variant']
            dest=r/'model-libraries'/shape/variant;dest.mkdir(exist_ok=True,parents=True)
            meta=descriptor(file.parent,shape,variant)
            lib=compile_handler(dest,*map(int,shape.split('_')),meta)
            record=dict(source=inputs(r,file.parent,meta),library_sha=digest(lib))
            (dest/'build.json').write_text(json.dumps(record,indent=2))
            print(shape,variant,flush=True)
