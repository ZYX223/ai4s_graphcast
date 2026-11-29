"""Time the actual backend call and verified h12 AOT phases."""
from pathlib import Path
import os,json,time,runpy
stage=Path(os.environ['LN_AUDIT']).parent
if os.environ['COLD_ARM']=='numa':
    cpus=Path('/sys/bus/pci/devices/0000:b3:00.0/local_cpulist').read_text().strip().split(',')
    allowed=set()
    for part in cpus:
        parts=[int(v) for v in part.split('-')]
        allowed.update(range(parts[0],parts[-1]+1))
    os.sched_setaffinity(0,allowed.intersection(os.sched_getaffinity(0)))
import jax
from jax._src import compiler
from graphcast_bench.training import runner
original=runner._compile_gradient
if os.environ['COLD_ARM']=='buffers':
    from constant_buffers import build as original

if os.environ['COLD_PHASE'] in ('export','load'):
    from aot_adapter import compile_gradient
    from functools import partial
    original=partial(compile_gradient,original)

def measure(*args,**kwargs):
    backend=compiler.backend_compile
    compile_method=jax.stages.Lowered.compile
    info=dict(cpus=len(os.sched_getaffinity(0)),arm=os.environ['COLD_ARM'],backend=[])
    def timed_backend(client, module,*xs,**kw):
        t=time.monotonic()
        result=backend(client,module,*xs,**kw)
        info['backend'].append(dict(name=str(module.operation.attributes['sym_name']),start=t,end=time.monotonic()))
        return result
    def timed_compile(lowered,*xs,**kw):
        info['lowered_compile_start']=time.monotonic()
        result=compile_method(lowered,*xs,**kw)
        info['lowered_compile_end']=time.monotonic()
        return result
    assert not list((stage/'cache').glob('jit_loss_apply-*-cache'))
    compiler.backend_compile=timed_backend
    jax.stages.Lowered.compile=timed_compile
    try:
        output=original(*args,**kwargs)
    finally:
        compiler.backend_compile=backend
        jax.stages.Lowered.compile=compile_method
    info['total_s']=kwargs['report']['compile_seconds']
    (stage/'cold-timing.json').write_text(json.dumps(info,indent=2))
    return output
runner._compile_gradient=measure
runpy.run_module('second_edge_worker',run_name='__main__')
