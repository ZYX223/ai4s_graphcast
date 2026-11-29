"""Use a stable JAX cache and audit gradient cache hits across separate workers."""
import json,os,runpy,time
from pathlib import Path
import jax
from jax._src import compilation_cache,compiler

stage=Path(os.environ['LN_AUDIT']).parent
pinned=Path(os.environ['GC_JAX_CACHE'])
update=jax.config.update
def configure(name,value):
    if name=='jax_compilation_cache_dir':
        assert value==str(stage/'cache') and pinned.is_dir()
        value=str(pinned)
    return update(name,value)
jax.config.update=configure

get=compilation_cache.get_executable_and_time
def instrumented_get(key,*args,**kwargs):
    t=time.monotonic()
    result=get(key,*args,**kwargs)
    if key.startswith('jit_loss_apply-'):
        (stage/'jax-lookup.json').write_text(json.dumps(dict(key=key,start=t,end=time.monotonic(),hit=result[0] is not None)))
    return result
compilation_cache.get_executable_and_time=instrumented_get
backend=compiler.backend_compile
def checked_compile(client,module,*args,**kwargs):
    if 'jit_loss_apply' in str(module.operation.attributes['sym_name']) and os.environ['GC_CACHE_PRIME']=='0':
        raise ValueError('Gradient executable did not come from its prepared cache')
    return backend(client,module,*args,**kwargs)
compiler.backend_compile=checked_compile
runpy.run_module('cold_worker',run_name='__main__')
