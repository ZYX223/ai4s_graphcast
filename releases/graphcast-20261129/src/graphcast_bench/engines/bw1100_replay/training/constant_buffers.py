"""Cold-compile experiment: pass the same large closed-over arrays as device inputs."""
import time
import json
import hashlib
import numpy as np
import jax
from jax._src import core

class BoundGradient:
    def __init__(self, compiled, buffers):
        self.compiled = compiled
        self.buffers = buffers

    def __call__(self, params, batch):
        return self.compiled(params, batch, self.buffers)

    def __getattr__(self, key):
        return getattr(self.compiled, key)

def build(loss_apply, params, example, *, rollout, output, report):
    start = time.perf_counter()
    differentiated, out_shape = jax.make_jaxpr(jax.value_and_grad(loss_apply),return_shape=True)(params, example)
    result_tree=jax.tree_util.tree_structure(out_shape)
    captured=list(differentiated.consts)
    info=[]
    buffers=[]
    for i,value in enumerate(captured):
        if not hasattr(value,'dtype') or not hasattr(value,'size'):
            continue
        size=int(value.size)*np.dtype(value.dtype).itemsize
        if size < 1024*1024:
            continue
        source=np.asarray(value)
        info.append(dict(index=i,shape=source.shape,dtype=str(source.dtype),bytes=size,
                         sha256=hashlib.sha256(np.ascontiguousarray(source).view(np.uint8)).hexdigest()))
        buffers.append(jax.device_put(source))
    if not info:
        raise ValueError('No large closed-over array found at the differentiated boundary')
    buffers=tuple(jax.block_until_ready(tuple(buffers)))
    def with_static_inputs(params,batch,extra):
        values=captured.copy()
        for item,buf in zip(info,extra):
            values[item['index']]=buf
        operands=jax.tree_util.tree_leaves((params,batch))
        leaves=core.eval_jaxpr(differentiated.jaxpr,values,*operands)
        return result_tree.unflatten(leaves)
    with_static_inputs.__name__='loss_apply'
    captured_s=time.perf_counter()-start
    compiled=jax.jit(with_static_inputs).lower(params,example,buffers).compile()
    report['compile_seconds']=time.perf_counter()-start
    (output/'constant-buffer-manifest.json').write_text(json.dumps(dict(rows=info,bytes=sum(v['bytes'] for v in info),
        capture_and_upload_s=captured_s),indent=2))
    report['compiled_memory_analysis']=str(compiled.memory_analysis())
    (output/'optimized-hlo.txt').write_text(compiled.as_text())
    (output/'compiled-hlo-proto.pb').write_bytes(compiled.memory_analysis().serialized_hlo_proto)
    print('Cold build with bound graph buffers, seconds',report['compile_seconds'],flush=True)
    return BoundGradient(compiled,buffers)
