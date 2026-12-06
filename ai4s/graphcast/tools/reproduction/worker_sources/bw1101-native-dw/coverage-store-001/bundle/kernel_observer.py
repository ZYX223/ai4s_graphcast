"""Observe actual LibEntry and raw JIT launches without modifying their results."""
import functools, hashlib

class LaunchObserver:
    def __init__(self,obs,record,source,accept):
        self.obs=obs;self.record=record;self.source=source;self.accept=accept
    def invoke(self,call,fn,entry):
        info=self.source(fn)
        if not info['path'] or not self.accept(info['path']):return call()
        identity=hashlib.sha256((str(info)+fn.__name__).encode()).hexdigest()[:20]
        self.obs.depth+=1
        try:
            with self.record('gc_cov/kernel/'+identity):result=call()
        finally:self.obs.depth-=1
        compiled=result[0] if entry else result
        if compiled is not None:
            row=self.obs.kernels.setdefault(identity,dict(name=fn.__name__,**info,calls=0,compiled_hashes=[],compiled_names=[]))
            row['calls']+=1
            for field,value in [('compiled_hashes',str(getattr(compiled,'hash',None))),('compiled_names',str(getattr(compiled,'name',None)))]:
                if value not in row[field]:row[field].append(value)
        return result
    def wrap_entry(self,original):
        @functools.wraps(original)
        def run(obj,*a,**kw):
            if not self.obs.active or self.obs.depth:return original(obj,*a,**kw)
            return self.invoke(lambda:original(obj,*a,**kw),obj.jit_function.fn,True)
        return run
    def wrap_raw(self,original):
        @functools.wraps(original)
        def run(obj,*a,**kw):
            if not self.obs.active or self.obs.depth or kw.get('warmup',False):return original(obj,*a,**kw)
            return self.invoke(lambda:original(obj,*a,**kw),obj.fn,False)
        return run
