import haiku as hk
import jax
import jax.numpy as jnp
from graphcast_bench.optimizations.inference import rne_hook
from linear_call import TARGET, linear
from linear_plan import plan_for
def install(layers,cases,choices,traced):
    previous=rne_hook.RneHook
    class ModelLinearHook(previous):
        def __call__(self,next_f,args,kwargs,ctx):
            if not (isinstance(ctx.module,hk.Linear) and ctx.method_name=='__call__'):
                return super().__call__(next_f,args,kwargs,ctx)
            name=ctx.module.module_name
            if name not in layers:
                return super().__call__(next_f,args,kwargs,ctx)
            x=args[0] if args else kwargs['inputs']
            m, batch, k=x.shape
            n=ctx.module.output_size
            s=f'{m}_{k}_{n}'
            assert batch==1 and list(layers[name]['shape'])==[k,n] and s in cases and x.dtype==jnp.float32
            traced[name]=s
            if s not in choices:
                return super().__call__(next_f,args,kwargs,ctx)
            if name in self.targets:
                assert list(x.shape)==self.targets[name]['input_shape']
                self.seen.add(name)
            w=hk.get_parameter('w',(k,n),jnp.float32)
            b=hk.get_parameter('b',(n,),jnp.float32)
            plan = plan_for(m,k,n,choices[s])
            return linear(x,w,b,plan,TARGET+'_shape_'+s)
    rne_hook.RneHook=ModelLinearHook
