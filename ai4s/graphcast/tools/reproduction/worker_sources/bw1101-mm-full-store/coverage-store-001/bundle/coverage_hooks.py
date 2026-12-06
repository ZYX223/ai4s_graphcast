"""Whole-update proof for public AddMM candidate plus qualified scoped clipping."""
from contextlib import contextmanager
import functools,hashlib,importlib,inspect,json,threading
from pathlib import Path
from kernel_observer import LaunchObserver
from generated_provenance import GeneratedSources

def normalize_aten(key):return 'aten::'+key.removeprefix('aten::').split('.')[0]

class Observer:
    def __init__(self,plan,out):
        self.plan=plan;self.out=Path(out);self.active=False;self.done=False;self.completed=[];self.clip=None
        self.kernels={};self.sources={};self.registered={};self.calls={};self.matrix={};self.local=threading.local()
    @property
    def depth(self):return getattr(self.local,'depth',0)
    @depth.setter
    def depth(self,v):self.local.depth=v
    def flush(self):
        if not self.done:raise RuntimeError('coverage window did not close')
        if hasattr(self,'generated'):self.generated.flush()
        self.out.joinpath('coverage-observer.json').write_text(json.dumps(dict(source=self.plan['new_source'],
            scope='complete updates R1 through R12 including backward and optimizer',completed_steps=self.completed,
            profile_steps=self.plan['profile_steps'],sources=self.sources,registered=self.registered,
            coverage_requires_linked_device_kernel=True,formal_mfu_eligible=False),indent=2))

def install(runner,source_text,out,cache):
    import torch
    plan=json.loads((Path(out)/'launch.json').read_text());obs=Observer(plan,out)
    source=Path(plan['new_source']).resolve()
    def source_info(fn):
        f=inspect.getsourcefile(inspect.unwrap(fn))
        if not f:return dict(path=None,sha256=None)
        p=Path(f).resolve()
        if str(p) not in obs.sources:obs.sources[str(p)]=hashlib.sha256(p.read_bytes()).hexdigest()
        return dict(path=str(p),sha256=obs.sources[str(p)])
    def wrapped(fn,key):
        info=source_info(fn);key=normalize_aten(key)
        obs.registered[key]=dict(function=fn.__name__,**info)
        @functools.wraps(fn)
        def call(*a,**kw):
            if not obs.active:return fn(*a,**kw)
            signature=None
            if key in ('aten::mm','aten::addmm'):
                tensors=[dict(shape=list(x.shape),stride=list(x.stride()),dtype=str(x.dtype),device=str(x.device)) for x in a if isinstance(x,torch.Tensor)]
                signature=json.dumps(dict(operator=key,tensors=tensors,scalars={k:v for k,v in kw.items() if isinstance(v,(int,float,bool,str))}),sort_keys=True)
            with torch.profiler.record_function('gc_cov/op/'+key):result=fn(*a,**kw)
            obs.calls[key]=obs.calls.get(key,0)+1
            if signature is not None:obs.matrix[signature]=obs.matrix.get(signature,0)+1
            return result
        return call
    if plan['coverage_backend']=='candidate':
        import flag_gems
        from flag_gems.runtime.op_registrar import GeneralOpRegistrar
        from triton.runtime.jit import JITFunction
        le=importlib.import_module('flag_gems.utils.libentry')
        obs.generated=GeneratedSources(source,Path(cache)/'flaggems/code_cache',out)
        for module_name,expected in [
            ('flag_gems.utils.pointwise_dynamic','e2c630c9f0f4dc10885a997513a1a9ddbf9b46e88ebf00a81cac3335ada2939f'),
            ('flag_gems.runtime.backend._hygon.utils.pointwise_dynamic','51503d6b843a75218cd21cbe971abe744b253464a4ed7e736545065dd8d97c83')]:
            module=importlib.import_module(module_name)
            producer=source_info(module.PointwiseDynamicFunction.instantiate)
            assert Path(producer['path']).is_relative_to(source) and producer['sha256']==expected
            cls=module.PointwiseDynamicFunction
            cls.instantiate=obs.generated.wrap(cls.instantiate,dict(module=module_name,**producer))
        register=GeneralOpRegistrar.register_impl
        def registration(self,key,fn,extra_dispatch_keys=()):return register(self,key,wrapped(fn,key),extra_dispatch_keys)
        GeneralOpRegistrar.register_impl=registration
        for name,key in [('native_layer_norm','native_layer_norm'),('layer_norm','native_layer_norm'),('layer_norm_backward','native_layer_norm_backward')]:
            if hasattr(flag_gems,name):setattr(flag_gems,name,wrapped(getattr(flag_gems,name),key))
        hooks=LaunchObserver(obs,torch.profiler.record_function,source_info,obs.generated.accepts)
        le.LibEntry.run=hooks.wrap_entry(le.LibEntry.run)
        JITFunction.run=hooks.wrap_raw(JITFunction.run)
        assert hashlib.sha256(Path(inspect.getsourcefile(torch.nn.utils.clip_grad_norm_)).read_bytes()).hexdigest()==plan['expected_clip_source_sha256']
        from coverage_extension import ClipRouting
        @contextmanager
        def annotation(name):
            key='aten::'+name.split('.')[1]
            if not obs.active:
                yield
            else:
                with torch.profiler.record_function('gc_cov/op/'+key):yield
                obs.calls[key]=obs.calls.get(key,0)+1
        obs.clip=ClipRouting(torch,flag_gems,annotation).install()
        for key,fn in [('_foreach_norm','vector_norm'),('linalg_vector_norm','vector_norm'),('isinf','isinf'),('logical_or','logical_or'),('reciprocal','reciprocal'),('clamp','clamp')]:
            obs.registered['aten::'+key]=dict(function=fn,project_composition=True,**source_info(getattr(flag_gems,fn)))
    import fusion_routing
    fusion=fusion_routing.CURRENT
    assert fusion is not None
    @contextmanager
    def fused_annotation(name):
        if not obs.active:
            yield
        else:
            key='aten::'+name
            with torch.profiler.record_function('gc_cov/op/'+key):yield
            obs.calls[key]=obs.calls.get(key,0)+1
    fusion.annotation=fused_annotation
    obs.fused_provider={name:source_info(getattr(fusion.provider,name)) for name in ('cat_with_rne','addmm_with_rne')}
    progress=runner._rank_zero_progress
    def start(event,**kw):
        if event=='official_graphcast_update_start':
            step=int(kw['update'].split('/')[0])
            if step in plan['profile_steps']:
                if obs.active or step in obs.completed:raise RuntimeError('repeated coverage window')
                obs.kernels={};obs.calls={};obs.matrix={};obs.step=step
                obs.prof=torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA],
                    record_shapes=False,profile_memory=False,with_stack=False,with_flops=False)
                obs.prof.start();obs.active=True
        return progress(event,**kw)
    runner._rank_zero_progress=start
    append=runner.append_jsonl
    def finish(path,value):
        step=value.get('optimizer_step')
        if Path(path).parent.name=='metrics' and step in plan['profile_steps']:
            if not obs.active or obs.step!=step:raise RuntimeError('missing coverage start')
            torch.cuda.synchronize();obs.active=False;obs.prof.stop()
            dest=Path(out)/'coverage'/('step-%02d'%step);dest.mkdir(parents=True,exist_ok=False)
            obs.prof.export_chrome_trace(str(dest/'trace.json'));del obs.prof
            obs.completed.append(step);obs.done=True;obs.flush()
            (dest/'observer.json').write_text(json.dumps(dict(source=plan['new_source'],backend=plan['coverage_backend'],
                step=step,rollout=value['rollout_steps'],kernels=obs.kernels,sources=obs.sources,registered=obs.registered,calls=obs.calls,
                matrix_signatures=[dict(**json.loads(k),calls=v) for k,v in obs.matrix.items()],
                clip_routing=obs.clip.record() if obs.clip else None,fusion_routing=fusion.record(),fused_provider=obs.fused_provider,full_update=True,added_computation_routing=True,performance_eligible=False),indent=2))
            (Path(out)/'coverage-progress.json').write_text(json.dumps(dict(completed_steps=obs.completed,last_rollout=value['rollout_steps'],all_expected=plan['profile_steps'])))
        return append(path,value)
    runner.append_jsonl=finish
    return obs
