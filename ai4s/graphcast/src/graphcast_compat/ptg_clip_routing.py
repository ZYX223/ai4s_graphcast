"""Six scoped operator routes for gradient clipping. The installed FlagGems kernels are unchanged."""
from collections import Counter
from contextlib import nullcontext
from functools import wraps
import math


def eligible(x, boolean=False):
    return (str(getattr(x, 'dtype', '')) in (('torch.float32','torch.bool') if boolean else ('torch.float32',))
            and str(x.device).split(':')[0] == 'cuda' and str(x.layout) == 'torch.strided'
            and not x.requires_grad and x.numel() > 0 and x.is_contiguous())


def disjoint(xs):
    intervals = sorted((t.data_ptr(), t.data_ptr() + t.numel() * t.element_size()) for t in xs)
    return all(left[1] <= right[0] for left, right in zip(intervals, intervals[1:]))


def select(name, args, kw, grad):
    if grad or not args:
        return
    x = args[0]
    other = args[1] if len(args) > 1 else kw.get('other')
    if name in ('aten._foreach_norm.Scalar','aten._foreach_mul_.Tensor'):
        if not (isinstance(x,(tuple,list)) and x and all(eligible(t) and t.device==x[0].device for t in x)):
            return
        if name == 'aten._foreach_norm.Scalar':
            order = args[1] if len(args)>1 else kw.get('ord',2)
            if order==2 and str(kw.get('dtype')) in ('None','torch.float32'):
                return 'foreach_norm'
        elif eligible(other) and other.device == x[0].device and other.ndim==0 and other.numel()==1 and disjoint([*x,other]):
            return 'foreach_mul'
        return
    if not eligible(x, boolean=name=='aten.logical_or.default'):
        return
    if name=='aten.logical_or.default' and eligible(other,True) and x.device==other.device:
        return 'logical_or'
    if name=='aten.clamp.default':
        lo=args[1] if len(args)>1 else kw.get('min')
        hi=args[2] if len(args)>2 else kw.get('max')
        if (lo is not None or hi is not None) and all(v is None or (type(v) in (int,float) and math.isfinite(v) and abs(v)<=3.4028234663852886e38) for v in (lo,hi)):
            return 'clamp'
    if name=='aten.eq.Scalar' and type(other) in (float,int) and (abs(other)<=3.4028234663852886e38 or (type(other) is float and not math.isfinite(other))):
        return 'eq_scalar'
    if name=='aten.isinf.default':
        return 'isinf'
    if name=='aten.reciprocal.default':
        return 'reciprocal'


class ClipRoutes:
    def __init__(self, torch, gems, annotation=None):
        from torch.utils._python_dispatch import TorchDispatchMode
        self.calls=Counter()
        self.fallback=Counter()
        self.original=torch.nn.utils.clip_grad_norm_
        self.torch=torch
        routes=self

        class Mode(TorchDispatchMode):
            def __torch_dispatch__(self,func,types,args=(),kwargs=None):
                kw=kwargs or {}
                name=str(func)
                route=select(name,args,kw,torch.is_grad_enabled())
                if route is None:
                    routes.fallback[name]+=1
                    return func(*args,**kw)
                routes.calls[name]+=1
                x=args[0]
                if route=='isinf':
                    # Native's FP32 decomposition uses abs(x) == infinity. Keep the
                    # actual eq.Scalar invocation so that its own device work is identifiable.
                    absolute=gems.abs(x)
                    with Mode():
                        return torch.ops.aten.eq.Scalar(absolute,math.inf)
                scope=annotation('aten::'+name.split('.')[1]) if annotation else nullcontext()
                with scope:
                    if route=='clamp':
                        lo=args[1] if len(args)>1 else kw.get('min')
                        hi=args[2] if len(args)>2 else kw.get('max')
                        clipped=gems.clamp(x,mini=lo,maxi=hi)
                        return gems.where_self(gems.isnan(x),x,clipped)
                    if route=='foreach_norm':
                        return [gems.vector_norm(t,ord=2,dim=None,keepdim=False,dtype=torch.float32) for t in x]
                    if route=='foreach_mul':
                        for t in x:
                            gems.copy_(t,gems.mul(t,args[1]))
                            torch.autograd.graph.increment_version(t)
                        return None
                    return getattr(gems,route)(*args,**kw)
        self.mode=Mode
        @wraps(self.original)
        def clipped(*args,**kw):
            with Mode():
                return self.original(*args,**kw)
        self.wrapper=clipped

    def install(self):
        assert self.torch.nn.utils.clip_grad_norm_ is self.original
        self.torch.nn.utils.clip_grad_norm_=self.wrapper
        return self

    def close(self):
        assert self.torch.nn.utils.clip_grad_norm_ is self.wrapper
        self.torch.nn.utils.clip_grad_norm_=self.original

    def record(self):
        return dict(scope='gradient clipping only',calls=dict(self.calls),native_fallback=dict(self.fallback))
