"""Task-local opt-in around the frozen model's two edge feature producer methods."""
from contextlib import nullcontext
import functools,hashlib,importlib,inspect
from pathlib import Path

class ModelFusionRouting:
    def __init__(self):
        self.originals={};self.counts={};self.annotation=None;self.active_scopes=0
    def install(self):
        from graphcast_compat.training_model import GoogleSmallGraphNet
        self.cls=GoogleSmallGraphNet
        source=Path(inspect.getsourcefile(self.cls))
        assert hashlib.sha256(source.read_bytes()).hexdigest()=='ef20dae91c45b47348d84ab5a073070d93ec9c83198cac7a96968526164d106a'
        module=importlib.import_module('flag_gems.runtime.backend._hygon.ops.cat_rne_pair')
        self.provider=module
        for name in ('_message_step','_edge_chunk'):
            original=getattr(self.cls,name);self.originals[name]=original
            def wrap(fn):
                @functools.wraps(fn)
                def call(*args,**kwargs):
                    self.active_scopes+=1
                    try:
                        with module.CatRneMode(self.counts,self.annotation):return fn(*args,**kwargs)
                    finally:self.active_scopes-=1
                return call
            setattr(self.cls,name,wrap(original))
        return self
    def record(self):return dict(counts=self.counts,active_scopes=self.active_scopes,original_model_sha256='ef20dae91c45b47348d84ab5a073070d93ec9c83198cac7a96968526164d106a',scope=list(self.originals),backward='original ATen formulas save unrounded cat output',global_input_cache=False)
    def close(self):
        assert self.active_scopes==0
        for name,fn in self.originals.items():setattr(self.cls,name,fn)
        self.originals={}

CURRENT=None
def install():
    global CURRENT
    assert CURRENT is None
    CURRENT=ModelFusionRouting().install();return CURRENT
