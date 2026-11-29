"""Shape-checked JAX FFI for training GEMM and deterministic split-K reduction."""
import ctypes as C
import hashlib
import json
import os
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

TARGET='gc_np92_train_product'
ROOT=Path('/experiment')


class Products:
    def __init__(self, *, tuning=False):
        self.lib=C.CDLL(str(ROOT/'training_ffi.so'))
        self.lib.AddPlan.argtypes=[C.c_int64,C.c_char_p,C.c_char_p,C.POINTER(C.c_int64),C.c_uint,C.c_uint,C.c_uint,C.c_uint,C.c_bool]
        self.lib.LaunchCount.argtypes=[C.c_int64]
        self.lib.LaunchCount.restype=C.c_uint64
        jax.ffi.register_ffi_target(TARGET,jax.ffi.pycapsule(self.lib.TrainProduct),platform='ROCM',api_version=1)
        self.ids={}
        self.receipts=json.loads((ROOT/'artifacts/receipts.json').read_text())
        from edge_configs import DX,DW,measurements,variants
        configs={c.name:c for p in [DX,DW]+[p for _,p in measurements()] for c in variants(p)}
        from priority_configs import GROUPS, sweep
        configs.update({c.name:c for group in GROUPS.values() for _,p in group for c in sweep(p)})
        extras=json.loads((ROOT/'edge-artifacts/receipts.json').read_text())
        from mesh_configs import layouts
        configs.update({c.name:c for c,_ in layouts()})
        self.preparation={}
        if tuning:
            self.receipts.update(extras)
            self.preparation.update(configs)
        else:
            selection = 'previous-selection.json' if os.environ.get('NP92_USE_PREVIOUS_KERNELS')=='1' else 'selected.json'
            chosen=json.loads((ROOT/selection).read_text())
            for tag,name in chosen.items():
                if name=='old': continue
                self.receipts[tag]=extras[name]
                self.preparation[tag]=configs[name]
        idx=0
        for tag,records in sorted(self.receipts.items()):
            for record in records:
                file=ROOT/record['file']
                if hashlib.sha256(file.read_bytes()).hexdigest()!=record['sha256']:
                    raise ValueError('Code object digest mismatch: '+tag)
                dims=(C.c_int64*6)(*(n for s in record['shapes'] for n in s))
                symbol=record['symbol']
                if self.lib.AddPlan(idx,str(file).encode(),symbol.encode(),dims,*record['grid'],record['threads'],record['shared'],symbol=='sum_partials'):
                    raise RuntimeError('Duplicate descriptor')
                self.ids[(tag,symbol)]=idx
                idx+=1

    def snapshot(self):
        return {tag+'/'+symbol:self.lib.LaunchCount(idx) for (tag,symbol),idx in self.ids.items()}

    def __call__(self,p,a,b,variant=None,*,already_rounded_a=False):
        if (list((a.shape,b.shape))!=p.inputs or a.dtype!=jnp.float32 or b.dtype!=jnp.float32):
            raise ValueError((p,a.shape,b.shape,a.dtype,b.dtype))
        tag=variant or p.tag
        if already_rounded_a:
            from edge_configs import DW
            if p != DW or tag not in self.preparation or not self.preparation[tag].pre_a:
                raise ValueError('Pre-rounded X is valid only for the selected mesh weight gradient')
        if tag in self.preparation:
            from linear_call import round_to_xf32
            cfg=self.preparation[tag]
            if cfg.pre_a and not already_rounded_a: a=round_to_xf32(a)
            if cfg.pre_b: b=round_to_xf32(b)
            if cfg.pack_a: a=a.T
            if cfg.pack: b=b.T
        def call(record,x,y):
            idx=self.ids[(tag, record['symbol'])]
            shape=jax.ShapeDtypeStruct(tuple(record['shapes'][-1]),jnp.float32)
            return jax.ffi.ffi_call(TARGET,shape)(x,y,plan_id=np.int64(idx))
        records=self.receipts[tag]
        partial=call(records[0],a,b)
        return call(records[1],partial,partial) if len(records)==2 else partial
