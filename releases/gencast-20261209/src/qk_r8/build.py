"""AOT compile the R8 Hygon kernels with explicit XF32 at the contraction and replay their default launch configuration."""
import ast
import hashlib
import importlib
import inspect
import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace

from xf32_lowering import compile_prerounded_qk

import torch
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

sys.path.insert(0, '/old/src')
from safety_contracts import verify_null_scratch

ROOT = Path('/work')
GEMS = Path('/r8/python/flag_gems')
BMM = GEMS/'runtime/backend/_hygon/ops/bmm/bmm.py'
REGULAR = BMM.with_name('regular.py')
SPLITK = BMM.with_name('splitk.py')
EXT = GEMS/'utils/triton_lang_extension.py'
PLAN = Path('/np/h3_port/assets/rect-plan/summary.json')
INCLUDES = 'import triton\nimport triton.language as tl\n'

def definition(file, name):
    text = file.read_text()
    node = next(n for n in ast.parse(text).body if getattr(n,'name',None)==name)
    return ast.get_source_segment(text,node)

def jit_source(file, names):
    body = '\n\n'.join('@triton.jit\n' + definition(file, name) for name in names) + '\n'
    return body.replace('input_precision="ieee"', 'input_precision="tf32"')

def sha(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()

class Capture:
    """Intercept the launch only to retain its exact constexprs, grid and compiler options."""
    def __init__(self, kernel):
        self.kernel = kernel

    def __getitem__(self, grid):
        self.grid = tuple(grid)
        return self.launch

    def launch(self, *args, **kwargs):
        self.options = {k:kwargs.pop(k) for k in ('num_warps','num_stages','allow_flush_denorm','enable_fp_fusion')}
        self.constants = dict(inspect.signature(self.kernel.fn).bind(*args,**kwargs).arguments)
        for k in self.kernel.arg_names[:3]:
            del self.constants[k]

def main():
    (ROOT/'r8_ext.py').write_text(INCLUDES + jit_source(EXT,['program_id']))
    regular_name='regular_2_128_128_16_2_2'
    (ROOT/'kernels.py').write_text(INCLUDES+'import r8_ext as ext\n'+
        jit_source(REGULAR,['_native_dot',regular_name])+jit_source(BMM,['_bmm_regular_kernel']))
    kernels=importlib.import_module('kernels')
    reg=Capture(getattr(kernels,regular_name))
    generic=Capture(kernels._bmm_regular_kernel)
    config128=(2,128,128,16,2,2)
    source=REGULAR.read_text()
    keys_node=next(n for n in ast.parse(source).body if isinstance(n,ast.Assign)
                   and getattr(n.targets[0],'id','')=='NATIVE_REGULAR_KEYS')
    native_keys=frozenset(ast.literal_eval(keys_node.value.args[0]))
    assert config128 in native_keys
    reg_ns={'REGULAR_KERNELS':{config128:reg},'triton':triton}
    exec(definition(REGULAR,'launch_regular'),reg_ns)
    # Use R8's actual predicates and launchers with metadata-only, contiguous FP32 tensors.
    ns=dict(torch=torch,triton=triton,regular=SimpleNamespace(NATIVE_REGULAR_KEYS=native_keys,
            launch_regular=reg_ns['launch_regular']),_bmm_regular_kernel=generic)
    for name in ('select_kernel','supports_native_layout','_supports_regular_layout',
                 '_launch_tle_regular','_launch_generic'):
        exec(definition(BMM,name),ns)
    exec(definition(SPLITK,'launch_small_splitk'),ns)
    manifest={}
    for row in json.loads(PLAN.read_text())['groups']:
        n=row['key_slots']; batch=4*row['query_tiles']; m,k=512,128
        tensors=[torch.empty(shape,dtype=torch.float32,device='meta') for shape in (
            (batch,m,k),(batch,k,n),(batch,m,n))]
        assert not ns['launch_small_splitk'](*tensors)
        family,cfg=ns['select_kernel'](torch.float32,batch,m,n,k)
        if ns['_launch_tle_regular'](*tensors):
            selected=reg
        else:
            assert family=='generic' and all(t.is_contiguous() for t in tensors)
            ns['_launch_generic'](*tensors,batch,m,n,k)
            selected=generic
        ptr_names=selected.kernel.arg_names[:3]
        module=ASTSource(selected.kernel,dict.fromkeys(ptr_names,'*fp32'),constexprs=selected.constants,
                         attrs={(i,):[['tt.divisibility',16]] for i in range(3)})
        options = dict(selected.options, allowed_dot_input_precisions=('ieee', 'tf32'))
        dest = ROOT / ('n' + str(n))
        dest.mkdir(exist_ok=True)
        built = compile_prerounded_qk(module, GPUTarget('hip','gfx938',64), options, dest)
        isa=built.asm['amdgcn']
        scratch=verify_null_scratch(built.asm['llir'],built.metadata.profile_scratch_size)
        assert re.search(r'\.amdhsa_kernarg_size\s+40\s',isa)
        dest=ROOT/('n'+str(n))
        dest.mkdir(exist_ok=True)
        (dest/'r8.hsaco').write_bytes(built.asm['hsaco'])
        (dest/'r8.s').write_text(isa)
        for ext in ('ttir', 'llir'):
            (dest / ('r8.' + ext)).write_text(built.asm[ext])
        matrix_ops = re.findall(r'(?m)^\s*(v_(?:mfma|mmac)\w+)', isa)
        if set(matrix_ops) != {'v_mmac_f32_16x16x8_tf32'}:
            raise ValueError(f'QK N={n}: unexpected matrix ISA {set(matrix_ops)}')
        tile=[cfg[1],cfg[2],cfg[3]] if cfg else [selected.constants[x] for x in ('TILE_M','TILE_N','TILE_K')]
        manifest[n]=dict(shape=[batch,m,n,k],family=family,config=cfg,tile=tile,
             output_bytes=tensors[2].numel()*4,symbol=built.metadata.name,grid=selected.grid,
             threads=64*selected.options['num_warps'],shared=built.metadata.shared,scratch=scratch,
             constants=selected.constants,options=options,xf32_instructions=len(matrix_ops),hsaco_sha256=sha(dest/'r8.hsaco'),
             matrix_isa=sorted(set(re.findall(r'(?m)^\s*(v_(?:mfma|mmac)\w+)',isa))))
    lines=['inline unsigned R8GridX(unsigned cols) {','  switch (cols) {']
    for n,row in manifest.items():
        assert row['grid'][1]==row['shape'][0] and row['threads']==256
        lines.append(f'    case {n}: return {row["grid"][0]};')
    (ROOT/'r8_grid.h').write_text('\n'.join(lines+['    default: return 0;','  }','}'])+'\n')
    info=dict(buckets=manifest,source_sha256={f.name:sha(f) for f in (BMM,REGULAR,SPLITK,EXT)},
              compiler=triton.__file__,version=triton.__version__,arch='gfx938',mode='R8 branch and tile, explicit XF32, bilateral RNE at FFI input')
    (ROOT/'build.json').write_text(json.dumps(info,indent=2))
    print([(n,v['family'],v['symbol'],v['tile']) for n,v in manifest.items()])
if __name__=='__main__': main()
