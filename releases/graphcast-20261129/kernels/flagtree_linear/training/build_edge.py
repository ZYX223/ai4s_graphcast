"""Compile the requested BW1100 artifacts offline, including verified XF32 instructions."""
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from types import SimpleNamespace

SOURCE=Path('/experiment')
FROZEN=Path('/frozen')
sys.path.insert(0,str(FROZEN/'triton-source'))
from plans import Product,descriptors,ceildiv


def build(spec):
    from edge_configs import Config, physical_shapes, needs_wide
    prod, cfg = spec
    c = Config(*cfg)
    import triton
    from triton.compiler import ASTSource
    from build_kernels import TARGET,FLAGS,vendor_xf32
    from grad_kernels import sum_partials
    from mesh_dw_kernel import training_gemm
    from mesh_configs import layouts
    from build_kernels import MESH_TILES
    layout = dict(layouts())[c]
    MESH_TILES[c.name] = (c.bm,c.bn,c.bk,layout.warps)
    p=Product(*prod)
    folder=SOURCE/'edge-artifacts'/c.name
    folder.mkdir(parents=True,exist_ok=True)
    bm,bn,bk=c.bm,c.bn,c.bk
    funcs=[(training_gemm,('a','b','out'),dict(M=p.rows,K=p.reduction,N=p.cols,S=c.parts,SWAPPED=layout.swapped,INTERLEAVE=layout.interleave,BM=bm,BN=bn,BK=bk),
            (*physical_shapes(p,c),(c.parts*p.rows,p.cols)),(ceildiv(p.rows,bm)*ceildiv(p.cols,bn),c.parts))]
    if c.parts>1:
        partial=(c.parts*p.rows,p.cols)
        funcs.append((sum_partials,('part','out'),dict(SIZE=p.rows*p.cols,S=c.parts,BLOCK=256),
                      (partial,partial,(p.rows,p.cols)),(ceildiv(p.rows*p.cols,256),1)))
    records=[]
    for kernel,names,constants,shapes,grid in funcs:
        ast=ASTSource(kernel,dict.fromkeys(names,'*fp32'),constexprs=constants,attrs={(i,):[('tt.divisibility',16)] for i in range(len(names))})
        obj=triton.compile(ast,target=TARGET,options=FLAGS)
        if kernel is training_gemm:
            policy=SimpleNamespace(name=c.name,round_in_kernel=False,swizzle_b=False)
            obj=vendor_xf32(obj.asm['ttir'],folder,policy)
            from lds_layout import specialize
            obj=specialize(obj,folder,policy,layout)
        isa=obj.asm['amdgcn']
        kinds=sorted(set(re.findall(r'(?m)^\s*(v_(?:mmac|mfma)\S*)\s',isa)))
        assert kinds==(['v_mmac_f32_16x16x8_tf32'] if kernel is training_gemm else []),kinds
        assert obj.metadata.shared<=65536 and getattr(obj.metadata,'global_scratch_size',0)==obj.metadata.profile_scratch_size==0
        size=int(re.search(r'\.amdhsa_kernarg_size\s+(\d+)',isa)[1])
        assert size==8*(len(names)+2),size
        code=obj.asm['hsaco']; file=folder/(obj.metadata.name+'.hsaco');file.write_bytes(code)
        records.append(dict(symbol=obj.metadata.name,file=str(file.relative_to(SOURCE)),sha256=hashlib.sha256(code).hexdigest(),
                            shared=obj.metadata.shared,threads=obj.metadata.num_warps*64,grid=grid,shapes=shapes,isa=kinds))
    return c.name,records


def main():
    from edge_configs import DW
    from mesh_configs import layouts
    jobs=[(DW,c) for c,_ in layouts()]
    with concurrent.futures.ProcessPoolExecutor(max_workers=3) as pool:
        result=dict(pool.map(build,jobs))
    previous=json.loads((SOURCE/'previous-edge-receipts.json').read_text())
    assert not set(previous).intersection(result)
    (SOURCE/'edge-artifacts/receipts.json').write_text(json.dumps(dict(previous, **result),indent=2))
    print('Compiled',len(result),'edge candidates')

if __name__=='__main__': main()
