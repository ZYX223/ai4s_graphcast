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
    import triton
    from triton.compiler import ASTSource
    from build_kernels import TARGET,FLAGS,vendor_xf32
    from grad_kernels import training_gemm,sum_partials
    p=Product(*spec)
    folder=SOURCE/'artifacts'/p.tag
    folder.mkdir(parents=True,exist_ok=True)
    bm=16 if p.rows<32 else 64
    bn=64
    bk=32
    funcs=[(training_gemm,('a','b','out'),dict(M=p.rows,K=p.reduction,N=p.cols,TA=p.transpose_a,TB=p.transpose_b,S=p.parts,BM=bm,BN=bn,BK=bk),
            (*p.inputs,(p.parts*p.rows,p.cols)),(ceildiv(p.rows,bm)*ceildiv(p.cols,bn),p.parts))]
    if p.parts>1:
        partial=(p.parts*p.rows,p.cols)
        funcs.append((sum_partials,('part','out'),dict(SIZE=p.rows*p.cols,S=p.parts,BLOCK=256),
                      (partial,partial,(p.rows,p.cols)),(ceildiv(p.rows*p.cols,256),1)))
    records=[]
    for kernel,names,constants,shapes,grid in funcs:
        ast=ASTSource(kernel,dict.fromkeys(names,'*fp32'),constexprs=constants,attrs={(i,):[('tt.divisibility',16)] for i in range(len(names))})
        obj=triton.compile(ast,target=TARGET,options=FLAGS)
        if kernel is training_gemm:
            policy=SimpleNamespace(name='training',round_in_kernel=False,swizzle_b=False)
            obj=vendor_xf32(obj.asm['ttir'],folder,policy)
        isa=obj.asm['amdgcn']
        kinds=sorted(set(re.findall(r'(?m)^\s*(v_(?:mmac|mfma)\S*)\s',isa)))
        assert kinds==(['v_mmac_f32_16x16x8_tf32'] if kernel is training_gemm else []),kinds
        assert obj.metadata.shared<=65536 and getattr(obj.metadata,'global_scratch_size',0)==obj.metadata.profile_scratch_size==0
        size=int(re.search(r'\.amdhsa_kernarg_size\s+(\d+)',isa)[1])
        assert size==8*(len(names)+2),size
        code=obj.asm['hsaco']; file=folder/(obj.metadata.name+'.hsaco');file.write_bytes(code)
        records.append(dict(symbol=obj.metadata.name,file=str(file.relative_to(SOURCE)),sha256=hashlib.sha256(code).hexdigest(),
                            shared=obj.metadata.shared,threads=obj.metadata.num_warps*64,grid=grid,shapes=shapes,isa=kinds))
    return p.tag,records


def main():
    import jax
    choices=json.loads((FROZEN/'routing.json').read_text())['merged']
    shapes=[tuple(map(int,s.split('_'))) for s in choices]+[(40962,184,512)]
    plans={d for shape in shapes for d in descriptors(*shape)}
    plans.add(Product(40962,184,512,False,False,1))
    rocm=Path(os.environ['ROCM_PATH'])
    subprocess.run(['g++','-shared','-fPIC','-std=c++17','-O2','-D__HIP_PLATFORM_AMD__','-I'+jax.ffi.include_dir(),'-I'+str(rocm/'include'),
                    str(SOURCE/'training_ffi.cpp'),'-L'+str(rocm/'lib'),'-lamdhip64','-o',str(SOURCE/'training_ffi.so')],check=True)
    with concurrent.futures.ProcessPoolExecutor(max_workers=3) as pool:
        result=dict(pool.map(build,sorted(plans)))
    (SOURCE/'artifacts/receipts.json').write_text(json.dumps(result,indent=2))
    print('Built products',len(plans),'code objects',sum(map(len,result.values())))

if __name__=='__main__': main()
