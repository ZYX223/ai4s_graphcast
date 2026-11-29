"""BW1100 XF32 gradient GEMMs with RNE at the operand load and FP32 accumulation."""
import triton
import triton.language as tl
from linear_kernels import _activation


@triton.jit
def training_gemm(a,b,out, M:tl.constexpr,K:tl.constexpr,N:tl.constexpr,
                  TA:tl.constexpr,TB:tl.constexpr,S:tl.constexpr,
                  BM:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr):
    tile = tl.program_id(0)
    split = tl.program_id(1)
    rows = tile // tl.cdiv(N,BN)*BM + tl.arange(0,BM)
    cols = tile % tl.cdiv(N,BN)*BN + tl.arange(0,BN)
    blocks:tl.constexpr = tl.cdiv(K,BK)
    first = split*blocks//S
    last = (split+1)*blocks//S
    ks = first*BK + tl.arange(0,BK)
    rr=rows.to(tl.int64)
    cc=cols.to(tl.int64)
    if TA:
        ap = a + ks[None,:].to(tl.int64)*M + rr[:,None]
    else:
        ap = a + rr[:,None]*K + ks[None,:]
    if TB:
        bp = b + cc[None,:]*K + ks[:,None]
    else:
        bp = b + ks[:,None].to(tl.int64)*N + cc[None,:]
    acc=tl.full((BM,BN),0,tl.float32)
    for block in range(first,last):
        valid_k=block*BK+tl.arange(0,BK)<K
        x=tl.load(ap,(rows[:,None]<M)&valid_k[None,:],other=0.)
        w=tl.load(bp,valid_k[:,None]&(cols[None,:]<N),other=0.)
        acc=tl.dot(_activation(x,True),_activation(w,True),acc,allow_tf32=False)
        ap+=BK*(M if TA else 1)
        bp+=BK*(1 if TB else N)
    tl.store(out+(split.to(tl.int64)*M+rr[:,None])*N+cc[None,:],acc,(rows[:,None]<M)&(cols[None,:]<N))


@triton.jit
def sum_partials(part,out, SIZE:tl.constexpr,S:tl.constexpr,BLOCK:tl.constexpr):
    lane=tl.program_id(0).to(tl.int64)*BLOCK+tl.arange(0,BLOCK)
    acc=tl.full((BLOCK,),0,tl.float32)
    for s in range(S):
        acc+=tl.load(part+s.to(tl.int64)*SIZE+lane,lane<SIZE,other=0.)
    tl.store(out+lane,acc,lane<SIZE)
