"""Grouped output tiles with load-time transposes and an optional prepared RHS."""
import triton
import triton.language as tl
from linear_kernels import _activation


@triton.jit
def training_gemm(a,b,out, M:tl.constexpr,K:tl.constexpr,N:tl.constexpr,
                  TA:tl.constexpr,TB:tl.constexpr,S:tl.constexpr,
                  BM:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr,GROUP:tl.constexpr,
                  ROUND_A:tl.constexpr,ROUND_B:tl.constexpr,WIDE:tl.constexpr):
    tl.static_assert(WIDE or (M*K < 2147483648 and K*N < 2147483648 and S*M*N < 2147483648))
    tl.static_assert(N%BN == 0)
    pid = tl.program_id(0)
    split = tl.program_id(1)
    nm:tl.constexpr = tl.cdiv(M,BM)
    nn:tl.constexpr = N//BN
    group_start = pid//(GROUP*nn)*GROUP
    height = tl.minimum(nm-group_start,GROUP)
    local = pid%(GROUP*nn)
    rows=(group_start+local%height)*BM + tl.arange(0,BM)
    cols=(local//height)*BN + tl.arange(0,BN)
    # Clamp only unused output rows; their computed values are never stored.
    rm=tl.where(rows<M,rows,0)
    blocks:tl.constexpr=tl.cdiv(K,BK)
    first=split*blocks//S
    stop=(split+1)*blocks//S
    ks=first*BK+tl.arange(0,BK)
    # Use wide offsets before multiplying a row or split by its stride.
    # Tile indices, masks and loop counters stay in 32 bits.
    if WIDE:
        rm = rm.to(tl.int64)
        ks = ks.to(tl.int64)
        cols = cols.to(tl.int64)
    if TA:
        ap=a+ks[None,:]*M+rm[:,None]
    else:
        ap=a+rm[:,None]*K+ks[None,:]
    if TB:
        bp=b+cols[None,:]*K+ks[:,None]
    else:
        bp=b+ks[:,None]*N+cols[None,:]
    acc=tl.full((BM,BN),0,tl.float32)
    whole=tl.minimum(stop,K//BK)
    for block in range(first,whole):
        x=_activation(tl.load(ap),ROUND_A)
        y=_activation(tl.load(bp),ROUND_B)
        acc=tl.dot(x,y,acc,allow_tf32=False)
        ap+=BK*(M if TA else 1)
        bp+=BK*(1 if TB else N)
    if K%BK:
        if stop>whole:
            mask=tl.arange(0,BK)<K%BK
            x=_activation(tl.load(ap,mask[None,:],0.),ROUND_A)
            y=_activation(tl.load(bp,mask[:,None],0.),ROUND_B)
            acc=tl.dot(x,y,acc,allow_tf32=False)
    if WIDE:
        output_rows = split.to(tl.int64)*M + rows.to(tl.int64)
    else:
        output_rows = split*M + rows
    tl.store(out+output_rows[:,None]*N+cols[None,:],acc,rows[:,None]<M)
