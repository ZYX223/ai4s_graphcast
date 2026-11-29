"""BW1100 split-K GEMM for the mesh weight gradient on two row-major inputs."""
import triton
import triton.language as tl


@triton.jit
def training_gemm(a,b,out,M:tl.constexpr,K:tl.constexpr,N:tl.constexpr,
                  S:tl.constexpr,BM:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr,
                  SWAPPED:tl.constexpr,INTERLEAVE:tl.constexpr):
    # Each workgroup writes a disjoint tile of the split's partial dW.
    tl.static_assert(M%BM==0 and N%BN==0)
    tl.static_assert(((K+BK-1)//BK)%S==0)
    tl.static_assert(K*M < 2147483648 and K*N < 2147483648 and S*M*N < 2147483648)
    tile=tl.program_id(0)
    split=tl.program_id(1)
    m=tile//(N//BN)*BM+tl.arange(0,BM)
    n=tile%(N//BN)*BN+tl.arange(0,BN)
    num_blocks:tl.constexpr=((K+BK-1)//BK)//S
    if INTERLEAVE:
        k=split*BK+tl.arange(0,BK)
        step:tl.constexpr=S*BK
    else:
        k=split*(BK*num_blocks)+tl.arange(0,BK)
        step:tl.constexpr=BK
    ap=a+k[:,None]*M+m[None,:]
    bp=b+k[:,None]*N+n[None,:]
    if SWAPPED:
        acc=tl.full((BN,BM),0,tl.float32)
    else:
        acc=tl.full((BM,BN),0,tl.float32)
    # The last global K block has a tail. All earlier loads are unmasked.
    for j in range(0,num_blocks-1):
        x=tl.load(ap)
        dy=tl.load(bp)
        if SWAPPED:
            acc=tl.dot(tl.trans(dy),x,acc,allow_tf32=False)
        else:
            acc=tl.dot(tl.trans(x),dy,acc,allow_tf32=False)
        ap+=step*M
        bp+=step*N
    ok=(k+(num_blocks-1)*step)<K
    x=tl.load(ap,ok[:,None],0.)
    dy=tl.load(bp,ok[:,None],0.)
    if SWAPPED:
        result=tl.trans(tl.dot(tl.trans(dy),x,acc,allow_tf32=False))
    else:
        result=tl.dot(tl.trans(x),dy,acc,allow_tf32=False)
    tl.store(out+(split*M+m[:,None])*N+n[None,:],result)
