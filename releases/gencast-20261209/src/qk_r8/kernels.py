import triton
import triton.language as tl
import r8_ext as ext
@triton.jit
def _native_dot(
    A,
    B,
    C,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    GROUP: tl.constexpr,
    TM: tl.constexpr,
    TN: tl.constexpr,
    TK: tl.constexpr,
    STAGES: tl.constexpr,
):
    # Complete native body: dtype/layout scheduling is left to the compiler.
    pid = tl.program_id(0)
    batch = tl.program_id(1).to(tl.int64)
    gm = tl.cdiv(M, TM)
    gn = tl.cdiv(N, TN)
    first = pid // (GROUP * gn) * GROUP
    gs = tl.minimum(GROUP, gm - first)
    m0 = (first + pid % (GROUP * gn) % gs) * TM
    n0 = pid % (GROUP * gn) // gs * TN
    rm = m0 + tl.arange(0, TM)
    rn = n0 + tl.arange(0, TN)
    rk = tl.arange(0, TK)
    acc = tl.zeros((TM, TN), tl.float32)
    for off in tl.range(0, K, TK, num_stages=STAGES, loop_unroll_factor=1):
        kk = off + rk
        av = tl.load(
            A + batch * M * K + rm[:, None].to(tl.int64) * K + kk[None, :],
            (rm[:, None] < M) & (kk[None, :] < K),
            other=0.0,
        )
        bv = tl.load(
            B + batch * K * N + kk[:, None].to(tl.int64) * N + rn[None, :],
            (kk[:, None] < K) & (rn[None, :] < N),
            other=0.0,
        )
        acc = tl.dot(av, bv, acc, input_precision="tf32")
    tl.store(
        C + batch * M * N + rm[:, None].to(tl.int64) * N + rn[None, :],
        acc,
        (rm[:, None] < M) & (rn[None, :] < N),
    )

@triton.jit
def regular_2_128_128_16_2_2(
    A, B, C, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr, GROUP: tl.constexpr
):
    _native_dot(A, B, C, M, N, K, GROUP, 128, 128, 16, 2)
@triton.jit
def _bmm_regular_kernel(
    A,
    B,
    O,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    stride_ab: tl.constexpr,
    stride_am: tl.constexpr,
    stride_ak: tl.constexpr,
    stride_bb: tl.constexpr,
    stride_bk: tl.constexpr,
    stride_bn: tl.constexpr,
    stride_ob: tl.constexpr,
    stride_om: tl.constexpr,
    stride_on: tl.constexpr,
    TILE_M: tl.constexpr,
    TILE_N: tl.constexpr,
    TILE_K: tl.constexpr,
    DIVISIBLE_M: tl.constexpr,
    DIVISIBLE_N: tl.constexpr,
    DIVISIBLE_K: tl.constexpr,
    LOOP_STAGES: tl.constexpr = 1,
    A_CONTIGUOUS: tl.constexpr = False,
    B_CONTIGUOUS: tl.constexpr = False,
    B_COLUMN_MAJOR: tl.constexpr = False,
    # B==1 uses a two-dimensional launch and skips the batch pointer update.
    BATCHED: tl.constexpr = True,
    IS_FP64: tl.constexpr = False,
):
    if BATCHED:
        pid_b = ext.program_id(1).to(tl.int64)
        A += pid_b * stride_ab
        B += pid_b * stride_bb
        O += pid_b * stride_ob

    # Flatten tiles with N varying fastest, as in the original device entry.
    # This preserves operand reuse while all strides remain compile-time values.
    pid = ext.program_id(0)
    grid_n = tl.cdiv(N, TILE_N)
    pid_m = pid // grid_n
    pid_n = pid % grid_n

    offs_m = pid_m * TILE_M + tl.arange(0, TILE_M)
    offs_n = pid_n * TILE_N + tl.arange(0, TILE_N)
    offs_k = tl.arange(0, TILE_K)

    if DIVISIBLE_M:
        offs_m_load = tl.max_contiguous(tl.multiple_of(offs_m % M, TILE_M), TILE_M)
    else:
        offs_m_load = offs_m
    if DIVISIBLE_N:
        offs_n_load = tl.max_contiguous(tl.multiple_of(offs_n % N, TILE_N), TILE_N)
    else:
        offs_n_load = offs_n

    if not DIVISIBLE_M:
        mask_m = offs_m < M
    if not DIVISIBLE_N:
        mask_n = offs_n < N

    if A_CONTIGUOUS:
        a_ptrs = A + offs_m_load[:, None].to(tl.int64) * stride_am + offs_k[None, :]
        a_step = TILE_K
    else:
        a_ptrs = (
            A
            + offs_m_load[:, None].to(tl.int64) * stride_am
            + offs_k[None, :].to(tl.int64) * stride_ak
        )
        a_step = TILE_K * stride_ak
    if B_COLUMN_MAJOR:
        # A transposed B has physical [N, K] order.  Load that order so the
        # K dimension is contiguous, then transpose the register tile back to
        # the logical [K, N] layout expected by tl.dot.
        b_ptrs = (
            B
            + offs_n_load[:, None].to(tl.int64) * stride_bn
            + offs_k[None, :].to(tl.int64) * stride_bk
        )
        b_step = TILE_K * stride_bk
    elif B_CONTIGUOUS:
        b_ptrs = (
            B
            + offs_k[:, None].to(tl.int64) * stride_bk
            + offs_n_load[None, :].to(tl.int64)
        )
        b_step = TILE_K * stride_bk
    else:
        b_ptrs = (
            B
            + offs_k[:, None].to(tl.int64) * stride_bk
            + offs_n_load[None, :].to(tl.int64) * stride_bn
        )
        b_step = TILE_K * stride_bk
    o_ptrs = (
        O
        + offs_m[:, None].to(tl.int64) * stride_om
        + offs_n[None, :].to(tl.int64) * stride_on
    )

    if IS_FP64:
        # Hygon's matrix-dot lowering does not support FP64 accumulation.
        # Use native Triton outer products for this correctness fallback.
        o64 = tl.zeros((TILE_M, TILE_N), dtype=tl.float64)
        for kk in range(K):
            av = tl.load(
                A + offs_m.to(tl.int64) * stride_am + kk.to(tl.int64) * stride_ak,
                offs_m < M,
                other=0.0,
            )
            bv = tl.load(
                B + kk.to(tl.int64) * stride_bk + offs_n.to(tl.int64) * stride_bn,
                offs_n < N,
                other=0.0,
            )
            o64 += av[:, None] * bv[None, :]
        tl.store(o_ptrs, o64, (offs_m < M)[:, None] & (offs_n < N)[None, :])
    else:
        o = tl.zeros((TILE_M, TILE_N), dtype=tl.float32)

        if DIVISIBLE_K:
            loop_end = K
        else:
            loop_end = tl.cdiv(K, TILE_K) * TILE_K - TILE_K
        for _ in tl.range(
            0, loop_end, TILE_K, num_stages=LOOP_STAGES, loop_unroll_factor=1
        ):
            if DIVISIBLE_M:
                mask_a = None
            else:
                mask_a = mask_m[:, None]
            if B_COLUMN_MAJOR:
                if DIVISIBLE_N:
                    mask_b = None
                else:
                    mask_b = mask_n[:, None]
            elif DIVISIBLE_N:
                mask_b = None
            else:
                mask_b = mask_n[None, :]
            a = tl.load(a_ptrs, mask_a)
            b = tl.load(b_ptrs, mask_b)
            if B_COLUMN_MAJOR:
                b = tl.trans(b)
            o = tl.dot(a, b, o, input_precision="tf32")
            a_ptrs += a_step
            b_ptrs += b_step

        if not DIVISIBLE_K:
            rk = loop_end + offs_k
            mask_k = rk < K
            if DIVISIBLE_M:
                mask_a = mask_k[None, :]
            else:
                mask_a = mask_m[:, None] & mask_k[None, :]
            if B_COLUMN_MAJOR:
                if DIVISIBLE_N:
                    mask_b = mask_k[None, :]
                else:
                    mask_b = mask_n[:, None] & mask_k[None, :]
            elif DIVISIBLE_N:
                mask_b = mask_k[:, None]
            else:
                mask_b = mask_n[None, :] & mask_k[:, None]
            a = tl.load(a_ptrs, mask_a, other=0.0)
            b = tl.load(b_ptrs, mask_b, other=0.0)
            if B_COLUMN_MAJOR:
                b = tl.trans(b)
            o = tl.dot(a, b, o, input_precision="tf32")

        if DIVISIBLE_M and DIVISIBLE_N:
            mask_c = None
        elif DIVISIBLE_M and not DIVISIBLE_N:
            mask_c = mask_n[None, :]
        elif not DIVISIBLE_M and DIVISIBLE_N:
            mask_c = mask_m[:, None]
        else:
            mask_c = mask_m[:, None] & mask_n[None, :]
        tl.store(o_ptrs, o, mask_c)
