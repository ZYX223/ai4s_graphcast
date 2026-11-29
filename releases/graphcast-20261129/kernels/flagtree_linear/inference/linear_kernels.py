"""Triton device code for GraphCast Operational Linear on BW1100.

mm_kernel covers ordinary projections and the mesh row-tile schedule. panel_mm
keeps the experimental panel addressing, transposed dot and packed weights
together. K=4, paired output tiles and standalone activation rounding have
distinct instruction sequences or launch ABIs and are defined below.
"""
import triton
import triton.language as tl


@triton.jit
def _activation(value, ROUND: tl.constexpr):
    if ROUND:
        bits = value.to(tl.uint32, bitcast=True)
        rounded = (bits + 4095 + ((bits >> 13) & 1)) & 0xffffe000
        bits = tl.where((bits & 0x7f800000) == 0x7f800000, bits, rounded)
        return bits.to(tl.float32, bitcast=True)
    else:
        return value


@triton.jit
def mm_kernel(a_ptr, b_ptr, c_ptr, bias_ptr,
              M: tl.constexpr, PK: tl.constexpr, WN: tl.constexpr, CN: tl.constexpr,
              BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
              ROUND: tl.constexpr, REBASE: tl.constexpr,
              STATIC_GRID: tl.constexpr, STRIPES: tl.constexpr,
              GROUP: tl.constexpr, SNAKE: tl.constexpr):
    pid = tl.program_id(0)
    if STATIC_GRID:
        # rowtile uses GROUP=1. Adjacent workgroups read the same 128 input rows.
        num_m: tl.constexpr = (M + BM - 1) // BM
        num_n: tl.constexpr = CN // BN
        total: tl.constexpr = num_m * num_n
        tl.static_assert(total % STRIPES == 0 and num_m % GROUP == 0 and CN % BN == 0)
        pid = pid % STRIPES * (total // STRIPES) + pid // STRIPES
        group = pid // (GROUP * num_n)
        col = (pid // GROUP) % num_n
        if SNAKE:
            col = tl.where(group % 2 == 1, num_n - 1 - col, col)
        first_row = (group * GROUP + pid % GROUP) * BM
    else:
        # The last group can contain fewer than eight row tiles.
        num_m = tl.cdiv(M, BM)
        num_n = tl.cdiv(CN, BN)
        first_tile = (pid // (8 * num_n)) * 8
        height = tl.minimum(num_m - first_tile, 8)
        lane = pid % (8 * num_n)
        first_row = (first_tile + lane % height) * BM
        col = lane // height
    row_lane = tl.arange(0, BM)
    rows = first_row + row_lane
    cols = col * BN + tl.arange(0, BN)
    ks = tl.arange(0,BK)

    if REBASE:
        # One wide pointer adjustment per workgroup. Local offsets fit in 32 bits.
        a_ptr += first_row.to(tl.int64)*PK
        row_index = tl.where(rows < M, row_lane, 0)
    elif (M + BM)*PK >= 2147483648:
        row_index = tl.where(rows < M,rows,0).to(tl.int64)
    else:
        row_index = tl.where(rows < M,rows,0)
    a = a_ptr + (row_index[:,None]*PK + ks[None,:])
    if WN % BN:
        b_cols = tl.where(cols < WN, cols, 0)
    else:
        b_cols = cols
    b = b_ptr + (ks[:,None]*WN + b_cols[None,:])

    acc = tl.full((BM,BN), 0, tl.float32)
    for _ in range(PK//BK):
        acc = tl.dot(_activation(tl.load(a), ROUND), tl.load(b), acc, allow_tf32=False)
        a += BK
        b += BK*WN
    if PK % BK:
        lhs = tl.load(a,ks[None,:] < PK % BK,other=0.)
        rhs = tl.load(b,ks[:,None] < PK % BK,other=0.)
        acc = tl.dot(_activation(lhs, ROUND),rhs,acc,allow_tf32=False)

    if (M + BM)*CN >= 2147483648:
        out_rows = rows.to(tl.int64)
    else:
        out_rows = rows
    out = c_ptr + (out_rows[:,None]*CN + cols[None,:])
    if CN % BN:
        y = acc + tl.load(bias_ptr+cols,cols<CN,0.)[None,:]
        tl.store(out,y,(rows[:,None]<M) & (cols[None,:]<CN))
    else:
        y = acc + tl.load(bias_ptr+cols)[None,:]
        tl.store(out,y,rows[:,None]<M)


@triton.jit
def panel_mm(a_ptr, b_ptr, c_ptr, bias_ptr,
            M: tl.constexpr, PK: tl.constexpr, WN: tl.constexpr, CN: tl.constexpr,
            BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
            ROUND: tl.constexpr, REBASE: tl.constexpr,
             PACKED: tl.constexpr, N_FIRST: tl.constexpr, TRANSPOSE_DOT: tl.constexpr):
    # Inputs have been RNE-rounded by the caller. Drop generic boundary logic only
    # where divisibility follows from the exact workload.
    tl.static_assert(not ROUND and WN == CN and CN % BN == 0 and PK % BK == 0)
    tl.static_assert(((M + BM - 1) // BM) % 8 == 0 and (M + BM) * PK < 2**31)
    pid = tl.program_id(0)
    ntiles = CN // BN
    row0 = (pid // (8 * ntiles) * 8 + pid % 8) * BM
    col0 = (pid // 8 % ntiles) * BN
    rows = row0 + tl.arange(0, BM)
    cols = col0 + tl.arange(0, BN)
    k = tl.arange(0, BK)
    # Only the last row tile has padding. Keep all panel strides uniform and
    # advance the common base pointer by a scalar at each iteration.
    safe_rows = tl.minimum(rows, M - 1)
    a_offsets = safe_rows[:, None] * PK + k[None, :]
    if PACKED:
        # A 16-column, 8-deep weight fragment stores each lane's adjacent K pair.
        # Index [K/8, N/16, 4, 16, 2] (or [N/16, K/8, ...]) inside the flat FFI buffer.
        tile_k = k[:, None] // 8
        tile_n = cols[None, :] // 16
        lane = ((k[:, None] % 8) // 2) * 32 + (cols[None, :] % 16) * 2 + k[:, None] % 2
        if N_FIRST:
            b_offsets = (tile_n * (PK // 8) + tile_k) * 128 + lane
            panel_stride = (BK // 8) * 128
        else:
            b_offsets = (tile_k * (WN // 16) + tile_n) * 128 + lane
            panel_stride = BK * WN
    else:
        b_offsets = k[:, None] * WN + cols[None, :]
        panel_stride = BK * WN
    if TRANSPOSE_DOT:
        acc = tl.full((BN, BM), 0, tl.float32)
    else:
        acc = tl.full((BM, BN), 0, tl.float32)
    for panel in range(PK // BK):
        x = tl.load((a_ptr + panel * BK) + a_offsets)
        w = tl.load((b_ptr + panel * panel_stride) + b_offsets)
        if TRANSPOSE_DOT:
            acc = tl.dot(tl.trans(w), tl.trans(x), acc, allow_tf32=False)
        else:
            acc = tl.dot(x, w, acc, allow_tf32=False)
    if TRANSPOSE_DOT:
        acc = tl.trans(acc)
    y = acc + tl.load(bias_ptr + cols)[None, :]
    tl.store(c_ptr + rows[:, None] * CN + cols[None, :], y, rows[:, None] < M)


@triton.jit
def tiny_kernel(a, b, c, bias, M: tl.constexpr, N: tl.constexpr,
                BM: tl.constexpr, BN: tl.constexpr):
    # Inputs have already been rounded. Match the delivery's scalar accumulation order.
    pid = tl.program_id(0)
    rows = pid//(N//BN)*BM + tl.arange(0,BM)
    cols = pid%(N//BN)*BN + tl.arange(0,BN)
    acc = tl.full((BM,BN),0.,tl.float32)
    for j in tl.static_range(4):
        x = tl.load(a+rows*4+j,rows<M,0.)
        w = tl.load(b+j*N+cols)
        acc = tl.fma(x[:,None],w[None,:],acc)
    tl.store(c+rows[:,None]*N+cols[None,:],acc+tl.load(bias+cols)[None,:],rows[:,None]<M)


@triton.jit
def edge_pair_kernel(a_ptr, b_ptr, c_ptr, bias_ptr,
                     M: tl.constexpr, PK: tl.constexpr, WN: tl.constexpr, CN: tl.constexpr,
                     BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                     ROUND: tl.constexpr, REBASE: tl.constexpr):
    """One workgroup reuses its rounded activation tile for two adjacent weight tiles."""
    tl.static_assert(WN == CN and CN % BN == 0 and PK % BK == 0)
    pid = tl.program_id(0)
    num_cols = CN // BN
    first_tile = (pid // (8 * num_cols)) * 8
    group_height = tl.minimum(tl.cdiv(M, BM) - first_tile, 8)
    lane = pid % (8 * num_cols)
    first_row = (first_tile + lane % group_height) * BM
    row_lane = tl.arange(0, BM)
    valid_rows = first_row + row_lane < M
    col0 = (lane // group_height) * BN + tl.arange(0, BN // 2)
    col1 = col0 + BN // 2
    k = tl.arange(0, BK)
    # Use a wide offset once. Each row inside the tile has a short stride.
    a = a_ptr + first_row.to(tl.int64) * PK + tl.where(valid_rows, row_lane, 0)[:, None] * PK + k[None, :]
    b0 = b_ptr + k[:, None] * WN + col0[None, :]
    b1 = b_ptr + k[:, None] * WN + col1[None, :]
    acc0 = tl.full((BM, BN // 2), 0, tl.float32)
    acc1 = tl.full((BM, BN // 2), 0, tl.float32)
    for _ in range(PK // BK):
        x = _activation(tl.load(a), ROUND)
        acc0 = tl.dot(x, tl.load(b0), acc0, allow_tf32=False)
        acc1 = tl.dot(x, tl.load(b1), acc1, allow_tf32=False)
        a += BK
        b0 += BK * WN
        b1 += BK * WN
    output = c_ptr + first_row.to(tl.int64) * CN + row_lane[:, None] * CN
    tl.store(output + col0[None, :], acc0 + tl.load(bias_ptr + col0)[None, :], valid_rows[:, None])
    tl.store(output + col1[None, :], acc1 + tl.load(bias_ptr + col1)[None, :], valid_rows[:, None])


@triton.jit
def round_input_kernel(src, dst, COUNT: tl.constexpr, BLOCK: tl.constexpr):
    """One coalesced pass over X; compute the 64-bit base once for each block."""
    start = tl.program_id(0).to(tl.int64) * BLOCK
    offset = tl.arange(0, BLOCK)
    valid = offset < COUNT - start
    x = tl.load(src + start + offset, mask=valid, other=0.)
    tl.store(dst + start + offset, _activation(x, True), mask=valid)


def gemm_specialization(plan):
    """Select the JIT entry and constexpr options. All cases keep the four-pointer ABI."""
    from linear_plan import MESH_TILES, SCHEDULES

    name = plan.name
    if name in ("pair128", "pair256"):
        return edge_pair_kernel, {}
    if name in MESH_TILES and name not in SCHEDULES:
        return panel_mm, dict(PACKED=name.startswith("pack"), N_FIRST=name == "packn_reg",
                              TRANSPOSE_DOT=name.startswith("flip"))
    stripes, group, snake = SCHEDULES.get(name, (1, 8, False))
    return mm_kernel, dict(STATIC_GRID=name in SCHEDULES, STRIPES=stripes,
                           GROUP=group, SNAKE=snake)
