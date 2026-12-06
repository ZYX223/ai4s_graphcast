# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Explicit gather/concatenate and scatter primitives for strided batched features.

Target computation is Triton. Framework calls allocate buffers and manage
autograd; scalar reads report bounds errors. Scatter caches version-checked index structure only; no source values or computed outputs are cached.
"""
import collections
import os
import weakref
from typing import NamedTuple

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable
from flag_gems.utils import libentry
from flag_gems.utils import triton_lang_extension as tle


_OPT_STATIC_GATHER = os.environ.get("GRAPHCAST_OPT_STATIC_GATHER") == "1"
_STATIC_GATHER_LIMIT_BYTES = 128 * 1024 * 1024
_STATIC_GATHER_LIMIT_ENTRIES = 32
_STATIC_GATHER_SNAPSHOTS = collections.OrderedDict()


class _GatherSnapshot(NamedTuple):
    roots: tuple
    indices: tuple
    versions: tuple
    nbytes: int



@libentry()
@triton.jit
def _flags_finish(Flags, Error, N: tl.constexpr, BLOCK: tl.constexpr):
    lane = tl.arange(0, BLOCK)
    value = tl.load(Flags + lane, lane < N, other=0)
    tl.store(Error, tl.max(value, 0))


@libentry()
@triton.jit
def _zero_pair(A, C, NA: tl.constexpr, NC: tl.constexpr, GRID: tl.constexpr, BLOCK: tl.constexpr):
    for start in range(tle.program_id(0), tl.cdiv(tl.maximum(NA, NC), BLOCK), GRID):
        offset = start.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        tl.store(A + offset, 0., offset < NA)
        tl.store(C + offset, 0., offset < NC)


@libentry()
@triton.jit
def _copy3(X, Out, B: tl.constexpr, N: tl.constexpr, C: tl.constexpr,
           XB: tl.constexpr, XN: tl.constexpr, XC: tl.constexpr,
           NB: tl.constexpr, GRID: tl.constexpr, BLOCK: tl.constexpr):
    pid = tle.program_id(0)
    for block in range(pid, NB, GRID):
        offset = block.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        valid = offset < B * N * C
        col = offset % C
        row = (offset // C) % N
        batch = offset // (C * N)
        value = tl.load(X + batch * XB + row * XN + col * XC, valid, other=0.)
        tl.store(Out + offset, value, valid)




@libentry()
@triton.jit
def _gather_concat_rows_kernel(
    Edge, Send, Recv, SI, RI, Out, Flags,
    B: tl.constexpr, E: tl.constexpr, NS: tl.constexpr, NR: tl.constexpr,
    CE: tl.constexpr, CS: tl.constexpr, CR: tl.constexpr,
    EB: tl.constexpr, ER: tl.constexpr, EC: tl.constexpr,
    SB: tl.constexpr, SR: tl.constexpr, SC: tl.constexpr,
    RB: tl.constexpr, RR: tl.constexpr, RC: tl.constexpr,
    IS: tl.constexpr, JS: tl.constexpr,
    NB: tl.constexpr, GRID: tl.constexpr, FC: tl.constexpr, BC: tl.constexpr,
    REPORT_BOUNDS: tl.constexpr,
):
    pid = tle.program_id(0)
    bad = tl.full((), False, tl.int1)
    for tile in range(pid, NB, GRID):
        row_flat = (tile // FC).to(tl.int64)
        row = row_flat % E
        batch = row_flat // E
        col = ((tile % FC) * BC + tl.arange(0, BC)).to(tl.int64)
        si = tl.load(SI + row * IS).to(tl.int64)
        ri = tl.load(RI + row * JS).to(tl.int64)
        sv = (si >= -NS) & (si < NS)
        rv = (ri >= -NR) & (ri < NR)
        if REPORT_BOUNDS:
            bad |= ~sv | ~rv
        si = tl.where(sv, tl.where(si < 0, si + NS, si), 0)
        ri = tl.where(rv, tl.where(ri < 0, ri + NR, ri), 0)
        ev = tl.load(Edge + batch * EB + row * ER + col * EC, col < CE, other=0.)
        ss = tl.load(Send + batch * SB + si * SR + col * SC, sv & (col < CS), other=0.)
        rr = tl.load(Recv + batch * RB + ri * RR + col * RC, rv & (col < CR), other=0.)
        base = row_flat * (CE + CS + CR)
        tl.store(Out + base + col, ev, col < CE)
        tl.store(Out + base + CE + col, ss, col < CS)
        tl.store(Out + base + CE + CS + col, rr, col < CR)
    if REPORT_BOUNDS:
        tl.store(Flags + pid, bad.to(tl.int32))


@libentry()
@triton.jit
def _copy_gather_indices(SI, RI, SO, RO, N, IS: tl.constexpr, JS: tl.constexpr,
                         BLOCK: tl.constexpr):
    for tile in range(tle.program_id(0), tl.cdiv(N, BLOCK), tl.num_programs(0)):
        position = tile.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        active = position < N
        senders = tl.load(SI + position * IS, active, other=0)
        receivers = tl.load(RI + position * JS, active, other=0)
        tl.store(SO + position, senders, active)
        tl.store(RO + position, receivers, active)


@libentry()
@triton.jit
def _gather_concat_rows_backward(
    Grad, SI, RI, GS, GR,
    B: tl.constexpr, E: tl.constexpr, NS: tl.constexpr, NR: tl.constexpr,
    CE: tl.constexpr, CS: tl.constexpr, CR: tl.constexpr,
    GB: tl.constexpr, GN: tl.constexpr, GC: tl.constexpr,
    IS: tl.constexpr, JS: tl.constexpr,
    NB: tl.constexpr, GRID: tl.constexpr, FC: tl.constexpr, BC: tl.constexpr,
):
    group = tle.program_id(0)
    if group > 0:
        for tile in range(group - 1, NB, GRID):
            row_flat = (tile // FC).to(tl.int64)
            row = row_flat % E
            batch = row_flat // E
            col = ((tile % FC) * BC + tl.arange(0, BC)).to(tl.int64)
            si = tl.load(SI + row * IS).to(tl.int64)
            ri = tl.load(RI + row * JS).to(tl.int64)
            si = tl.where(si < 0, si + NS, si)
            ri = tl.where(ri < 0, ri + NR, ri)
            base = batch * GB + row * GN
            s = tl.load(Grad + base + (CE + col) * GC, col < CS, other=0.).to(tl.float32)
            r = tl.load(Grad + base + (CE + CS + col) * GC, col < CR, other=0.).to(tl.float32)
            tl.atomic_add(GS + (batch * NS + si) * CS + col, s, col < CS, sem='relaxed')
            tl.atomic_add(GR + (batch * NR + ri) * CR + col, r, col < CR, sem='relaxed')


@libentry()
@triton.jit
def _copy_contiguous(X, Out, N: tl.constexpr, NB: tl.constexpr, GRID: tl.constexpr, BLOCK: tl.constexpr):
    for block in range(tle.program_id(0), NB, GRID):
        offset = block.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        value = tl.load(X + offset, offset < N, other=0.)
        tl.store(Out + offset, value, offset < N)


def _copy(value, dtype=None):
    result = torch.empty(value.shape, device=value.device, dtype=dtype or value.dtype)
    if value.numel():
        blocks = triton.cdiv(value.numel(), 1024)
        grid = min(blocks, 4096)
        if value.is_contiguous():
            _copy_contiguous[(grid,)](value, result, value.numel(), blocks, grid, 1024)
        else:
            _copy3[(grid,)](value, result, *value.shape, *value.stride(), blocks, grid, 1024,
                            num_warps=4, multibuffer=False)
    return result


def _validate_features(edge, send, recv, si, ri):
    xs = (edge, send, recv)
    if any(x.ndim != 3 or x.layout != torch.strided or x.is_conj() or x.is_neg() for x in xs):
        raise ValueError('features must be ordinary strided rank-three tensors')
    if edge.dtype not in (torch.float32, torch.float16, torch.bfloat16) or any(x.dtype != edge.dtype for x in xs):
        raise TypeError('features require a common float32/float16/bfloat16 dtype')
    if any(x.device != edge.device for x in (*xs, si, ri)) or edge.device.type != 'npu':
        raise ValueError('all arguments must be on one NPU device')
    if any(x.shape[0] != edge.shape[0] for x in xs) or any(x.shape[-1] <= 0 for x in xs):
        raise ValueError('batch dimensions must match and feature widths must be positive')
    if any(x.ndim != 1 or x.numel() != edge.shape[1] or x.dtype not in (torch.int32, torch.int64) for x in (si, ri)):
        raise ValueError('one int32/int64 index per edge is required')


def _check_flags(flags):
    error = torch.empty((), dtype=torch.int32, device=flags.device)
    _flags_finish[(1,)](flags, error, flags.numel(), triton.next_power_of_2(flags.numel()))
    if error.item():
        raise IndexError('gather/scatter index out of range')


@libentry()
@triton.jit
def _node_gradient_rows(
    output,
    index,
    values,
    rows,
    index_stride,
    OUTPUT_ROWS: tl.constexpr,
    FEATURES: tl.constexpr,
    OUTPUT_ROW_STRIDE: tl.constexpr,
    VALUE_ROW_STRIDE: tl.constexpr,
    BLOCK_COLS: tl.constexpr,
    ROWS_PER_PROGRAM: tl.constexpr,
):
    program = tle.program_id(0).to(tl.int64)
    columns = tl.arange(0, BLOCK_COLS).to(tl.int64)
    column_active = columns < FEATURES
    # Keep tail columns in the allocation even if masked transfers are issued.
    if FEATURES < BLOCK_COLS:
        columns = tl.where(column_active, columns, 0)
    for block in range(ROWS_PER_PROGRAM):
        row = (program - 1) * ROWS_PER_PROGRAM + block
        active = (program > 0) & (row < rows)
        row = tl.where(active, row, 0)
        destination = tl.load(index + row * index_stride, active, other=0).to(tl.int64)
        destination = tl.where(destination < 0, destination + OUTPUT_ROWS, destination)
        valid = active & (destination >= 0) & (destination < OUTPUT_ROWS)
        destination = tl.where(valid, destination, 0)
        mask = valid & column_active
        # One scalar destination per contiguous feature row avoids a vector of
        # unrelated pointers, while preserving atomic accumulation of repeats.
        value = tl.load(values + row * VALUE_ROW_STRIDE + columns, mask, other=0.0)
        tl.atomic_add(
            output + destination * OUTPUT_ROW_STRIDE + columns,
            value,
            mask,
            sem="relaxed",
        )


class _GatherConcat(torch.autograd.Function):
    @staticmethod
    def forward(ctx, edge, send, recv, si, ri, reuse_static_indices):
        _GATHER_STATS['forward_calls'] += 1
        _validate_features(edge, send, recv, si, ri)
        b, e, ce = edge.shape
        cs, cr = send.shape[-1], recv.shape[-1]
        out = torch.empty((b, e, ce + cs + cr), dtype=edge.dtype, device=edge.device)
        indices = (si, ri)
        ctx.shapes = [tuple(x.shape) for x in (edge, send, recv)]
        ctx.dtype = edge.dtype
        if out.numel():
            ns, nr = send.shape[1], recv.shape[1]
            snapshot_key = None
            verified = False
            if _OPT_STATIC_GATHER and reuse_static_indices and not torch.is_inference_mode_enabled():
                nbytes = e * (si.element_size() + ri.element_size())
                if nbytes <= _STATIC_GATHER_LIMIT_BYTES:
                    roots, snapshot_key = _static_gather_identity(si, ri, ns, nr)
                if snapshot_key is not None:
                    snapshot = _STATIC_GATHER_SNAPSHOTS.pop(snapshot_key, None)
                    if (snapshot is not None
                            and all(ref() is root for ref, root in zip(snapshot.roots, roots))
                            and snapshot.versions == tuple(index._version for index in snapshot.indices)):
                        indices = snapshot.indices
                        _STATIC_GATHER_SNAPSHOTS[snapshot_key] = snapshot
                        verified = True
                        _GATHER_STATS['static_hits'] += 1
                    else:
                        indices = _capture_gather_indices(si, ri)

            fc = triton.cdiv(max(ce, cs, cr), 256)
            blocks = b * e * fc
            grid = min(blocks, 4096)
            # On a verified hit the flags argument is dead in the compiled kernel.
            flags = indices[0] if verified else torch.empty(grid, dtype=torch.int32, device=edge.device)
            _gather_concat_rows_kernel[(grid,)](edge, send, recv, *indices, out, flags,
                b, e, ns, nr, ce, cs, cr, *edge.stride(), *send.stride(), *recv.stride(),
                indices[0].stride(0), indices[1].stride(0), blocks, grid, fc, 256, not verified)
            if not verified:
                _GATHER_STATS['bounds_checks'] += 1
                _check_flags(flags)
                if snapshot_key is not None:
                    if _static_gather_identity(si, ri, ns, nr)[1] != snapshot_key:
                        raise RuntimeError('gather indices changed during snapshot validation')
                    _remember_gather_snapshot(snapshot_key, roots, indices, nbytes)
                    _GATHER_STATS['static_validations'] += 1

        # Retain the original saved-tensor mutation checks and use the exact
        # private tensor values from forward when a snapshot supplied them.
        if indices[0] is si:
            ctx.save_for_backward(si, ri)
        else:
            ctx.save_for_backward(si, ri, *indices)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, gradient):
        si, ri = ctx.saved_tensors[-2:]
        edge_shape, send_shape, recv_shape = ctx.shapes
        b, e, ce = edge_shape
        ns, cs = send_shape[1:]
        nr, cr = recv_shape[1:]
        ge = gradient.narrow(-1, 0, ce)
        gs = torch.empty(send_shape, dtype=torch.float32, device=gradient.device)
        gr = torch.empty(recv_shape, dtype=torch.float32, device=gradient.device)
        count = max(gs.numel(), gr.numel())
        if count:
            grid_zero = min(triton.cdiv(count, 1024), 4096)
            _zero_pair[(grid_zero,)](gs, gr, gs.numel(), gr.numel(), grid_zero, 1024)
        if e and b:
            if (b == 1 and gradient.dtype == torch.float32 and gradient.stride(2) == 1
                    and 2 <= cs <= 4096 and 2 <= cr <= 4096):
                _GATHER_STATS['row_backward_calls'] += 1
                rows_per_program = triton.cdiv(e, 65534)
                launch = (triton.cdiv(e, rows_per_program) + 1,)
                for index, target, features, offset, n in [(si, gs, cs, ce, ns), (ri, gr, cr, ce + cs, nr)]:
                    values = gradient.narrow(-1, offset, features)
                    _node_gradient_rows[launch](target, index, values, e, index.stride(0),
                        OUTPUT_ROWS=n, FEATURES=features, OUTPUT_ROW_STRIDE=features,
                        VALUE_ROW_STRIDE=gradient.stride(1),
                        BLOCK_COLS=triton.next_power_of_2(features), ROWS_PER_PROGRAM=rows_per_program)
            else:
                _GATHER_STATS['generic_backward_calls'] += 1
                fc = triton.cdiv(max(ce, cs, cr), 256)
                blocks = b * e * fc
                grid = min(blocks, 4096)
                _gather_concat_rows_backward[(grid + 1,)](gradient, si, ri, gs, gr,
                    b, e, ns, nr, ce, cs, cr, *gradient.stride(), si.stride(0), ri.stride(0),
                    blocks, grid, fc, 256)
        if ctx.dtype != torch.float32:
            gs, gr = _copy(gs, ctx.dtype), _copy(gr, ctx.dtype)
        return ge, gs, gr, None, None, None


def gather_concat(edge, sender_nodes, receiver_nodes, sender_indices, receiver_indices,
                  *, reuse_static_indices=False):
    """Concatenate edge and two advanced-index gathers, including negative indices.

    Supports first-order differentiation, repeated/strided indices and positive
    strided feature views. The result owns fresh contiguous storage.

    Static reuse is opt-in for model-owned topology. Its lifetime must obey
    normal PyTorch versioning and stream synchronization for index mutations.
    """
    return _GatherConcat.apply(edge, sender_nodes, receiver_nodes, sender_indices, receiver_indices,
                               reuse_static_indices)




@libentry()
@triton.jit
def _run_heads(Index, Prefix, Counts, Bad, E: tl.constexpr, N: tl.constexpr,
               IS: tl.constexpr, ROW_LIMIT: tl.constexpr,
               NB: tl.constexpr, GRID: tl.constexpr, BLOCK: tl.constexpr):
    for block in range(tle.program_id(0), NB, GRID):
        row = block.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        valid = row < E
        if IS == 0:
            key = tl.load(Index).to(tl.int64)
            invalid = valid & ((key < 0) | (key >= N))
            head = valid & ((row % ROW_LIMIT) == 0)
        else:
            key = tl.load(Index + row * IS, valid, other=0).to(tl.int64)
            previous = tl.load(Index + tl.maximum(row - 1, 0) * IS,
                               valid & (row > 0), other=-1).to(tl.int64)
            invalid = valid & ((key < 0) | (key >= N))
            head = valid & (((row % ROW_LIMIT) == 0) | (key != previous))
        prefix = tl.cumsum(head.to(tl.int32), 0)
        tl.store(Prefix + row, prefix, valid)
        tl.store(Counts + block, tl.sum(head.to(tl.int32), 0))
        tl.store(Bad + block, tl.max(invalid.to(tl.int32), 0))


@libentry()
@triton.jit
def _scan_int_blocks(X, Out, Sums, N: tl.constexpr, NB: tl.constexpr,
                      GRID: tl.constexpr, BLOCK: tl.constexpr):
    for block in range(tle.program_id(0), NB, GRID):
        offset = block.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        x = tl.load(X + offset, offset < N, other=0)
        tl.store(Out + offset, tl.cumsum(x, 0), offset < N)
        tl.store(Sums + block, tl.sum(x, 0))


@libentry()
@triton.jit
def _add_scan_offsets(Out, BlockPrefix, N: tl.constexpr, NB: tl.constexpr,
                       GRID: tl.constexpr, BLOCK: tl.constexpr):
    for block in range(tle.program_id(0), NB, GRID):
        offset = block.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        base = tl.load(BlockPrefix + tl.maximum(block - 1, 0), block > 0, other=0)
        x = tl.load(Out + offset, offset < N, other=0)
        tl.store(Out + offset, x + base, offset < N)


@libentry()
@triton.jit
def _max_int_blocks(X, Out, N: tl.constexpr, NB: tl.constexpr,
                     GRID: tl.constexpr, BLOCK: tl.constexpr):
    for block in range(tle.program_id(0), NB, GRID):
        offset = block.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        x = tl.load(X + offset, offset < N, other=0)
        tl.store(Out + block, tl.max(x, 0))


@libentry()
@triton.jit
def _run_metadata(CountsPrefix, Bad, Meta, NB: tl.constexpr):
    count = tl.load(CountsPrefix + NB - 1)
    invalid = tl.load(Bad)
    tl.store(Meta, count)
    tl.store(Meta + 1, invalid)


@libentry()
@triton.jit
def _write_run_starts(Index, Prefix, BlockPrefix, Starts,
                      E: tl.constexpr, IS: tl.constexpr, ROW_LIMIT: tl.constexpr,
                      NRUNS: tl.constexpr, NB: tl.constexpr,
                      GRID: tl.constexpr, BLOCK: tl.constexpr):
    pid = tle.program_id(0)
    for block in range(pid, NB, GRID):
        row = block.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        valid = row < E
        if IS == 0:
            head = valid & ((row % ROW_LIMIT) == 0)
        else:
            key = tl.load(Index + row * IS, valid, other=0)
            previous = tl.load(Index + tl.maximum(row - 1, 0) * IS,
                               valid & (row > 0), other=-1)
            head = valid & (((row % ROW_LIMIT) == 0) | (key != previous))
        base = tl.load(BlockPrefix + tl.maximum(block - 1, 0), block > 0, other=0)
        local = tl.load(Prefix + row, valid, other=0)
        run = (base + local - 1).to(tl.int64)
        tl.store(Starts + run, row, head & (run >= 0) & (run < NRUNS))
    if pid == 0:
        tl.store(Starts + NRUNS, E)


@libentry()
@triton.jit
def _prepared_run_scatter(Out, Index, Src, Starts, alpha,
    B: tl.constexpr, N: tl.constexpr, E: tl.constexpr, C: tl.constexpr,
    NRUNS: tl.constexpr, SB: tl.constexpr, SE: tl.constexpr, SC: tl.constexpr,
    IS: tl.constexpr, FC: tl.constexpr, NB: tl.constexpr,
    GRID: tl.constexpr, BC: tl.constexpr):
    group = tle.program_id(0)
    if group > 0:
        for task in range(group - 1, NB, GRID):
            run = (task // FC) % NRUNS
            batch = (task // (FC * NRUNS)).to(tl.int64)
            col = ((task % FC) * BC + tl.arange(0, BC)).to(tl.int64)
            first = tl.load(Starts + run)
            last = tl.load(Starts + run + 1)
            key = tl.load(Index + first * IS).to(tl.int64)
            total = tl.full((BC,), 0., tl.float32)
            for row in range(first, last):
                value = tl.load(Src + batch * SB + row * SE + col * SC,
                                col < C, other=0.).to(tl.float32)
                total += value * alpha
            # Every prepared run is nonempty and bounds-validated. The atomic
            # mask depends only on feature width, never an index-derived flag.
            tl.atomic_add(Out + (batch * N + key) * C + col, total,
                          col < C, sem='relaxed')


@libentry()
@triton.jit
def _prepared_src_gradient(Grad, Index, Out, alpha,
    B: tl.constexpr, N: tl.constexpr, E: tl.constexpr, C: tl.constexpr,
    GB: tl.constexpr, GN: tl.constexpr, GC: tl.constexpr, IS: tl.constexpr,
    FC: tl.constexpr, NB: tl.constexpr, GRID: tl.constexpr, BC: tl.constexpr):
    for task in range(tle.program_id(0), NB, GRID):
        flat_row = (task // FC).to(tl.int64)
        row = flat_row % E
        batch = flat_row // E
        col = ((task % FC) * BC + tl.arange(0, BC)).to(tl.int64)
        key = tl.load(Index + row * IS).to(tl.int64)
        value = tl.load(Grad + batch * GB + key * GN + col * GC, col < C, other=0.)
        tl.store(Out + flat_row * C + col, value * alpha, col < C)


_PLAN_STATS = dict(calls=0, hits=0, builds=0)
_GATHER_STATS = dict(forward_calls=0, row_backward_calls=0, generic_backward_calls=0,
                     bounds_checks=0, static_validations=0, static_hits=0)
_RUN_PLANS = collections.OrderedDict()
_RUN_PLAN_BYTES = 64 * 1024 * 1024
_RUN_PLAN_COUNT = 64


def _index_identity(index, upper, limit):
    root = index
    while root._base is not None:
        root = root._base
    try:
        versions = (root._version, index._version)
    except RuntimeError:
        return root, None
    storage = root.untyped_storage()
    return root, (id(root), *versions, storage.data_ptr(), storage.nbytes(),
                  str(index.device), index.dtype, index.storage_offset(),
                  index.shape[0], index.stride(0), upper, limit)


def _static_gather_identity(si, ri, ns, nr):
    if any(index.layout != torch.strided or index.is_neg() or index.is_conj()
           for index in (si, ri)):
        return (), None
    sender_root, sender_key = _index_identity(si, ns, None)
    receiver_root, receiver_key = _index_identity(ri, nr, None)
    if sender_key is None or receiver_key is None:
        return (), None
    return (sender_root, receiver_root), (sender_key, receiver_key)


def _capture_gather_indices(si, ri):
    senders = torch.empty(si.shape, dtype=si.dtype, device=si.device)
    receivers = torch.empty(ri.shape, dtype=ri.dtype, device=ri.device)
    block = 1024
    grid = min(triton.cdiv(si.numel(), block), 4096)
    _copy_gather_indices[(grid,)](si, ri, senders, receivers, si.numel(),
                                  si.stride(0), ri.stride(0), block)
    return senders, receivers


def _remember_gather_snapshot(key, roots, indices, nbytes):
    snapshots = _STATIC_GATHER_SNAPSHOTS
    for old_key, entry in tuple(snapshots.items()):
        if any(ref() is None for ref in entry.roots):
            snapshots.pop(old_key, None)
    snapshots[key] = _GatherSnapshot(tuple(weakref.ref(root) for root in roots),
                                     indices, tuple(index._version for index in indices), nbytes)
    byte_total = sum(entry.nbytes for entry in snapshots.values())
    while len(snapshots) > _STATIC_GATHER_LIMIT_ENTRIES or byte_total > _STATIC_GATHER_LIMIT_BYTES:
        _, oldest = snapshots.popitem(last=False)
        byte_total -= oldest.nbytes


def _scan_counts(value):
    n = value.numel()
    blocks = triton.cdiv(n, 1024)
    grid = min(blocks, 4096)
    out = torch.empty_like(value)
    sums = torch.empty(blocks, dtype=torch.int32, device=value.device)
    _scan_int_blocks[(grid,)](value, out, sums, n, blocks, grid, 1024)
    if blocks > 1:
        prefix = _scan_counts(sums)
        _add_scan_offsets[(grid,)](out, prefix, n, blocks, grid, 1024)
    return out


class _RunPlan:
    pass


def _prepare_runs(index, upper, limit):
    _PLAN_STATS['calls'] += 1
    root, key = _index_identity(index, upper, limit)
    if key is not None and key in _RUN_PLANS:
        plan = _RUN_PLANS.pop(key)
        if plan.root() is root and plan.starts._version == plan.starts_version:
            _RUN_PLANS[key] = plan
            _PLAN_STATS['hits'] += 1
            return plan
    e = index.numel()
    if not 0 < e < 2 ** 31:
        raise ValueError('prepared runs require a nonempty index with fewer than2^31 entries')
    blocks = triton.cdiv(e, 1024)
    grid = min(blocks, 4096)
    local = torch.empty(e, dtype=torch.int32, device=index.device)
    counts = torch.empty(blocks, dtype=torch.int32, device=index.device)
    bad = torch.empty_like(counts)
    _run_heads[(grid,)](index, local, counts, bad, e, upper, index.stride(0), limit,
                        blocks, grid, 1024)
    prefix = _scan_counts(counts)
    while bad.numel() > 1:
        n = bad.numel(); groups = triton.cdiv(n, 1024); g = min(groups, 4096)
        reduced = torch.empty(groups, dtype=torch.int32, device=index.device)
        _max_int_blocks[(g,)](bad, reduced, n, groups, g, 1024)
        bad = reduced
    metadata = torch.empty(2, dtype=torch.int32, device=index.device)
    _run_metadata[(1,)](prefix, bad, metadata, blocks)
    count, invalid = metadata.cpu().tolist()
    if invalid:
        raise IndexError('scatter index out of range')
    if not 1 <= count <= e:
        raise RuntimeError('invalid prepared run count')
    if _index_identity(index, upper, limit)[1] != key:
        raise RuntimeError('index changed during preparation')
    starts = torch.empty(count + 1, dtype=torch.int64, device=index.device)
    _write_run_starts[(grid,)](index, local, prefix, starts, e, index.stride(0), limit,
                              count, blocks, grid, 1024)
    plan = _RunPlan()
    plan.root = weakref.ref(root)
    plan.key, plan.starts, plan.count, plan.limit = key, starts, count, limit
    plan.starts_version = starts._version
    if key is not None:
        _RUN_PLANS[key] = plan
        while len(_RUN_PLANS) > _RUN_PLAN_COUNT or sum(x.starts.numel() * 8 for x in _RUN_PLANS.values()) > _RUN_PLAN_BYTES:
            _RUN_PLANS.popitem(last=False)
    _PLAN_STATS['builds'] += 1
    return plan


class _PreparedIndexAdd(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inp, index, src, alpha, inplace, plan):
        if plan is not None and _index_identity(index, inp.shape[1], plan.limit)[1] != plan.key:
            raise RuntimeError('index changed after preparation')
        if inplace and inp.untyped_storage().data_ptr() == src.untyped_storage().data_ptr():
            src = _copy(src)
        out = inp if inplace else _copy(inp)
        ctx.save_for_backward(index)
        ctx.src_shape, ctx.alpha = tuple(src.shape), alpha
        if inplace:
            ctx.mark_dirty(inp)
        if src.numel():
            fc = triton.cdiv(src.shape[-1], 512)
            blocks = inp.shape[0] * plan.count * fc
            grid = min(blocks, 4096)
            _prepared_run_scatter[(grid + 1,)](out, index, src, plan.starts, alpha,
                inp.shape[0], inp.shape[1], src.shape[1], inp.shape[2], plan.count,
                *src.stride(), index.stride(0),
                fc, blocks, grid, 512)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, gradient):
        (index,) = ctx.saved_tensors
        b, e, c = ctx.src_shape
        result = torch.empty(ctx.src_shape, dtype=gradient.dtype, device=gradient.device)
        if result.numel():
            fc = triton.cdiv(c, 512); blocks = b * e * fc; grid = min(blocks, 4096)
            _prepared_src_gradient[(grid,)](gradient, index, result, ctx.alpha,
                b, gradient.shape[1], e, c, *gradient.stride(), index.stride(0),
                fc, blocks, grid, 512)
        return gradient, None, result, None, None, None


def local_index_add(inp, index, src, alpha=1., *, inplace=False, block_rows=8):
    """FP32 dim1 index_add with version-checked prepared adjacent runs.

    Only integer index metadata is cached; source values and outputs are never
    cached. Preparation is lazy and belongs to first-call cost. Untracked
    inference indices are not cached. Concurrent external index writes require
    the same synchronization/version discipline as ordinary autograd tensors.
    """
    if inp.ndim != 3 or src.ndim != 3 or inp.shape[0] != src.shape[0] or inp.shape[2] != src.shape[2]:
        raise ValueError('matching batched feature dimensions are required')
    if inp.dtype != torch.float32 or src.dtype != inp.dtype:
        raise TypeError('the initial prepared scatter supports float32')
    if inp.device.type != 'npu' or src.device != inp.device or index.device != inp.device:
        raise ValueError('scatter arguments must share one NPU device')
    if index.ndim != 1 or index.numel() != src.shape[1] or index.dtype not in (torch.int32, torch.int64):
        raise ValueError('one int32/int64 index per source row is required')
    if block_rows not in (4, 8, 16):
        raise ValueError('block_rows must be4,8or16')
    if inplace and not inp.is_contiguous():
        raise ValueError('the initial in-place destination must be contiguous')
    if any(x.layout != torch.strided or x.is_conj() or x.is_neg() for x in (inp, src)):
        raise ValueError('ordinary strided features are required')
    if inplace and inp.numel() and index.numel() and inp.untyped_storage().data_ptr() == index.untyped_storage().data_ptr():
        raise RuntimeError('destination must not alias index storage')
    if inplace and torch.is_grad_enabled() and inp.requires_grad:
        if inp.is_leaf or (inp._base is not None and inp._base.is_leaf and inp._base.requires_grad):
            raise RuntimeError('a leaf Variable that requires grad cannot be modified in-place')
    plan = _prepare_runs(index, inp.shape[1], block_rows) if index.numel() else None
    return _PreparedIndexAdd.apply(inp, index, src, alpha, inplace, plan)
