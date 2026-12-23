# Copyright 2025 Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Per-edge block-diagonal rotations of MIRAP-X.

The Wigner matrices of an edge are block-diagonal over the degrees l (blocks
(2l+1)x(2l+1)). The SO(2) maps read only the orders |m| <= m_max of the
rotated features, so only those rows of each block are kept: block l has
2 min(l, m_max) + 1 rows (m = -min(l, m_max) .. min(l, m_max)) and 2l+1
columns. The kept blocks are stored packed, (E, S), and applied to features
(E, rows, K) by two operations that are closed under differentiation, so
forces and the force-loss gradient (second derivatives) need nothing else:

    rotate(D, x, False)   y_r = sum_j D_rj x_j    lab (L+1)^2 rows -> kept rows
    rotate(D, y, True)    x_j = sum_r D_rj y_r    kept rows -> lab rows
    pair_sum(a, b)        dD_rj = sum_c a_rc b_jc  (a: kept rows, b: lab rows)

With m_max = l_max every row is kept (square blocks). The kept rows of block
l follow each other in the order of m, block after block. A batched cuBLAS
matmul of such small matrices runs at a few percent of the GPU's FP32 rate;
the Triton kernels here touch only the non-zero blocks and are limited by
memory bandwidth. Without Triton (or on the CPU) the same maths runs as dense
batched matmuls.
"""

from typing import List

import torch

from .common.runtime import triton_launches

try:
    import triton
    import triton.language as tl
    from torch.library import triton_op, wrap_triton
    _HAS_TRITON = True
except ImportError:                                   # pragma: no cover
    _HAS_TRITON = False


def kept_orders(l: int, m_max: int) -> int:
    """min(l, m_max): the kept orders of block l are -that .. that."""
    return min(l, m_max)


def kept_rows(l_max: int, m_max: int) -> int:
    """Rows of the rotated features: sum_l 2 min(l, m_max) + 1."""
    return sum(2 * kept_orders(l, m_max) + 1 for l in range(l_max + 1))


def packed_size(l_max: int, m_max: int = None) -> int:
    m = l_max if m_max is None else m_max
    return sum((2 * kept_orders(l, m) + 1) * (2 * l + 1) for l in range(l_max + 1))


def pack(blocks: List[torch.Tensor], m_max: int = None) -> torch.Tensor:
    """(E, S) from the list of blocks D^l (E, 2l+1, 2l+1): the rows of the
    orders |m| <= m_max of each block (default all)."""
    l_max = len(blocks) - 1
    m = l_max if m_max is None else m_max
    kept = [b[:, l - kept_orders(l, m):l + kept_orders(l, m) + 1] for l, b in enumerate(blocks)]
    return torch.cat([b.flatten(1) for b in kept], dim=1)       # (flatten: E may be 0)


def _dense(dp: torch.Tensor, l_max: int, m_max: int) -> torch.Tensor:
    """(E, R, (l_max+1)^2) matrix of the packed kept rows ``dp`` (padded blocks:
    a compiled assignment to slices refuses a data-dependent E of 0)."""
    n = (l_max + 1) ** 2
    rows, o = [], 0
    for l in range(l_max + 1):
        k, kr = 2 * l + 1, 2 * kept_orders(l, m_max) + 1
        rows.append(torch.nn.functional.pad(dp[:, o:o + kr * k].reshape(-1, kr, k), (l * l, n - l * l - k)))
        o += kr * k
    return torch.cat(rows, dim=1)


def _rotate_ref(dp, x, trans: bool, l_max: int, m_max: int):
    d = _dense(dp, l_max, m_max)
    return torch.bmm(d.transpose(1, 2) if trans else d, x)


def _pair_sum_ref(a, b, l_max: int, m_max: int):
    full = torch.bmm(a, b.transpose(1, 2))
    out, r = [], 0
    for l in range(l_max + 1):
        kr = 2 * kept_orders(l, m_max) + 1
        out.append(full[:, r:r + kr, l * l:(l + 1) ** 2].flatten(1))
        r += kr
    return torch.cat(out, dim=1)


if _HAS_TRITON:
    @triton.jit
    def _rotate_kernel(d_ptr, x_ptr, o_ptr, P, K, L: tl.constexpr, M: tl.constexpr,
                       S: tl.constexpr, NX: tl.constexpr, NY: tl.constexpr, TRANS: tl.constexpr,
                       BP: tl.constexpr, BK: tl.constexpr):
        # NX, NY: rows of the input and of the output; od: block l in the
        # packed D; rc: the first kept row of block l; r: kept rows so far
        offs_p = (tl.program_id(0) * BP + tl.arange(0, BP)).to(tl.int64)
        offs_k = tl.program_id(1) * BK + tl.arange(0, BK)
        mp = offs_p < P
        mk = offs_k < K
        mask = mp[:, None] & mk[None, :]
        od = 0
        rc = 0
        for l in tl.static_range(L + 1):
            if TRANS:                            # lab row i <- kept rows r
                for i in tl.static_range(2 * l + 1):
                    acc = tl.zeros((BP, BK), dtype=o_ptr.dtype.element_ty)
                    r = 0
                    for j in tl.static_range(2 * l + 1):
                        if j >= l - M:
                            if j <= l + M:
                                d = tl.load(d_ptr + offs_p * S + (od + r * (2 * l + 1) + i),
                                            mask=mp, other=0.0)
                                x = tl.load(x_ptr + (offs_p[:, None] * NX + (rc + r)) * K
                                            + offs_k[None, :], mask=mask, other=0.0)
                                acc += d[:, None] * x
                                r += 1
                    tl.store(o_ptr + (offs_p[:, None] * NY + (l * l + i)) * K + offs_k[None, :],
                             acc, mask=mask)
            else:                                # kept row r <- lab rows j
                r = 0
                for i in tl.static_range(2 * l + 1):
                    if i >= l - M:
                        if i <= l + M:
                            acc = tl.zeros((BP, BK), dtype=o_ptr.dtype.element_ty)
                            for j in tl.static_range(2 * l + 1):
                                d = tl.load(d_ptr + offs_p * S + (od + r * (2 * l + 1) + j),
                                            mask=mp, other=0.0)
                                x = tl.load(x_ptr + (offs_p[:, None] * NX + (l * l + j)) * K
                                            + offs_k[None, :], mask=mask, other=0.0)
                                acc += d[:, None] * x
                            tl.store(o_ptr + (offs_p[:, None] * NY + (rc + r)) * K
                                     + offs_k[None, :], acc, mask=mask)
                            r += 1
            od += r * (2 * l + 1)
            rc += r

    @triton.jit
    def _pair_sum_kernel(a_ptr, b_ptr, o_ptr, P, K, L: tl.constexpr, M: tl.constexpr,
                         S: tl.constexpr, NA: tl.constexpr, NB: tl.constexpr, BP: tl.constexpr,
                         BK: tl.constexpr):
        offs_p = (tl.program_id(0) * BP + tl.arange(0, BP)).to(tl.int64)
        mp = offs_p < P
        od = 0
        rc = 0
        for l in tl.static_range(L + 1):
            r = 0
            for i in tl.static_range(2 * l + 1):
                if i >= l - M:
                    if i <= l + M:
                        for j in tl.static_range(2 * l + 1):
                            acc = tl.zeros((BP,), dtype=o_ptr.dtype.element_ty)
                            for k0 in range(0, K, BK):
                                offs_k = k0 + tl.arange(0, BK)
                                mask = mp[:, None] & (offs_k < K)[None, :]
                                a = tl.load(a_ptr + (offs_p[:, None] * NA + (rc + r)) * K
                                            + offs_k[None, :], mask=mask, other=0.0)
                                b = tl.load(b_ptr + (offs_p[:, None] * NB + (l * l + j)) * K
                                            + offs_k[None, :], mask=mask, other=0.0)
                                acc += tl.sum(a * b, axis=1)
                            tl.store(o_ptr + offs_p * S + (od + r * (2 * l + 1) + j), acc, mask=mp)
                        r += 1
            od += r * (2 * l + 1)
            rc += r


def _use_triton(x: torch.Tensor) -> bool:
    return _HAS_TRITON and triton_launches(x)


def _rows_out(trans: bool, l_max: int, m_max: int) -> int:
    return (l_max + 1) ** 2 if trans else kept_rows(l_max, m_max)


# Both are triton_ops: their bodies, Triton launches included, are traced by
# torch.compile and AOTInductor, so the kernels are compiled into a graph or an
# exported package (mirap/export_pt2.py) instead of being called back in Python.
# On the CPU (or without Triton) the same maths runs as dense batched matmuls.
def _rotate_impl(dp: torch.Tensor, x: torch.Tensor, trans: bool, l_max: int,
                 m_max: int) -> torch.Tensor:
    if not _use_triton(x):
        return _rotate_ref(dp, x, trans, l_max, m_max)
    dp, x = dp.contiguous(), x.contiguous()
    P, NX, K = x.shape
    NY = _rows_out(trans, l_max, m_max)
    out = torch.empty(P, NY, K, dtype=x.dtype, device=x.device)
    BP, BK = 8, min(128, triton.next_power_of_2(K))
    grid = (triton.cdiv(P, BP), triton.cdiv(K, BK))
    wrap_triton(_rotate_kernel)[grid](dp, x, out, P, K, l_max, m_max, dp.shape[1], NX, NY, trans, BP, BK,
                                      num_warps=4)
    return out


def _pair_sum_impl(a: torch.Tensor, b: torch.Tensor, l_max: int, m_max: int) -> torch.Tensor:
    if not _use_triton(a):
        return _pair_sum_ref(a, b, l_max, m_max)
    a, b = a.contiguous(), b.contiguous()
    P, NA, K = a.shape
    S = packed_size(l_max, m_max)
    out = torch.empty(P, S, dtype=a.dtype, device=a.device)
    BP, BK = 8, min(128, triton.next_power_of_2(K))
    wrap_triton(_pair_sum_kernel)[(triton.cdiv(P, BP),)](a, b, out, P, K, l_max, m_max, S, NA, b.shape[1],
                                                         BP, BK, num_warps=4)
    return out


if _HAS_TRITON:
    rotate = triton_op("mirap::rotate", _rotate_impl, mutates_args=())
    pair_sum = triton_op("mirap::pair_sum", _pair_sum_impl, mutates_args=())
else:                                                 # pragma: no cover
    rotate = torch.library.custom_op("mirap::rotate", _rotate_impl, mutates_args=())
    pair_sum = torch.library.custom_op("mirap::pair_sum", _pair_sum_impl, mutates_args=())

    @rotate.register_fake
    def _(dp, x, trans, l_max, m_max):
        return x.new_empty(x.shape[0], _rows_out(trans, l_max, m_max), x.shape[2])

    @pair_sum.register_fake
    def _(a, b, l_max, m_max):
        return a.new_empty(a.shape[0], packed_size(l_max, m_max))


def _rotate_setup(ctx, inputs, output):
    dp, x, trans, l_max, m_max = inputs
    ctx.save_for_backward(dp, x)
    ctx.trans, ctx.lm = trans, (l_max, m_max)


def _rotate_backward(ctx, g):
    dp, x = ctx.saved_tensors
    gx = rotate(dp, g, not ctx.trans, *ctx.lm)
    gd = pair_sum(x, g, *ctx.lm) if ctx.trans else pair_sum(g, x, *ctx.lm)
    return gd, gx, None, None, None


def _pair_sum_setup(ctx, inputs, output):
    a, b, l_max, m_max = inputs
    ctx.save_for_backward(a, b)
    ctx.lm = (l_max, m_max)


def _pair_sum_backward(ctx, g):
    a, b = ctx.saved_tensors
    return rotate(g, b, False, *ctx.lm), rotate(g, a, True, *ctx.lm), None, None


rotate.register_autograd(_rotate_backward, setup_context=_rotate_setup)
pair_sum.register_autograd(_pair_sum_backward, setup_context=_pair_sum_setup)

