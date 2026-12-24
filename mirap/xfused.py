# Copyright 2025 Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Fused edge operations of MIRAP-X (training, MD, export).

A message layer (mirap/xnet.py) gathers the features of both ends of every
edge, rotates them into the edge frame, scales them by the edge gains,
applies the SO(2) maps order by order, rotates the result back, weights it
and sums it over the edges of each atom. Unfused, every step writes an
edge-sized tensor (P edges x 25 rows x 64-128 channels for l_max 4). Two
fused operations keep only the inputs of the SO(2) maps and their outputs:

    gather_rotate(n, i, j, D, gains, tb) -> O    (P, R, 2C)
        O[e, q(l,m), s C + c] = gains[e, l, s C + c] * sum_k D_l[e, m, k] n[a_s(e), l^2 + k, c]
        (a_0 = j, the neighbour; a_1 = i, the centre)
    rotate_scatter(Y, D, w, i, tb, N)    -> A   (N, (L+1)^2, C)
        A[a, l^2 + k, c] = sum_{e: i(e) = a} w[e, c] * sum_m D_l[e, m, k] Y[e, q(l,m), c]

with D the packed kept rows of the edge's Wigner matrices (mirap/rotop.py)
and q(l, m) the *order layout* of the SO(2) maps: m = 0 for l = 0..L, then
for m = 1..M the rows (l, +m), l = m..L, followed by (l, -m), l = m..L. The
maps of order m then read a contiguous slice of O.

Both are twice differentiable (energies, forces and virials; the force-loss
gradients of training). D reaches the edge vectors only through rotations,
whose derivatives D^l J_a^l (a = x, y, z, J the generators) span a space of
3 dimensions per degree: only the projection of a gradient with respect to
D onto it matters. The operations take its orthonormal basis tb (P, 3, S,
mirap.so2.tangent_basis) and return every gradient with respect to D, of
first and second order, projected onto it: three reductions over the
channels per degree and edge instead of one per entry of D. An empty tb
(rows truncated, m_max < l_max) returns the full gradients. tb follows the
edge vectors in the model, and with ``hessian`` its own cotangent comes
back too: every derivative is exact, up to the second derivatives with
respect to the positions (training, which needs none of these, sets
hessian false).
Without Triton or on the CPU the same maths runs as plain torch operations
(also the reference of the tests).
"""

import contextlib
import os
from typing import List, Tuple

import torch

from .common.runtime import triton_launches
from .rotop import _pair_sum_ref, _rotate_ref, kept_orders, kept_rows, packed_size

try:
    import triton
    import triton.language as tl
    from torch.library import triton_op, wrap_triton
    _HAS_TRITON = True
except ImportError:                                   # pragma: no cover
    _HAS_TRITON = False

if _HAS_TRITON and torch.version.hip:                 # hardware float atomics also in eager launches
    from .hip_atomics import install as _hip_fast_atomics
    _hip_fast_atomics()


def order_rows(l_max: int, m_max: int) -> List[Tuple[int, int]]:
    """(l, m) of every row of the order layout."""
    rows = [(l, 0) for l in range(l_max + 1)]
    for m in range(1, m_max + 1):
        rows += [(l, m) for l in range(m, l_max + 1)] + [(l, -m) for l in range(m, l_max + 1)]
    return rows


def _perm(l_max: int, m_max: int) -> List[int]:
    """Order-layout row q -> row of the kept layout of mirap/rotop.py."""
    rc = [sum(2 * kept_orders(k, m_max) + 1 for k in range(l)) for l in range(l_max + 1)]
    return [rc[l] + kept_orders(l, m_max) + m for l, m in order_rows(l_max, m_max)]


# ---------------------------------------------------------------------------
# references (CPU, tests)

def _expand(gains, l_max: int, m_max: int):
    """(P, L+1, K) per degree -> (P, kept rows, K) (static slices: the
    references are traced with symbolic sizes for the export)."""
    P, K = gains.shape[0], gains.shape[2]
    return torch.cat([gains[:, l:l + 1].expand(P, 2 * kept_orders(l, m_max) + 1, K)
                      for l in range(l_max + 1)], dim=1)


def _per_degree(t, l_max: int, m_max: int):
    """(P, kept rows, K) -> (P, L+1, K): the sum over the rows of each degree."""
    out, r = [], 0
    for l in range(l_max + 1):
        k = 2 * kept_orders(l, m_max) + 1
        out.append(t[:, r:r + k].sum(1))
        r += k
    return torch.stack(out, dim=1)


def _gr_ref(n, pi, pj, dp, gains, l_max: int, m_max: int):
    x = torch.cat([n.index_select(0, pj), n.index_select(0, pi)], dim=-1)
    xr = _rotate_ref(dp, x, False, l_max, m_max) * _expand(gains, l_max, m_max)
    return xr.index_select(1, torch.tensor(_perm(l_max, m_max), device=n.device))


def _rs_ref(y, dp, w, pi, n_atoms: int, l_max: int, m_max: int):
    perm = torch.tensor(_perm(l_max, m_max), device=y.device)
    yk = torch.empty_like(y).index_copy(1, perm, y)                 # back to the kept layout
    msg = _rotate_ref(dp, yk, True, l_max, m_max) * w.unsqueeze(1)
    return msg.new_zeros(n_atoms, msg.shape[1], msg.shape[2]).index_add(0, pi, msg)


def _project(dd, tb, l_max: int):
    """d D (P, S) projected onto the tangent basis tb (P, 3, S) degree by
    degree (mirap.so2.tangent_basis); tb of one dimension, empty: unchanged
    (not by its number of elements: that of the pairs may be known only when
    a compiled graph runs)."""
    if tb.dim() == 1:
        return dd
    out, o = [], 0
    for l in range(l_max + 1):
        k = (2 * l + 1) ** 2
        t = tb[:, :, o:o + k]
        c = (dd[:, o:o + k].unsqueeze(1) * t).sum(2, keepdim=True)
        out.append((c * t).sum(1))
        o += k
    return torch.cat(out, dim=1)


def _project_fast(dd, tb, l_max: int):
    """:func:`_project` in one kernel on a GPU (the operations' cotangents)."""
    if tb.dim() == 1 or not _use_triton(dd):
        return _project(dd, tb, l_max)
    dd, tb = dd.contiguous(), tb.contiguous()
    P, S = tb.shape[0], tb.shape[2]
    out = torch.empty_like(dd)
    wrap_triton(_tb_project)[(triton.cdiv(P, 4),)](dd, tb, out, P, l_max, S, triton.next_power_of_2(S), 4,
                                                    num_warps=4)
    return out


# their backward (explicit: no autograd inside an operation's implementation)

def _gr_bwd_ref(go, n, pi, pj, dp, gains, tb, l_max: int, m_max: int):
    C = n.shape[2]
    perm = torch.tensor(_perm(l_max, m_max), device=n.device)
    gk = torch.empty_like(go).index_copy(1, perm, go)               # kept layout
    x = torch.cat([n.index_select(0, pj), n.index_select(0, pi)], dim=-1)
    xr = _rotate_ref(dp, x, False, l_max, m_max)
    dg = _per_degree(gk * xr, l_max, m_max)
    gs = gk * _expand(gains, l_max, m_max)
    dx = _rotate_ref(dp, gs, True, l_max, m_max)
    dn = torch.zeros_like(n).index_add(0, pj, dx[..., :C]).index_add(0, pi, dx[..., C:])
    return [dn, _project(_pair_sum_ref(gs, x, l_max, m_max), tb, l_max), dg]


def _rs_bwd_ref(ga, y, dp, w, pi, tb, l_max: int, m_max: int):
    perm = torch.tensor(_perm(l_max, m_max), device=y.device)
    yk = torch.empty_like(y).index_copy(1, perm, y)
    gm = ga.index_select(0, pi)
    dw = (gm * _rotate_ref(dp, yk, True, l_max, m_max)).sum(1)
    gmw = gm * w.unsqueeze(1)
    dy = _rotate_ref(dp, gmw, False, l_max, m_max).index_select(1, perm)
    return [dy, _project(_pair_sum_ref(yk, gmw, l_max, m_max), tb, l_max), dw]


# the backward of the backward operations (see _grb_backward / _rsb_backward)

def _gr_bwd2_ref(go, n, un, pi, pj, dp, udp, g, ug, tb, l_max: int, m_max: int):
    lm = (l_max, m_max)
    udp = _project(udp, tb, l_max)
    ggo = _gr_ref(un, pi, pj, dp, g, *lm) + _gr_ref(n, pi, pj, udp, g, *lm) + _gr_ref(n, pi, pj, dp, ug, *lm)
    _, ad, ag = _gr_bwd_ref(go, un, pi, pj, dp, g, tb, *lm)
    bn, _, bg = _gr_bwd_ref(go, n, pi, pj, udp, g, tb, *lm)
    cn, cd, _ = _gr_bwd_ref(go, n, pi, pj, dp, ug, tb, *lm)
    return [ggo, bn + cn, ad + cd, ag + bg]


def _rs_bwd2_ref(ga, y, vy, pi, dp, vdp, w, vw, tb, l_max: int, m_max: int):
    lm, N = (l_max, m_max), ga.shape[0]
    vdp = _project(vdp, tb, l_max)
    gga = _rs_ref(vy, dp, w, pi, N, *lm) + _rs_ref(y, vdp, w, pi, N, *lm) + _rs_ref(y, dp, vw, pi, N, *lm)
    _, ad, aw = _rs_bwd_ref(ga, vy, dp, w, pi, tb, *lm)
    by, _, bw = _rs_bwd_ref(ga, y, vdp, w, pi, tb, *lm)
    cy, cd, _ = _rs_bwd_ref(ga, y, dp, vw, pi, tb, *lm)
    return [gga, by + cy, ad + cd, aw + bw]


# ---------------------------------------------------------------------------
# Triton kernels

if _HAS_TRITON:
    # Loops over the 2l+1 rows of block l keep the orders |i - l| <= M by
    # static conditions; r counts the kept rows (their row in the packed D).

    @triton.jit
    def _atomic_add(ptr, val, mask):
        # relaxed: the sums need atomicity only (read after the kernel); the default acq_rel
        # orders every atomic with cache maintenance on AMD GPUs
        tl.atomic_add(ptr, val, mask=mask, sem="relaxed")

    @triton.jit
    def _q_rt(l: tl.constexpr, m, L: tl.constexpr):
        # _q for an order m known only at run time
        a = -m - 1
        b = m - 1
        neg = (L + 1) + 2 * a * (L + 1) - a * (-m) + (L + m + 1) + l + m
        pos = (L + 1) + 2 * b * (L + 1) - b * m + l - m
        return tl.where(m == 0, l, tl.where(m > 0, pos, neg))

    @triton.jit
    def _q(l: tl.constexpr, m: tl.constexpr, L: tl.constexpr):
        # row of (l, m) in the order layout
        if m == 0:
            return l
        elif m > 0:
            return (L + 1) + 2 * (m - 1) * (L + 1) - (m - 1) * m + l - m
        else:
            return (L + 1) + 2 * (-m - 1) * (L + 1) - (-m - 1) * (-m) + (L + m + 1) + l + m

    # Gradients with respect to D projected onto the tangent basis tb (mirap.so2.tangent_basis):
    # the products p_rj (channels) of d D_rj = sum_c p_rj go into three accumulators
    # t_a += tb_a,rj p_rj; after a degree the kernel writes u_a = sum_c t_a (P, L+1, 3) and
    # d D_rj = sum_a u_a tb_a,rj follows outside (_dd_result): three reductions over the
    # channels per degree instead of one per (r, j).
    @triton.jit
    def _tangent_acc(tb_ptr, offs_e, me, k, S: tl.constexpr, p, t0, t1, t2):
        tb = tb_ptr + offs_e * (3 * S) + k
        t0 += tl.load(tb, mask=me, other=0.0)[:, None] * p
        t1 += tl.load(tb + S, mask=me, other=0.0)[:, None] * p
        t2 += tl.load(tb + 2 * S, mask=me, other=0.0)[:, None] * p
        return t0, t1, t2

    @triton.jit
    def _tangent_out(u_ptr, offs_e, me, t0, t1, t2, l: tl.constexpr, L: tl.constexpr, ATOMIC: tl.constexpr):
        u = u_ptr + offs_e * (3 * (L + 1)) + 3 * l
        if ATOMIC:
            _atomic_add(u, tl.sum(t0, axis=1), mask=me)
            _atomic_add(u + 1, tl.sum(t1, axis=1), mask=me)
            _atomic_add(u + 2, tl.sum(t2, axis=1), mask=me)
        else:
            tl.store(u, tl.sum(t0, axis=1), mask=me)
            tl.store(u + 1, tl.sum(t1, axis=1), mask=me)
            tl.store(u + 2, tl.sum(t2, axis=1), mask=me)

    @triton.jit
    def _degree_of(k, L: tl.constexpr):
        # degree of entry k of the full packed D (block l starts at (4 l^3 - l) / 3)
        deg = tl.zeros_like(k)
        for l in tl.static_range(1, L + 1):
            deg += (k >= (4 * l * l * l - l) // 3).to(k.dtype)
        return deg

    @triton.jit
    def _tb_expand(u_ptr, tb_ptr, out_ptr, P, L: tl.constexpr, S: tl.constexpr, SP: tl.constexpr,
                   BP: tl.constexpr):
        # d D_k = sum_a u[deg(k), a] tb_a,k
        offs_e = (tl.program_id(0) * BP + tl.arange(0, BP)).to(tl.int64)
        k = tl.arange(0, SP)
        m = (offs_e < P)[:, None] & (k < S)[None, :]
        deg = _degree_of(k, L)
        ub = u_ptr + offs_e[:, None] * (3 * (L + 1)) + 3 * deg[None, :]
        tb = tb_ptr + offs_e[:, None] * (3 * S) + k[None, :]
        out = tl.load(ub, mask=m, other=0.0) * tl.load(tb, mask=m, other=0.0)
        out += tl.load(ub + 1, mask=m, other=0.0) * tl.load(tb + S, mask=m, other=0.0)
        out += tl.load(ub + 2, mask=m, other=0.0) * tl.load(tb + 2 * S, mask=m, other=0.0)
        tl.store(out_ptr + offs_e[:, None] * S + k[None, :], out, mask=m)

    @triton.jit
    def _tb_project(x_ptr, tb_ptr, out_ptr, P, L: tl.constexpr, S: tl.constexpr, SP: tl.constexpr,
                    BP: tl.constexpr):
        # x projected degree by degree: sum_a <x_l, tb_a,l> tb_a,l
        offs_e = (tl.program_id(0) * BP + tl.arange(0, BP)).to(tl.int64)
        k = tl.arange(0, SP)
        m = (offs_e < P)[:, None] & (k < S)[None, :]
        deg = _degree_of(k, L)[None, :]
        x = tl.load(x_ptr + offs_e[:, None] * S + k[None, :], mask=m, other=0.0)
        out = tl.zeros_like(x)
        for a in tl.static_range(3):
            t = tl.load(tb_ptr + offs_e[:, None] * (3 * S) + a * S + k[None, :], mask=m, other=0.0)
            xt = x * t
            c = tl.zeros_like(x)
            for l in tl.static_range(1, L + 1):
                c += tl.where(deg == l, tl.sum(tl.where(deg == l, xt, 0.0), axis=1)[:, None], 0.0)
            out += c * t
        tl.store(out_ptr + offs_e[:, None] * S + k[None, :], out, mask=m)

    # Every kernel loops over the kept rows r of degree l (order m = r - min(l, M), 2 min(l, M) + 1 of them;
    # min(l, M) is spelled l - (l - M) * (l > M): an expression stays a constexpr, a variable assigned in a
    # static loop does not) and over the columns j; the loop bodies are the helpers below. With DYN the
    # loops over the rows of the gathering kernels run at run time (tl.range, not unrolled): unrolled, the
    # compiler hoists the gathers of every row at once, which on AMD fills the 512 registers and spills
    # (gather_rotate_bwd2 spills hundreds of registers). The other loops stay unrolled (at run time they
    # are slower, also on AMD). Without DYN everything is unrolled, in the same order of the sums.

    @triton.jit
    def _gf_row(n_ptr, d_ptr, o_ptr, offs_e, offs_c, ch, me, mask, node, gn, r, q, od, C,
                l: tl.constexpr, S: tl.constexpr, R: tl.constexpr, NL: tl.constexpr):
        # _gr_fwd: output row q of one end
        acc = tl.zeros_like(gn)
        for j in tl.static_range(2 * l + 1):
            d = tl.load(d_ptr + offs_e * S + (od + r * (2 * l + 1) + j), mask=me, other=0.0)
            xv = tl.load(n_ptr + (node[:, None] * NL + (l * l + j)) * C + offs_c[None, :], mask=mask, other=0.0)
            acc += d[:, None] * xv
        tl.store(o_ptr + (offs_e[:, None] * R + q) * (2 * C) + ch[None, :], acc * gn, mask=mask)

    @triton.jit
    def _gr_fwd(n_ptr, pi_ptr, pj_ptr, d_ptr, g_ptr, o_ptr, P, C, NCB,
                L: tl.constexpr, M: tl.constexpr, S: tl.constexpr, R: tl.constexpr,
                NL: tl.constexpr, BP: tl.constexpr, BK: tl.constexpr, DYN: tl.constexpr):
        side = tl.program_id(1) // NCB
        offs_e = (tl.program_id(0) * BP + tl.arange(0, BP)).to(tl.int64)
        offs_c = (tl.program_id(1) % NCB) * BK + tl.arange(0, BK)
        me = offs_e < P
        mask = me[:, None] & (offs_c < C)[None, :]
        node = tl.where(side == 0, tl.load(pj_ptr + offs_e, mask=me, other=0),
                        tl.load(pi_ptr + offs_e, mask=me, other=0)).to(tl.int64)
        ch = side * C + offs_c
        od = 0
        for l in tl.static_range(L + 1):
            gn = tl.load(g_ptr + (offs_e[:, None] * (L + 1) + l) * (2 * C) + ch[None, :], mask=mask, other=0.0)
            if DYN:
                for rr in tl.range(0, 2 * (l - (l - M) * (l > M)) + 1, loop_unroll_factor=1):
                    _gf_row(n_ptr, d_ptr, o_ptr, offs_e, offs_c, ch, me, mask, node, gn, rr,
                            _q_rt(l, rr - (l - (l - M) * (l > M)), L), od, C, l, S, R, NL)
            else:
                for rr in tl.static_range(2 * (l - (l - M) * (l > M)) + 1):
                    _gf_row(n_ptr, d_ptr, o_ptr, offs_e, offs_c, ch, me, mask, node, gn, rr,
                            _q(l, rr - (l - (l - M) * (l > M)), L), od, C, l, S, R, NL)
            od += (2 * (l - (l - M) * (l > M)) + 1) * (2 * l + 1)

    @triton.jit
    def _g1_row(go_ptr, n_ptr, d_ptr, tb_ptr, gd_ptr, offs_e, offs_c, me, mask, nj, ni, g0, g1,
                dg0, dg1, t0, t1, t2, r, q, od, C, l: tl.constexpr, S: tl.constexpr, R: tl.constexpr,
                NL: tl.constexpr, ATOMIC_D: tl.constexpr, PROJ: tl.constexpr):
        # _gr_bwd, edge outputs: kept row r of degree l (row q of the order layout)
        ob = go_ptr + (offs_e[:, None] * R + q) * (2 * C) + offs_c[None, :]
        o0 = tl.load(ob, mask=mask, other=0.0)
        o1 = tl.load(ob + C, mask=mask, other=0.0)
        h0 = o0 * g0
        h1 = o1 * g1
        a0 = tl.zeros_like(g0)
        a1 = tl.zeros_like(g0)
        for j in tl.static_range(2 * l + 1):
            o = offs_e * S + (od + r * (2 * l + 1) + j)
            d = tl.load(d_ptr + o, mask=me, other=0.0)
            x0 = tl.load(n_ptr + (nj[:, None] * NL + (l * l + j)) * C + offs_c[None, :], mask=mask, other=0.0)
            x1 = tl.load(n_ptr + (ni[:, None] * NL + (l * l + j)) * C + offs_c[None, :], mask=mask, other=0.0)
            a0 += d[:, None] * x0
            a1 += d[:, None] * x1
            if PROJ:
                t0, t1, t2 = _tangent_acc(tb_ptr, offs_e, me, od + r * (2 * l + 1) + j, S, h0 * x0 + h1 * x1,
                                          t0, t1, t2)
            else:
                v = tl.sum(h0 * x0 + h1 * x1, axis=1)
                if ATOMIC_D:
                    _atomic_add(gd_ptr + o, v, mask=me)
                else:
                    tl.store(gd_ptr + o, v, mask=me)
        dg0 += o0 * a0
        dg1 += o1 * a1
        return dg0, dg1, t0, t1, t2

    @triton.jit
    def _g1_col(go_ptr, d_ptr, gn_ptr, offs_e, offs_c, me, mask, nj, ni, g0, g1, j, od, C,
                l: tl.constexpr, L: tl.constexpr, M: tl.constexpr, S: tl.constexpr,
                R: tl.constexpr, NL: tl.constexpr):
        # _gr_bwd, d n: lab row j of each end gets gains sum_r D_rj gO_r
        a0 = tl.zeros_like(g0)
        a1 = tl.zeros_like(g0)
        for rr in tl.static_range(2 * (l - (l - M) * (l > M)) + 1):
            ob = go_ptr + (offs_e[:, None] * R + _q(l, rr - (l - (l - M) * (l > M)), L)) * (2 * C) + offs_c[None, :]
            d = tl.load(d_ptr + offs_e * S + (od + rr * (2 * l + 1) + j), mask=me, other=0.0)
            a0 += d[:, None] * tl.load(ob, mask=mask, other=0.0)
            a1 += d[:, None] * tl.load(ob + C, mask=mask, other=0.0)
        _atomic_add(gn_ptr + (nj[:, None] * NL + (l * l + j)) * C + offs_c[None, :], a0 * g0, mask=mask)
        _atomic_add(gn_ptr + (ni[:, None] * NL + (l * l + j)) * C + offs_c[None, :], a1 * g1, mask=mask)

    @triton.jit
    def _gr_bwd(go_ptr, n_ptr, pi_ptr, pj_ptr, d_ptr, g_ptr, tb_ptr, gn_ptr, gg_ptr, gd_ptr, P, C,
                L: tl.constexpr, M: tl.constexpr, S: tl.constexpr, R: tl.constexpr,
                NL: tl.constexpr, BP: tl.constexpr, BK: tl.constexpr, ATOMIC_D: tl.constexpr,
                PROJ: tl.constexpr, PART: tl.constexpr, DYN: tl.constexpr):
        # both ends of the edges in one program: d n (atomics into the gathered
        # rows), d gains, and d D_rj = sum over the ends and the channels of
        # gains gO_r x_j (stored; atomics into the zeroed d D if the channels
        # span several programs). PART 1: d gains and d D only, 2: d n only
        # (two launches: smaller kernels, fewer registers), 0: all
        offs_e = (tl.program_id(0) * BP + tl.arange(0, BP)).to(tl.int64)
        offs_c = tl.program_id(1) * BK + tl.arange(0, BK)
        me = offs_e < P
        mask = me[:, None] & (offs_c < C)[None, :]
        nj = tl.load(pj_ptr + offs_e, mask=me, other=0).to(tl.int64)
        ni = tl.load(pi_ptr + offs_e, mask=me, other=0).to(tl.int64)
        od = 0
        for l in tl.static_range(L + 1):
            gb = g_ptr + (offs_e[:, None] * (L + 1) + l) * (2 * C) + offs_c[None, :]
            g0 = tl.load(gb, mask=mask, other=0.0)
            g1 = tl.load(gb + C, mask=mask, other=0.0)
            if PART != 2:
                dg0 = tl.zeros((BP, BK), dtype=g0.dtype)
                dg1 = tl.zeros((BP, BK), dtype=g0.dtype)
                t0 = tl.zeros((BP, BK), dtype=g0.dtype)
                t1 = tl.zeros((BP, BK), dtype=g0.dtype)
                t2 = tl.zeros((BP, BK), dtype=g0.dtype)
                if DYN:
                    for rr in tl.range(0, 2 * (l - (l - M) * (l > M)) + 1, loop_unroll_factor=1):
                        dg0, dg1, t0, t1, t2 = _g1_row(
                            go_ptr, n_ptr, d_ptr, tb_ptr, gd_ptr, offs_e, offs_c, me, mask, nj, ni, g0, g1, dg0, dg1,
                            t0, t1, t2, rr, _q_rt(l, rr - (l - (l - M) * (l > M)), L), od, C, l, S, R, NL, ATOMIC_D,
                            PROJ)
                else:
                    for rr in tl.static_range(2 * (l - (l - M) * (l > M)) + 1):
                        dg0, dg1, t0, t1, t2 = _g1_row(
                            go_ptr, n_ptr, d_ptr, tb_ptr, gd_ptr, offs_e, offs_c, me, mask, nj, ni, g0, g1, dg0, dg1,
                            t0, t1, t2, rr, _q(l, rr - (l - (l - M) * (l > M)), L), od, C, l, S, R, NL, ATOMIC_D, PROJ)
                if PROJ:
                    _tangent_out(gd_ptr, offs_e, me, t0, t1, t2, l, L, ATOMIC_D)
                tl.store(gg_ptr + (offs_e[:, None] * (L + 1) + l) * (2 * C) + offs_c[None, :], dg0, mask=mask)
                tl.store(gg_ptr + (offs_e[:, None] * (L + 1) + l) * (2 * C) + C + offs_c[None, :], dg1, mask=mask)
            if PART != 1:
                for j in tl.static_range(2 * l + 1):           # (unrolled: faster here, also on AMD)
                    _g1_col(go_ptr, d_ptr, gn_ptr, offs_e, offs_c, me, mask, nj, ni, g0, g1, j, od, C, l, L, M, S, R,
                            NL)
            od += (2 * (l - (l - M) * (l > M)) + 1) * (2 * l + 1)

    @triton.jit
    def _rf_col(y_ptr, d_ptr, a_ptr, offs_e, offs_c, me, mask, node, wv, j, od, C, l: tl.constexpr,
                L: tl.constexpr, M: tl.constexpr, S: tl.constexpr, R: tl.constexpr,
                NL: tl.constexpr):
        # _rs_fwd: lab row j <- kept rows r
        acc = tl.zeros_like(wv)
        for rr in tl.static_range(2 * (l - (l - M) * (l > M)) + 1):
            d = tl.load(d_ptr + offs_e * S + (od + rr * (2 * l + 1) + j), mask=me, other=0.0)
            yv = tl.load(y_ptr + (offs_e[:, None] * R + _q(l, rr - (l - (l - M) * (l > M)), L)) * C + offs_c[None, :],
                         mask=mask, other=0.0)
            acc += d[:, None] * yv
        _atomic_add(a_ptr + (node[:, None] * NL + (l * l + j)) * C + offs_c[None, :], acc * wv, mask=mask)

    @triton.jit
    def _rs_fwd(y_ptr, d_ptr, w_ptr, pi_ptr, a_ptr, P, C,
                L: tl.constexpr, M: tl.constexpr, S: tl.constexpr, R: tl.constexpr,
                NL: tl.constexpr, BP: tl.constexpr, BK: tl.constexpr):
        offs_e = (tl.program_id(0) * BP + tl.arange(0, BP)).to(tl.int64)
        offs_c = tl.program_id(1) * BK + tl.arange(0, BK)
        me = offs_e < P
        mask = me[:, None] & (offs_c < C)[None, :]
        node = tl.load(pi_ptr + offs_e, mask=me, other=0).to(tl.int64)
        wv = tl.load(w_ptr + offs_e[:, None] * C + offs_c[None, :], mask=mask, other=0.0)
        od = 0
        for l in tl.static_range(L + 1):
            for j in tl.static_range(2 * l + 1):
                _rf_col(y_ptr, d_ptr, a_ptr, offs_e, offs_c, me, mask, node, wv, j, od, C, l, L, M, S, R, NL)
            od += (2 * (l - (l - M) * (l > M)) + 1) * (2 * l + 1)

    @triton.jit
    def _r1_row(ga_ptr, y_ptr, d_ptr, tb_ptr, gy_ptr, gd_ptr, offs_e, offs_c, me, mask, node, wv, gw, t0, t1, t2,
                r, q, od, C, l: tl.constexpr, S: tl.constexpr, R: tl.constexpr, NL: tl.constexpr,
                ATOMIC_D: tl.constexpr, PROJ: tl.constexpr):
        # _rs_bwd: kept row r of degree l (row q of the order layout)
        yv = tl.load(y_ptr + (offs_e[:, None] * R + q) * C + offs_c[None, :], mask=mask, other=0.0)
        wy = wv * yv
        acc = tl.zeros_like(wv)
        for j in tl.static_range(2 * l + 1):
            o = offs_e * S + (od + r * (2 * l + 1) + j)
            d = tl.load(d_ptr + o, mask=me, other=0.0)
            ga = tl.load(ga_ptr + (node[:, None] * NL + (l * l + j)) * C + offs_c[None, :], mask=mask, other=0.0)
            acc += d[:, None] * ga
            if PROJ:
                t0, t1, t2 = _tangent_acc(tb_ptr, offs_e, me, od + r * (2 * l + 1) + j, S, wy * ga, t0, t1, t2)
            else:
                v = tl.sum(wy * ga, axis=1)
                if ATOMIC_D:
                    _atomic_add(gd_ptr + o, v, mask=me)
                else:
                    tl.store(gd_ptr + o, v, mask=me)
        tl.store(gy_ptr + (offs_e[:, None] * R + q) * C + offs_c[None, :], acc * wv, mask=mask)
        gw += acc * yv
        return gw, t0, t1, t2

    @triton.jit
    def _rs_bwd(ga_ptr, y_ptr, d_ptr, w_ptr, pi_ptr, tb_ptr, gy_ptr, gw_ptr, gd_ptr, P, C,
                L: tl.constexpr, M: tl.constexpr, S: tl.constexpr, R: tl.constexpr,
                NL: tl.constexpr, BP: tl.constexpr, BK: tl.constexpr, ATOMIC_D: tl.constexpr,
                PROJ: tl.constexpr):
        # d Y and d w (each program owns its edges and channels) and d D_rj =
        # sum_c w Y_r ga_j (stored; atomics into the zeroed d D if the channels
        # span several programs)
        offs_e = (tl.program_id(0) * BP + tl.arange(0, BP)).to(tl.int64)
        offs_c = tl.program_id(1) * BK + tl.arange(0, BK)
        me = offs_e < P
        mask = me[:, None] & (offs_c < C)[None, :]
        node = tl.load(pi_ptr + offs_e, mask=me, other=0).to(tl.int64)
        wv = tl.load(w_ptr + offs_e[:, None] * C + offs_c[None, :], mask=mask, other=0.0)
        gw = tl.zeros((BP, BK), dtype=wv.dtype)
        od = 0
        for l in tl.static_range(L + 1):
            t0 = tl.zeros((BP, BK), dtype=wv.dtype)
            t1 = tl.zeros((BP, BK), dtype=wv.dtype)
            t2 = tl.zeros((BP, BK), dtype=wv.dtype)
            for rr in tl.static_range(2 * (l - (l - M) * (l > M)) + 1):
                gw, t0, t1, t2 = _r1_row(ga_ptr, y_ptr, d_ptr, tb_ptr, gy_ptr, gd_ptr, offs_e, offs_c, me, mask, node,
                                         wv, gw, t0, t1, t2, rr, _q(l, rr - (l - (l - M) * (l > M)), L), od, C, l, S, R,
                                         NL, ATOMIC_D, PROJ)
            if PROJ:
                _tangent_out(gd_ptr, offs_e, me, t0, t1, t2, l, L, ATOMIC_D)
            od += (2 * (l - (l - M) * (l > M)) + 1) * (2 * l + 1)
        tl.store(gw_ptr + offs_e[:, None] * C + offs_c[None, :], gw, mask=mask)


    # The backward of the backward operations in one pass each (training's force-loss
    # gradients), the sums of the formulas below _grb_backward / _rsb_backward: one read of
    # the inputs and cotangents, one reduction for d D, one pass of atomics for the scattered rows.
    @triton.jit
    def _g2_row(go_ptr, n_ptr, un_ptr, d_ptr, ud_ptr, tb_ptr, ggo_ptr, gd_ptr, offs_e, offs_c, me, mask, nj, ni,
                g0, g1, u0, u1, dg0, dg1, t0, t1, t2, r, q, od, C, l: tl.constexpr, S: tl.constexpr,
                R: tl.constexpr, NL: tl.constexpr, ATOMIC_D: tl.constexpr, PROJ: tl.constexpr):
        # _gr_bwd2, edge outputs: kept row r of degree l (row q of the order layout)
        ob = (offs_e[:, None] * R + q) * (2 * C) + offs_c[None, :]
        o0 = tl.load(go_ptr + ob, mask=mask, other=0.0)
        o1 = tl.load(go_ptr + ob + C, mask=mask, other=0.0)
        an0 = tl.zeros_like(g0)                             # D n
        an1 = tl.zeros_like(g0)
        s0 = tl.zeros_like(g0)                              # D u_n + u_D n
        s1 = tl.zeros_like(g0)
        for j in tl.static_range(2 * l + 1):
            o = offs_e * S + (od + r * (2 * l + 1) + j)
            d = tl.load(d_ptr + o, mask=me, other=0.0)[:, None]
            ud = tl.load(ud_ptr + o, mask=me, other=0.0)[:, None]
            xr0 = (nj[:, None] * NL + (l * l + j)) * C + offs_c[None, :]
            xr1 = (ni[:, None] * NL + (l * l + j)) * C + offs_c[None, :]
            x0 = tl.load(n_ptr + xr0, mask=mask, other=0.0)
            x1 = tl.load(n_ptr + xr1, mask=mask, other=0.0)
            y0 = tl.load(un_ptr + xr0, mask=mask, other=0.0)
            y1 = tl.load(un_ptr + xr1, mask=mask, other=0.0)
            an0 += d * x0
            an1 += d * x1
            s0 += d * y0 + ud * x0
            s1 += d * y1 + ud * x1
            p = o0 * (g0 * y0 + u0 * x0) + o1 * (g1 * y1 + u1 * x1)
            if PROJ:
                t0, t1, t2 = _tangent_acc(tb_ptr, offs_e, me, od + r * (2 * l + 1) + j, S, p, t0, t1, t2)
            else:
                v = tl.sum(p, axis=1)
                if ATOMIC_D:
                    _atomic_add(gd_ptr + o, v, mask=me)
                else:
                    tl.store(gd_ptr + o, v, mask=me)
        tl.store(ggo_ptr + ob, g0 * s0 + u0 * an0, mask=mask)
        tl.store(ggo_ptr + ob + C, g1 * s1 + u1 * an1, mask=mask)
        dg0 += o0 * s0
        dg1 += o1 * s1
        return dg0, dg1, t0, t1, t2

    @triton.jit
    def _g2_col(go_ptr, d_ptr, ud_ptr, gn_ptr, offs_e, offs_c, me, mask, nj, ni, g0, g1, u0, u1, j, od, C,
                l: tl.constexpr, L: tl.constexpr, M: tl.constexpr, S: tl.constexpr,
                R: tl.constexpr, NL: tl.constexpr):
        # _gr_bwd2, d n: lab row j of each end
        a0 = tl.zeros_like(g0)                              # sum_r u_D_rj go_r
        a1 = tl.zeros_like(g0)
        b0 = tl.zeros_like(g0)                              # sum_r D_rj go_r
        b1 = tl.zeros_like(g0)
        for rr in tl.static_range(2 * (l - (l - M) * (l > M)) + 1):
            ob = (offs_e[:, None] * R + _q(l, rr - (l - (l - M) * (l > M)), L)) * (2 * C) + offs_c[None, :]
            o = offs_e * S + (od + rr * (2 * l + 1) + j)
            d = tl.load(d_ptr + o, mask=me, other=0.0)[:, None]
            ud = tl.load(ud_ptr + o, mask=me, other=0.0)[:, None]
            o0 = tl.load(go_ptr + ob, mask=mask, other=0.0)
            o1 = tl.load(go_ptr + ob + C, mask=mask, other=0.0)
            a0 += ud * o0
            a1 += ud * o1
            b0 += d * o0
            b1 += d * o1
        _atomic_add(gn_ptr + (nj[:, None] * NL + (l * l + j)) * C + offs_c[None, :], g0 * a0 + u0 * b0, mask=mask)
        _atomic_add(gn_ptr + (ni[:, None] * NL + (l * l + j)) * C + offs_c[None, :], g1 * a1 + u1 * b1, mask=mask)

    @triton.jit
    def _gr_bwd2(go_ptr, n_ptr, un_ptr, pi_ptr, pj_ptr, d_ptr, ud_ptr, g_ptr, ug_ptr, tb_ptr,
                 ggo_ptr, gn_ptr, gd_ptr, gg_ptr, P, C,
                 L: tl.constexpr, M: tl.constexpr, S: tl.constexpr, R: tl.constexpr,
                 NL: tl.constexpr, BP: tl.constexpr, BK: tl.constexpr, ATOMIC_D: tl.constexpr,
                 PROJ: tl.constexpr, PART: tl.constexpr, DYN: tl.constexpr):
        # (dn, dD, dg) = gather_rotate_bwd(go, n, D, g) and cotangents (u_n, u_D, u_g):
        #   d go = g (D u_n + u_D n) + u_g D n;  d g = sum_r go (D u_n + u_D n)
        #   d D_rj = sum_ends,c go_r (g u_n_j + u_g n_j);  d n_j = sum_r (u_D_rj g + D_rj u_g) go_r
        # PART 1: d go, d g, d D; 2: d n (atomics); 0: all
        offs_e = (tl.program_id(0) * BP + tl.arange(0, BP)).to(tl.int64)
        offs_c = tl.program_id(1) * BK + tl.arange(0, BK)
        me = offs_e < P
        mask = me[:, None] & (offs_c < C)[None, :]
        nj = tl.load(pj_ptr + offs_e, mask=me, other=0).to(tl.int64)
        ni = tl.load(pi_ptr + offs_e, mask=me, other=0).to(tl.int64)
        od = 0
        for l in tl.static_range(L + 1):
            gb = (offs_e[:, None] * (L + 1) + l) * (2 * C) + offs_c[None, :]
            g0 = tl.load(g_ptr + gb, mask=mask, other=0.0)
            g1 = tl.load(g_ptr + gb + C, mask=mask, other=0.0)
            u0 = tl.load(ug_ptr + gb, mask=mask, other=0.0)
            u1 = tl.load(ug_ptr + gb + C, mask=mask, other=0.0)
            if PART != 2:
                dg0 = tl.zeros((BP, BK), dtype=g0.dtype)
                dg1 = tl.zeros((BP, BK), dtype=g0.dtype)
                t0 = tl.zeros((BP, BK), dtype=g0.dtype)
                t1 = tl.zeros((BP, BK), dtype=g0.dtype)
                t2 = tl.zeros((BP, BK), dtype=g0.dtype)
                if DYN:
                    for rr in tl.range(0, 2 * (l - (l - M) * (l > M)) + 1, loop_unroll_factor=1):
                        dg0, dg1, t0, t1, t2 = _g2_row(
                            go_ptr, n_ptr, un_ptr, d_ptr, ud_ptr, tb_ptr, ggo_ptr, gd_ptr, offs_e, offs_c, me, mask,
                            nj, ni, g0, g1, u0, u1, dg0, dg1, t0, t1, t2, rr, _q_rt(l, rr - (l - (l - M) * (l > M)), L),
                            od, C, l, S, R, NL, ATOMIC_D, PROJ)
                else:
                    for rr in tl.static_range(2 * (l - (l - M) * (l > M)) + 1):
                        dg0, dg1, t0, t1, t2 = _g2_row(
                            go_ptr, n_ptr, un_ptr, d_ptr, ud_ptr, tb_ptr, ggo_ptr, gd_ptr, offs_e, offs_c, me, mask,
                            nj, ni, g0, g1, u0, u1, dg0, dg1, t0, t1, t2, rr, _q(l, rr - (l - (l - M) * (l > M)), L),
                            od, C, l, S, R, NL, ATOMIC_D, PROJ)
                if PROJ:
                    _tangent_out(gd_ptr, offs_e, me, t0, t1, t2, l, L, ATOMIC_D)
                tl.store(gg_ptr + gb, dg0, mask=mask)
                tl.store(gg_ptr + gb + C, dg1, mask=mask)
            if PART != 1:
                for j in tl.static_range(2 * l + 1):           # (unrolled: faster here, also on AMD)
                    _g2_col(go_ptr, d_ptr, ud_ptr, gn_ptr, offs_e, offs_c, me, mask, nj, ni, g0, g1, u0, u1, j, od, C,
                            l, L, M, S, R, NL)
            od += (2 * (l - (l - M) * (l > M)) + 1) * (2 * l + 1)

    @triton.jit
    def _r2_row(ga_ptr, y_ptr, vy_ptr, d_ptr, vd_ptr, tb_ptr, gy_ptr, gd_ptr, offs_e, offs_c, me, mask, node, wv, vw,
                gw, t0, t1, t2, r, q, od, C, l: tl.constexpr, S: tl.constexpr, R: tl.constexpr, NL: tl.constexpr,
                ATOMIC_D: tl.constexpr, PROJ: tl.constexpr):
        # _rs_bwd2, edge outputs: kept row r of degree l (row q of the order layout)
        yo = (offs_e[:, None] * R + q) * C + offs_c[None, :]
        yv = tl.load(y_ptr + yo, mask=mask, other=0.0)
        vy = tl.load(vy_ptr + yo, mask=mask, other=0.0)
        s = wv * vy + vw * yv
        ad = tl.zeros_like(wv)                              # D ga
        av = tl.zeros_like(wv)                              # v_D ga
        for j in tl.static_range(2 * l + 1):
            o = offs_e * S + (od + r * (2 * l + 1) + j)
            d = tl.load(d_ptr + o, mask=me, other=0.0)[:, None]
            vd = tl.load(vd_ptr + o, mask=me, other=0.0)[:, None]
            ga = tl.load(ga_ptr + (node[:, None] * NL + (l * l + j)) * C + offs_c[None, :], mask=mask, other=0.0)
            ad += d * ga
            av += vd * ga
            if PROJ:
                t0, t1, t2 = _tangent_acc(tb_ptr, offs_e, me, od + r * (2 * l + 1) + j, S, s * ga, t0, t1, t2)
            else:
                v = tl.sum(s * ga, axis=1)
                if ATOMIC_D:
                    _atomic_add(gd_ptr + o, v, mask=me)
                else:
                    tl.store(gd_ptr + o, v, mask=me)
        tl.store(gy_ptr + yo, wv * av + vw * ad, mask=mask)
        gw += vy * ad + yv * av
        return gw, t0, t1, t2

    @triton.jit
    def _r2_col(y_ptr, vy_ptr, d_ptr, vd_ptr, gga_ptr, offs_e, offs_c, me, mask, node, wv, vw, j, od, C,
                l: tl.constexpr, L: tl.constexpr, M: tl.constexpr, S: tl.constexpr,
                R: tl.constexpr, NL: tl.constexpr):
        # _rs_bwd2, d ga: lab row j of the centre
        acc = tl.zeros_like(wv)
        for rr in tl.static_range(2 * (l - (l - M) * (l > M)) + 1):
            yo = (offs_e[:, None] * R + _q(l, rr - (l - (l - M) * (l > M)), L)) * C + offs_c[None, :]
            o = offs_e * S + (od + rr * (2 * l + 1) + j)
            d = tl.load(d_ptr + o, mask=me, other=0.0)[:, None]
            vd = tl.load(vd_ptr + o, mask=me, other=0.0)[:, None]
            yv = tl.load(y_ptr + yo, mask=mask, other=0.0)
            vy = tl.load(vy_ptr + yo, mask=mask, other=0.0)
            acc += d * (wv * vy + vw * yv) + vd * (wv * yv)
        _atomic_add(gga_ptr + (node[:, None] * NL + (l * l + j)) * C + offs_c[None, :], acc, mask=mask)

    @triton.jit
    def _rs_bwd2(ga_ptr, y_ptr, vy_ptr, pi_ptr, d_ptr, vd_ptr, w_ptr, vw_ptr, tb_ptr,
                 gga_ptr, gy_ptr, gd_ptr, gw_ptr, P, C,
                 L: tl.constexpr, M: tl.constexpr, S: tl.constexpr, R: tl.constexpr,
                 NL: tl.constexpr, BP: tl.constexpr, BK: tl.constexpr, ATOMIC_D: tl.constexpr,
                 PROJ: tl.constexpr, PART: tl.constexpr):
        # (dy, dD, dw) = rotate_scatter_bwd(ga, y, D, w) and cotangents (v_y, v_D, v_w):
        #   d ga_j = sum_r D_rj (w v_y + v_w y)_r + v_D_rj (w y)_r  (scattered to the centre)
        #   d y = w v_D ga + v_w D ga;  d D_rj = sum_c (w v_y + v_w y)_r ga_j
        #   d w = sum_r v_y_r (D ga)_r + y_r (v_D ga)_r
        # PART 1: d y, d D, d w; 2: d ga (atomics); 0: all
        offs_e = (tl.program_id(0) * BP + tl.arange(0, BP)).to(tl.int64)
        offs_c = tl.program_id(1) * BK + tl.arange(0, BK)
        me = offs_e < P
        mask = me[:, None] & (offs_c < C)[None, :]
        node = tl.load(pi_ptr + offs_e, mask=me, other=0).to(tl.int64)
        wv = tl.load(w_ptr + offs_e[:, None] * C + offs_c[None, :], mask=mask, other=0.0)
        vw = tl.load(vw_ptr + offs_e[:, None] * C + offs_c[None, :], mask=mask, other=0.0)
        gw = tl.zeros((BP, BK), dtype=wv.dtype)
        od = 0
        for l in tl.static_range(L + 1):
            if PART != 2:
                t0 = tl.zeros((BP, BK), dtype=wv.dtype)
                t1 = tl.zeros((BP, BK), dtype=wv.dtype)
                t2 = tl.zeros((BP, BK), dtype=wv.dtype)
                for rr in tl.static_range(2 * (l - (l - M) * (l > M)) + 1):
                    gw, t0, t1, t2 = _r2_row(ga_ptr, y_ptr, vy_ptr, d_ptr, vd_ptr, tb_ptr, gy_ptr, gd_ptr, offs_e,
                                             offs_c, me, mask, node, wv, vw, gw, t0, t1, t2, rr,
                                             _q(l, rr - (l - (l - M) * (l > M)), L), od, C, l, S, R, NL, ATOMIC_D,
                                             PROJ)
                if PROJ:
                    _tangent_out(gd_ptr, offs_e, me, t0, t1, t2, l, L, ATOMIC_D)
            if PART != 1:
                for j in tl.static_range(2 * l + 1):
                    _r2_col(y_ptr, vy_ptr, d_ptr, vd_ptr, gga_ptr, offs_e, offs_c, me, mask, node, wv, vw, j, od, C, l,
                            L, M, S, R, NL)
            od += (2 * (l - (l - M) * (l > M)) + 1) * (2 * l + 1)
        if PART != 2:
            tl.store(gw_ptr + offs_e[:, None] * C + offs_c[None, :], gw, mask=mask)


def _use_triton(x: torch.Tensor) -> bool:
    return _HAS_TRITON and triton_launches(x)


BP = 16
# edges per program of the forward kernels (smaller on AMD)
BP_FWD = 4 if torch.version.hip else BP
# (edges per program, warps) of the backward kernels with a tangent basis, per launch (the edge outputs
# and d D; the scattered atomics); smaller programs for the atomics on AMD
_LAUNCH_PROJ = ({"gr_bwd": ((8, 4), (8, 8)), "rs_bwd": ((8, 4),), "gr_bwd2": ((4, 4), (4, 4)),
                 "rs_bwd2": ((8, 4), (4, 4))} if torch.version.hip else
                {"gr_bwd": ((8, 4), (8, 4)), "rs_bwd": ((8, 4),), "gr_bwd2": ((8, 4), (8, 4)),
                 "rs_bwd2": ((8, 4), (8, 4))})
# with a tangent basis, the two halves of the backward kernels (the edge outputs and d D; the
# scattered atomics) as two launches: smaller kernels, no register spills
SPLIT = True
# the loops over the rows of the gathering kernels at run time, not unrolled (AMD: unrolled, the gathers
# of every row are hoisted at once and the registers spill); see the kernels
DYN_LOOPS = os.environ.get("MIRAP_X_DYN_LOOPS", "1" if torch.version.hip else "0") == "1"


def _launch(name: str, proj: bool, part: int = 0) -> Tuple[int, int]:
    return _LAUNCH_PROJ[name][max(part, 1) - 1] if proj else (BP, 4)


def _blocks(C: int) -> Tuple[int, int]:
    BK = min(64, triton.next_power_of_2(C))
    return BK, triton.cdiv(C, BK)


def _dd_buffer(dp: torch.Tensor, tb: torch.Tensor, l_max: int, NCB: int):
    """The kernels' d D output: (P, S), or with a tangent basis its coefficients
    (P, L+1, 3); zeroed when channel blocks add into it."""
    proj = tb.dim() > 1
    shape = (dp.shape[0], l_max + 1, 3) if proj else dp.shape
    new = torch.zeros if NCB > 1 else torch.empty
    return new(shape, dtype=dp.dtype, device=dp.device), proj


def _dd_result(dd: torch.Tensor, tb: torch.Tensor, l_max: int) -> torch.Tensor:
    """d D from the kernels' output: d D_rj = sum_a u_a tb_a,rj degree by degree."""
    if tb.dim() == 1:
        return dd
    if _use_triton(dd):
        P, S = tb.shape[0], tb.shape[2]
        out = torch.empty(P, S, dtype=dd.dtype, device=dd.device)
        wrap_triton(_tb_expand)[(triton.cdiv(P, 4),)](dd, tb, out, P, l_max, S, triton.next_power_of_2(S), 4,
                                                       num_warps=4)
        return out
    # (broadcast products, not einsum: that is a batched matmul of 3-vectors)
    out, o = [], 0
    for l in range(l_max + 1):
        k = (2 * l + 1) ** 2
        out.append((dd[:, l].unsqueeze(-1) * tb[:, :, o:o + k]).sum(1))
        o += k
    return torch.cat(out, dim=1)


# ---------------------------------------------------------------------------
# operations

def _gather_rotate_impl(n: torch.Tensor, pi: torch.Tensor, pj: torch.Tensor, dp: torch.Tensor,
                        gains: torch.Tensor, tb: torch.Tensor, hessian: bool, l_max: int,
                        m_max: int) -> torch.Tensor:
    if not _use_triton(n):
        return _gr_ref(n, pi, pj, dp, gains, l_max, m_max)
    n, dp, gains = n.contiguous(), dp.contiguous(), gains.contiguous()
    P, C = pi.shape[0], n.shape[2]
    R = kept_rows(l_max, m_max)
    out = torch.empty(P, R, 2 * C, dtype=n.dtype, device=n.device)
    BK, NCB = _blocks(C)
    wrap_triton(_gr_fwd)[(triton.cdiv(P, BP_FWD), 2 * NCB)](
        n, pi, pj, dp, gains, out, P, C, NCB, l_max, m_max, packed_size(l_max, m_max), R,
        (l_max + 1) ** 2, BP_FWD, BK, DYN_LOOPS, num_warps=4)
    return out


def _gather_rotate_bwd_impl(go: torch.Tensor, n: torch.Tensor, pi: torch.Tensor, pj: torch.Tensor,
                            dp: torch.Tensor, gains: torch.Tensor, tb: torch.Tensor, hessian: bool, l_max: int,
                            m_max: int) -> List[torch.Tensor]:
    if not _use_triton(n):
        return _gr_bwd_ref(go, n, pi, pj, dp, gains, tb, l_max, m_max)
    go, n, dp, gains, tb = go.contiguous(), n.contiguous(), dp.contiguous(), gains.contiguous(), tb.contiguous()
    P, C = pi.shape[0], n.shape[2]
    S, R, NL = packed_size(l_max, m_max), kept_rows(l_max, m_max), (l_max + 1) ** 2
    BK, NCB = _blocks(C)
    dn = torch.zeros_like(n)
    dg = torch.empty_like(gains)
    dd, proj = _dd_buffer(dp, tb, l_max, NCB)
    for part in ((1, 2) if proj and SPLIT else (0,)):
        bp, nw = _launch("gr_bwd", proj, part)
        wrap_triton(_gr_bwd)[(triton.cdiv(P, bp), NCB)](
            go, n, pi, pj, dp, gains, tb if proj else dp, dn, dg, dd, P, C, l_max, m_max, S, R, NL, bp, BK, NCB > 1,
            proj, part, DYN_LOOPS, num_warps=nw)
    return [dn, _dd_result(dd, tb, l_max), dg]


def _rotate_scatter_impl(y: torch.Tensor, dp: torch.Tensor, w: torch.Tensor, pi: torch.Tensor,
                         tb: torch.Tensor, hessian: bool, n_atoms: int, l_max: int, m_max: int) -> torch.Tensor:
    if not _use_triton(y):
        return _rs_ref(y, dp, w, pi, n_atoms, l_max, m_max)
    y, dp, w = y.contiguous(), dp.contiguous(), w.contiguous()
    P, C = pi.shape[0], y.shape[2]
    NL = (l_max + 1) ** 2
    out = torch.zeros(n_atoms, NL, C, dtype=y.dtype, device=y.device)
    BK, NCB = _blocks(C)
    wrap_triton(_rs_fwd)[(triton.cdiv(P, BP_FWD), NCB)](
        y, dp, w, pi, out, P, C, l_max, m_max, packed_size(l_max, m_max), kept_rows(l_max, m_max), NL,
        BP_FWD, BK, num_warps=4)
    return out


def _rotate_scatter_bwd_impl(ga: torch.Tensor, y: torch.Tensor, dp: torch.Tensor, w: torch.Tensor,
                             pi: torch.Tensor, tb: torch.Tensor, hessian: bool, l_max: int,
                             m_max: int) -> List[torch.Tensor]:
    if not _use_triton(y):
        return _rs_bwd_ref(ga, y, dp, w, pi, tb, l_max, m_max)
    ga, y, dp, w, tb = ga.contiguous(), y.contiguous(), dp.contiguous(), w.contiguous(), tb.contiguous()
    P, C = pi.shape[0], y.shape[2]
    S, R, NL = packed_size(l_max, m_max), kept_rows(l_max, m_max), (l_max + 1) ** 2
    BK, NCB = _blocks(C)
    dy = torch.empty_like(y)
    dw = torch.empty_like(w)
    dd, proj = _dd_buffer(dp, tb, l_max, NCB)
    bp, nw = _launch("rs_bwd", proj)
    wrap_triton(_rs_bwd)[(triton.cdiv(P, bp), NCB)](
        ga, y, dp, w, pi, tb if proj else dp, dy, dw, dd, P, C, l_max, m_max, S, R, NL, bp, BK, NCB > 1, proj,
        num_warps=nw)
    return [dy, _dd_result(dd, tb, l_max), dw]


def _gather_rotate_bwd2_impl(go: torch.Tensor, n: torch.Tensor, un: torch.Tensor, pi: torch.Tensor,
                             pj: torch.Tensor, dp: torch.Tensor, udp: torch.Tensor, gains: torch.Tensor,
                             ugains: torch.Tensor, tb: torch.Tensor, l_max: int, m_max: int) -> List[torch.Tensor]:
    if not _use_triton(n):
        return _gr_bwd2_ref(go, n, un, pi, pj, dp, udp, gains, ugains, tb, l_max, m_max)
    udp, tb = _project_fast(udp, tb, l_max), tb.contiguous()
    go, n, un, dp, udp = go.contiguous(), n.contiguous(), un.contiguous(), dp.contiguous(), udp.contiguous()
    gains, ugains = gains.contiguous(), ugains.contiguous()
    P, C = pi.shape[0], n.shape[2]
    S, R, NL = packed_size(l_max, m_max), kept_rows(l_max, m_max), (l_max + 1) ** 2
    BK, NCB = _blocks(C)
    ggo = torch.empty_like(go)
    gn = torch.zeros_like(n)
    gd, proj = _dd_buffer(dp, tb, l_max, NCB)
    gg = torch.empty_like(gains)
    for part in ((1, 2) if proj and SPLIT else (0,)):
        bp, nw = _launch("gr_bwd2", proj, part)
        wrap_triton(_gr_bwd2)[(triton.cdiv(P, bp), NCB)](
            go, n, un, pi, pj, dp, udp, gains, ugains, tb if proj else dp, ggo, gn, gd, gg, P, C, l_max, m_max, S,
            R, NL, bp, BK, NCB > 1, proj, part, DYN_LOOPS, num_warps=nw)
    return [ggo, gn, _dd_result(gd, tb, l_max), gg]


def _rotate_scatter_bwd2_impl(ga: torch.Tensor, y: torch.Tensor, vy: torch.Tensor, pi: torch.Tensor,
                              dp: torch.Tensor, vdp: torch.Tensor, w: torch.Tensor, vw: torch.Tensor,
                              tb: torch.Tensor, l_max: int, m_max: int) -> List[torch.Tensor]:
    if not _use_triton(y):
        return _rs_bwd2_ref(ga, y, vy, pi, dp, vdp, w, vw, tb, l_max, m_max)
    vdp, tb = _project_fast(vdp, tb, l_max), tb.contiguous()
    ga, y, vy, dp, vdp = ga.contiguous(), y.contiguous(), vy.contiguous(), dp.contiguous(), vdp.contiguous()
    w, vw = w.contiguous(), vw.contiguous()
    P, C = pi.shape[0], y.shape[2]
    S, R, NL = packed_size(l_max, m_max), kept_rows(l_max, m_max), (l_max + 1) ** 2
    BK, NCB = _blocks(C)
    gga = torch.zeros_like(ga)
    gy = torch.empty_like(y)
    gd, proj = _dd_buffer(dp, tb, l_max, NCB)
    gw = torch.empty_like(w)
    for part in ((1, 2) if proj and SPLIT else (0,)):
        bp, nw = _launch("rs_bwd2", proj, part)
        wrap_triton(_rs_bwd2)[(triton.cdiv(P, bp), NCB)](
            ga, y, vy, pi, dp, vdp, w, vw, tb if proj else dp, gga, gy, gd, gw, P, C, l_max, m_max, S, R, NL, bp, BK,
            NCB > 1, proj, part, num_warps=nw)
    return [gga, gy, _dd_result(gd, tb, l_max), gw]


# Two registrations of the six operations:
# - launched (the default): opaque custom ops whose Python implementations launch the kernels through Triton.
#   torch.compile and training see them as calls (inductor's own copies of the kernels are slower on AMD
#   and use more memory).
# - compiled (triton_op): inductor compiles the kernels into the graph; AOTInductor packages need them
#   (mirap/export_pt2.py switches with ``compiled_ops``).
_OPS = {}


def _register(maker, suffix: str) -> dict:
    ops = {}
    for name, impl in (("gather_rotate", _gather_rotate_impl), ("gather_rotate_bwd", _gather_rotate_bwd_impl),
                       ("rotate_scatter", _rotate_scatter_impl), ("rotate_scatter_bwd", _rotate_scatter_bwd_impl),
                       ("gather_rotate_bwd2", _gather_rotate_bwd2_impl),
                       ("rotate_scatter_bwd2", _rotate_scatter_bwd2_impl)):
        ops[name] = maker(f"mirap::x_{name}{suffix}", impl, mutates_args=())
    if maker is not getattr(torch.library, "triton_op", None):   # (triton_op traces the implementations)
        ops["gather_rotate"].register_fake(
            lambda n, pi, pj, dp, gains, tb, hessian, l_max, m_max:
            n.new_empty(pi.shape[0], kept_rows(l_max, m_max), 2 * n.shape[2]))
        ops["gather_rotate_bwd"].register_fake(
            lambda go, n, pi, pj, dp, gains, tb, hessian, l_max, m_max:
            [torch.empty_like(n), torch.empty_like(dp), torch.empty_like(gains)])
        ops["rotate_scatter"].register_fake(
            lambda y, dp, w, pi, tb, hessian, n_atoms, l_max, m_max:
            y.new_empty(n_atoms, (l_max + 1) ** 2, y.shape[2]))
        ops["rotate_scatter_bwd"].register_fake(
            lambda ga, y, dp, w, pi, tb, hessian, l_max, m_max:
            [torch.empty_like(y), torch.empty_like(dp), torch.empty_like(w)])
        ops["gather_rotate_bwd2"].register_fake(
            lambda go, n, un, pi, pj, dp, udp, gains, ugains, tb, l_max, m_max:
            [torch.empty_like(go), torch.empty_like(n), torch.empty_like(dp), torch.empty_like(gains)])
        ops["rotate_scatter_bwd2"].register_fake(
            lambda ga, y, vy, pi, dp, vdp, w, vw, tb, l_max, m_max:
            [torch.empty_like(ga), torch.empty_like(y), torch.empty_like(dp), torch.empty_like(w)])
    ops["gather_rotate"].register_autograd(lambda ctx, go: _gr_backward(ops, ctx, go), setup_context=_gr_setup)
    ops["rotate_scatter"].register_autograd(lambda ctx, ga: _rs_backward(ops, ctx, ga), setup_context=_rs_setup)
    ops["gather_rotate_bwd"].register_autograd(lambda ctx, g: _grb_backward(ops, ctx, g), setup_context=_grb_setup)
    ops["rotate_scatter_bwd"].register_autograd(lambda ctx, g: _rsb_backward(ops, ctx, g),
                                                setup_context=_rsb_setup)
    return ops


def gather_rotate(n, pi, pj, dp, gains, tb, hessian: bool, l_max: int, m_max: int):
    return _OPS["active"]["gather_rotate"](n, pi, pj, dp, gains, tb, hessian, l_max, m_max)


def rotate_scatter(y, dp, w, pi, tb, hessian: bool, n_atoms: int, l_max: int, m_max: int):
    return _OPS["active"]["rotate_scatter"](y, dp, w, pi, tb, hessian, n_atoms, l_max, m_max)


@contextlib.contextmanager
def compiled_ops():
    """Within: the operations as triton_ops, compiled into the graph (AOTInductor packages)."""
    prev = _OPS["active"]
    _OPS["active"] = _OPS["compiled"]
    try:
        yield
    finally:
        _OPS["active"] = prev


def _gr_setup(ctx, inputs, output):
    n, pi, pj, dp, gains, tb, hessian, l_max, m_max = inputs
    ctx.save_for_backward(n, pi, pj, dp, gains, tb)
    ctx.lm = (l_max, m_max)
    ctx.hessian = hessian


def _gr_backward(ops, ctx, go):
    n, pi, pj, dp, gains, tb = ctx.saved_tensors
    dn, dd, dg = ops["gather_rotate_bwd"](go, n, pi, pj, dp, gains, tb, ctx.hessian, *ctx.lm)
    return dn, None, None, dd, dg, None, None, None, None


def _rs_setup(ctx, inputs, output):
    y, dp, w, pi, tb, hessian, n_atoms, l_max, m_max = inputs
    ctx.save_for_backward(y, dp, w, pi, tb)
    ctx.lm = (l_max, m_max)
    ctx.hessian = hessian


def _rs_backward(ops, ctx, ga):
    y, dp, w, pi, tb = ctx.saved_tensors
    dy, dd, dw = ops["rotate_scatter_bwd"](ga, y, dp, w, pi, tb, ctx.hessian, *ctx.lm)
    return dy, dd, dw, None, None, None, None, None, None


# Second derivatives (the force-loss gradients of training). Each operation is
# linear in each of its tensor inputs, so are the backward operations, and the
# vector-Jacobian product of a backward operation is a sum of the operations
# themselves with one input replaced by a cotangent: e.g. for
# (dn, dD, dg) = gather_rotate_bwd(go, n, D, g) and cotangents (u_n, u_D, u_g)
#   d go = gather_rotate(u_n, D, g) + gather_rotate(n, u_D, g) + gather_rotate(n, D, u_g)
#   d n  = gather_rotate_bwd(go, n, u_D, g).dn + gather_rotate_bwd(go, n, D, u_g).dn
#   d D  = gather_rotate_bwd(go, u_n, D, g).dD + gather_rotate_bwd(go, n, D, u_g).dD
#   d g  = gather_rotate_bwd(go, u_n, D, g).dg + gather_rotate_bwd(go, n, u_D, g).dg
# and likewise for rotate_scatter_bwd. No third derivatives are needed. The sums run
# as one operation each (gather_rotate_bwd2, rotate_scatter_bwd2: one pass over the
# edges; their references are these sums).
#
# The projected d D' = sum_a <X, tb_a> tb_a (per degree; X the full d D) also depends
# on the tangent basis, which the model computes from the edge vectors: with
# ``hessian`` the backward returns its cotangent too, d tb_a = <U, tb_a> X + <X, tb_a> U
# (U the cotangent of d D'), which needs the full X once more (the unprojected
# kernels). That makes the second derivatives with respect to the positions exact;
# training needs none of them (hessian false: the force-loss gradients are exact
# without).

def _zeros(u, like):
    return torch.zeros_like(like) if u is None else u


def _tb_cotangent(x, u, tb, l_max: int):
    """d tb_a = <U, tb_a> X + <X, tb_a> U degree by degree, (P, 3, S)."""
    out, o = [], 0
    for l in range(l_max + 1):
        k = (2 * l + 1) ** 2
        xs, us, ts = x[:, o:o + k], u[:, o:o + k], tb[:, :, o:o + k]
        mu = (us.unsqueeze(1) * ts).sum(2)
        tau = (xs.unsqueeze(1) * ts).sum(2)
        out.append(mu.unsqueeze(-1) * xs.unsqueeze(1) + tau.unsqueeze(-1) * us.unsqueeze(1))
        o += k
    return torch.cat(out, dim=2)


def _grb_setup(ctx, inputs, output):
    go, n, pi, pj, dp, gains, tb, hessian, l_max, m_max = inputs
    ctx.save_for_backward(go, n, pi, pj, dp, gains, tb)
    ctx.lm = (l_max, m_max)
    ctx.hessian = hessian


def _grb_backward(ops, ctx, grads):
    u_n, u_d, u_g = grads                   # (the operation returns a list)
    go, n, pi, pj, dp, gains, tb = ctx.saved_tensors
    d_go, d_n, d_d, d_g = ops["gather_rotate_bwd2"](go, n, _zeros(u_n, n), pi, pj, dp, _zeros(u_d, dp), gains,
                                                    _zeros(u_g, gains), tb, *ctx.lm)
    d_tb = None
    if ctx.hessian and ctx.needs_input_grad[6] and tb.dim() > 1 and u_d is not None:
        x = ops["gather_rotate_bwd"](go, n, pi, pj, dp, gains, tb.new_empty(0), False, *ctx.lm)[1]
        d_tb = _tb_cotangent(x, u_d, tb, ctx.lm[0])
    return d_go, d_n, None, None, d_d, d_g, d_tb, None, None, None


def _rsb_setup(ctx, inputs, output):
    ga, y, dp, w, pi, tb, hessian, l_max, m_max = inputs
    ctx.save_for_backward(ga, y, dp, w, pi, tb)
    ctx.lm = (l_max, m_max)
    ctx.hessian = hessian


def _rsb_backward(ops, ctx, grads):
    v_y, v_d, v_w = grads
    ga, y, dp, w, pi, tb = ctx.saved_tensors
    d_ga, d_y, d_d, d_w = ops["rotate_scatter_bwd2"](ga, y, _zeros(v_y, y), pi, dp, _zeros(v_d, dp), w,
                                                     _zeros(v_w, w), tb, *ctx.lm)
    d_tb = None
    if ctx.hessian and ctx.needs_input_grad[5] and tb.dim() > 1 and v_d is not None:
        x = ops["rotate_scatter_bwd"](ga, y, dp, w, pi, tb.new_empty(0), False, *ctx.lm)[1]
        d_tb = _tb_cotangent(x, v_d, tb, ctx.lm[0])
    return d_ga, d_y, d_d, d_w, None, d_tb, None, None, None


_OPS["launched"] = _register(torch.library.custom_op, "")
_OPS["compiled"] = _register(triton_op, "_tc") if _HAS_TRITON else _OPS["launched"]
_OPS["active"] = _OPS["launched"]
