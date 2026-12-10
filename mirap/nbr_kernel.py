# Copyright 2025 Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""
Triton neighbour search for batches of small periodic frames.

The algorithm of :func:`mirap.arraydata.search_neighbors_flat` —
brute force over (atom i, periodic image, atom j) — as one GPU program per
atom, run twice: a counting pass, then a writing pass at the offsets of the
prefix sum. Positions and cells are read from cache, nothing per candidate
is materialised, and the only host synchronisation is the total pair count.
"""

import torch

try:
    import triton
    import triton.language as tl
    HAVE_TRITON = True
except ImportError:                                   # CPU-only installs
    HAVE_TRITON = False


if HAVE_TRITON:
    @triton.jit
    def _scan(pos_ptr, cell_ptr, frame_ptr, nat_ptr, off_ptr, nrep_ptr,
              start_ptr, count_ptr, out_j_ptr, out_r_ptr, rc2,
              WRITE: tl.constexpr, BLOCK: tl.constexpr):
        i = tl.program_id(0)
        f = tl.load(frame_ptr + i)
        n = tl.load(nat_ptr + f)
        o = tl.load(off_ptr + f)
        r1 = tl.load(nrep_ptr + 3 * f)
        r2 = tl.load(nrep_ptr + 3 * f + 1)
        r3 = tl.load(nrep_ptr + 3 * f + 2)
        d2 = 2 * r2 + 1
        d3 = 2 * r3 + 1
        C = n * (2 * r1 + 1) * d2 * d3
        xi = tl.load(pos_ptr + 3 * i)
        yi = tl.load(pos_ptr + 3 * i + 1)
        zi = tl.load(pos_ptr + 3 * i + 2)
        a00 = tl.load(cell_ptr + 9 * f)
        a01 = tl.load(cell_ptr + 9 * f + 1)
        a02 = tl.load(cell_ptr + 9 * f + 2)
        a10 = tl.load(cell_ptr + 9 * f + 3)
        a11 = tl.load(cell_ptr + 9 * f + 4)
        a12 = tl.load(cell_ptr + 9 * f + 5)
        a20 = tl.load(cell_ptr + 9 * f + 6)
        a21 = tl.load(cell_ptr + 9 * f + 7)
        a22 = tl.load(cell_ptr + 9 * f + 8)
        il = i - o
        base = 0
        if WRITE:
            base = tl.load(start_ptr + i)
        cnt = 0
        for k in range(0, C, BLOCK):
            c = k + tl.arange(0, BLOCK)
            m = c < C
            jl = c % n
            s = c // n
            s3 = s % d3 - r3
            s2 = (s // d3) % d2 - r2
            s1 = s // (d3 * d2) - r1
            j = o + jl
            f1 = s1.to(xi.dtype)
            f2 = s2.to(xi.dtype)
            f3 = s3.to(xi.dtype)
            dx = tl.load(pos_ptr + 3 * j, mask=m, other=0.0) + (f1 * a00 + f2 * a10 + f3 * a20) - xi
            dy = tl.load(pos_ptr + 3 * j + 1, mask=m, other=0.0) + (f1 * a01 + f2 * a11 + f3 * a21) - yi
            dz = tl.load(pos_ptr + 3 * j + 2, mask=m, other=0.0) + (f1 * a02 + f2 * a12 + f3 * a22) - zi
            dd = dx * dx + dy * dy + dz * dz
            self_pair = (jl == il) & (s1 == 0) & (s2 == 0) & (s3 == 0)
            keep = m & (dd < rc2) & (dd > 1e-20) & (self_pair == 0)
            ki = keep.to(tl.int32)
            if WRITE:
                dst = base + cnt + tl.cumsum(ki, 0) - ki
                tl.store(out_j_ptr + dst, j.to(tl.int64), mask=keep)
                tl.store(out_r_ptr + 3 * dst, dx, mask=keep)
                tl.store(out_r_ptr + 3 * dst + 1, dy, mask=keep)
                tl.store(out_r_ptr + 3 * dst + 2, dz, mask=keep)
            cnt += tl.sum(ki, 0)
        if not WRITE:
            tl.store(count_ptr + i, cnt)


def search_neighbors_triton(pos: torch.Tensor, cells: torch.Tensor,
                            meta: torch.Tensor, n_frames: int, rc: float,
                            block: int = 128):
    """Pairs within ``rc``; same contract as ``search_neighbors_flat``.

    ``meta`` is one int32 device tensor ``[frame of each atom (N), nat (B),
    off (B), nrep (3B)]`` (built on the host by ``ArrayStore``, one upload).
    """
    N, B = pos.shape[0], n_frames
    pos = pos.contiguous()
    cells = cells.contiguous()
    frame, nat, off = meta[:N], meta[N:N + B], meta[N + B:N + 2 * B]
    nrep = meta[N + 2 * B:N + 5 * B]
    counts = torch.empty(N, dtype=torch.int32, device=pos.device)
    dummy_j = torch.empty(0, dtype=torch.int64, device=pos.device)
    dummy_r = torch.empty(0, dtype=pos.dtype, device=pos.device)
    rc2 = float(rc) * float(rc)
    _scan[(N,)](pos, cells, frame, nat, off, nrep, counts, counts, dummy_j,
                dummy_r, rc2, WRITE=False, BLOCK=block)
    ends = torch.cumsum(counts, 0)
    P = int(ends[-1]) if N else 0
    start = (ends - counts).to(torch.int64)
    pj = torch.empty(P, dtype=torch.int64, device=pos.device)
    rij = torch.empty(P, 3, dtype=pos.dtype, device=pos.device)
    if P:
        _scan[(N,)](pos, cells, frame, nat, off, nrep, start, counts, pj, rij,
                    rc2, WRITE=True, BLOCK=block)
    pi = torch.repeat_interleave(torch.arange(N, device=pos.device), counts.long(),
                                 output_size=P)
    return pi, pj, rij, torch.linalg.vector_norm(rij, dim=-1)
