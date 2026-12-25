# Copyright 2025 Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Edge frames and Wigner matrices of the real harmonics (mirap/harmonics.py)
for SO(2) convolutions.

An edge frame is a proper rotation R with R e = z for the unit edge vector
e. In it the edge's harmonics are non-zero only at m = 0, so a rotation-
equivariant map of features along the edge reduces to one linear map per
order m that commutes with rotations about z. Two charts build R:

- chart A (e_z > -1/2): the shortest rotation taking e to z;
- chart B (e_z <= -1/2): the shortest rotation taking e to -z, then the
  half turn about x.

Both are polynomial in e over 1 + e_z, resp. 1 - e_z, which stay >= 1/2
on their charts, so R and its derivatives are smooth and finite there,
including edges exactly along +z or -z. Different charts (or any choice
of the azimuth) differ by a rotation about z, which an SO(2) convolution
commutes with: the result does not depend on the chart.

The Wigner matrices are D^l(R) with Y^l(R u) = D^l(R) Y^l(u). They are
computed by a recursion from D^1 (wigner_blocks); the reference
(wigner_blocks_quadrature) uses a quadrature exact for degree 2l: (1/4π)∫ Y^l Y^lᵀ = I/(2l+1)
in the Schmidt normalisation, so D^l = (2l+1) Σ_k w_k Y^l(R u_k) Y^l(u_k)ᵀ.
The real-harmonic blocks are orthonormal up to a common factor, so D^l is
orthogonal and its inverse is its transpose.
"""

import functools
from typing import List

import torch

from .coupling import _quadrature, gaunt
from .harmonics import real_harmonics
from .rotop import pack


def edge_frames(e: torch.Tensor) -> torch.Tensor:
    """(E, 3, 3) proper rotations R with R e = z for unit vectors ``e`` (E, 3)."""
    x, y, z = e.unbind(-1)
    a = z > -0.5
    one = torch.ones_like(z)
    # chart A: R = I + [v]x + [v]x^2 / (1 + c), v = e x z = (y, -x, 0), c = z
    # chart B: the same for e -> -z (v = (-y, x, 0), c = -z), then diag(1, -1, -1)
    s = torch.where(a, one, -one)
    k = 1.0 / torch.where(a, 1.0 + z, 1.0 - z)             # <= 2 on its chart
    vx, vy = s * y, -s * x
    # [v]x for v = (vx, vy, 0): [[0, 0, vy], [0, 0, -vx], [-vy, vx, 0]]
    # [v]x^2 = v vᵀ - |v|² I
    r00 = 1.0 + (vx * vx - (vx * vx + vy * vy)) * k
    r01 = vx * vy * k
    r02 = vy
    r10 = vx * vy * k
    r11 = 1.0 + (vy * vy - (vx * vx + vy * vy)) * k
    r12 = -vx
    r20 = -vy
    r21 = vx
    r22 = 1.0 - (vx * vx + vy * vy) * k
    rows = torch.stack([torch.stack([r00, r01, r02], -1),
                        torch.stack([r10, r11, r12], -1),
                        torch.stack([r20, r21, r22], -1)], -2)
    # chart B: flip y and z (the half turn about x maps -z to z)
    flip = torch.stack([one, s, s], -1).unsqueeze(-1)
    return rows * flip


def wigner_blocks(R: torch.Tensor, l_max: int) -> List[torch.Tensor]:
    """D^l(R), l = 0..l_max, each (E, 2l+1, 2l+1), for rotations R (E, 3, 3).

    D^1 is R in the (y, z, x) order of the l = 1 harmonics. Higher degrees
    follow by coupling: Y^l is the Gaunt product of Y^(l-1) and Y^1 (up to a
    constant), so D^l = G^T (D^(l-1) (x) D^1) G / c with G the coupling
    (l-1, 1 -> l) and c fixed by G^T G = c I. This is exact and costs
    O(l^4) per edge.
    """
    one = torch.ones_like(R[:, :1, :1])
    out = [one]
    if l_max == 0:
        return out
    # rows and columns in the order (1, 2, 0), by slices (a list index would copy it from the host, which a CUDA
    # graph capture does not allow; torch.roll does not trace with a number of edges that depends on the data)
    d1 = torch.cat([R[:, 1:], R[:, :1]], 1)
    d1 = torch.cat([d1[:, :, 1:], d1[:, :, :1]], 2)
    out.append(d1)
    # on a CPU the products with g by matmul: einsum makes them batched products of one matrix with a row or column
    # per edge, which PyTorch 2.16 does not compile there for a number of edges that depends on the data (on a GPU
    # it does, and einsum is faster)
    cpu = R.device.type == "cpu"
    for l in range(2, l_max + 1):
        g, c = _coupling(l, R.dtype, R.device)
        if cpu:
            t = (out[-1].transpose(1, 2) @ g.flatten(1)).unflatten(2, g.shape[1:]).permute(0, 3, 2, 1)   # ekbA
        else:
            t = torch.einsum("abk,eaA->ekbA", g, out[-1])
        if torch.version.hip:
            # the sum over the 3 entries of b as products: a batched matmul with K = 3 runs at a fraction
            # of the bandwidth in hipBLASLt
            t = (t.unsqueeze(-1) * d1[:, None, :, None, :]).sum(2)
        else:
            t = torch.einsum("ekbA,ebB->ekAB", t, d1)
        out.append((t.flatten(2) @ g.flatten(0, 1) if cpu else torch.einsum("ekAB,ABj->ekj", t, g)) / c)
    return out


def wigner_packed(R: torch.Tensor, l_max: int, m_max: int = None) -> torch.Tensor:
    """The rows of the orders |m| <= m_max (default all) of every D^l of the
    rotations R, flattened and concatenated (mirap.rotop.pack)."""
    return pack(wigner_blocks(R, l_max), m_max)


def wigner_full(R: torch.Tensor, l_max: int) -> torch.Tensor:
    """The block-diagonal matrix of all D^l, (E, (l_max+1)^2, (l_max+1)^2)."""
    return _block_diag(wigner_blocks(R, l_max))


def _block_diag(blocks: List[torch.Tensor]) -> torch.Tensor:
    n = sum(b.shape[1] for b in blocks)
    rows, o = [], 0
    for b in blocks:
        k = b.shape[1]
        rows.append(torch.nn.functional.pad(b, (o, n - o - k)))
        o += k
    return torch.cat(rows, dim=1)


@functools.lru_cache(maxsize=None)
def _coupling_np(l: int):
    # cache numpy arrays, never tensors: the first call may happen inside a
    # traced region (make_fx's fake mode), and a tensor made there is a fake
    # tensor that would leak into every later eager call
    g = gaunt(l - 1, 1, l)
    return g, float((g[:, :, 0] ** 2).sum())


_DEVICE_CONSTANTS: dict = {}


def _device_constant(key, array, dtype, device) -> torch.Tensor:
    """``array`` as a tensor on ``device``, made once per (key, dtype, device): no copy from the host at every
    call, which keeps the force graph capturable in a CUDA graph (MD). Under make_fx (fake / proxy modes) the
    tensor is made outside them, a real one, so the traced graph holds it as a device constant (a fresh
    torch.tensor there would be a host constant copied to the device at every call); under Dynamo a fresh
    tensor (a constant of its graph)."""
    if torch.compiler.is_compiling():
        return torch.tensor(array, dtype=dtype, device=device)
    k = (key, dtype, torch.device(device))
    t = _DEVICE_CONSTANTS.get(k)
    if t is None:
        from torch._subclasses.fake_tensor import unset_fake_temporarily
        from torch.fx.experimental.proxy_tensor import disable_proxy_modes_tracing
        with unset_fake_temporarily(), disable_proxy_modes_tracing():
            t = _DEVICE_CONSTANTS[k] = torch.tensor(array, dtype=dtype, device=device)
    return t


def _coupling(l: int, dtype, device):
    g, c = _coupling_np(l)
    return _device_constant(("coupling", l), g, dtype, device), c


def prepare_wigner(l_max: int):
    """Compute the constants of the recursion up to ``l_max`` now. A model
    calls this when it is built: :func:`mirap.coupling.gaunt` evaluates
    harmonics with torch, which fails inside a traced graph (make_fx)."""
    for l in range(2, l_max + 1):
        _coupling_np(l)
    _generators_np(l_max)


@functools.lru_cache(maxsize=None)
def _generators_np(l_max: int):
    """J_a^l = d/dt D^l(exp(t L_a)) at t = 0 for the rotations about the
    axes a = x, y, z (L_a the so(3) generators), l = 0..l_max, as numpy
    float64 arrays (l, a): the representation of the rotation generators in
    the real harmonics. Exact (autograd of the recursion, float64)."""
    out = [[None] * 3 for _ in range(l_max + 1)]
    for a, (b, c) in enumerate([(1, 2), (2, 0), (0, 1)]):
        La = torch.zeros(3, 3, dtype=torch.float64)
        La[c, b], La[b, c] = 1.0, -1.0
        for l in range(l_max + 1):
            f = lambda t: wigner_blocks(torch.linalg.matrix_exp(t * La)[None], l)[l][0]  # noqa: E731
            out[l][a] = torch.autograd.functional.jacobian(f, torch.zeros((), dtype=torch.float64)).numpy()
            out[l][a].setflags(write=False)
    return out


def tangent_basis(blocks: List[torch.Tensor], m_max: int = None) -> torch.Tensor:
    """The derivatives of the Wigner matrices D^l(R) along any path of
    rotations lie in span{D^l J_a^l, a = x, y, z}, orthogonal with
    |J_a^l|^2 = l(l+1)(2l+1)/3. Returns that orthonormal basis packed like
    the Wigner matrices, (E, 3, S): only the projection of a gradient with
    respect to D onto it reaches the edge vectors (mirap/xfused.py). Zero
    for l = 0; with m_max < l_max (truncated rows, not orthogonal) an empty
    tensor."""
    l_max = len(blocks) - 1
    if m_max is not None and m_max < l_max:
        return blocks[0].new_empty(0)
    J = _generators_np(l_max)
    out = []
    for a in range(3):
        parts = [blocks[0].new_zeros(blocks[0].shape[0], 1)]
        for l in range(1, l_max + 1):
            Ja = _device_constant(("generator", l, a), J[l][a], blocks[l].dtype, blocks[l].device)
            scale = (3.0 / (l * (l + 1) * (2 * l + 1))) ** 0.5
            parts.append((blocks[l] @ Ja).flatten(1) * scale)
        out.append(torch.cat(parts, dim=1))
    return torch.stack(out, dim=1)


def wigner_blocks_quadrature(R: torch.Tensor, l_max: int) -> List[torch.Tensor]:
    """Reference: D^l by quadrature, (2l+1) sum_k w_k Y^l(R u_k) Y^l(u_k)^T."""
    pts, w = _quadrature(2 * l_max)
    u = torch.as_tensor(pts, dtype=R.dtype, device=R.device)              # (K, 3)
    wk = torch.as_tensor(w, dtype=R.dtype, device=R.device)                # (K,)
    yu = real_harmonics(u, l_max)                                          # (K, n)
    yr = real_harmonics(torch.einsum("eab,kb->eka", R, u), l_max)          # (E, K, n)
    out = []
    for l in range(l_max + 1):
        sl = slice(l * l, (l + 1) * (l + 1))
        out.append((2 * l + 1) * torch.einsum("k,eki,kj->eij", wk, yr[..., sl], yu[:, sl]))
    return out
