# Copyright 2025 Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Helpers of tests/test_math.py: moments of toy environments and the Jacobian rank of a readout.

A readout ``q = F(A)`` is locally complete when ``rank dq/dA = S - 3`` at generic points: the invariants of
S moment numbers under O(3) span ``S - 3`` dimensions (generic orbits are 3-dimensional).
"""

import math
from typing import Callable, List, Optional, Sequence

import torch

from mirap.coupling import gaunt_tensor
from mirap.harmonics import degree_slice, real_harmonics


def jacobian_rank(fn: Callable[[torch.Tensor], torch.Tensor],
                  x: torch.Tensor, rtol: float = 1e-9):
    """Numerical rank of ``d fn / d x`` at ``x`` and its singular values."""
    jac = torch.autograd.functional.jacobian(fn, x)
    jac = jac.reshape(-1, x.numel())
    s = torch.linalg.svdvals(jac)
    if s.numel() == 0 or s[0] == 0:
        return 0, s
    return int((s > rtol * s[0]).sum()), s


def random_environment(n_neigh: int, r_min: float = 1.8, r_max: float = 4.5,
                       generator: Optional[torch.Generator] = None) -> torch.Tensor:
    """``(n_neigh, 3)`` random neighbour vectors in a shell, float64."""
    d = torch.randn(n_neigh, 3, dtype=torch.float64, generator=generator)
    d = d / d.norm(dim=-1, keepdim=True)
    r = r_min + (r_max - r_min) * torch.rand(n_neigh, 1, dtype=torch.float64,
                                             generator=generator)
    return d * r


def random_radial(widths: Sequence[int], n_basis: Optional[int] = 12,
                  rc: float = 5.0, shared: bool = False,
                  generator: Optional[torch.Generator] = None):
    """Random smooth radial channels ``Φ_{c l}(r)`` with a cosine cutoff.

    ``n_basis = k``: each channel is a random combination of k Chebyshev terms (at most k channels are
    independent). ``n_basis = None``: every channel is its own random Gaussian bump (linearly independent
    channels). ``shared=True``: degree l uses the leading ``W_l`` channels of the degree-0 set.
    """
    w0 = max(widths)
    sizes = [w0 if shared else w for w in widths]
    if n_basis is None:
        par = [(1.0 + (rc - 1.0) * torch.rand(s, dtype=torch.float64,
                                              generator=generator),
                0.3 + 0.9 * torch.rand(s, dtype=torch.float64,
                                       generator=generator)) for s in sizes]
    else:
        par = [torch.randn(s, n_basis, dtype=torch.float64, generator=generator)
               for s in sizes]
    if shared:
        par = [par[0]] * len(widths)

    def phi(r: torch.Tensor, l: int) -> torch.Tensor:
        fc = (0.5 * torch.cos(math.pi * r / rc) + 0.5)[:, None]
        w = widths[l]
        if n_basis is None:
            mu, sig = par[l]
            return torch.exp(-((r[:, None] - mu[:w]) / sig[:w]) ** 2) * fc
        x = 2.0 * r / rc - 1.0
        t = [torch.ones_like(x), x]
        for _ in range(n_basis - 2):
            t.append(2.0 * x * t[-1] - t[-2])
        return (torch.stack(t[:n_basis], -1) * fc) @ par[l][:w].T
    return phi


def moments(vecs: torch.Tensor, widths: Sequence[int], phi) -> List[torch.Tensor]:
    """Moment blocks ``A[l]`` of shape ``(1, 2l+1, W_l)`` for one atom."""
    r = vecs.norm(dim=-1)
    y = real_harmonics(vecs / r[:, None], len(widths) - 1)
    return [(y[:, degree_slice(l)].T @ phi(r, l))[None] for l in range(len(widths))]


def same_channel_invariants(X: List[torch.Tensor], triples: Sequence = ((2, 2, 2),),
                            quartic_l1: bool = False) -> torch.Tensor:
    """Same-channel invariants on moments sharing one channel index n:

    - q_n^0 = X[0]                          (radial descriptor)
    - q_{nl} = Σ_m X_lmn^2                  (3-body)
    - Σ G^{l1l2l3} X_l1 n X_l2 n X_l3 n     (same-n triples; 222 is the 4-body term)
    - (q_{n1})^2 if ``quartic_l1``           (5-body q_1111)
    """
    feats = [X[0][:, 0, :]]
    for l in range(1, len(X)):
        feats.append((X[l] ** 2).sum(1))
    for t in triples:
        g = gaunt_tensor(*t, dtype=X[1].dtype)
        feats.append(torch.einsum("ijk,nia,nja,nka->na", g, X[t[0]], X[t[1]],
                                  X[t[2]]))
    if quartic_l1:
        feats.append((X[1] ** 2).sum(1) ** 2)
    return torch.cat(feats, -1)


def flat_moments(X: List[torch.Tensor]) -> torch.Tensor:
    return torch.cat([x.reshape(x.shape[0], -1) for x in X], -1)


def unflatten(flat: torch.Tensor, widths: Sequence[int]) -> List[torch.Tensor]:
    out, off = [], 0
    for l, w in enumerate(widths):
        size = (2 * l + 1) * w
        out.append(flat[..., off:off + size].reshape(-1, 2 * l + 1, w))
        off += size
    return out
