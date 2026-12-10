# Copyright 2025 Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""
Real Gaunt coupling tensors.

    G^{l1 l2 l3}_{m1 m2 m3} ∝ ∫ Y_l1m1 Y_l2m2 Y_l3m3 dΩ

in the Schmidt basis of :mod:`.harmonics`, normalised to unit Frobenius norm
(so every triple contributes on the same scale) with a deterministic sign.

Why Gaunt and not Clebsch–Gordan: the Gaunt integral vanishes unless
``l1 + l2 + l3`` is even, so coupling with it keeps every intermediate a proper
(parity ``(-1)^L``) tensor and every scalar contraction a true scalar. The
odd-sum (pseudo-tensor) paths are excluded by construction; they only matter
from correlation order 4 on and are left out on purpose.

Because the Schmidt blocks are a uniformly rescaled orthonormal basis, the
rotation matrices of each block are orthogonal and the Gaunt tensor is an
equivariant map ``l1 ⊗ l2 → l3`` (tested in ``tests/test_math.py``).

Tensors are computed once by exact quadrature (Gauss–Legendre in cos θ,
uniform in φ) in float64 and cached.
"""

import functools
import itertools
from typing import List, Tuple

import numpy as np
import torch

from .harmonics import degree_slice, real_harmonics


Triple = Tuple[int, int, int]


def is_coupled(l1: int, l2: int, l3: int) -> bool:
    """Triangle rule and even parity."""
    return abs(l1 - l2) <= l3 <= l1 + l2 and (l1 + l2 + l3) % 2 == 0


def even_triples(l_max: int, l_min: int = 1) -> List[Triple]:
    """Sorted triples ``l_min <= l1 <= l2 <= l3 <= l_max`` that couple to a
    true scalar (triangle rule, even sum)."""
    return [t for t in itertools.combinations_with_replacement(
        range(l_min, l_max + 1), 3) if is_coupled(*t)]


@functools.lru_cache(maxsize=None)
def _quadrature(order: int) -> Tuple[np.ndarray, np.ndarray]:
    """Sphere points and weights exact for polynomials of degree ``order``.
    Weights sum to 1 (i.e. the rule computes (1/4π)∫)."""
    n_theta = order // 2 + 1
    z, wz = np.polynomial.legendre.leggauss(n_theta)
    n_phi = order + 1
    phi = 2.0 * np.pi * np.arange(n_phi) / n_phi
    s = np.sqrt(1.0 - z * z)
    pts = np.stack([np.outer(s, np.cos(phi)), np.outer(s, np.sin(phi)),
                    np.outer(z, np.ones_like(phi))], axis=-1).reshape(-1, 3)
    w = (np.outer(wz, np.ones_like(phi)) / (2.0 * n_phi)).reshape(-1)
    return pts, w


@functools.lru_cache(maxsize=None)
def gaunt(l1: int, l2: int, l3: int) -> np.ndarray:
    """Unit-Frobenius real Gaunt tensor, shape ``(2l1+1, 2l2+1, 2l3+1)``.

    Raises ``ValueError`` for a triple that does not couple.
    """
    if not is_coupled(l1, l2, l3):
        raise ValueError(f"({l1},{l2},{l3}) violates the triangle rule "
                         "or has odd parity")
    pts, w = _quadrature(l1 + l2 + l3)
    lm = max(l1, l2, l3)
    y = real_harmonics(torch.from_numpy(pts), lm).numpy()
    g = np.einsum("n,ni,nj,nk->ijk", w, y[:, degree_slice(l1)],
                  y[:, degree_slice(l2)], y[:, degree_slice(l3)])
    g[np.abs(g) < 1e-14] = 0.0
    g /= np.linalg.norm(g)
    first = g.flat[np.flatnonzero(g)[0]]
    g = (g if first > 0 else -g) + 0.0
    # cached and shared: read-only (a tensor sharing its memory, e.g. a module
    # buffer filled in place by load_state_dict, would change it for everyone)
    g.setflags(write=False)
    return g


def gaunt_tensor(l1: int, l2: int, l3: int, dtype=torch.float64,
                 device=None) -> torch.Tensor:
    """:func:`gaunt` as a torch tensor (a copy)."""
    return torch.tensor(gaunt(l1, l2, l3), dtype=dtype, device=device)
