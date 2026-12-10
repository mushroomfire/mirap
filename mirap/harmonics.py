# Copyright 2025 Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""
Real spherical harmonics in Cartesian polynomial form.

Normalisation is Schmidt semi-normalised, so every degree block obeys the
addition theorem without a prefactor:

    sum_m Y_lm(u) Y_lm(v) = P_l(u . v)        (|u| = |v| = 1)

and ``Y_l0(z) = P_l(z)``. Every block therefore has the same scale (|Y_l|^2 = 1
on the unit sphere), which keeps float32 moments of different degrees
comparable. Orthogonality reads ``(1/4pi) int Y_lm Y_l'm' = delta / (2l+1)``.

Layout: block ``l`` occupies columns ``l*l .. l*l+2l``; inside a block the
column ``l*l + l + m`` holds order ``m`` for ``m = -l..l`` (sine part for
``m < 0``, cosine part for ``m > 0``).

The polynomials are built by recurrence, so any ``l_max`` works and autograd
gives exact derivatives. For a non-unit input the result is the regular solid
harmonic ``r^l Y_lm(r_hat)``.
"""

import math

import torch


def num_harmonics(l_max: int) -> int:
    """Number of columns for degrees ``0..l_max``."""
    return (l_max + 1) ** 2


def real_harmonics(vec: torch.Tensor, l_max: int) -> torch.Tensor:
    """Evaluate the real harmonics of degrees ``0..l_max``.

    Parameters
    ----------
    vec : (..., 3) tensor. Unit vectors give spherical harmonics; other
        lengths give solid harmonics ``r^l Y_lm``.
    l_max : maximum degree (>= 0).

    Returns
    -------
    (..., (l_max+1)^2) tensor in the layout described in the module docstring.
    """
    if l_max < 0:
        raise ValueError(f"l_max must be >= 0, got {l_max}")
    x, y, z = vec.unbind(-1)
    r2 = x * x + y * y + z * z
    one = torch.ones_like(x)

    # cos/sin parts of (x + i y)^m.
    cm, sm = [one], [torch.zeros_like(x)]
    for _ in range(l_max):
        c, s = cm[-1], sm[-1]
        cm.append(x * c - y * s)
        sm.append(x * s + y * c)

    out = [None] * num_harmonics(l_max)
    for m in range(l_max + 1):
        # Q_l^m(z, r^2): associated Legendre without the sin^m factor and
        # without the Condon-Shortley phase.
        q_prev2 = None
        q_prev = math.prod(range(1, 2 * m, 2)) * one        # (2m-1)!!
        for l in range(m, l_max + 1):
            if l == m:
                q = q_prev
            elif l == m + 1:
                q = (2 * m + 1) * z * q_prev
            else:
                q = ((2 * l - 1) * z * q_prev - (l + m - 1) * r2 * q_prev2) / (l - m)
            if l > m:
                q_prev2, q_prev = q_prev, q
            norm = math.sqrt((1.0 if m == 0 else 2.0)
                             * math.factorial(l - m) / math.factorial(l + m))
            out[l * l + l + m] = norm * q * cm[m]
            if m > 0:
                out[l * l + l - m] = norm * q * sm[m]
    return torch.stack(out, dim=-1)


def degree_slice(l: int) -> slice:
    """Column slice of degree ``l`` in the flat layout."""
    return slice(l * l, (l + 1) * (l + 1))
