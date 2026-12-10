# Copyright 2025 Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""
Radial pieces of MIRAP: the cutoff envelope and the primitive Chebyshev basis.

Envelope χ(r) = 0.5 cos(π r / rc) + 0.5 for r < rc, zero at and beyond the
pair cutoff (C¹ at rc).

Basis: f_k(r) = ½ (T_k(y) + 1), y = 2 (r/rc - 1)² - 1,
k = 0 .. n_basis-1, *without* the envelope (it is applied by the caller so
that the same envelope also enters the coordination normaliser).

Everything is elementwise per pair; ``rc`` may be a float or a per-pair (P,)
tensor (per-species cutoffs). Derivatives come from autograd.
"""

import math

import torch

def envelope(r: torch.Tensor, rc) -> torch.Tensor:
    x = torch.clamp(r / rc, max=1.0)
    return 0.5 * torch.cos(math.pi * x) + 0.5


def chebyshev(r: torch.Tensor, rc, n_basis: int) -> torch.Tensor:
    """(P, n_basis) basis ``½ (T_k(y) + 1)``, envelope not applied."""
    t = r / rc - 1.0
    y = 2.0 * t * t - 1.0
    cols = [torch.ones_like(y)]
    if n_basis > 1:
        cols.append(y)
    for _ in range(n_basis - 2):
        cols.append(2.0 * y * cols[-1] - cols[-2])
    return 0.5 * (torch.stack(cols, dim=-1) + 1.0)
