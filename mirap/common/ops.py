# Copyright 2025 Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""
Pair operations — pure PyTorch on CPU / CUDA /
MPS: per-pair cutoffs, the branch-free ZBL pair term and the accumulation of
pair gradients into forces and virial.
"""

import torch
from typing import Tuple

from .constants import PI, ZBL_PARA


def pair_cutoff(rc, atom_types, pair_i, pair_j):
    """Per-pair cutoff for a pair list: the ``(T, T)`` table of per-element-pair
    cutoffs ``rc`` (from per-species cutoffs: the table holds
    ``0.5 * (rc[t1] + rc[t2])``) gathered to a ``(P,)`` tensor. (A uniform
    cutoff stays a float: the callers use it directly.)
    """
    return rc[atom_types[pair_i], atom_types[pair_j]]


# ---------------------------------------------------------------------------
# ZBL
# ---------------------------------------------------------------------------

def compute_zbl_pair(atom_types, pair_i, pair_j, rij,
                     zizj_tab, a_inv_tab, rc_inner_tab, rc_outer_tab,
                     need_grad: bool):
    """Branch-free ZBL over ALL pairs — static shapes, analytic derivative.

    The per-type-pair constants (Z_i*Z_j, screening-length inverse,
    switching window) come from (T, T) tables gathered with one flat index,
    and no boolean compaction is done — the smooth cutoff fc and its
    derivative are exactly zero at/beyond the per-pair rc_outer, so
    out-of-range pairs contribute exact zeros instead of being dropped. The
    derivative is analytic (no inner autograd.grad), which is what lets the
    whole term live inside a torch.compile graph with no breaks.

    Parameters
    ----------
    atom_types : (N,) int64
    pair_i, pair_j : (P,) int64      angular-list pairs (ZBL reuses them).
    rij : (P, 3) float               displacement vectors (A).
    zizj_tab : (T, T) float          K_C_SP * Z_i * Z_j.
    a_inv_tab : (T, T) float         (Z_i^0.23 + Z_j^0.23) * 2.134563.
    rc_inner_tab, rc_outer_tab : (T, T) float
        Per-type-pair switching window (mirap.model._zbl_tables).
    need_grad : bool                 also return the pair gradient.

    The screening function is the universal one, phi = sum_k a_k exp(-b_k x)
    with the constants ``ZBL_PARA``.

    Returns
    -------
    e_half : (P,) float      0.5 * pair energy (scatter to pair_i for Ei;
             the directed list holds each physical pair twice).
    g : (P, 3) float or None d(e_half)/d(rij) — same per-pair dE/drij
        convention as the gradients fed to accumulate_forces_virial.
    """
    T = zizj_tab.shape[0]
    idx = atom_types[pair_i] * T + atom_types[pair_j]
    zizj = zizj_tab.reshape(-1)[idx]
    a_inv = a_inv_tab.reshape(-1)[idx]
    rc_i = rc_inner_tab.reshape(-1)[idx]
    rc_o = rc_outer_tab.reshape(-1)[idx]

    d = torch.norm(rij, dim=-1)
    x = d * a_inv
    a1, b1, a2, b2, a3, b3, a4, b4 = ZBL_PARA
    e1 = torch.exp(-b1 * x)
    e2 = torch.exp(-b2 * x)
    e3 = torch.exp(-b3 * x)
    e4 = torch.exp(-b4 * x)
    phi = a1 * e1 + a2 * e2 + a3 * e3 + a4 * e4

    inv_w = 1.0 / (rc_o - rc_i)
    t = torch.clamp((d - rc_i) * inv_w, 0.0, 1.0)
    fc = 0.5 * torch.cos(PI * t) + 0.5

    e_half = 0.5 * (zizj * phi / d * fc)
    if not need_grad:
        return e_half, None

    # d(phi)/dd = d(phi)/dx * a_inv;  d(fc)/dd via the clamped t: sin(pi*t)
    # vanishes at both clamp boundaries, so the formula is exact everywhere.
    dphi = -(a1 * b1 * e1 + a2 * b2 * e2 + a3 * b3 * e3 + a4 * b4 * e4) * a_inv
    dfc = -0.5 * PI * torch.sin(PI * t) * inv_w
    # e_pair = zizj * phi * fc / d
    de = zizj * (dphi * fc + phi * dfc - phi * fc / d) / d
    g = (0.5 * de / d).unsqueeze(-1) * rij
    return e_half, g


# ---------------------------------------------------------------------------
# Force / virial accumulation
# ---------------------------------------------------------------------------

def accumulate_forces_virial(
    N, pi_rad, pj_rad, rij_rad, g_rad,
    pi_ang, pj_ang, rij_ang, g_ang,
    dtype, device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Accumulate pair gradients into per-atom forces and virial.

    F_k = sum_{pairs i=k} grad - sum_{pairs j=k} grad
    virial_ab(j) = -rij_a * grad_b  (accumulated on j)

    Parameters
    ----------
    N : int                        total atoms in the batch.
    pi_rad, pj_rad : (P_rad,) int64    radial pairs (central, neighbor).
    rij_rad : (P_rad, 3) float         radial displacement vectors.
    g_rad   : (P_rad, 3) float         pair gradients dE/drij for radial.
    pi_ang, pj_ang : (P_ang,) int64    angular pairs.
    rij_ang : (P_ang, 3) float         angular displacement vectors.
    g_ang   : (P_ang, 3) float         pair gradients dE/drij for angular.
    dtype, device : torch dtype / device for outputs.

    Returns
    -------
    forces : (N, 3) float  per-atom force in eV/A.
    virial : (N, 9) float  per-atom virial tensor (row-major 3*3) in eV.
    """
    forces = torch.zeros(N, 3, dtype=dtype, device=device)
    virial = torch.zeros(N, 9, dtype=dtype, device=device)

    def _acc(pi, pj, r, g):
        def e(idx):
            return idx.unsqueeze(-1).expand_as(g)
        forces.scatter_add_(0, e(pi), g)
        forces.scatter_add_(0, e(pj), -g)
        v9 = -(r.unsqueeze(-1) * g.unsqueeze(-2)).reshape(-1, 9)
        virial.scatter_add_(0, pj.unsqueeze(-1).expand_as(v9), v9)

    _acc(pi_rad, pj_rad, rij_rad, g_rad)
    _acc(pi_ang, pj_ang, rij_ang, g_ang)
    return forces, virial
