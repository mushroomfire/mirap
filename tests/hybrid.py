# Copyright 2025 Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""
Hybrid energy / force / virial evaluation: the test oracle of the kernel's
force algorithm.

The algorithm a fused MD kernel runs, expressed in PyTorch:

1. **Edge forward** (no autograd): per-pair terms of ``pair_terms``
   scattered into per-atom sums S (type-sum radial basis, angular moments,
   coordination normalisers).
2. **Atom stage** (autograd, atom-local, small): E_i from S through the
   readout and the fitting net; the adjoint S̄ = ∂E/∂S.
3. **Edge backward** (one more scan, recomputing the pair terms):
   ``g_ij = ∂/∂r_ij Σ_names ⟨S̄[key_ij], term_ij(r_ij)⟩`` — a single generic
   rule, independent of which invariants the readout contains.

Forces and virial follow from g_ij. Stage 2 is the
only place where the readout appears, so new invariant families need no
force code. Inference only (no parameter gradients).
"""

from typing import Tuple

import torch

from mirap.common import ops
from mirap.model import MIRAPModel


def efv_hybrid(model: MIRAPModel, rij_rad, rij_ang, pi_rad, pj_rad, pi_ang,
               pj_ang, types) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-atom energy, forces and per-atom virial (same conventions as
    ``model.energy_forces_virial``)."""
    geom = (pi_rad, pj_rad, pi_ang, pj_ang, types)

    # 1. edge forward
    with torch.no_grad():
        terms, keys = model.pair_terms(rij_rad, rij_ang, *geom)
        sums = model.scatter_terms(terms, keys)
    del terms

    # 2. atom stage
    leaves = {k: v.requires_grad_(True) for k, v in sums.items()}
    with torch.enable_grad():
        ei = model.energy_from_sums(leaves, types)
        bars = torch.autograd.grad(ei.sum(), list(leaves.values()))
    bar = {k: b.detach() for k, b in zip(leaves, bars)}
    ei = ei.detach()

    # 3. edge backward: recompute the pair terms with r_ij as the variable
    rr = rij_rad.detach().requires_grad_(True)
    ra = rij_ang.detach().requires_grad_(True)
    with torch.enable_grad():
        terms, keys = model.pair_terms(rr, ra, *geom)
        proxy = sum((t * bar[k][keys[k][0]]).sum() for k, t in terms.items())
        gr, ga = torch.autograd.grad(proxy, [rr, ra], allow_unused=True)
    gr = torch.zeros_like(rr) if gr is None else gr
    ga = torch.zeros_like(ra) if ga is None else ga

    if model.has_zbl:
        e_zbl, g_zbl = model.zbl_pair(types, pi_ang, pj_ang, rij_ang)
        ei = ei.index_add(0, pi_ang, e_zbl)
        ga = ga + g_zbl
    n = types.shape[0]
    forces, virial = ops.accumulate_forces_virial(
        n, pi_rad, pj_rad, rij_rad, gr.detach(), pi_ang, pj_ang, rij_ang,
        ga.detach(), rij_rad.dtype, rij_rad.device)
    return ei, forces, virial
