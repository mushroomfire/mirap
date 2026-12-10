# Copyright 2025 Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Shared fixtures of the MD calculator and MD-check tests: small random CrCoNi
models over the model variants (module fixture ``ckpt``, float64) and small
strained, rattled periodic cells (``structures``)."""

import os

import numpy as np
import pytest
import torch
from ase import Atoms

from mirap.common.data import read_xyz
from mirap.model import MIRAPConfig, MIRAPModel
from mirap.train import build_store, fit_energy_reference, save_checkpoint

F64 = torch.float64
DATA = os.path.join(os.path.dirname(__file__), "data", "CrCoNi_train.xyz")
TYPES = ["Cr", "Co", "Ni"]

VARIANTS = {
    "plain": dict(),
    "zbl_percut": dict(cutoff_radial_per_type=[5.0, 4.6, 4.8],
                       cutoff_angular_per_type=[4.0, 3.6, 3.8], zbl=2.0),
    "mp": dict(film_modes=2, neurons=[16, 8],
               mp=dict(channels=8, l_max=2, cutoff=5.0,
                       probe_ranks=[3, 2])),
    # composition-conditioned experts (each structure its own composition)
    "mole": dict(film_modes=2, neurons=[16, 8], probe_ranks=[3, 2, 2, 1], mole_experts=3),
    # MIRAP-X (on a GPU through the fused edge operations; the MD calculator captures it in a CUDA graph)
    "x": dict(xnet=dict(channels=8, l_max=2, layers=2, radial_hidden=16, type_dim=8, heads=2, ffn_mult=2)),
    # MIRAP-X on a subset of the angular pairs (the MD calculator: its own Verlet list of them)
    "x_short": dict(xnet=dict(channels=8, l_max=2, layers=2, radial_hidden=16, type_dim=8, heads=2, ffn_mult=2,
                              cutoff=3.2)),
}


@pytest.fixture(scope="module", params=[pytest.param(k, marks=pytest.mark.slow) if k.startswith("x")
                                         else k for k in VARIANTS])
def ckpt(request, tmp_path_factory):
    torch.manual_seed(0)
    frames = read_xyz(DATA)[:3]
    # ZBL in every variant: a random model must not collapse a cell
    cfg = MIRAPConfig(**{**dict(type_names=TYPES, cutoff_radial=5.0, cutoff_angular=4.0,
                                widths=[12, 5, 4, 3, 2], n_basis=8, zbl=2.0,
                                diag_triples=[[1, 1, 2], [2, 2, 2]]),
                         **VARIANTS[request.param]})
    store = build_store(frames, cfg, torch.device("cpu"), F64)
    model = MIRAPModel(cfg, dtype=F64)
    with torch.no_grad():
        model.w_out.normal_(0.0, 0.3)
        if model.mp is not None:
            g = torch.Generator().manual_seed(1)
            for name, p in model.mp.named_parameters():
                if name.startswith(("gamma_", "beta_", "readout.mix")) and p.numel():
                    p.copy_(0.3 * torch.randn(p.shape, generator=g, dtype=p.dtype))
    fit_energy_reference(model, store)
    model.calibrate([store.collate(list(range(store.n)))])
    if cfg.mole_experts:
        from test_mole import perturb
        perturb(model)
    path = str(tmp_path_factory.mktemp("models") / f"{request.param}.pt")
    save_checkpoint(path, model, {})
    return path


def structures(seed=0):
    """Small strained, rattled fcc / bcc / triclinic CrCoNi cells (1-16 atoms)."""
    rng = np.random.default_rng(seed)
    out = []
    fcc = 3.56 * np.array([[0, 0, 0], [0, .5, .5], [.5, 0, .5], [.5, .5, 0]])
    specs = [(np.eye(3) * 3.56, fcc, (1, 1, 1)),
             (np.array([[0, 1.78, 1.78], [1.78, 0, 1.78], [1.78, 1.78, 0]]), np.zeros((1, 3)), (1, 1, 1)),
             (np.eye(3) * 2.85, np.array([[0, 0, 0], [1.425, 1.425, 1.425]]), (2, 1, 1)),
             (np.eye(3) * 3.56, fcc, (2, 2, 1)),
             (np.array([[3.6, 0, 0], [0.9, 3.4, 0], [0.5, 0.7, 3.8]]), fcc[:3] * 1.02, (1, 1, 1))]
    for k, (cell, basis, rep) in enumerate(specs):
        a = Atoms(numbers=[24] * len(basis), positions=basis, cell=cell, pbc=True).repeat(rep)
        a.set_chemical_symbols(rng.choice(TYPES, size=len(a)))
        strain = np.eye(3) + 0.03 * rng.standard_normal((3, 3))
        a.set_cell(a.cell @ strain, scale_atoms=True)
        a.positions += 0.08 * rng.standard_normal(a.positions.shape)
        a.info["id"] = f"s{k}"
        out.append(a)
    return out

