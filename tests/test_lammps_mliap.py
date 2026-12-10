# Copyright 2025 Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""The ML-IAP interface (mirap/lammps_mliap.py) on a domain as LAMMPS passes
it: the atoms of a periodic frame and their ghost images, the pairs of the
owned atoms, the forward and reverse exchanges of the ghosts' features, and
the pair forces F_i += dE/dr_ij, F_j -= dE/dr_ij (ghost forces summed into
their owners). Energies and forces equal the model's on the periodic frame
(float64), for local models, message layers (one and two) and MIRAP-X,
with ZBL and with composition experts."""

import itertools

import numpy as np
import pytest
import torch

from mirap.common.data import read_xyz
from mirap.lammps_mliap import MIRAPLammps
from mirap.model import MIRAPConfig, MIRAPModel, energy_forces_virial, geometry_args
from mirap.train import build_store, fit_energy_reference
from test_mp import DATA

F64 = torch.float64
TYPES = ["Cr", "Co", "Ni"]
BASE = dict(type_names=TYPES, cutoff_radial=5.0, cutoff_angular=4.0, widths=[8, 5, 4, 3],
            n_basis=6, probe_ranks=[3, 2, 2], diag_triples=[[1, 1, 2]], neurons=[12, 8],
            type_embedding_dim=4)
VARIANTS = {
    "local_zbl": dict(zbl=2.0),
    "mole": dict(mole_experts=3),
    "mp1": dict(mp=dict(channels=6, l_max=2, widths=[6, 4, 2], probe_ranks=[2, 2])),
    "mp2_radial": dict(mp=dict(channels=6, l_max=1, widths=[6, 4], cutoff=4.6,
                               probe_ranks=[2], layers=[{}, {}])),
    "x": dict(xnet=dict(channels=8, l_max=2, layers=3, n_basis=4, radial_hidden=8, type_dim=4,
                        heads=2, ffn_mult=2, cutoff=3.6), zbl=2.0),
}


@pytest.fixture(scope="module")
def frames():
    return read_xyz(DATA)[:2]


def _model(frames, **kw):
    torch.manual_seed(0)
    cfg = MIRAPConfig(**{**BASE, **kw})
    store = build_store(frames, cfg, torch.device("cpu"), F64)
    model = MIRAPModel(cfg, dtype=F64)
    g = torch.Generator().manual_seed(1)
    with torch.no_grad():                    # every parameter non-trivial (zero-initialised ones too)
        for name, p in model.named_parameters():
            if p.numel() and not name.startswith("xs_"):
                p.add_(0.2 * torch.randn(p.shape, generator=g, dtype=p.dtype))
    model.calibrate([store.collate(list(range(store.n)))])
    fit_energy_reference(model, store)
    return model, store


class Domain:
    """The data object of ML-IAP for one periodic frame on one rank."""

    def __init__(self, frame, model_types, rc):
        x = np.asarray(frame["positions"], dtype=np.float64)
        cell = np.asarray(frame["cell"], dtype=np.float64).reshape(3, 3)
        t = np.array([model_types.index(s) for s in frame["species"]])
        n = len(x)
        # ghosts: the periodic images within rc of an owned atom
        k = int(np.ceil(rc / np.min(np.linalg.norm(cell, axis=1)))) + 1
        gx, own = [], []
        for s in itertools.product(range(-k, k + 1), repeat=3):
            if s == (0, 0, 0):
                continue
            y = x + np.asarray(s, dtype=np.float64) @ cell
            d = np.linalg.norm(y[:, None, :] - x[None, :, :], axis=-1).min(1)
            keep = np.nonzero(d < rc)[0]
            gx.append(y[keep])
            own.append(keep)
        allx = np.concatenate([x] + gx)
        self.owner = torch.as_tensor(np.concatenate(own), dtype=torch.int64)
        self.nlocal, self.ntotal = n, len(allx)
        self.elems = torch.as_tensor(np.concatenate([t, t[self.owner.numpy()]]), dtype=torch.int64)
        d = allx[None, :, :] - x[:, None, :]                       # (n, ntotal, 3): x_j - x_i
        r = np.linalg.norm(d, axis=-1)
        i, j = np.nonzero((r < rc) & (r > 1e-8))
        self.pair_i = torch.as_tensor(i, dtype=torch.int32)
        self.pair_j = torch.as_tensor(j, dtype=torch.int32)
        self.rij = d[i, j]
        self.npairs = len(i)
        self.eatoms = np.zeros(n)
        self.energy = 0.0
        self.f = np.zeros((self.ntotal, 3))
        self.exchanges = 0

    def forward_exchange(self, x, out, vec_len):
        assert x.shape == (self.ntotal, vec_len)
        out.copy_(x)
        out[self.nlocal:] = x[self.owner]
        self.exchanges += 1

    def reverse_exchange(self, g, out, vec_len):
        out.copy_(g)
        out[:self.nlocal].index_add_(0, self.owner, g[self.nlocal:])

    def update_pair_forces(self, fij):
        np.add.at(self.f, self.pair_i.numpy(), fij)
        np.subtract.at(self.f, self.pair_j.numpy(), fij)

    def forces(self):
        """The owned atoms' forces after LAMMPS' reverse communication."""
        f = self.f[:self.nlocal].copy()
        np.add.at(f, self.owner.numpy(), self.f[self.nlocal:])
        return f


@pytest.mark.parametrize("case", list(VARIANTS))
def test_domain_equals_the_periodic_frame(frames, case):
    model, store = _model(frames, **VARIANTS[case])
    for k, frame in enumerate(frames):
        geom = geometry_args(store.collate([k]))
        e_ref, f_ref, _ = energy_forces_virial(model, lambda rr, ra: model(rr, ra, *geom[2:]), *geom,
                                               create_graph=False)
        mm = MIRAPLammps(model, dtype=F64, compile=False)
        dom = Domain(frame, TYPES, 2 * mm.rcutfac)
        mm.compute_forces(dom)
        torch.testing.assert_close(torch.as_tensor(dom.eatoms), e_ref.detach(), atol=1e-10, rtol=1e-10)
        assert abs(dom.energy - float(e_ref.sum())) < 1e-8
        torch.testing.assert_close(torch.as_tensor(dom.forces()), f_ref.detach(), atol=1e-9, rtol=1e-9)
        has_mp = model.mp is not None or model.xnet is not None
        assert (dom.exchanges > 0) == has_mp


def test_compile_failure_runs_uncompiled(frames, monkeypatch, capsys):
    """MIRAP-X compiles its layers at the first step; when that fails the run
    continues uncompiled with the same energies and forces."""
    model, _ = _model(frames, **VARIANTS["x"])
    ref = MIRAPLammps(model, dtype=F64, compile=False)
    d0 = Domain(frames[0], TYPES, 2 * ref.rcutfac)
    ref.compute_forces(d0)

    def broken(fn, **kw):
        def run(*a, **k):
            raise RuntimeError("no C compiler")
        return run

    monkeypatch.setattr(torch, "compile", broken)
    mm = MIRAPLammps(model, dtype=F64)
    assert mm.compile
    dom = Domain(frames[0], TYPES, 2 * mm.rcutfac)
    mm.compute_forces(dom)
    assert not mm.compile and "torch.compile failed (RuntimeError: no C compiler)" in capsys.readouterr().out
    torch.testing.assert_close(torch.as_tensor(dom.eatoms), torch.as_tensor(d0.eatoms), atol=0, rtol=0)
    torch.testing.assert_close(torch.as_tensor(dom.forces()), torch.as_tensor(d0.forces()), atol=0, rtol=0)
    dom = Domain(frames[0], TYPES, 2 * mm.rcutfac)       # (the next step: uncompiled, no new attempt)
    mm.compute_forces(dom)
    torch.testing.assert_close(torch.as_tensor(dom.forces()), torch.as_tensor(d0.forces()), atol=0, rtol=0)


def test_model_file(frames, tmp_path):
    """``mirap lammps_mliap`` writes the object LAMMPS loads
    (torch.load), the MoLE experts merged for the composition given."""
    from mirap.lammps_mliap import main
    from mirap.train import save_checkpoint

    model, store = _model(frames, **VARIANTS["mole"])
    save_checkpoint(str(tmp_path / "m.pt"), model, {})
    comp = list(frames[0]["species"])
    main([str(tmp_path / "m.pt"), str(tmp_path / "mliap.pt"), "--dtype", "float64", "--composition", *comp])
    mm = torch.load(tmp_path / "mliap.pt", weights_only=False)
    assert isinstance(mm, MIRAPLammps) and mm.element_types == TYPES and mm.composition == comp
    dom = Domain(frames[0], TYPES, 2 * mm.rcutfac)
    mm.compute_forces(dom)
    geom = geometry_args(store.collate([0]))
    e_ref, f_ref, _ = energy_forces_virial(model, lambda rr, ra: model(rr, ra, *geom[2:]), *geom,
                                           create_graph=False)
    torch.testing.assert_close(torch.as_tensor(dom.forces()), f_ref.detach(), atol=1e-9, rtol=1e-9)


def test_experts_follow_the_composition(frames):
    """Without ``--composition`` the experts are merged for the simulated
    atoms; ``dynamic`` merges them again when the composition changes (here:
    five atoms change species), each time equal to the MoLE model."""
    import copy

    model, _ = _model(frames, **VARIANTS["mole"])
    changed = copy.deepcopy(frames[0])
    changed["species"] = ["Cr"] * 5 + list(changed["species"][5:])
    assert changed["species"].count("Cr") != list(frames[0]["species"]).count("Cr")
    for comp in (None, "dynamic"):
        mm = MIRAPLammps(model, dtype=F64, composition=comp)
        for k, fr in enumerate((frames[0], changed)):
            dom = Domain(fr, TYPES, 2 * mm.rcutfac)
            mm.compute_forces(dom)
            if comp is None and k == 1:
                break                                  # (auto: merged once, at the first step)
            st = build_store([fr], model.cfg, torch.device("cpu"), F64)
            geom = geometry_args(st.collate([0]))
            _, f_ref, _ = energy_forces_virial(model, lambda rr, ra: model(rr, ra, *geom[2:]), *geom,
                                               create_graph=False)
            torch.testing.assert_close(torch.as_tensor(dom.forces()), f_ref.detach(), atol=1e-9, rtol=1e-9)
            counts = torch.bincount(torch.tensor([TYPES.index(s) for s in fr["species"]]), minlength=3)
            assert torch.equal(mm._merged_for, counts.double())


def test_command_line(frames, tmp_path):
    """The file written by ``mirap lammps_mliap`` names the class by
    its module (run as __main__, the class would be __main__.MIRAPLammps,
    which LAMMPS' Python cannot find)."""
    import os
    import subprocess
    import sys

    from mirap.train import save_checkpoint

    model, _ = _model(frames, **VARIANTS["local_zbl"])
    save_checkpoint(str(tmp_path / "m.pt"), model, {})
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env = dict(os.environ, PYTHONPATH=root + os.pathsep + os.environ.get("PYTHONPATH", ""))
    subprocess.run([sys.executable, "-m", "mirap.lammps_mliap", str(tmp_path / "m.pt"), str(tmp_path / "x.pt"),
                    "--dtype", "float64"], check=True, env=env, cwd=str(tmp_path), capture_output=True)
    mm = torch.load(tmp_path / "x.pt", weights_only=False)
    assert type(mm).__module__ == "mirap.lammps_mliap" and isinstance(mm, MIRAPLammps) and mm.compile
    subprocess.run([sys.executable, "-m", "mirap.lammps_mliap", str(tmp_path / "m.pt"), str(tmp_path / "y.pt"),
                    "--no-compile"], check=True, env=env, cwd=str(tmp_path), capture_output=True)
    assert not torch.load(tmp_path / "y.pt", weights_only=False).compile
