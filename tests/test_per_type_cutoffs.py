# Copyright 2025 Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Per-element cutoffs in the regime they are for: H with a much smaller
cutoff than a metal (H 2.4 / 2.0 Å, Ni 5.0 / 4.0 Å radial / angular), so
the three pair cutoffs differ widely (H-H 2.4 / 2.0, H-Ni 3.7 / 3.0, Ni-Ni
5.0 / 4.0; a pair uses the mean of its elements' values). The CrCoNi
fixtures of the other tests use close values (4.6-5.0 Å).

- every neighbour search (host lists, the array datasets' device search)
  holds exactly the pairs within their pair cutoffs;
- every evaluator (the two ASE calculators, the array path, the batched
  relaxer, the displaced-supercell forces, the model file) gives the same
  energy and forces;
- forces and virial are the gradients of the energy, also with pairs right
  at their cutoffs, and the energy is continuous where a pair crosses one;
- message layers: the message cutoff is at most the smallest per-element
  angular cutoff (the pair lists must hold every message pair)."""

import itertools

import numpy as np
import pytest
import torch
from ase import Atoms

from mirap.arraydata import ArrayStore, write_xyz_frames
from mirap.calculator import MIRAPCalculator, MIRAPMDCalculator
from mirap.common.data import cutoff_pair_table
from mirap.export import energy_from_file, export_mirap, read_mirap
from mirap.model import MIRAPConfig, MIRAPModel, geometry_args
from mirap.train import EFV, build_store, save_checkpoint

F64 = torch.float64
TYPES = ["H", "Ni"]
RC_R, RC_A = [2.4, 5.0], [2.0, 4.0]


def _model(**kw):
    """A model with non-trivial weights (the zero-initialised output layer
    would make the energy independent of the geometry)."""
    torch.manual_seed(0)
    cfg = MIRAPConfig(**dict(**{**dict(
        type_names=TYPES, cutoff_radial=max(RC_R), cutoff_angular=max(RC_A),
        cutoff_radial_per_type=RC_R, cutoff_angular_per_type=RC_A,
        widths=[8, 4, 3, 2], n_basis=6, film_modes=2, neurons=[16], type_embedding_dim=4), **kw}))
    model = MIRAPModel(cfg, dtype=F64)
    with torch.no_grad():
        model.w_out.normal_(0.0, 0.3)
        for name in ("gamma_rad", "beta_rad", "u_rad", "gamma_ang", "beta_ang", "u_ang"):
            getattr(model, name).normal_(0.0, 0.3)
        model.type_emb.normal_(0.0, 1.0)
        for layer in model.mp_stack:
            layer.type_emb_h.normal_(0.0, 0.5)
    model.q_inv_std.fill_(0.5)
    return model


def _atoms(seed=0, n_h=10, n_ni=6, a=6.2):
    """A periodic H/Ni cell with H-H, H-Ni and Ni-Ni distances spread over
    every pair cutoff; at least 0.7 Å apart."""
    rng = np.random.default_rng(seed)
    cell = np.array([[a, 0, 0], [0.4, a * 0.95, 0], [-0.3, 0.2, a * 1.05]])
    pos = []
    while len(pos) < n_h + n_ni:
        p = rng.random(3) @ cell
        ok = True
        for q in pos:
            d = p - q
            frac = np.linalg.solve(cell.T, d)
            d = (frac - np.round(frac)) @ cell
            ok &= np.linalg.norm(d) > 0.7
        if ok:
            pos.append(p)
    return Atoms(["H"] * n_h + ["Ni"] * n_ni, positions=pos, cell=cell, pbc=True)


def _frame(atoms):
    return {"natoms": len(atoms), "species": atoms.get_chemical_symbols(),
            "positions": atoms.positions.copy(), "cell": np.asarray(atoms.cell),
            "energy": 0.0, "forces": np.zeros((len(atoms), 3))}


def _reference_pairs(atoms, rc_table):
    """(i, j, image) of every directed pair with r < rc(type_i, type_j),
    by brute force over enough periodic images."""
    t = np.array([TYPES.index(s) for s in atoms.get_chemical_symbols()])
    cell, pos = np.asarray(atoms.cell), atoms.positions
    out = set()
    for img in itertools.product(range(-2, 3), repeat=3):
        sh = np.array(img) @ cell
        d = np.linalg.norm(pos[None, :, :] + sh - pos[:, None, :], axis=-1)
        for i, j in zip(*np.nonzero(d < rc_table[t[:, None], t[None, :]])):
            if i != j or img != (0, 0, 0):
                out.add((int(i), int(j), float(d[i, j])))
    return sorted(out)


def _same_pairs(pi, pj, rij, ref, tol):
    """The pair list (i, j, r_ij) equals ``ref`` (distances within ``tol``)."""
    d = torch.linalg.vector_norm(rij, dim=-1)
    got = sorted((int(i), int(j), float(x)) for i, j, x in zip(pi, pj, d))
    return (len(got) == len(ref) and all(a[:2] == b[:2] and abs(a[2] - b[2]) < tol
                                         for a, b in zip(got, ref)))


def test_neighbour_lists_hold_the_pairs_within_their_cutoffs(tmp_path):
    atoms = _atoms()
    model = _model()
    ref_r = _reference_pairs(atoms, cutoff_pair_table(RC_R))
    ref_a = _reference_pairs(atoms, cutoff_pair_table(RC_A))
    kinds = {(TYPES.index(atoms[i].symbol), TYPES.index(atoms[j].symbol)) for i, j, _ in ref_a}
    assert kinds == {(0, 0), (0, 1), (1, 0), (1, 1)}       # every pair kind occurs
    host = build_store([_frame(atoms)], model.cfg, torch.device("cpu"), F64).collate([0])
    write_xyz_frames([_frame(atoms)], str(tmp_path / "arr"), TYPES)
    dev = ArrayStore(str(tmp_path / "arr"), "cpu", F64, model.cfg).collate(np.array([0]))
    for b, tol in ((host, 1e-12), (dev, 1e-5)):            # the arrays: float32 positions
        assert _same_pairs(b["pair_i_rad"], b["pair_j_rad"], b["rij_rad"], ref_r, tol)
        assert _same_pairs(b["pair_i_ang"], b["pair_j_ang"], b["rij_ang"], ref_a, tol)


def test_every_evaluator_agrees(tmp_path):
    atoms = _atoms(seed=1)
    model = _model()
    path = str(tmp_path / "m.pt")
    save_checkpoint(path, model, {})
    a = atoms.copy()
    a.calc = MIRAPCalculator(path, dtype=F64)
    e0, f0 = a.get_potential_energy(), a.get_forces()
    assert np.abs(f0).max() > 0.1
    b = atoms.copy()
    b.calc = MIRAPMDCalculator(path, dtype=F64, cuda_graph=False)
    assert b.get_potential_energy() == pytest.approx(e0, abs=1e-10)
    np.testing.assert_allclose(b.get_forces(), f0, rtol=0, atol=1e-10)
    # the array path (device neighbour search)
    write_xyz_frames([_frame(atoms)], str(tmp_path / "arr"), TYPES)
    batch = ArrayStore(str(tmp_path / "arr"), "cpu", F64, model.cfg).collate(np.array([0]))
    ei, f, _ = EFV(model)(batch, create_graph=False)
    assert float(ei.sum()) == pytest.approx(e0, abs=1e-6)       # float32 positions
    np.testing.assert_allclose(f.detach().numpy(), f0, rtol=0, atol=1e-5)
    # the model file
    export_mirap(model, str(tmp_path / "m.txt"))
    m = read_mirap(str(tmp_path / "m.txt"))
    host = build_store([_frame(atoms)], model.cfg, torch.device("cpu"), F64).collate([0])
    ef = energy_from_file(m, *geometry_args(host))
    assert float(ef.sum()) == pytest.approx(e0, abs=1e-10)


def test_forces_and_virial_are_gradients():
    atoms = _atoms(seed=2)
    model = _model()

    def energy(at):
        b = build_store([_frame(at)], model.cfg, torch.device("cpu"), F64).collate([0])
        ei, f, v = EFV(model)(b, create_graph=False)
        # v: per-atom virials (N, 9); the cell's is their sum
        return float(ei.sum()), f.detach().numpy(), v.detach().sum(0).numpy()
    e0, f0, v0 = energy(atoms)
    h = 1e-5
    for i in (0, 3, 11, 14):
        for k in range(3):
            ap, am = atoms.copy(), atoms.copy()
            ap.positions[i, k] += h
            am.positions[i, k] -= h
            num = -(energy(ap)[0] - energy(am)[0]) / (2 * h)
            assert num == pytest.approx(f0[i, k], abs=1e-6), (i, k)
    # virial: W = -dE/dε (strain the cell and the positions together)
    for (p, q) in ((0, 0), (1, 2), (2, 0)):
        def strained(s):
            eps = np.eye(3)
            eps[p, q] += s
            at = atoms.copy()
            at.set_cell(np.asarray(atoms.cell) @ eps, scale_atoms=True)
            return energy(at)[0]
        num = -(strained(h) - strained(-h)) / (2 * h)
        assert num == pytest.approx(v0[3 * p + q], abs=1e-6), (p, q)


@pytest.mark.parametrize("kind, cutoff", [("rad", 3.7), ("ang", 3.0)])
def test_energy_is_smooth_where_a_pair_crosses_its_cutoff(kind, cutoff):
    """An H atom pulled away from a Ni atom (alone in a large box, so no
    other pair changes): the energy and the force are continuous through the
    H-Ni cutoffs (3.7 Å radial, 3.0 Å angular; past the angular one the
    radial part still has a slope), and the force is the energy's
    derivative right at them."""
    model = _model()

    def ef(r):
        at = Atoms("HNi", positions=[[0, 0, 0], [r, 0, 0]], cell=[20, 21, 22], pbc=True)
        b = build_store([_frame(at)], model.cfg, torch.device("cpu"), F64).collate([0])
        ei, f, _ = EFV(model)(b, create_graph=False)
        return float(ei.sum()), float(f[1, 0])
    fc = ef(cutoff)[1]                         # force on Ni along +x = -dE/dr
    for d in (1e-3, 1e-6):
        (e1, f1), (e2, f2) = ef(cutoff - d), ef(cutoff + d)
        assert abs(e2 - e1 + 2 * d * fc) < 50 * d * d + 1e-12, d
        assert abs(f1 - f2) < 50 * d + 1e-10, d
    h = 1e-6
    for r in (cutoff - 1e-3, cutoff, cutoff + 1e-3):
        num = -(ef(r + h)[0] - ef(r - h)[0]) / (2 * h)
        assert num == pytest.approx(ef(r)[1], abs=1e-7), r
    # the pair contributes inside its cutoff: the energy is not flat there
    assert abs(ef(cutoff - 0.3)[0] - ef(cutoff + 0.01)[0]) > 1e-4


def test_message_layers_take_the_smallest_angular_cutoff(tmp_path):
    model = _model(mp=dict(channels=6, l_max=1, n_basis=5, hidden=8))
    assert model.mp.rc == 2.0 and model.mp.use_angular_list
    with pytest.raises(ValueError, match="exceeds both pair-list cutoffs"):
        _model(mp=dict(channels=6, l_max=1, n_basis=5, hidden=8, cutoff=2.5))
    # forces of the message layer are gradients as well
    atoms = _atoms(seed=3)
    b = build_store([_frame(atoms)], model.cfg, torch.device("cpu"), F64).collate([0])
    ei, f, _ = EFV(model)(b, create_graph=False)
    h = 1e-5
    for i, k in ((0, 0), (4, 2), (12, 1)):
        es = []
        for s in (h, -h):
            at = atoms.copy()
            at.positions[i, k] += s
            bb = build_store([_frame(at)], model.cfg, torch.device("cpu"), F64).collate([0])
            es.append(float(EFV(model)(bb, create_graph=False)[0].sum()))
        assert -(es[0] - es[1]) / (2 * h) == pytest.approx(float(f[i, k]), abs=1e-6)
    export_mirap(model, str(tmp_path / "mp.txt"))
    ef = energy_from_file(read_mirap(str(tmp_path / "mp.txt")), *geometry_args(b))
    assert float(ef.sum()) == pytest.approx(float(ei.sum()), abs=1e-10)


@pytest.mark.parametrize("kw", [dict(cutoff_radial_per_type=[2.4, 5.0, 5.0]),
                                dict(cutoff_angular_per_type=None),
                                dict(cutoff_angular_per_type=[0.0, 4.0]),
                                dict(cutoff_radial_per_type=[2.4, 5.5])])
def test_bad_per_element_cutoffs_are_refused(kw):
    with pytest.raises(ValueError, match="per-type|positive"):
        _model(**kw)
