# Copyright 2025 Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""The ASE calculators (mirap/calculator.py) as an interface: forces and stress
are the derivatives of the energy, the per-atom virials are the centroid form
of the site energies, the results equal the model's, descriptors,
the errors for structures without a cell or with elements the model lacks, and
the argument checks of the MD calculator."""

import numpy as np
import pytest
import torch

ase = pytest.importorskip("ase")
from ase import Atoms                                       # noqa: E402

from mirap.calculator import MIRAPCalculator, MIRAPMDCalculator, search_pairs   # noqa: E402
from mirap.common.data import build_neighbor_list_np     # noqa: E402
import md_models                                            # noqa: E402
from mirap.descriptor import features                       # noqa: E402
from mirap.model import MIRAPConfig, MIRAPModel             # noqa: E402
from mirap.train import EFV, build_store, load_model, save_checkpoint   # noqa: E402

F64 = torch.float64
TYPES = ["Cr", "Co", "Ni"]
CFG = dict(type_names=TYPES, cutoff_radial=5.0, cutoff_angular=4.0, widths=[8, 4, 3],
           n_basis=6, neurons=[16], type_embedding_dim=4, zbl=2.0)


def _model(**kw):
    torch.manual_seed(0)
    m = MIRAPModel(MIRAPConfig(**{**CFG, **kw}), dtype=F64)
    g = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for name, p in m.named_parameters():
            if name in ("w_out", "lin_w") or "expert" in name:
                p.add_(0.2 * torch.randn(p.shape, generator=g, dtype=p.dtype))
        m.e_ref.copy_(torch.tensor([-3.1, -2.7, -2.2], dtype=F64))
    return m


@pytest.fixture(scope="module")
def ckpt(tmp_path_factory):
    path = str(tmp_path_factory.mktemp("calc") / "m.pt")
    save_checkpoint(path, _model(), {})
    return path


def cell_atoms(seed=0, symbols="CrCoNiCr"):
    """Four rattled atoms in a cubic cell of 3.6 A."""
    rng = np.random.default_rng(seed)
    fcc = 3.6 * np.array([[0, 0, 0], [0, .5, .5], [.5, 0, .5], [.5, .5, 0]])
    return Atoms(symbols, positions=fcc + 0.08 * rng.standard_normal((4, 3)),
                 cell=3.6 * np.eye(3), pbc=True)


def energy(calc, atoms):
    a = atoms.copy()
    a.calc = calc
    return a.get_potential_energy()


def test_results_are_the_models(ckpt):
    atoms = cell_atoms()
    atoms.calc = MIRAPCalculator(ckpt, dtype=F64)
    model = load_model(ckpt, torch.device("cpu"), F64)
    frame = {"natoms": 4, "species": atoms.get_chemical_symbols(),
             "positions": atoms.get_positions(), "cell": np.asarray(atoms.get_cell())}
    ei, f, v = EFV(model)(build_store([frame], model.cfg, torch.device("cpu"), F64).collate([0]),
                          create_graph=False)
    e = atoms.calc.get_property("energies", atoms)
    np.testing.assert_allclose(e, ei.detach().numpy(), atol=1e-10)
    assert atoms.get_potential_energy() == pytest.approx(float(ei.detach().sum()), abs=1e-10)
    assert atoms.get_potential_energy() == pytest.approx(e.sum(), abs=1e-10)
    assert atoms.get_potential_energy(force_consistent=True) == atoms.get_potential_energy()
    np.testing.assert_allclose(atoms.get_forces(), f.detach().numpy(), atol=1e-10)
    w = v.detach().sum(0).reshape(3, 3).numpy()
    s = -w / atoms.get_volume()
    np.testing.assert_allclose(atoms.get_stress(), [s[0, 0], s[1, 1], s[2, 2], s[1, 2], s[0, 2], s[0, 1]],
                               atol=1e-10)


def test_forces_are_minus_the_energy_gradient(ckpt):
    calc = MIRAPCalculator(ckpt, dtype=F64)
    atoms = cell_atoms()
    atoms.calc = calc
    f = atoms.get_forces()
    h = 1e-5
    for i, k in ((0, 0), (1, 2), (3, 1)):
        up, dn = atoms.copy(), atoms.copy()
        up.positions[i, k] += h
        dn.positions[i, k] -= h
        assert f[i, k] == pytest.approx(-(energy(calc, up) - energy(calc, dn)) / (2 * h), abs=1e-7)
    assert np.abs(f).max() > 1e-3                   # (not a trivially zero check)
    np.testing.assert_allclose(f.sum(0), 0.0, atol=1e-9)


def test_stress_is_the_strain_derivative_of_the_energy(ckpt):
    """sigma_ab = (1 / V) dE / d eps_ab, tensile positive, Voigt xx yy zz yz xz xy."""
    calc = MIRAPCalculator(ckpt, dtype=F64)
    atoms = cell_atoms()
    atoms.calc = calc
    s = atoms.get_stress()
    h = 1e-5
    for (a, b), voigt in (((0, 0), 0), ((2, 2), 2), ((1, 2), 3), ((0, 1), 5)):
        eps = np.zeros((3, 3))
        eps[a, b] = eps[b, a] = h if a == b else h / 2      # (eps_ab = eps_ba = h / 2 : the shear strain h)
        up, dn = atoms.copy(), atoms.copy()
        up.set_cell(atoms.cell @ (np.eye(3) + eps), scale_atoms=True)
        dn.set_cell(atoms.cell @ (np.eye(3) - eps), scale_atoms=True)
        dedeps = (energy(calc, up) - energy(calc, dn)) / (2 * h)
        assert s[voigt] == pytest.approx(dedeps / atoms.get_volume(), abs=1e-7), voigt
    assert np.abs(s).max() > 1e-4


# per-atom virials: the local model, and one message layer on the angular list
# (scalar messages), on the radial list (l_max 2), with composition experts and the
# ZBL takeover over the nearest neighbours of the cluster
VIRIAL_MODELS = {
    "local": {},
    "mp_angular_list": dict(mp={"channels": 8, "l_max": 0, "n_basis": 6, "hidden": 8}),
    "mp_radial_list": dict(mp={"channels": 8, "l_max": 2, "cutoff": 4.6, "probe_ranks": [3, 2]}),
    "mp_mole_takeover": dict(mole_experts=3, zbl_takeover=[0.8, 1.0],
                             mp={"channels": 6, "l_max": 1, "probe_ranks": [2]}),
}


@pytest.fixture(scope="module", params=list(VIRIAL_MODELS))
def vckpt(request, tmp_path_factory):
    path = str(tmp_path_factory.mktemp("virials") / f"{request.param}.pt")
    save_checkpoint(path, _model(**VIRIAL_MODELS[request.param]), {})
    return path


def test_per_atom_virials_are_the_centroid_form_of_the_site_energies(vckpt):
    """W_j = sum_i (x_j - x_i) (x) F_j^(i), F_j^(i) = -dU_i/dx_j, from finite
    differences of the per-atom energies of a cluster in a large cell (no
    periodic images within the cutoffs; ZBL included). With a message layer
    U_i depends on atoms two pair distances away."""
    rng = np.random.default_rng(3)
    pos = 15.0 + np.array([[0, 0, 0], [2.3, 0.4, 0], [0.3, 2.4, 0.2], [0.1, 0.5, 2.5],
                           [2.4, 2.1, 0.6], [-1.5, 1.2, 1.4], [4.4, 0.9, 1.1], [-3.3, 2.0, 0.3]]) \
        + 0.1 * rng.standard_normal((8, 3))
    atoms = Atoms("CrCoNiCrNiCoCrNi", positions=pos, cell=30.0 * np.eye(3), pbc=True)
    calc = MIRAPCalculator(vckpt)
    atoms.calc = calc
    wi = calc.get_virials(atoms)
    n, h = len(atoms), 1e-4
    dU = np.zeros((n, n, 3))                  # dU_i / dx_j
    for j in range(n):
        for b in range(3):
            e = []
            for s in (1, -1):
                a = atoms.copy()
                a.positions[j, b] += s * h
                e.append(calc.get_potential_energies(a))
            dU[:, j, b] = (e[0] - e[1]) / (2 * h)
    ref = np.einsum("jia,ijb->jab", pos[:, None, :] - pos[None, :, :], -dU)
    assert np.abs(wi - ref).max() < 1e-6 and np.abs(wi).max() > 1.0    # (central differences: O(h^2))
    assert np.abs(wi - wi.transpose(0, 2, 1)).max() > 1e-3        # (not symmetric)
    np.testing.assert_allclose(wi.sum(0), -atoms.get_stress(voigt=False) * atoms.get_volume(), atol=1e-10)


def test_per_atom_virials_and_stresses_add_up(vckpt):
    atoms = cell_atoms(seed=4)
    calc = MIRAPCalculator(vckpt)
    atoms.calc = calc
    wi = calc.get_virials(atoms)
    vol = atoms.get_volume()
    stress = atoms.get_stress(voigt=False)
    np.testing.assert_allclose(wi.sum(0), -stress * vol, atol=1e-10)
    si = atoms.get_stresses()
    assert si.shape == (4, 6)
    np.testing.assert_allclose(si.sum(0), atoms.get_stress(), atol=1e-12)
    sym = -0.5 * (wi + wi.transpose(0, 2, 1)) / vol
    np.testing.assert_allclose(si[:, [0, 1, 2, 3, 4, 5]],
                               sym[:, [0, 1, 2, 1, 0, 0], [0, 1, 2, 2, 2, 1]], atol=1e-14)


def test_per_atom_virials_are_those_of_a_supercell(vckpt):
    """The periodic images: every copy of an atom in a 2x1x1 supercell has its virial."""
    atoms = cell_atoms(seed=5)
    calc = MIRAPCalculator(vckpt)
    wi = calc.get_virials(atoms)
    w2 = calc.get_virials(atoms.repeat((2, 1, 1)))
    np.testing.assert_allclose(w2, np.concatenate([wi, wi]), atol=1e-10)


@pytest.mark.parametrize("kw", [
    dict(mp={"layers": [{"channels": 6, "l_max": 1}, {"channels": 6, "l_max": 0}]}),
    dict(xnet=dict(channels=8, l_max=1, layers=1, radial_hidden=8, type_dim=4, heads=2, ffn_mult=2))],
    ids=["two_message_layers", "x"])
def test_per_atom_virials_of_deeper_models_are_refused(tmp_path, kw):
    path = str(tmp_path / "deep.pt")
    save_checkpoint(path, _model(**kw), {})
    calc = MIRAPCalculator(path)
    atoms = cell_atoms()
    atoms.calc = calc
    assert np.isfinite(atoms.get_stress()).all()
    with pytest.raises(NotImplementedError, match="more than one message layer"):
        calc.get_virials(atoms)
    with pytest.raises(NotImplementedError, match="more than one message layer"):
        atoms.get_stresses()


def test_results_follow_the_atoms(ckpt):
    """Moving an atom or changing the cell recomputes; the same structure is served from the results."""
    calc = MIRAPCalculator(ckpt, dtype=F64)
    atoms = cell_atoms()
    atoms.calc = calc
    e0 = atoms.get_potential_energy()
    assert atoms.get_potential_energy() == e0
    atoms.positions[0, 0] += 0.1
    assert atoms.get_potential_energy() != e0
    e1 = atoms.get_potential_energy()
    atoms.set_cell(1.01 * atoms.cell, scale_atoms=True)
    assert atoms.get_potential_energy() != e1


def test_descriptors(ckpt):
    calc = MIRAPCalculator(ckpt, dtype=F64)
    atoms = cell_atoms()
    model = load_model(ckpt, torch.device("cpu"), F64)
    frame = {"natoms": 4, "species": atoms.get_chemical_symbols(),
             "positions": atoms.get_positions(), "cell": np.asarray(atoms.get_cell())}
    batch = build_store([frame], model.cfg, torch.device("cpu"), F64).collate([0])
    x, h = (t.numpy() for t in features(model, batch))
    d_fit, d_last = calc.get_descriptors(atoms), calc.get_descriptors(atoms, "last")
    np.testing.assert_allclose(d_fit, x, atol=1e-10)
    np.testing.assert_allclose(d_last, h, atol=1e-10)
    assert d_fit.shape[0] == d_last.shape[0] == 4 and d_fit.shape[1] != d_last.shape[1]
    # permuting the atoms permutes the rows; a rigid translation changes nothing
    perm = [2, 0, 3, 1]
    moved = atoms[perm]
    moved.translate([0.3, -0.2, 0.7])
    np.testing.assert_allclose(calc.get_descriptors(moved), d_fit[perm], atol=1e-9)
    with pytest.raises(ValueError, match="level 'mid': one of"):
        calc.get_descriptors(atoms, "mid")


@pytest.mark.parametrize("make", [MIRAPCalculator, MIRAPMDCalculator])
def test_structures_without_a_cell_are_refused(ckpt, make):
    atoms = Atoms("CrNi", positions=[[0, 0, 0], [2.4, 0, 0]])
    atoms.calc = make(ckpt, dtype=F64)
    with pytest.raises(ValueError, match="needs a cell"):
        atoms.get_potential_energy()
    if make is MIRAPCalculator:
        with pytest.raises(ValueError, match="needs a cell"):
            atoms.calc.get_descriptors(atoms)


def test_md_calculator_refuses_elements_the_model_lacks(ckpt):
    atoms = cell_atoms(symbols="CrCoFeNi")
    atoms.calc = MIRAPMDCalculator(ckpt, dtype=F64)
    with pytest.raises(ValueError, match=r"elements \['Fe'\] are not in the model"):
        atoms.get_potential_energy()


@pytest.mark.parametrize("kw,match", [
    (dict(cuda_graph=True), "cuda_graph needs a CUDA device"),
    (dict(compile=True), "compile needs a CUDA device"),
    (dict(compile="yes"), "compile must be True, False or 'auto'"),
])
def test_md_calculator_argument_checks(ckpt, kw, match):
    with pytest.raises(ValueError, match=match):
        MIRAPMDCalculator(ckpt, device="cpu", **kw)


def test_md_calculator_on_the_cpu_is_eager(ckpt):
    calc = MIRAPMDCalculator(ckpt, device="cpu", compile="auto")
    assert calc.compile is False and calc.cuda_graph is False and calc.dtype == torch.float32
    assert calc.rc == 5.0 and calc.skin == 1.0 and calc.stats == dict(calls=0, builds=0, captures=0)


def test_md_calculator_takes_a_model_object(ckpt):
    atoms = cell_atoms()
    ref = MIRAPCalculator(ckpt, dtype=F64)
    md = MIRAPMDCalculator(load_model(ckpt, torch.device("cpu"), F64), dtype=F64)
    atoms.calc = md
    assert atoms.get_potential_energy() == pytest.approx(energy(ref, atoms), abs=1e-9)
    ref_atoms = atoms.copy()
    ref_atoms.calc = ref
    np.testing.assert_allclose(atoms.get_forces(), ref_atoms.get_forces(), atol=1e-9)
    assert md.stats == dict(calls=1, builds=1, captures=0)


def test_md_calculator_with_unmerged_experts_equals_the_merged(tmp_path):
    """merge_experts=False feeds the composition to the experts; the merged model is the same function."""
    path = str(tmp_path / "mole.pt")
    save_checkpoint(path, _model(mole_experts=3), {})
    atoms = cell_atoms()
    out = {}
    for merge in (True, False):
        calc = MIRAPMDCalculator(path, dtype=F64, merge_experts=merge)
        a = atoms.copy()
        a.calc = calc
        out[merge] = (a.get_potential_energy(), a.get_forces(), a.get_stress())
    assert calc.model.uses_composition                    # the unmerged calculator keeps its experts
    assert out[True][0] == pytest.approx(out[False][0], abs=1e-9)
    np.testing.assert_allclose(out[True][1], out[False][1], atol=1e-9)
    np.testing.assert_allclose(out[True][2], out[False][2], atol=1e-9)
    ref = MIRAPCalculator(path, dtype=F64)
    assert out[True][0] == pytest.approx(energy(ref, atoms), abs=1e-9)


@pytest.mark.parametrize("n,factor,cap", [(1, 1.25, 64), (64, 1.0, 64), (65, 1.0, 128), (100, 1.25, 128),
                                          (1000, 1.25, 1280)])
def test_graph_buffers_are_multiples_of_64(n, factor, cap):
    assert MIRAPMDCalculator._capacity(n, factor) == cap


def test_md_calculator_does_not_hide_errors_of_the_eager_path(ckpt):
    atoms = cell_atoms()
    atoms.calc = MIRAPMDCalculator(ckpt, dtype=F64)
    atoms.get_potential_energy()
    with pytest.raises(RuntimeError, match="boom"):
        atoms.calc._fall_back(RuntimeError("boom"))


def test_search_pairs_matches_the_numpy_builder():
    """The device pair search of the MD calculator finds the numpy builder's pairs, in its order,
    for unwrapped positions and with the candidates split into small chunks."""
    ss = md_models.structures(seed=5)
    pos = torch.tensor(np.concatenate([a.get_positions() + 7.0 for a in ss]))   # unwrapped
    cell = torch.tensor(np.stack([np.asarray(a.cell) for a in ss]))
    nat = torch.tensor([len(a) for a in ss])
    sidx = torch.repeat_interleave(torch.arange(len(ss)), nat)
    for budget in (50, 1 << 20):
        pi, pj, sh, wrap, _ = search_pairs(pos, cell, nat, 4.7, max_triples=budget)
        pw = pos - torch.einsum("nj,nji->ni", wrap, cell[sidx])
        rij = pw[pj] + torch.einsum("pj,pji->pi", sh, cell[sidx[pi]]) - pw[pi]
        o = 0
        for a in ss:
            ri, rj, rr = build_neighbor_list_np(a.get_positions() + 7.0, np.asarray(a.cell), 4.7)
            m = (pi >= o) & (pi < o + len(a))
            assert np.array_equal(pi[m].numpy() - o, ri) and np.array_equal(pj[m].numpy() - o, rj)
            assert np.abs(rij[m].numpy() - rr).max() < 1e-12
            o += len(a)
