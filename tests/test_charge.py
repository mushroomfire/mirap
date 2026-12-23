# Copyright 2025 Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Models with the total charge of the cell as an input (mirap/charge.py): the
Ewald sum, the charge states, forces and virial, the data and training."""

import itertools
import math

import numpy as np
import pytest
import torch

from mirap import charge as charge_module
from mirap.arraydata import ArrayStore, merge_array_dirs, write_xyz_frames
from mirap.charge import (ChargeInput, ChargeModel, Coupling, _Search, charge_energies, coulomb_matrix, host_deficit,
                          integer_states)
from mirap.charge_defects import defect_free_energy
from mirap.common.constants import K_C_SP
from mirap.common.data import read_xyz
from mirap.model import MIRAPConfig, MIRAPModel
from mirap.train import EFV, TrainConfig, build_store, load_model, load_without_spin, train

F64 = torch.float64
CPU = torch.device("cpu")
TYPES = ["C", "N"]
MP = dict(channels=4, l_max=1, widths=[4, 2], probe_ranks=[2])
SPIN = dict(widths=[4, 2])
BASE = dict(type_names=TYPES, cutoff_radial=3.6, cutoff_angular=3.2, widths=[6, 3], n_basis=5, neurons=[12],
            type_embedding_dim=4)
VARIANTS = {
    "integer": dict(charge=dict(dielectric=5.0, neurons=[8])),
    "equilibrated": dict(charge=dict(method="equilibrated", dielectric=5.0, neurons=[8])),
    "embedding": dict(charge=dict(method="embedding")),
}


def rotation(seed):
    q, _ = np.linalg.qr(np.random.default_rng(seed).normal(size=(3, 3)))
    return q * np.sign(np.linalg.det(q))


def frame(seed, total=0, n=6, a=5.2):
    """Atoms on a distorted lattice, the first one N."""
    rng = np.random.default_rng(seed)
    grid = np.array(list(itertools.product([0, 1], repeat=3)))[:n]
    return {"natoms": n, "species": ["N"] + ["C"] * (n - 1), "charge": float(total),
            "positions": grid * a / 2 + rng.normal(scale=0.2, size=(n, 3)) + 0.3,
            "cell": a * np.eye(3) + rng.normal(scale=0.1, size=(3, 3))}


def setup(seed=0, levels=0.6, dtype=F64, **kw):
    """A model with random weights; its levels close to each other, so that
    several charge states count."""
    torch.manual_seed(seed)
    cfg = MIRAPConfig.from_dict({**BASE, **kw})
    model = MIRAPModel(cfg, dtype=dtype)
    with torch.no_grad():
        model.w_out.normal_(0.0, 0.3)
        model.lin_w.normal_(0.0, 0.03)
        if model.charge is not None and not model.charge.embeds:
            model.charge.w_out.normal_(0.0, levels)
            model.charge.offset.copy_(torch.tensor([0.3, 0.3]))
            model.charge.kappa.normal_(0.0, 0.5)
            if model.charge.cc.method == "integer":
                model.charge.pair_c.normal_(0.0, 0.3)
    model.calibrate([collate(model, [frame(s) for s in range(4)])])
    return model


def collate(model, frames):
    store = build_store(frames, model.cfg, CPU, model.dtype)
    return store.collate(list(range(store.n)))


def efv_of(model, *frames):
    return [x.detach().numpy() for x in EFV(model)(collate(model, frames), create_graph=False)]


# ---------------------------------------------------------------------------
# Ewald sum

def test_the_ewald_sum_gives_the_known_lattice_energies():
    a, width = 5.64, 0.25                                           # the Gaussians do not overlap
    itself = K_C_SP / (2.0 * math.sqrt(math.pi) * width)
    # rock salt: 1.7475645946 k / r per ion pair
    x = torch.tensor(list(itertools.product([0, 1], repeat=3)), dtype=F64) * a / 2
    q = torch.tensor([1.0 - 2.0 * (sum(p) % 2) for p in itertools.product([0, 1], repeat=3)], dtype=F64)
    e = 0.5 * q @ coulomb_matrix(x, a * torch.eye(3, dtype=F64), width) @ q
    assert float(e) == pytest.approx(-4 * 1.7475645946 * K_C_SP / (a / 2), rel=1e-8)
    # one charge in a neutralising background, simple cubic: -2.837297 k / (2 L), and the term of the
    # Gaussian's extent; divided by the dielectric constant
    for edge in (6.0, 12.0, 40.0):
        j = coulomb_matrix(torch.zeros(1, 3, dtype=F64), edge * torch.eye(3, dtype=F64), width, 5.7)
        ref = (-2.8372974795 * K_C_SP / edge + 4.0 * math.pi * K_C_SP * width ** 2 / edge ** 3) / 5.7
        assert float(j[0, 0]) == pytest.approx(ref, rel=1e-8)
    assert itself > 0


def test_the_ewald_sum_does_not_depend_on_the_choice_of_the_cell():
    rng = np.random.default_rng(3)
    cell = torch.tensor(np.diag([5.0, 6.0, 9.0]) + rng.normal(scale=0.5, size=(3, 3)))
    x = torch.tensor(rng.uniform(0, 6, size=(5, 3)))
    j = coulomb_matrix(x, cell, 0.8)
    skew = torch.tensor([[1.0, 1, 0], [0, 1, 0], [0, -1, 1]], dtype=F64) @ cell
    moved = x + torch.tensor(rng.integers(-2, 3, size=(5, 3)).astype(float)) @ cell
    torch.testing.assert_close(coulomb_matrix(moved, skew, 0.8), j, rtol=0, atol=1e-7)
    # a supercell of a neutral arrangement has its energy per cell; the wide Gaussian needs no real-space part
    q = torch.tensor([1.0, -1, 1, 0, -1], dtype=F64)
    for width in (0.8, 1.5):
        e = 0.5 * q @ coulomb_matrix(x, cell, width) @ q - 0.5 * (q @ q) * -K_C_SP / (math.sqrt(math.pi) * width)
        big = torch.cat([x, x + cell[2]])
        q2 = q.repeat(2)
        c2 = cell * torch.tensor([[1.0], [1.0], [2.0]], dtype=F64)
        e2 = 0.5 * q2 @ coulomb_matrix(big, c2, width) @ q2 + 0.5 * (q2 @ q2) * K_C_SP / (math.sqrt(math.pi) * width)
        assert float(e2) == pytest.approx(2 * float(e), abs=1e-7)
    # far apart in a large cell: k / r
    far = coulomb_matrix(torch.tensor([[0.0, 0, 0], [8.0, 0, 0]], dtype=F64), 400 * torch.eye(3, dtype=F64), 1.0)
    assert float(far[0, 1] - far[0, 0]) == pytest.approx(K_C_SP / 8.0, rel=1e-3)


# ---------------------------------------------------------------------------
# Charge states

def all_states(i, b, j, total, kt):
    """Every charge state by enumeration, with its energy."""
    s = torch.tensor([p for p in itertools.product((-1.0, 0.0, 1.0), repeat=len(i)) if sum(p) == total], dtype=F64)
    e = (s > 0).double() @ i + (s < 0).double() @ b + 0.5 * ((s @ j) * s).sum(1)
    order = e.argsort()
    return s[order], e[order]


@pytest.mark.parametrize("total", [0, 1, -2])
def test_the_search_finds_the_charge_states_of_the_enumeration(total):
    rng = np.random.default_rng(total + 5)
    kt = 0.05
    for trial in range(12):
        x = torch.tensor(rng.uniform(0, 8, size=(7, 3)))
        j = coulomb_matrix(x, 8.0 * torch.eye(3, dtype=F64), 1.0, 4.0)
        i, b = (torch.tensor(rng.normal(0.5, 0.8, size=7)) for _ in range(2))
        _, e = all_states(i, b, j, total, kt)
        ref = -kt * torch.logsumexp(-e / kt, 0)
        s = integer_states(i, b, j, total, kt)
        es = (s > 0).double() @ i + (s < 0).double() @ b + 0.5 * ((s @ j) * s).sum(1)
        assert (s.sum(1) == total).all() and torch.unique(s, dim=0).shape[0] == s.shape[0]
        assert float(-kt * torch.logsumexp(-es / kt, 0)) == pytest.approx(float(ref), abs=1e-7), trial


def test_the_columns_of_the_ewald_matrix():
    rng = np.random.default_rng(4)
    cell = torch.tensor(np.diag([5.0, 6.0, 9.0]) + rng.normal(scale=0.5, size=(3, 3)))
    x, at = torch.tensor(rng.uniform(0, 6, size=(7, 3))), torch.tensor([5, 0, 3])
    for width in (0.8, 1.5):
        torch.testing.assert_close(coulomb_matrix(x, cell, width, columns=at), coulomb_matrix(x, cell, width)[:, at],
                                   rtol=0, atol=1e-12)


def pairs_of_defects(m, sites, repulsion=2.0):
    """m donors (1 eV) and m acceptors (-3 eV) of ``sites`` equal atoms, which
    do not interact but for the ``repulsion`` of two electrons on one acceptor."""
    n = m * (1 + sites)
    i, b = torch.full((n,), 9.0, dtype=F64), torch.full((n,), -3.0, dtype=F64)
    i[:m], b[:m] = 1.0, 9.0
    j = torch.zeros(n, n, dtype=F64)
    for k in range(m):
        at = slice(m + sites * k, m + sites * (k + 1))
        j[at, at] = repulsion
    return i, b, j.fill_diagonal_(0.0)


def free_energy(i, b, j, total, kt=0.05):
    s = integer_states(i, b, j, total, kt)
    es = (s > 0).double() @ i + (s < 0).double() @ b + 0.5 * ((s @ j) * s).sum(1)
    return float(-kt * torch.logsumexp(-es / kt, 0))


def test_the_energy_is_extensive_in_independent_pairs_of_defects():
    for m in (1, 2, 13):
        assert free_energy(*pairs_of_defects(m, 1), 0) == pytest.approx(-2.0 * m, abs=1e-9)
    for m in (1, 2, 3):                                             # 4^m states
        assert free_energy(*pairs_of_defects(m, 4), 0) == pytest.approx(-m * (2.0 + 0.05 * math.log(4)), abs=1e-9)


def test_no_limit_of_the_search_is_reached_silently(monkeypatch):
    monkeypatch.setattr(charge_module, "MAX_PAIRS", 3)
    assert free_energy(*pairs_of_defects(3, 1), 0) == pytest.approx(-6.0)
    with pytest.raises(RuntimeError, match="MAX_PAIRS = 3"):
        free_energy(*pairs_of_defects(4, 1), 0)
    monkeypatch.setattr(charge_module, "MAX_STATES", 32)
    with pytest.warns(UserWarning, match="MAX_STATES = 32"):
        free_energy(*pairs_of_defects(3, 4), 0)
    monkeypatch.setattr(charge_module, "MAX_SITES", 16)
    i = torch.full((40,), 1.0, dtype=F64)
    with pytest.warns(UserWarning, match="MAX_SITES = 16"):          # a hole of the bulk
        free_energy(i, i + 8.0, torch.zeros(40, 40, dtype=F64), 1)


def test_the_choice_of_the_sites_sees_the_potential_of_the_charges(monkeypatch):
    """An acceptor takes an electron from atom 35 beside it, whose level alone
    is above those of 30 others."""
    monkeypatch.setattr(charge_module, "MAX_SITES", 16)
    i, b = torch.full((40,), 1.0, dtype=F64), torch.full((40,), 9.0, dtype=F64)
    i[:30], b[-1], b[:15] = 0.9, -3.0, 8.0
    j = torch.zeros(40, 40, dtype=F64)
    j[35, -1] = j[-1, 35] = 1.0
    s = integer_states(i, b, j, 0, 0.05)
    assert s[0, 35] == 1 and s[0, -1] == -1 and int(s[0].abs().sum()) == 2


def solve(levels, x, edge, total, method="integer", **kw):
    """(energy, charges) of given levels (n, 2)."""
    cfg = MIRAPConfig.from_dict({**BASE, "charge": dict(method=method, dielectric=5.0, **kw)})
    c = ChargeModel(MIRAPModel(cfg).charge.cc, 2, 1, 1, F64)
    lv, h = torch.tensor(levels, dtype=F64), torch.zeros(len(levels), 64, dtype=F64)
    args = (torch.tensor(x, dtype=F64), edge * torch.eye(3, dtype=F64), total)
    e, q = c._integer(lv, h, *args) if method == "integer" else c._equilibrated(lv, *args)
    return float(e.detach().sum()), q.detach().numpy()


def test_whole_electrons_move_between_distant_defects():
    """A donor and an acceptor 15 Å apart in a cell of total charge 0: whole
    charges for a level difference of either sign; equilibrated charges are
    fractions."""
    x = [[0.0, 0, 0], [15.0, 0, 0], [5.0, 5, 5]]
    for gain, charge in ((-0.6, 1.0), (0.6, 0.0)):
        levels = [[2.0 + gain, 9.0], [9.0, -2.0], [5.0, 5.0]]
        e, q = solve(levels, x, 30.0, 0.0)
        np.testing.assert_allclose(q, [charge, -charge, 0.0], atol=5e-3)
        assert e == pytest.approx(charge * gain, abs=0.3)
    chi = [[2.0, 0.0], [0.0, 0.0], [1.0, 0.0]]
    _, q = solve(chi, x, 30.0, 0.0, "equilibrated")
    assert 0.05 < q[1] < 0.6 and q.sum() == pytest.approx(0.0, abs=1e-12)


def test_equal_sites_share_an_electron_without_repelling_it():
    """One electron on the four equal sites of a tetrahedron: a quarter on
    each, the energy of one site less kT ln 4."""
    x = 1.5 * np.array([[1.0, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]])
    levels = [[9.0, -1.0]] * 4
    e, q = solve(levels, x, 12.0, -1.0)
    np.testing.assert_allclose(q, -0.25, atol=1e-9)
    e1, _ = solve(levels[:1], x[:1], 12.0, -1.0)
    assert e == pytest.approx(e1 - 0.05 * math.log(4), abs=1e-9)


def charge_part(features, types=2, **kw):
    """A charge part alone, on given features."""
    torch.manual_seed(1)
    cc = MIRAPModel(MIRAPConfig.from_dict({**BASE, "charge": dict(dielectric=5.7, neurons=[16], **kw)})).charge.cc
    return ChargeModel(cc, types, features, features, F64)


def fit(part, frames, steps=150):
    """``part`` on ``frames`` (features, types, positions, cell, charge, energy); the errors (eV)."""
    opt = torch.optim.LBFGS(part.parameters(), max_iter=steps, history_size=30, line_search_fn="strong_wolfe",
                            tolerance_grad=1e-10, tolerance_change=1e-14)

    def errors(frames=frames):
        return torch.stack([energy_of(part, *f[:-1]) - f[-1] for f in frames])

    def closure():
        opt.zero_grad()
        loss = errors().square().mean()
        loss.backward()
        return loss
    opt.step(closure)
    return errors


def energy_of(part, h, types, x, cell, total):
    inp = ChargeInput(torch.tensor([float(total)], dtype=F64), x, cell.unsqueeze(0), [x.shape[0]])
    return part(torch.zeros(x.shape[0], dtype=F64), h, types, inp).sum()


def vacancy(size, total, edge=9.0):
    """Four atoms around a centre at the distance ``size``; one electron costs
    B, two more than 2 B by the Coulomb energy and 1.8 eV at 2.52 Å."""
    x = size / math.sqrt(3) * torch.tensor([[1.0, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], dtype=F64) + edge / 2
    cell = edge * torch.eye(3, dtype=F64)
    b = -3.0 + 0.8 * (size - 1.54)
    r = size * math.sqrt(8.0 / 3.0)
    j = coulomb_matrix(x, cell, 1.0, 5.7) + 1.8 * math.exp(-(r - 2.52) / 0.7) * (1.0 - torch.eye(4, dtype=F64))
    e = 0.0
    if total:
        states = [c for c in itertools.combinations(range(4), -total)]
        es = torch.stack([-total * b + 0.5 * j[list(c)][:, list(c)].sum() for c in states])
        e = -0.05 * torch.logsumexp(-es / 0.05, 0)
    h = torch.full((4, 1), size - 1.54, dtype=F64)
    return h, torch.zeros(4, dtype=torch.long), x, cell, total, torch.as_tensor(e, dtype=F64)


def test_the_repulsion_of_two_electrons_on_one_vacancy_is_learned():
    """Q = 0, -1, -2 of a defect with four equal atoms: with the Coulomb energy
    alone the second electron is too cheap, with the learned interaction of
    near charges all three charges are right."""
    sizes, new = np.linspace(1.4, 1.75, 4), (1.45, 1.6)
    err = {}
    for cutoff in (0.0, 4.5):
        part = charge_part(1, pair_cutoff=cutoff)
        part.offset.copy_(torch.tensor([5.0, -3.0]))
        errors = fit(part, [vacancy(d, q) for d in sizes for q in (0, -1, -2)], 60)
        err[cutoff] = float(errors([vacancy(d, q) for d in new for q in (0, -1, -2)]).detach().abs().max())
    assert err[0.0] > 0.3 and err[4.5] < 0.01, err


def test_the_zero_of_the_potential_depends_on_the_size_of_the_cell():
    """A charged defect in two cells whose energies hold Q K / Ω: the third
    cell size is right with κ alone."""
    def cell_of(m, total):
        edge, n = 3.567 * m, 8 * m ** 3
        h = torch.zeros(n, 2, dtype=F64)
        h[:, 0], h[0] = 1.0, torch.tensor([0.0, 1.0])               # the defect, and host atoms
        grid = torch.cartesian_prod(*[torch.arange(2 * m, dtype=F64)] * 3) * edge / (2 * m)
        cell = edge * torch.eye(3, dtype=F64)
        ref = 0.0 if not total else 1.3 + 0.5 * float(coulomb_matrix(grid[:1], cell, 1.0, 5.7)[0, 0]) + 130.0 / edge ** 3
        return h, torch.zeros(n, dtype=torch.long), grid, cell, total, torch.tensor(ref, dtype=F64)
    err = {}
    for kappa in (False, True):
        part = charge_part(2, pair_cutoff=0.0)
        part.offset.copy_(torch.tensor([4.0, 8.0]))
        with torch.no_grad():                                       # the level of the defect atom far below the others
            part.w_out.zero_()
        part.kappa.requires_grad_(kappa)
        errors = fit(part, [cell_of(m, q) for m in (1, 2) for q in (0, 1)], 40)
        err[kappa] = float(errors([cell_of(3, 1)]).detach().abs())
    assert err[True] < 0.02 and err[False] > 2 * err[True], err


# ---------------------------------------------------------------------------
# The model

@pytest.mark.parametrize("mp", [None, MP], ids=["local", "mp"])
@pytest.mark.parametrize("variant", list(VARIANTS))
def test_forces_and_virial_are_derivatives_of_the_energy(variant, mp):
    model = setup(mp=mp, mole_experts=2, levels=0.15, **VARIANTS[variant])
    total = 2 if variant == "integer" else 1
    fr = frame(7, total=total)
    e, f, v = efv_of(model, fr)
    if variant == "integer":                                       # several states share the charge
        q = model.charge.charges.numpy()
        assert q.sum() == pytest.approx(total) and (np.abs(q) > 0.02).sum() > 2
    h = 1e-5

    def energy(**kw):
        return efv_of(model, {**fr, **kw})[0].sum()
    for i, a in ((0, 0), (3, 2), (5, 1)):
        d = np.zeros((6, 3))
        d[i, a] = h
        slope = (energy(positions=fr["positions"] + d) - energy(positions=fr["positions"] - d)) / (2 * h)
        assert f[i, a] == pytest.approx(-slope, abs=2e-6)
    np.testing.assert_allclose(f.sum(0), 0.0, atol=1e-8)
    for a, b in ((0, 0), (2, 2), (0, 1)):
        g = np.zeros((3, 3))
        g[a, b] = h
        up, down = (energy(positions=fr["positions"] @ (np.eye(3) + s * g), cell=fr["cell"] @ (np.eye(3) + s * g))
                    for s in (1, -1))
        assert v.sum(0).reshape(3, 3)[a, b] == pytest.approx(-(up - down) / (2 * h), abs=1e-5)


@pytest.mark.parametrize("variant", list(VARIANTS))
def test_the_energy_is_invariant_and_the_same_in_a_batch(variant):
    model = setup(mp=MP, **VARIANTS[variant])
    a, b = frame(5, total=-1), frame(6, total=2, n=5)
    e, f, v = efv_of(model, a)
    R = rotation(2)
    order = [0, 3, 1, 2, 5, 4]
    e1, f1, _ = efv_of(model, {**a, "positions": (a["positions"] @ R)[order] + 1.7, "cell": a["cell"] @ R,
                               "species": [a["species"][k] for k in order]})
    assert e1.sum() == pytest.approx(e.sum(), abs=1e-7)
    np.testing.assert_allclose(f1, (f @ R)[order], atol=1e-6)
    eb, fb, vb = efv_of(model, b, a)
    np.testing.assert_allclose(eb[5:], e, atol=1e-8)
    np.testing.assert_allclose(fb[5:], f, atol=1e-8)
    np.testing.assert_allclose(vb[5:].sum(0), v.sum(0), atol=1e-8)


def test_the_energy_is_conserved_through_a_change_of_the_charge_state():
    """Dynamics at constant energy in which the charge moves to another atom:
    the error of the total energy falls with the square of the time step."""
    model = setup(mp=MP, levels=0.3, **VARIANTS["integer"])
    fr = frame(7, total=1)
    x0, unit = fr["positions"], 9.648533e-3                        # eV/Å/u in Å/fs²
    v0 = np.random.default_rng(1).normal(scale=0.012, size=x0.shape)
    mass, spring, error, seen = 12.0, 60.0, [], []

    def forces(x):
        e, f, _ = efv_of(model, {**fr, "positions": x})
        d = x - x0
        return e.sum() + 0.5 * spring * (d ** 2).sum(), f - spring * d, model.charge.charges.numpy()
    for dt in (0.5, 0.25):
        x, v = x0.copy(), v0.copy()
        e, f, q = forces(x)
        total, charges = [e + 0.5 * mass / unit * (v ** 2).sum()], [q]
        for _ in range(round(50 / dt)):
            v += 0.5 * dt * unit / mass * f
            x = x + dt * v
            e, f, q = forces(x)
            v += 0.5 * dt * unit / mass * f
            total.append(e + 0.5 * mass / unit * (v ** 2).sum())
            charges.append(q)
        error.append(np.abs(np.array(total) - total[0]).max())
        seen = np.array(charges)
    assert np.ptp(seen, 0).max() > 0.5                              # most of an electron has moved
    assert error[0] < 5e-3 and 3.0 < error[0] / error[1] < 5.0, error


def test_two_copies_of_a_cell_have_twice_its_energy():
    """Also with learned interactions of a charge with its images: cells of 4.4 Å."""
    model = setup(mp=MP, **VARIANTS["integer"])
    fr = frame(5, total=1, n=4, a=4.4)
    with torch.no_grad():                                           # one state only
        model.charge.type_emb[1] = 3.0
        model.charge.w_out *= 6.0
    big = {**fr, "natoms": 8, "species": fr["species"] * 2, "charge": 2.0,
           "positions": np.concatenate([fr["positions"], fr["positions"] + fr["cell"][0]]),
           "cell": fr["cell"] * np.array([[2.0], [1.0], [1.0]])}
    e, f, v = efv_of(model, fr)
    q = model.charge.charges.numpy()
    assert q.max() > 0.9999
    e2, f2, v2 = efv_of(model, big)
    assert e2.sum() == pytest.approx(2 * e.sum(), abs=1e-3)
    np.testing.assert_allclose(f2, np.tile(f, (2, 1)), atol=1e-3)
    np.testing.assert_allclose(v2.sum(0), 2 * v.sum(0), atol=1e-2)


def test_every_parameter_is_in_the_graph_of_a_neutral_frame():
    model = setup(mp=MP, **VARIANTS["integer"])
    with torch.no_grad():
        model.charge.offset.fill_(30.0)
    e, f, _ = EFV(model)(collate(model, [frame(3)]), create_graph=True)
    (e.sum() + f.square().sum()).backward()
    assert model.charge.charges.abs().max() == 0
    assert all(p.grad is not None and not p.grad.any() for p in model.charge.parameters())


def test_a_neutral_cell_without_charges_has_the_energy_of_the_plain_model():
    plain = setup(mp=MP)
    for variant in ("integer", "embedding"):
        torch.manual_seed(0)
        fresh = MIRAPModel(MIRAPConfig.from_dict({**BASE, "mp": MP}), dtype=F64).state_dict()
        torch.manual_seed(0)
        model = MIRAPModel(MIRAPConfig.from_dict({**BASE, "mp": MP, **VARIANTS[variant]}), dtype=F64)
        assert all(torch.equal(p, model.state_dict()[k]) for k, p in fresh.items())      # the same random draws
        model.load_state_dict(plain.state_dict(), strict=False)
        if variant == "integer":
            model.charge.offset.fill_(20.0)
        for x, y in zip(efv_of(plain, frame(5)), efv_of(model, frame(5))):
            np.testing.assert_array_equal(x, y)


def test_the_gradients_of_a_force_loss_are_exact():
    model = setup(mp=MP, **VARIANTS["integer"])
    batch = collate(model, [frame(7, total=1)])

    def loss(create_graph):
        _, f, v = EFV(model)(batch, create_graph=create_graph)
        return f.square().sum() + 0.1 * v.sum(0).square().sum()
    p = model.charge.w_out
    g, = torch.autograd.grad(loss(True), p)
    h = 1e-4
    for k in ((0, 0), (3, 1)):
        out = []
        for step in (h, -2 * h, h):
            with torch.no_grad():
                p[k] += step
            out.append(float(loss(False).detach()))
        assert float(g[k]) == pytest.approx((out[0] - out[1]) / (2 * h), rel=1e-4, abs=1e-6)


# ---------------------------------------------------------------------------
# Data, training, calculator

def write_xyz(path, frames):
    with open(path, "w") as out:
        for f in frames:
            lattice = " ".join(repr(float(x)) for x in f["cell"].ravel())
            tag = f" charge={f['charge']}" if "charge" in f else ""
            out.write(f"{f['natoms']}\nLattice=\"{lattice}\" energy={f['energy']!r}{tag} "
                      "Properties=species:S:1:pos:R:3:forces:R:3\n")
            for sp, row in zip(f["species"], np.concatenate([f["positions"], f["forces"]], 1)):
                out.write(sp + " " + " ".join(repr(float(x)) for x in row) + "\n")


def labelled(seed, total):
    """A frame with the energies of a reference model, in which N gives an
    electron away for 3 eV and C takes one up for 2 eV."""
    ref = labelled.model
    fr = frame(seed, total)
    e, f, _ = efv_of(ref, fr)
    return {**fr, "energy": float(e.sum()), "forces": f}


def reference():
    model = setup(seed=11, levels=0.1, charge=dict(dielectric=5.0, neurons=[8]))
    model.charge.offset.copy_(torch.tensor([3.0, 2.0]))
    return model


def test_the_total_charge_is_read_and_stored(tmp_path):
    labelled.model = reference()
    frames = [labelled(0, 1), labelled(1, 0), labelled(2, -1)]
    write_xyz(tmp_path / "a.xyz", frames)
    got = read_xyz(str(tmp_path / "a.xyz"))
    assert [f["charge"] for f in got] == [1.0, 0.0, -1.0]
    cfg = MIRAPConfig.from_dict({**BASE, **VARIANTS["integer"]})
    write_xyz_frames(got, str(tmp_path / "a"), TYPES)
    # a frame without the key: an error unless neutral_default (other keys that end in "charge" do not count)
    del frames[1]["charge"]
    write_xyz(tmp_path / "b.xyz", frames[1:2])
    (tmp_path / "b.xyz").write_text((tmp_path / "b.xyz").read_text().replace(" energy=", " point_charge=2.0 energy="))
    silent = read_xyz(str(tmp_path / "b.xyz"))
    write_xyz_frames(silent, str(tmp_path / "b"), TYPES)
    assert "charge" not in silent[0] and not (tmp_path / "b" / "charge.npy").exists()
    merge_array_dirs([str(tmp_path / "b"), str(tmp_path / "a")], str(tmp_path / "c"))
    strict = cfg
    for read in (lambda: ArrayStore(str(tmp_path / "b"), "cpu", F64, strict),
                 lambda: ArrayStore(str(tmp_path / "c"), "cpu", F64, strict),
                 lambda: build_store(silent, strict, CPU, F64)):
        with pytest.raises(ValueError, match="without the key charge"):
            read()
    cfg = MIRAPConfig.from_dict({**BASE, "charge": dict(dielectric=5.0, neutral_default=True)})
    assert build_store(silent, cfg, CPU, F64).collate([0])["charge"].tolist() == [0.0]
    batch = ArrayStore(str(tmp_path / "c"), "cpu", F64, cfg).collate([0, 1, 2, 3])
    assert batch["charge"].tolist() == [0.0, 1.0, 0.0, -1.0]
    assert ArrayStore(str(tmp_path / "b"), "cpu", F64, cfg).collate([0])["charge"].tolist() == [0.0]
    host = build_store(got, cfg, CPU, F64)
    A, y = host.composition_energy(2)
    np.testing.assert_array_equal(A, [[5, 1, 1, 0], [5, 1, 0, 0], [5, 1, 0, 1]])
    B, z = ArrayStore(str(tmp_path / "a"), "cpu", F64, cfg).composition_energy(charge=True)
    np.testing.assert_array_equal(A, B)
    np.testing.assert_allclose(y, z)
    # a model without charge reads the same data without it
    assert "charge" not in ArrayStore(str(tmp_path / "a"), "cpu", F64, MIRAPConfig.from_dict(BASE)).collate([0])


def test_the_energies_of_the_charges_are_not_mixed_with_those_of_the_defects():
    """Donors (+1 costs 12 eV) and vacancies (a missing C costs 8 eV more
    than the atom, -1 costs -11 eV)."""
    counts = np.array([[8, 0], [7, 1], [7, 1], [7, 0], [7, 0], [15, 1], [15, 1], [15, 0]], float)
    q = np.array([[0, 0], [0, 0], [1, 0], [0, 0], [0, 1], [0, 0], [1, 0], [0, 1]], float)
    e = counts @ [-9.0, -7.0] + 8.0 * np.array([0, 0, 0, 1, 1, 0, 0, 1]) + q @ [12.0, -11.0]
    np.testing.assert_allclose(charge_energies(counts, q, e), [12.0, -11.0], atol=1e-9)
    donors = [0, 1, 2, 5, 6]
    np.testing.assert_allclose(charge_energies(counts[donors], q[donors], e[donors]), [12.0, -12.0], atol=1e-9)


def test_the_levels_of_host_atoms_are_kept_outside_the_gap(tmp_path):
    nan = float("nan")
    levels = torch.tensor([[1.0, 2.0], [4.0, 3.0], [-9.0, 13.5], [-9.6, 14.6], [0.0, 0.0]], dtype=F64)
    # frame 0: a gap of 5; frame 1: also vbm = 9.5; frame 2: a frame with defects
    host = torch.tensor([[5.0, nan], [5.0, 9.5], [nan, nan]], dtype=F64)
    total, atoms = host_deficit(levels, host, torch.tensor([0, 0, 1, 1, 2]))
    assert float(total) == pytest.approx(2.0 + 1.0 + 0.1) and float(atoms) == 4.0

    labelled.model = reference()
    frames = [labelled(s, s % 3 - 1) for s in range(12)]
    write_xyz(tmp_path / "tr.xyz", frames)
    text = (tmp_path / "tr.xyz").read_text().split(" energy=")
    # (the neutral frames, taken as defect-free)
    text = [text[0]] + [(" host_gap=9.0" if s % 3 == 1 else "") + " energy=" + t for s, t in enumerate(text[1:])]
    (tmp_path / "tr.xyz").write_text("".join(text))
    cfg = MIRAPConfig.from_dict({**BASE, "charge": dict(dielectric=5.0, neurons=[8], gap=5.0)})
    depth = {}
    for weight in (0.0, 5.0):
        out = tmp_path / f"run{weight:g}"
        model = train(cfg, TrainConfig(train_xyz=str(tmp_path / "tr.xyz"), valid_xyz=str(tmp_path / "tr.xyz"), epochs=12,
                                       batch_size=4, lr=1e-2, lr_min=1e-3, device="cpu", dtype="float64",
                                       md_envelope=False, lambda_host=weight, out_dir=str(out)), log=lambda s: None)
        store = ArrayStore(str(out / "arrays" / "train"), "cpu", F64, model.cfg)
        batch = store.collate(list(range(12)))
        assert (~torch.isnan(batch["host"][:, 0])).tolist() == [s % 3 == 1 for s in range(12)]
        EFV(model)(batch, create_graph=False)
        total, atoms = host_deficit(model.charge.edges, batch["host"], batch["struct_idx"])
        depth[weight] = float((total / atoms).detach())
    assert atoms == 24 and depth[0.0] > 0.02 and depth[5.0] < 0.2 * depth[0.0], depth


def test_a_model_without_charge_is_a_start_for_one_with(tmp_path):
    labelled.model = reference()
    write_xyz(tmp_path / "tr.xyz", [labelled(s, s % 3 - 1) for s in range(24)])
    neutral = [labelled(s, 0) for s in range(40, 44)]
    write_xyz(tmp_path / "va.xyz", neutral)
    kw = dict(train_xyz=str(tmp_path / "tr.xyz"), valid_xyz=str(tmp_path / "va.xyz"), batch_size=4, lr=4e-3,
              lr_min=1e-4, device="cpu", dtype="float64", md_envelope=False)
    train(MIRAPConfig.from_dict({**BASE, "mp": MP}), TrainConfig(out_dir=str(tmp_path / "plain"), epochs=2, **kw),
          log=lambda s: None)
    path = str(tmp_path / "plain" / "mirap_final.pt")
    for extra in ({"dielectric": 5.0, "neurons": [8]}, {"method": "embedding"}):
        log = []
        cfg = MIRAPConfig.from_dict({**BASE, "mp": MP, "charge": extra})
        out = tmp_path / extra.get("method", "integer")
        model = train(cfg, TrainConfig(out_dir=str(out), epochs=1, init_from=path, init_energy_ref="keep", **kw),
                      log=lambda s: log.append(str(s)))
        assert any("a checkpoint without charge" in s for s in log)
        assert model.charge is not None and (out / "mirap_final.pt").exists()
        # before the first step the neutral frames have the energies of the plain model
        plain = load_model(path, dtype=F64)
        store = build_store(neutral, cfg, CPU, F64)
        e = float(sum((efv_of(plain, f)[0].sum() - f["energy"]).__abs__() / 6 for f in neutral)) / 4
        start = next(s for s in log if s.startswith("start"))
        assert f"E {1000 * e:.2f} meV/atom" in start and store.n == 4
    with pytest.raises(ValueError, match="differs"):
        train(MIRAPConfig.from_dict({**BASE, "charge": {"dielectric": 5.0}}),
              TrainConfig(out_dir=str(tmp_path / "x"), epochs=1, init_from=path, **kw), log=lambda s: None)


def with_moments(fr, seed):
    return {**fr, "magmoms": np.random.default_rng(seed).normal(scale=1.5, size=(fr["natoms"], 3))}


@pytest.mark.parametrize("mp", [None, MP, dict(MP, layers=[{}, {}])], ids=["local", "mp", "mp2"])
@pytest.mark.parametrize("variant", list(VARIANTS))
def test_spin_is_added_to_a_model_with_charge(variant, mp):
    """The energies, forces, virials and charges stay, whatever the moments."""
    old = setup(mp=mp, mole_experts=2, **VARIANTS[variant])
    cfg = MIRAPConfig.from_dict({**BASE, "mp": mp, "mole_experts": 2, "spin": SPIN, **VARIANTS[variant]})
    torch.manual_seed(5)
    model = MIRAPModel(cfg, dtype=F64)
    load_without_spin(model, old.state_dict(), [collate(model, [with_moments(frame(s), s) for s in range(4)])])
    for total in (0, 1, -1):
        fr = frame(7, total)
        ref, q = efv_of(old, fr), old.charge.charges
        for seed in (1, 2):
            out = efv_of(model, with_moments(fr, seed))
            for x, y in zip(ref, out):
                np.testing.assert_allclose(y, x, atol=1e-10)
            np.testing.assert_array_equal(out[3], 0.0)                      # no magnetic forces
            if q is not None:
                assert total == 0 or q.abs().max() > 0.05
                np.testing.assert_allclose(model.charge.charges, q, atol=1e-10)


@pytest.mark.parametrize("variant", list(VARIANTS))
def test_spin_joins_a_checkpoint_with_charge_and_both_join_a_plain_one(tmp_path, variant):
    labelled.model = reference()
    frames = [with_moments(labelled(s, s % 3 - 1), s) for s in range(12)]
    kw = dict(train_arrays=str(tmp_path / "a"), valid_arrays=str(tmp_path / "a"), batch_size=4, lr=1e-9, lr_min=1e-9,
              device="cpu", dtype="float64", md_envelope=False)
    write_xyz_frames(frames, str(tmp_path / "a"), TYPES)
    neutral = [f for f in frames if f["charge"] == 0]
    for first, second in ((VARIANTS[variant], {"spin": SPIN}), ({}, {"spin": SPIN, **VARIANTS[variant]})):
        out = tmp_path / ("charged" if first else "plain")
        start = MIRAPConfig.from_dict({**BASE, "mp": MP, **first})
        train(start, TrainConfig(out_dir=str(out), epochs=1, **{**kw, "lr": 4e-3}), log=lambda s: None)
        path = str(out / "mirap_final.pt")
        log = []
        cfg = MIRAPConfig.from_dict({**BASE, "mp": MP, **first, **second})
        train(cfg, TrainConfig(out_dir=str(out / "both"), epochs=1, init_from=path, init_energy_ref="keep", **kw),
              log=lambda s: log.append(str(s)))
        assert any("without spin" in s for s in log)
        assert any("a checkpoint without charge" in s for s in log) == (not first)
        model, old = load_model(str(out / "both" / "mirap_final.pt"), dtype=F64), load_model(path, dtype=F64)
        assert model.spin is not None and model.charge is not None
        # the final model's element references are refit: the forces, which do not read them, tell
        for fr in frames if first else neutral:
            np.testing.assert_allclose(efv_of(model, fr)[1], efv_of(old, fr)[1], atol=1e-5)


def test_training_and_the_calculator(tmp_path):
    ase = pytest.importorskip("ase")
    from mirap.calculator import MIRAPCalculator, MIRAPMDCalculator
    labelled.model = reference()
    write_xyz(tmp_path / "tr.xyz", [labelled(s, s % 3 - 1) for s in range(24)])
    write_xyz(tmp_path / "va.xyz", [labelled(s, s % 3 - 1) for s in range(40, 46)])
    log = []
    cfg = MIRAPConfig.from_dict({**BASE, "charge": dict(dielectric=5.0, neurons=[8], gap=5.0)})
    train(cfg, TrainConfig(train_xyz=str(tmp_path / "tr.xyz"), valid_xyz=str(tmp_path / "va.xyz"), epochs=8,
                           batch_size=4, lr=4e-3, lr_min=1e-4, device="cpu", dtype="float64", md_envelope=False,
                           out_dir=str(tmp_path / "run"), predict=True), log=lambda s: log.append(str(s)))
    assert any("charge: the total charge as an input · integer" in s for s in log)
    assert any("no charge states" in s for s in log)                # no LAMMPS file
    rows = [r.split() for r in (tmp_path / "run" / "loss.out").read_text().splitlines()[2:]]
    assert float(rows[-1][6]) < 0.7 * float(rows[0][6])

    path = str(tmp_path / "run" / "mirap_final.pt")
    fr = labelled(41, 1)
    at = ase.Atoms(fr["species"], positions=fr["positions"], cell=fr["cell"], pbc=True)
    at.calc = MIRAPCalculator(path)
    with pytest.raises(ValueError, match="without the key charge"):
        at.get_potential_energy()
    at.info["charge"] = 1
    at.calc = MIRAPCalculator(path)
    ref = efv_of(load_model(path, dtype=F64), fr)
    assert at.get_potential_energy() == pytest.approx(ref[0].sum(), abs=1e-9)
    assert at.get_charges().sum() == pytest.approx(1.0, abs=1e-9)
    np.testing.assert_allclose(at.get_forces(), ref[1], atol=1e-9)
    assert at.calc.results["charge_states_cut"] is False
    at.calc = MIRAPCalculator(path, charge=-1)
    assert at.get_charges().sum() == pytest.approx(-1.0, abs=1e-9)
    with pytest.raises(NotImplementedError, match="per-atom virial"):
        at.get_stresses()
    with pytest.raises(NotImplementedError, match="charge states"):
        MIRAPMDCalculator(path)


def test_every_calculator_tells_once_that_charge_states_are_cut(tmp_path, monkeypatch, recwarn):
    ase = pytest.importorskip("ase")
    from mirap.calculator import MIRAPCalculator
    from mirap.train import save_checkpoint
    save_checkpoint(tmp_path / "m.pt", setup(levels=0.01, **VARIANTS["integer"]))
    monkeypatch.setattr(charge_module, "MAX_STATES", 4)
    fr = frame(7, total=1)
    at = ase.Atoms(fr["species"], positions=fr["positions"], cell=fr["cell"], pbc=True)
    for k in range(2):
        at.calc = MIRAPCalculator(str(tmp_path / "m.pt"), charge=1)
        for _ in range(3):
            at.rattle(0.01, seed=k)
            at.get_potential_energy()
            assert at.calc.results["charge_states_cut"] is True
        assert sum("MAX_STATES = 4" in str(w.message) for w in recwarn) == k + 1


def test_the_charge_section_is_checked():
    for charge, match in (({"dielectrics": 5}, "unknown charge keys"), ({}, "dielectric"), ({"dielectric": 0.5}, "at least 1"),
                          ({"method": "qeq", "dielectric": 5}, "one of"), ({"dielectric": 5, "smearing": 0}, "positive"),
                          ({"dielectric": 5, "neurons": []}, "hidden layers"), (True, "a table")):
        with pytest.raises(ValueError, match=match):
            MIRAPModel(MIRAPConfig.from_dict({**BASE, "charge": charge}))
    with pytest.raises(ValueError, match="xnet"):
        MIRAPConfig.from_dict({**BASE, "charge": {"dielectric": 5}, "xnet": {}}).validate()
    model = setup(**VARIANTS["integer"])
    with pytest.raises(ValueError, match="whole number"):
        efv_of(model, frame(0, total=0.5))
    with pytest.raises(NotImplementedError, match="eagerly"):
        EFV(model, "fx")


def test_the_search_ends_with_a_coupling_that_is_symmetric_to_rounding():
    """In float32 J_ij and J_ji differ in the last bits; moves of the carriers in a circle must not gain that."""
    rng = np.random.default_rng(0)
    x = torch.tensor(rng.uniform(0.0, 7.0, (40, 3)), dtype=torch.float32)
    cell = 7.0 * torch.eye(3)
    j = coulomb_matrix(x, cell, 1.0, 5.7)
    j = j * (1.0 + 2e-7 * torch.tensor(rng.normal(size=j.shape), dtype=torch.float32))
    assert not torch.equal(j, j.T)
    w = _Search(*(torch.zeros(40, dtype=torch.float64),) * 2, j.double(), j.double(), -j.double(), 1.0).w
    assert torch.equal(w, w.T)
    for _ in range(5):
        i, b = (2.75 + 0.2 * torch.tensor(rng.normal(size=40), dtype=torch.float32) for _ in range(2))
        states = integer_states(i, b, j, -2, 0.05, cuts=[])
        s = states[0]
        lowest = float((s < 0).float() @ b + (s > 0).float() @ i + 0.5 * s @ j @ s)
        f = defect_free_energy(i, b, Coupling(j), x, cell, -2, 0.05, 1.25, 256, cuts=[])[0]
        assert lowest - 0.05 * np.log(len(states)) - 1e-3 < float(f) < lowest + 1e-3


@pytest.mark.parametrize("states", ["all", "defects"])
def test_a_neutral_cell_with_more_atoms_than_sites(monkeypatch, states):
    """No charge in the lowest state and more atoms than MAX_SITES: the energy without the limit."""
    model = setup(charge=dict(dielectric=5.0, neurons=[8], states=states), levels=0.05)
    model.charge.offset.fill_(4.0)
    fr = frame(12, n=8)
    ref = efv_of(model, fr)
    monkeypatch.setattr(charge_module, "MAX_SITES", 4)
    for p, q in zip(efv_of(model, fr), ref):
        np.testing.assert_allclose(p.sum(0), q.sum(0), atol=1e-9)
    assert float(model.charge.charges.abs().max()) < 1e-6
