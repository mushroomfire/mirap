# Copyright 2025 Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""The charge states of cells with many defects (mirap/charge_defects.py)."""

import itertools
import math

import numpy as np
import pytest
import torch

from mirap import charge_defects
from mirap.charge import Coupling, coulomb_matrix, integer_states
from mirap.charge_defects import _Bound, defect_free_energy, group_sites
from mirap.train import EFV
from test_charge import MP, collate, efv_of, frame, setup

F64 = torch.float64
KT = 0.05
TETRAHEDRON = 0.892 * np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]])
DEFECTS = dict(charge=dict(dielectric=5.0, neurons=[8], states="defects"))


def defects(seed, donors, vacancies, edge=21.0, dmin=8.0, spread=0.1):
    """(positions, cell, I, B, J): donors of one atom and vacancies of four."""
    rng = np.random.default_rng(seed)
    pts = []
    while len(pts) < donors + vacancies:
        p = rng.uniform(0, edge, 3)
        if all(np.linalg.norm((p - o) - edge * np.round((p - o) / edge)) > dmin for o in pts):
            pts.append(p)
    x = torch.tensor(np.concatenate([np.array(pts[:donors]).reshape(-1, 3)] + [p + TETRAHEDRON for p in pts[donors:]]))
    i, b = (torch.full((len(x),), 9.0, dtype=F64) for _ in range(2))
    i[:donors] = 1.0 + torch.tensor(rng.normal(scale=spread, size=donors))
    b[donors:] = -3.0 + torch.tensor(rng.normal(scale=0.02, size=4 * vacancies))
    cell = edge * torch.eye(3, dtype=F64)
    j = coulomb_matrix(x, cell, 1.0, 5.7)
    for k in range(vacancies):
        at = slice(donors + 4 * k, donors + 4 * k + 4)
        j[at, at] += 1.8 * (1.0 - torch.eye(4, dtype=F64))
    return x, cell, i, b, j


def free(x, cell, i, b, j, total=0, **kw):
    return defect_free_energy(i, b, Coupling(j), x, cell, total, KT, 25 * KT, 256, **kw)


def all_states(x, cell, i, b, j, total=0):
    s = integer_states(i, b, j, total, KT)
    e = (s > 0).double() @ i + (s < 0).double() @ b + 0.5 * ((s @ j) * s).sum(1)
    return float(-KT * torch.logsumexp(-e / KT, 0)), torch.softmax(-e / KT, 0) @ s


def test_one_and_two_defects_are_exact():
    for donors, vacancies, total in ((0, 1, -1), (0, 1, -2), (1, 1, 0), (2, 0, 1), (1, 1, -1)):
        system = defects(1, donors, vacancies)
        f, sites, q = free(*system, total)
        ref, charges = all_states(*system, total)
        # (a donor has one state only: the field of the vacancy's electron is the only one that is averaged)
        assert float(f) == pytest.approx(ref, abs=1e-6), (donors, vacancies, total)
        np.testing.assert_allclose(torch.zeros(len(charges), dtype=F64).index_add(0, sites, q), charges, atol=1e-3)


def test_several_defects_are_within_a_milli_electron_volt():
    for seed, (donors, vacancies) in ((0, (2, 2)), (1, (3, 2)), (2, (4, 2))):
        system = defects(seed, donors, vacancies)
        ref, _ = all_states(*system)
        first, one = (float(free(*system, steps=k)[0]) - ref for k in (0, 1))
        assert -1e-6 < one < 1e-3 and one < 0.1 * first                 # an upper bound


def test_the_search_finds_the_lowest_configurations_of_the_enumeration():
    rng = np.random.default_rng(0)
    for trial in range(6):
        charges = [np.array(c) for c in rng.permutation(np.array([[0, 1], [0, 1], [0, 1], [-1, 0], [-1, 0]])).tolist()]
        charges += [np.array([-2, -1, 0]), np.array([-1, 0, 1])]
        m, owner = len(charges), np.concatenate([[k] * len(c) for k, c in enumerate(charges)])
        a = rng.normal(size=(m, m)) * 0.3
        q = np.concatenate(charges).astype(float) + rng.normal(scale=0.03, size=len(owner)) * (np.concatenate(charges) != 0)
        v = q[:, None] * q[None] * (a + a.T)[np.ix_(owner, owner)] * (owner[:, None] != owner[None])
        g = [rng.normal(size=len(c)) for c in charges]
        first = np.cumsum([0] + [len(c) for c in charges])
        ref = []
        for pick in itertools.product(*[range(len(c)) for c in charges]):
            if sum(c[p] for c, p in zip(charges, pick)) == 0:
                at = first[:-1] + np.array(pick)
                ref.append(np.concatenate(g)[at].sum() + 0.5 * v[np.ix_(at, at)].sum())
        ref = np.sort(ref)
        pick, e, _ = _Bound(charges, g, v, 0).lowest(20, 100.0)
        np.testing.assert_allclose(e, ref[:20], atol=1e-6)
        assert len(np.unique(pick, axis=0)) == len(pick)
        _, e, _ = _Bound(charges, g, v, 0).lowest(10_000, 1.0)
        np.testing.assert_allclose(e, ref[ref <= ref[0] + 1.0], atol=1e-6)


def test_the_energy_is_smooth_when_configurations_enter_and_leave_the_list(monkeypatch):
    """A list of 12 of 70 configurations: along a path of the levels the energy
    has kinks but no jumps (each step is between those of the slopes at its
    two ends), and the list tells that it is too short."""
    x, cell, i, b, j = defects(3, 8, 4, edge=26.0, dmin=7.0, spread=0.03)
    monkeypatch.setattr(charge_defects, "MAX_CONFIGURATIONS", 12)
    w = torch.tensor(np.random.default_rng(0).normal(size=len(i)))
    old, seen, lowest = None, set(), _Bound.lowest

    def recorded(self, *args):
        out = lowest(self, *args)
        seen.add(tuple(sorted(map(tuple, out[0][:-1].tolist()))))
        return out
    monkeypatch.setattr(_Bound, "lowest", recorded)
    for k in range(30):
        ik = (i + 2e-3 * k * w).requires_grad_()
        cuts, info = [], {}
        f, sites, q = free(x, cell, ik, b, j, cuts=cuts, info=info)
        slope = float(torch.autograd.grad(f, ik)[0] @ w)
        assert info["configurations"] == 13 and any("MAX_CONFIGURATIONS = 12" in c for c in cuts)
        f = float(f.detach())
        if old is not None:
            assert abs(f - old[0] - 1e-3 * (slope + old[1])) < 1e-3 * abs(slope - old[1]) + 2e-5
        old = (f, slope)
    assert len(seen) >= 3                                           # different lists on the path
    monkeypatch.setattr(charge_defects, "MAX_NODES", 50)
    with pytest.raises(RuntimeError, match="MAX_NODES = 50"):
        free(x, cell, i, b, j)


def test_near_pairs_have_their_exact_sum():
    """Two vacancies with one electron each: the exact energy at 5 Å, the
    field step alone beyond 10 Å, and the slope of the energy between."""
    def energy(r, **kw):
        r = torch.as_tensor(r, dtype=F64)
        x = torch.tensor(TETRAHEDRON) + 6.0
        x = torch.cat([x, x + torch.stack([r, 0 * r, 0 * r])])
        cell = 22.0 * torch.eye(3, dtype=F64)
        same = torch.block_diag(*[1.8 * (1.0 - torch.eye(4, dtype=F64))] * 2)
        b = torch.tensor([-3.0, -2.98, -2.99, -3.01] * 2, dtype=F64)
        system = x, cell, torch.full((8,), 9.0, dtype=F64), b, coulomb_matrix(x, cell, 1.0, 5.7) + same
        return free(*system, -2, **kw)[0], system
    f, system = energy(5.3)
    assert len(group_sites(system[0].numpy(), system[1].numpy(), charge_defects.GROUP_DISTANCE)) == 2
    ref, charges = all_states(*system, -2)
    assert abs(float(f) - ref) < 1e-4 < 1e-3 < float(energy(5.3, pairs=False)[0]) - ref
    q, alone = (free(*system, -2, pairs=p)[2] for p in (True, False))
    np.testing.assert_allclose(q, charges, atol=1e-4)
    assert float((alone - charges).abs().max()) > 1e-3
    assert float(energy(10.5)[0]) == float(energy(10.5, pairs=False)[0])
    r = torch.tensor(8.9, dtype=F64, requires_grad=True)
    slope, = torch.autograd.grad(energy(r)[0], r)
    assert float(slope) == pytest.approx(float(energy(8.9 + 1e-4)[0] - energy(8.9 - 1e-4)[0]) / 2e-4, abs=1e-7)


def test_the_states_that_only_two_transfers_reach_count():
    """Two electrons on atoms 0 and 2 or on 1 and 3: every state between costs
    3 eV, far more than the window."""
    x = torch.tensor([[2.0, 2.0, 2.0], [4.0, 2.0, 2.0], [2.0, 4.5, 2.0], [4.0, 4.5, 2.0], [9.0, 9.0, 9.0]], dtype=F64)
    j = 3.0 * (1.0 - torch.eye(5, dtype=F64))
    for a, b in ((0, 2), (1, 3)):
        j[a, b] = j[b, a] = 0.0
    system = x, 14.0 * torch.eye(3, dtype=F64), torch.full((5,), 9.0, dtype=F64), torch.tensor([0.0, 0, 0, 0, 9], dtype=F64), j
    f, sites, q = free(*system, -2)
    assert sites.tolist() == [0, 1, 2, 3] and float(f) == pytest.approx(all_states(*system, -2)[0], abs=1e-9)
    assert float(f) == pytest.approx(-KT * math.log(2.0), abs=1e-9)
    np.testing.assert_allclose(q, -0.5, atol=1e-9)


def test_groups_go_across_the_faces_of_the_cell():
    x = np.array([[0.2, 5.0, 5.0], [9.5, 5.0, 5.0], [5.0, 5.0, 5.0], [7.0, 5.0, 5.0]])
    assert [g.tolist() for g in group_sites(x, 10.0 * np.eye(3), 2.4)] == [[0, 1], [2, 3]]
    assert [g.tolist() for g in group_sites(x, 10.0 * np.eye(3), 2.6)] == [[0, 1, 2, 3]]


def test_a_model_with_the_states_of_defects():
    """In a small cell all atoms are one defect: the energy, forces and virial
    of the full sum; the gradient of a force loss is exact."""
    kw = dict(mp=MP, levels=0.2)
    exact, model = setup(charge={**DEFECTS["charge"], "states": "all"}, **kw), setup(**DEFECTS, **kw)
    model.load_state_dict(exact.state_dict())
    for fr in (frame(7, total=1), frame(5, total=0), frame(6, total=-2)):
        for p, q in zip(efv_of(model, fr), efv_of(exact, fr)):
            np.testing.assert_allclose(p.sum(0), q.sum(0), atol=1e-6)
        np.testing.assert_allclose(model.charge.charges, exact.charge.charges, atol=1e-6)

    # two groups: a long cell with the atoms at its ends
    fr = frame(7, total=1)
    fr["positions"][3:] += [0.0, 0.0, 9.0]
    fr["cell"] = fr["cell"] + np.diag([0.0, 0.0, 14.0])
    batch = collate(model, [fr])
    info = efv_of(model, fr)
    h = 1e-5
    for a, c in ((0, 0), (4, 2)):
        d = np.zeros((6, 3))
        d[a, c] = h
        up, down = (efv_of(model, {**fr, "positions": fr["positions"] + s * d})[0].sum() for s in (1, -1))
        assert info[1][a, c] == pytest.approx(-(up - down) / (2 * h), abs=2e-6)

    def loss(create_graph):
        return EFV(model)(batch, create_graph=create_graph)[1].square().sum()
    p = model.charge.w_out
    g, = torch.autograd.grad(loss(True), p)
    out = []
    for step in (1e-4, -2e-4, 1e-4):
        with torch.no_grad():
            p[1, 0] += step
        out.append(float(loss(False).detach()))
    assert float(g[1, 0]) == pytest.approx((out[0] - out[1]) / 2e-4, rel=1e-4, abs=1e-6)


def test_the_electron_of_a_vacancy_goes_to_the_near_sites():
    """In the field of a donor 6 Å away the electron is not equally shared."""
    x = torch.tensor(np.concatenate([[[4.0, 10.0, 10.0]], TETRAHEDRON + [10.0, 10.0, 10.0]]))
    cell = 20.0 * torch.eye(3, dtype=F64)
    i, b = torch.tensor([1.0, 9, 9, 9, 9], dtype=F64), torch.tensor([9.0, -3, -3, -3, -3], dtype=F64)
    _, sites, q = free(x, cell, i, b, coulomb_matrix(x, cell, 1.0, 5.7))
    near = q[1:][x[1:, 0] < 10.0].sum()
    assert sites.tolist() == [0, 1, 2, 3, 4] and float(q[0]) == pytest.approx(1.0, abs=1e-6)
    assert float(near) < -0.6 and math.isclose(float(q.sum()), 0.0, abs_tol=1e-9)
