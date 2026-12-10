# Copyright 2025 Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Harmonics, Gaunt coupling, invariant readout, rank tools."""

import numpy as np
import pytest
import torch
from numpy.polynomial import legendre

from mirap.coupling import (_quadrature, even_triples, gaunt,
                                    gaunt_tensor, is_coupled)
from mirap.harmonics import degree_slice, real_harmonics
from descriptor_math import (flat_moments, jacobian_rank, moments, random_environment, random_radial,
                             same_channel_invariants, unflatten)
from mirap.readout import Readout

F64 = torch.float64
L_TEST = 8


def _unit(n, seed):
    g = torch.Generator().manual_seed(seed)
    v = torch.randn(n, 3, dtype=F64, generator=g)
    return v / v.norm(dim=-1, keepdim=True)


def _rotation(seed, reflect=False):
    g = torch.Generator().manual_seed(seed)
    q, r = torch.linalg.qr(torch.randn(3, 3, dtype=F64, generator=g))
    q = q * torch.sign(torch.diagonal(r))
    if torch.det(q) < 0:
        q[:, 0] = -q[:, 0]
    return -q if reflect else q


def _wigner(rot, l_max):
    """Block matrices D_l with Y(R u) = D_l Y(u), fitted on many points."""
    u = _unit(400, 7)
    y = real_harmonics(u, l_max)
    yr = real_harmonics(u @ rot.T, l_max)
    return [torch.linalg.lstsq(y[:, degree_slice(l)], yr[:, degree_slice(l)]
                               ).solution.T for l in range(l_max + 1)]


# ---------------------------------------------------------------- harmonics
def test_addition_theorem():
    u, v = _unit(20, 0), _unit(20, 1)
    yu, yv = real_harmonics(u, L_TEST), real_harmonics(v, L_TEST)
    c = (u * v).sum(-1).numpy()
    for l in range(L_TEST + 1):
        s = (yu[:, degree_slice(l)] * yv[:, degree_slice(l)]).sum(-1).numpy()
        np.testing.assert_allclose(s, legendre.legval(c, [0] * l + [1]),
                                   atol=1e-13)


def test_orthogonality():
    pts, w = _quadrature(2 * L_TEST)
    y = real_harmonics(torch.from_numpy(pts), L_TEST).numpy()
    gram = (y * w[:, None]).T @ y
    diag = np.concatenate([[1.0 / (2 * l + 1)] * (2 * l + 1)
                           for l in range(L_TEST + 1)])
    np.testing.assert_allclose(gram, np.diag(diag), atol=1e-13)


def test_solid_harmonic_scaling():
    u = _unit(10, 2)
    y1, y2 = real_harmonics(u, 5), real_harmonics(2.5 * u, 5)
    for l in range(6):
        torch.testing.assert_close(y2[:, degree_slice(l)],
                                   2.5 ** l * y1[:, degree_slice(l)])


def test_wigner_blocks_orthogonal():
    for d in _wigner(_rotation(3), 6):
        torch.testing.assert_close(d @ d.T, torch.eye(d.shape[0], dtype=F64),
                                   atol=1e-10, rtol=0)


# ----------------------------------------------------------------- coupling
def test_even_triples():
    assert even_triples(2) == [(1, 1, 2), (2, 2, 2)]
    assert (1, 2, 3) in even_triples(3) and (2, 3, 3) in even_triples(3)
    assert all(is_coupled(*t) for t in even_triples(6))
    with pytest.raises(ValueError):
        gaunt(1, 1, 1)                       # odd parity


@pytest.mark.parametrize("t", even_triples(4) + [(2, 1, 1), (2, 1, 3), (0, 2, 2)])
def test_gaunt_equivariance(t):
    l1, l2, l3 = t
    ds = _wigner(_rotation(5), 4)
    g = gaunt_tensor(*t)
    a = torch.randn(2 * l1 + 1, dtype=F64)
    b = torch.randn(2 * l2 + 1, dtype=F64)
    lhs = torch.einsum("ijk,i,j->k", g, ds[l1] @ a, ds[l2] @ b)
    rhs = ds[l3] @ torch.einsum("ijk,i,j->k", g, a, b)
    torch.testing.assert_close(lhs, rhs, atol=1e-10, rtol=0)
    assert abs(np.linalg.norm(gaunt(*t)) - 1.0) < 1e-12


# ------------------------------------------------------------------ readout
WIDTHS = [6, 4, 3, 2, 1]


def _readout():
    torch.manual_seed(0)
    r = Readout(WIDTHS, [3, 2, 1, 1], dtype=F64)
    with torch.no_grad():
        for m in r.mix:
            if m.numel():
                m.normal_(0.0, 0.3)
    return r


def _descriptor(readout, vecs, phi):
    return readout(moments(vecs, WIDTHS, phi))


@pytest.mark.parametrize("reflect", [False, True])
def test_readout_invariance(reflect):
    readout = _readout()
    g = torch.Generator().manual_seed(11)
    phi = random_radial(WIDTHS, n_basis=None, generator=g)
    vecs = random_environment(14, generator=g)
    q = _descriptor(readout, vecs, phi)
    rot = _rotation(13, reflect)
    perm = torch.randperm(vecs.shape[0], generator=g)
    q2 = _descriptor(readout, (vecs @ rot.T)[perm], phi)
    assert q.shape == (1, readout.dim())
    torch.testing.assert_close(q, q2, atol=1e-10, rtol=1e-10)


def test_readout_float32_runs():
    r = Readout(WIDTHS, [3, 2, 1, 1])
    x = [torch.randn(5, 2 * l + 1, w) for l, w in enumerate(WIDTHS)]
    q = r(x)
    assert q.dtype == torch.float32 and q.shape == (5, r.dim())
    q.sum().backward()
    assert r.mix[1].grad is not None and r.probe[1].grad is not None


def test_per_pair_state():
    assert Readout([64, 8, 4], [4, 2]).per_pair_state() == 108


# ------------------------------------------------------------ completeness
def _rank_wrt_moments(fn, widths, seed=0):
    torch.manual_seed(seed)
    s = sum(w * (2 * l + 1) for l, w in enumerate(widths))
    x = torch.randn(s, dtype=F64)
    return jacobian_rank(lambda v: fn(unflatten(v[None], widths)), x)[0], s


def test_full_probes_are_locally_complete():
    # With every probe at full rank the readout keeps all S - 3 invariant
    # directions of the moments.
    widths = [8, 4, 4]
    r, s = _rank_wrt_moments(Readout(widths, dtype=F64), widths)
    assert r == s - 3


def test_small_probe_ranks_lose_three_directions():
    # probes with K_1 = C_2, K_2 = 2 leave three invariant directions of the
    # moments unresolved
    widths = [8, 4, 4]
    readout = Readout(widths, [4, 2], dtype=F64)
    with torch.no_grad():
        for m in readout.mix:
            if m.numel():
                m.normal_(0.0, 0.3)
    r, s = _rank_wrt_moments(readout, widths)
    assert r == s - 6


def test_q1111_is_redundant():
    # q_1111 = (q_n1)^2 adds one dependent feature per channel.
    widths = [5] * 5
    r0, _ = _rank_wrt_moments(lambda x: same_channel_invariants(x, ((2, 2, 2),)), widths)
    r1, _ = _rank_wrt_moments(lambda x: same_channel_invariants(x, ((2, 2, 2),), True), widths)
    assert r0 == r1 == 30


def test_flat_roundtrip():
    x = [torch.randn(1, 2 * l + 1, w, dtype=F64) for l, w in enumerate(WIDTHS)]
    for a, b in zip(x, unflatten(flat_moments(x), WIDTHS)):
        torch.testing.assert_close(a, b)


def test_negative_degree_is_refused():
    with pytest.raises(ValueError, match="l_max must be >= 0"):
        real_harmonics(torch.ones(2, 3, dtype=F64), -1)


@pytest.mark.parametrize("kw,message", [
    (dict(probe_ranks=[2, 2]), "probe_ranks needs one entry per degree"),
    (dict(gram_degrees=[1, 2], diag_degrees=[2, 3]), "both gram_degrees and diag_degrees"),
    (dict(triples=[(1, 1, 1)]), r"path \(1, 1, 1\) does not couple"),
    (dict(couplings=[(2, 1, 0)]), "does not couple"),
    (dict(diag_degrees=[3], diag_triples=[(1, 1, 3)]), "does not couple"),
])
def test_invalid_readouts_are_refused(kw, message):
    with pytest.raises(ValueError, match=message):
        Readout([8, 4, 3, 2], **kw)
