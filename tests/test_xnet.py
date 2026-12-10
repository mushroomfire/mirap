# Copyright 2025 Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""MIRAP-X (mirap/xnet.py, mirap/so2.py): edge frames and
Wigner matrices, frame independence of the SO(2) maps, O(3) invariance,
exact forces and virials, the force-loss gradient, the compiled path,
checkpoints, MoLE, the MD calculator, training, export and the config."""

import os

import numpy as np
import pytest
import torch

from mirap.common.data import read_xyz
from mirap.harmonics import real_harmonics
from mirap.model import MIRAPConfig, MIRAPModel, geometry_args
from mirap.rotop import _pair_sum_ref, _rotate_ref, kept_rows, pair_sum, rotate
from mirap.so2 import (edge_frames, tangent_basis, wigner_blocks, wigner_blocks_quadrature, wigner_full,
                       wigner_packed)
from mirap.train import (EFV, TrainConfig, batch_terms, build_store, fit_energy_reference,
                         load_model, loss_from_terms, save_checkpoint, train)

F64 = torch.float64
WEIGHTS = (20.0, 20.0, 5.0)              # TrainConfig's lambda_e, lambda_f, lambda_v
DATA = os.path.join(os.path.dirname(__file__), "data", "CrCoNi_train.xyz")
TYPES = ["Cr", "Co", "Ni"]
X = dict(channels=8, l_max=2, layers=2, radial_hidden=16, type_dim=4, heads=2)
VARIANTS = {
    "x": dict(xnet=X),
    # l <= 3 with orders m <= 1, no products, shorter cutoff
    "x_l3_m1": dict(xnet=dict(X, l_max=3, m_max=1, products=False, cutoff=3.5)),
    # three layers, one head, composition experts
    "x_mole": dict(neurons=[16, 8], mole_experts=3,
                   xnet=dict(X, layers=3, heads=1)),
    # per-type cutoffs
    "x_percut": dict(cutoff_radial_per_type=[5.0, 4.6, 4.8], cutoff_angular_per_type=[4.0, 3.6, 3.8],
                     xnet=dict(X, m_max=1)),
    # typewise ZBL (factor 1: r_out = R_a + R_b ~ 2.6-2.9 A, so the fixtures' pairs reach it),
    # l_max 4 and a shorter MIRAP-X cutoff
    "x_zbl": dict(zbl=3.0, zbl_typewise_factor=1.0, xnet=dict(X, l_max=4, cutoff=3.5)),
}


@pytest.fixture(scope="module")
def frames():
    return read_xyz(DATA)[:3]


def _setup(frames, dtype=F64, **kw):
    """A calibrated model with every zero-initialised residual made non-zero."""
    torch.manual_seed(0)
    base = dict(type_names=TYPES, cutoff_radial=5.0, cutoff_angular=4.0, widths=[8, 4, 3],
                     n_basis=6, neurons=[16])
    base.update(kw)
    cfg = MIRAPConfig(**base)
    store = build_store(frames, cfg, torch.device("cpu"), dtype)
    model = MIRAPModel(cfg, dtype=dtype)
    fit_energy_reference(model, store)
    model.calibrate([store.collate(list(range(store.n)))])
    g = torch.Generator().manual_seed(1)
    with torch.no_grad():
        model.w_out.copy_(0.3 * torch.randn(model.w_out.shape, generator=g, dtype=dtype))
        for _, p in model.xnet.named_parameters():
            p.add_(0.2 * torch.randn(p.shape, generator=g, dtype=dtype))
    return model, store


def _cluster(pos, types, model):
    pos = torch.as_tensor(pos, dtype=model.dtype)
    types = torch.as_tensor(types)
    d = pos[None, :, :] - pos[:, None, :]
    r = d.norm(dim=-1)
    out = {"atom_types": types}
    for tag, rc in (("rad", model.rc_radial), ("ang", model.rc_angular)):
        if model.per_type_cutoff:
            tab = model.rc_radial_pair if tag == "rad" else model.rc_angular_pair
            rc = tab[types][:, types]
        i, j = torch.nonzero((r < rc) & ~torch.eye(len(types), dtype=torch.bool), as_tuple=True)
        out.update({f"rij_{tag}": d[i, j], f"pair_i_{tag}": i, f"pair_j_{tag}": j})
    return out


def _efv(model, batch):
    with torch.enable_grad():
        return tuple(t.detach() for t in EFV(model)(batch, create_graph=False))


def _positions(seed, n=9):
    g = torch.Generator().manual_seed(seed)
    base = torch.tensor([[0, 0, 0], [2.4, 0, 0], [0, 2.4, 0], [0, 0, 2.4], [2.4, 2.4, 0],
                         [2.4, 0, 2.4], [0, 2.4, 2.4], [1.2, 1.2, 1.2], [-1.3, 0.4, 2.0]],
                        dtype=F64)[:n]
    return base + 0.15 * torch.randn(base.shape, generator=g, dtype=F64)


def _orthogonal(seed, proper):
    g = torch.Generator().manual_seed(seed)
    q, r = torch.linalg.qr(torch.randn(3, 3, generator=g, dtype=F64))
    q = q * torch.sign(torch.diagonal(r))
    if (torch.linalg.det(q) > 0) != proper:
        q = -q
    return q


# ---------------------------------------------------------------------------
# edge frames and Wigner matrices


def test_edge_frames_and_wigner_matrices():
    g = torch.Generator().manual_seed(0)
    e = torch.cat([torch.randn(500, 3, generator=g, dtype=F64),
                   torch.tensor([[0, 0, 1], [0, 0, -1], [1, 0, 0], [-1, 0, 0], [0, 1, 0],
                                 [0, -1, 0], [0, 0.6, -0.8], [0, 0.8, -0.6], [1e-12, 0, -1]],
                                dtype=F64)])
    e = e / e.norm(dim=-1, keepdim=True)
    R = edge_frames(e)
    z = torch.tensor([0.0, 0.0, 1.0], dtype=F64)
    torch.testing.assert_close(torch.einsum("eab,eb->ea", R, e), z.expand_as(e), atol=1e-14, rtol=0)
    torch.testing.assert_close(R @ R.transpose(1, 2), torch.eye(3, dtype=F64).expand_as(R),
                               atol=1e-14, rtol=0)
    assert bool((torch.linalg.det(R) > 0.999999).all())
    L = 4
    D = wigner_blocks(R, L)
    u = torch.randn(40, 3, generator=g, dtype=F64)
    u = u / u.norm(dim=-1, keepdim=True)
    yu, yr = real_harmonics(u, L), real_harmonics(torch.einsum("eab,kb->eka", R, u), L)
    ye = real_harmonics(e, L)
    for l in range(L + 1):
        sl = slice(l * l, (l + 1) * (l + 1))
        torch.testing.assert_close(torch.einsum("eij,kj->eki", D[l], yu[:, sl]), yr[..., sl],
                                   atol=1e-13, rtol=0)
        torch.testing.assert_close(D[l] @ D[l].transpose(1, 2),
                                   torch.eye(2 * l + 1, dtype=F64).expand_as(D[l]),
                                   atol=1e-13, rtol=0)
        # the edge in its own frame has only the order m = 0, of value P_l(1) = 1
        v = torch.einsum("eij,ej->ei", D[l], ye[:, sl])
        expect = torch.zeros_like(v)
        expect[:, l] = 1.0
        torch.testing.assert_close(v, expect, atol=1e-13, rtol=0)


def test_wigner_recursion_equals_quadrature():
    """The coupling recursion for D^l is exact: it reproduces the quadrature
    definition to rounding, with first and second derivatives."""
    g = torch.Generator().manual_seed(3)
    e = torch.randn(200, 3, generator=g, dtype=F64)
    e = (e / e.norm(dim=-1, keepdim=True)).requires_grad_(True)
    R = edge_frames(e)
    new, ref = wigner_blocks(R, 4), wigner_blocks_quadrature(R, 4)
    for a, b in zip(new, ref):
        torch.testing.assert_close(a, b, atol=1e-13, rtol=0)
    full = wigner_full(R, 4)
    assert full.shape == (200, 25, 25)
    quad = torch.zeros_like(full.detach())
    for l, b in enumerate(ref):
        quad[:, l * l:(l + 1) ** 2, l * l:(l + 1) ** 2] = b.detach()
    torch.testing.assert_close(full.detach(), quad, atol=1e-13, rtol=0)
    # derivatives through the frame match the quadrature's
    res = []
    for blocks in (new, ref):
        D = sum(x.sum() * (l + 1) for l, x in enumerate(blocks))
        (g1,) = torch.autograd.grad(D, e, create_graph=True, retain_graph=True)
        (g2,) = torch.autograd.grad((g1 ** 2).sum(), e, retain_graph=True)
        res.append((g1.detach(), g2))
    torch.testing.assert_close(res[0][0], res[1][0], atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(res[0][1], res[1][1], atol=1e-10, rtol=1e-10)


def _rot_inputs(device, dtype, P=37, L=2, M=2, K=24):
    """Packed kept rows of real Wigner matrices, lab-row features x and
    kept-row features y."""
    g = torch.Generator().manual_seed(4)
    e = torch.randn(P, 3, generator=g, dtype=F64)
    dp = wigner_packed(edge_frames(e / e.norm(dim=-1, keepdim=True)), L, M).to(device, dtype)
    x = torch.randn(P, (L + 1) ** 2, K, generator=g, dtype=F64).to(device, dtype)
    y = torch.randn(P, kept_rows(L, M), K, generator=g, dtype=F64).to(device, dtype)
    return dp, x, y


def _kept_lab_rows(L, M):
    return [l * l + l + m for l in range(L + 1) for m in range(-min(l, M), min(l, M) + 1)]


LM = [(2, 2), (2, 1), (3, 1), (3, 0), (4, 2)]


@pytest.mark.parametrize("L,M", [pytest.param(*lm, marks=pytest.mark.slow) if lm[0] == 4 else lm
                                 for lm in LM])
@pytest.mark.parametrize("trans", [False, True])
def test_rotation_ops_match_dense_and_are_closed_under_differentiation(trans, L, M):
    dp, x, y = _rot_inputs("cpu", F64, L=L, M=M)
    inp = y if trans else x
    torch.testing.assert_close(rotate(dp, inp, trans, L, M), _rotate_ref(dp, inp, trans, L, M))
    torch.testing.assert_close(pair_sum(y, x, L, M), _pair_sum_ref(y, x, L, M))
    # the op equals the dense Wigner matrix restricted to the kept rows:
    # (D x)[kept] and Dᵀ y (y zero outside the kept rows)
    e = torch.nn.functional.normalize(
        torch.randn(5, 3, generator=torch.Generator().manual_seed(1), dtype=F64), dim=-1)
    full = wigner_full(edge_frames(e), L)
    pk = wigner_packed(edge_frames(e), L, M)
    kept = _kept_lab_rows(L, M)
    if trans:
        ys = torch.zeros(5, (L + 1) ** 2, y.shape[2], dtype=F64)
        ys[:, kept] = y[:5]
        torch.testing.assert_close(rotate(pk, y[:5], True, L, M), torch.bmm(full.transpose(1, 2), ys))
    else:
        torch.testing.assert_close(rotate(pk, x[:5], False, L, M), torch.bmm(full, x[:5])[:, kept])
    args = [a.detach().requires_grad_(True) for a in (dp[:6], inp[:6])]
    assert torch.autograd.gradcheck(lambda d, v: rotate(d, v, trans, L, M), args)
    assert torch.autograd.gradgradcheck(lambda d, v: rotate(d, v, trans, L, M), args)
    args = [a.detach().requires_grad_(True) for a in (y[:6], x[:6])]
    assert torch.autograd.gradcheck(lambda a, b: pair_sum(a, b, L, M), args)
    assert torch.autograd.gradgradcheck(lambda a, b: pair_sum(a, b, L, M), args)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton kernels need a GPU")
@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
@pytest.mark.parametrize("K", [24, 64, 128, 200])
@pytest.mark.parametrize("trans", [False, True])
@pytest.mark.parametrize("L,M", [(2, 2), (3, 1)])
def test_triton_rotation_kernels_match_the_dense_reference(dtype, K, trans, L, M):
    dp, x, y = _rot_inputs("cuda", dtype, P=1001, L=L, M=M, K=K)
    tol = dict(atol=1e-12, rtol=1e-12) if dtype == F64 else dict(atol=2e-5, rtol=2e-5)
    inp, out = (y, x) if trans else (x, y)
    torch.testing.assert_close(rotate(dp, inp, trans, L, M), _rotate_ref(dp, inp, trans, L, M), **tol)
    torch.testing.assert_close(pair_sum(y, x, L, M), _pair_sum_ref(y, x, L, M), **tol)
    # first and second derivatives agree between the kernels and the dense maths
    def run(rot, ps):
        d, a, b = (t.detach().clone().requires_grad_(True) for t in (dp, inp, out))
        kr, lab = (a, b) if trans else (b, a)
        z = (rot(d, a, trans, L, M) * b).sum() + (ps(kr, lab, L, M) ** 2).sum()
        g = torch.autograd.grad(z, (d, a, b), create_graph=True)
        zz = sum((t ** 2).sum() for t in g)
        return [t.detach() for t in g] + [t.detach() for t in torch.autograd.grad(zz, (d, a, b))]
    for u, v in zip(run(rotate, pair_sum), run(_rotate_ref, _pair_sum_ref)):
        assert float((u - v).norm() / v.norm()) < (1e-12 if dtype == F64 else 1e-5)


def _fused_inputs(device, dtype, L, M, C, N=23, P=301):
    """Packed kept rows of real Wigner matrices, node features, sorted centres,
    gains, order-layout outputs and weights of a random edge list, and the
    tangent basis of the Wigner matrices (empty for truncated rows)."""
    g = torch.Generator().manual_seed(5)
    e = torch.randn(P, 3, generator=g, dtype=F64)
    blocks = wigner_blocks(edge_frames(e / e.norm(dim=-1, keepdim=True)), L)
    out = [wigner_packed(edge_frames(e / e.norm(dim=-1, keepdim=True)), L, M),
           torch.randn(N, (L + 1) ** 2, C, generator=g, dtype=F64),
           torch.randn(P, L + 1, 2 * C, generator=g, dtype=F64),
           torch.randn(P, kept_rows(L, M), C, generator=g, dtype=F64), torch.randn(P, C, generator=g, dtype=F64)]
    pi = torch.randint(0, N, (P,), generator=g).sort().values
    pj = torch.randint(0, N, (P,), generator=g)
    tb = tangent_basis(blocks, M)
    return [t.to(device, dtype) for t in out] + [pi.to(device), pj.to(device), tb.to(device, dtype)]


class _ProjectGrad(torch.autograd.Function):
    """The identity on D whose backward projects the gradient onto the tangent
    basis: the reference of the fused operations, which return their
    gradients with respect to D projected (mirap/xfused.py)."""

    @staticmethod
    def forward(ctx, dp, tb, l_max):
        ctx.save_for_backward(tb)
        ctx.l_max = l_max
        return dp.clone()

    @staticmethod
    def backward(ctx, g):
        from mirap.xfused import _project
        tb, = ctx.saved_tensors
        return _project(g, tb, ctx.l_max), None, None


def _fused_ops(reference, tb, L, M):
    """(gather_rotate, rotate_scatter) with the signature of the references."""
    from mirap.xfused import _gr_ref, _rs_ref, gather_rotate, rotate_scatter
    if reference:
        return (lambda n, pi, pj, dp, g: _gr_ref(n, pi, pj, _ProjectGrad.apply(dp, tb, L), g, L, M),
                lambda y, dp, w, pi, N: _rs_ref(y, _ProjectGrad.apply(dp, tb, L), w, pi, N, L, M))
    return (lambda n, pi, pj, dp, g: gather_rotate(n, pi, pj, dp, g, tb, True, L, M),
            lambda y, dp, w, pi, N: rotate_scatter(y, dp, w, pi, tb, True, N, L, M))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton kernels need a GPU")
@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
@pytest.mark.parametrize("C", [8, 24, 64, 100])
@pytest.mark.parametrize("L,M", [(1, 0), (2, 2), (3, 1), (4, 2), (4, 4)])
def test_fused_edge_kernels_match_the_reference(dtype, C, L, M):
    dp, n, gains, y, w, pi, pj, tb = _fused_inputs("cuda", dtype, L, M, C)
    N = n.shape[0]
    tol = 1e-12 if dtype == F64 else 1e-5

    def run(gr, rs):
        a = [t.detach().clone().requires_grad_(True) for t in (n, dp, gains, y, w)]
        o, agg = gr(a[0], pi, pj, a[1], a[2]), rs(a[3], a[1], a[4], pi, N)
        z = (o * o.detach().flip(0)).sum() + (agg * agg.detach().flip(0)).sum()
        return [o.detach(), agg.detach()] + [t.detach() for t in torch.autograd.grad(z, a)]
    for u, v in zip(run(*_fused_ops(False, tb, L, M)), run(*_fused_ops(True, tb, L, M))):
        assert float((u - v).norm() / v.norm()) < tol


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("C", [8, 24, 100])
@pytest.mark.parametrize("L,M", [(1, 0), (2, 2), (3, 1), (4, 2), (4, 4)])
def test_fused_edge_operations_are_twice_differentiable(device, C, L, M):
    """The second derivatives of the fused operations (the backward of their
    backward: the force-loss gradients of training) against those of the
    reference maths, which autograd differentiates itself; float64. On the CPU
    the operations run the reference maths inside, so the test checks the
    derivative formulas; on a GPU also the Triton kernels."""
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("no GPU")
    from mirap.xfused import _gr_ref, _rs_ref
    dp, n, gains, y, w, pi, pj, tb = _fused_inputs(device, F64, L, M, C)
    N = n.shape[0]
    g = torch.Generator().manual_seed(9)
    rnd = lambda t: torch.randn(t.shape, generator=g, dtype=F64).to(device)  # noqa: E731

    def run(gr, rs):
        a = [t.detach().clone().requires_grad_(True) for t in (n, dp, gains, y, w)]
        o, agg = gr(a[0], pi, pj, a[1], a[2]), rs(a[3], a[1], a[4], pi, N)
        z = (o * w_o).sum() + (agg * w_a).sum()
        g1 = torch.autograd.grad(z, a, create_graph=True)
        g2 = torch.autograd.grad(sum((u * v).sum() for u, v in zip(g1, w_g)), a)
        return [t.detach() for t in g1] + list(g2)
    torch.manual_seed(3)
    w_o = rnd(_gr_ref(n, pi, pj, dp, gains, L, M))
    w_a = rnd(_rs_ref(y, dp, w, pi, N, L, M))
    w_g = [rnd(t) for t in (n, dp, gains, y, w)]
    for u, v in zip(run(*_fused_ops(False, tb, L, M)), run(*_fused_ops(True, tb, L, M))):
        assert float((u - v).norm() / v.norm()) < 1e-12


def test_tangent_basis_spans_the_derivatives_of_the_wigner_matrices():
    """Every derivative of D^l(R(e)) with respect to the edge vector lies in
    the span of the orthonormal tangent basis (the projection of the fused
    operations loses nothing), including edges along the chart boundaries."""
    g = torch.Generator().manual_seed(4)
    e = torch.randn(60, 3, generator=g, dtype=F64)
    e[:4] = torch.tensor([[0, 0, 1.0], [0, 0, -1.0], [0.3, 0, -0.5], [1.0, 0, 0]], dtype=F64)
    L = 4
    tb = tangent_basis(wigner_blocks(edge_frames(e / e.norm(dim=-1, keepdim=True)), L))
    assert tb.shape == (60, 3, sum((2 * l + 1) ** 2 for l in range(L + 1)))
    o = 0
    for l in range(L + 1):
        k = (2 * l + 1) ** 2
        gram = torch.einsum("pas,pbs->pab", tb[:, :, o:o + k], tb[:, :, o:o + k])
        torch.testing.assert_close(gram, torch.eye(3, dtype=F64).expand(60, 3, 3) * (l > 0), atol=1e-13, rtol=0)
        o += k
    for k in range(3):
        v = torch.zeros_like(e)
        v[:, k] = 1.0
        _, dD = torch.func.jvp(lambda x: wigner_packed(edge_frames(x / x.norm(dim=-1, keepdim=True)), L), (e,), (v,))
        from mirap.xfused import _project
        torch.testing.assert_close(_project(dD, tb, L), dD, atol=1e-12, rtol=0)
    assert tangent_basis(wigner_blocks(edge_frames(e / e.norm(dim=-1, keepdim=True)), L), 2).numel() == 0


@pytest.mark.parametrize("variant", ["x", "x_l3_m1", "x_mole", "x_zbl"])
def test_fused_messages_give_the_training_gradients(frames, variant):
    """The force-loss gradients of every parameter (second derivatives through
    the messages) with the fused edge operations equal those of the plain
    path (float64)."""
    model, store = _setup(frames, **VARIANTS[variant])
    batch = store.collate([0, 1])

    def grads(fused, hessian=True):
        model.xnet.fused(fused, hessian)
        model.zero_grad()
        e, f, v = EFV(model)(batch, create_graph=True)
        loss = (e * e).sum() + (f * f).sum() + (v * v).sum()
        loss.backward()
        return {k: p.grad.detach().clone() for k, p in model.named_parameters() if p.grad is not None}
    ref = grads(False)
    for hessian in (True, False):                     # (training: hessian false)
        out = grads(True, hessian)
        assert ref.keys() == out.keys() and any("so2" in k for k in ref)
        for k in ref:
            torch.testing.assert_close(out[k], ref[k], atol=1e-11, rtol=1e-10, msg=k)
    model.xnet.fused(False)


@pytest.mark.parametrize("variant", ["x", "x_zbl"])
def test_fused_messages_give_exact_second_derivatives_in_the_positions(frames, variant):
    """Hessian-vector products of the energy in the pair vectors: the fused
    path, whose tangent basis follows the edges (XNet.fused(hessian=True)),
    equals the plain path; with hessian=False (training) the change of the
    basis is left out and they differ."""
    model, store = _setup(frames, **VARIANTS[variant])
    geom = geometry_args(store.collate([0, 1]))
    g = torch.Generator().manual_seed(2)
    vr, va = (torch.randn(t.shape, generator=g, dtype=F64) for t in geom[:2])

    def hvp(fused, hessian=True):
        model.xnet.fused(fused, hessian)
        a, b = (t.detach().clone().requires_grad_(True) for t in geom[:2])
        e = model(a, b, *geom[2:]).sum()
        ga, gb = torch.autograd.grad(e, (a, b), create_graph=True)
        out = torch.autograd.grad((ga * vr).sum() + (gb * va).sum(), (a, b))
        return torch.cat([t.reshape(-1) for t in out])
    ref, exact, approx = hvp(False), hvp(True), hvp(True, False)
    model.xnet.fused(False)
    torch.testing.assert_close(exact, ref, atol=1e-10, rtol=1e-10)
    assert float((approx - ref).norm()) > 1e-6 * float(ref.norm())


@pytest.mark.parametrize("mode", ["recompute", "fused", "fused_recompute"])
@pytest.mark.parametrize("variant", ["x", "x_l3_m1", "x_zbl"])
def test_md_paths_of_the_messages_match(frames, variant, mode):
    """Recomputed messages and the fused edge operations (mirap/xfused.py; on
    the CPU their reference maths) give the energies, forces and virials of
    the training path."""
    model, store = _setup(frames, **VARIANTS[variant])
    batches = (store.collate([0, 1]), _cluster(_positions(6), [0, 1, 2, 2, 1, 0, 0, 1, 2], model))
    ref = [_efv(model, b) for b in batches]
    model.xnet.fused("fused" in mode).recompute("recompute" in mode)
    for b, r in zip(batches, ref):
        for u, v in zip(_efv(model, b), r):
            torch.testing.assert_close(u, v, atol=1e-12, rtol=1e-12)


def test_frames_are_twice_differentiable_along_the_axes():
    e = torch.tensor([[0, 0, 1], [0, 0, -1], [1, 0, 0], [0, -1, 0], [0.3, -0.2, -0.9]],
                     dtype=F64, requires_grad=True)
    w = [torch.randn(5, 2 * l + 1, 2 * l + 1, dtype=F64) for l in range(4)]
    D = wigner_blocks(edge_frames(e / e.norm(dim=-1, keepdim=True)), 3)
    s = sum((d * wl).sum() for d, wl in zip(D, w))
    g1, = torch.autograd.grad(s, e, create_graph=True)
    g2, = torch.autograd.grad((g1 * g1).sum(), e)
    assert bool(torch.isfinite(g1).all()) and bool(torch.isfinite(g2).all())


def test_messages_do_not_depend_on_the_frame_azimuth(frames):
    """Turning every edge frame about z by its own random angle (another
    valid frame) leaves the layer's output unchanged."""
    import mirap.xnet as xn
    model, _ = _setup(frames, **VARIANTS["x"])
    b = _cluster(_positions(3), [0, 1, 2, 0, 1, 2, 0, 1, 2], model)
    ref = _efv(model, b)
    orig = xn.edge_frames

    def turned(e):
        R = orig(e)
        phi = torch.rand(e.shape[0], generator=torch.Generator().manual_seed(5),
                         dtype=e.dtype) * 6.283
        c, s = torch.cos(phi), torch.sin(phi)
        o, z = torch.ones_like(c), torch.zeros_like(c)
        Rz = torch.stack([torch.stack([c, -s, z], -1), torch.stack([s, c, z], -1),
                          torch.stack([z, z, o], -1)], -2)
        return Rz @ R
    xn.edge_frames = turned
    try:
        out = _efv(model, b)
    finally:
        xn.edge_frames = orig
    for a, c in zip(out, ref):
        torch.testing.assert_close(a, c, atol=1e-12, rtol=1e-12)


# ---------------------------------------------------------------------------
# symmetry and exact derivatives


@pytest.mark.parametrize("proper", [True, False])
@pytest.mark.parametrize("variant", list(VARIANTS))
def test_rotation_reflection_translation_permutation(frames, variant, proper):
    model, _ = _setup(frames, **VARIANTS[variant])
    pos = _positions(1)
    types = torch.tensor([0, 1, 2, 0, 1, 2, 2, 1, 0])
    e0, f0, v0 = _efv(model, _cluster(pos, types, model))
    Q = _orthogonal(2, proper)
    e1, f1, _ = _efv(model, _cluster(pos @ Q.T + torch.tensor([1.0, -2.0, 0.5], dtype=F64),
                                     types, model))
    torch.testing.assert_close(e1, e0, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(f1, f0 @ Q.T, atol=1e-11, rtol=1e-11)
    perm = torch.randperm(len(types), generator=torch.Generator().manual_seed(4))
    e2, f2, _ = _efv(model, _cluster(pos[perm], types[perm], model))
    torch.testing.assert_close(e2, e0[perm], atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(f2, f0[perm], atol=1e-11, rtol=1e-11)


@pytest.mark.parametrize("variant", list(VARIANTS))
def test_forces_and_virial_match_finite_differences(frames, variant):
    model, store = _setup(frames, **VARIANTS[variant])
    for batch in (store.collate([0]), _cluster(_positions(6), [0, 1, 2, 2, 1, 0, 0, 1, 2], model)):
        ei, f, v = _efv(model, batch)
        geom = geometry_args(batch)

        def energy(rr, ra):
            """The total energy: the model's forward plus the additive ZBL."""
            with torch.no_grad():
                e = float(model(rr, ra, *geom[2:]).sum())
                if model.has_zbl:
                    e += float(model.zbl_pair(geom[6], geom[4], geom[5], ra)[0].sum())
                return e
        h = 1e-5
        for k in (0, 3):
            for a in range(3):
                d = torch.zeros(3, dtype=F64)
                d[a] = h
                es = []
                for s in (1.0, -1.0):
                    rr, ra = geom[0].clone(), geom[1].clone()
                    for rij, pi, pj in ((rr, geom[2], geom[3]), (ra, geom[4], geom[5])):
                        rij[pi == k] -= s * d
                        rij[pj == k] += s * d
                    es.append(energy(rr, ra))
                fd = -(es[0] - es[1]) / (2 * h)
                assert abs(fd - float(f[k, a])) < 1e-6 * max(1.0, abs(fd)), (variant, k, a)
        w = v.sum(0).view(3, 3)
        h = 1e-6
        for a in range(3):
            for b in range(3):
                es = []
                for s in (1.0, -1.0):
                    eps = torch.eye(3, dtype=F64)
                    eps[a, b] += s * h
                    es.append(energy(geom[0] @ eps.T, geom[1] @ eps.T))
                fd = -(es[0] - es[1]) / (2 * h)
                assert abs(fd - float(w[a, b])) < 1e-5 * max(1.0, abs(fd)), (variant, a, b)


def test_force_loss_gradient_matches_finite_differences(frames):
    """The double backward through the frames, Wigner matrices and SO(2)
    maps: d(loss)/d(parameter) against central differences."""
    model, store = _setup(frames, **VARIANTS["x"])
    batch = store.collate([0, 1])

    def loss():
        ei, f, v = EFV(model)(batch, create_graph=True)
        return loss_from_terms(batch_terms(ei, f, v, batch), WEIGHTS)
    model.zero_grad()
    loss().backward()
    names = ["xnet.layers.0.so2_0.weight", "xnet.layers.1.so2_m.0.weight", "xnet.layers.0.rad2.weight",
             "xnet.layers.1.att1.weight", "xnet.layers.0.xs_prodw", "xnet.init0.weight"]
    params = dict(model.named_parameters())
    h = 1e-6
    for n in names:
        p = params[n]
        idx = tuple(int(i) for i in torch.nonzero(p.grad.abs() == p.grad.abs().max())[0])
        with torch.no_grad():
            p[idx] += h
        lp = float(loss())
        with torch.no_grad():
            p[idx] -= 2 * h
        lm = float(loss())
        with torch.no_grad():
            p[idx] += h
        fd = (lp - lm) / (2 * h)
        assert abs(fd - float(p.grad[idx])) < 1e-5 * max(1.0, abs(fd)), (n, fd, float(p.grad[idx]))


def test_starts_as_a_local_model(frames):
    """With the zero-initialised residual outputs the features depend only
    on the atom's own q̂ and element: a distant atom's position does not
    change another atom's energy beyond q̂'s reach."""
    torch.manual_seed(0)
    cfg = MIRAPConfig(**dict(type_names=TYPES, cutoff_radial=5.0, cutoff_angular=4.0,
                                  widths=[8, 4, 3], n_basis=6, neurons=[16], xnet=X))
    model = MIRAPModel(cfg, dtype=F64)
    for layer in model.xnet.layers:
        for lin in list(layer.mix) + [layer.ffn2] + list(layer.vec):
            assert not lin.weight.any()
        assert not layer.xs_prodw.any()
    with torch.no_grad():
        model.w_out.normal_(0.0, 0.3)
    # atom 0 sees atom 1 (3.5 Å) which sees atom 2 (7 Å from atom 0)
    e = []
    for x2 in (7.0, 7.3):
        b = _cluster([[0, 0, 0], [3.5, 0, 0], [x2, 0, 0]], [0, 1, 2], model)
        e.append(float(_efv(model, b)[0][0]))
    assert e[0] == e[1]


@pytest.mark.parametrize("variant", ["x", "x_l3_m1", "x_mole"])
def test_symmetric_sites_have_smooth_forces(frames, tmp_path, variant):
    """Crystals whose atoms sit on inversion centres (odd-l features vanish
    by symmetry): zero forces, and forces linear in a small displacement
    (F / δ constant from 1e-6 to 1e-3 Å): the norm must not amplify the
    vanishing blocks."""
    from ase.build import bulk

    from mirap.calculator import MIRAPCalculator
    model, _ = _setup(frames, **VARIANTS[variant])
    path = str(tmp_path / "x.pt")
    save_checkpoint(path, model, {})
    calc = MIRAPCalculator(path, dtype=F64)
    fcc = bulk("Ni", "fcc", a=3.52, cubic=True).repeat((2, 2, 2))
    b2 = bulk("Cr", "bcc", a=2.88, cubic=True).repeat((2, 2, 2))
    b2.set_chemical_symbols(["Cr", "Ni"] * 8)
    for atoms in (fcc, b2):
        atoms.calc = calc
        assert np.abs(atoms.get_forces()).max() < 1e-10
        k = []
        for d in (1e-6, 1e-5, 1e-4, 1e-3):
            a = atoms.copy()
            a.calc = calc
            a.positions[0, 0] += d
            f = a.get_forces()
            k.append(f[0, 0] / d)
            assert np.abs(f).max() < 1e2 * d
        assert abs(k[0]) > 1e-3
        np.testing.assert_allclose(k, k[0], rtol=1e-3)


def test_layer_updates_do_not_grow_with_the_stream(frames):
    """Pre-norm: every sub-layer reads normalised features, so a layer's
    update (output minus input) stays of the same size for the stream h,
    10³ h and 10⁶ h, and converges as the stream grows (the earlier
    sub-layers' updates become negligible next to it). Without pre-norm
    the products alone grow as the square of the stream."""
    model, store = _setup(frames, **VARIANTS["x"])
    batch = store.collate([0])
    geom = geometry_args(batch)
    xn = model.xnet
    rij, pi, pj, types = geom[1], geom[4], geom[5], geom[6]
    from mirap.radial import chebyshev, envelope
    r = rij.norm(dim=-1)
    fc = envelope(r, xn.rc)
    f = chebyshev(r, xn.rc, xn.xc.n_basis) * fc.unsqueeze(-1)
    D = wigner_packed(edge_frames(rij / r.unsqueeze(-1)), xn.xc.l_max)
    N = types.shape[0]
    inv = torch.rsqrt(fc.new_zeros(N).index_add(0, pi, fc * fc) + 0.25)
    emb = xn.type_emb[types]
    g = torch.Generator().manual_seed(9)
    h = [torch.randn(N, 2 * l + 1, xn.xc.channels, generator=g, dtype=F64)
         for l in range(xn.xc.l_max + 1)]
    layer = xn.layers[0]
    def update(scale):
        x = [scale * t for t in h]
        with torch.no_grad():
            return [o - t for o, t in zip(layer(x, emb, pi, pj, f, fc, D, D.new_empty(0), inv), x)]
    u1, u3, u6 = update(1.0), update(1e3), update(1e6)
    for a, b, c in zip(u1, u3, u6):
        size = float(a.abs().max())
        assert size > 1e-3
        assert float(b.abs().max()) < 10 * size and float(c.abs().max()) < 10 * size
        torch.testing.assert_close(b, c, atol=1e-2 * size, rtol=0)


def test_scales_and_product_weights_are_adamw_parameters(frames):
    from mirap.optim import HybridMuon
    model, _ = _setup(frames, **VARIANTS["x"])
    names = [n for n, _ in model.named_parameters()]
    assert any(".xs_" in n for n in names)
    opt = HybridMuon(model.named_parameters(), 1e-3, 1e-3,
                     adam_names=("gamma_", "beta_", "u_", "type_emb", "mole_", "ap_", "bias", "xs_"))
    muon = {id(p) for o in opt.opts if not isinstance(o, torch.optim.AdamW)
            for g in o.param_groups for p in g["params"]}
    for n, p in model.named_parameters():
        if n.split(".")[-1].startswith("xs_"):
            assert id(p) not in muon, n
    assert id(model.xnet.layers[0].so2_0.weight) in muon


# ---------------------------------------------------------------------------
# compiled path, checkpoints, MoLE, calculators, training, export, config


@pytest.mark.slow
@pytest.mark.parametrize("order", [("eager", "fx"), ("fx", "eager")])
@pytest.mark.parametrize("variant", ["x", "x_mole", "x_l3_m1", "x_zbl"])
def test_compiled_graph_matches_eager(frames, variant, order):
    """Both orders: the trainer traces first and calls the eager path only at
    the end of an epoch, so nothing made under tracing may be cached. Empty
    caches: no constant may be computed for the first time under tracing
    (l_max 3 without products needs a Gaunt tensor nothing else made)."""
    from mirap.coupling import gaunt
    from mirap.so2 import _coupling_np
    _coupling_np.cache_clear()
    gaunt.cache_clear()
    model, store = _setup(frames, **VARIANTS[variant])
    batch = store.collate([0, 2])
    outs = []
    for mode in order:
        efv = EFV(model, mode)
        model.zero_grad()
        ei, f, v = efv(batch, create_graph=True)
        loss_from_terms(batch_terms(ei, f, v, batch), WEIGHTS).backward()
        outs.append((ei.detach(), f.detach(), v.detach(),
                     {k: p.grad.clone() for k, p in model.named_parameters() if p.grad is not None}))
    for x, y in zip(outs[0][:3], outs[1][:3]):
        torch.testing.assert_close(y, x)
    assert outs[0][3].keys() == outs[1][3].keys()
    assert any(k.startswith("xnet.layers.1.so2_m") for k in outs[0][3])
    for k in outs[0][3]:
        torch.testing.assert_close(outs[1][3][k], outs[0][3][k], atol=1e-10, rtol=1e-7)


@pytest.mark.parametrize("mode", ["eager", pytest.param("fx", marks=pytest.mark.slow)])
@pytest.mark.parametrize("variant", ["x_l3_m1", "x_mole_short", "x_zbl"])
def test_pairs_beyond_the_x_cutoff_are_skipped(frames, monkeypatch, variant, mode):
    """xnet cutoff below the angular one: the trainer passes MIRAP-X only the
    pairs within it, with the result of all pairs (the others contribute
    exactly zero)."""
    kw = VARIANTS[variant] if variant in VARIANTS else dict(
        VARIANTS["x_mole"], xnet=dict(VARIANTS["x_mole"]["xnet"], cutoff=3.2))
    model, store = _setup(frames, **kw)
    batch = store.collate([0, 2])
    assert model.x_subset
    n_x = model.x_pair_index(batch["rij_ang"]).numel()
    assert 0 < n_x < batch["rij_ang"].shape[0]

    def run():
        efv = EFV(model, mode)
        model.zero_grad()
        ei, f, v = efv(batch, create_graph=True)
        loss_from_terms(batch_terms(ei, f, v, batch), WEIGHTS).backward()
        return (ei.detach(), f.detach(), v.detach(),
                {k: p.grad.clone() for k, p in model.named_parameters() if p.grad is not None})
    sub = run()
    monkeypatch.setattr(MIRAPModel, "x_subset", property(lambda self: False))
    full = run()
    for x, y in zip(sub[:3], full[:3]):
        torch.testing.assert_close(x, y, atol=1e-12, rtol=1e-12)
    assert sub[3].keys() == full[3].keys()
    for k in full[3]:
        torch.testing.assert_close(sub[3][k], full[3][k], atol=1e-12, rtol=1e-10)


@pytest.mark.parametrize("variant", ["x", "x_mole"])
def test_checkpoint_round_trip(frames, tmp_path, variant):
    model, store = _setup(frames, **VARIANTS[variant])
    path = str(tmp_path / "x.pt")
    save_checkpoint(path, model, {"epoch": 1})
    loaded = load_model(path, dtype=F64)
    assert loaded.cfg.xnet == model.cfg.xnet
    for a, b in zip(_efv(loaded, store.collate([0, 1])), _efv(model, store.collate([0, 1]))):
        assert torch.equal(a, b)


def test_mole_merge_keeps_the_function(frames):
    from mirap.mole import merge
    model, _ = _setup(frames, **VARIANTS["x_mole"])
    merged = merge(model, {"Cr": 1, "Co": 1, "Ni": 2})
    comp = torch.tensor([[0.25, 0.25, 0.5]], dtype=F64).expand(9, 3)
    b = _cluster(_positions(8), [0, 1, 2, 2, 1, 0, 2, 2, 1], model)
    for x, y in zip(_efv(merged, b), _efv(model, {**b, "atom_comp": comp})):
        torch.testing.assert_close(x, y, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("variant", ["x", "x_mole"])
def test_md_calculator_matches_the_reference(frames, tmp_path, variant):
    from ase.build import bulk

    from mirap.calculator import MIRAPCalculator, MIRAPMDCalculator
    model, _ = _setup(frames, **VARIANTS[variant])
    path = str(tmp_path / "x.pt")
    save_checkpoint(path, model, {})
    ref, md = MIRAPCalculator(path, dtype=F64), MIRAPMDCalculator(path, dtype=F64, skin=1.0)
    atoms = bulk("Ni", "fcc", a=3.52, cubic=True).repeat((2, 1, 1))
    atoms.set_chemical_symbols(["Cr", "Co", "Ni", "Ni", "Co", "Ni", "Cr", "Ni"])
    rng = np.random.default_rng(0)
    for step in (0.0, 0.05, 0.1, 0.3):
        a = atoms.copy()
        a.positions += step * rng.standard_normal(a.positions.shape)
        out = []
        for calc in (ref, md):
            a.calc = calc
            out.append((a.get_potential_energy(), a.get_forces().copy(), a.get_stress().copy()))
        (e1, f1, s1), (e2, f2, s2) = out
        assert abs(e1 - e2) < 1e-9 * max(1.0, abs(e1))
        np.testing.assert_allclose(f2, f1, atol=1e-9, rtol=0)
        np.testing.assert_allclose(s2, s1, atol=1e-9, rtol=0)


@pytest.mark.slow
@pytest.mark.parametrize("compile_", [False, True])
def test_short_training_runs(tmp_path, compile_):
    cfg = MIRAPConfig(**dict(type_names=TYPES, cutoff_radial=5.0, cutoff_angular=4.0,
                                  widths=[8, 4, 3], n_basis=6, neurons=[16], xnet=X))
    tc = TrainConfig(**dict(train_xyz=DATA, valid_ratio=0.2, out_dir=str(tmp_path), epochs=3, batch_size=4,
                                 lr=3e-3, lr_min=1e-3, device="cpu",
                                 compile=compile_, compile_backend="fx"))
    train(cfg, tc, log=lambda *a: None)
    rows = [r for r in open(tmp_path / "loss.out") if not r.startswith("#")]
    assert float(rows[-1].split()[7]) < float(rows[0].split()[7])
    model = load_model(str(tmp_path / "mirap_final.pt"))
    assert model.xnet is not None and any(l.mix[1].weight.abs().sum() > 0 for l in model.xnet.layers)
    # MIRAP-X: the ML-IAP model for LAMMPS is written with it (no mirap.txt: not a mirap/kk model)
    mliap = torch.load(tmp_path / "mirap_mliap.pt", weights_only=False)
    assert mliap.element_types == list(TYPES) and not (tmp_path / "mirap.txt").exists()


def test_export_refuses_and_invalid_configs_fail(frames, tmp_path):
    from mirap.export import export_mirap
    model, _ = _setup(frames, **VARIANTS["x"])
    with pytest.raises(NotImplementedError, match="MIRAP-X"):
        export_mirap(model, str(tmp_path / "x.txt"))
    bad = [dict(xnet=dict(X, heads=3)), dict(xnet=dict(X, l_max=0)), dict(xnet=dict(X, m_max=3)),
           dict(xnet=dict(X, cutoff=4.5)), dict(xnet=dict(X, foo=1)), dict(xnet=dict(X, envelope="x")),
           dict(xnet=X, mp=dict(channels=4, l_max=1))]
    for kw in bad:
        with pytest.raises(ValueError):
            MIRAPConfig(**dict(type_names=TYPES, cutoff_radial=5.0, cutoff_angular=4.0,
                                    **kw)).validate()
    with pytest.raises(NotImplementedError):
        model.energy_from_sums({}, torch.zeros(1, dtype=torch.long))


def test_zbl_is_active_in_the_fixtures(frames):
    """The x_zbl variant really has pairs inside the ZBL window."""
    model, store = _setup(frames, **VARIANTS["x_zbl"])
    b = store.collate([0, 1, 2])
    e, _ = model.zbl_pair(b["atom_types"], b["pair_i_ang"], b["pair_j_ang"], b["rij_ang"])
    assert int((e != 0).sum()) > 10


@pytest.mark.parametrize("kw,message", [
    (dict(channels=0), "channels, layers, n_basis and radial_hidden must be >= 1"),
    (dict(layers=0), "channels, layers, n_basis and radial_hidden must be >= 1"),
    (dict(n_basis=0), "channels, layers, n_basis and radial_hidden must be >= 1"),
    (dict(radial_hidden=0), "channels, layers, n_basis and radial_hidden must be >= 1"),
    (dict(l_max=0), "l_max >= 1"),
    (dict(m_max=3), "0 <= m_max <= l_max"),
    (dict(heads=3), "heads >= 1 dividing channels"),
    (dict(ffn_mult=0), "ffn_mult and type_dim >= 1"),
    (dict(type_dim=0), "ffn_mult and type_dim >= 1"),
    (dict(cutoff=4.5), "0 < cutoff <= the angular cutoff"),
])
def test_invalid_xnet_settings_are_refused_with_a_reason(kw, message):
    from mirap.xnet import XConfig
    with pytest.raises(ValueError, match=message):
        XConfig.from_dict(dict(X, **kw)).validate(4.0)
    XConfig.from_dict(X).validate(4.0)
