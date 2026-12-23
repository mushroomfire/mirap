# Copyright 2025 Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""The AOTInductor package of a model (mirap/export_pt2.py) on a domain as
LAMMPS passes it (the owned atoms of a periodic frame and their ghost
images, the exchange operators answered by the domain): the traced pair
function and the CPU package (float64, dynamic numbers of atoms and pairs,
two frames) equal the model's energies and forces on the periodic frames,
for a local model with ZBL, a message-layer model and MIRAP-X with ZBL."""

import pytest
import torch

from mirap import export_pt2, xfused
from mirap.common.data import read_xyz
from mirap.model import energy_forces_virial, geometry_args
from test_lammps_mliap import TYPES, VARIANTS, Domain, _model
from test_mp import DATA

F64 = torch.float64
CASES = ["local_zbl", "mp1", "x"]


@pytest.fixture(scope="module")
def frames():
    return read_xyz(DATA)[:2]


class Ghosts:
    """The exchange operators of a domain (LAMMPS' forward and reverse
    communication)."""

    def __init__(self, dom):
        self.dom = dom

    def forward(self, x):
        out = torch.empty_like(x)
        self.dom.forward_exchange(x.contiguous(), out, x.shape[1])
        return out

    def reverse(self, g):
        out = torch.empty_like(g)
        self.dom.reverse_exchange(g.contiguous(), out, g.shape[1])
        out[self.dom.nlocal:] = 0
        return out


def _inputs(model, dom):
    """The package's inputs on a domain: its pairs (the union list), the
    radial, angular and MIRAP-X ones among them by distance."""
    rij = torch.as_tensor(dom.rij, dtype=F64)
    r = rij.norm(dim=1)
    own = (torch.arange(dom.ntotal) < dom.nlocal).to(F64)
    ang = torch.nonzero(r < model.rc_angular).squeeze(1)
    args = [rij, dom.pair_i.long(), dom.pair_j.long(), dom.elems, own,
            torch.nonzero(r < model.rc_radial).squeeze(1), ang]
    if model.x_subset:
        args.append(torch.nonzero(r.index_select(0, ang) < model.xnet.rc).squeeze(1))
    return args


def _reference(model, batch):
    geom = geometry_args(batch)
    e, f, _ = energy_forces_virial(model, lambda rr, ra: model(rr, ra, *geom[2:]), *geom, create_graph=False)
    return e.detach(), f.detach()


def _check(run, model, store, frames):
    for k, frame in enumerate(frames):                      # two sizes: dynamic shapes
        e_ref, f_ref = _reference(model, store.collate([k]))
        rc = max([model.rc_radial, model.rc_angular] + [layer.rc for layer in model.mp_stack]
                 + ([model.xnet.rc] if model.xnet is not None else []))
        dom = Domain(frame, TYPES, rc)
        args = _inputs(model, dom)
        with export_pt2.domain(Ghosts(dom)):
            e, g = run(*args)
        f = torch.zeros(dom.ntotal, 3, dtype=F64).index_add(0, args[1], g).index_add(0, args[2], -g)
        f = f[:dom.nlocal].index_add(0, dom.owner, f[dom.nlocal:])
        torch.testing.assert_close(e[:dom.nlocal], e_ref, atol=1e-12, rtol=1e-12)
        torch.testing.assert_close(f, f_ref, atol=1e-11, rtol=1e-11)


@pytest.mark.parametrize("case", CASES)
def test_pair_function_equals_the_model(frames, case):
    model, store = _model(frames, **VARIANTS[case])
    fn = export_pt2.pair_function(export_pt2.prepare(model, None, F64, "cpu"))

    def run(*args):
        with torch.enable_grad():
            return fn(*args)
    _check(run, model, store, frames)


@pytest.mark.slow
@pytest.mark.parametrize("fused", [False, True])
def test_traced_graph_equals_the_model(frames, fused):
    """The program exported for a package (with the fused edge operations,
    as for a GPU package; their CPU maths here) has symbolic sizes: it runs
    two frames of other sizes than the sample."""
    model, store = _model(frames, **VARIANTS["x"])
    m = export_pt2.prepare(model, None, F64, "cpu", fused=fused)
    ep = export_pt2.program(m, *export_pt2.trace(m, F64))
    _check(ep.module(), model, store, frames)


@pytest.mark.slow
@pytest.mark.parametrize("case", CASES)
def test_cpu_package_equals_the_model(frames, tmp_path, case):
    model, store = _model(frames, **VARIANTS[case])
    path = export_pt2.export(model, str(tmp_path / f"{case}.pt2"), device="cpu", dtype=F64)
    runner = torch._inductor.aoti_load_package(path)
    meta = runner.get_metadata()
    assert meta["format"] == export_pt2.FORMAT and meta["elements"] == "Cr Co Ni"
    assert float(meta["cutoff_x"]) == (model.xnet.rc if model.x_subset else 0.0)
    assert (int(meta["exchange_width"]) > 0) == (case != "local_zbl")
    _check(runner, model, store, frames)


# ---------------------------------------------------------------------------
# the package of MDAPY's Torch calculator: every pair within the largest
# cutoff in both lists, the gradient of the sum of all the energies

def _mdapy_inputs(model, frame, species):
    """(rij, i, j, types[, magmoms]) of a periodic frame: every pair within
    the largest cutoff, both ways, with the images of the cell."""
    from mirap.calculator import search_pairs

    pos = torch.as_tensor(frame["positions"], dtype=F64)
    cell = torch.as_tensor(frame["cell"], dtype=F64)
    rc = max(model.rc_radial, model.rc_angular)
    pi, pj, sh, wrap, _ = search_pairs(pos, cell.unsqueeze(0), torch.tensor([len(pos)]), rc)
    rij = pos[pj] - pos[pi] + (sh - wrap[pj] + wrap[pi]) @ cell
    keep = torch.nonzero(rij.norm(dim=1) < rc).squeeze(1)
    types = torch.tensor([species.index(s) for s in frame["species"]])
    args = [rij[keep], pi[keep], pj[keep], types]
    if model.spin is not None:
        args.append(torch.as_tensor(frame["magmoms"], dtype=F64))
    return args


def _mdapy_check(run, model, store, frames, species):
    for k, frame in enumerate(frames):
        out = run(*_mdapy_inputs(model, frame, species))
        args = _mdapy_inputs(model, frame, species)
        f = torch.zeros(len(args[3]), 3, dtype=F64).index_add(0, args[1], out[1]).index_add(0, args[2], -out[1])
        batch = store.collate([k])
        if model.spin is None:
            e_ref, f_ref = _reference(model, batch)
        else:
            from mirap.train import EFV
            e_ref, f_ref, _, m_ref = (x.detach() for x in EFV(model)(batch, create_graph=False))
            torch.testing.assert_close(-out[2], m_ref, atol=1e-11, rtol=1e-11)
        torch.testing.assert_close(out[0], e_ref, atol=1e-12, rtol=1e-12)
        torch.testing.assert_close(f, f_ref, atol=1e-11, rtol=1e-11)


def _check_few_x_pairs(run, model, frame, species):
    """No pair, one pair and every pair within the cutoff of the layers of
    MIRAP-X, and no pair at all: the model on all pairs, whose others add zeros."""
    rij, pi, pj, types = _mdapy_inputs(model, frame, species)
    r = rij.norm(dim=1)
    far, near = r >= model.xnet.rc, r < model.xnet.rc
    one = far.clone()
    one[r.argmin()] = True
    assert far.any() and near.any()
    for keep in (far, one, near, torch.zeros_like(far)):
        args = (rij[keep], pi[keep], pj[keep], types)
        x = args[0].clone().requires_grad_(True)
        with torch.enable_grad():
            e = model(x, x, *args[1:3], *args[1:3], types)
            (g,) = torch.autograd.grad(e.sum(), [x])
        e_zbl, g_zbl = model.zbl_pair(types, *args[1:3], args[0])
        out = run(*args)
        torch.testing.assert_close(out[0], e.detach().index_add(0, args[1], e_zbl), atol=1e-12, rtol=1e-12)
        torch.testing.assert_close(out[1], g + g_zbl, atol=1e-11, rtol=1e-11)


def _spin_model(variant):
    from test_spin import TYPES as SPIN_TYPES
    from test_spin import VARIANTS as SPIN_VARIANTS
    from test_spin import frame, setup

    frames = [frame(s, labels=False) for s in range(3)]
    model, store = setup(frames, **SPIN_VARIANTS[variant])
    return model, store, frames, SPIN_TYPES


@pytest.mark.parametrize("case", CASES)
def test_mdapy_function_equals_the_model(frames, case):
    model, store = _model(frames, **VARIANTS[case])
    fn = export_pt2.mdapy_function(export_pt2.prepare(model, None, F64, "cpu"))

    def run(*args):
        with torch.enable_grad():
            return fn(*args)
    _mdapy_check(run, model, store, frames, TYPES)
    if case == "x":
        _check_few_x_pairs(run, model, frames[0], TYPES)
    reach = max(model.rc_radial, model.rc_angular)
    reach += (len(model.xnet.layers) * model.xnet.rc if model.xnet is not None
              else sum(layer.rc for layer in model.mp_stack))
    assert export_pt2.mdapy_reach(model) == reach and (case == "local_zbl") == (reach == 5.0)


@pytest.mark.parametrize("variant", ["default", "cutoff"])
def test_mdapy_function_gives_the_magnetic_forces(variant):
    """A model with spin: the moments an input, the derivative of the energy
    with them an output; the moments beyond a spin cutoff count nothing
    with every pair in the lists."""
    model, store, frames, species = _spin_model(variant)
    fn = export_pt2.mdapy_function(export_pt2.prepare(model, None, F64, "cpu"))

    def run(*args):
        with torch.enable_grad():
            return fn(*args)
    _mdapy_check(run, model, store, frames, species)
    assert export_pt2.mdapy_metadata(model, F64)["magnetic"] == "1"


def test_a_model_with_spin_has_no_package_of_lammps(tmp_path):
    model, *_ = _spin_model("default")
    with pytest.raises(NotImplementedError, match="MDAPY only"):
        export_pt2.export(model, str(tmp_path / "x.pt2"), device="cpu", dtype=F64)


def test_the_layers_of_mirap_x_get_only_the_pairs_within_their_cutoff(frames, monkeypatch):
    model, _ = _model(frames, **VARIANTS["x"])
    seen = []
    forward = model.xnet.forward
    monkeypatch.setattr(model.xnet, "forward", lambda q, types, rij, *a, **k: (
        seen.append(rij.detach().norm(dim=1)), forward(q, types, rij, *a, **k))[1])
    args = _mdapy_inputs(model, frames[0], TYPES)
    with torch.enable_grad():
        export_pt2.mdapy_function(model)(*args)
    r = args[0].norm(dim=1)
    assert len(seen) == 1 and torch.equal(seen[0], r[r < model.xnet.rc]) and len(seen[0]) < len(r)


@pytest.mark.slow
def test_traced_graph_of_mdapy_with_fused_operations(frames):
    """As for a GPU package (the CPU maths of the fused operations here)."""
    model, store = _model(frames, **VARIANTS["x"])
    m = export_pt2.prepare(model, None, F64, "cpu", fused=True)
    run = export_pt2.program(m, *export_pt2.trace(m, F64, mdapy=True), mdapy=True).module()
    _mdapy_check(run, model, store, frames, TYPES)
    _check_few_x_pairs(run, model, frames[0], TYPES)


class _FusedOfSomePairs(torch.nn.Module):
    """The bodies of the fused operations of MIRAP-X on the pairs of a mask, as a GPU
    package compiles them (elsewhere the operations are calls whose bodies nothing traces)."""

    def forward(self, keep, n, pi, pj, dp, g, y, w, go, ga, tb):
        at = torch.nonzero(keep).squeeze(1)
        pi, pj, dp, g, y, w, go, tb = (t.index_select(0, at) for t in (pi, pj, dp, g, y, w, go, tb))
        lm, out = (2, 2), []
        for basis in (tb, tb.new_empty(0)):
            out += [xfused._gather_rotate_impl(n, pi, pj, dp, g, basis, False, *lm),
                    *xfused._gather_rotate_bwd_impl(go, n, pi, pj, dp, g, basis, False, *lm),
                    xfused._rotate_scatter_impl(y, dp, w, pi, basis, False, n.shape[0], *lm),
                    *xfused._rotate_scatter_bwd_impl(ga, y, dp, w, pi, basis, False, *lm),
                    *xfused._gather_rotate_bwd2_impl(go, n, n, pi, pj, dp, dp, g, g, basis, *lm),
                    *xfused._rotate_scatter_bwd2_impl(ga, y, y, pi, dp, dp, w, w, basis, *lm)]
            dd, proj = xfused._dd_buffer(dp, basis, 2, 2)
            out.append(xfused._dd_result(dd + 1.0 if proj else dp, basis, 2))
        return out


def test_fused_operations_of_a_number_of_pairs_known_at_run_time():
    N, P, C, rows = 5, 12, 4, 9
    gen = torch.Generator().manual_seed(3)
    new = lambda *shape: torch.randn(*shape, dtype=F64, generator=gen)  # noqa: E731
    S = xfused.packed_size(2, 2)
    rest = (new(N, rows, C), torch.arange(P) % N, (torch.arange(P) + 1) % N, new(P, S), new(P, 3, 2 * C),
            new(P, rows, C), new(P, C), new(P, rows, 2 * C), new(N, rows, C), new(P, 3, S))
    some = torch.arange(P) % 3 != 0
    run = _FusedOfSomePairs()
    traced = torch.export.export(run, (some, *rest)).run_decompositions({}).module()
    for keep in (some, ~some, torch.ones(P, dtype=torch.bool), torch.arange(P) == 4,
                 torch.zeros(P, dtype=torch.bool)):
        for a, b in zip(traced(keep, *rest), run(keep, *rest)):
            assert a.shape == b.shape and torch.equal(a, b)


@pytest.mark.slow
@pytest.mark.parametrize("case", ["mp1", "spin", "x"])
def test_cpu_package_of_mdapy_equals_the_model(frames, tmp_path, case):
    """The package of MDAPY's Torch (float64, dynamic numbers of atoms and
    pairs): its metadata, and the model's energies, forces and magnetic
    forces on frames of other sizes than the sample."""
    if case == "spin":
        model, store, frames, species = _spin_model("cutoff")
    else:
        model, store = _model(frames, **VARIANTS[case])
        species = TYPES
    path = export_pt2.export(model, str(tmp_path / f"{case}.pt2"), device="cpu", dtype=F64, mdapy=True)
    runner = torch._inductor.aoti_load_package(path)
    meta = runner.get_metadata()
    assert meta["elements"] == " ".join(species) and meta["dtype"] == "float64"
    assert float(meta["cutoff"]) == max(model.rc_radial, model.rc_angular)
    assert float(meta["reach"]) == export_pt2.mdapy_reach(model)
    assert meta["magnetic"] == ("1" if case == "spin" else "0")
    _mdapy_check(runner, model, store, frames, species)
    if case == "x":
        _check_few_x_pairs(runner, model, frames[0], species)
