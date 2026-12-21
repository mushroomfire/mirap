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

from mirap import export_pt2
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


@pytest.mark.slow
@pytest.mark.parametrize("case", ["mp1", "spin"])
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
