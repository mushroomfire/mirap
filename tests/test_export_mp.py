# Copyright 2025 Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Export of MIRAP-MP models (``mirap 4`` files with message layers): the reference evaluator of
the file reproduces the PyTorch model with its message layers (float64)."""

import copy

import numpy as np
import pytest
import torch

from mirap.common import ops
from mirap.common.data import read_xyz
from mirap.export import energy_from_file, export_mirap, main, open_model_file, read_mirap, select_elements
from mirap.model import MIRAPConfig, MIRAPModel, geometry_args, message_virial
from mirap.train import EFV, build_store, fit_energy_reference, load_model, save_checkpoint
from test_mp import DATA, VARIANTS as MP_VARIANTS

F64 = torch.float64
TYPES = ["Cr", "Co", "Ni"]
NET = dict(film_modes=2, neurons=[16, 8], type_embedding_dim=4)
# the MIRAP-XL architecture (l_max 3, probes), scaled down
A64 = dict(channels=8, l_max=3, widths=[8, 6, 4, 4], probe_ranks=[3, 2, 2])
VARIANTS = {
    # the exportable variants of the MP model tests
    **{k: MP_VARIANTS[k] for k in ("scalar", "angular", "l3_percut_zbl", "angular_l1",
                                   "two_angular", "angular_scalar_zbl", "three_layers")},
    "xl": dict(**NET, mp=dict(A64)),
    "mp2l": dict(**NET, mp=dict(A64, layers=[{}, {}])),
    # linear features
    "linear": dict(mp=dict(channels=6, l_max=2, widths=[6, 4, 2], hidden=0, probe_ranks=[2, 2])),
    # message cutoff above the angular cutoff (the radial list)
    "radial_list": dict(cutoff_radial=5.0, cutoff_angular=3.5,
                        mp=dict(channels=6, l_max=2, cutoff=4.6)),
    # the ZBL takeover over the nearest neighbours of the frames (x ~ 0.85-0.95), on both lists
    "takeover": dict(**NET, mp=dict(A64), zbl=2.2, zbl_typewise_factor=0.7, zbl_takeover=[0.8, 1.0],
                     zbl_takeover_pairs={"Co-Ni": [2.2, 2.6]}),
    "takeover_radial_list": dict(cutoff_radial=5.0, cutoff_angular=3.5, zbl=2.2, zbl_takeover=[0.8, 1.0],
                                 mp=dict(channels=6, l_max=2, cutoff=4.6)),
}


@pytest.fixture(scope="module")
def frames():
    return read_xyz(DATA)[:3]


def _perturb(model, seed=1):
    """Non-trivial values for the zero-initialised parameters (film
    modulation, mixes, output layer)."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        model.w_out.copy_(0.3 * torch.randn(model.w_out.shape, generator=g, dtype=model.dtype))
        model.lin_w.copy_(0.1 * torch.randn(model.lin_w.shape, generator=g, dtype=model.dtype))
        for name, p in model.named_parameters():
            if p.numel() and name.split(".")[-1].startswith(("gamma_", "beta_")) \
                    or (p.numel() and "readout.mix" in name):
                p.copy_(0.3 * torch.randn(p.shape, generator=g, dtype=p.dtype))
        model.type_emb.normal_(0.0, 1.0, generator=g)


def _setup(frames, dtype=F64, types=TYPES, **kw):
    torch.manual_seed(0)
    base = dict(type_names=types, cutoff_radial=5.0, cutoff_angular=4.0,
                     widths=[12, 5, 4, 3, 2], n_basis=8,
                     diag_triples=[[1, 1, 2], [2, 2, 2]])
    base.update(kw)
    cfg = MIRAPConfig(**base)
    store = build_store(frames, cfg, torch.device("cpu"), dtype)
    model = MIRAPModel(cfg, dtype=dtype)
    # the perturbed weights calibrated (O(1) standardised features m̂)
    _perturb(model)
    model.calibrate([store.collate(list(range(store.n)))])
    fit_energy_reference(model, store)
    return model, store


def _file_efv(m, batch, remap=None):
    """Energies, forces and virial of the parsed file (autograd)."""
    geom = geometry_args(batch)
    rr = geom[0].detach().clone().requires_grad_(True)
    ra = geom[1].detach().clone().requires_grad_(True)
    types = geom[6] if remap is None else remap[geom[6]]
    ei = energy_from_file(m, rr, ra, *geom[2:6], types)
    gr, ga = torch.autograd.grad(ei.sum(), [rr, ra])
    f, v = ops.accumulate_forces_virial(ei.shape[0], geom[2], geom[3], rr, gr, geom[4], geom[5],
                                        ra, ga, F64, rr.device)
    return ei.detach(), f.detach(), v.detach()


@pytest.mark.parametrize("case", list(VARIANTS))
def test_file_reproduces_the_mp_model(frames, case, tmp_path):
    """Energies, forces and virials of the file equal the model's to the
    precision of the file's numbers (~1e-10)."""
    model, store = _setup(frames, **VARIANTS[case])
    path = tmp_path / "mp.txt"
    export_mirap(model, str(path))
    assert path.read_text().startswith("mirap 4\n")
    m = read_mirap(str(path))
    assert len(m["mp"]) == len(model.mp_stack)
    assert m["D_fit"] == model.w_hidden[0].shape[0] - model.cfg.type_embedding_dim
    for lay, layer in zip(m["mp"], model.mp_stack):
        assert lay["D"] == layer.dim and lay["W"] == layer.widths and lay["rc"] == layer.rc
    batch = store.collate([0, 1, 2])
    ref = [x.detach() for x in EFV(model)(batch, create_graph=False)]
    got = _file_efv(m, batch)
    # (the file holds 11 significant digits: ~1e-10 relative)
    for a, b in zip(got, ref):
        torch.testing.assert_close(a, b, atol=1e-9, rtol=1e-9)


@pytest.mark.parametrize("case", ["xl", "linear", "radial_list", "takeover", "takeover_radial_list"])
def test_file_per_atom_virials_are_the_models(frames, case, tmp_path):
    """The per-atom virials (centroid form) of a model with one message layer from
    the file (the LAMMPS checker's reference) equal the model's."""
    model, store = _setup(frames, **VARIANTS[case])
    export_mirap(model, str(tmp_path / "mp.txt"))
    m = read_mirap(str(tmp_path / "mp.txt"))
    batch = store.collate([0, 1, 2])
    geom = geometry_args(batch)
    ref = EFV(model).centroid(batch)[2].detach()
    rr = geom[0].detach().clone().requires_grad_(True)
    ra = geom[1].detach().clone().requires_grad_(True)
    tap = {}
    ei = energy_from_file(m, rr, ra, *geom[2:6], geom[6], tap=tap)
    gr, ga, dh = torch.autograd.grad(ei.sum(), [rr, ra, tap["h_pairs"]], retain_graph=True)
    _, v = ops.accumulate_forces_virial(ei.shape[0], geom[2], geom[3], rr, gr, geom[4], geom[5],
                                        ra, ga, F64, rr.device)
    message_virial(v.view(-1, 3, 3), tap, dh, rr, ra, *geom[2:6])
    torch.testing.assert_close(v.detach(), ref, atol=1e-9, rtol=1e-9)
    pair_form = _file_efv(m, batch)[2]
    assert (v.detach() - pair_form).abs().max() > 1e-3          # (the part through h is there)


def test_message_layers_change_the_energy(frames, tmp_path):
    """The message layers are live in the file: zeroing a layer's
    feature-net output weights changes the energies."""
    model, store = _setup(frames, **VARIANTS["mp2l"])
    export_mirap(model, str(tmp_path / "a.txt"))
    m = read_mirap(str(tmp_path / "a.txt"))
    geom = geometry_args(store.collate([0]))
    e0 = energy_from_file(m, *geom)
    for t in range(2):
        m2 = copy.deepcopy(m)
        m2["mp"][t]["w2"] = np.zeros_like(m2["mp"][t]["w2"])
        assert (energy_from_file(m2, *geom) - e0).abs().max() > 1e-6


def test_local_models_have_no_message_block(frames, tmp_path):
    model, _ = _setup(frames)
    export_mirap(model, str(tmp_path / "l.txt"))
    text = (tmp_path / "l.txt").read_text()
    assert text.startswith("mirap 4\n") and "message" not in text
    assert read_mirap(str(tmp_path / "l.txt"))["mp"] == []


@pytest.mark.parametrize("ext, magic", [(".xz", b"\xfd7zXZ"), (".gz", b"\x1f\x8b"), (".bz2", b"BZh")])
def test_compressed_files(frames, tmp_path, ext, magic):
    """A file name ending in .xz, .gz or .bz2 is written compressed and read back as the plain file."""
    model, store = _setup(frames, **VARIANTS["xl"])
    export_mirap(model, str(tmp_path / "m.txt"))
    export_mirap(model, str(tmp_path / ("m.txt" + ext)))
    packed = str(tmp_path / ("m.txt" + ext))
    assert (tmp_path / ("m.txt" + ext)).read_bytes().startswith(magic)
    with open_model_file(packed) as f:
        assert f.read() == (tmp_path / "m.txt").read_text()
    geom = geometry_args(store.collate([0]))
    torch.testing.assert_close(energy_from_file(read_mirap(packed), *geom),
                               energy_from_file(read_mirap(str(tmp_path / "m.txt")), *geom), rtol=0, atol=0)


MANY = ["H", "Cr", "Fe", "Co", "O", "Ni"]      # the frames hold Cr, Co, Ni only


def test_element_subset_of_an_mp_model(frames, tmp_path):
    """``elements`` and ``select_elements`` slice every layer's pair table
    and per-element feature bias: the energies of the full file."""
    model, store = _setup(frames, types=MANY, **VARIANTS["mp2l"])
    with torch.no_grad():
        for layer in model.mp_stack:
            layer.type_emb_h.normal_(0.0, 0.5)
    sub = ["Ni", "Cr", "Co"]
    export_mirap(model, str(tmp_path / "full.txt"))
    export_mirap(model, str(tmp_path / "sub.txt"), elements=sub)
    full, m_sub = read_mirap(str(tmp_path / "full.txt")), read_mirap(str(tmp_path / "sub.txt"))
    m_sel = select_elements(full, sub)
    for a, b in zip(m_sel["mp"], m_sub["mp"]):
        assert np.allclose(a["coef"], b["coef"]) and np.allclose(a["b1"], b["b1"])
    batch = store.collate([0, 1, 2])
    ref = EFV(model)(batch, create_graph=False)[0].detach()
    remap = torch.tensor([sub.index(n) if n in sub else -1 for n in MANY])
    torch.testing.assert_close(_file_efv(full, batch)[0], ref, atol=1e-10, rtol=1e-10)
    for m in (m_sub, m_sel):
        e, f, _ = _file_efv(m, batch, remap)
        torch.testing.assert_close(e, ref, atol=1e-10, rtol=1e-10)


def test_merged_mole_mp_model(frames, tmp_path):
    """A MoLE MP model merged for a composition (``--composition``) is an
    ordinary MP file: it reproduces the MoLE model on a frame of that
    composition."""
    model, store = _setup(frames, **VARIANTS["mp2l"], mole_experts=3)
    with torch.no_grad():
        g = torch.Generator().manual_seed(3)
        for w, b in zip(model.w_hidden, model.b_hidden):
            if w.dim() == 3:
                w.add_(0.3 / w.shape[1] ** 0.5 * torch.randn(w.shape, generator=g, dtype=F64))
                b.normal_(0.0, 0.1, generator=g)
        model.mole_b2.normal_(0.0, 1.0, generator=g)
    save_checkpoint(tmp_path / "m.pt", model.float(), {})
    # the checkpoint's model in float64 (its fixed tables exact, as the export's)
    model = load_model(str(tmp_path / "m.pt"), dtype=F64)
    fr = frames[1]
    comp = [f"{el}:{fr['species'].count(el)}" for el in TYPES if el in fr["species"]]
    assert main([str(tmp_path / "m.pt"), str(tmp_path / "c.txt"), "--composition", *comp]) == 0
    m = read_mirap(str(tmp_path / "c.txt"))
    assert len(m["mp"]) == 2
    batch = store.collate([1])
    ref = EFV(model)(batch, create_graph=False)
    got = _file_efv(m, batch)
    torch.testing.assert_close(got[0], ref[0].detach(), atol=1e-9, rtol=1e-9)
    torch.testing.assert_close(got[1], ref[1].detach(), atol=1e-9, rtol=1e-8)
