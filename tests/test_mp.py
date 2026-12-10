# Copyright 2025 Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""MIRAP-MP (mirap/mp.py): forces, virial, invariance, locality, compiled
path, checkpoints and training of the message-passing layer."""

import copy
import dataclasses
import os

import numpy as np
import pytest
import torch

from mirap.common.data import read_xyz
from mirap.model import MIRAPConfig, MIRAPModel, geometry_args, resolve_config
from mirap.mp import MPConfig, layer_configs
from mirap.train import (EFV, TrainConfig, batch_terms, build_store,
                         fit_energy_reference, load_model, loss_from_terms,
                         save_checkpoint, train)

F64 = torch.float64
WEIGHTS = (20.0, 20.0, 5.0)              # TrainConfig's lambda_e, lambda_f, lambda_v
DATA = os.path.join(os.path.dirname(__file__), "data", "CrCoNi_train.xyz")
TYPES = ["Cr", "Co", "Ni"]

VARIANTS = {
    # scalar messages on the angular list (message cutoff = rc_A = 4)
    "scalar": dict(mp=dict(channels=8, l_max=0, n_basis=6, hidden=8)),
    # angular messages on the radial list (cutoff 5 > rc_A)
    "angular": dict(film_modes=2, neurons=[16, 8],
                    mp=dict(channels=8, l_max=2, cutoff=5.0, probe_ranks=[3, 2])),
    # l_max 3, linear features, per-type cutoffs + ZBL, message cutoff 3.5
    "l3_percut_zbl": dict(cutoff_radial_per_type=[5.0, 4.6, 4.8],
                          cutoff_angular_per_type=[4.0, 3.6, 3.8], zbl=2.0,
                          mp=dict(channels=6, l_max=3, widths=[6, 4, 3, 2], hidden=0,
                                  cutoff=3.5)),
    # l_max 1 on the base model
    "angular_l1": dict(mp=dict(channels=4, l_max=1, n_basis=4)),
    # ---- several message layers ("layers": per-layer keys over the shared ones)
    # two angular layers; the second on its own cutoff (3.5 < rc_A)
    "two_angular": dict(film_modes=2, neurons=[16, 8],
                        mp=dict(layers=[dict(channels=8, l_max=2, probe_ranks=[3, 2],
                                             cutoff=5.0),
                                        dict(channels=6, l_max=3, widths=[6, 4, 3, 2],
                                             cutoff=3.5)])),
    # angular layer on the radial list, then a cheap linear scalar layer on
    # the angular list; per-type cutoffs and ZBL
    "angular_scalar_zbl": dict(cutoff_radial_per_type=[5.0, 4.6, 4.8],
                               cutoff_angular_per_type=[4.0, 3.6, 3.8], zbl=2.0,
                               mp=dict(layers=[dict(channels=8, l_max=2, cutoff=4.5),
                                               dict(channels=5, l_max=0, hidden=0,
                                                    cutoff=3.5)])),
    # three identical layers
    "three_layers": dict(mp=dict(channels=4, l_max=1, n_basis=4, layers=[{}, {}, {}])),
}
MULTI = ["two_angular", "angular_scalar_zbl", "three_layers"]


@pytest.fixture(scope="module")
def frames():
    return read_xyz(DATA)[:3]


def _perturb(model):
    """Non-trivial values for the zero-initialised parameters."""
    g = torch.Generator().manual_seed(1)
    with torch.no_grad():
        model.w_out.copy_(0.3 * torch.randn(model.w_out.shape, generator=g, dtype=model.dtype))
        for layer in model.mp_stack:
            for name, p in layer.named_parameters():
                if name.startswith(("gamma_", "beta_", "readout.mix")) and p.numel():
                    p.copy_(0.3 * torch.randn(p.shape, generator=g, dtype=p.dtype))


def _cfg_keys(**kw):
    return dict(**{**dict(type_names=TYPES, cutoff_radial=5.0, cutoff_angular=4.0,
                               widths=[12, 5, 4, 3, 2], n_basis=8,
                               diag_triples=[[1, 1, 2], [2, 2, 2]]), **kw})


def _setup(frames, dtype=F64, **kw):
    torch.manual_seed(0)
    cfg = MIRAPConfig(**_cfg_keys(**kw))
    store = build_store(frames, cfg, torch.device("cpu"), dtype)
    model = MIRAPModel(cfg, dtype=dtype)
    fit_energy_reference(model, store)
    model.calibrate([store.collate(list(range(store.n)))])
    _perturb(model)
    return model, store


@torch.no_grad()
def _energy(model, geom, rr, ra):
    ei = model(rr, ra, *geom[2:])
    if model.has_zbl:
        e_z, _ = model.zbl_pair(geom[6], geom[4], geom[5], ra)
        ei = ei.index_add(0, geom[4], e_z)
    return ei.sum()


def test_list_choice_and_dims(frames):
    m = _setup(frames, **VARIANTS["scalar"])[0].mp
    assert m.use_angular_list and m.rc == 4.0 and m.dim == 8
    m = _setup(frames, **VARIANTS["angular"])[0].mp
    assert not m.use_angular_list and m.rc == 5.0
    assert m.widths == [8, 4, 2]
    m = _setup(frames, **VARIANTS["l3_percut_zbl"])[0].mp
    assert m.use_angular_list
    with pytest.raises(ValueError):
        MIRAPModel(MIRAPConfig(**dict(type_names=TYPES, cutoff_radial=6.0, cutoff_angular=4.0,
                                      mp=dict(cutoff=7.0))))
    with pytest.raises(ValueError):
        MIRAPConfig.from_dict(dict(type_names=TYPES, cutoff_radial=6.0, cutoff_angular=4.0,
                                   mp=dict(chanels=8))).validate()


def test_layer_configs_and_parameter_names(frames):
    from mirap.mp import layer_configs
    # one layer: the dict itself; the parameter names of the one-layer model
    (mc,) = layer_configs(dict(channels=8, l_max=2))
    assert mc.channels == 8 and mc.l_max == 2
    # layers: each entry's keys over the shared ones
    a, b = layer_configs(dict(channels=8, n_basis=5, layers=[dict(l_max=2), {}]))
    assert (a.channels, a.l_max, a.n_basis) == (8, 2, 5)
    assert (b.channels, b.l_max, b.n_basis) == (8, 0, 5)
    for bad in (dict(layers=[]), dict(layers=[{}, dict(chanels=4)])):
        with pytest.raises(ValueError):
            layer_configs(bad)
    one = _setup(frames, **VARIANTS["angular"])[0]
    assert one.mp_layers is None and len(one.mp_stack) == 1
    assert not any(k.startswith("mp_layers") for k in one.state_dict())
    model = _setup(frames, **VARIANTS["two_angular"])[0]
    m1, m2 = model.mp_stack
    assert model.mp is m1 and not m1.use_angular_list and m2.use_angular_list
    assert m2.rc == 3.5 and m2.widths == [6, 4, 3, 2]
    # layer 2 reads [q̂, m̂^(1)]; the net reads [q̂, m̂^(1), m̂^(2)]
    assert m2.w_h1.shape[0] == model.dim + m1.dim
    assert model.w_hidden[0].shape[0] == model.dim + m1.dim + m2.dim + model.cfg.type_embedding_dim
    assert {k.split(".")[0] for k in model.state_dict()} >= {"mp", "mp_layers"}
    assert "mp_layers.0.w_h1" in model.state_dict()


@pytest.mark.parametrize("variant", MULTI)
def test_every_layer_is_calibrated(frames, variant):
    """Range scaling on the calibration atoms: every non-constant column of
    every layer's m̂ spans exactly 1, so each layer was calibrated with the
    scalings of the layers before it in place."""
    model, store = _setup(frames, **VARIANTS[variant])
    b = store.collate(list(range(store.n)))
    model.calibrate([b])            # again, after _setup perturbed the film tables
    geom, types = geometry_args(b)[:6], b["atom_types"]
    with torch.no_grad():
        sums = model.scatter_terms(*model.pair_terms(*geom, types))
        q = (model.descriptor_from_sums(sums, types) - model.q_mean) * model.q_inv_std
        feats = model.message_features(q, types, geom)
    assert len(feats) == 1 + len(model.mp_stack)
    for m in feats[1:]:
        span = m.max(0).values - m.min(0).values
        live = span > 1e-6
        assert live.sum() > 0.5 * m.shape[1]
        torch.testing.assert_close(span[live], torch.ones_like(span[live]))
        torch.testing.assert_close(m.mean(0), torch.zeros_like(span), atol=1e-9, rtol=0)


@pytest.mark.parametrize("variant", list(VARIANTS))
def test_forces_match_finite_differences(frames, variant):
    model, store = _setup(frames, **VARIANTS[variant])
    batch = store.collate([0, 1])
    ei, forces, _ = EFV(model)(batch, create_graph=False)
    geom = geometry_args(batch)
    h = 1e-5
    for k in (3, 150):
        for a in range(3):
            d = torch.zeros(3, dtype=F64)
            d[a] = h
            es = []
            for s in (1.0, -1.0):
                rr, ra = geom[0].clone(), geom[1].clone()
                for rij, pi, pj in ((rr, geom[2], geom[3]), (ra, geom[4], geom[5])):
                    rij[pi == k] -= s * d
                    rij[pj == k] += s * d
                es.append(float(_energy(model, geom, rr, ra)))
            fd = -(es[0] - es[1]) / (2 * h)
            assert abs(fd - float(forces[k, a])) < 1e-6 * max(1.0, abs(fd))


@pytest.mark.parametrize("variant", ["angular", "l3_percut_zbl", "angular_l1", "two_angular",
                                     "angular_scalar_zbl"])
def test_virial_matches_strain_derivative(frames, variant):
    model, store = _setup(frames, **VARIANTS[variant])
    batch = store.collate([0])
    _, _, virial = EFV(model)(batch, create_graph=False)
    w = virial.detach().sum(0).view(3, 3)
    geom = geometry_args(batch)
    h = 1e-6
    for a in range(3):
        for b in range(3):
            es = []
            for s in (1.0, -1.0):
                eps = torch.eye(3, dtype=F64)
                eps[a, b] += s * h
                es.append(float(_energy(model, geom, geom[0] @ eps.T, geom[1] @ eps.T)))
            fd = -(es[0] - es[1]) / (2 * h)
            assert abs(fd - float(w[a, b])) < 1e-5 * max(1.0, abs(fd))


def _rotation(seed, reflect):
    g = torch.Generator().manual_seed(seed)
    q, r = torch.linalg.qr(torch.randn(3, 3, dtype=F64, generator=g))
    q = q * torch.sign(torch.diagonal(r))
    return -q if reflect else q


@pytest.mark.parametrize("reflect", [False, True])
@pytest.mark.parametrize("variant", ["scalar", "angular", "l3_percut_zbl", "angular_l1"]
                         + MULTI)
def test_rotation_reflection(frames, variant, reflect):
    model, store = _setup(frames, **VARIANTS[variant])
    batch = store.collate([0])
    ei, forces, virial = EFV(model)(batch, create_graph=False)
    rot = _rotation(4, reflect)
    b2 = dict(batch)
    b2["rij_rad"] = batch["rij_rad"] @ rot.T
    b2["rij_ang"] = batch["rij_ang"] @ rot.T
    ei2, forces2, virial2 = EFV(model)(b2, create_graph=False)
    torch.testing.assert_close(ei2, ei, atol=1e-10, rtol=1e-10)
    torch.testing.assert_close(forces2, forces @ rot.T, atol=1e-9, rtol=1e-9)
    w, w2 = virial.sum(0).view(3, 3), virial2.sum(0).view(3, 3)
    torch.testing.assert_close(w2, rot @ w @ rot.T, atol=1e-9, rtol=1e-9)


@pytest.mark.parametrize("variant", ["angular", "two_angular"])
def test_translation_invariance(frames, variant):
    model, store = _setup(frames, **VARIANTS[variant])
    moved = copy.deepcopy(frames[:1])
    moved[0]["positions"] = moved[0]["positions"] + np.array([0.37, -1.21, 2.53])
    s2 = build_store(moved, model.cfg, torch.device("cpu"), F64)
    ei, f, v = EFV(model)(store.collate([0]), create_graph=False)
    ei2, f2, v2 = EFV(model)(s2.collate([0]), create_graph=False)
    torch.testing.assert_close(ei2.sum(), ei.sum(), atol=1e-9, rtol=1e-10)
    torch.testing.assert_close(f2, f, atol=1e-8, rtol=1e-8)
    torch.testing.assert_close(v2.sum(0), v.sum(0), atol=1e-8, rtol=1e-8)


@pytest.mark.parametrize("variant", ["scalar", "angular", "angular_l1"])
def test_second_hop_reaches_beyond_one_cutoff(variant):
    """Atom 0 sees atom 2 (5.8 Å away, cutoffs <= 5) only through atom 1."""
    torch.manual_seed(0)
    kw = dict(VARIANTS[variant])
    kw["mp"] = dict(kw["mp"], cutoff=4.0)
    cfg = MIRAPConfig(**dict(type_names=TYPES, cutoff_radial=4.0, cutoff_angular=4.0,
                                  widths=[6, 3, 2], n_basis=5,
                                  **{k: v for k, v in kw.items() if k != "mp"},
                                  mp=kw["mp"]))
    x = torch.tensor([[0.0, 0.0, 0.0], [2.9, 0.4, 0.0], [5.8, 0.1, 0.3]], dtype=F64,
                     requires_grad=True)
    types = torch.tensor([0, 1, 2])
    pi = torch.tensor([0, 1, 1, 2])
    pj = torch.tensor([1, 0, 2, 1])
    out = {}
    for tag, c in (("mp", cfg), ("local", MIRAPConfig(**{**cfg.__dict__, "mp": None}))):
        model = MIRAPModel(c, dtype=F64)
        with torch.no_grad():
            model.w_out.normal_(0.0, 0.3)
        rij = x[pj] - x[pi]
        e0 = model(rij, rij, pi, pj, pi, pj, types)[0]
        out[tag] = torch.autograd.grad(e0, x)[0][2].abs().max().item()
    assert out["local"] == 0.0
    assert out["mp"] > 1e-8


@pytest.mark.parametrize("variant", ["two_angular", "angular_scalar_zbl"])
def test_third_hop_needs_two_message_layers(variant):
    """In a chain 0-1-2-3 (2.9 Å steps, 4 Å cutoffs) E₀ depends on atom 3
    (8.7 Å away) only with two message layers, and on atom 2 with one."""
    torch.manual_seed(0)
    kw = {k: v for k, v in VARIANTS[variant].items()
          if not k.startswith(("cutoff_", "zbl"))}
    layers = [dict(l, cutoff=4.0) for l in kw.pop("mp")["layers"]]
    shared = {k: v for k, v in VARIANTS[variant]["mp"].items() if k != "layers"}
    x = torch.tensor([[0.0, 0.0, 0.0], [2.9, 0.4, 0.0], [5.8, 0.1, 0.3], [8.7, -0.3, 0.2]],
                     dtype=F64, requires_grad=True)
    types = torch.tensor([0, 1, 2, 0])
    pi = torch.tensor([0, 1, 1, 2, 2, 3])
    pj = torch.tensor([1, 0, 2, 1, 3, 2])
    grads = {}
    for n in (0, 1, 2):
        mp = dict(shared, layers=layers[:n]) if n else None
        cfg = MIRAPConfig(**dict(type_names=TYPES, cutoff_radial=4.0,
                                      cutoff_angular=4.0, widths=[6, 3, 2], n_basis=5,
                                      mp=mp, **kw))
        model = MIRAPModel(cfg, dtype=F64)
        with torch.no_grad():
            model.w_out.normal_(0.0, 0.3)
        rij = x[pj] - x[pi]
        e0 = model(rij, rij, pi, pj, pi, pj, types)[0]
        g = torch.autograd.grad(e0, x)[0]
        grads[n] = (g[2].abs().max().item(), g[3].abs().max().item())
    assert grads[0][0] == 0.0 and grads[0][1] == 0.0
    assert grads[1][0] > 1e-8 and grads[1][1] == 0.0
    assert grads[2][1] > 1e-8


@pytest.mark.slow
@pytest.mark.parametrize("variant", ["angular", "angular_l1"] + MULTI)
def test_compiled_graph_matches_eager(frames, variant):
    model, store = _setup(frames, **VARIANTS[variant])
    batch = store.collate([0, 2])
    outs = []
    for mode in ("eager", "fx"):
        efv = EFV(model, mode)
        model.zero_grad()
        ei, f, v = efv(batch, create_graph=True)
        loss = loss_from_terms(batch_terms(ei, f, v, batch), WEIGHTS)
        loss.backward()
        grads = {k: p.grad.clone() for k, p in model.named_parameters()
                 if p.grad is not None}
        outs.append((ei.detach(), f.detach(), v.detach(), grads))
    (e0, f0, v0, g0), (e1, f1, v1, g1) = outs
    torch.testing.assert_close(e1, e0)
    torch.testing.assert_close(f1, f0)
    torch.testing.assert_close(v1, v0)
    assert g0.keys() == g1.keys()
    assert any(k.startswith("mp.") for k in g0)
    if len(model.mp_stack) > 1:
        assert any(k.startswith("mp_layers.") for k in g0)
    for k in g0:
        torch.testing.assert_close(g1[k], g0[k], atol=1e-10, rtol=1e-7)


@pytest.mark.parametrize("mp", [
    dict(channels=8, l_max=0),
    dict(channels=8, l_max=2, n_basis=6),
    dict(channels=8, l_max=2, hidden=0),
    dict(layers=[dict(channels=8, l_max=2), dict(channels=8, l_max=2)]),
    dict(layers=[dict(channels=8, l_max=3, widths=[8, 4, 2, 2]),
                 dict(channels=6, l_max=0)]),
    dict(channels=4, l_max=1, layers=[{}, dict(hidden=0), {}])])
def test_compiled_graph_with_89_elements(mp):
    """The traced graph must not tie a batch size to a model dimension: 89
    elements (as many as OMat24 has), one of the prime counts of the tracing inputs."""
    from mirap.common.constants import ELEMENTS
    T = 89
    cfg = MIRAPConfig(**dict(type_names=ELEMENTS[:T], cutoff_radial=5.0,
                                  cutoff_angular=5.0, widths=[8, 4, 3], n_basis=5,
                                  film_modes=2, neurons=[8],
                                  type_embedding_dim=4, mp=mp))
    torch.manual_seed(0)
    model = MIRAPModel(cfg, dtype=F64)
    with torch.no_grad():
        model.w_out.normal_(0.0, 0.3)
    eager, fx = EFV(model), EFV(model, "fx")
    for n, seed in ((30, 1), (47, 2)):
        g = torch.Generator().manual_seed(seed)
        x = torch.rand(n, 3, generator=g, dtype=F64) * (2.2 * n ** (1 / 3))
        d = x[None, :, :] - x[:, None, :]
        r = d.norm(dim=-1)
        i, j = torch.nonzero((r < 5.0) & (r > 0), as_tuple=True)
        b = {"rij_rad": d[i, j], "rij_ang": d[i, j].clone(), "pair_i_rad": i,
             "pair_j_rad": j, "pair_i_ang": i.clone(), "pair_j_ang": j.clone(),
             "atom_types": torch.randint(0, T, (n,), generator=g)}
        for a, c in zip(eager(b, create_graph=True), fx(b, create_graph=True)):
            torch.testing.assert_close(c, a, atol=1e-10, rtol=1e-10)


@pytest.mark.parametrize("variant", ["angular", "three_layers"])
def test_checkpoint_roundtrip(frames, tmp_path, variant):
    model, store = _setup(frames, **VARIANTS[variant])
    path = tmp_path / "mirap_mp.pt"
    save_checkpoint(path, model, {"epoch": 0})
    m2 = load_model(path, dtype=F64)
    assert m2.cfg == model.cfg
    batch = store.collate([0, 1])
    for a, b in zip(EFV(model)(batch, create_graph=False),
                    EFV(m2)(batch, create_graph=False)):
        torch.testing.assert_close(a, b, atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize("variant", ["scalar", "angular", "three_layers"])
def test_checkpoints_store_the_resolved_config(frames, tmp_path, variant):
    """Every MPConfig key of every layer and every readout key is explicit
    in the stored config (so a changed default cannot change a saved model),
    and the resolved config builds the same model."""
    model, store = _setup(frames, **VARIANTS[variant])
    cfg = model.cfg
    assert resolve_config(cfg) == cfg                     # idempotent
    assert resolve_config(MIRAPConfig(**_cfg_keys(**VARIANTS[variant]))) == cfg
    for k in ("probe_ranks", "gram_degrees", "triples", "couplings"):
        assert getattr(cfg, k) is not None, k
    fields = {f.name for f in dataclasses.fields(MPConfig)}
    layers = cfg.mp["layers"] if "layers" in cfg.mp else [cfg.mp]
    for d, layer in zip(layers, model.mp_stack):
        assert set(d) == fields
        assert d["widths"] == layer.widths and d["cutoff"] == layer.rc
        if layer.readout is not None:
            assert all(d[k] is not None for k in ("probe_ranks", "gram_degrees", "diag_degrees",
                                                  "triples", "couplings"))
    assert len(layer_configs(cfg.mp)) == len(model.mp_stack)
    save_checkpoint(tmp_path / "m.pt", model, {})
    m2 = load_model(tmp_path / "m.pt", dtype=F64)
    batch = store.collate([0, 1])
    for a, b in zip(EFV(model)(batch, create_graph=False),
                    EFV(m2)(batch, create_graph=False)):
        torch.testing.assert_close(a, b, atol=0, rtol=0)


@pytest.mark.parametrize("variant", ["scalar", "two_angular"])
def test_hybrid_refuses_mp(frames, tmp_path, variant):
    """The hybrid inference path has no message layer; ``mirap.export``
    writes MP models (tests/test_export_mp.py)."""
    from mirap.export import export_mirap
    from hybrid import efv_hybrid
    model, store = _setup(frames, **VARIANTS[variant])
    export_mirap(model, str(tmp_path / "x.txt"))
    with pytest.raises(NotImplementedError):
        efv_hybrid(model, *geometry_args(store.collate([0])))


@pytest.mark.parametrize("mp", [dict(channels=8, l_max=2, n_basis=5, hidden=8),
                                dict(n_basis=5, hidden=8, layers=[
                                    dict(channels=8, l_max=2),
                                    dict(channels=6, l_max=1)])])
@pytest.mark.parametrize("compile_", [False, pytest.param(True, marks=pytest.mark.slow)])
def test_short_training_runs(tmp_path, compile_, mp):
    cfg = MIRAPConfig(**dict(type_names=TYPES, cutoff_radial=5.0, cutoff_angular=4.0,
                                  widths=[8, 4, 3], n_basis=6, neurons=[16], mp=mp))
    tc = TrainConfig(**dict(train_xyz=DATA, valid_ratio=0.2, out_dir=str(tmp_path), epochs=3,
                                 batch_size=4, lr=3e-3, lr_min=1e-3, device="cpu",
                                 compile=compile_, compile_backend="fx"))
    train(cfg, tc, log=lambda *a: None)
    rows = [l for l in open(tmp_path / "loss.out") if not l.startswith("#")]
    assert float(rows[-1].split()[7]) < float(rows[0].split()[7])
    model = load_model(tmp_path / "mirap_final.pt")
    # the LAMMPS file is written with the model: the export of mirap_final.pt
    from mirap.export import export_mirap
    export_mirap(load_model(tmp_path / "mirap_final.pt", dtype=torch.float64), str(tmp_path / "ref.txt"))
    assert (tmp_path / "mirap.txt").read_text() == (tmp_path / "ref.txt").read_text()
    assert len(model.mp_stack) == len(mp.get("layers", [mp]))
    for layer in model.mp_stack:
        assert layer.dim > 0 and float(layer.m_inv_std.min()) > 0


def _mp_cfg(**mp):
    return MIRAPConfig(type_names=TYPES, cutoff_radial=5.0, cutoff_angular=4.0, mp=mp)


@pytest.mark.parametrize("kw,message", [
    (dict(l_max=2, widths=[8, 4]), "one entry per degree 0..l_max"),
    (dict(l_max=1, widths=[8, 4, 2]), "one entry per degree 0..l_max"),
    (dict(l_max=1, widths=[8, 0]), "widths must lie in 1..channels"),
    (dict(l_max=1, widths=[8, 9]), "widths must lie in 1..channels"),
    (dict(n_basis=0), "n_basis >= 1"),
    (dict(hidden=-1), "hidden >= 0"),
])
def test_invalid_message_settings_are_refused(kw, message):
    with pytest.raises(ValueError, match=message):
        layer_configs(dict(channels=8, **kw))


def test_a_multi_layer_message_layer_needs_its_own_settings():
    from mirap.mp import MessagePassing
    cfg = _mp_cfg(channels=4, l_max=1, layers=[{}, {}])
    with pytest.raises(ValueError, match="give the layer's MPConfig"):
        MessagePassing(cfg, 8)
    layer = MessagePassing(cfg, 8, mc=layer_configs(cfg.mp)[1])
    assert layer.l_max == 1 and layer.widths == [4, 2]
    # one layer: the settings come from the configuration
    one = MessagePassing(_mp_cfg(channels=4, l_max=1), 8)
    assert one.mc.channels == 4 and one.dim == one.readout.dim()


def test_probe_ranks_may_not_exceed_the_widths():
    from mirap.mp import MessagePassing
    cfg = _mp_cfg(channels=8, l_max=2, probe_ranks=[5, 2])
    with pytest.raises(ValueError, match="probe_ranks .* exceed the widths"):
        MessagePassing(cfg, 8)
