# Copyright 2025 Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Composition-conditioned mixture of linear experts (MoLE):
forces, virial, invariance, the compiled path, checkpoints, training, the
merge and its export, float64."""

import copy
import dataclasses
import os

import numpy as np
import pytest
import torch

from mirap.common.data import read_xyz
from mirap.model import MIRAPConfig, MIRAPModel, frame_composition, geometry_args
from mirap.mole import composition_vector, expert_weights, merge, parse_composition
from mirap.train import (EFV, TrainConfig, batch_terms, build_store, fit_energy_reference,
                         fold_scaling, load_model, loss_from_terms, save_checkpoint, train)

F64 = torch.float64
WEIGHTS = (20.0, 20.0, 5.0)              # TrainConfig's lambda_e, lambda_f, lambda_v
DATA = os.path.join(os.path.dirname(__file__), "data", "CrCoNi_train.xyz")
TYPES = ["Cr", "Co", "Ni"]

READOUT = dict(probe_ranks=[3, 2, 2, 1], gram_degrees=[1, 2], diag_degrees=[3, 4],
               couplings=[[2, 1, 1]], diag_triples=[[1, 1, 2], [2, 2, 2]])
NET = dict(film_modes=2, neurons=[16, 8], type_embedding_dim=4)
VARIANTS = {
    "mole": dict(**NET, mole_experts=4),
    # with per-type cutoffs and ZBL
    "mole_percut_zbl": dict(**NET, mole_experts=3, cutoff_radial_per_type=[5.0, 4.6, 4.8],
                            cutoff_angular_per_type=[4.0, 3.6, 3.8], zbl=2.0),
    # with a message layer
    "mole_mp": dict(**NET, mole_experts=2, mp=dict(channels=6, l_max=1, n_basis=5, hidden=8)),
}
MOLE = list(VARIANTS)


def _relabel(species, k):
    """Frame k's species with a different composition: k % 4 = 1 Cr -> Ni,
    2 Co -> Cr, 3 all Ni, 0 unchanged."""
    rule = {1: {"Cr": "Ni"}, 2: {"Co": "Cr"}, 3: {"Cr": "Ni", "Co": "Ni"}}.get(k % 4, {})
    return [rule.get(s, s) for s in species]


@pytest.fixture(scope="module")
def frames():
    fr = copy.deepcopy(read_xyz(DATA)[:4])
    for k, f in enumerate(fr):
        f["species"] = _relabel(f["species"], k)
    return fr


def varied_xyz(path):
    """DATA with the compositions of :func:`_relabel`."""
    lines = open(DATA).read().splitlines()
    out, i, k = [], 0, 0
    while i < len(lines):
        n = int(lines[i])
        out += lines[i:i + 2]
        for row in lines[i + 2:i + 2 + n]:
            s, rest = row.split(None, 1)
            out.append(_relabel([s], k)[0] + " " + rest)
        i += n + 2
        k += 1
    open(path, "w").write("\n".join(out) + "\n")
    return str(path)


def perturb(model, seed=1):
    """Distinct experts, non-trivial gates and modulation."""
    g = torch.Generator().manual_seed(seed)

    def rnd(p, s):
        return s * torch.randn(p.shape, generator=g, dtype=p.dtype)
    with torch.no_grad():
        model.w_out.copy_(rnd(model.w_out, 0.3))
        for name, p in model.named_parameters():
            if not p.numel():
                continue
            if name.startswith(("gamma_", "beta_", "readout.mix", "mole_b")):
                p.copy_(rnd(p, 0.3))
            elif name.startswith(("w_hidden.", "b_hidden.")) and p.dim() == (
                    3 if name[0] == "w" else 2) and model.cfg.mole_experts:
                p.add_(rnd(p, 0.3 / (p.shape[1] ** 0.5 if p.dim() == 3 else 1.0)))


def _setup(frames, dtype=F64, **kw):
    torch.manual_seed(0)
    base = dict(type_names=TYPES, cutoff_radial=5.0, cutoff_angular=4.0,
                     widths=[12, 5, 4, 3, 2], n_basis=8, **READOUT)
    base.update(kw)
    cfg = MIRAPConfig(**base)
    store = build_store(frames, cfg, torch.device("cpu"), dtype)
    model = MIRAPModel(cfg, dtype=dtype)
    fit_energy_reference(model, store)
    model.calibrate([store.collate(list(range(store.n)))])
    perturb(model)
    return model, store


@torch.no_grad()
def _energy(model, inputs, rr, ra):
    ei = model(rr, ra, *inputs[2:])
    if model.has_zbl:
        e_z, _ = model.zbl_pair(inputs[6], inputs[4], inputs[5], ra)
        ei = ei.index_add(0, inputs[4], e_z)
    return ei.sum()


# ---------------------------------------------------------------------------

def test_defaults_are_off_and_the_start_is_the_plain_model(frames):
    """Without the key nothing changes (no new parameters or buffers); with
    it, the same seed gives the plain model's function (identical experts)
    and the plain parameters bitwise."""
    plain, store = _setup(frames, **NET)
    assert not any(k.startswith("mole_") for k in plain.state_dict())
    cfg = MIRAPConfig.from_dict({k: v for k, v in dataclasses.asdict(plain.cfg).items()
                                 if not k.startswith("mole_")})
    assert cfg == plain.cfg
    batch = store.collate([0, 1, 2, 3])
    ref = EFV(plain)(batch, create_graph=False)
    torch.manual_seed(0)
    fresh = dict(MIRAPModel(plain.cfg, dtype=F64).named_parameters())
    for kw in (dict(mole_experts=4), dict(mole_experts=2)):
        torch.manual_seed(0)
        c = MIRAPConfig(**{**dataclasses.asdict(plain.cfg), **kw})
        m = MIRAPModel(c, dtype=F64)
        # the same initial draws: shared parameters bitwise, experts copies
        # of the plain draw
        for k, p in m.named_parameters():
            if k in fresh and p.shape == fresh[k].shape:
                assert torch.equal(p, fresh[k]), k
            elif k.startswith(("w_hidden.", "b_hidden.")):
                assert all(torch.equal(e, fresh[k]) for e in p), k
        # with the plain model's trained state, the plain function
        state = {k: v for k, v in plain.state_dict().items()
                 if not k.startswith(("w_hidden.", "b_hidden."))}
        m.load_state_dict(state, strict=False)
        for a, b in zip(EFV(m)(batch, create_graph=False), ref):
            torch.testing.assert_close(a, b, atol=1e-11, rtol=1e-11)


@pytest.mark.parametrize("variant", list(VARIANTS))
def test_forces_match_finite_differences(frames, variant):
    model, store = _setup(frames, **VARIANTS[variant])
    batch = store.collate([0, 1])                 # two compositions
    efv = EFV(model)
    ei, forces, _ = efv(batch, create_graph=False)
    inputs = efv._inputs(batch)
    h = 1e-5
    for k in (3, 150):
        for a in range(3):
            d = torch.zeros(3, dtype=F64)
            d[a] = h
            es = []
            for s in (1.0, -1.0):
                rr, ra = inputs[0].clone(), inputs[1].clone()
                for rij, pi, pj in ((rr, inputs[2], inputs[3]), (ra, inputs[4], inputs[5])):
                    rij[pi == k] -= s * d
                    rij[pj == k] += s * d
                es.append(float(_energy(model, inputs, rr, ra)))
            fd = -(es[0] - es[1]) / (2 * h)
            assert abs(fd - float(forces[k, a])) < 1e-6 * max(1.0, abs(fd))


@pytest.mark.parametrize("variant", list(VARIANTS))
def test_virial_matches_strain_derivative(frames, variant):
    model, store = _setup(frames, **VARIANTS[variant])
    batch = store.collate([2])
    efv = EFV(model)
    _, _, virial = efv(batch, create_graph=False)
    w = virial.detach().sum(0).view(3, 3)
    inputs = efv._inputs(batch)
    h = 1e-6
    for a in range(3):
        for b in range(3):
            es = []
            for s in (1.0, -1.0):
                eps = torch.eye(3, dtype=F64)
                eps[a, b] += s * h
                es.append(float(_energy(model, inputs, inputs[0] @ eps.T, inputs[1] @ eps.T)))
            fd = -(es[0] - es[1]) / (2 * h)
            assert abs(fd - float(w[a, b])) < 1e-5 * max(1.0, abs(fd))


def _rotation(seed, reflect):
    g = torch.Generator().manual_seed(seed)
    q, r = torch.linalg.qr(torch.randn(3, 3, dtype=F64, generator=g))
    q = q * torch.sign(torch.diagonal(r))
    return -q if reflect else q


@pytest.mark.parametrize("reflect", [False, True])
@pytest.mark.parametrize("variant", list(VARIANTS))
def test_rotation_reflection(frames, variant, reflect):
    model, store = _setup(frames, **VARIANTS[variant])
    batch = store.collate([0, 3])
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


@pytest.mark.parametrize("variant", ["mole_percut_zbl", "mole_mp"])
def test_translation_invariance(frames, variant):
    model, store = _setup(frames, **VARIANTS[variant])
    moved = copy.deepcopy(frames[1:2])
    moved[0]["positions"] = moved[0]["positions"] + np.array([0.37, -1.21, 2.53])
    s2 = build_store(moved, model.cfg, torch.device("cpu"), F64)
    ei, f, v = EFV(model)(store.collate([1]), create_graph=False)
    ei2, f2, v2 = EFV(model)(s2.collate([0]), create_graph=False)
    torch.testing.assert_close(ei2.sum(), ei.sum(), atol=1e-9, rtol=1e-10)
    torch.testing.assert_close(f2, f, atol=1e-8, rtol=1e-8)
    torch.testing.assert_close(v2.sum(0), v.sum(0), atol=1e-8, rtol=1e-8)


@pytest.mark.parametrize("variant", MOLE)
def test_batched_compositions_match_single_frames(frames, variant):
    """In a batch of four compositions every atom reads its own frame's
    composition: the batch equals the frames one by one."""
    model, store = _setup(frames, **VARIANTS[variant])
    efv = EFV(model)
    ei, f, v = efv(store.collate([0, 1, 2, 3]), create_graph=False)
    off = 0
    for k in range(4):
        e1, f1, v1 = efv(store.collate([k]), create_graph=False)
        n = e1.shape[0]
        torch.testing.assert_close(ei[off:off + n], e1, atol=1e-12, rtol=1e-12)
        torch.testing.assert_close(f[off:off + n], f1, atol=1e-12, rtol=1e-12)
        off += n
    # the compositions do matter: the same frame read as another composition
    b = store.collate([0])
    inputs = efv._inputs(b)
    other = frame_composition(b["atom_types"][:1].expand_as(b["atom_types"]),
                              torch.zeros_like(b["atom_types"]), 1, 3, F64)
    with torch.no_grad():
        assert float((model(*inputs[:7], other) - model(*inputs)).abs().max()) > 1e-6


@pytest.mark.parametrize("variant", list(VARIANTS))
def test_compiled_graph_matches_eager(frames, variant):
    model, store = _setup(frames, **VARIANTS[variant])
    batch = store.collate([0, 1, 3])
    outs = []
    for mode in ("eager", "fx"):
        efv = EFV(model, mode)
        model.zero_grad()
        ei, f, v = efv(batch, create_graph=True)
        loss = loss_from_terms(batch_terms(ei, f, v, batch), WEIGHTS)
        loss.backward()
        grads = {k: p.grad.clone() for k, p in model.named_parameters() if p.grad is not None}
        outs.append((ei.detach(), f.detach(), v.detach(), grads))
    (e0, f0, v0, g0), (e1, f1, v1, g1) = outs
    torch.testing.assert_close(e1, e0)
    torch.testing.assert_close(f1, f0)
    torch.testing.assert_close(v1, v0)
    assert g0.keys() == g1.keys()
    assert {"mole_emb", "mole_w1", "mole_w2"} <= set(g0)
    for k in g0:
        torch.testing.assert_close(g1[k], g0[k], atol=1e-10, rtol=1e-7)


@pytest.mark.parametrize("kw", [dict(mole_experts=3),
                                dict(mole_experts=2, mp=dict(channels=6, l_max=1))])
def test_compiled_graph_with_89_elements(kw):
    """89 elements, batches of several frames at sizes other than the
    tracing sizes."""
    from mirap.common.constants import ELEMENTS
    T = 89
    cfg = MIRAPConfig(type_names=ELEMENTS[:T], cutoff_radial=5.0, cutoff_angular=5.0,
                      widths=[8, 4, 3], n_basis=5, film_modes=2,
                      neurons=[8],
                      type_embedding_dim=4, probe_ranks=[2, 2],
                      gram_degrees=[1], diag_degrees=[2], **kw)
    torch.manual_seed(0)
    model = MIRAPModel(cfg, dtype=F64)
    perturb(model)
    eager, fx = EFV(model), EFV(model, "fx")
    for n, nf, seed in ((30, 2, 1), (47, 3, 2), (61, 1, 3)):
        g = torch.Generator().manual_seed(seed)
        x = torch.rand(n, 3, generator=g, dtype=F64) * (2.2 * n ** (1 / 3))
        d = x[None, :, :] - x[:, None, :]
        r = d.norm(dim=-1)
        sidx = torch.arange(n) * nf // n                 # nf frames of consecutive atoms
        i, j = torch.nonzero((r < 5.0) & (r > 0) & (sidx[:, None] == sidx[None, :]),
                             as_tuple=True)
        b = {"rij_rad": d[i, j], "rij_ang": d[i, j].clone(), "pair_i_rad": i,
             "pair_j_rad": j, "pair_i_ang": i.clone(), "pair_j_ang": j.clone(),
             "atom_types": torch.randint(0, T, (n,), generator=g), "struct_idx": sidx,
             "num_structures": nf}
        for a, c in zip(eager(b, create_graph=True), fx(b, create_graph=True)):
            torch.testing.assert_close(c, a, atol=1e-10, rtol=1e-10)


@pytest.mark.parametrize("variant", list(VARIANTS))
def test_checkpoint_roundtrip(frames, tmp_path, variant):
    model, store = _setup(frames, **VARIANTS[variant])
    path = tmp_path / "m.pt"
    save_checkpoint(path, model, {"epoch": 0})
    m2 = load_model(path, dtype=F64)
    assert m2.cfg == model.cfg
    batch = store.collate([0, 1, 2])
    for a, b in zip(EFV(model)(batch, create_graph=False), EFV(m2)(batch, create_graph=False)):
        torch.testing.assert_close(a, b, atol=0, rtol=0)


# ---------------------------------------------------------------------------
# MoLE: merge and export

@pytest.mark.parametrize("variant", MOLE)
def test_merge_gives_the_mole_model_at_its_composition(frames, variant):
    model, store = _setup(frames, **VARIANTS[variant])
    efv = EFV(model)
    for k in range(4):
        fr = frames[k]
        plain = merge(model, fr["species"])
        assert not plain.cfg.mole_experts and not plain.uses_composition
        assert not any(n.startswith("mole_") for n in plain.state_dict())
        b = store.collate([k])
        for a, c in zip(EFV(plain)(b, create_graph=False), efv(b, create_graph=False)):
            torch.testing.assert_close(a, c, atol=1e-12, rtol=1e-10)
    # the forms of a composition agree; the weights are a distribution
    names = TYPES
    a1 = expert_weights(model, {"Cr": 1, "Ni": 3})
    a2 = expert_weights(model, ["Cr", "Ni", "Ni", "Ni"])
    a3 = expert_weights(model, [0.25, 0.0, 0.75])
    a4 = expert_weights(model, parse_composition(["Cr:0.5", "Ni=1.5"]))
    for a in (a2, a3, a4):
        torch.testing.assert_close(a, a1, atol=1e-15, rtol=0)
    assert abs(float(a1.sum()) - 1.0) < 1e-14 and float(a1.min()) > 0
    torch.testing.assert_close(composition_vector(model, names),
                               torch.full((3,), 1.0 / 3, dtype=F64))
    with pytest.raises(ValueError):
        composition_vector(model, {"Fe": 1.0})
    with pytest.raises(ValueError):
        merge(merge(model, names), names)


def test_merge_in_float32_keeps_float32(frames):
    model, store = _setup(frames, dtype=torch.float32, **VARIANTS["mole"])
    plain = merge(model, frames[1]["species"])
    assert plain.dtype == torch.float32
    b = store.collate([1])
    for a, c in zip(EFV(plain)(b, create_graph=False), EFV(model)(b, create_graph=False)):
        torch.testing.assert_close(a, c, atol=2e-4, rtol=1e-5)


def test_export_keeps_the_experts(frames, tmp_path):
    """Without a composition the file keeps the experts and the gate: the
    kernel's reference evaluator merges them for the composition of each
    structure and reproduces the MoLE model on frames of different
    compositions, also on a file cut down to the elements in another order
    (``select_elements``, as the pair style)."""
    from mirap.export import energy_from_file, main, read_mirap, select_elements
    model, store = _setup(frames, **VARIANTS["mole"])
    save_checkpoint(tmp_path / "m.pt", model, {})
    assert main([str(tmp_path / "m.pt"), str(tmp_path / "x.txt")]) == 0
    m = read_mirap(str(tmp_path / "x.txt"))
    assert m["fit"]["experts"]["K"] == model.cfg.mole_experts
    order = ["Ni", "Cr", "Co"]
    m_sel = select_elements(m, order)
    remap = torch.tensor([order.index(el) for el in TYPES])
    comps = set()
    for i in range(min(store.n, 8)):
        b = store.collate([i])
        ei_ref = EFV(model)(b, create_graph=False)[0].detach()
        geom = geometry_args(b)
        torch.testing.assert_close(energy_from_file(m, *geom), ei_ref, atol=1e-8, rtol=1e-8)
        torch.testing.assert_close(energy_from_file(m_sel, *geom[:6], remap[geom[6]]), ei_ref,
                                   atol=1e-8, rtol=1e-8)
        comps.add(tuple(torch.bincount(geom[6], minlength=len(TYPES)).tolist()))
    assert len(comps) > 1                       # the frames test several compositions


def test_export_of_a_merged_mole_model(frames, tmp_path):
    """``mirap export ck.pt out.txt --composition ...`` writes the
    merged model: the kernel's reference evaluator reproduces the MoLE model
    on a frame of that composition."""
    from mirap.export import energy_from_file, main, read_mirap
    model, store = _setup(frames, **VARIANTS["mole"])
    save_checkpoint(tmp_path / "m.pt", model, {})
    fr = frames[2]
    comp = [f"{el}:{fr['species'].count(el)}" for el in TYPES if el in fr["species"]]
    assert main([str(tmp_path / "m.pt"), str(tmp_path / "c.txt"), "--composition", *comp]) == 0
    assert main([str(tmp_path / "m.pt"), str(tmp_path / "e.txt"), "--elements", "Ni", "Cr",
                 "--composition", *comp]) == 0
    m = read_mirap(str(tmp_path / "c.txt"))
    b = store.collate([2])
    ei_ref = EFV(model)(b, create_graph=False)[0].detach()
    geom = geometry_args(b)
    torch.testing.assert_close(energy_from_file(m, *geom), ei_ref, atol=1e-8, rtol=1e-8)


# ---------------------------------------------------------------------------
# fine-tuning and other paths

@pytest.mark.parametrize("variant", ["mole", "mole_percut_zbl"])
def test_recalibration_is_folded_away(frames, variant):
    """Fine-tuning's rescaling (calibrate on new data + fold_scaling) keeps
    the function of a model with experts."""
    model, store = _setup(frames, **VARIANTS[variant])
    b = store.collate([0, 1, 2, 3])
    ref = EFV(model)(b, create_graph=False)
    old = (model.q_mean.clone(), model.q_inv_std.clone())
    model.calibrate([store.collate([3])])
    assert not torch.allclose(model.q_mean, old[0])
    fold_scaling(model, *old)
    for a, c in zip(EFV(model)(b, create_graph=False), ref):
        torch.testing.assert_close(a, c, atol=1e-9, rtol=1e-9)



def test_recalibration_refuses_message_layers(frames):
    """Message layers read the scaled descriptor: folding the new scaling
    into the fitting net alone would change the function."""
    model, store = _setup(frames, **VARIANTS["mole_mp"])
    old = (model.q_mean.clone(), model.q_inv_std.clone())
    with pytest.raises(ValueError, match="message layers"):
        fold_scaling(model, *old)


def test_hybrid_path_matches_autograd(frames):
    """tests/hybrid.py efv_hybrid (one frame: the MoLE condition is its composition)."""
    from hybrid import efv_hybrid
    model, store = _setup(frames, **VARIANTS["mole_percut_zbl"])
    b = store.collate([1])
    ref = EFV(model)(b, create_graph=False)
    for a, c in zip(efv_hybrid(model, *geometry_args(b)), ref):
        torch.testing.assert_close(a, c.detach(), atol=1e-10, rtol=1e-10)


def test_config_validation():
    with pytest.raises(ValueError):
        MIRAPConfig(type_names=TYPES, cutoff_radial=6.0, cutoff_angular=4.0,
                    mole_experts=1).validate()


# ---------------------------------------------------------------------------

@pytest.mark.parametrize("compile_", [False, pytest.param(True, marks=pytest.mark.slow)])
def test_short_training_runs(tmp_path, compile_):
    """Four compositions, experts, hybrid Muon (the expert biases on AdamW)."""
    data = varied_xyz(tmp_path / "varied.xyz")
    cfg = MIRAPConfig(**dict(
        type_names=TYPES, cutoff_radial=5.0, cutoff_angular=4.0, widths=[8, 4, 3], n_basis=6,
        probe_ranks=[2, 2], gram_degrees=[1], diag_degrees=[2], neurons=[16, 16],
        type_embedding_dim=4, mole_experts=3))
    tc = TrainConfig(**dict(
        train_xyz=data, valid_ratio=0.2, out_dir=str(tmp_path), epochs=3, batch_size=4, lr=3e-3, lr_min=1e-3,
        device="cpu", compile=compile_, compile_backend="fx"))
    logs = []
    train(cfg, tc, log=logs.append)
    rows = [l for l in open(tmp_path / "loss.out") if not l.startswith("#")]
    assert float(rows[-1].split()[7]) < float(rows[0].split()[7])
    assert any("MoLE 3 experts" in l for l in logs)
    model = load_model(tmp_path / "mirap_final.pt", dtype=F64)
    w = model.w_hidden[0]                                   # the experts moved apart
    assert float((w[0] - w[1]).abs().max()) > 1e-4


def _names(*types):
    from types import SimpleNamespace
    return SimpleNamespace(cfg=SimpleNamespace(type_names=list(types)))


@pytest.mark.parametrize("composition,message", [
    ({"Cr": 1.0, "Fe": 1.0}, "unknown element 'Fe'"),
    (["Cr", "Fe"], "unknown element 'Fe'"),
    ([1.0, 2.0], "2 entries for 3 types"),
    ([1.0, -1.0, 1.0], "amounts must be >= 0"),
    ({"Cr": 0.0, "Co": 0.0}, "not all zero"),
])
def test_invalid_compositions_are_refused(composition, message):
    with pytest.raises(ValueError, match=message):
        composition_vector(_names(*TYPES), composition)


def test_composition_forms_give_the_same_fractions():
    model = _names(*TYPES)
    expect = torch.tensor([0.5, 0.25, 0.25], dtype=F64)
    for comp in ({"Cr": 2, "Co": 1, "Ni": 1}, ["Cr", "Cr", "Co", "Ni"], [2, 1, 1]):
        torch.testing.assert_close(composition_vector(model, comp), expect)


def test_composition_of_bare_elements_is_equal_amounts():
    assert parse_composition(["Cr", "Co", "Ni"]) == {"Cr": 1.0, "Co": 1.0, "Ni": 1.0}
    assert parse_composition(["Cr", "Cr:2"]) == {"Cr": 3.0}
    assert parse_composition(["Cr=1", "Co=2.5", "Cr"]) == {"Cr": 2.0, "Co": 2.5}
