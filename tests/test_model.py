# Copyright 2025 Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Model forces / virial / invariance, compiled path, training."""

import os

import numpy as np
import pytest
import torch

from mirap.common.data import read_xyz
from mirap.model import MIRAPConfig, MIRAPModel, geometry_args
from mirap.train import (EFV, TrainConfig, batch_terms, build_store,
                                 fit_energy_reference, load_model,
                                 loss_from_terms, main, train)
from runlog import final_errors

F64 = torch.float64
WEIGHTS = (20.0, 20.0, 5.0)              # TrainConfig's lambda_e, lambda_f, lambda_v
DATA = os.path.join(os.path.dirname(__file__), "data", "CrCoNi_train.xyz")
TYPES = ["Cr", "Co", "Ni"]

VARIANTS = {
    "base": dict(),
    "film": dict(film_modes=3),
    "no_film_modes": dict(film_modes=0),         # the element rows (gamma, beta) only
    "deep": dict(widths=[8, 6, 4, 4, 2], n_basis=5, film_modes=2),
    "percut_zbl": dict(cutoff_radial_per_type=[5.0, 4.6, 4.8],
                       cutoff_angular_per_type=[4.0, 3.6, 3.8], zbl=2.0),
    "diag_2layer": dict(neurons=[16, 8], diag_degrees=[3, 4], gram_degrees=[1, 2]),
}


@pytest.fixture(scope="module")
def frames():
    return read_xyz(DATA)[:3]


def _setup(frames, dtype=F64, **kw):
    torch.manual_seed(0)
    base = dict(type_names=TYPES, cutoff_radial=5.0, cutoff_angular=4.0,
                     widths=[12, 5, 4, 3, 2], n_basis=8,
                     diag_triples=[[1, 1, 2], [2, 2, 2]])
    base.update(kw)
    cfg = MIRAPConfig(**base)
    store = build_store(frames, cfg, torch.device("cpu"), dtype)
    model = MIRAPModel(cfg, dtype=dtype)
    with torch.no_grad():               # the output layers start at zero
        model.w_out.normal_(0.0, 0.3)
        if cfg.readout_linear:
            model.lin_w.normal_(0.0, 0.03)
    fit_energy_reference(model, store)
    model.calibrate([store.collate(list(range(store.n)))])
    return model, store


@torch.no_grad()
def _energy(model, geom, rr, ra):
    ei = model(rr, ra, *geom[2:])
    if model.has_zbl:
        e_z, _ = model.zbl_pair(geom[6], geom[4], geom[5], ra)
        ei = ei.index_add(0, geom[4], e_z)
    return ei.sum()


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


def test_virial_matches_strain_derivative(frames):
    model, store = _setup(frames, **VARIANTS["percut_zbl"])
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
                es.append(float(_energy(model, geom, geom[0] @ eps.T,
                                        geom[1] @ eps.T)))
            # virial = -dE/d(eps) with r -> (1 + eps) r
            fd = -(es[0] - es[1]) / (2 * h)
            assert abs(fd - float(w[a, b])) < 1e-5 * max(1.0, abs(fd))


def _rotation(seed, reflect):
    g = torch.Generator().manual_seed(seed)
    q, r = torch.linalg.qr(torch.randn(3, 3, dtype=F64, generator=g))
    q = q * torch.sign(torch.diagonal(r))
    return -q if reflect else q


@pytest.mark.parametrize("variant", ["film", "no_film_modes", "percut_zbl"])
def test_type_sum_matches_per_pair(frames, variant):
    model, store = _setup(frames, **VARIANTS[variant])
    with torch.no_grad():               # non-trivial FiLM modulation
        for name in ("gamma_rad", "beta_rad"):
            getattr(model, name).normal_(0.0, 0.3)
    batch = store.collate([0, 1])
    out = []
    for flag in (True, False):
        model.radial_type_sum = flag
        out.append(EFV(model)(batch, create_graph=False))
    model.radial_type_sum = True
    for a, b in zip(*out):
        torch.testing.assert_close(a, b, atol=1e-10, rtol=1e-10)


@pytest.mark.parametrize("reflect", [False, True])
def test_rotation_reflection(frames, reflect):
    model, store = _setup(frames, **VARIANTS["film"])
    batch = store.collate([0])
    ei, forces, _ = EFV(model)(batch, create_graph=False)
    rot = _rotation(4, reflect)
    b2 = dict(batch)
    b2["rij_rad"] = batch["rij_rad"] @ rot.T
    b2["rij_ang"] = batch["rij_ang"] @ rot.T
    ei2, forces2, _ = EFV(model)(b2, create_graph=False)
    torch.testing.assert_close(ei2, ei, atol=1e-10, rtol=1e-10)
    torch.testing.assert_close(forces2, forces @ rot.T, atol=1e-9, rtol=1e-9)


def test_batching_is_consistent(frames):
    model, store = _setup(frames)
    efv = EFV(model)
    ei_all, f_all, _ = efv(store.collate([0, 1, 2]), create_graph=False)
    n0 = store.natoms[0]
    ei1, f1, _ = efv(store.collate([1]), create_graph=False)
    n1 = store.natoms[1]
    torch.testing.assert_close(ei_all[n0:n0 + n1], ei1)
    torch.testing.assert_close(f_all[n0:n0 + n1], f1)


def test_compiled_graph_matches_eager(frames):
    model, store = _setup(frames, **VARIANTS["percut_zbl"])
    batch = store.collate([0, 2])
    outs = []
    for mode in ("eager", "fx"):
        efv = EFV(model, mode)
        model.zero_grad()
        ei, f, v = efv(batch, create_graph=True)
        t = batch_terms(ei, f, v, batch)
        loss = loss_from_terms(t, WEIGHTS)
        loss.backward()
        grads = {k: p.grad.clone() for k, p in model.named_parameters()
                 if p.grad is not None}
        outs.append((ei.detach(), f.detach(), v.detach(), grads))
    (e0, f0, v0, g0), (e1, f1, v1, g1) = outs
    torch.testing.assert_close(e1, e0)
    torch.testing.assert_close(f1, f0)
    torch.testing.assert_close(v1, v0)
    assert g0.keys() == g1.keys()
    for k in g0:
        torch.testing.assert_close(g1[k], g0[k], atol=1e-10, rtol=1e-7)


def test_short_training_reduces_error(tmp_path):
    cfg = MIRAPConfig(**dict(type_names=TYPES, cutoff_radial=5.0, cutoff_angular=4.0,
                                  widths=[8, 4, 3], n_basis=6, neurons=[16]))
    tc = TrainConfig(**dict(train_xyz=DATA, valid_ratio=0.2, out_dir=str(tmp_path), epochs=6,
                                 batch_size=4, lr=3e-3, lr_min=1e-3, device="cpu"))
    logs = []
    train(cfg, tc, log=logs.append)
    rows = [l for l in open(tmp_path / "loss.out") if not l.startswith("#")]
    f_first = float(rows[0].split()[7])
    f_last = float(rows[-1].split()[7])
    assert f_last < f_first
    model = load_model(tmp_path / "mirap_final.pt")
    assert model.dim > 0


@pytest.mark.parametrize("variant", ["base", "film", "deep", "percut_zbl"])
@pytest.mark.parametrize("type_sum", [True, False])
def test_hybrid_forces_match_autograd(frames, variant, type_sum):
    from hybrid import efv_hybrid
    model, store = _setup(frames, **VARIANTS[variant])
    model.radial_type_sum = type_sum
    batch = store.collate([0, 1])
    ref = EFV(model)(batch, create_graph=False)
    out = efv_hybrid(model, *geometry_args(batch))
    for a, b in zip(ref, out):
        torch.testing.assert_close(b, a.detach(), atol=1e-10, rtol=1e-10)


def test_production_weights_training_runs(tmp_path):
    """The loss weights 20 / 20 / 5 and weight decay of the released models."""
    cfg = MIRAPConfig(**dict(type_names=TYPES, cutoff_radial=5.0, cutoff_angular=4.0,
                                  widths=[8, 4, 3], n_basis=6, neurons=[16]))
    tc = TrainConfig(**dict(train_xyz=DATA, valid_ratio=0.2, out_dir=str(tmp_path), epochs=4,
                                 batch_size=4, lr=2e-3, lr_min=2e-5, device="cpu",
                                 lambda_e=20.0, lambda_f=20.0, lambda_v=5.0,
                                 weight_decay=1e-3))
    logs = []
    train(cfg, tc, log=logs.append)
    assert any("(Muon " in l for l in logs)
    rows = [l for l in open(tmp_path / "loss.out") if not l.startswith("#")]
    assert float(rows[-1].split()[7]) < float(rows[0].split()[7])


def test_batched_muon_orthogonalises():
    from mirap.optim import _orthogonalise
    g = torch.randn(3, 20, 7, dtype=F64)
    u = _orthogonalise(g, steps=10)
    s = torch.linalg.svdvals(u)
    assert s.min() > 0.5 and s.max() < 1.5      # NS drives singular values to ~1


def test_padded_orthogonalisation_is_exact():
    """One zero-padded batch gives each matrix's own Newton–Schulz result."""
    from mirap.optim import _orthogonalise, _orthogonalise_many
    torch.manual_seed(0)
    gs = [torch.randn(*s) for s in ((9, 24), (24, 9), (12, 12), (3, 20, 7), (4, 2))]
    for g, u in zip(gs, _orthogonalise_many(gs)):
        torch.testing.assert_close(u, _orthogonalise(g), atol=1e-5, rtol=1e-4)


def test_matrices_of_like_sizes_are_orthogonalised_together():
    """Large and small matrices go in batches of their own, each matrix once, with the same result."""
    from mirap.optim import _bundles, _orthogonalise, _orthogonalise_many
    torch.manual_seed(0)
    gs = [torch.randn(*s) for s in ((400, 900), (12, 12), (3, 300, 380), (900, 390), (64, 8), (2, 20, 7))]
    bundles = _bundles([(1, 400, 900), (1, 12, 12), (3, 300, 380), (1, 390, 900), (1, 8, 64), (2, 7, 20)])
    assert sorted(i for b in bundles for i in b) == list(range(6))
    assert [0, 3] in bundles and len(bundles) > 1
    for g, u in zip(gs, _orthogonalise_many(gs)):
        assert u.shape == g.shape
        torch.testing.assert_close(u, _orthogonalise(g), atol=1e-5, rtol=1e-3)


@pytest.mark.slow
def test_xyz_test_set_is_evaluated(tmp_path):
    cfg = MIRAPConfig(**dict(type_names=TYPES, cutoff_radial=5.0, cutoff_angular=4.0,
                                  widths=[8, 4, 3], n_basis=6, neurons=[16]))
    tc = TrainConfig(**dict(train_xyz=DATA, valid_ratio=0.2, out_dir=str(tmp_path), epochs=4, batch_size=4,
                                 lr=2e-3, lr_min=2e-5, device="cpu", weight_decay=1e-3,
                                 test_xyz=DATA))
    logs = []
    train(cfg, tc, log=logs.append)
    r = final_errors(tmp_path)
    assert r["test"]["F_mae"] > 0 and r["valid"]["E_mae"] > 0 and r["epoch"] == 4
    assert not os.path.exists(tmp_path / "metrics.json")
    # the model file: the model, its provenance and the epochs done, no errors
    ck = torch.load(tmp_path / "mirap_final.pt", weights_only=False)
    assert set(ck) == {"config", "state_dict", "meta"}
    assert set(ck["meta"]) == {"mirap", "commit", "torch", "date", "epoch", "epochs"}
    # train.log: every line of the screen output
    with open(tmp_path / "train.log", encoding="utf-8") as fh:
        assert fh.read().splitlines() == [str(m) for m in logs]
    # a resumed run (here: run again into the same directory) appends after a blank line
    train(cfg, tc, log=lambda *_: None)
    with open(tmp_path / "train.log", encoding="utf-8") as fh:
        text = fh.read().splitlines()
    assert text[:len(logs)] == [str(m) for m in logs] and text[len(logs)] == ""
    assert text[len(logs) + 1].startswith(" __  __") and sum(l.startswith("final ") for l in text) == 2


def test_a_failing_run_logs_its_traceback(tmp_path, monkeypatch):
    from mirap import inputs
    import mirap.train as mt

    def boom(*args, **kwargs):
        raise RuntimeError("stopped for the test")

    monkeypatch.setattr(mt, "EFV", boom)
    inputs.write(str(tmp_path / "in.toml"), {
        "model": dict(type_names=TYPES, cutoff_radial=5.0, cutoff_angular=4.0, widths=[8, 4, 3],
                      n_basis=6, neurons=[16]),
        "train": dict(train_xyz=DATA, valid_ratio=0.2, out_dir=str(tmp_path / "run"), epochs=1,
                      device="cpu")})
    with pytest.raises(RuntimeError, match="stopped for the test"):
        main([str(tmp_path / "in.toml")])
    with open(tmp_path / "run" / "train.log", encoding="utf-8") as fh:
        text = fh.read()
    assert text.startswith(" __  __") and "Traceback" in text and "RuntimeError: stopped for the test" in text


def _write_arrays(frames, out):
    from mirap.arraydata import ArrayWriter
    w = ArrayWriter(str(out), ["Ni", "Co", "Cr"])        # a different order than TYPES
    for f in frames:
        w.add(f["positions"], f["species"], f["cell"], f["energy"], f["forces"],
              virial=f["virial"])
    w.close()


def test_array_store_matches_stream_store(frames, tmp_path):
    from mirap.arraydata import ArrayStore
    model, store = _setup(frames, **VARIANTS["percut_zbl"])
    _write_arrays(frames, tmp_path / "arr")
    astore = ArrayStore(str(tmp_path / "arr"), "cpu", F64, model.cfg)
    assert astore.n == len(frames)
    for idx in ([0, 2], [1]):
        a = EFV(model)(store.collate(idx), create_graph=False)
        b_batch = astore.collate(idx)
        b = EFV(model)(b_batch, create_graph=False)
        for x, y in zip(a, b):            # positions are stored as float32
            torch.testing.assert_close(y, x, atol=2e-4, rtol=1e-3)
        t_ref = batch_terms(*[t.detach() for t in a], store.collate(idx))
        t_arr = batch_terms(*[t.detach() for t in b], b_batch)
        for k in ("e", "f", "s", "v_abs"):
            torch.testing.assert_close(t_arr[k], t_ref[k], atol=1e-6, rtol=1e-3)
    lists = astore.batch_lists(batch_atoms=150)
    assert sum(len(l) for l in lists) == len(frames)


def test_flat_neighbor_search_matches_batched():
    """Same pair set as the batched search, on small, skewed and
    large cells (many periodic images), including chunked candidates."""
    from mirap.arraydata import image_repeats, search_neighbors_flat
    from mirap.common.datapath import search_neighbors_batched
    g = np.random.default_rng(3)
    cells, pos, nat = [], [], []
    for n, scale in ((1, 2.3), (2, 3.0), (5, 4.0), (17, 7.5), (40, 10.0), (3, 2.7)):
        c = scale * (np.eye(3) + 0.25 * g.standard_normal((3, 3)))
        cells.append(c)
        pos.append(g.random((n, 3)) @ c)
        nat.append(n)
    nat = np.array(nat)
    off = np.concatenate([[0], np.cumsum(nat)[:-1]])
    P = torch.tensor(np.concatenate(pos), dtype=F64)
    Cl = torch.tensor(np.stack(cells), dtype=F64)
    rc = 5.0

    def key(pi, pj, rij):
        return sorted(zip(pi.tolist(), pj.tolist(),
                          np.round(rij.numpy(), 6).tolist()))
    ref = search_neighbors_batched(P, Cl, nat, off, rc, F64)
    for chunk in (1 << 23, 1000):
        new = search_neighbors_flat(P, Cl, nat, off, image_repeats(np.stack(cells), rc),
                                    rc, max_candidates=chunk)
        assert len(new[0]) == len(ref[0]) > 0
        assert key(*new[:3]) == key(*ref[:3])
        torch.testing.assert_close(new[3], torch.linalg.vector_norm(new[2], dim=-1))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_triton_neighbor_search_matches_flat():
    from mirap.arraydata import image_repeats, search_neighbors_flat
    from mirap.nbr_kernel import HAVE_TRITON, search_neighbors_triton
    if not HAVE_TRITON:
        pytest.skip("no Triton")
    g = np.random.default_rng(5)
    cells, pos, nat = [], [], []
    for _ in range(300):
        n = int(g.integers(1, 60))
        c = (1.5 + 0.35 * n ** (1 / 3) * 3.0) * (np.eye(3) + 0.2 * g.standard_normal((3, 3)))
        cells.append(c)
        pos.append(g.random((n, 3)) @ c)
        nat.append(n)
    nat = np.array(nat)
    off = np.concatenate([[0], np.cumsum(nat)[:-1]])
    cells = np.stack(cells)
    rc = 6.0
    nrep = image_repeats(cells, rc)
    for dt in (torch.float32, F64):
        P = torch.tensor(np.concatenate(pos), dtype=dt, device="cuda")
        Cl = torch.tensor(cells, dtype=dt, device="cuda")
        meta = torch.tensor(np.concatenate([np.repeat(np.arange(len(nat)), nat), nat, off,
                                            nrep.reshape(-1)]).astype(np.int32), device="cuda")
        ref = search_neighbors_flat(P, Cl, nat, off, nrep, rc)
        new = search_neighbors_triton(P, Cl, meta, len(nat), rc)
        assert len(new[0]) == len(ref[0]) > 0

        def key(pi, pj, rij):
            return sorted(zip(pi.tolist(), pj.tolist(), np.round(rij.cpu().numpy(), 3).tolist()))
        assert key(*new[:3]) == key(*ref[:3])


def test_training_from_arrays(tmp_path):
    frames = read_xyz(DATA)
    _write_arrays(frames[:16], tmp_path / "tr")
    _write_arrays(frames[16:], tmp_path / "va")
    cfg = MIRAPConfig(**dict(type_names=TYPES, cutoff_radial=5.0, cutoff_angular=4.0,
                                  widths=[8, 4, 3], n_basis=6, neurons=[16],
                                  type_embedding_dim=4))
    tc = TrainConfig(**dict(
        train_arrays=str(tmp_path / "tr"), valid_arrays=str(tmp_path / "va"),
        test_arrays=str(tmp_path / "va"), out_dir=str(tmp_path / "run"),
        epochs=3, batch_atoms=300, lr=2e-3, lr_min=2e-5, device="cpu", weight_decay=1e-3))
    train(cfg, tc, log=lambda *_: None)
    assert final_errors(tmp_path / "run")["test"]["F_mae"] > 0


def test_time_budget_stops_before_an_epoch_that_does_not_fit(tmp_path):
    frames = read_xyz(DATA)
    _write_arrays(frames[:16], tmp_path / "tr")
    _write_arrays(frames[16:], tmp_path / "va")
    cfg = MIRAPConfig(**dict(type_names=TYPES, cutoff_radial=5.0, cutoff_angular=4.0,
                                  widths=[8, 4, 3], n_basis=6, neurons=[16],
                                  type_embedding_dim=4))
    tc = TrainConfig(**dict(
        train_arrays=str(tmp_path / "tr"), valid_arrays=str(tmp_path / "va"),
        out_dir=str(tmp_path / "run"), epochs=50, batch_atoms=300, lr=2e-3,
        device="cpu", max_hours=1e-9))
    logs = []
    train(cfg, tc, log=logs.append)
    assert final_errors(tmp_path / "run")["epoch"] == 1     # stopped after the first epoch
    assert any("time limit" in l for l in logs)
    assert os.path.exists(tmp_path / "run" / "mirap_final.pt")
    assert not os.path.exists(tmp_path / "run" / "mirap_last.pt")


@pytest.mark.parametrize("robust", [False, True])
def test_energy_reference_refit_removes_an_injected_offset(frames, robust):
    from mirap.train import refit_energy_reference
    model, store = _setup(frames, **VARIANTS["film"])
    efv = EFV(model)
    b = store.collate(list(range(store.n)))

    def frame_energies():
        ei = efv(b, create_graph=False)[0].detach()
        return torch.zeros(b["num_structures"], dtype=F64).index_add(0, b["struct_idx"], ei)
    refit_energy_reference(model, efv, store, batch_size=4, robust=robust)
    ref = frame_energies()
    with torch.no_grad():
        model.e_ref.add_(torch.tensor([0.3, -0.2, 0.1], dtype=F64))
    assert (frame_energies() - ref).abs().max() > 1.0
    refit_energy_reference(model, efv, store, batch_size=4, robust=robust)
    # element references are only identifiable up to the span of the
    # compositions; the energies they produce are what must come back
    torch.testing.assert_close(frame_energies(), ref, atol=1e-3 * b["natoms"].max().item(), rtol=0)


@pytest.mark.parametrize("robust", [False, True])
def test_energy_reference_refit_blocks_match_a_dense_solve(frames, robust):
    """The sparse compositions and blocked normal equations of the refit give
    the dense solve: blocks of 7 frames and one block agree with a direct
    float64 least-squares / IRLS on the full composition matrix."""
    from mirap.train import refit_energy_reference
    model, store = _setup(frames, **VARIANTS["film"])
    efv = EFV(model)
    b = store.collate(list(range(store.n)))
    T = model.num_types
    ei = efv.energies(b)
    ns, sidx = b["num_structures"], b["struct_idx"]
    na = b["natoms"].double()
    A = torch.zeros(ns * T, dtype=F64).index_add(0, sidx * T + b["atom_types"],
                                                 torch.ones_like(ei)).view(ns, T) / na[:, None]
    r = (torch.zeros(ns, dtype=F64).index_add(0, sidx, ei) - b["energy"]) / na
    eye = 1e-8 * float((A * A).sum()) / T * torch.eye(T, dtype=F64)
    d = torch.linalg.solve(A.T @ A + eye, A.T @ r)
    for _ in range(30 if robust else 0):
        w = 1.0 / (r - A @ d).abs().clamp(min=1e-4)
        d = torch.linalg.solve(A.T @ (w[:, None] * A) + eye, A.T @ (w * r))
    e0 = model.e_ref.detach().clone()
    for chunk in (7, 10 ** 6):
        with torch.no_grad():
            model.e_ref.copy_(e0)
        refit_energy_reference(model, efv, store, batch_size=4, robust=robust, chunk=chunk)
        # (IRLS amplifies the summation order, which differs between BLAS libraries)
        tol = 1e-5 if robust else 1e-8
        torch.testing.assert_close(model.e_ref.detach(), e0 - d, atol=tol, rtol=0)


def test_unknown_keys_fail():
    with pytest.raises(ValueError, match="unknown MIRAP config keys: \\['not_a_key'\\]"):
        MIRAPConfig.from_dict({"type_names": TYPES, "not_a_key": None})
    with pytest.raises(ValueError, match="unknown train keys: \\['not_a_key'\\]"):
        TrainConfig.from_dict({"epochs": 3, "not_a_key": 0})
    assert TrainConfig.from_dict({"epochs": 3}) == TrainConfig(epochs=3)


def test_example_inputs_load():
    import glob
    from mirap import inputs
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    paths = glob.glob(os.path.join(root, "examples", "*", "input-*.toml"))
    assert len(paths) >= 8
    for p in paths:
        d = inputs.read(p)
        if d.get("model"):
            MIRAPConfig.from_dict(d["model"])
        TrainConfig.from_dict(d["train"])


def test_main_trains_from_an_input_file(tmp_path):
    from mirap import inputs
    model = dict(type_names=TYPES, cutoff_radial=5.0, cutoff_angular=4.0, widths=[8, 4, 3],
                 n_basis=6, neurons=[16])
    t = dict(train_xyz=DATA, valid_ratio=0.2, out_dir=str(tmp_path / "run"), epochs=1, batch_size=8,
             device="cpu")
    path = tmp_path / "input.toml"
    inputs.write(str(path), {"model": model, "train": t}, header="a test input")
    assert main([str(path)]) == 0
    with pytest.raises(ValueError, match="TOML"):
        main([str(tmp_path / "input.json")])
    assert os.path.exists(tmp_path / "run" / "mirap_final.pt")


def test_config_errors_come_before_the_data(tmp_path):
    """A bad model config fails before the XYZ files are converted."""
    cfg = MIRAPConfig(type_names=TYPES, cutoff_radial=5.0, cutoff_angular=4.0, widths=[8, 4, 6],
                      n_basis=6, neurons=[16])
    tc = TrainConfig(train_xyz=DATA, valid_ratio=0.2, out_dir=str(tmp_path), epochs=1, device="cpu")
    with pytest.raises(ValueError, match="W_l <= W_1"):
        train(cfg, tc, log=lambda *_: None)
    assert not os.path.exists(tmp_path / "arrays")


def test_squared_energy_loss_weighs_frames_by_their_error():
    """energy_loss "squared": a frame at the running MAE (e_scale) gets the MAE's gradient, a frame k
    times worse k times it; the forces and the virial keep their MAE terms."""
    de = torch.tensor([0.002, -0.006], dtype=torch.float64, requires_grad=True)   # eV/atom
    t = {"e_abs": de.abs().sum(), "e_sq": (de * de).sum(), "n_e": torch.tensor(2.0, dtype=torch.float64),
         "f_norm": torch.tensor(3.0), "n_f": torch.tensor(1.0), "v_abs": torch.tensor(0.0),
         "n_v": torch.tensor(0.0)}
    g_mae, = torch.autograd.grad(loss_from_terms(t, (1.0, 0.0, 0.0)), de, retain_graph=True)
    g_sq, = torch.autograd.grad(loss_from_terms(t, (1.0, 0.0, 0.0), e_scale=0.002), de)
    torch.testing.assert_close(g_mae, torch.tensor([0.5, -0.5], dtype=torch.float64))
    torch.testing.assert_close(g_sq, torch.tensor([0.5, -1.5], dtype=torch.float64))
    assert float(loss_from_terms(t, (0.0, 2.0, 0.0), e_scale=0.002)) == pytest.approx(6.0)
    # force_loss "squared": the same per atom (two atoms, errors 0.02 and 0.1 eV/A along x)
    df = torch.tensor([[0.02, 0.0, 0.0], [0.1, 0.0, 0.0]], dtype=torch.float64, requires_grad=True)
    t = {"e_abs": torch.tensor(0.0), "n_e": torch.tensor(1.0), "f_norm": df.norm(dim=-1).sum(),
         "f_sq": (df * df).sum(), "n_f": torch.tensor(2.0, dtype=torch.float64), "v_abs": torch.tensor(0.0),
         "n_v": torch.tensor(0.0)}
    g_mae, = torch.autograd.grad(loss_from_terms(t, (0.0, 1.0, 0.0)), df, retain_graph=True)
    g_sq, = torch.autograd.grad(loss_from_terms(t, (0.0, 1.0, 0.0), f_scale=0.02), df)
    torch.testing.assert_close(g_mae[:, 0], torch.tensor([0.5, 0.5], dtype=torch.float64))
    torch.testing.assert_close(g_sq[:, 0], torch.tensor([0.5, 2.5], dtype=torch.float64))


def test_squared_energy_loss_and_stage2_train_and_resume(tmp_path):
    """energy_loss "squared" with a second stage: the run trains, logs the switch, keeps the running
    energy MAE in its checkpoint and resumes from it; bad values are refused."""
    cfg = MIRAPConfig(**dict(type_names=TYPES, cutoff_radial=5.0, cutoff_angular=4.0, widths=[8, 4, 3],
                             n_basis=6, neurons=[16]))
    keys = dict(train_xyz=DATA, valid_ratio=0.2, out_dir=str(tmp_path), batch_size=4, lr=3e-3, lr_min=1e-3,
                device="cpu", energy_loss="squared", force_loss="squared", stage2_start=0.5,
                stage2_energy_factor=10.0, checkpoint_every=1)
    lines = []
    train(cfg, TrainConfig(**dict(keys, epochs=2)), log=lambda *a: lines.append(" ".join(map(str, a))))
    assert any(l.startswith("loss    energy squared") for l in lines)
    assert any(l.startswith("loss    stage 2 from step") for l in lines)
    st = torch.load(tmp_path / "mirap_checkpoint.pt", weights_only=False)
    assert st["energy_scale"] > 0 and st["force_scale"] > 0
    rows = [l for l in open(tmp_path / "loss.out") if not l.startswith("#")]
    assert all(np.isfinite(float(r.split()[2])) for r in rows)
    lines.clear()
    train(cfg, TrainConfig(**dict(keys, epochs=3, resume=True)), log=lambda *a: lines.append(" ".join(map(str, a))))
    assert len([l for l in open(tmp_path / "loss.out") if not l.startswith("#")]) == 3
    for bad in (dict(energy_loss="mse"), dict(force_loss="huber"), dict(stage2_start=1.0),
                dict(stage2_energy_factor=0.0)):
        with pytest.raises(ValueError):
            train(cfg, TrainConfig(**dict(keys, epochs=1, out_dir=str(tmp_path / "bad"), **bad)),
                  log=lambda *a: None)
