# Copyright 2025 Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Descriptors (mirap/descriptor.py) and the extrapolation grade
(mirap/extrapolation.py): the energy from the features, invariances, MaxVol,
the grade of training and of new structures, the choice of frames."""

import json
import os

import numpy as np
import pytest
import torch

from mirap import descriptor as mdesc
from mirap import extrapolation as mext
from mirap.calculator import MIRAPCalculator
from mirap.common.data import read_xyz
from mirap.model import MIRAPConfig, MIRAPModel, frame_composition, geometry_args
from mirap.train import build_store, save_checkpoint

F64 = torch.float64
DATA = os.path.join(os.path.dirname(__file__), "data", "CrCoNi_train.xyz")
TYPES = ["Cr", "Co", "Ni"]
BASE = dict(type_names=TYPES, cutoff_radial=5.0, cutoff_angular=4.0, widths=[8, 4, 3], n_basis=6,
            neurons=[16], type_embedding_dim=4)
TIERS = {"local": {},
         "mole": dict(neurons=[16, 12], mole_experts=3),
         "mp": dict(mp=dict(channels=8, l_max=1, widths=[8, 4], probe_ranks=[2], hidden=8, n_basis=6)),
         "x": dict(xnet=dict(channels=8, l_max=1, layers=1, radial_hidden=8, type_dim=4, heads=2, ffn_mult=2,
                             cutoff=3.5))}


def calibrated(frames, seed=0, **kw):
    torch.manual_seed(seed)
    m = MIRAPModel(MIRAPConfig(**{**BASE, **kw}), dtype=F64).eval()
    with torch.no_grad():                     # MoLE starts with identical experts: make the composition matter
        for n, p in m.named_parameters():
            if m.cfg.mole_experts and (n.startswith("mole_") or n.startswith("w_hidden")):
                p.add_(0.1 * torch.randn_like(p))
    m.calibrate([build_store(frames, m.cfg, torch.device("cpu"), F64).collate(list(range(len(frames))))])
    return m


@pytest.fixture(scope="module")
def train_frames():
    return read_xyz(DATA)


@pytest.fixture(scope="module")
def model_file(tmp_path_factory, train_frames):
    path = str(tmp_path_factory.mktemp("ext") / "model.pt")
    save_checkpoint(path, calibrated(train_frames, mole_experts=2, neurons=[16, 12]))
    return path


@pytest.fixture(scope="module")
def active_set(tmp_path_factory, model_file):
    path = str(tmp_path_factory.mktemp("ext") / "active_set.pt")
    mext.build_active_set(model_file, DATA, path, dtype="float64", log=lambda s: None)
    return path


def rotated(f, axis=(1.0, 2.0, 3.0), angle=0.7):
    a = np.asarray(axis) / np.linalg.norm(axis)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    R = np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K
    return {**f, "positions": f["positions"] @ R.T, "cell": f["cell"] @ R.T}


def write_xyz(path, frames, labels=False):
    """Extended XYZ of ``frames``; without labels as an MD trajectory has none."""
    with open(path, "w") as f:
        for fr in frames:
            lat = " ".join(f"{v:.10f}" for v in np.asarray(fr["cell"]).ravel())
            f.write(f'{fr["natoms"]}\nLattice="{lat}" Properties=species:S:1:pos:R:3\n')
            for s, p in zip(fr["species"], fr["positions"]):
                f.write(f"{s} {p[0]:.10f} {p[1]:.10f} {p[2]:.10f}\n")


@pytest.mark.parametrize("tier", TIERS)
def test_energy_from_features(train_frames, tier):
    """The features are those of the forward pass: the energy follows from them
    (a guard against :func:`features` drifting from MIRAPModel.forward)."""
    fr = train_frames[:3]
    m = calibrated(fr, **TIERS[tier])
    b = build_store(fr, m.cfg, torch.device("cpu"), F64).collate([0, 1, 2])
    types = b["atom_types"]
    comp = frame_composition(types, b["struct_idx"], 3, m.num_types, F64) if m.uses_composition else None
    with torch.no_grad():
        kw = {"comp": comp} if comp is not None else {}
        ref = m(*geometry_args(b), **kw)
    x, h = mdesc.features(m, b)
    oh = torch.nn.functional.one_hot(types, m.num_types).to(F64)
    e = (h * (oh @ m.w_out)).sum(-1) + oh @ m.e_ref
    if m.cfg.readout_linear:
        e = e + (x * (oh @ m.lin_w)).sum(-1)
    assert x.shape[1] == m.w_hidden[0].shape[-2] - m.type_emb.shape[1]
    assert h.shape[1] == m.w_hidden[-1].shape[-1]
    torch.testing.assert_close(e, ref, rtol=1e-11, atol=1e-11)


def test_invariance_and_composition(train_frames):
    """Rotation and the supercell leave both levels unchanged; another frame
    composition (MoLE) changes h and not x."""
    f = train_frames[0]
    m = calibrated(train_frames[:2], mole_experts=3, neurons=[16, 12])
    cpu = torch.device("cpu")

    def feats(fr):
        return mdesc.features(m, build_store([fr], m.cfg, cpu, F64).collate([0]))
    x0, h0 = feats(f)
    xr, hr = feats(rotated(f))
    torch.testing.assert_close(xr, x0, rtol=1e-9, atol=1e-10)
    torch.testing.assert_close(hr, h0, rtol=1e-9, atol=1e-10)
    n = f["natoms"]
    sc = {**f, "natoms": 2 * n, "species": list(f["species"]) * 2, "cell": f["cell"] * np.array([[2.0], [1.0], [1.0]]),
          "positions": np.concatenate([f["positions"], f["positions"] + f["cell"][0]])}
    xs, hs = feats(sc)
    torch.testing.assert_close(xs[:n], x0, rtol=1e-9, atol=1e-10)
    torch.testing.assert_close(hs[:n], h0, rtol=1e-9, atol=1e-10)
    # four images along a: changing the species of image 0 changes the frame's composition, and
    # the atoms of image 2 keep their neighbours (a full cell from image 0 on both sides)
    a = np.asarray(f["cell"][0])
    assert np.linalg.norm(a) > m.cfg.cutoff_radial
    big = {**f, "natoms": 4 * n, "species": list(f["species"]) * 4, "cell": f["cell"] * np.array([[4.0], [1.0], [1.0]]),
           "positions": np.concatenate([f["positions"] + k * a for k in range(4)])}
    other = {**big, "species": ["Ni"] * n + list(f["species"]) * 3}
    xb, hb = feats(big)
    xo, ho = feats(other)
    torch.testing.assert_close(xo[2 * n:3 * n], xb[2 * n:3 * n], rtol=1e-9, atol=1e-10)
    assert float((ho[2 * n:3 * n] - hb[2 * n:3 * n]).norm()) > 1e-6


def test_descriptor_cli_and_calculator(tmp_path, model_file, train_frames):
    out = str(tmp_path / "d.npz")
    assert mdesc.main([model_file, DATA, "--level", "last", "--out", out, "--dtype", "float64"]) == 0
    z = np.load(out)
    meta = json.loads(str(z["meta"]))
    assert meta["level"] == "last" and meta["type_names"] == TYPES
    assert z["natoms"].sum() == z["descriptor"].shape[0] == z["types"].shape[0]
    assert len(z["natoms"]) == len(train_frames)
    from ase import Atoms
    f = train_frames[1]
    a = Atoms(f["species"], positions=f["positions"], cell=f["cell"], pbc=True)
    d = MIRAPCalculator(model_file).get_descriptors(a, "last")
    n0 = int(z["natoms"][0])
    np.testing.assert_allclose(d, z["descriptor"][n0:n0 + f["natoms"]], rtol=2e-5, atol=2e-5)
    with pytest.raises(ValueError):
        mdesc.descriptors(model_file, DATA, level="q")


def test_maxvol_finds_a_dominant_submatrix():
    """After MaxVol no coefficient exceeds tol, the volume grew and the rows
    leaving the active set stayed among the candidates."""
    torch.manual_seed(1)
    n, r = 300, 12
    x = torch.randn(n, r, dtype=F64) @ torch.diag(torch.logspace(0, -2, r, dtype=F64))
    e = mext._Element("X")
    e.V, e.scale = torch.eye(r, dtype=F64), torch.ones(r, dtype=F64)
    src = torch.stack([torch.arange(n), torch.zeros(n, dtype=torch.long)], 1)
    e.init_from_rows(x.clone(), src)
    v0 = abs(float(torch.linalg.det(e.X)))
    y, s = x.clone(), src.clone()
    swaps = e.maxvol(y, s, 1.01)
    assert swaps > 0 and abs(float(torch.linalg.det(e.X))) > v0
    assert float(e.coefficients(x).abs().max()) <= 1.01 + 1e-9
    assert sorted(s[:, 0].tolist() + e.src[:, 0].tolist()).count(0) >= 1
    torch.testing.assert_close(e.Ainv, torch.linalg.inv(e.X), rtol=1e-8, atol=1e-8)


@pytest.mark.parametrize("col", [0, 2])
def test_directions_the_rows_do_not_span_leave_the_subspace(col):
    """An exactly zero or a repeated column is dropped; rows that span nothing are an error."""
    torch.manual_seed(2)
    n, r = 40, 5
    for fill in ("zero", "repeat"):
        x = torch.randn(n, r, dtype=F64)
        x[:, col] = 0.0 if fill == "zero" else x[:, (col + 1) % r]
        e = mext._Element("X")
        e.V, e.scale = torch.eye(r, dtype=F64), torch.ones(r, dtype=F64)
        keep = e.init_from_rows(x, torch.zeros(n, 2, dtype=torch.long))
        assert int(keep.sum()) == r - 1 and e.r == r - 1 and e.X.shape == (r - 1, r - 1)
        if fill == "zero":
            assert not bool(keep[col])
        torch.testing.assert_close(e.Ainv @ e.X, torch.eye(r - 1, dtype=F64), rtol=0, atol=1e-10)
    e = mext._Element("X")
    e.V, e.scale = torch.eye(r, dtype=F64), torch.ones(r, dtype=F64)
    with pytest.raises(ValueError, match="element X: the descriptor rows .* span no direction"):
        e.init_from_rows(torch.zeros(n, r, dtype=F64), torch.zeros(n, 2, dtype=torch.long))


def test_grade_of_training_and_new_structures(tmp_path, model_file, active_set, train_frames):
    """Every training atom grades <= tol, a rotation does not change the grade,
    compressed cells (never seen) grade far above 1."""
    g = mext.compute_gamma(model_file, active_set, DATA, dtype="float64", per_atom=True, log=lambda s: None)
    assert float(g["gamma"].max()) <= 1.01 + 1e-9 and float(g["gamma_res"].max()) <= 1.0 + 1e-9
    aset = mext.ActiveSet.load(active_set, mext._load(model_file, "cpu", "float64"))
    if all(e.r == e.V.shape[0] for e in aset.elements if e.r):   # (subspaces of the whole space: no residual)
        assert not g["gamma_res_atoms"].any()
    assert g["gamma_atoms"].shape[0] == g["natoms"].sum()
    k = int(np.argmax(g["grade"]))
    first = int(g["natoms"][:k].sum())
    assert g["grade"][k] == pytest.approx(max(g["gamma_atoms"][first:first + g["natoms"][k]].max(),
                                              g["gamma_res_atoms"][first:first + g["natoms"][k]].max()))
    rot = str(tmp_path / "rot.xyz")
    write_xyz(rot, [rotated(f) for f in train_frames[:4]])
    gr = mext.compute_gamma(model_file, active_set, rot, dtype="float64", log=lambda s: None)
    np.testing.assert_allclose(gr["gamma"], g["gamma"][:4], rtol=1e-6, atol=1e-6)
    pressed = str(tmp_path / "pressed.xyz")
    write_xyz(pressed, [{**f, "positions": f["positions"] * 0.8, "cell": f["cell"] * 0.8} for f in train_frames[:3]])
    gp = mext.compute_gamma(model_file, active_set, pressed, dtype="float64", log=lambda s: None)
    assert float(gp["grade"].min()) > 2.0


def test_check_passes_alone_bring_every_training_atom_under_tol(tmp_path, model_file, monkeypatch):
    """First active rows from a row sample of only K rows and no MaxVol sweep:
    the check passes do all the swaps (the rows above tol collected per
    element over several batches, then screened in); the build converges and
    every training atom grades <= tol."""
    sweeps, real_pass, real_seed = [], mext._pass, mext._seed

    def no_sweep(aset, rows, collect_cap=None):
        if collect_cap is None:
            sweeps.append(1)
            return {}, 0, 0.0
        return real_pass(aset, rows, collect_cap=collect_cap)

    def small_sample(e, G, n_rows, b_s, src_s, *args):
        k = b_s.shape[1]
        real_seed(e, G, n_rows, b_s[:k], src_s[:k], *args)

    monkeypatch.setattr(mext, "_pass", no_sweep)
    monkeypatch.setattr(mext, "_seed", small_sample)
    logs, path = [], str(tmp_path / "a.pt")
    aset = mext.build_active_set(model_file, DATA, path, dtype="float64", batch_atoms=200, log=logs.append)
    monkeypatch.undo()
    assert sweeps == [1] and aset.meta["converged"]
    assert any(s.startswith("  check 1:") and "swaps" in s for s in logs)
    g = mext.compute_gamma(model_file, path, DATA, dtype="float64", log=lambda s: None)
    assert float(g["gamma"].max()) <= 1.01 + 1e-9


def test_select_skips_duplicates(tmp_path, model_file, active_set, train_frames):
    """Training frames are not candidates; of three copies of a new frame one is
    taken, with its bytes verbatim; the extended active set grades it lower."""
    new = [{**f, "positions": f["positions"] * s, "cell": f["cell"] * s}
           for f, s in zip(train_frames[:3], (0.8, 0.8, 0.85))]
    pool = str(tmp_path / "pool.xyz")
    write_xyz(pool, [train_frames[3], new[0], new[0], train_frames[4], new[0]])
    out, ext = str(tmp_path / "out.xyz"), str(tmp_path / "ext.pt")
    r = mext.select_structures(model_file, active_set, pool, output_xyz=out, output_active_set=ext, dtype="float64",
                               log=lambda s: None)
    assert len(r["index"]) == 1 and r["index"][0] in (1, 2, 4)
    assert r["grade"][0] <= 1.01 + 1e-9 and r["grade"][3] <= 1.01 + 1e-9
    assert r["grade_at_choice"][0] == pytest.approx(r["grade"][r["index"][0]])
    lines = open(pool).read().splitlines()
    n = train_frames[3]["natoms"]
    start = (n + 2) * int(r["index"][0])
    assert open(out).read().splitlines() == lines[start:start + new[0]["natoms"] + 2]
    r2 = mext.select_structures(model_file, ext, pool, dtype="float64", log=lambda s: None)
    assert float(r2["grade"][1]) < float(r["grade"][1])
    assert mext.select_structures(model_file, active_set, pool, max_frames=0, dtype="float64",
                                  log=lambda s: None)["index"].size == 0
    assert mext.select_structures(model_file, active_set, pool, grade_max=1.0, dtype="float64",
                                  log=lambda s: None)["index"].size == 0


def test_element_not_in_training(tmp_path, train_frames):
    """Atoms of an element the training set does not hold grade inf and are taken."""
    only = [{**f, "species": [s if s != "Cr" else "Ni" for s in f["species"]]} for f in train_frames[:4]]
    tr = str(tmp_path / "tr.xyz")
    write_xyz(tr, only)
    model = str(tmp_path / "m.pt")
    save_checkpoint(model, calibrated(train_frames[:4]))
    aset = str(tmp_path / "a.pt")
    mext.build_active_set(model, tr, aset, dtype="float64", log=lambda s: None)
    pool = str(tmp_path / "p.xyz")
    write_xyz(pool, train_frames[:1])
    r = mext.select_structures(model, aset, pool, dtype="float64", log=lambda s: None)
    assert np.isinf(r["grade"][0]) and list(r["index"]) == [0] and np.isinf(r["grade_at_choice"][0])


def test_active_set_belongs_to_its_model(tmp_path, active_set, train_frames):
    other = str(tmp_path / "other.pt")
    save_checkpoint(other, calibrated(train_frames, seed=5, mole_experts=2, neurons=[16, 12]))
    with pytest.raises(ValueError, match="different model"):
        mext.compute_gamma(other, active_set, DATA, log=lambda s: None)


def test_float32_grades_follow_float64(model_file, active_set):
    g64 = mext.compute_gamma(model_file, active_set, DATA, dtype="float64", log=lambda s: None)
    g32 = mext.compute_gamma(model_file, active_set, DATA, dtype="float32", log=lambda s: None)
    np.testing.assert_allclose(g32["gamma"], g64["gamma"], rtol=1e-2, atol=1e-2)


def test_cli(tmp_path, model_file):
    aset, grades, out = (str(tmp_path / n) for n in ("a.pt", "g.npz", "o.xyz"))
    rep, chosen = str(tmp_path / "a.json"), str(tmp_path / "c.npz")
    assert mext.main(["build", model_file, DATA, "--out", aset, "--out-report", rep]) == 0
    r = json.load(open(rep))
    assert r["converged"] and r["n_frames"] == 24 and r["train_gamma_max"] <= r["tol"]
    assert r["train_gamma_max"] == max(e["train_gamma_max"] for e in r["elements"].values())
    assert all(0 < e["rank"] <= min(r["features"], e["atoms"]) for e in r["elements"].values())
    assert sum(e["atoms"] for e in r["elements"].values()) == sum(f["natoms"] for f in read_xyz(DATA))
    assert mext.main(["grade", model_file, aset, DATA, "--out", grades]) == 0
    assert np.load(grades)["grade"].shape[0] == 24
    assert mext.main(["select", model_file, aset, DATA, "--out", out, "--max-frames", "2",
                      "--out-grades", chosen, "--grade-min", "0.5"]) == 0
    c = np.load(chosen)
    assert len(c["index"]) == len(c["grade_at_choice"]) == 2 and len(c["grade"]) == 24
    np.testing.assert_allclose(c["grade"], np.load(grades)["grade"])
