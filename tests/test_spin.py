# Copyright 2025 Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Models with magnetic moments as an input (mirap/spin.py): symmetries,
magnetic forces, the data columns, training and fine-tuning."""

import json

import numpy as np
import pytest
import torch

from mirap.arraydata import ArrayStore, write_xyz_frames
from mirap.common import ops
from mirap.common.data import read_xyz
from mirap.export import energy_from_file, export_mirap, read_mirap, select_elements
from mirap.model import MIRAPConfig, MIRAPModel, geometry_args
from mirap.predict import predict
from mirap.train import (EFV, TrainConfig, build_store, checkpoint, evaluate, load_model, load_without_spin,
                         train, trained_spin_range)
from runlog import final_errors

F64 = torch.float64
TYPES = ["Fe", "Ni"]
BASE = dict(type_names=TYPES, cutoff_radial=4.5, cutoff_angular=4.0, widths=[8, 4, 3], n_basis=6,
            neurons=[16], type_embedding_dim=4)
VARIANTS = {
    "default": dict(spin={}),
    "scalars": dict(spin=dict(widths=[3], quadrupole=0)),
    "cutoff": dict(spin=dict(cutoff=3.2)),
    "experts_mp": dict(spin=dict(widths=[4, 2]), mole_experts=2,
                       mp=dict(channels=4, l_max=1, widths=[4, 2], probe_ranks=[2])),
}


def rotation(seed):
    q, _ = np.linalg.qr(np.random.default_rng(seed).normal(size=(3, 3)))
    return q * np.sign(np.linalg.det(q))


def frame(seed, n=6, labels=True):
    """Atoms at random places of a periodic cell with the energy, the forces
    and the magnetic forces of a Heisenberg and Landau model,
    E = sum_(i<j) f(r) (1 - J m_i.m_j) + sum_i (-a m_i^2 + b m_i^4)."""
    rng = np.random.default_rng(seed)
    a = 4.6
    grid = np.stack(np.meshgrid([0, 1], [0, 1], [0, 1], indexing="ij"), -1).reshape(-1, 3)[:n]
    pos = grid * a / 2 + rng.normal(scale=0.15, size=(n, 3)) + 0.3
    cell = a * np.eye(3) + rng.normal(scale=0.05, size=(3, 3))
    m = rng.normal(size=(n, 3))
    m *= rng.uniform(1.0, 2.6, size=(n, 1)) / np.linalg.norm(m, axis=1, keepdims=True)
    fr = {"natoms": n, "species": [TYPES[i % 2] for i in range(n)], "positions": pos, "cell": cell,
          "magmoms": m}
    if not labels:
        return fr
    x, s, h = (torch.tensor(v, requires_grad=True) for v in (pos, m, np.zeros((3, 3))))
    strain = torch.eye(3, dtype=F64) + h
    shifts = torch.tensor(np.stack(np.meshgrid(*[[-1, 0, 1]] * 3, indexing="ij"), -1).reshape(-1, 3) @ cell)
    d = (x[None, :, None] + shifts - x[:, None, None]) @ strain
    r2 = (d * d).sum(-1)
    pair = (r2 < 16.0) & (r2 > 1e-9)
    f = torch.where(pair, 0.5 * (1.0 - r2 / 16.0).clamp(min=0.0) ** 3, 0.0).sum(-1)
    m2 = (s * s).sum(-1)
    e = 0.5 * (f * (1.0 - 0.15 * s @ s.T)).sum() + (-0.2 * m2 + 0.02 * m2 * m2).sum()
    gx, gm, gh = torch.autograd.grad(e, [x, s, h])
    fr.update(energy=float(e.detach()), forces=-gx.numpy(), mforces=-gm.numpy(),
              virial=-gh.numpy().reshape(9))
    return fr


def write_xyz(path, frames):
    with open(path, "w") as out:
        for f in frames:
            cols = [c for c in ("forces", "magmoms", "mforces") if c in f]
            tags = "".join(f' {k}="{" ".join(repr(float(x)) for x in np.ravel(f[v]))}"'
                           for k, v in (("Lattice", "cell"), ("virial", "virial")) if v in f)
            out.write(f"{f['natoms']}\n{tags.strip()} energy={f['energy']!r} Properties=species:S:1:pos:R:3"
                      + "".join(f":{c}:R:3" for c in cols) + "\n")
            for i, sp in enumerate(f["species"]):
                row = np.concatenate([f["positions"][i]] + [f[c][i] for c in cols])
                out.write(sp + " " + " ".join(repr(float(x)) for x in row) + "\n")


def setup(frames, seed=0, **kw):
    torch.manual_seed(seed)
    cfg = MIRAPConfig.from_dict({**BASE, **kw})
    model = MIRAPModel(cfg, dtype=F64)
    with torch.no_grad():                       # the output layers start at zero
        model.w_out.normal_(0.0, 0.3)
        model.lin_w.normal_(0.0, 0.03)
        for name, p in model.named_parameters():
            if name.startswith(("gamma_", "beta_")):
                p.normal_(0.0, 0.2)
    store = build_store(frames, cfg, torch.device("cpu"), F64)
    model.calibrate([store.collate(list(range(store.n)))])
    return model, store


def efv_of(model, fr):
    store = build_store([fr], model.cfg, torch.device("cpu"), F64)
    return [x.detach().numpy() for x in EFV(model)(store.collate([0]), create_graph=False)]


@pytest.mark.parametrize("variant", list(VARIANTS))
def test_the_energy_keeps_its_value_under_rotations_of_the_atoms_and_of_the_moments(variant):
    model, _ = setup([frame(s) for s in range(4)], **VARIANTS[variant])
    fr = frame(9)
    e, f, v, g = efv_of(model, fr)
    assert np.abs(g).max() > 1e-3 and np.abs(f).max() > 1e-3
    R, S = rotation(1), rotation(2)
    e1, f1, _, g1 = efv_of(model, {**fr, "positions": fr["positions"] @ R, "cell": fr["cell"] @ R})
    np.testing.assert_allclose(e1, e, atol=1e-10)         # the atoms alone
    np.testing.assert_allclose(f1, f @ R, atol=1e-9)
    np.testing.assert_allclose(g1, g, atol=1e-9)
    e2, f2, v2, g2 = efv_of(model, {**fr, "magmoms": -fr["magmoms"] @ S})
    np.testing.assert_allclose(e2, e, atol=1e-10)         # the moments alone, and reversed
    np.testing.assert_allclose(f2, f, atol=1e-9)
    np.testing.assert_allclose(v2, v, atol=1e-9)
    np.testing.assert_allclose(g2, -g @ S, atol=1e-9)
    # no net torque on the moments
    np.testing.assert_allclose(np.cross(fr["magmoms"], g).sum(0), 0.0, atol=1e-9)


@pytest.mark.parametrize("variant", list(VARIANTS))
def test_the_magnetic_forces_and_the_forces_are_derivatives_of_the_energy(variant):
    model, _ = setup([frame(s) for s in range(4)], **VARIANTS[variant])
    fr = frame(7)
    _, f, _, g = efv_of(model, fr)
    h = 1e-5
    for key, ref in (("magmoms", g), ("positions", f)):
        for i, a in ((0, 0), (3, 2), (5, 1)):
            e = []
            for s in (h, -h):
                x = fr[key].copy()
                x[i, a] += s
                e.append(efv_of(model, {**fr, key: x})[0].sum())
            assert ref[i, a] == pytest.approx(-(e[0] - e[1]) / (2 * h), abs=1e-7)


def test_the_traced_force_graph_gives_the_magnetic_forces():
    model, store = setup([frame(s) for s in range(4)], spin={}, mole_experts=2)
    batch = store.collate([0, 2, 3])
    for a, b in zip(EFV(model)(batch, create_graph=True), EFV(model, "fx")(batch, create_graph=True)):
        np.testing.assert_allclose(a.detach().numpy(), b.detach().numpy(), atol=1e-11)


MP = dict(channels=4, l_max=1, widths=[4, 2], probe_ranks=[2])


@pytest.mark.parametrize("mp", [None, MP, dict(MP, layers=[{}, {}])], ids=["local", "mp", "mp2"])
def test_a_model_without_spin_becomes_the_start_of_one_with_spin(mp):
    frames = [frame(s) for s in range(4)]
    plain, _ = setup(frames, mole_experts=2, mp=mp)
    model, store = setup(frames, seed=5, mole_experts=2, mp=mp, spin={})
    load_without_spin(model, plain.state_dict(), [store.collate([0, 1, 2, 3])])
    fr = frame(11)
    ref, out = efv_of(plain, fr), efv_of(model, fr)
    for a, b in zip(ref, out):
        np.testing.assert_allclose(a, b, atol=1e-11)
    np.testing.assert_array_equal(out[3], 0.0)


def test_the_moment_columns_are_read(tmp_path):
    fr = frame(0)
    write_xyz(tmp_path / "a.xyz", [fr])
    got = read_xyz(str(tmp_path / "a.xyz"))[0]
    np.testing.assert_array_equal(got["magmoms"], fr["magmoms"])
    np.testing.assert_array_equal(got["mforces"], fr["mforces"])
    text = (tmp_path / "a.xyz").read_text().replace("magmoms:", "spin:").replace("mforces:", "force_mag:")
    (tmp_path / "b.xyz").write_text(text)                     # no other names
    assert not {"magmoms", "mforces"} & set(read_xyz(str(tmp_path / "b.xyz"))[0])
    (tmp_path / "c.xyz").write_text('1\nLattice="3 0 0 0 3 0 0 0 3" energy=1 '
                                    "Properties=species:S:1:magmoms:R:1:pos:R:3\nFe 2.2 0 0 0\n")
    np.testing.assert_array_equal(read_xyz(str(tmp_path / "c.xyz"))[0]["magmoms"], [[0, 0, 2.2]])


def test_arrays_hold_the_moments_and_mask_missing_magnetic_forces(tmp_path):
    frames = [frame(s) for s in range(3)]
    del frames[1]["mforces"]
    write_xyz_frames(frames, str(tmp_path / "a"), TYPES)
    cfg = MIRAPConfig.from_dict({**BASE, "spin": {}})
    a = ArrayStore(str(tmp_path / "a"), "cpu", F64, cfg).collate([0, 1, 2])
    b = build_store(frames, cfg, torch.device("cpu"), F64).collate([0, 1, 2])
    for k in ("magmoms", "mforces", "mforce_mask"):
        np.testing.assert_allclose(a[k].double().numpy(), b[k].double().numpy(), atol=1e-6)
    assert a["mforce_mask"].tolist() == [True] * 6 + [False] * 6 + [True] * 6
    # frames without moments: no moments in the arrays, and a model with spin says so
    del frames[2]["magmoms"]
    write_xyz_frames(frames, str(tmp_path / "b"), TYPES)
    assert "magmoms" not in ArrayStore(str(tmp_path / "b"), "cpu", F64, MIRAPConfig.from_dict(BASE)).a
    with pytest.raises(ValueError, match="magnetic moments of every frame"):
        ArrayStore(str(tmp_path / "b"), "cpu", F64, cfg)
    with pytest.raises(ValueError, match="magnetic moments of every frame"):
        EFV(MIRAPModel(cfg, dtype=F64))(build_store(frames, cfg, torch.device("cpu"), F64).collate([0]), False)


def test_training_learns_the_magnetic_energy(tmp_path):
    """The moments as an input lower the energy error of a magnetic model
    energy far below what the geometry alone allows; fine-tuning from the
    model without spin starts at its errors."""
    write_xyz(tmp_path / "tr.xyz", [frame(s) for s in range(60)])
    write_xyz(tmp_path / "va.xyz", [frame(s) for s in range(100, 112)])
    kw = dict(train_xyz=str(tmp_path / "tr.xyz"), valid_xyz=str(tmp_path / "va.xyz"), epochs=25, batch_size=4,
              lr=6e-3, lr_min=1e-4, device="cpu", dtype="float64", md_envelope=False)
    runs = {"plain": (BASE, {}), "spin": ({**BASE, "spin": True}, {"accumulate": 2}),
            "tuned": ({**BASE, "spin": {}}, {"init_from": str(tmp_path / "plain" / "mirap_final.pt"),
                                             "init_energy_ref": "keep", "epochs": 1})}
    err, logs = {}, {}
    for name, (model, extra) in runs.items():
        logs[name] = []
        train(MIRAPConfig.from_dict(model), TrainConfig(out_dir=str(tmp_path / name), **{**kw, **extra}),
              log=lambda s, n=name: logs[n].append(str(s)))
        err[name] = final_errors(tmp_path / name)["valid"]
    assert err["spin"]["E_mae"] < 0.5 * err["plain"]["E_mae"]
    row = (tmp_path / "spin" / "loss.out").read_text().splitlines()
    assert row[1].split()[1:] == ["epoch", "lr", "loss", "train_E", "train_F", "train_S", "train_M", "valid_E",
                                  "valid_F", "valid_S", "valid_M", "time_s"]
    first, last = (float(r.split()[10]) for r in (row[2], row[-1]))
    assert last < 0.5 * first                                    # the magnetic forces
    plain, spin = (json.loads((tmp_path / n / "result.json").read_text(encoding="utf-8")) for n in ("plain", "spin"))
    assert "M" not in plain["units"] and spin["units"]["M"] == "meV/μB" and spin["errors"]["valid"]["M_mae"] > 0
    assert all(r["lammps_error"] is None and "mirap.txt" in r["files"] for r in (plain, spin))
    start = next(s for s in logs["tuned"] if s.startswith("start"))
    assert f"E {err['plain']['E_mae']:.2f} meV/atom" in start
    assert any(s.startswith("mdapy   mirap.txt") for s in logs["spin"])
    assert (tmp_path / "spin" / "mirap.txt").read_text().startswith("mirap 5\n")

    # the largest moments of the training data stay with the model
    seen = [0.0, 0.0]
    for f in read_xyz(str(tmp_path / "tr.xyz")):
        for sp, m in zip(f["species"], np.linalg.norm(f["magmoms"], axis=1)):
            seen[TYPES.index(sp)] = max(seen[TYPES.index(sp)], m)
    for name in ("spin", "tuned"):
        np.testing.assert_allclose(load_model(tmp_path / name / "mirap_final.pt").spin.range, seen, rtol=1e-6)

    # the final model: its prediction file and the ASE calculator give the same magnetic forces
    path = str(tmp_path / "spin" / "mirap_final.pt")
    e = predict(path, str(tmp_path / "va.xyz"), str(tmp_path), dtype="float64", device="cpu", log=lambda *_: None)
    model = load_model(path, dtype=F64)
    store = build_store(read_xyz(str(tmp_path / "va.xyz")), model.cfg, torch.device("cpu"), F64)
    assert evaluate(EFV(model), store, 4)["M_mae"] == pytest.approx(e["mforce"]["mae"], rel=1e-5)
    ase = pytest.importorskip("ase")
    from mirap.calculator import MIRAPCalculator, MIRAPMDCalculator
    fr = frame(101)
    at = ase.Atoms(fr["species"], positions=fr["positions"], cell=fr["cell"], pbc=True)
    at.set_initial_magnetic_moments(fr["magmoms"])
    at.calc = MIRAPCalculator(path)
    at.get_forces()
    ref = np.load(tmp_path / "test.npz")["mforce"][6:12, 3:]
    np.testing.assert_allclose(at.calc.results["mforces"], ref, atol=1e-5)
    with pytest.raises(NotImplementedError, match="magnetic moments"):
        MIRAPMDCalculator(path)


def test_the_moments_beyond_the_spin_cutoff_do_not_count():
    """Two atoms at 3.5 Å: their moments do not see each other with a spin cutoff of 3.2 Å, the atoms do."""
    fr = {"natoms": 2, "species": ["Fe", "Ni"], "positions": np.array([[0.0, 0, 0], [3.5, 0, 0]]),
          "cell": 12.0 * np.eye(3), "magmoms": np.array([[0.0, 0, 2.0], [0.0, 0, 1.5]])}
    turned = {**fr, "magmoms": np.array([[0.0, 0, 2.0], [1.5, 0, 0]])}
    moved = {**fr, "positions": np.array([[0.0, 0, 0], [3.4, 0, 0]])}
    for cut, seen in ((3.2, False), (None, True)):
        torch.manual_seed(1)
        model = MIRAPModel(MIRAPConfig(**BASE, spin=dict(cutoff=cut)), dtype=F64)
        with torch.no_grad():
            model.w_out.normal_(0, 1)
        e = [float(EFV(model)(build_store([f], model.cfg, torch.device("cpu"), F64).collate([0]), create_graph=False)[0].detach().sum())
             for f in (fr, turned, moved)]
        assert (abs(e[1] - e[0]) > 1e-8) == seen and abs(e[2] - e[0]) > 1e-8


def test_the_spin_section_is_checked():
    for spin, match in (({"width": [2]}, "unknown spin keys"), ({"widths": [2, 2, 2, 2, 2]}, "degrees up to 4"),
                        ({"widths": [4, 2, 3]}, "W_l <= W_1"), ({"quadrupole": -1}, "numbers of channels")):
        with pytest.raises(ValueError, match=match):
            MIRAPModel(MIRAPConfig.from_dict({**BASE, "spin": spin}))
    model = MIRAPModel(MIRAPConfig.from_dict({**BASE, "spin": True}))
    assert model.cfg.spin == {"widths": [8, 4, 3], "quadrupole": 2, "geometry": 4, "cutoff": None}
    assert model.dim == model.dim_geometry + model.spin.dim()


def test_the_trained_range_of_the_moments_covers_the_data_of_the_loaded_model(tmp_path):
    frames = [frame(s) for s in range(3)]
    for f in frames:
        f["magmoms"] = np.where(np.array(f["species"])[:, None] == "Ni", 0.0, f["magmoms"])
    model, _ = setup(frames, spin={})
    write_xyz_frames(frames, str(tmp_path / "a"), TYPES)
    store = ArrayStore(str(tmp_path / "a"), "cpu", F64, model.cfg)
    fe = max(np.linalg.norm(f["magmoms"], axis=1).max() for f in frames)
    np.testing.assert_allclose(store.spin_range(chunk=2), [fe, 0.0], rtol=1e-6)
    ck = checkpoint(model)
    assert trained_spin_range(store, None, None) == store.spin_range()
    assert trained_spin_range(store, None, ck) is None                       # not known
    assert trained_spin_range(store, None, {**ck, "spin_range": [0.5, 1.5]}) == [store.spin_range()[0], 1.5]
    assert trained_spin_range(store, {"spin_range": [9.0, 9.0]}, None) == [9.0, 9.0]
    assert trained_spin_range(store, None, checkpoint(setup(frames)[0])) == store.spin_range()

EXPORTS = {**VARIANTS,
           "no_quadrupole": dict(spin=dict(widths=[3, 2, 2], quadrupole=0, geometry=0)),
           "cutoffs_per_type": dict(spin=dict(cutoff=3.7), cutoff_radial_per_type=[4.5, 4.1],
                                    cutoff_angular_per_type=[4.0, 3.4]),
           "takeover": dict(spin={}, zbl=2.2, zbl_typewise_factor=0.7, zbl_takeover=[0.8, 1.0])}


@pytest.mark.parametrize("variant", list(EXPORTS))
def test_the_text_file_gives_the_energies_and_both_kinds_of_forces(variant, tmp_path):
    model, store = setup([frame(s) for s in range(3)], **EXPORTS[variant])
    batch = store.collate([0])
    _, f_ref, _, g_ref = EFV(model)(batch, create_graph=False)
    geom = geometry_args(batch)
    export_mirap(model, str(tmp_path / "m.txt"))
    export_mirap(model, str(tmp_path / "swapped.txt"), elements=TYPES[::-1])
    assert (tmp_path / "m.txt").read_text().startswith("mirap 5\n")
    full = read_mirap(str(tmp_path / "m.txt"))
    for m, types in ((full, geom[6]), (read_mirap(str(tmp_path / "swapped.txt")), 1 - geom[6]),
                     (select_elements(full, TYPES[::-1]), 1 - geom[6])):
        rr, ra, mom = (x.detach().clone().requires_grad_(True) for x in (geom[0], geom[1], batch["magmoms"]))
        ei = energy_from_file(m, rr, ra, *geom[2:6], types, spins=mom)
        gr, ga, gm = torch.autograd.grad(ei.sum(), [rr, ra, mom])
        f, _ = ops.accumulate_forces_virial(ei.shape[0], geom[2], geom[3], rr, gr, geom[4], geom[5], ra, ga,
                                            F64, rr.device)
        torch.testing.assert_close(ei.sum(), EFV(model)(batch, create_graph=False)[0].sum().detach(),
                                   atol=1e-11, rtol=1e-12)
        torch.testing.assert_close(f, f_ref.detach(), atol=1e-11, rtol=1e-11)
        torch.testing.assert_close(-gm, g_ref.detach(), atol=1e-11, rtol=1e-11)
    with pytest.raises(ValueError, match="magnetic moments"):
        energy_from_file(full, *geom)


def test_the_text_file_keeps_the_trained_range_and_is_checked(tmp_path):
    model, _ = setup([frame(0)], spin={})
    path = tmp_path / "m.txt"
    export_mirap(model, str(path))
    assert "spin_range" not in path.read_text() and read_mirap(str(path))["spin"]["range"] is None
    model.spin.range = [2.5, 0.0]
    export_mirap(model, str(path))
    text = path.read_text()
    m = read_mirap(str(path))
    assert m["spin"]["range"].tolist() == [2.5, 0.0]
    assert select_elements(m, ["Ni"])["spin"]["range"].tolist() == [0.0]
    np.testing.assert_array_equal(m["q_mean"], model.q_mean.numpy())           # 17 digits: exact
    dim = m["spin"]["F"]
    assert dim == model.spin.dim()
    for old, new, what in [("spin 3 8 4 3", "spin 3 8 3 4", "W_l <= W_1"), ("spin_cutoff 4.5", "spin_cutoff 0.0", "cutoff"),
                           ("spin_quadrupole 2", "spin_quadrupole -1", "negative"),
                           (f"spin {dim}", f"spin {dim + 1}", "one 'spin F'"),
                           ("spin_range 2", "spin_range -2", "spin_range"), ("spin 3 8 4 3", "spin 4 8 4 3 1", "degrees")]:
        assert text.count(old) == 1
        path.write_text(text.replace(old, new))
        with pytest.raises(ValueError, match=what):
            read_mirap(str(path))
