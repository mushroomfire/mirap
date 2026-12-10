# Copyright 2025 Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""``mirap predict`` (the .npz predictions and their errors),
``mirap plot`` (parity plots) and ``predict = true`` in training."""

import json
import os

import numpy as np
import pytest
import torch

from mirap import predict as mpredict
from mirap.common.data import read_xyz
from mirap.model import MIRAPConfig, MIRAPModel
from mirap.train import save_checkpoint

F64 = torch.float64
DATA = os.path.join(os.path.dirname(__file__), "data", "CrCoNi_train.xyz")
TYPES = ["Cr", "Co", "Ni"]
CFG = dict(type_names=TYPES, cutoff_radial=5.0, cutoff_angular=4.0, widths=[8, 4, 3],
           n_basis=6, neurons=[16], type_embedding_dim=4)


def write_frames(path, n, drop_virial=None):
    """The first n frames of the test data; frame ``drop_virial`` without its virial."""
    lines = open(DATA).read().splitlines()
    out, i, k = [], 0, 0
    while k < n:
        m = int(lines[i])
        head = lines[i + 1]
        if k == drop_virial:
            a = head.index('virial="')
            head = head[:a] + head[head.index('"', a + 8) + 1:]
        out += [lines[i], head] + lines[i + 2:i + 2 + m]
        i += m + 2
        k += 1
    open(path, "w").write("\n".join(out) + "\n")


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    """A random model's predictions on 5 frames, the third without a virial."""
    d = tmp_path_factory.mktemp("pred")
    write_frames(d / "f.xyz", 5, drop_virial=2)
    torch.manual_seed(0)
    model = MIRAPModel(MIRAPConfig(**CFG), dtype=F64)
    model.e_ref.data[:] = -5.0
    save_checkpoint(str(d / "m.pt"), model, {})
    errors = mpredict.predict(str(d / "m.pt"), str(d / "f.xyz"), str(d / "o"), "test",
                              dtype="float64", batch_atoms=250, device="cpu",
                              log=lambda *_: None)
    return d, errors


def test_file(run):
    d, errors = run
    frames = read_xyz(str(d / "f.xyz"))
    nat = [len(f["species"]) for f in frames]
    z = np.load(d / "o" / "test.npz")
    E, F, S = z["energy"], z["force"], z["stress"]
    assert E.shape == (5, 2) and F.shape == (sum(nat), 6) and S.shape == (5, 12)
    assert E.dtype == F.dtype == S.dtype == np.float32 and list(z["natoms"]) == nat
    # reference first: the labels of the file
    assert np.allclose(E[:, 0], [f["energy"] / n for f, n in zip(frames, nat)])
    assert np.allclose(F[:, :3], np.concatenate([f["forces"] for f in frames]), atol=1e-6)
    # stress: positive under tension, -virial / V, Voigt xx yy zz yz xz xy, GPa
    w = frames[0]["virial"].reshape(3, 3)
    s = -w / abs(np.linalg.det(frames[0]["cell"])) * 160.21766208
    assert np.allclose(S[0, :6], [s[0, 0], s[1, 1], s[2, 2], s[1, 2], s[0, 2], s[0, 1]], rtol=1e-5)
    assert np.isnan(S[2, :6]).all() and not np.isnan(S[2, 6:]).any() and not np.isnan(S[[0, 1, 3, 4]]).any()
    meta = json.loads(str(z["meta"]))
    assert meta["errors"]["stress"]["n"] == 4 and meta["stress_components"] == "xx yy zz yz xz xy"
    dE = (E[:, 1].astype(np.float64) - E[:, 0]) * 1e3
    assert errors["energy"]["rmse"] == pytest.approx(np.sqrt(np.mean(dE ** 2)), rel=1e-5)


def test_errors_are_the_trainers(run):
    """The MAE and RMSE of E, F and S equal those of mirap.train.evaluate on
    the same frames (stress: the 9 components, GPa; the file is float32)."""
    from mirap.train import EFV, build_store, evaluate, load_model
    d, errors = run
    model = load_model(str(d / "m.pt"), dtype=torch.float64)
    store = build_store(read_xyz(str(d / "f.xyz")), model.cfg, torch.device("cpu"), torch.float64)
    ev = evaluate(EFV(model), store, batch_size=2)
    for key, q in (("energy", "E"), ("force", "F"), ("stress", "S")):
        for k in ("mae", "rmse"):
            assert errors[key][k] == pytest.approx(ev[f"{q}_{k}"], rel=1e-5), (key, k)


def test_ranks_merge_in_order(run, monkeypatch, tmp_path):
    """Several ranks: each predicts every world-th batch; rank 0 gets the
    batches back in their order (the ranks simulated one after the other)."""
    from mirap.train import EFV, build_store, load_model
    d, _ = run
    model = load_model(str(d / "m.pt"), dtype=torch.float64)
    store = build_store(read_xyz(str(d / "f.xyz")), model.cfg, torch.device("cpu"), torch.float64)
    lists = [[0], [1, 2], [3], [4]]
    one = mpredict.predict_lists(EFV(model), store, lists)

    class Comm:
        def __init__(self, rank, world):
            self.rank, self.world, self.main = rank, world, rank == 0

        def barrier(self):
            pass
    efv = EFV(model)
    for r in (2, 1):                         # the other ranks write their parts first
        assert mpredict.predict_lists(efv, store, lists, Comm(r, 3), str(tmp_path)) is None
    merged = mpredict.predict_lists(efv, store, lists, Comm(0, 3), str(tmp_path))
    for k in mpredict.KEYS:
        assert np.array_equal(merged[k], one[k], equal_nan=k != "natoms"), k
    assert not list(tmp_path.glob(".predict_part*"))


def test_parity_plot(run):
    pytest.importorskip("matplotlib")
    from mirap import plot as mplot
    d, _ = run
    assert mplot.main([str(d / "o" / "test.npz"), str(d / "o" / "test.npz"), "--out", str(d / "p.png")]) == 0
    assert os.path.getsize(d / "p.png") > 10_000


def test_training_writes_predictions(tmp_path):
    """predict = true: predict/train.npz and valid.npz (a valid_ratio split)
    and test.npz, every frame of each set, the final model's errors."""
    from mirap.train import TrainConfig, train
    write_frames(tmp_path / "all.xyz", 12)
    write_frames(tmp_path / "test.xyz", 3)
    tc = TrainConfig(train_xyz=str(tmp_path / "all.xyz"), valid_ratio=0.25, valid_strategy="random",
                     test_xyz=str(tmp_path / "test.xyz"), epochs=1, batch_size=4, device="cpu",
                     out_dir=str(tmp_path / "run"), predict=True, checkpoint_every=0)
    train(MIRAPConfig(**CFG), tc)
    from runlog import final_errors
    fin = final_errors(tmp_path / "run")                   # the final errors of train.log (2 decimals)
    n = {}
    for name in ("train", "valid", "test"):
        z = np.load(tmp_path / "run" / "predict" / f"{name}.npz")
        n[name] = len(z["natoms"])
        meta = json.loads(str(z["meta"]))
        assert meta["set"] == name
        key = {"train": None, "valid": "valid", "test": "test"}[name]
        if key:
            assert meta["errors"]["energy"]["mae"] == pytest.approx(fin[key]["E_mae"], abs=0.006)
    assert n["train"] + n["valid"] == 12 and n["test"] == 3


@pytest.mark.parametrize("test_set", [True, False])
def test_array_training_with_an_xyz_test_set(tmp_path, test_set):
    """Array data for training (a valid_ratio split of the arrays) and an xyz
    file as the test set: the test errors of train.log and of
    predict/test.npz are those of ``mirap predict`` on the file with the final
    model. Without a test set there is no predict/test.npz."""
    from mirap.arraydata import ArrayWriter
    from mirap.train import TrainConfig, train
    from runlog import final_errors
    write_frames(tmp_path / "test.xyz", 4)
    w = ArrayWriter(str(tmp_path / "tr"), TYPES)
    for f in read_xyz(DATA)[4:16]:
        w.add(f["positions"], f["species"], f["cell"], f["energy"], f["forces"], virial=f["virial"])
    w.close()
    tc = TrainConfig(train_arrays=str(tmp_path / "tr"), valid_ratio=0.25,
                     test_xyz=str(tmp_path / "test.xyz") if test_set else None, epochs=1, batch_size=4,
                     device="cpu", out_dir=str(tmp_path / "run"), predict=True, checkpoint_every=0)
    train(MIRAPConfig(**CFG), tc, log=lambda *_: None)
    fin = final_errors(tmp_path / "run")
    names = ["test.npz"] if test_set else []
    assert sorted(os.listdir(tmp_path / "run" / "predict")) == names + ["train.npz", "valid.npz"]
    assert ("test" in fin) == test_set
    if not test_set:
        return
    z = np.load(tmp_path / "run" / "predict" / "test.npz")
    assert len(z["natoms"]) == 4
    ref = mpredict.predict(str(tmp_path / "run" / "mirap_final.pt"), str(tmp_path / "test.xyz"),
                           str(tmp_path / "ref"), "test", dtype="float64", device="cpu", log=lambda *_: None)
    got = json.loads(str(z["meta"]))["errors"]
    for key, q in (("energy", "E"), ("force", "F")):
        assert got[key]["mae"] == pytest.approx(ref[key]["mae"], rel=1e-4)
        assert fin["test"][f"{q}_mae"] == pytest.approx(ref[key]["mae"], rel=1e-4, abs=0.006)   # train.log: 5 digits
