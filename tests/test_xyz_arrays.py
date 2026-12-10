# Copyright 2025 Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""xyz files on the array path: the per-frame ``weight=`` and missing labels
survive the conversion, batches and predictions equal the host frame store's
(``build_store``), and training splits, converts and reuses the files."""

import os

import numpy as np
import pytest
import torch

from mirap.arraydata import ArrayStore, write_xyz_frames
from mirap.common.data import read_xyz, stratified_split_indices
from mirap.common.datapath import iter_collated
from mirap.model import MIRAPConfig, MIRAPModel
from mirap.train import EFV, TrainConfig, build_store, train
from runlog import final_errors

F64 = torch.float64
DATA = os.path.join(os.path.dirname(__file__), "data", "CrCoNi_train.xyz")
TYPES = ["Cr", "Co", "Ni"]
CFG = dict(type_names=TYPES, cutoff_radial=5.0, cutoff_angular=4.0, widths=[8, 4, 3],
                n_basis=6, neurons=[16], type_embedding_dim=4)
# frame -> what the rewritten file changes: a weight, a missing label
MODS = {1: {"weight": 2.5}, 2: {"no_virial": True}, 3: {"no_energy": True},
        4: {"no_forces": True}, 5: {"weight": 0.5, "no_virial": True}}


def _fmt(x):
    return " ".join(f"{v:.10f}" for v in np.asarray(x, dtype=np.float64).reshape(-1))


def _write_xyz(frames, path):
    with open(path, "w") as f:
        for i, fr in enumerate(frames):
            m = MODS.get(i, {})
            props = "species:S:1:pos:R:3" + ("" if m.get("no_forces") else ":force:R:3")
            tags = [f'Lattice="{_fmt(fr["cell"])}"', f"Properties={props}"]
            if not m.get("no_energy"):
                tags.append(f"energy={fr['energy']:.10f}")
            if not m.get("no_virial"):
                tags.append(f'virial="{_fmt(fr["virial"])}"')
            if "weight" in m:
                tags.append(f"weight={m['weight']}")
            f.write(f"{len(fr['species'])}\n{' '.join(tags)}\n")
            for k, (s, p) in enumerate(zip(fr["species"], fr["positions"])):
                line = f"{s} {_fmt(p)}"
                if not m.get("no_forces"):
                    line += f" {_fmt(fr['forces'][k])}"
                f.write(line + "\n")


@pytest.fixture(scope="module")
def xyz(tmp_path_factory):
    d = tmp_path_factory.mktemp("xyzarr")
    frames = read_xyz(DATA)
    _write_xyz(frames[:20], d / "train.xyz")
    _write_xyz(frames[20:], d / "test.xyz")
    return d


def test_batches_and_predictions_equal_the_frame_store(xyz):
    """Weights, label masks, labels and the model's E / F / V: the array
    directory against the host frame store (the arrays hold float32 positions)."""
    frames = read_xyz(str(xyz / "train.xyz"))
    assert frames[1]["weight"] == 2.5 and "virial" not in frames[2]
    assert "energy" not in frames[3] and "forces" not in frames[4]
    cfg = MIRAPConfig(**CFG)
    write_xyz_frames(frames, str(xyz / "arr"), TYPES)
    stream = build_store(frames, cfg, torch.device("cpu"), F64)
    arrays = ArrayStore(str(xyz / "arr"), "cpu", F64, cfg)
    idx = list(range(len(frames)))
    a = arrays.collate(np.array(idx))
    s = next(iter_collated(stream, [idx]))
    for k in ("weight", "energy_mask", "virial_mask", "force_mask"):
        assert torch.equal(a[k], s[k]), k
    assert a["weight"][1] == 2.5 and a["weight"][5] == 0.5
    assert not a["virial_mask"][2] and not a["energy_mask"][3] and not a["force_mask"][
        int(sum(len(f["species"]) for f in frames[:4]))]
    em, vm, fm = a["energy_mask"], a["virial_mask"], a["force_mask"]
    assert torch.allclose(a["energy"][em], s["energy"][em], rtol=0, atol=1e-8)
    assert torch.allclose(a["virial"][vm], s["virial"][vm], rtol=0, atol=1e-3)
    assert torch.allclose(a["forces"][fm], s["forces"][fm], rtol=0, atol=1e-5)
    model = MIRAPModel(cfg, dtype=F64)
    efv = EFV(model, "eager")
    ea, fa, va = efv(a, create_graph=False)
    es, fs, vs = efv(s, create_graph=False)
    per = torch.zeros(len(idx), dtype=F64)
    da = per.index_add(0, a["struct_idx"], ea.detach()) - per.index_add(0, s["struct_idx"], es.detach())
    assert float(da.abs().max() / a["natoms"].max()) < 1e-5
    assert float((fa - fs).abs().max()) < 1e-4


def test_training_on_xyz_files(xyz, tmp_path):
    """Two epochs with a stratified validation split and a test file: the
    files are converted to array directories holding the frames of the
    stratified split, every error is reported, and a second run reuses the
    directories."""
    base = dict(epochs=2, batch_size=4, lr=2e-3, lr_min=2e-5, device="cpu",
                     dtype="float64", valid_ratio=0.25, train_xyz=str(xyz / "train.xyz"),
                     test_xyz=str(xyz / "test.xyz"))
    tc = TrainConfig(out_dir=str(tmp_path), **base)
    train(MIRAPConfig(**CFG), tc, log=lambda *_: None)
    last = final_errors(tmp_path)
    for split in ("valid", "test"):
        for k in ("E_mae", "F_mae"):
            assert np.isfinite(last[split][k]) and last[split][k] > 0, (split, k)
    with open(tmp_path / "loss.out") as fh:                 # the train errors of the last epoch
        row = [r.split() for r in fh if not r.startswith("#")][-1]
    assert all(np.isfinite(float(x)) and float(x) > 0 for x in row[3:5]), row
    assert sorted(os.listdir(tmp_path / "arrays")) == ["test", "train", "valid"]
    frames = read_xyz(str(xyz / "train.xyz"))
    tr, va, _ = stratified_split_indices([(f["natoms"], f["species"]) for f in frames],
                                         0.25, tc.seed)
    cfg = MIRAPConfig(**CFG)
    for name, idx in (("train", tr), ("valid", va)):
        st = ArrayStore(str(tmp_path / "arrays" / name), "cpu", F64, cfg)
        b = st.collate(np.arange(st.n))
        nat = [frames[i]["natoms"] for i in idx]
        assert st.n == len(idx) and b["natoms"].tolist() == nat, name
        em = b["energy_mask"]
        want = torch.tensor([frames[i].get("energy", 0.0) for i in idx], dtype=F64)
        assert torch.allclose(b["energy"][em], want[em], rtol=0, atol=1e-8), name
    logs = []
    tc = TrainConfig(out_dir=str(tmp_path), **{**base, "epochs": 1})
    train(MIRAPConfig(**CFG), tc, log=logs.append)
    assert sum("(reused)" in m for m in logs) == 3
