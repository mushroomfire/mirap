# Copyright 2025 Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""The train / validation splits: the stratified split (tiny cells and
rare strata stay in training, every other stratum holds out its share), and
export_validation, which writes the split the trainer makes."""

import json
import os

import numpy as np
import pytest

from mirap.arraydata import write_xyz_frames
from mirap.common.data import read_xyz, stratified_split_indices, valid_split_indices
from mirap.distributed import Comm
from mirap.split import array_split, export_validation, main
from mirap.train import TrainConfig, check_validation, xyz_arrays

DATA = os.path.join(os.path.dirname(__file__), "data", "CrCoNi_train.xyz")
TYPES = ["Cr", "Co", "Ni"]


@pytest.mark.parametrize("strategy,seed", [("stratified", 0), ("random", 0), ("random", 7)])
def test_the_exported_xyz_split_is_the_trainers(tmp_path, strategy, seed):
    tr, va = export_validation(DATA, str(tmp_path / "split"), 0.25, seed, strategy)
    assert sorted(tr + va) == list(range(len(read_xyz(DATA)))) and not set(tr) & set(va)
    tc = TrainConfig(train_xyz=DATA, valid_ratio=0.25, valid_strategy=strategy, seed=seed,
                     out_dir=str(tmp_path / "run"))
    arrays = xyz_arrays(tc, TYPES, Comm(), log=lambda *_: None)
    for name in ("train", "valid"):
        frames = read_xyz(str(tmp_path / "split" / f"{name}.xyz"))
        # (the arrays hold the positions wrapped into the cell)
        a = {k: np.load(os.path.join(arrays[name], f"{k}.npy"))
             for k in ("natoms", "energy", "forces")}
        assert list(a["natoms"]) == [f["natoms"] for f in frames]
        np.testing.assert_array_equal(a["energy"], [f["energy"] for f in frames])
        np.testing.assert_allclose(a["forces"], np.concatenate([f["forces"] for f in frames]),
                                   rtol=1e-6, atol=1e-5)          # float32 arrays
    info = json.load(open(tmp_path / "split" / "split.json"))
    assert info["n_valid"] == len(va) and info["valid_strategy"] == strategy


def test_the_array_split_and_the_command_line(tmp_path):
    write_xyz_frames(read_xyz(DATA), str(tmp_path / "arr"), TYPES, {})
    assert main([str(tmp_path / "arr"), "--valid-ratio", "0.25", "--seed", "3",
                 "--out", str(tmp_path / "split")]) == 0
    tr, va = array_split(len(read_xyz(DATA)), 0.25, 3)
    np.testing.assert_array_equal(np.load(tmp_path / "split" / "valid_frames.npy"), va)
    np.testing.assert_array_equal(np.load(tmp_path / "split" / "train_frames.npy"), tr)
    assert len(va) == round(0.25 * len(read_xyz(DATA))) and not set(tr) & set(va)


@pytest.mark.parametrize("kw", [dict(), dict(valid_ratio=0.2, valid_xyz=DATA),
                                dict(valid_ratio=1.0)])
def test_validation_data_are_required(kw):
    with pytest.raises(ValueError, match="valid"):
        check_validation(TrainConfig(train_xyz=DATA, **kw))


def _metas(seed=0, n=1200):
    rng = np.random.default_rng(seed)
    els = ["Cr", "Co", "Ni"]
    out = []
    for _ in range(n):
        k = rng.integers(1, 3)
        sp = list(rng.choice(els, k, replace=False))
        na = int(rng.choice([2, 3, 8, 12, 32, 64]))
        out.append((na, [sp[i % k] for i in range(na)]))
    out += [(16, ["Mo", "Pd", "Cr", "Co"] * 4)] * 5                     # a rare stratum
    return out


def test_tiny_and_rare_frames_stay_in_training():
    metas = _metas()
    tr, va, st = stratified_split_indices(metas, 0.1, 0)
    assert sorted(tr + va) == list(range(len(metas))) and not set(tr) & set(va)
    assert all(metas[i][0] > 4 for i in va)                             # no tiny cell validated
    assert all(i in tr for i in range(len(metas) - 5, len(metas)))       # the rare stratum
    assert st["n_tiny_frames"] == sum(1 for na, _ in metas if na <= 4)
    assert st["n_rare_frames"] >= 5 and "fallback" not in st
    assert 0.5 * 0.1 * len(metas) <= len(va) <= 0.1 * len(metas) + st["n_strata"]


def test_all_tiny_falls_back_to_random():
    metas = [(2, ["Cr", "Ni"])] * 50
    tr, va, st = stratified_split_indices(metas, 0.1, 3)
    assert st["fallback"] == "random"
    assert (tr, va) == valid_split_indices(50, 0.1, 3)


def test_a_file_whose_frame_blocks_do_not_match_the_frames_is_refused(tmp_path, monkeypatch):
    import mirap.split as split
    monkeypatch.setattr(split, "xyz_blocks", lambda path: ["only one block\n"])
    with pytest.raises(ValueError, match=r"1 frame blocks, \d+ frames read"):
        export_validation(DATA, str(tmp_path / "split"), 0.25, 0)
