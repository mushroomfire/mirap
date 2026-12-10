# Copyright 2025 Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Array datasets: the writer (stress, wrapping, labels, weights), merging
directories, ``ArrayStore`` (samples, frame subsets, element remapping, batch
lists, neighbours), ``normalize_set`` and ``ArrayMix`` (weights, label
switches, composition fits)."""

import json
import os

import numpy as np
import pytest
import torch

from mirap.arraydata import (ALL_LABELS, ArrayMix, ArrayStore, ArrayWriter, array_files,
                             image_repeats, merge_array_dirs, normalize_set,
                             search_neighbors_flat, write_xyz_frames)
from mirap.common.data import build_neighbor_list_np
from mirap.model import MIRAPConfig

F64 = torch.float64
TYPES = ["Cr", "Co", "Ni"]
CFG = MIRAPConfig(type_names=TYPES, cutoff_radial=4.0, cutoff_angular=3.0, widths=[8, 4, 3],
                  n_basis=6, neurons=[16])


def _frame(n, seed, cell_len=6.0, species=("Cr", "Co", "Ni")):
    rng = np.random.default_rng(seed)
    return {"natoms": n, "species": [species[k % len(species)] for k in range(n)],
            "positions": rng.random((n, 3)) * cell_len, "cell": np.eye(3) * cell_len,
            "energy": float(rng.normal()), "forces": rng.normal(size=(n, 3)),
            "virial": rng.normal(size=9)}


def _write(path, frames):
    write_xyz_frames(frames, str(path), TYPES)
    return str(path)


def _store(path, **kw):
    return ArrayStore(str(path), "cpu", F64, CFG, **kw)


@pytest.fixture(scope="module")
def frames():
    return [_frame(4 + k % 3, k) for k in range(10)]


@pytest.fixture(scope="module")
def plain(tmp_path_factory, frames):
    return _write(tmp_path_factory.mktemp("arr") / "plain", frames)


def _arrays(path):
    return {f[:-4]: np.load(os.path.join(path, f)) for f in os.listdir(path)
            if f.endswith(".npy")}


# ---------------------------------------------------------------------------
# writing and merging

def test_the_writer_wraps_positions_and_converts_stress_to_the_virial(tmp_path):
    cell = np.array([[5.0, 0, 0], [1.0, 6.0, 0], [0, 0, 4.0]])
    stress = np.arange(9.0).reshape(3, 3) * 0.01
    w = ArrayWriter(str(tmp_path / "a"), TYPES)
    w.add([[-1.0, 7.5, 9.0]], ["Ni"], cell, -2.0, [[0.1, 0.2, 0.3]], stress=stress)
    w.add([[0.5, 0.5, 0.5]], ["Co"], cell, -3.0, [[0.0, 0.0, 0.0]], virial=np.ones(9))
    w.close({"note": "x"})
    a = _arrays(tmp_path / "a")
    np.testing.assert_allclose(a["virial"][0], (-stress * abs(np.linalg.det(cell))).reshape(9),
                               rtol=1e-6)
    np.testing.assert_array_equal(a["virial"][1], np.ones(9))
    frac = a["pos"][0].astype(np.float64) @ np.linalg.inv(cell)
    assert np.all((frac > -1e-6) & (frac < 1 + 1e-6))               # wrapped into the cell
    assert a["types"].tolist() == [2, 1] and a["offset"].tolist() == [0, 1, 2]
    assert not {"weight", "labels"} & a.keys()                    # all default: not written
    meta = json.load(open(tmp_path / "a" / "meta.json"))
    assert meta["n_frames"] == 2 and meta["n_atoms"] == 2 and meta["note"] == "x"
    assert array_files(str(tmp_path / "a")) == (["meta.json"]
                                                + [f"{k}.npy" for k in
                                                   ("natoms", "offset", "pos", "types", "forces",
                                                    "cell", "energy", "virial")])


def test_missing_labels_and_weights_are_stored_as_bit_masks(tmp_path):
    cell = np.eye(3) * 5.0
    w = ArrayWriter(str(tmp_path / "a"), TYPES)
    w.add([[1.0, 1, 1]], ["Cr"], cell, None, [[0.0, 0, 0]], virial=np.zeros(9))
    w.add([[1.0, 1, 1]], ["Cr"], cell, 1.0, None, virial=np.zeros(9), weight=2.5)
    w.add([[1.0, 1, 1]], ["Cr"], cell, 1.0, [[0.0, 0, 0]])
    w.close()
    a = _arrays(tmp_path / "a")
    assert a["labels"].tolist() == [2 | 4, 1 | 4, 1 | 2]
    assert a["weight"].tolist() == [1.0, 2.5, 1.0]
    assert array_files(str(tmp_path / "a"))[-2:] == ["weight.npy", "labels.npy"]
    assert a["energy"][0] == 0.0 and not a["forces"][1].any()


def test_an_empty_writer_writes_empty_arrays(tmp_path):
    ArrayWriter(str(tmp_path / "e"), TYPES).close()
    a = _arrays(tmp_path / "e")
    assert a["pos"].shape == (0, 3) and a["cell"].shape == (0, 3, 3) and a["offset"].tolist() == [0]
    assert json.load(open(tmp_path / "e" / "meta.json"))["n_frames"] == 0


def test_merged_directories_equal_one_written_directory(tmp_path, frames):
    weighted = [dict(f, weight=2.0) if k == 1 else f for k, f in enumerate(frames)]
    a = _write(tmp_path / "a", weighted[:4])           # has a weight.npy
    b = _write(tmp_path / "b", weighted[4:])           # has none
    merge_array_dirs([a, b], str(tmp_path / "m"), {"tag": 1})
    whole = _write(tmp_path / "w", weighted)
    got, ref = _arrays(tmp_path / "m"), _arrays(whole)
    assert got.keys() == ref.keys() and "weight" in got and "labels" in got
    for k in ref:
        np.testing.assert_array_equal(got[k], ref[k], err_msg=k)
    assert got["labels"].tolist() == [ALL_LABELS] * 10
    meta = json.load(open(tmp_path / "m" / "meta.json"))
    assert meta["n_frames"] == 10 and meta["tag"] == 1
    assert meta["parts"] == [os.path.abspath(a), os.path.abspath(b)]


def test_merging_needs_the_same_elements(tmp_path, frames):
    a = _write(tmp_path / "a", frames[:2])
    b = str(tmp_path / "b")
    write_xyz_frames(frames[2:4], b, ["Cr", "Ni", "Co"])
    with pytest.raises(ValueError, match="type_names differ"):
        merge_array_dirs([a, b], str(tmp_path / "m"))


# ---------------------------------------------------------------------------
# neighbours

def test_flat_search_in_chunks_equals_the_host_neighbour_list():
    """A small candidate budget splits the atoms over several chunks."""
    fr = [_frame(5, 1, 4.0), _frame(3, 2, 7.0)]
    pos = torch.tensor(np.concatenate([f["positions"] for f in fr]))
    cells = np.stack([f["cell"] for f in fr])
    nrep = image_repeats(cells, 5.0)
    nat, off = [5, 3], [0, 5]
    args = (pos, torch.tensor(cells), nat, off, nrep, 5.0)
    full = search_neighbors_flat(*args)
    chunked = search_neighbors_flat(*args, max_candidates=100)
    for a, b in zip(full, chunked):
        assert torch.equal(a, b)
    pi, pj, rij, d = full
    ref = [build_neighbor_list_np(f["positions"], f["cell"], 5.0) for f in fr]
    got = sorted((int(i), int(j)) + tuple(np.round(r, 9)) for i, j, r in zip(pi, pj, rij.numpy()))
    want = sorted((int(i) + o, int(j) + o) + tuple(np.round(r, 9))
                  for (ii, jj, rr), o in zip(ref, off) for i, j, r in zip(ii, jj, rr))
    assert got == want
    np.testing.assert_allclose(d.numpy(), np.linalg.norm(rij.numpy(), axis=1))


# ---------------------------------------------------------------------------
# ArrayStore

def test_a_frame_sample_is_sorted_reproducible_and_seed_dependent(plain):
    a, b = _store(plain, max_frames=4, seed=3), _store(plain, max_frames=4, seed=3)
    c = _store(plain, max_frames=4, seed=4)
    assert a.n == 4 and a.frames.tolist() == sorted(set(a.frames.tolist()))
    assert a.frames.tolist() == b.frames.tolist() and a.frames.tolist() != c.frames.tolist()
    assert _store(plain, max_frames=50).n == 10                  # a larger sample takes all


def test_a_store_of_a_frame_subset_batches_only_those_frames(plain, frames):
    s = _store(plain, frames=[7, 2, 5])
    assert s.n == 3
    assert sorted(i for l in s.batch_lists(batch_size=2) for i in l) == [2, 5, 7]
    b = s.collate([2, 5, 7])
    assert b["natoms"].tolist() == [float(frames[k]["natoms"]) for k in (2, 5, 7)]
    np.testing.assert_allclose(b["energy"].numpy(), [frames[k]["energy"] for k in (2, 5, 7)])


def test_batch_lists_cover_every_frame_once(plain):
    s = _store(plain)
    by_size = s.batch_lists(batch_size=3)
    assert [len(l) for l in by_size] == [3, 3, 3, 1]
    atoms = s.batch_lists(batch_atoms=12)
    flat = np.concatenate(atoms)
    assert sorted(flat.tolist()) == list(range(10))
    nat = s.natoms_all
    assert len(atoms) == 4                      # 49 atoms at a budget of 12
    for l in atoms:
        # a batch ends with the frame that crosses a multiple of the budget
        assert len(l) >= 1 and nat[l[:-1]].sum() < 12
    shuffled = s.batch_lists(batch_size=3, rng=np.random.default_rng(0))
    assert sorted(np.concatenate(shuffled).tolist()) == list(range(10))
    assert np.concatenate(shuffled).tolist() != list(range(10))


def test_the_model_elements_are_matched_by_name_and_a_missing_one_is_refused(tmp_path, frames):
    path = _write(tmp_path / "a", frames[:3])
    swapped = MIRAPConfig(**{**CFG.__dict__, "type_names": ["Ni", "Cr", "Co"]})
    b0 = _store(path).collate([0])
    b1 = ArrayStore(path, "cpu", F64, swapped).collate([0])
    to_new = {0: 1, 1: 2, 2: 0}                                   # Cr, Co, Ni in the new order
    assert b1["atom_types"].tolist() == [to_new[t] for t in b0["atom_types"].tolist()]
    narrow = MIRAPConfig(**{**CFG.__dict__, "type_names": ["Cr", "Co"]})
    with pytest.raises(ValueError, match="element missing from the model"):
        ArrayStore(path, "cpu", F64, narrow).collate([0])


def test_stored_pairs_are_within_their_cutoffs_and_per_frame(plain, frames):
    b = _store(plain).collate([0, 1])
    assert int(b["N"]) == frames[0]["natoms"] + frames[1]["natoms"]
    assert float(torch.linalg.norm(b["rij_rad"], dim=1).max()) < 4.0
    assert float(torch.linalg.norm(b["rij_ang"], dim=1).max()) < 3.0
    assert len(b["pair_i_rad"]) >= len(b["pair_i_ang"])
    same = b["struct_idx"][b["pair_i_rad"]] == b["struct_idx"][b["pair_j_rad"]]
    assert bool(same.all())


def test_the_composition_fit_uses_the_frames_with_an_energy_label(tmp_path, frames):
    fr = [dict(f) for f in frames[:6]]
    del fr[2]["energy"]
    path = _write(tmp_path / "a", fr)
    counts, e = _store(path).composition_energy()
    assert counts.shape == (5, 3) and e.shape == (5,)
    assert counts.sum() == sum(f["natoms"] for k, f in enumerate(fr) if k != 2)
    np.testing.assert_array_equal(e, [f["energy"] for k, f in enumerate(fr) if k != 2])
    sample, _ = _store(path).composition_energy(max_frames=3)
    assert sample.shape == (3, 3)


# ---------------------------------------------------------------------------
# sets and mixes

def test_a_training_set_entry_is_a_path_or_a_table():
    assert normalize_set("p") == {"path": "p", "weight": 1.0, "energy": True,
                                  "forces": True, "stress": True}
    assert normalize_set({"path": "p", "weight": 2, "energy": 0})["energy"] is False
    with pytest.raises(ValueError, match="needs 'path'"):
        normalize_set({"weight": 1})
    with pytest.raises(ValueError, match=r"unknown keys \['wieght'\]"):
        normalize_set({"path": "p", "wieght": 1})
    for w in (0, -1.5):
        with pytest.raises(ValueError, match="weight must be > 0"):
            normalize_set({"path": "p", "weight": w})


@pytest.fixture(scope="module")
def two_sets(tmp_path_factory):
    d = tmp_path_factory.mktemp("mix")
    a = _write(d / "a", [_frame(4, 100 + k) for k in range(6)])
    b = _write(d / "b", [_frame(5, 200 + k, species=("Ni", "Cr")) for k in range(4)])
    return a, b


def test_a_mix_needs_at_least_one_set():
    with pytest.raises(ValueError, match="no training sets"):
        ArrayMix([], "cpu", F64, CFG)


def test_an_epoch_draws_whole_and_fractional_weights(two_sets):
    a, b = two_sets
    mix = ArrayMix([{"path": a, "weight": 2}, {"path": b, "weight": 0.5}], "cpu", F64, CFG)
    assert mix.n == 10 and mix.base.tolist() == [0, 6, 10]
    epoch = np.concatenate(mix.batch_lists(batch_size=100, weighted=True,
                                           rng=np.random.default_rng(0)))
    first, second = epoch[epoch < 6], epoch[epoch >= 6]
    assert np.bincount(first, minlength=6).tolist() == [2] * 6      # weight 2: every frame twice
    assert len(second) == 2 and len(set(second.tolist())) == 2       # half of 4, no repeats
    fixed = [np.concatenate(mix.batch_lists(batch_size=100, weighted=True)) for _ in range(2)]
    assert fixed[0].tolist() == fixed[1].tolist()                    # no rng: a fixed draw
    plain = np.concatenate(mix.batch_lists(batch_size=100, rng=np.random.default_rng(0)))
    assert sorted(plain.tolist()) == list(range(10))                 # evaluation: every frame once


def test_label_switches_mask_a_set_out_of_the_loss(two_sets):
    a, b = two_sets
    mix = ArrayMix([{"path": a}, {"path": b, "energy": False, "stress": False, "forces": False}],
                   "cpu", F64, CFG)
    batch = mix.collate([1, 6, 7])                  # sorted: one frame of a, two of b
    assert batch["energy_mask"].tolist() == [True, False, False]
    assert batch["virial_mask"].tolist() == [True, False, False]
    assert batch["force_mask"].tolist() == [True] * 4 + [False] * 10
    assert batch["has_e"] and batch["has_f"] and batch["has_v"]
    only_b = mix.collate([6, 7])
    assert not (only_b["has_e"] or only_b["has_f"] or only_b["has_v"])
    assert batch["natoms"].tolist() == [4.0, 5.0, 5.0]
    # the five atoms of the first frame of b: Ni, Cr, Ni, Cr, Ni
    assert batch["atom_types"].tolist()[4:9] == [2, 0, 2, 0, 2]


def test_a_mix_sample_follows_the_share_of_an_epoch(two_sets):
    a, b = two_sets
    mix = ArrayMix([{"path": a, "weight": 1}, {"path": b, "weight": 1}], "cpu", F64, CFG,
                   max_frames=5, seed=1)
    assert [p.n for p in mix.parts] == [3, 2] and mix.n == 5      # 6:4 of 5, rounded
    assert all((p.frames < p.natoms_all.size).all() for p in mix.parts)
    assert np.all(mix.frames[:3] < 6) and np.all(mix.frames[3:] >= 6)


def test_the_mix_composition_fit_skips_sets_without_energies(two_sets):
    a, b = two_sets
    mix = ArrayMix([{"path": a}, {"path": b, "energy": False}], "cpu", F64, CFG)
    counts, e = mix.composition_energy()
    assert counts.shape == (6, 3) and e.shape == (6,)               # the energy-less set is left out
    none = ArrayMix([{"path": a, "energy": False}, {"path": b, "energy": False}],
                    "cpu", F64, CFG)
    counts, e = none.composition_energy()
    assert counts.shape == (0, 3) and e.shape == (0,)


def test_a_mix_batch_equals_its_sets_batches(two_sets):
    a, b = two_sets
    mix = ArrayMix([{"path": a}, {"path": b}], "cpu", F64, CFG)
    got = mix.collate([2, 8])
    ref_a, ref_b = _store(a).collate([2]), _store(b).collate([2])
    for k in ("energy", "positions", "forces"):
        want = torch.cat([ref_a[k], ref_b[k]])
        torch.testing.assert_close(got[k], want, rtol=0, atol=0)
    assert got["weight"].tolist() == [1.0, 1.0]
