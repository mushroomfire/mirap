# Copyright 2025 Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Extended-XYZ reading (column orders, tag spellings, stress and virial,
label and weight validation), the splits' input checks, the numpy neighbour
list, and the host data path (pair lists, frame store, prefetching)."""

import numpy as np
import pytest
import torch

from mirap.common.data import (build_neighbor_list_np, read_xyz, stratified_split_indices,
                               valid_split_indices)
from mirap.common.datapath import (StreamDataStore, _preproc_workers, iter_collated,
                                   preprocess_structures, search_neighbors_batched)

CELL = "6 0 0 0 7 0 0 0 8"
ATOMS = [("Cr", [0.1, 0.2, 0.3], [1.0, -2.0, 3.0]), ("Ni", [1.5, 2.5, 3.5], [-4.0, 5.0, -6.0])]


def _g(x):
    return f"{x:.17g}"


def _xyz(path, frames):
    """Frames as (comment, lines): the comment line and the atom lines as given."""
    with open(path, "w") as f:
        for comment, lines in frames:
            f.write(f"{len(lines)}\n{comment}\n" + "".join(l + "\n" for l in lines))
    return str(path)


def _lines(order="species:S:1:pos:R:3:force:R:3"):
    """The two atoms written in a column order given by a Properties string."""
    out = []
    for sp, p, f in ATOMS:
        cols = {"species": [sp], "pos": [_g(x) for x in p], "force": [_g(x) for x in f],
                "forces": [_g(x) for x in f], "id": ["7"], "charge": ["0.5"]}
        toks = []
        for name in order.split(":")[::3]:
            toks += cols[name]
        out.append(" ".join(toks))
    return out


def _read_one(tmp_path, comment, lines=None, **kw):
    return read_xyz(_xyz(tmp_path / "f.xyz", [(comment, lines or _lines())]), **kw)[0]


BASE = f'Lattice="{CELL}" Properties=species:S:1:pos:R:3:force:R:3'


def test_read_xyz_returns_every_label_exactly(tmp_path):
    vir = np.arange(9) * 0.1 - 0.3
    fr = _read_one(tmp_path, f'{BASE} energy={_g(-12.3456789012345)} virial="'
                   + " ".join(_g(v) for v in vir) + '" weight=2.5')
    assert fr["natoms"] == 2 and fr["species"] == ["Cr", "Ni"]
    np.testing.assert_array_equal(fr["cell"], np.diag([6.0, 7.0, 8.0]))
    np.testing.assert_array_equal(fr["positions"], [a[1] for a in ATOMS])
    np.testing.assert_array_equal(fr["forces"], [a[2] for a in ATOMS])
    assert fr["energy"] == -12.3456789012345 and fr["weight"] == 2.5
    np.testing.assert_array_equal(fr["virial"], vir)


@pytest.mark.parametrize("order", [
    "pos:R:3:species:S:1:force:R:3",                # species after the positions
    "id:I:1:species:S:1:pos:R:3:force:R:3",         # a column in front is skipped
    "species:S:1:pos:R:3:charge:R:1:force:R:3",     # a column between positions and forces
    "force:R:3:pos:R:3:species:S:1",                # species last
    "species:S:1:pos:R:3:forces:R:3",               # the name "forces"
])
def test_columns_are_found_by_name_in_any_order(tmp_path, order):
    fr = _read_one(tmp_path, f'Lattice="{CELL}" Properties={order}', _lines(order))
    assert fr["species"] == ["Cr", "Ni"]
    np.testing.assert_array_equal(fr["positions"], [a[1] for a in ATOMS])
    np.testing.assert_array_equal(fr["forces"], [a[2] for a in ATOMS])


def test_frames_without_forces_have_no_forces_entry(tmp_path):
    order = "species:S:1:pos:R:3"
    fr = _read_one(tmp_path, f'Lattice="{CELL}" Properties={order}', _lines(order))
    assert "forces" not in fr and "energy" not in fr and "virial" not in fr


def test_tag_names_are_case_insensitive_and_pbc_is_ignored(tmp_path):
    vir = " ".join(str(float(i)) for i in range(9))
    fr = _read_one(tmp_path, f'lattice="{CELL}" properties=species:S:1:pos:R:3:force:R:3 '
                   f'Energy=-1.5 VIRIAL="{vir}" pbc="F F F"')
    assert fr["energy"] == -1.5 and fr["virial"].tolist() == [float(i) for i in range(9)]
    np.testing.assert_array_equal(fr["cell"], np.diag([6.0, 7.0, 8.0]))


def test_a_quoted_value_and_energy_key_selection(tmp_path):
    """energy_key picks another tag; ``energy=`` is not found inside
    ``atomization_energy=`` and the other way round."""
    comment = f'{BASE} atomization_energy="-3.25" energy=-7.0'
    assert _read_one(tmp_path, comment)["energy"] == -7.0
    assert _read_one(tmp_path, comment, energy_key="atomization_energy")["energy"] == -3.25
    only = f"{BASE} atomization_energy=-3.25"
    assert "energy" not in _read_one(tmp_path, only)
    assert _read_one(tmp_path, only, energy_key="atomization_energy")["energy"] == -3.25


def test_stress_becomes_the_virial_of_opposite_sign_times_the_volume(tmp_path):
    s = np.array([0.1, 0.02, -0.03, 0.02, 0.2, 0.04, -0.03, 0.04, 0.3])
    stress = " ".join(_g(x) for x in s)
    fr = _read_one(tmp_path, f'{BASE} stress="{stress}"')
    np.testing.assert_allclose(fr["virial"], -s * (6 * 7 * 8), rtol=1e-14)


def test_virial_wins_over_stress(tmp_path):
    fr = _read_one(tmp_path, f'{BASE} stress="1 1 1 1 1 1 1 1 1" virial="2 0 0 0 2 0 0 0 2"')
    assert fr["virial"].tolist() == [2, 0, 0, 0, 2, 0, 0, 0, 2]


def test_frames_are_split_at_the_atom_count_and_blank_lines_are_skipped(tmp_path):
    f = tmp_path / "multi.xyz"
    block = f"2\n{BASE} energy=%s\n" + "\n".join(_lines()) + "\n"
    f.write_text("\n" + block % "1.0" + "\n\n" + block % "2.0" + "\n")
    got = read_xyz(str(f))
    assert [g["energy"] for g in got] == [1.0, 2.0]


@pytest.mark.parametrize("comment,match", [
    ("Properties=species:S:1:pos:R:3:force:R:3", "Lattice"),
    ('Lattice="1 2 3" Properties=species:S:1:pos:R:3', "exactly 9 components, got 3"),
    (f'{BASE} virial="1 2 3"', "virial must have exactly 9 components, got 3"),
    (f'{BASE} stress="1 2 3 4"', "stress must have exactly 9 components, got 4"),
    (f'Lattice="{CELL}"', "Properties"),
    (f'Lattice="{CELL}" Properties=species:S:1:pos:R', "Properties"),
    (f'Lattice="{CELL}" Properties=pos:R:3:force:R:3', "Properties"),
    (f'Lattice="{CELL}" Properties=species:S:1:force:R:3', "Properties"),
    (f"{BASE} weight=abc", "weight must be a number, got 'abc'"),
    (f"{BASE} weight=0", r"weight must be in \(0, 100\], got 0"),
    (f"{BASE} weight=-1", r"weight must be in \(0, 100\]"),
    (f"{BASE} weight=100.5", r"weight must be in \(0, 100\]"),
])
def test_bad_frames_fail_with_the_reason(tmp_path, comment, match):
    with pytest.raises(ValueError, match=match):
        _read_one(tmp_path, comment)


def test_weight_100_is_allowed_and_energy_weight_is_not_a_weight(tmp_path):
    assert _read_one(tmp_path, f"{BASE} weight=100")["weight"] == 100.0
    assert "weight" not in _read_one(tmp_path, f"{BASE} energy_weight=5")


# ---------------------------------------------------------------------------
# splits

def test_validation_split_inputs_are_checked():
    with pytest.raises(ValueError, match="run_seed is required"):
        valid_split_indices(10, 0.2, None)
    for r in (0.0, 1.0, -0.1):
        with pytest.raises(ValueError, match="valid_ratio must be in"):
            valid_split_indices(10, r, 0)
    with pytest.raises(ValueError, match="no training frames"):
        valid_split_indices(1, 0.9, 0)            # max(1, round) leaves nothing
    tr, va = valid_split_indices(10, 0.01, 0)
    assert len(va) == 1 and sorted(tr + va) == list(range(10))


def test_stratified_split_inputs_are_checked():
    metas = [(32, ["Cr"])] * 40
    with pytest.raises(ValueError, match="run_seed is required"):
        stratified_split_indices(metas, 0.2, None)
    with pytest.raises(ValueError, match="valid_ratio must be in"):
        stratified_split_indices(metas, 1.5, 0)


def test_stratified_split_falls_back_to_random_without_a_large_stratum():
    metas = [(32, ["Cr"])] * 10 + [(3, ["Ni"])] * 10     # one rare stratum, one tiny cells
    tr, va, stats = stratified_split_indices(metas, 0.2, 5)
    assert stats["fallback"] == "random" and stats["n_tiny_frames"] == 10
    assert (tr, va) == valid_split_indices(20, 0.2, 5)


# ---------------------------------------------------------------------------
# the numpy neighbour list

def _brute(pos, cell, rc, reps=2):
    """Independent pair list: every image shift of -reps..reps."""
    out = []
    for i in range(len(pos)):
        for j in range(len(pos)):
            for s in np.ndindex(2 * reps + 1, 2 * reps + 1, 2 * reps + 1):
                r = pos[j] + (np.array(s) - reps) @ cell - pos[i]
                if 1e-10 < np.linalg.norm(r) < rc:
                    out.append((i, j) + tuple(np.round(r, 9)))
    return sorted(out)


def _pairs(i, j, r):
    return sorted((int(a), int(b)) + tuple(np.round(x, 9)) for a, b, x in zip(i, j, r))


def test_the_neighbour_list_of_a_large_cell_matches_a_brute_force_search():
    """Past 8e6 candidates the pairs come image by image."""
    rng = np.random.default_rng(1)
    cell = np.diag([20.0, 20.0, 20.0])
    n = 560
    pos = rng.random((n, 3)) * 20.0
    assert n * n * 27 >= 8_000_000
    i, j, r = build_neighbor_list_np(pos, cell, 3.0)
    assert len(i) > 0 and r.shape == (len(i), 3)
    assert np.all(np.linalg.norm(r, axis=1) < 3.0)
    sel = i < 4
    # reference for the first four atoms only
    ref = []
    for a in range(4):
        for b in range(n):
            for s in np.ndindex(3, 3, 3):
                d = pos[b] + (np.array(s) - 1) @ cell - pos[a]
                if 1e-10 < np.linalg.norm(d) < 3.0:
                    ref.append((a, b) + tuple(np.round(d, 9)))
    assert _pairs(i[sel], j[sel], r[sel]) == sorted(ref)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("case", ["crystal", "skewed", "left-handed", "cluster", "coincident", "small cell"])
def test_the_search_in_bins_gives_the_pairs_of_all_candidates_to_the_last_bit(case, dtype, monkeypatch):
    rng = np.random.default_rng(3)
    cell, n = np.diag([14.0, 11.0, 17.0]), 120
    if case == "skewed":
        cell = np.array([[12.0, 0, 0], [7.0, 11.0, 0], [-5.0, 6.0, 13.0]])
    if case == "left-handed":
        cell[0] *= -1.0
    if case == "small cell":
        cell, n = np.array([[2.5, 0, 0], [1.2, 2.1, 0], [0.0, 1.0, 3.0]]), 3       # shorter than the cutoff
    pos = rng.uniform(-1.0, 2.0, (n, 3)) @ cell
    if case == "cluster":
        cell = np.diag([60.0] * 3)
        pos = rng.normal(size=(n, 3)) * 2.0
    if case == "coincident":
        pos[60:] = pos[:60]
    out = []
    for limit in (10**9, 0):
        monkeypatch.setattr("mirap.common.data.DENSE_CANDIDATES", limit)
        out.append(build_neighbor_list_np(pos.astype(dtype), cell.astype(dtype), 4.5))
    assert len(out[0][0]) > 0
    for a, b in zip(*out):
        assert a.dtype == b.dtype
        np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("dense", [True, False])
def test_the_neighbour_list_of_an_empty_neighbourhood_is_empty(dense, monkeypatch):
    if not dense:
        monkeypatch.setattr("mirap.common.data.DENSE_CANDIDATES", 0)
    pos = np.array([[0.0, 0.0, 0.0]])
    i, j, r = build_neighbor_list_np(pos, np.diag([50.0] * 3), 3.0)
    assert len(i) == len(j) == 0 and r.shape == (0, 3)


def test_the_neighbour_list_matches_brute_force_in_a_skewed_cell():
    cell = np.array([[4.0, 0, 0], [1.5, 3.5, 0], [0.5, 1.0, 3.0]])
    pos = np.array([[0.2, 0.1, 0.3], [2.0, 1.5, 1.0], [-1.0, 4.0, 2.5]])   # one outside the cell
    i, j, r = build_neighbor_list_np(pos, cell, 5.0)
    wrapped = pos @ np.linalg.inv(cell)
    wrapped = (wrapped - np.floor(wrapped)) @ cell
    assert _pairs(i, j, r) == _brute(wrapped, cell, 5.0, reps=3)


# ---------------------------------------------------------------------------
# the host data path

def _frame(n, cell_len, seed):
    rng = np.random.default_rng(seed)
    return {"natoms": n, "species": ["Cr", "Co", "Ni"][:2] * (n // 2) + ["Cr"] * (n % 2),
            "positions": rng.random((n, 3)) * cell_len, "cell": np.eye(3) * cell_len,
            "energy": float(-n), "forces": rng.normal(size=(n, 3)),
            "virial": rng.normal(size=9)}


def _config(rc_r=4.0, rc_a=3.0):
    return {"cutoff_radial": rc_r, "cutoff_angular": rc_a, "type_names": ["Cr", "Co", "Ni"]}


def test_batched_search_matches_the_host_builder_and_handles_pairless_frames():
    """A one-atom frame (no pairs) beside a dense one in separate size groups,
    and a search with no pair at all."""
    rc = 7.0
    dense = _frame(100, 5.0, 0)                 # 125 image shifts: its own group
    lone = _frame(1, 30.0, 1)
    frames = [dense, lone]
    nat, off = [100, 1], [0, 100]
    pos = torch.tensor(np.concatenate([f["positions"] for f in frames]))
    cells = torch.tensor(np.stack([f["cell"] for f in frames]))
    pi, pj, rij, d = search_neighbors_batched(pos, cells, nat, off, rc, torch.float64)
    ref_i, ref_j, ref_r = build_neighbor_list_np(dense["positions"], dense["cell"], rc)
    assert len(pi) == len(ref_i) > 0 and bool((pi < 100).all())
    assert _pairs(pi.numpy(), pj.numpy(), rij.numpy()) == _pairs(ref_i, ref_j, ref_r)
    np.testing.assert_allclose(d.numpy(), np.linalg.norm(rij.numpy(), axis=1))
    pi, pj, rij, d = search_neighbors_batched(pos[100:], cells[1:], [1], [0], rc, torch.float64)
    assert pi.numel() == pj.numel() == d.numel() == 0 and rij.shape == (0, 3)


@pytest.mark.filterwarnings("ignore:This process.*fork:DeprecationWarning")
def test_preprocessing_in_worker_processes_gives_the_serial_result():
    frames = [_frame(4, 6.0, s) for s in range(70)]            # a pool starts at 64 frames
    serial = preprocess_structures(frames, _config(), n_workers=1)
    pooled = preprocess_structures(frames, _config(), n_workers=2)
    assert len(pooled) == 70
    for a, b in zip(serial, pooled):
        assert a.keys() == b.keys()
        for k in a:
            np.testing.assert_array_equal(a[k], b[k])


def test_the_worker_count_comes_from_the_argument_then_the_environment(monkeypatch):
    assert _preproc_workers(5) == 5
    monkeypatch.setenv("MIRAP_PREPROC_WORKERS", "3")
    assert _preproc_workers() == 3
    monkeypatch.delenv("MIRAP_PREPROC_WORKERS")
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "1000000")           # more ranks than cores
    assert _preproc_workers() == 1


def _store(frames, dtype=torch.float64):
    structs = preprocess_structures(frames, _config(), dtype=np.float64, n_workers=1)
    return StreamDataStore(structs, torch.device("cpu"), dtype)


def test_a_six_component_virial_is_expanded_to_the_symmetric_matrix():
    fr = _frame(4, 6.0, 0)
    structs = preprocess_structures([fr, _frame(4, 6.0, 1)], _config(), dtype=np.float64,
                                    n_workers=1)
    structs[0]["virial"] = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])     # xx yy zz xy yz xz
    store = StreamDataStore(structs, torch.device("cpu"), torch.float64)
    b = store.collate([0, 1])
    assert b["virial"][0].tolist() == [1, 4, 6, 4, 2, 5, 6, 5, 3]
    assert b["virial"][1].tolist() == pytest.approx(structs[1]["virial"].tolist())


def test_the_store_collates_labels_weights_and_missing_labels():
    frames = [_frame(4, 6.0, s) for s in range(3)]
    frames[1]["weight"] = 3.0
    del frames[1]["virial"], frames[2]["energy"], frames[2]["forces"]
    b = _store(frames).collate([2, 1, 0])
    assert b["weight"].tolist() == [1.0, 3.0, 1.0]
    assert b["energy_mask"].tolist() == [False, True, True]
    assert b["virial_mask"].tolist() == [True, False, True]
    assert b["force_mask"].tolist() == [False] * 4 + [True] * 8
    assert b["has_e"] and b["has_f"] and b["has_v"]
    assert b["natoms"].tolist() == [4.0] * 3 and b["N"] == 12
    # pair indices are shifted to each frame's atom offset in the batch
    assert int(b["pair_i_rad"].max()) < 12 and int(b["pair_j_rad"].max()) < 12
    first = b["struct_idx"][b["pair_i_rad"]]
    assert first.tolist() == sorted(first.tolist())


def test_prefetched_batches_equal_direct_collation_and_stop_early_cleanly():
    store = _store([_frame(4, 6.0, s) for s in range(6)])
    lists = [[0, 1], [2, 3], [4, 5], [1, 4]]
    got = list(iter_collated(store, lists))
    for idx, b in zip(lists, got):
        ref = store.collate(idx)
        for k, v in ref.items():
            assert torch.equal(b[k], v) if torch.is_tensor(v) else b[k] == v, k
    gen = iter_collated(store, lists * 5)
    next(gen)
    gen.close()                                    # the worker thread is released


def test_an_error_while_prefetching_reaches_the_consumer():
    store = _store([_frame(4, 6.0, s) for s in range(3)])
    gen = iter_collated(store, [[0], [99], [1]])
    next(gen)
    with pytest.raises(IndexError):
        next(gen)


def test_a_truncated_last_frame_is_an_error_not_a_short_frame(tmp_path):
    f = tmp_path / "cut.xyz"
    f.write_text(f"3\n{BASE}\n" + "\n".join(_lines()) + "\n")        # 3 atoms announced, 2 given
    with pytest.raises(ValueError, match="announces 3 atoms, but the file ends after 2 atom lines"):
        read_xyz(str(f))


def test_an_unterminated_quoted_value_is_not_found():
    from mirap.common.data import _find_quoted
    assert _find_quoted('Lattice="1 0 0 0 1 0 0 0 1" energy=1', "Lattice") == "1 0 0 0 1 0 0 0 1"
    assert _find_quoted('Lattice="1 0 0 0 1 0', "Lattice") is None
    assert _find_quoted("energy=1", "Lattice") is None


def test_the_neighbour_list_of_far_apart_atoms_is_empty_in_both_branches():
    """No pairs inside the cutoff: the small-system search and the image-by-image
    search of large systems return the same empty arrays."""
    cell = np.diag([100.0, 100.0, 60.0])
    grid = np.array([(x, y, z) for x in range(10) for y in range(10) for z in range(6)], float)
    for pos, loop in ((grid[:8] * 10.0, False), (grid * 10.0, True)):
        n = len(pos)
        assert (n * n * 27 >= 8_000_000) == loop
        i, j, r = build_neighbor_list_np(pos, cell, 3.0)
        assert i.dtype == j.dtype == np.int64 and len(i) == len(j) == 0
        assert r.shape == (0, 3) and r.dtype == pos.dtype
