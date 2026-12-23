# Copyright 2025 Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""
Data utilities: the extended-XYZ reader, the train/validation split,
per-species cutoff tables and the numpy neighbour list.
"""

import numpy as np
from typing import Dict, List


def _parse_properties_schema(comment: str):
    """Parse the extended-XYZ ``Properties=...`` field.

    Returns a dict mapping field name -> (type_code, token_offset, width).
    ``token_offset`` is the starting column in the FULL per-atom token list
    (so species and numeric fields share the same coordinate). This lets
    downstream parsing handle arbitrary field ordering, including the
    ``pos:R:3:species:S:1`` form produced by some exporters.
    """
    # Case-insensitive match: ASE uses "Properties=" while some exporters
    # use "properties=". Look in a lower-cased copy but slice from original
    # so we preserve field names (species, pos, force, ...).
    key = "properties="
    idx = comment.lower().find(key)
    if idx < 0:
        return None
    start = idx + len(key)
    end = start
    while end < len(comment) and comment[end] not in (" ", "\t"):
        end += 1
    spec = comment[start:end]
    toks = spec.split(":")
    if len(toks) % 3 != 0:
        return None
    schema = {}
    col = 0
    for i in range(0, len(toks), 3):
        name, tp, cnt = toks[i], toks[i + 1], int(toks[i + 2])
        schema[name] = (tp, col, cnt)
        col += cnt
    return schema


def _parse_frame_block(block, energy_key="energy"):
    """Parse one frame from a list of text lines (picklable for mp.Pool).

    Reads extended XYZ with a ``Properties=...`` schema. Only
    ``species:S:1``, ``pos:R:3``, ``force:R:3`` / ``forces:R:3``, the magnetic
    moments ``magmoms`` (Bohr magneton; ``R:3``, or ``R:1`` for collinear
    moments, taken along z) and the magnetic forces ``mforces`` (-dE/dm, eV
    per Bohr magneton; the same) are consumed —
    any other columns are silently ignored. Energy / virial /
    stress / lattice come from the comment-line key=value tags; see
    ``_parse_comment`` for strict-mode validation rules.
    """
    natoms = int(block[0].strip())
    comment = block[1].strip()
    frame = _parse_comment(comment, natoms, energy_key=energy_key)

    schema = _parse_properties_schema(comment)
    if schema is None or "pos" not in schema:
        raise ValueError(
            "extended-xyz parser requires a Properties=... header with "
            "at least species and pos fields; got: " + comment[:120])

    # Find species column (only field with type 'S')
    species_key = next((k for k, v in schema.items() if v[0] == "S"), None)
    if species_key is None:
        raise ValueError("Properties schema missing species (type S) field")
    _, sp_col, _ = schema[species_key]

    atoms = block[2:2 + natoms]
    species = [None] * natoms
    numeric_rows = []
    for j, line in enumerate(atoms):
        toks = line.split()
        species[j] = toks[sp_col]
        numeric_rows.append([t for k, t in enumerate(toks) if k != sp_col])

    ncol_numeric = len(numeric_rows[0])
    flat = " ".join(" ".join(r) for r in numeric_rows)
    arr = np.fromstring(flat, sep=" ", dtype=np.float64)
    arr = arr.reshape(natoms, ncol_numeric)

    frame["natoms"] = natoms
    frame["species"] = species

    def _numeric_offset(field_col):
        return field_col if field_col < sp_col else field_col - 1

    _, pos_col, pos_w = schema["pos"]
    pos_off = _numeric_offset(pos_col)
    frame["positions"] = arr[:, pos_off:pos_off + pos_w].copy()

    force_key = "force" if "force" in schema else (
                "forces" if "forces" in schema else None)
    if force_key is not None:
        _, f_col, f_w = schema[force_key]
        f_off = _numeric_offset(f_col)
        frame["forces"] = arr[:, f_off:f_off + f_w].copy()
    for name in ("magmoms", "mforces"):
        _, col, w = schema.get(name, (None, 0, 0))
        if w not in (1, 3):
            continue
        off = _numeric_offset(col)
        v = np.zeros((natoms, 3))
        v[:, 3 - w:] = arr[:, off:off + w]
        frame[name] = v
    return frame


def _split_frames(lines):
    """Split an XYZ text into per-frame line blocks (stray blank lines between
    frames are skipped)."""
    blocks = []
    i = 0
    n = len(lines)
    while i < n:
        if not lines[i].strip():
            i += 1
            continue
        natoms = int(lines[i].strip())
        end = i + 2 + natoms
        if end > n:
            raise ValueError(f"the frame at line {i + 1} announces {natoms} atoms, but the file ends after "
                             f"{max(n - i - 2, 0)} atom lines")
        blocks.append(lines[i:end])
        i = end
    return blocks


def read_xyz(filename: str, energy_key: str = "energy") -> List[Dict]:
    """Read an extended XYZ file.

    Parameters
    ----------
    filename : str
        Path to the .xyz file.
    energy_key : str
        Name of the per-frame energy tag to read. Defaults to ``"energy"``;
        set to e.g. ``"atomization_energy"`` to use atomization energies
        instead of total energies.
    """
    with open(filename) as f:
        lines = f.readlines()

    blocks = _split_frames(lines)
    del lines
    return [_parse_frame_block(b, energy_key=energy_key) for b in blocks]


MAX_FRAME_WEIGHT = 100.0       # upper bound of a frame's weight=


def _find_quoted(comment: str, key: str):
    """Return the content inside key="..." or None if absent.

    Matches ``key`` case-insensitively (e.g. ``Virial="..."`` and
    ``virial="..."`` both work: writers differ on casing).
    """
    low = comment.lower()
    needle = key.lower() + '="'
    i = low.find(needle)
    if i < 0:
        return None
    i += len(needle)
    j = comment.find('"', i)
    if j < 0:
        return None
    return comment[i:j]


def _find_scalar(comment: str, key: str):
    """Return the string value after ``key=`` (unquoted) or None if absent.

    Matches ``key`` case-insensitively. Only returns a match when ``key=``
    is preceded by whitespace or start of string — prevents
    ``atomization_energy=`` from matching ``energy=`` (and ``energy_weight=``
    from matching ``weight=``). A quoted value (``key="1.5"``) is unquoted.
    """
    low = comment.lower()
    needle = key.lower() + "="
    start = 0
    while True:
        i = low.find(needle, start)
        if i < 0:
            return None
        if i == 0 or low[i - 1] in (" ", "\t"):
            i += len(needle)
            if comment[i:i + 1] == '"':
                j = comment.find('"', i + 1)
                return comment[i + 1:j] if j >= 0 else comment[i + 1:]
            j = i
            while j < len(comment) and comment[j] not in (" ", "\t", '"'):
                j += 1
            return comment[i:j]
        start = i + 1


def known_charges(q, neutral_default: bool, where: str = "") -> np.ndarray:
    """The total charges ``q`` of frames, NaN (or None) where a frame does not
    give one: an error, or 0 with ``neutral_default``."""
    q = np.array(q, dtype=np.float64)
    missing = np.isnan(q)
    if missing.any() and not neutral_default:
        raise ValueError(f"{where + ': ' if where else ''}{int(missing.sum())} of {missing.size} frames without the "
                         "key charge (the total charge of the cell in e, 0 if neutral), which a model with charge "
                         "needs; charge = {neutral_default = true, ...} takes them as neutral")
    return np.where(missing, 0.0, q)


def _parse_comment(comment: str, natoms: int, energy_key: str = "energy") -> Dict:
    """Parse extended XYZ comment line with strict-mode validation.

    Rules:
      - ``Lattice="ax ay az bx by bz cx cy cz"`` is mandatory (9 floats).
        Every frame is treated as fully periodic; the ``pbc=`` tag is
        ignored (isolated clusters / molecules must be wrapped in a large
        vacuum box by the user before loading).
      - Energy tag name is configurable via ``energy_key`` (default "energy");
        if missing, the frame simply has no energy (handled downstream).
      - ``charge``: the total charge of the cell in e (positive: electrons
        removed), read by models with charge (:func:`known_charges`).
      - ``host_gap``: the band gap (eV) of a frame without defects, and
        ``vbm``: its valence band maximum (eV; the zero of the raw energies);
        read by the same models (:func:`mirap.charge.host_deficit`).
      - ``virial="..."`` and ``stress="..."`` are optional but, when present,
        must have exactly 9 components. If both are given, virial wins.
        stress (eV/A**3) is converted to virial (eV) as
        ``virial = -stress * |det(lattice)|`` — opposite sign convention.
    """
    frame = {}

    lat_str = _find_quoted(comment, "Lattice")
    if lat_str is None:
        raise ValueError(
            "extended-xyz frame is missing mandatory Lattice=\"...\" tag; "
            "comment: " + comment[:160])
    lat_vals = [float(x) for x in lat_str.split()]
    if len(lat_vals) != 9:
        raise ValueError(
            f"Lattice must have exactly 9 components, got {len(lat_vals)}; "
            "comment: " + comment[:160])
    frame["cell"] = np.array(lat_vals).reshape(3, 3)

    e_val = _find_scalar(comment, energy_key)
    if e_val is not None:
        frame["energy"] = float(e_val)

    q_val = _find_scalar(comment, "charge")
    if q_val is not None:
        frame["charge"] = float(q_val)
    for key in ("host_gap", "vbm"):
        val = _find_scalar(comment, key)
        if val is not None:
            frame[key] = float(val)

    # per-frame weight of the training objective (default 1): the frame's
    # energy, force and virial squared errors count w times
    w_val = _find_scalar(comment, "weight")
    if w_val is not None:
        try:
            w = float(w_val)
        except ValueError:
            raise ValueError(f"weight must be a number, got {w_val!r}; "
                             "comment: " + comment[:160]) from None
        if not 0.0 < w <= MAX_FRAME_WEIGHT:
            raise ValueError(f"weight must be in (0, {MAX_FRAME_WEIGHT:g}], got {w_val}; "
                             "comment: " + comment[:160])
        frame["weight"] = w

    vir_str = _find_quoted(comment, "virial")
    if vir_str is not None:
        vir_vals = [float(x) for x in vir_str.split()]
        if len(vir_vals) != 9:
            raise ValueError(
                f"virial must have exactly 9 components, got {len(vir_vals)}; "
                "comment: " + comment[:160])
        frame["virial"] = np.array(vir_vals)
    else:
        stress_str = _find_quoted(comment, "stress")
        if stress_str is not None:
            stress_vals = [float(x) for x in stress_str.split()]
            if len(stress_vals) != 9:
                raise ValueError(
                    f"stress must have exactly 9 components, got "
                    f"{len(stress_vals)}; comment: " + comment[:160])
            volume = abs(float(np.linalg.det(frame["cell"])))
            frame["virial"] = -np.array(stress_vals) * volume

    return frame


# ---------------------------------------------------------------------------
# Neighbor list construction (numpy, CPU — shared by training and prediction)
# ---------------------------------------------------------------------------

def cutoff_pair_table(per_type):
    """``(T, T)`` float64 array of element-pair cutoffs from per-species values:
    ``0.5 * (rc[t1] + rc[t2])``."""
    r = np.asarray(per_type, dtype=np.float64)
    return 0.5 * (r[:, None] + r[None, :])


def pair_cutoff_np(rc, atom_types, pair_i, pair_j):
    """Numpy version of :func:`mirap.common.ops.pair_cutoff`: ``rc`` is a float (returned
    as is) or a ``(T, T)`` table gathered to one cutoff per pair."""
    if np.ndim(rc) == 0:
        return float(rc)
    return np.asarray(rc)[atom_types[pair_i], atom_types[pair_j]]


def wrap_positions(positions, cell):
    """Wrap ``positions`` into the primary cell (fractional coords in [0, 1)).

    Under full PBC the physics is translation-invariant, so every neighbor
    builder works on wrapped coordinates; the wrapped array is also what the
    array datasets (mirap/arraydata.py) store, so their displacement vectors are computed
    from exactly the coordinates the numpy builder used.
    """
    inv_cell = np.linalg.inv(cell)
    frac = positions @ inv_cell
    frac -= np.floor(frac)
    return frac @ cell, inv_cell


def image_repeats(inv_cell, cutoff):
    """Periodic image repeats per lattice direction needed to cover ``cutoff``.

    The perpendicular distance between planes spanned by (b,c), (a,c), (a,b)
    is ``1/|inv_cell[:, i]|`` (columns of inv_cell are the reciprocal
    vectors); using the cell rows would undercount the images of skewed cells.
    """
    return [int(np.ceil(cutoff * np.linalg.norm(inv_cell[:, i])))
            for i in range(3)]


def build_neighbor_list_np(positions, cell, cutoff):
    """Numpy neighbor list (for preprocessing): ``(idx_i, idx_j, rij)``.

    Cell is stored with lattice vectors as ROWS. Input positions may lie
    outside the primary cell; they are wrapped first (see
    :func:`wrap_positions`) so the image estimate covers every neighbor.
    """
    N = positions.shape[0]
    positions, inv_cell = wrap_positions(positions, cell)
    n_rep = image_repeats(inv_cell, cutoff)

    a_r = np.arange(-n_rep[0], n_rep[0] + 1)
    b_r = np.arange(-n_rep[1], n_rep[1] + 1)
    c_r = np.arange(-n_rep[2], n_rep[2] + 1)
    shifts_int = np.stack(np.meshgrid(a_r, b_r, c_r, indexing="ij"),
                          axis=-1).reshape(-1, 3)
    shifts_cart = shifts_int.astype(positions.dtype) @ cell
    S = shifts_cart.shape[0]
    zero_shift = np.all(shifts_int == 0, axis=1)

    if N * N * S < DENSE_CANDIDATES:
        disp = (positions[None, :, None, :] + shifts_cart[None, None, :, :]
                - positions[:, None, None, :])
        dist = np.linalg.norm(disp, axis=-1)
        self_mask = np.eye(N, dtype=bool)[:, :, None] & zero_shift[None, None, :]
        valid = (dist < cutoff) & (dist > 1e-10) & ~self_mask
        idx_i, idx_j, idx_s = np.where(valid)
        return (idx_i.astype(np.int64), idx_j.astype(np.int64),
                disp[idx_i, idx_j, idx_s])

    i, j, s, rij = _binned_pairs(positions, shifts_cart, cutoff)
    keep = ~((i == j) & zero_shift[s])
    i, j, s, rij = i[keep], j[keep], s[keep], rij[keep]
    # pairs in the order (i, j, image) up to 8e6 candidates, (image, i, j) beyond
    order = np.argsort((i * N + j) * S + s if N * N * S < 8_000_000 else (s * N + i) * N + j)
    return i[order], j[order], rij[order]


DENSE_CANDIDATES = 500_000     # (atom, atom, image) triples up to which all are computed at once


def _binned_pairs(positions, shifts, cutoff):
    """(i, j, image, rij) of the pairs within ``cutoff``, unordered and with
    those of an atom with itself left out only at distance zero: the images of
    the atoms near the cell are sorted into cubic bins of half the cutoff, and
    every atom is compared with those in the 5 x 5 x 5 bins around its own.
    ``shifts`` (S, 3): the Cartesian image shifts."""
    N, reach = len(positions), float(cutoff) * (1.0 + 1e-4)       # (rounding in float32)
    lo, hi = positions.min(0).astype(np.float64), positions.max(0).astype(np.float64)
    pj, ps, px = [], [], []
    for s, shift in enumerate(shifts):
        x = positions + shift
        near = np.nonzero(((x > lo - reach) & (x < hi + reach)).all(1))[0]
        pj.append(near)
        ps.append(np.full(len(near), s, dtype=np.int64))
        px.append(x[near])
    gj, gs, gx = np.concatenate(pj), np.concatenate(ps), np.concatenate(px)
    edge = 0.5 * reach
    while True:                                                    # no more than a few bins per image in empty space
        dims = np.floor((hi - lo) / edge).astype(np.int64) + 6
        if dims.prod() <= max(8 * len(gj), 1000):
            break
        edge *= 1.25
    origin = lo - 2.0 * edge

    def bins(x):
        b = np.floor((x - origin) / edge).astype(np.int64)
        return (b[:, 0] * dims[1] + b[:, 1]) * dims[2] + b[:, 2]

    ghost = bins(gx)
    order = np.argsort(ghost, kind="stable")
    gj, gs, gx = gj[order], gs[order], gx[order]
    first = np.concatenate([[0], np.cumsum(np.bincount(ghost, minlength=int(dims.prod())))])
    home, atoms = bins(positions), np.arange(N, dtype=np.int64)
    out = []
    for dx in range(-2, 3):
        for dy in range(-2, 3):
            row = home + (dx * dims[1] + dy) * dims[2]
            start = first[row - 2]                                 # five bins along z are contiguous
            count = first[row + 3] - start
            i = np.repeat(atoms, count)
            k = np.arange(len(i)) + np.repeat(start - (np.cumsum(count) - count), count)
            rij = gx[k] - positions[i]
            dist = np.linalg.norm(rij, axis=-1)
            keep = np.nonzero((dist < cutoff) & (dist > 1e-10))[0]
            k = k[keep]
            out.append((i[keep], gj[k], gs[k], rij[keep]))
    return tuple(np.concatenate(c) for c in zip(*out))


def valid_split_indices(n_frames: int, valid_ratio: float, run_seed: int):
    """Random train/validation split indices.

    Holds out ``max(1, round(r * n))`` frames drawn from a dedicated torch
    generator seeded with ``run_seed``.

    Returns ``(train_idx, valid_idx)`` — both sorted in input-file order.
    """
    import torch
    if run_seed is None:
        raise ValueError("run_seed is required: the split is drawn from it")
    if not 0.0 < valid_ratio < 1.0:
        raise ValueError(f"valid_ratio must be in (0, 1), got {valid_ratio}")
    g = torch.Generator()
    g.manual_seed(run_seed)
    perm = torch.randperm(n_frames, generator=g).tolist()
    n_val = max(1, int(round(valid_ratio * n_frames)))
    if n_val >= n_frames:
        raise ValueError(f"valid_ratio={valid_ratio} leaves no training "
                         f"frames ({n_frames} total)")
    val_set = set(perm[:n_val])
    train_idx = [i for i in range(n_frames) if i not in val_set]
    return train_idx, sorted(val_set)


def _size_class(natoms: int) -> int:
    """Size class of the stratified split: 0 = tiny cells (<= 4 atoms: dimer /
    trimer scans), 1 = small (5-15), 2 = bulk (>= 16)."""
    if natoms <= 4:
        return 0
    return 1 if natoms <= 15 else 2


def stratified_split_indices(metas, valid_ratio: float, run_seed: int, min_stratum: int = 20):
    """Coverage-aware train/validation split.

    Frames are grouped by (element combination, size class). Tiny cells
    (<= 4 atoms) and strata with fewer than ``min_stratum`` frames go entirely
    to training; every other stratum holds out ``valid_ratio`` of its frames.
    A random split by the same seed is used instead when that would leave
    less than half of the requested validation frames.

    ``metas``: (natoms, species) per frame in file order. Returns
    ``(train_idx, valid_idx, stats)``, the index lists sorted in file order."""
    import torch
    if run_seed is None:
        raise ValueError("run_seed is required: the split is drawn from it")
    if not 0.0 < valid_ratio < 1.0:
        raise ValueError(f"valid_ratio must be in (0, 1), got {valid_ratio}")
    strata = {}
    for i, (na, sp) in enumerate(metas):
        strata.setdefault(("-".join(sorted(set(sp))), _size_class(na)), []).append(i)
    g = torch.Generator()
    g.manual_seed(run_seed)
    val, n_rare, n_rare_frames, n_tiny = [], 0, 0, 0
    for key in sorted(strata):
        idxs = strata[key]
        if key[1] == 0:
            n_tiny += len(idxs)
            continue
        if len(idxs) < min_stratum:
            n_rare += 1
            n_rare_frames += len(idxs)
            continue
        perm = torch.randperm(len(idxs), generator=g).tolist()
        n_val = min(max(1, int(round(valid_ratio * len(idxs)))), len(idxs) - 1)
        val.extend(idxs[p] for p in perm[:n_val])
    stats = {"n_strata": len(strata), "n_rare_strata": n_rare,
             "n_rare_frames": n_rare_frames, "n_tiny_frames": n_tiny}
    if len(val) < max(1, int(round(0.5 * valid_ratio * len(metas)))):
        train_idx, val_idx = valid_split_indices(len(metas), valid_ratio, run_seed)
        return train_idx, val_idx, dict(stats, fallback="random")
    val_set = set(val)
    return [i for i in range(len(metas)) if i not in val_set], sorted(val_set), stats
