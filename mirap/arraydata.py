# Copyright 2025 Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""
Array datasets for very large training sets (OMat24: 10⁸ frames, 1.5·10⁹ atoms).

On disk, one directory of flat ``.npy`` arrays (memory-mapped at training
time; nothing per frame is held as Python objects):

    natoms  (F,)   int32       atom count per frame
    offset  (F+1,) int64       first atom of each frame
    pos     (A, 3) float32     Cartesian positions, wrapped into the cell
    types   (A,)   uint8       index into ``meta.json`` "type_names"
    forces  (A, 3) float32     eV/Å
    cell    (F, 3, 3) float32  lattice vectors as rows
    energy  (F,)   float64     eV
    virial  (F, 9) float32     eV, positive under compression (= -stress · V)
    meta.json                  type_names, counts, provenance

and, only when some frame needs them (xyz input with ``weight=`` or missing
labels; :func:`write_xyz_frames`):

    weight  (F,)   float32     the frame's weight in the loss (default 1)
    labels  (F,)   uint8       bit mask of the labels present: 1 energy,
                               2 forces, 4 virial, 8 mforces (default the
                               first three)

and, for frames with magnetic moments (every frame, or none):

    magmoms (A, 3) float32     Bohr magneton
    mforces (A, 3) float32     -dE/dm, eV per Bohr magneton (if some frame
                               has them)

and, only when some frame gives it:

    charge  (F,)   float32     total charge of the cell in e, positive with
                               electrons removed (NaN: not given)
    host    (F, 2) float32     band gap and valence band maximum (eV) of a
                               frame without defects (NaN: not given)

No neighbour lists are stored: :class:`ArrayStore` searches neighbours on
the device per batch (:func:`search_neighbors_flat`, or the Triton kernel of mirap/nbr_kernel.py on CUDA), so host memory
is ~25 B per atom. Batches are built to an atom budget, producing the same batch dictionary as ``StreamDataStore``.
"""

import json
import os
import queue
import threading
from typing import Dict, Iterator, List, Optional, Sequence

import numpy as np
import torch

from .common import ops
from .common.data import cutoff_pair_table, known_charges, wrap_positions
from .common.runtime import ensure_triton_runtime
from .nbr_kernel import HAVE_TRITON, search_neighbors_triton

FIELDS = ("natoms", "offset", "pos", "types", "forces", "cell", "energy", "virial")
OPTIONAL_FIELDS = ("weight", "labels", "charge", "host")
SPIN_FIELDS = ("magmoms", "mforces")
LABEL_ENERGY, LABEL_FORCES, LABEL_VIRIAL, LABEL_MFORCES = 1, 2, 4, 8
ALL_LABELS = LABEL_ENERGY | LABEL_FORCES | LABEL_VIRIAL


def array_files(path: str) -> List[str]:
    """The files of the array directory ``path``."""
    return (["meta.json"] + [f"{k}.npy" for k in FIELDS]
            + [f"{k}.npy" for k in OPTIONAL_FIELDS + SPIN_FIELDS
               if os.path.exists(os.path.join(path, f"{k}.npy"))])


# ---------------------------------------------------------------------------
# Writing

class ArrayWriter:
    """Append frames and write the directory at ``close()``. ``add`` takes
    ``positions, symbols, cell, energy, forces`` and
    either ``virial`` (9, positive under compression) or ``stress`` (ASE, eV/Å³). A label
    given as None is absent from that frame (masked out of the loss and the
    metrics); ``weight`` is the frame's weight in the loss; ``magmoms`` the
    magnetic moments (all frames or none) and ``mforces`` their label;
    ``charge`` the total charge of the cell (e; None: not given); ``host``
    the band gap of a frame without defects and its valence band maximum
    (eV; None: not given)."""

    def __init__(self, out_dir: str, type_names: Sequence[str]):
        self.out_dir = out_dir
        self.type_names = list(type_names)
        self.index = {n: i for i, n in enumerate(self.type_names)}
        self.parts: Dict[str, list] = {k: [] for k in
                                       ("natoms", "pos", "types", "forces",
                                        "cell", "energy", "virial", "weight", "labels",
                                        "magmoms", "mforces", "charge", "host")}

    def add(self, positions, symbols, cell, energy, forces, virial=None,
            stress=None, weight: float = 1.0, magmoms=None, mforces=None, charge: Optional[float] = None,
            host: Sequence = (None, None)):
        if mforces is not None and magmoms is None:
            raise ValueError("a frame with magnetic forces (mforces) but no magnetic moments (magmoms)")
        if (magmoms is None) != (not self.parts["magmoms"]) and self.parts["natoms"]:
            raise ValueError("magnetic moments (magmoms) in some frames only: give them in every frame, "
                             "or in none (0 for an atom without a moment)")
        cell = np.asarray(cell, dtype=np.float64).reshape(3, 3)
        pos, _ = wrap_positions(np.asarray(positions, dtype=np.float64), cell)
        if virial is None and stress is not None:
            vol = abs(np.linalg.det(cell))
            virial = -np.asarray(stress, dtype=np.float64).reshape(3, 3) * vol
        labels = ((LABEL_ENERGY if energy is not None else 0)
                  | (LABEL_FORCES if forces is not None else 0)
                  | (LABEL_VIRIAL if virial is not None else 0)
                  | (LABEL_MFORCES if mforces is not None else 0))
        self.parts["natoms"].append(len(pos))
        self.parts["pos"].append(pos.astype(np.float32))
        self.parts["types"].append(np.array([self.index[s] for s in symbols],
                                            dtype=np.uint8))
        self.parts["forces"].append(np.zeros((len(pos), 3), np.float32) if forces is None
                                    else np.asarray(forces, dtype=np.float32).reshape(-1, 3))
        self.parts["cell"].append(cell.astype(np.float32))
        self.parts["energy"].append(0.0 if energy is None else float(energy))
        self.parts["virial"].append(np.zeros(9, np.float32) if virial is None
                                    else np.asarray(virial, dtype=np.float32).reshape(9))
        self.parts["weight"].append(float(weight))
        self.parts["labels"].append(labels)
        self.parts["charge"].append(np.nan if charge is None else float(charge))
        self.parts["host"].append([np.nan if v is None else float(v) for v in host])
        if magmoms is not None:
            self.parts["magmoms"].append(np.asarray(magmoms, dtype=np.float32).reshape(len(pos), 3))
            self.parts["mforces"].append(np.zeros((len(pos), 3), np.float32) if mforces is None
                                         else np.asarray(mforces, dtype=np.float32).reshape(len(pos), 3))

    def close(self, extra_meta: Optional[Dict] = None):
        os.makedirs(self.out_dir, exist_ok=True)
        natoms = np.asarray(self.parts["natoms"], dtype=np.int32)
        arrays = {
            "natoms": natoms,
            "offset": np.concatenate([[0], np.cumsum(natoms, dtype=np.int64)]),
            "pos": np.concatenate(self.parts["pos"]) if len(natoms) else np.zeros((0, 3), np.float32),
            "types": np.concatenate(self.parts["types"]) if len(natoms) else np.zeros(0, np.uint8),
            "forces": np.concatenate(self.parts["forces"]) if len(natoms) else np.zeros((0, 3), np.float32),
            "cell": np.stack(self.parts["cell"]) if len(natoms) else np.zeros((0, 3, 3), np.float32),
            "energy": np.asarray(self.parts["energy"], dtype=np.float64),
            "virial": np.stack(self.parts["virial"]) if len(natoms) else np.zeros((0, 9), np.float32),
        }
        weight = np.asarray(self.parts["weight"], dtype=np.float32)
        labels = np.asarray(self.parts["labels"], dtype=np.uint8)
        if (weight != 1).any() or (labels != ALL_LABELS).any():
            arrays.update(weight=weight, labels=labels)
        charge = np.asarray(self.parts["charge"], dtype=np.float32)
        if not np.isnan(charge).all():
            arrays["charge"] = charge
        host = np.asarray(self.parts["host"], dtype=np.float32).reshape(-1, 2)
        if not np.isnan(host[:, 0]).all():
            arrays["host"] = host
        if self.parts["magmoms"]:
            arrays["magmoms"] = np.concatenate(self.parts["magmoms"])
            if (labels & LABEL_MFORCES).any():
                arrays["mforces"] = np.concatenate(self.parts["mforces"])
        for k, v in arrays.items():
            np.save(os.path.join(self.out_dir, f"{k}.npy"), v)
        meta = {"type_names": self.type_names, "n_frames": int(len(natoms)),
                "n_atoms": int(natoms.sum())}
        meta.update(extra_meta or {})
        with open(os.path.join(self.out_dir, "meta.json"), "w") as f:
            json.dump(meta, f, indent=1)


def write_xyz_frames(frames: Sequence[Dict], out_dir: str, type_names: Sequence[str],
                     extra_meta: Optional[Dict] = None):
    """Write frames read by :func:`mirap.common.data.read_xyz` as an array
    directory, with their ``weight=`` and missing labels, and their magnetic
    moments and forces when every frame has moments."""
    w = ArrayWriter(out_dir, type_names)
    spin = all("magmoms" in f for f in frames)
    for f in frames:
        w.add(f["positions"], f["species"], f["cell"], f.get("energy"), f.get("forces"),
              virial=f.get("virial"), weight=f.get("weight", 1.0), magmoms=f["magmoms"] if spin else None,
              mforces=f.get("mforces") if spin else None, charge=f.get("charge"),
              host=(f.get("host_gap"), f.get("vbm")))
    w.close(extra_meta)


def merge_array_dirs(parts: Sequence[str], out_dir: str, extra_meta=None):
    """Concatenate several array directories (same type_names) into one,
    streaming through memory-mapped outputs."""
    metas = [json.load(open(os.path.join(p, "meta.json"))) for p in parts]
    names = metas[0]["type_names"]
    bad = [p for p, m in zip(parts, metas) if m["type_names"] != names]
    if bad:
        raise ValueError(f"type_names differ: {bad} against {parts[0]}")
    F = sum(m["n_frames"] for m in metas)
    A = sum(m["n_atoms"] for m in metas)
    os.makedirs(out_dir, exist_ok=True)
    shapes = {"natoms": ((F,), np.int32), "pos": ((A, 3), np.float32),
              "types": ((A,), np.uint8), "forces": ((A, 3), np.float32),
              "cell": ((F, 3, 3), np.float32), "energy": ((F,), np.float64),
              "virial": ((F, 9), np.float32)}
    per_atom = ["pos", "types", "forces"]
    for k in SPIN_FIELDS:
        have = [os.path.exists(os.path.join(p, f"{k}.npy")) for p in parts]
        if k == "magmoms" and any(have) and not all(have):
            raise ValueError("magmoms in some parts only")
        if any(have):
            shapes[k] = ((A, 3), np.float32)
            per_atom.append(k)
    out = {k: np.lib.format.open_memmap(os.path.join(out_dir, f"{k}.npy"), "w+",
                                        dtype=dt, shape=sh)
           for k, (sh, dt) in shapes.items()}
    f0 = a0 = 0
    for p, m in zip(parts, metas):
        nf, na = m["n_frames"], m["n_atoms"]
        for k in ("natoms", "cell", "energy", "virial"):
            out[k][f0:f0 + nf] = np.load(os.path.join(p, f"{k}.npy"), mmap_mode="r")
        for k in per_atom:
            f = os.path.join(p, f"{k}.npy")
            if os.path.exists(f):                     # (a part without mforces: zeros, not labelled)
                out[k][a0:a0 + na] = np.load(f, mmap_mode="r")
        f0 += nf
        a0 += na
    natoms = np.asarray(out["natoms"])
    np.save(os.path.join(out_dir, "offset.npy"),
            np.concatenate([[0], np.cumsum(natoms, dtype=np.int64)]))
    for v in out.values():
        v.flush()
    # the optional per-frame fields, when any part has them
    for k, default, dt in (("weight", 1.0, np.float32), ("labels", ALL_LABELS, np.uint8),
                           ("charge", np.nan, np.float32), ("host", (np.nan, np.nan), np.float32)):
        if any(os.path.exists(os.path.join(p, f"{k}.npy")) for p in parts):
            np.save(os.path.join(out_dir, f"{k}.npy"), np.concatenate([
                np.load(os.path.join(p, f"{k}.npy")) if os.path.exists(os.path.join(p, f"{k}.npy"))
                else np.full((m["n_frames"], *np.shape(default)), default, dt) for p, m in zip(parts, metas)]).astype(dt))
    meta = {"type_names": names, "n_frames": F, "n_atoms": A,
            "parts": [os.path.abspath(p) for p in parts]}
    meta.update(extra_meta or {})
    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1)


# ---------------------------------------------------------------------------
# Neighbour search

def image_repeats(cells: np.ndarray, rc: float) -> np.ndarray:
    """(B, 3) periodic image repeats per frame and lattice direction: the
    plane spacing along direction k is 1 / |column k of cell⁻¹|."""
    inv = np.linalg.inv(np.asarray(cells, dtype=np.float64))
    return np.ceil(rc * np.linalg.norm(inv, axis=1)).astype(np.int64)


def search_neighbors_flat(pos, cells, nat, off, nrep, rc: float,
                          max_candidates: int = 1 << 23):
    """All pairs within ``rc`` of a batch of small periodic frames.

    Brute force over (atom i, image, atom j) candidates, enumerated as one
    flat index per chunk of atoms — no per-frame Python loop and no host
    synchronisation except the final ``nonzero``: every size is known on
    the host from ``nat`` and ``nrep`` (:func:`image_repeats`).

    ``pos`` (N, 3) wrapped positions and ``cells`` (B, 3, 3) (rows =
    lattice vectors) on the device; ``nat``, ``off`` (B,) and ``nrep``
    (B, 3) host integer arrays. Returns ``(pair_i, pair_j, rij, d)`` with
    ``rij = r_j + shift - r_i``, pairs ordered by ``i``.
    """
    dev, dt = pos.device, pos.dtype
    nat = np.asarray(nat, dtype=np.int64)
    off = np.asarray(off, dtype=np.int64)
    nrep = np.asarray(nrep, dtype=np.int64)
    dims = 2 * nrep + 1
    cand = np.repeat(nat * dims.prod(1), nat)             # candidates per atom
    cum = np.concatenate([[0], np.cumsum(cand)])
    frame_t = torch.from_numpy(np.repeat(np.arange(len(nat)), nat)).to(dev)
    nat_t = torch.from_numpy(nat).to(dev)
    off_t = torch.from_numpy(off).to(dev)
    nrep_t = torch.from_numpy(nrep).to(dev)
    dims_t = torch.from_numpy(dims).to(dev)
    cand_t = torch.from_numpy(cand).to(dev)
    start_t = torch.from_numpy(cum[:-1]).to(dev)
    rc2 = float(rc) * float(rc)
    out_i, out_j, out_r = [], [], []
    a0, N = 0, len(cand)
    while a0 < N:
        # atoms [a0, a1) with at most max_candidates candidates (at least one atom)
        a1 = max(a0 + 1, int(np.searchsorted(cum, cum[a0] + max_candidates, "right")) - 1)
        a1 = min(a1, N)
        C = int(cum[a1] - cum[a0])
        atoms = torch.arange(a0, a1, device=dev)
        ii = torch.repeat_interleave(atoms, cand_t[a0:a1], output_size=C)
        c = torch.arange(C, device=dev) + (cum[a0] - start_t[ii])
        f = frame_t[ii]
        n = nat_t[f]
        jl = c % n
        s = c // n
        d2, d3 = dims_t[f, 1], dims_t[f, 2]
        s3 = s % d3 - nrep_t[f, 2]
        s2 = (s // d3) % d2 - nrep_t[f, 1]
        s1 = s // (d3 * d2) - nrep_t[f, 0]
        j = off_t[f] + jl
        cf = cells[f]                                          # (C, 3, 3)
        shift = (s1.to(dt).unsqueeze(-1) * cf[:, 0] + s2.to(dt).unsqueeze(-1) * cf[:, 1]
                 + s3.to(dt).unsqueeze(-1) * cf[:, 2])
        rij = pos[j] + shift - pos[ii]
        dd = (rij * rij).sum(-1)
        keep = (dd < rc2) & (dd > 1e-20)
        keep &= ~((jl == ii - off_t[f]) & (s1 == 0) & (s2 == 0) & (s3 == 0))
        k = keep.nonzero().squeeze(1)
        out_i.append(ii[k])
        out_j.append(j[k])
        out_r.append(rij[k])
        a0 = a1
    pi, pj, rij = torch.cat(out_i), torch.cat(out_j), torch.cat(out_r)
    return pi, pj, rij, torch.linalg.vector_norm(rij, dim=-1)


# ---------------------------------------------------------------------------
# Reading / batching

class ArrayStore:
    """Batches from an array directory with on-device neighbour search.

    ``type_names`` of the model may differ from the file's: types are
    remapped by name (an element missing from the model raises).
    """

    def __init__(self, path: str, device, dtype, cfg, max_frames: int = 0,
                 seed: int = 0, in_memory: bool = False, frames=None):
        meta = json.load(open(os.path.join(path, "meta.json")))
        mode = None if in_memory else "r"
        a = {k: np.load(os.path.join(path, f"{k}.npy"), mmap_mode=mode) for k in FIELDS}
        for k in OPTIONAL_FIELDS:                 # per-frame weights / labels
            f = os.path.join(path, f"{k}.npy")
            if os.path.exists(f):
                a[k] = np.load(f)
        self.charge = getattr(cfg, "charge", None) is not None
        self.spin = getattr(cfg, "spin", None) is not None
        if self.spin:
            for k in SPIN_FIELDS:
                f = os.path.join(path, f"{k}.npy")
                if os.path.exists(f):
                    a[k] = np.load(f, mmap_mode=mode)
            if "magmoms" not in a:
                raise ValueError(f"{path}: a model with spin needs the magnetic moments of every frame "
                                 "(the column magmoms of the xyz file)")
        remap = np.array([cfg.type_names.index(n) if n in cfg.type_names else 255
                          for n in meta["type_names"]] + [255] * (256 - len(meta["type_names"])),
                         dtype=np.uint8)
        self.path, self.a, self.remap = path, a, remap
        self.T = len(cfg.type_names)
        self.device, self.dtype = torch.device(device), dtype
        # the frames of the store (default all; a part of the file for a
        # split), then a random sample of max_frames of them
        self.frames = np.arange(meta["n_frames"]) if frames is None else np.asarray(frames)
        if max_frames and max_frames < len(self.frames):
            rng = np.random.default_rng(seed)
            self.frames = np.sort(rng.choice(self.frames, max_frames, replace=False))
        self.n = len(self.frames)
        self.natoms_all = np.asarray(a["natoms"])
        if self.charge:
            self.charges = known_charges(a["charge"] if "charge" in a else np.full(meta["n_frames"], np.nan),
                                         cfg.charge.get("neutral_default", False), path)
        self.rc_r = (max(cfg.cutoff_radial_per_type) if cfg.cutoff_radial_per_type
                     else cfg.cutoff_radial)
        self.rc_a = (max(cfg.cutoff_angular_per_type) if cfg.cutoff_angular_per_type
                     else cfg.cutoff_angular)
        self.rc_r_tab = self.rc_a_tab = None
        if cfg.cutoff_radial_per_type:
            self.rc_r_tab = torch.tensor(cutoff_pair_table(cfg.cutoff_radial_per_type),
                                         dtype=dtype, device=self.device)
            self.rc_a_tab = torch.tensor(cutoff_pair_table(cfg.cutoff_angular_per_type),
                                         dtype=dtype, device=self.device)
        self._pin = self.device.type == "cuda"

    # -- batch index lists ---------------------------------------------------
    def batch_lists(self, batch_atoms: int = 0, batch_size: int = 0,
                    rng: Optional[np.random.Generator] = None,
                    weighted: bool = False) -> List[np.ndarray]:
        """Frame-index lists: ``batch_atoms`` (atom budget per batch) or a
        fixed ``batch_size`` of frames; shuffled when ``rng`` is given.
        ``weighted`` asks for the frames of a training epoch (see
        :class:`ArrayMix`); a single dataset has every frame once either way."""
        order = self.frames if rng is None else rng.permutation(self.frames)
        return self._cut(order, batch_atoms, batch_size)

    def _cut(self, order: np.ndarray, batch_atoms: int, batch_size: int) -> List[np.ndarray]:
        if batch_size:
            return [order[s:s + batch_size] for s in range(0, len(order), batch_size)]
        nat = self.natoms_all[order]
        cum = np.cumsum(nat)
        cuts = np.searchsorted(cum, np.arange(batch_atoms, cum[-1] + batch_atoms, batch_atoms))
        cuts = np.unique(np.concatenate([[0], np.minimum(cuts + 1, len(order))]))
        return [order[a:b] for a, b in zip(cuts[:-1], cuts[1:]) if b > a]

    # -- collate -------------------------------------------------------------
    def _gather(self, idx: np.ndarray) -> Dict:
        """The raw arrays of the frames ``idx`` (sorted: sequential mmap
        reads), with the types remapped to the model's."""
        a = self.a
        nat = self.natoms_all[idx].astype(np.int64)
        start = np.asarray(a["offset"][idx], dtype=np.int64)
        loc = np.concatenate([[0], np.cumsum(nat)])
        atom_idx = np.repeat(start - loc[:-1], nat) + np.arange(int(loc[-1]))
        types = self.remap[np.asarray(a["types"][atom_idx])]
        if (types == 255).any():
            raise ValueError("frame contains an element missing from the model")
        g = {"nat": nat, "types": types, "pos": a["pos"][atom_idx],
             "forces": a["forces"][atom_idx],
             "cells": np.asarray(a["cell"][idx], dtype=np.float64),
             "energy": a["energy"][idx], "virial": a["virial"][idx]}
        if "weight" in a:
            g["weight"] = a["weight"][idx]
        if "labels" in a:
            lab = a["labels"][idx]
            g["energy_mask"] = (lab & LABEL_ENERGY) > 0
            g["virial_mask"] = (lab & LABEL_VIRIAL) > 0
            g["force_mask"] = np.repeat((lab & LABEL_FORCES) > 0, nat)
        if self.charge:
            g["charge"] = self.charges[idx]
            g["host"] = a["host"][idx] if "host" in a else np.full((len(idx), 2), np.nan, dtype=np.float32)
        if self.spin:
            g["magmoms"] = a["magmoms"][atom_idx]
            has = "mforces" in a                      # (then the labels are there too)
            g["mforces"] = a["mforces"][atom_idx] if has else np.zeros_like(g["magmoms"])
            g["mforce_mask"] = (np.repeat((lab & LABEL_MFORCES) > 0, nat) if has
                                else np.zeros(len(atom_idx), bool))
        return g

    def _build(self, g: Dict) -> Dict:
        """The host half of a batch from :meth:`_gather`'s arrays."""
        nat = g["nat"]
        ns = len(nat)
        loc = np.concatenate([[0], np.cumsum(nat)])
        np_dt = np.float32 if self.dtype == torch.float32 else np.float64

        def t(x):
            x = torch.from_numpy(np.ascontiguousarray(x))
            return x.pin_memory() if self._pin else x
        cells = g["cells"]
        nrep = image_repeats(cells, max(self.rc_r, self.rc_a))
        # the neighbour kernel's integer inputs, uploaded as one array
        meta = np.concatenate([np.repeat(np.arange(ns), nat), nat, loc[:-1],
                               nrep.reshape(-1)]).astype(np.int32)
        out = {
            "N": int(loc[-1]), "num_structures": ns, "nat": nat, "off": loc[:-1],
            "nrep": nrep, "nbr_meta": t(meta),
            "positions": t(np.asarray(g["pos"], dtype=np_dt)),
            "cells": t(cells.astype(np_dt)),
            "volumes": t(np.abs(np.linalg.det(cells)).astype(np_dt)),
            "atom_types": t(g["types"].astype(np.int64)),
            "forces": t(np.asarray(g["forces"], dtype=np_dt)),
            "energy": t(np.asarray(g["energy"], dtype=np_dt)),
            "virial": t(np.asarray(g["virial"], dtype=np_dt)),
            "natoms": t(nat.astype(np_dt)),
            "struct_idx": t(np.repeat(np.arange(ns), nat)),
        }
        if "weight" in g:
            out["weight"] = t(np.asarray(g["weight"], dtype=np_dt))
        if "charge" in g:
            out["charge"] = t(np.asarray(g["charge"], dtype=np_dt))
            out["host"] = t(np.asarray(g["host"], dtype=np_dt))
        if "magmoms" in g:
            out.update(magmoms=t(np.asarray(g["magmoms"], dtype=np_dt)),
                       mforces=t(np.asarray(g["mforces"], dtype=np_dt)), mforce_mask=t(g["mforce_mask"]))
        if "energy_mask" in g:                    # missing labels (or an ArrayMix set's)
            for k in ("energy_mask", "virial_mask", "force_mask"):
                out[k] = t(g[k])
            # host flags: the loss skips a term without labels in the batch
            out["has_e"] = bool(g["energy_mask"].any())
            out["has_f"] = bool(g["force_mask"].any())
            out["has_v"] = bool(g["virial_mask"].any())
        return out

    def _assemble_cpu(self, idx: np.ndarray) -> Dict:
        return self._build(self._gather(np.sort(np.asarray(idx))))

    def _finalize(self, s: Dict) -> Dict:
        dev = self.device
        b = {k: (v.to(dev, non_blocking=True) if torch.is_tensor(v) else v)
             for k, v in s.items()}
        ns = b["num_structures"]
        if "weight" not in b:
            b["weight"] = torch.ones(ns, dtype=self.dtype, device=dev)
        if "energy_mask" not in b:
            b["energy_mask"] = torch.ones(ns, dtype=torch.bool, device=dev)
            b["virial_mask"] = torch.ones(ns, dtype=torch.bool, device=dev)
            b["force_mask"] = torch.ones(b["N"], dtype=torch.bool, device=dev)
        for k in ("has_e", "has_f", "has_v"):
            b.setdefault(k, True)
        rc = max(self.rc_r, self.rc_a)
        if dev.type == "cuda" and HAVE_TRITON and ensure_triton_runtime(dev):
            pi, pj, rij, d = search_neighbors_triton(
                b["positions"], b["cells"], b.pop("nbr_meta"), ns, rc)
        else:
            b.pop("nbr_meta")
            pi, pj, rij, d = search_neighbors_flat(
                b["positions"], b["cells"], s["nat"], s["off"], s["nrep"], rc)
        at = b["atom_types"]
        rc_r = self.rc_r if self.rc_r_tab is None else ops.pair_cutoff(self.rc_r_tab, at, pi, pj)
        rc_a = self.rc_a if self.rc_a_tab is None else ops.pair_cutoff(self.rc_a_tab, at, pi, pj)
        mr, ma = d < rc_r, d < rc_a
        b["pair_i_rad"], b["pair_j_rad"], b["rij_rad"] = pi[mr], pj[mr], rij[mr]
        b["pair_i_ang"], b["pair_j_ang"], b["rij_ang"] = pi[ma], pj[ma], rij[ma]
        return b

    def collate(self, idx) -> Dict:
        return self._finalize(self._assemble_cpu(np.asarray(idx)))

    def iterate(self, lists: Sequence[np.ndarray]) -> Iterator[Dict]:
        """Collated batches, prepared ahead in a thread. On CUDA the thread
        also runs the upload and the neighbour search, on its own stream, so
        both overlap the training step."""
        q: "queue.Queue" = queue.Queue(maxsize=2)
        stop = threading.Event()
        side = torch.cuda.Stream(self.device) if self.device.type == "cuda" else None

        def work():
            try:
                for idx in lists:
                    if stop.is_set():
                        return
                    s = self._assemble_cpu(idx)
                    if side is None:
                        q.put(("ok", (s, None)))
                        continue
                    with torch.cuda.stream(side):
                        b = self._finalize(s)
                        ev = torch.cuda.Event()
                        ev.record(side)
                    q.put(("ok", (b, ev)))
            except BaseException as e:            # surface in the consumer
                q.put(("err", e))
                return
            q.put(("done", None))
        th = threading.Thread(target=work, daemon=True)
        th.start()
        try:
            while True:
                tag, payload = q.get()
                if tag == "done":
                    break
                if tag == "err":
                    raise payload
                b, ev = payload
                if ev is None:
                    yield self._finalize(b)
                    continue
                cur = torch.cuda.current_stream(self.device)
                cur.wait_event(ev)
                for v in b.values():
                    # memory made on the side stream is used on this one
                    if torch.is_tensor(v) and v.is_cuda:
                        v.record_stream(cur)
                yield b
        finally:
            stop.set()
            while not q.empty():
                q.get_nowait()
            th.join(timeout=5.0)

    # -- statistics for initialisation --------------------------------------
    def spin_range(self, chunk: int = 4096) -> List[float]:
        """The largest magnetic moment |m| (Bohr magneton) of every element of the model in
        the frames of the store; 0 for an element without a moment (or without atoms)."""
        top = np.zeros(self.T)
        for s in range(0, self.n, chunk):
            g = self._gather(self.frames[s:s + chunk])
            np.maximum.at(top, g["types"], np.linalg.norm(np.asarray(g["magmoms"], dtype=np.float64), axis=1))
        return [float(x) for x in top]

    def host_gap(self) -> float:
        """The largest band gap of the frames without defects (eV; 0: none given)."""
        gap = np.asarray(self.a["host"][self.frames, 0]) if "host" in self.a else np.zeros(0)
        gap = gap[~np.isnan(gap)]
        return float(gap.max()) if len(gap) else 0.0

    def composition_energy(self, max_frames: int = 1_000_000, seed: int = 0, charge: bool = False):
        """(counts (M, T), energies (M,)) for the per-element reference-energy
        least squares, on at most ``max_frames`` frames. ``charge``: two more
        columns, the positive and the negative charge of the frame."""
        rng = np.random.default_rng(seed)
        fr = self.frames if self.n <= max_frames else np.sort(rng.choice(self.frames, max_frames, replace=False))
        if "labels" in self.a:                    # frames with an energy only
            fr = fr[(self.a["labels"][fr] & LABEL_ENERGY) > 0]
        nat = self.natoms_all[fr].astype(np.int64)
        start = np.asarray(self.a["offset"][fr], dtype=np.int64)
        loc = np.concatenate([[0], np.cumsum(nat)])
        atom_idx = np.repeat(start - loc[:-1], nat) + np.arange(int(nat.sum()))
        types = self.remap[np.asarray(self.a["types"][atom_idx])].astype(np.int64)
        fid = np.repeat(np.arange(len(fr)), nat)
        counts = np.bincount(fid * self.T + types, minlength=len(fr) * self.T)
        counts = counts.reshape(len(fr), self.T).astype(np.float64)
        if charge:
            q = self.charges[fr]
            counts = np.column_stack([counts, np.maximum(q, 0.0), np.maximum(-q, 0.0)])
        return counts, np.asarray(self.a["energy"][fr], dtype=np.float64)


# ---------------------------------------------------------------------------
# Several datasets

SET_KEYS = ("path", "weight", "energy", "forces", "stress")


def normalize_set(s) -> Dict:
    """A training-set entry: a path, or a dict with ``path`` and optionally
    ``weight`` (default 1) and the label switches ``energy`` / ``forces`` /
    ``stress`` (default true)."""
    s = {"path": s} if isinstance(s, str) else dict(s)
    unknown = set(s) - set(SET_KEYS)
    if unknown or "path" not in s:
        raise ValueError(f"training set {s}: needs 'path', unknown keys {sorted(unknown)}")
    out = {"path": s["path"], "weight": float(s.get("weight", 1.0)),
           "energy": bool(s.get("energy", True)), "forces": bool(s.get("forces", True)),
           "stress": bool(s.get("stress", True))}
    if not out["weight"] > 0:
        raise ValueError(f"training set {s['path']}: weight must be > 0")
    return out


class ArrayMix(ArrayStore):
    """Several array datasets behind one :class:`ArrayStore` interface, for
    fine-tuning on a mix (MPtrj + sAlex, optionally an OMat24 replay).

    ``sets`` are :func:`normalize_set` entries:

    - ``weight``: frames drawn per training epoch = weight × the set's
      frames. A fraction draws a fresh random subset every epoch (0.02 of
      OMat24 = 2 M frames), 2 takes every frame twice. Evaluation lists
      (``weighted=False``) hold every frame once.
    - ``energy`` / ``forces`` / ``stress`` false: that label of the set is
      masked out of the loss, the metrics and the energy-reference fits
      (e.g. the energies of a replay set computed with other
      pseudopotentials).

    Frame ids are global: frame i of set k is ``base[k] + i``.
    ``max_frames`` samples that many frames in all, split over the sets in
    proportion to their share of an epoch (weight × frames).
    ``in_memory``: one flag for all sets, or one per set."""

    def __init__(self, sets: Sequence, device, dtype, cfg, max_frames: int = 0,
                 seed: int = 0, in_memory=False):
        self.sets = [normalize_set(s) for s in sets]
        self.charge = getattr(cfg, "charge", None) is not None
        if not self.sets:
            raise ValueError("no training sets")
        n_full = [json.load(open(os.path.join(s["path"], "meta.json")))["n_frames"]
                  for s in self.sets]
        self.weights = np.array([s["weight"] for s in self.sets])
        share = self.weights * np.asarray(n_full, dtype=np.float64)
        share = share / share.sum()
        mem = in_memory if isinstance(in_memory, (list, tuple)) else [in_memory] * len(self.sets)
        self.parts = [
            ArrayStore(s["path"], device, dtype, cfg,
                       max_frames=max(1, int(round(max_frames * f))) if max_frames else 0,
                       seed=seed + 7919 * k, in_memory=m)
            for k, (s, f, m) in enumerate(zip(self.sets, share, mem))]
        self.base = np.concatenate([[0], np.cumsum(n_full)]).astype(np.int64)
        self.natoms_all = np.concatenate([np.asarray(p.natoms_all) for p in self.parts])
        self.frames = np.concatenate([p.frames + b for p, b in zip(self.parts, self.base)])
        self.n = len(self.frames)
        self.seed = seed
        self.path = [s["path"] for s in self.sets]
        p0 = self.parts[0]
        self.T, self.device, self.dtype, self._pin = p0.T, p0.device, p0.dtype, p0._pin
        self.rc_r, self.rc_a = p0.rc_r, p0.rc_a
        self.rc_r_tab, self.rc_a_tab = p0.rc_r_tab, p0.rc_a_tab

    def spin_range(self, chunk: int = 4096) -> List[float]:
        return [max(m) for m in zip(*(p.spin_range(chunk) for p in self.parts))]

    def batch_lists(self, batch_atoms: int = 0, batch_size: int = 0,
                    rng: Optional[np.random.Generator] = None,
                    weighted: bool = False) -> List[np.ndarray]:
        """``weighted``: the frames of one training epoch, drawn at the
        sets' weights (with ``rng``; without, a fixed draw in order, to
        count the steps of an epoch). Otherwise every frame once."""
        if not weighted:
            order = self.frames if rng is None else rng.permutation(self.frames)
            return self._cut(order, batch_atoms, batch_size)
        r = rng if rng is not None else np.random.default_rng(self.seed + 3)
        picks = []
        for p, b, w in zip(self.parts, self.base, self.weights):
            whole = int(w)
            picks += [p.frames + b] * whole
            k = int(round((w - whole) * p.n))
            if k:
                picks.append(np.sort(r.choice(p.frames, k, replace=False)) + b)
        order = np.concatenate(picks)
        if rng is not None:
            order = rng.permutation(order)
        return self._cut(order, batch_atoms, batch_size)

    def _gather(self, idx: np.ndarray) -> Dict:
        part = np.searchsorted(self.base, idx, side="right") - 1
        gs = []
        for k in np.unique(part):                  # idx is sorted: sets in order
            local = idx[part == k] - self.base[k]
            g = self.parts[k]._gather(local)
            s = self.sets[k]
            n, na = len(local), int(g["nat"].sum())
            # the set's label switches, combined with the frames' own labels
            g["energy_mask"] = g.get("energy_mask", np.ones(n, bool)) & s["energy"]
            g["virial_mask"] = g.get("virial_mask", np.ones(n, bool)) & s["stress"]
            g["force_mask"] = g.get("force_mask", np.ones(na, bool)) & s["forces"]
            g.setdefault("weight", np.ones(n, np.float32))
            gs.append(g)
        if len(gs) == 1:
            return gs[0]
        return {key: np.concatenate([g[key] for g in gs]) for key in gs[0]}

    def host_gap(self) -> float:
        return max(p.host_gap() for p in self.parts)

    def composition_energy(self, max_frames: int = 1_000_000, seed: int = 0, charge: bool = False):
        """As :meth:`ArrayStore.composition_energy`, over the sets with
        energies, sampled in proportion to their share of an epoch."""
        use = [k for k, s in enumerate(self.sets) if s["energy"]]
        if not use:
            return np.zeros((0, self.T + 2 * charge)), np.zeros(0)
        share = np.array([self.weights[k] * self.parts[k].n for k in use], dtype=np.float64)
        share /= share.sum()
        out = [self.parts[k].composition_energy(max(1, int(round(max_frames * f))), seed, charge)
               for k, f in zip(use, share)]
        return np.concatenate([o[0] for o in out]), np.concatenate([o[1] for o in out])
