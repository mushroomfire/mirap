# Copyright 2025 Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""The data path for XYZ data: the parallel neighbour-list preprocessing, the
streamed frame store with its collation, and the batched device neighbour
search."""

import os
import torch
import numpy as np
from typing import List, Dict
from .data import build_neighbor_list_np, cutoff_pair_table, known_charges, pair_cutoff_np


def search_neighbors_batched(pos, cell_b, nat, off, rc, dtype):
    """Batched brute-force neighbor search on the device (the numpy
    builder's algorithm, vectorised over frames).

    ``pos`` (Ntot, 3) wrapped positions of the batch, ``cell_b`` (B, 3, 3),
    ``nat`` / ``off`` per-frame atom counts / offsets (host ints).
    Frames are grouped by size (padding waste bounded by a memory
    budget); the pair order returned is frame-major, then (i, j, image)
    — identical to the host builder's order. Returns
    ``(pair_i, pair_j, rij, d)`` for all pairs within ``rc``;
    ``rij`` in ``dtype``.
    """
    dev = pos.device
    B = len(nat)
    inv = torch.linalg.inv(cell_b)                                # (B, 3, 3)
    # image repeats per frame and direction (as image_repeats(): the
    # perpendicular plane distance is 1/|inv[:, i]|)
    nrep = torch.ceil(rc * torch.linalg.norm(inv, dim=1)).to(torch.long)   # (B, 3)
    nrep_h = nrep.cpu().numpy()
    nat_a = np.asarray(nat); off_a = np.asarray(off)
    order = np.argsort(nat_a, kind="stable")
    budget = 16_000_000 if dev.type != "cpu" else 2_000_000
    pis, pjs, rijs, fids = [], [], [], []
    k = 0
    while k < B:
        # group of consecutive (size-sorted) frames within the budget
        g = [order[k]]; k += 1
        while k < B:
            cand = g + [order[k]]
            nmax = int(nat_a[cand].max())
            srep = (2 * nrep_h[cand].max(axis=0) + 1).prod()
            if len(cand) * nmax * nmax * srep > budget:
                break
            g = cand; k += 1
        g = np.asarray(g)
        nmax = int(nat_a[g].max())
        rmax = nrep_h[g].max(axis=0)
        ranges = [torch.arange(-int(r), int(r) + 1, device=dev) for r in rmax]
        shifts_int = torch.stack(torch.meshgrid(*ranges, indexing="ij"),
                                 dim=-1).reshape(-1, 3)             # (S, 3)
        zero_shift = (shifts_int == 0).all(dim=1)
        g_t = torch.as_tensor(g, device=dev)
        cells = cell_b[g_t]                                          # (G, 3, 3)
        sc = torch.matmul(shifts_int.to(dtype), cells)               # (G, S, 3)
        # padded positions (G, nmax, 3)
        ar = torch.arange(nmax, device=dev)
        nat_g = torch.as_tensor(nat_a[g], device=dev)
        off_g = torch.as_tensor(off_a[g], device=dev)
        amask = ar.unsqueeze(0) < nat_g.unsqueeze(1)                 # (G, nmax)
        gidx = (off_g.unsqueeze(1) + ar.unsqueeze(0)).clamp_(max=pos.shape[0] - 1)
        gidx = torch.where(amask, gidx, torch.zeros_like(gidx))
        pp = pos[gidx]                                               # (G, nmax, 3)
        disp = (pp[:, None, :, None, :] + sc[:, None, None, :, :]
                - pp[:, :, None, None, :])                           # (G, N, N, S, 3)
        dist = torch.linalg.norm(disp, dim=-1)
        valid = (dist < rc) & (dist > 1e-10)
        valid &= amask[:, :, None, None] & amask[:, None, :, None]
        self_pair = torch.eye(nmax, dtype=torch.bool, device=dev)[None, :, :, None] \
            & zero_shift[None, None, None, :]
        valid &= ~self_pair
        nz = valid.nonzero()                                         # (P, 4): g, i, j, s
        if nz.shape[0] == 0:
            continue
        gg, ii, jj, ss = nz.unbind(1)
        pis.append(off_g[gg] + ii); pjs.append(off_g[gg] + jj)
        rijs.append(disp[gg, ii, jj, ss]); fids.append(g_t[gg])
    if not pis:
        z = torch.zeros(0, dtype=torch.long, device=dev)
        return z, z.clone(), torch.zeros(0, 3, dtype=dtype, device=dev), \
            torch.zeros(0, dtype=dtype, device=dev)
    pi = torch.cat(pis); pj = torch.cat(pjs); rij = torch.cat(rijs)
    fid = torch.cat(fids)
    # restore batch frame order (pairs were produced size-sorted)
    _, perm = torch.sort(fid, stable=True)
    pi, pj, rij = pi[perm], pj[perm], rij[perm]
    return pi, pj, rij, torch.linalg.norm(rij, dim=-1)


class StreamDataStore:
    """The frame store of XYZ frames (calculators, prediction, tests):
    host-resident, device memory scales with the batch size only.

    Every per-structure array stays in host memory. ``collate(indices)``
    assembles the requested frames on the CPU and copies just that batch to
    the device (via a pinned staging copy so the H2D transfer is async). The
    background-prefetch iteration in ``iter_collated`` plus the pinned async
    copies hide the streaming work behind the device compute.
    """

    def __init__(self, structures: List[Dict], device: torch.device,
                 dtype: torch.dtype):
        """Build the store from preprocessed ``structures``.

        The per-frame pair / geometry arrays are MOVED into the store's
        concatenated tensors (popped from the dicts one frame at a time),
        so the peak host memory is one copy of the data, not two. Callers
        that still need those per-frame arrays must pass a copy.
        """
        self.device = device
        self.dtype = dtype
        self.n = len(structures)
        self._pin = device.type == "cuda"

        self.natoms = [int(s["natoms"]) for s in structures]
        self._nat = np.asarray(self.natoms, dtype=np.int64)
        self._nat_cum = np.concatenate([[0], np.cumsum(self._nat)])

        # One concatenated CPU tensor per field (frame order); collate
        # slices them via the cumulative offsets above.
        self._at_all = torch.from_numpy(
            np.concatenate([s["atom_types"] for s in structures]))
        self._init_pairs(structures)

        self.energy = [float(s["energy"]) if "energy" in s else 0.0
                       for s in structures]
        self.has_energy_flag = ["energy" in s for s in structures]
        self.has_forces_flag = ["forces" in s for s in structures]
        self.has_virial_flag = ["virial" in s for s in structures]
        # per-frame weight of the training objective (weight= in the xyz,
        # default 1; see data._parse_comment). Reported errors are unweighted.
        self.weight = [float(s.get("weight", 1.0)) for s in structures]

        np_dtype = np.float32 if dtype == torch.float32 else np.float64
        f_parts = []
        for s in structures:
            if "forces" in s:
                f_parts.append(np.asarray(s["forces"]).reshape(-1, 3))
            else:
                f_parts.append(np.zeros((s["natoms"], 3), dtype=np_dtype))
        self._f_all = torch.from_numpy(
            np.concatenate(f_parts).astype(np_dtype, copy=False))

        # the magnetic moments (every frame, or none: a model with spin asks
        # for them) and the magnetic forces, a label of their own
        with_m = [s["natoms"] for s in structures if "magmoms" in s]
        self.has_magmoms = len(with_m) == self.n and self.n > 0
        self._m_all = self._mf_all = None
        if self.has_magmoms:
            self._m_all = torch.from_numpy(np.concatenate(
                [np.asarray(s["magmoms"]).reshape(-1, 3) for s in structures]).astype(np_dtype, copy=False))
            self._mf_flag_t = torch.tensor(["mforces" in s for s in structures], dtype=torch.bool)
            self._mf_all = torch.from_numpy(np.concatenate(
                [np.asarray(s["mforces"]).reshape(-1, 3) if "mforces" in s
                 else np.zeros((s["natoms"], 3)) for s in structures]).astype(np_dtype, copy=False))

        # a model with charge: the total charges, positions and cells
        self.has_charge = self.n > 0 and all("charge" in s for s in structures)      # (all or none)
        if self.has_charge:
            self._q_t = torch.tensor([s["charge"] for s in structures], dtype=dtype)
            self._x_all = torch.from_numpy(np.concatenate([s["positions"] for s in structures])).to(dtype)
            self._c_all = torch.from_numpy(np.stack([s["cell"] for s in structures])).to(dtype)

        v_parts = []
        for s in structures:
            if "virial" in s:
                v = np.asarray(s["virial"]).reshape(-1)
                if v.shape[0] == 6:
                    v_parts.append(np.array([v[0], v[3], v[5],
                                             v[3], v[1], v[4],
                                             v[5], v[4], v[2]]))
                else:
                    v_parts.append(v[:9])
            else:
                v_parts.append(np.zeros(9))
        self._v_all = torch.from_numpy(
            np.stack(v_parts).astype(np_dtype, copy=False))

        vol_cat = np.asarray([s.get("volume", 0.0) for s in structures],
                             dtype=np_dtype)
        self._vol_cpu = torch.from_numpy(vol_cat).to(dtype)

        self._e_flag_t = torch.tensor(self.has_energy_flag, dtype=torch.bool)
        self._f_flag_t = torch.tensor(self.has_forces_flag, dtype=torch.bool)
        self._v_flag_t = torch.tensor(self.has_virial_flag, dtype=torch.bool)
        self._energy_t = torch.tensor(self.energy, dtype=dtype)
        self._w_t = torch.tensor(self.weight, dtype=dtype)
        self._nat_t = torch.from_numpy(self._nat)

    def composition_energy(self, num_types: int):
        """As :meth:`mirap.arraydata.ArrayStore.composition_energy` with the
        columns of the charge."""
        rows = [i for i in range(self.n) if self.has_energy_flag[i]]
        at = self._at_all.numpy()
        counts = np.zeros((len(rows), num_types + 2))
        for k, i in enumerate(rows):
            counts[k, :num_types] = np.bincount(at[self._nat_cum[i]:self._nat_cum[i + 1]], minlength=num_types)
            q = float(self._q_t[i])
            counts[k, num_types:] = max(q, 0.0), max(-q, 0.0)
        return counts, np.asarray([self.energy[i] for i in rows], dtype=np.float64)

    def _cat(self, t, indices, cum):
        """Concatenate the per-frame slices of ``t`` for ``indices`` (CPU)."""
        return torch.cat([t[cum[i]:cum[i + 1]] for i in indices])

    # ---- storage ------------------------------------------------------------
    @staticmethod
    def _gather_free(structures, key, total, np_dtype=None):
        """Concatenate ``structures[i][key]`` into one preallocated array,
        releasing each frame's array as soon as it is copied.
        The peak host memory is one copy of the field, not two."""
        first = structures[0][key]
        np_dtype = np_dtype or first.dtype
        out = np.empty((total,) + tuple(first.shape[1:]), dtype=np_dtype)
        pos = 0
        for s in structures:
            a = s.pop(key)
            n = len(a)
            out[pos:pos + n] = a
            pos += n
        return torch.from_numpy(out)

    def _init_pairs(self, structures):
        """Full radial + angular pair lists with displacement vectors."""
        self._nrad = np.asarray([len(s["pair_i_rad"]) for s in structures],
                                dtype=np.int64)
        self._nang = np.asarray([len(s["pair_i_ang"]) for s in structures],
                                dtype=np.int64)
        self._nrad_cum = np.concatenate([[0], np.cumsum(self._nrad)])
        self._nang_cum = np.concatenate([[0], np.cumsum(self._nang)])
        np_dtype = np.float32 if self.dtype == torch.float32 else np.float64
        nr, na = int(self._nrad.sum()), int(self._nang.sum())
        g = self._gather_free
        # int32 indices (frame-local, < 2^31); widened to int64 per batch
        self._pi_r_all = g(structures, "pair_i_rad", nr, np.int32)
        self._pj_r_all = g(structures, "pair_j_rad", nr, np.int32)
        self._rij_r_all = g(structures, "rij_rad", nr, np_dtype)
        self._pi_a_all = g(structures, "pair_i_ang", na, np.int32)
        self._pj_a_all = g(structures, "pair_j_ang", na, np.int32)
        self._rij_a_all = g(structures, "rij_ang", na, np_dtype)

    def _assemble_cpu(self, indices: List[int]) -> Dict:
        """CPU half of collate: gather the frames' arrays into contiguous
        (pinned) host tensors. Runs entirely on the CPU, so a background
        thread can execute it while the device chews the previous batch
        (see ``iter_collated``)."""
        idx = np.asarray(indices, dtype=np.int64)
        nat = self._nat[idx]
        offsets = np.concatenate([[0], np.cumsum(nat)])

        idx_t = torch.from_numpy(idx)
        nat_t = torch.from_numpy(nat)
        off_t = torch.from_numpy(offsets[:-1])

        pin = self._pin
        def _stage(t):
            return t.pin_memory() if pin else t

        out = {
            "N": int(offsets[-1]), "num_structures": len(indices),
            "idx_t": idx_t,
            "atom_types": _stage(self._cat(self._at_all, idx, self._nat_cum)),
            "struct_idx": _stage(torch.repeat_interleave(
                torch.arange(len(indices), dtype=torch.long), nat_t)),
        }
        nr = self._nrad[idx]; na = self._nang[idx]
        nr_t = torch.from_numpy(nr); na_t = torch.from_numpy(na)
        # Pair indices are frame-local in storage; shift each frame's
        # pairs by its atom offset within the batch.
        off_rep_r = torch.repeat_interleave(off_t, nr_t)
        off_rep_a = torch.repeat_interleave(off_t, na_t)
        out.update({
            "pair_i_rad": _stage(
                self._cat(self._pi_r_all, idx, self._nrad_cum).to(torch.long) + off_rep_r),
            "pair_j_rad": _stage(
                self._cat(self._pj_r_all, idx, self._nrad_cum).to(torch.long) + off_rep_r),
            "rij_rad": _stage(self._cat(self._rij_r_all, idx, self._nrad_cum)),
            "pair_i_ang": _stage(
                self._cat(self._pi_a_all, idx, self._nang_cum).to(torch.long) + off_rep_a),
            "pair_j_ang": _stage(
                self._cat(self._pj_a_all, idx, self._nang_cum).to(torch.long) + off_rep_a),
            "rij_ang": _stage(self._cat(self._rij_a_all, idx, self._nang_cum)),
        })
        out.update({
            "energy": _stage(self._energy_t[idx_t]),
            "weight": _stage(self._w_t[idx_t]),
            "natoms": _stage(self._nat_t[idx_t].to(self.dtype)),
            "energy_mask": _stage(self._e_flag_t[idx_t]),
            "forces": _stage(self._cat(self._f_all, idx, self._nat_cum)),
            "force_mask": _stage(torch.repeat_interleave(
                self._f_flag_t[idx_t], nat_t)),
            "virial": _stage(self._v_all[idx_t].to(self.dtype)),
            "virial_mask": _stage(self._v_flag_t[idx_t]),
            "volumes": _stage(self._vol_cpu[idx_t]),
            # CPU-side mask summaries: the training loop branches on
            # "does this batch have any energy/force/virial labels" — as
            # host bools they cost nothing, while `mask.any()` on the
            # device tensor would drain the compute stream every step.
            "has_e": bool(self._e_flag_t[idx_t].any()),
            "has_f": bool(self._f_flag_t[idx_t].any()),
            "has_v": bool(self._v_flag_t[idx_t].any()),
        })
        if self.has_charge:
            out.update({"charge": _stage(self._q_t[idx_t]), "cells": _stage(self._c_all[idx_t]),
                        "positions": _stage(self._cat(self._x_all, idx, self._nat_cum))})
        if self.has_magmoms:
            out.update({
                "magmoms": _stage(self._cat(self._m_all, idx, self._nat_cum)),
                "mforces": _stage(self._cat(self._mf_all, idx, self._nat_cum)),
                "mforce_mask": _stage(torch.repeat_interleave(self._mf_flag_t[idx_t], nat_t))})
        return out

    _KEYS = ("atom_types", "struct_idx", "energy", "weight", "natoms",
             "energy_mask", "forces", "force_mask", "virial", "virial_mask",
             "volumes", "pair_i_rad", "pair_j_rad", "rij_rad", "pair_i_ang",
             "pair_j_ang", "rij_ang")
    _SPIN_KEYS = ("magmoms", "mforces", "mforce_mask")
    _CHARGE_KEYS = ("charge", "positions", "cells")

    def _finalize(self, staged: Dict) -> Dict:
        """Device half of collate: ship the staged host tensors to the
        device (async — they are pinned)."""
        dev = self.device
        batch = {"N": staged["N"], "num_structures": staged["num_structures"],
                 "has_e": staged["has_e"], "has_f": staged["has_f"],
                 "has_v": staged["has_v"]}
        for key in (self._KEYS + (self._SPIN_KEYS if self.has_magmoms else ())
                    + (self._CHARGE_KEYS if self.has_charge else ())):
            t = staged[key]
            batch[key] = (t.to(dev, non_blocking=True) if self._pin
                          else t.to(dev))
        return batch

    def collate(self, indices: List[int]) -> Dict:
        """Assemble one batch on the CPU and ship it to the device. Returns
        the collated batch dict."""
        return self._finalize(self._assemble_cpu(indices))


def iter_collated(data_store, index_lists):
    """Yield collated device batches for ``index_lists``, in order.

    For a ``StreamDataStore`` the CPU half of each collate (gather + pinning)
    runs in a background thread one batch ahead, overlapping with the
    device compute of the current batch; only the cheap device half
    (async H2D) stays on the caller's thread. Batches are identical to
    calling ``store.collate`` directly — this only changes WHEN the CPU
    work happens, never what it produces.

    For any other store this is a plain sequential collate loop.
    """
    if not isinstance(data_store, StreamDataStore) or len(index_lists) <= 1:
        for idx in index_lists:
            yield data_store.collate(idx)
        return

    import queue
    import threading

    q = queue.Queue(maxsize=2)
    stop = threading.Event()

    def _worker():
        try:
            for idx in index_lists:
                if stop.is_set():
                    return
                q.put(("ok", data_store._assemble_cpu(idx)))
        except BaseException as e:          # surface in the consumer
            q.put(("err", e))
            return
        q.put(("done", None))

    t = threading.Thread(target=_worker, daemon=True,
                         name="mirap-stream-prefetch")
    t.start()
    try:
        while True:
            tag, payload = q.get()
            if tag == "done":
                break
            if tag == "err":
                raise payload
            yield data_store._finalize(payload)
    finally:
        stop.set()
        # Unblock the worker if it is waiting on a full queue.
        while not q.empty():
            try:
                q.get_nowait()
            except queue.Empty:
                break
        t.join(timeout=5.0)


def _preprocess_one_frame(args):
    """Worker: build the radial and angular neighbor lists (with
    displacement vectors) of a single frame. Picklable for mp.Pool."""
    frame, rc_rad, rc_ang, max_rc, type_names, dtype, charge = args
    # rc_rad / rc_ang: floats, or (T, T) per-element-pair tables
    positions = frame["positions"].astype(dtype)
    cell = frame["cell"].astype(dtype)
    atom_types = np.array([type_names.index(s) for s in frame["species"]],
                          dtype=np.int64)
    s = {
        "natoms": frame["natoms"],
        "atom_types": atom_types,
        "volume": float(abs(np.linalg.det(cell))),   # A**3, used for stress RMSE
    }
    pair_i, pair_j, rij = build_neighbor_list_np(positions, cell, max_rc)
    dij = np.linalg.norm(rij, axis=1)
    rad_mask = dij < pair_cutoff_np(rc_rad, atom_types, pair_i, pair_j)
    ang_mask = dij < pair_cutoff_np(rc_ang, atom_types, pair_i, pair_j)
    s.update({
        "pair_i_rad": pair_i[rad_mask], "pair_j_rad": pair_j[rad_mask],
        "rij_rad": rij[rad_mask].astype(dtype),
        "pair_i_ang": pair_i[ang_mask], "pair_j_ang": pair_j[ang_mask],
        "rij_ang": rij[ang_mask].astype(dtype),
    })
    if "energy" in frame:
        s["energy"] = frame["energy"]
    if "weight" in frame:
        s["weight"] = frame["weight"]
    if "forces" in frame:
        s["forces"] = frame["forces"].astype(dtype)
    if "virial" in frame:
        s["virial"] = frame["virial"].astype(dtype)
    for key in ("magmoms", "mforces"):
        if key in frame:
            s[key] = frame[key].astype(dtype)
    if charge is not None:
        s.update(charge=float(known_charges([frame.get("charge")], charge)[0]), positions=positions, cell=cell)
    return s


def _preproc_workers(n_workers=None):
    """Worker count for neighbor-list pools (see preprocess_structures)."""
    if n_workers is not None:
        return n_workers
    # sched_getaffinity respects cgroup/slurm CPU limits; os.cpu_count()
    # reports the whole node.
    try:
        cpu_total = len(os.sched_getaffinity(0))
    except AttributeError:          # non-Linux
        cpu_total = os.cpu_count() or 1
    local_world = int(os.environ.get("LOCAL_WORLD_SIZE", 1))
    n_workers = max(1, cpu_total // local_world)
    return int(os.environ.get("MIRAP_PREPROC_WORKERS", n_workers))


def preprocess_structures(frames, config, dtype=np.float32, n_workers=None):
    """Build neighbor lists for all frames, parallelized across CPU cores.

    ``config`` holds ``cutoff_radial``, ``cutoff_angular``,
    ``cutoff_radial_per_type``, ``cutoff_angular_per_type`` and
    ``type_names``; for a model with charge also ``charge``, its
    ``neutral_default``.

    Per-frame work is embarrassingly parallel. Worker behavior:

    - **Worker count** defaults to ``cpu_count() // LOCAL_WORLD_SIZE`` so
      DDP ranks on the same node don't oversubscribe CPU cores. Override
      with ``MIRAP_PREPROC_WORKERS`` env var.

    - **Start method** defaults to ``fork`` (fastest). Workers do pure numpy
      (neighbor list + type lookup) and never touch CUDA, so fork is safe
      even after the parent has initialized CUDA — same pattern used by
      PyTorch's ``DataLoader(num_workers>0)``. Override with
      ``MIRAP_MP_START_METHOD=spawn`` on systems where fork-after-CUDA
      behaves pathologically (rare).

    Disable pooling entirely with ``n_workers=1`` (useful for debugging).
    """
    rc_rad = config["cutoff_radial"]
    rc_ang = config["cutoff_angular"]
    type_names = config["type_names"]
    max_rc = max(rc_rad, rc_ang)
    if config.get("cutoff_radial_per_type") is not None:
        # per-species cutoffs: search within the largest, then filter each
        # pair by its own (T, T) table value
        rc_rad = cutoff_pair_table(config["cutoff_radial_per_type"])
        rc_ang = cutoff_pair_table(config["cutoff_angular_per_type"])
    args = [(f, rc_rad, rc_ang, max_rc, type_names, dtype, config.get("charge")) for f in frames]

    n_workers = _preproc_workers(n_workers)
    if n_workers <= 1 or len(frames) < 64:
        return [_preprocess_one_frame(a) for a in args]

    import multiprocessing as mp
    import gc
    method = os.environ.get("MIRAP_MP_START_METHOD", "fork")
    try:
        ctx = mp.get_context(method)
    except ValueError:
        ctx = mp.get_context("spawn")
    chunksize = max(1, len(frames) // (n_workers * 4))
    # Forked workers share the parent's pages copy-on-write; a garbage
    # collection in a worker would touch every parent object's refcount and
    # copy the whole parsed-frames heap into each worker. Freezing the
    # parent's objects before the fork keeps them out of the workers' GC.
    gc.freeze()
    try:
        with ctx.Pool(n_workers) as pool:
            return pool.map(_preprocess_one_frame, args, chunksize=chunksize)
    finally:
        gc.unfreeze()
