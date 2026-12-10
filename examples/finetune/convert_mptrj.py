# Copyright 2025 Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Convert MPtrj (figshare 23713842, MPtrj_2022.9_full.json) to MIRAP array
datasets (mirap.arraydata), split by material into train and val.

usage: python convert_mptrj.py MPtrj_2022.9_full.json OUT_DIR [--val-frac 0.01]

Labels, as Matbench Discovery expects of a model (it applies the MP2020
corrections to the predicted energy itself):
- energy: ``uncorrected_total_energy`` (raw VASP, eV); never
  ``corrected_total_energy`` or ``energy_per_atom`` (MP2020-corrected);
- forces: ``force`` (eV/Å);
- stress: ``stress`` is VASP's, in kBar and positive under compression; the
  ASE stress is σ = -0.1 GPa · s (eV/Å³), and the stored virial -σ·V.

Materials go to val when crc32(mp_id) falls in the first ``val_frac`` of the
range (deterministic). Frames with an element outside the 89 of the
MIRAP-OMAT24 models are dropped and counted. Writes OUT_DIR/{train,val}
with a per-frame ``mp_index.npy`` (index into meta ``mp_ids``).
"""
import argparse
import json
import os
import time
import zlib

import numpy as np

from mirap.arraydata import ArrayWriter
from mirap.common.constants import ELEMENTS

GPA = 1.0 / 160.21766208          # eV/Å³ (ase.units.GPa)
# the element set of the MIRAP-OMAT24 models (OMat24's 89)
MODEL_ELEMENTS = set(ELEMENTS[:83]) | {"Ac", "Th", "Pa", "U", "Np", "Pu"}


def iter_materials(path):
    """(mp_id, {frame_id: frame}) of the top-level JSON object, decoded one
    material at a time: the file as one string (~1x its size in memory)
    instead of the whole object tree (~6x with json.load)."""
    dec = json.JSONDecoder()
    with open(path) as f:
        s = f.read()
    ws = " \t\n\r"
    i = s.index("{") + 1
    while True:
        while s[i] in ws:
            i += 1
        if s[i] == "}":
            return
        key, i = dec.raw_decode(s, i)
        while s[i] in ws:
            i += 1
        assert s[i] == ":", f"unexpected {s[i]!r} at {i}"
        i += 1
        while s[i] in ws:
            i += 1
        val, i = dec.raw_decode(s, i)
        yield key, val
        while s[i] in ws:
            i += 1
        if s[i] == ",":
            i += 1


def frame_arrays(fr):
    st = fr["structure"]
    cell = np.asarray(st["lattice"]["matrix"], dtype=np.float64)
    sites = st["sites"]
    species = []
    for s in sites:
        sp = s["species"]
        if len(sp) != 1 or abs(sp[0].get("occu", 1.0) - 1.0) > 1e-6:
            raise ValueError("disordered site")
        species.append(sp[0]["element"])
    pos = np.array([s["xyz"] for s in sites], dtype=np.float64)
    forces = np.asarray(fr["force"], dtype=np.float64)
    stress = -0.1 * GPA * np.asarray(fr["stress"], dtype=np.float64)   # ASE sign, eV/Å³
    return pos, species, cell, float(fr["uncorrected_total_energy"]), forces, stress


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--val-frac", type=float, default=0.01)
    args = ap.parse_args()
    t0 = time.time()
    writers ={k: ArrayWriter(os.path.join(args.out, k), ELEMENTS) for k in ("train", "val")}
    mp_ids = {k: [] for k in writers}
    mp_index = {k: [] for k in writers}
    stats = {"frames": 0, "dropped_elements": 0, "dropped_disordered": 0,
             "dropped_no_energy": 0, "max_force": 0.0, "max_abs_stress_gpa": 0.0}
    cut = int(args.val_frac * 2 ** 32)
    for n, (mp, frames) in enumerate(iter_materials(args.src)):
        split = "val" if zlib.crc32(mp.encode()) < cut else "train"
        w, first = writers[split], True
        for fid in sorted(frames):
            fr = frames[fid]
            stats["frames"] += 1
            if fr.get("uncorrected_total_energy") is None:
                stats["dropped_no_energy"] += 1
                continue
            try:
                pos, sp, cell, e, f, s = frame_arrays(fr)
            except ValueError:
                stats["dropped_disordered"] += 1
                continue
            if not set(sp) <= MODEL_ELEMENTS:
                stats["dropped_elements"] += 1
                continue
            if first:
                mp_ids[split].append(mp)
                first = False
            mp_index[split].append(len(mp_ids[split]) - 1)
            stats["max_force"] = max(stats["max_force"], float(np.abs(f).max()))
            stats["max_abs_stress_gpa"] = max(stats["max_abs_stress_gpa"],
                                              float(np.abs(s).max() / GPA))
            w.add(pos, sp, cell, e, f, stress=s)
        if (n + 1) % 20000 == 0:
            print(f"  {n + 1} materials ({time.time() - t0:.0f} s)", flush=True)
    for k, w in writers.items():
        w.close({"source": os.path.abspath(args.src),
                 "labels": "energy = uncorrected_total_energy (eV); forces eV/A; "
                           "virial = -stress_ASE * V with stress_ASE = -0.1 GPa * stress_kbar",
                 "split": k, "val_frac": args.val_frac, "mp_ids": mp_ids[k]})
        np.save(os.path.join(args.out, k, "mp_index.npy"),
                np.asarray(mp_index[k], dtype=np.int32))
        meta = json.load(open(os.path.join(args.out, k, "meta.json")))
        print(f"{k}: {meta['n_frames']} frames, {meta['n_atoms']} atoms, "
              f"{len(mp_ids[k])} materials", flush=True)
    print(json.dumps(stats), f"({time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
