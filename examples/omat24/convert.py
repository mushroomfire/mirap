# Copyright 2025 Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Convert OMat24 aselmdb files to MIRAP array datasets (mirap.arraydata).

usage: python convert.py SRC_DIR OUT_DIR [NPROC] [--convert-only]

Several jobs with --convert-only may run at once on the same SRC/OUT: each shard
is claimed with an atomic mkdir lock (OUT/parts/<part>.lock), so the jobs share
the work, and they skip the merge; one final run without it merges.

SRC_DIR holds subset directories with *.aselmdb shards (the extracted OMat24
tarballs). Every shard is converted in parallel into OUT_DIR/parts/<subset>__<shard>,
then all parts are merged into OUT_DIR (one flat dataset, 118-element type list).
Per-frame subset ids are written to OUT_DIR/subset.npy (+ subset_names in meta).
"""
import glob
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

from mirap.common.constants import ELEMENTS
from mirap.arraydata import ArrayWriter, merge_array_dirs


def convert(job):
    shard, out = job
    if os.path.exists(os.path.join(out, "meta.json")):
        return out
    if LOCKS:
        try:
            os.makedirs(out + ".lock")
        except FileExistsError:            # another job has it
            return out
    from ase.db import connect
    w = ArrayWriter(out, ELEMENTS)
    db = connect(shard, readonly=True)
    for row in db.select():
        a = row.toatoms()
        w.add(a.get_positions(), a.get_chemical_symbols(), np.asarray(a.get_cell()),
              a.get_potential_energy(), a.get_forces(), stress=a.get_stress(voigt=False))
    w.close({"source": os.path.abspath(shard)})
    return out


LOCKS = "--convert-only" in sys.argv


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    src, out = args[0], args[1]
    nproc = int(args[2]) if len(args) > 2 else os.cpu_count()
    shards = sorted(glob.glob(os.path.join(src, "*", "*.aselmdb")))
    subsets = sorted({os.path.basename(os.path.dirname(s)) for s in shards})
    jobs = []
    for s in shards:
        sub = os.path.basename(os.path.dirname(s))
        name = os.path.basename(s).replace(".aselmdb", "")
        jobs.append((s, os.path.join(out, "parts", f"{sub}__{name}")))
    print(f"{len(shards)} shards in {len(subsets)} subsets, {nproc} processes", flush=True)
    t0 = time.time()
    with Pool(nproc) as pool:
        for i, p in enumerate(pool.imap_unordered(convert, jobs), 1):
            if i % max(1, len(jobs) // 20) == 0 or i == len(jobs):
                print(f"  {i}/{len(jobs)} shards ({time.time() - t0:.0f} s)", flush=True)
    if LOCKS:
        return
    parts = [j[1] for j in jobs]
    missing = [p for p in parts if not os.path.exists(os.path.join(p, "meta.json"))]
    if missing:                            # e.g. a killed job left a lock behind
        print(f"{len(missing)} parts missing, converting them here", flush=True)
        with Pool(nproc) as pool:
            list(pool.imap_unordered(convert, [j for j in jobs if j[1] in set(missing)]))
    merge_array_dirs(parts, out, {"subset_names": subsets})
    sub_id = np.concatenate([
        np.full(json.load(open(os.path.join(p, "meta.json")))["n_frames"],
                subsets.index(os.path.basename(p).split("__")[0]), dtype=np.int16)
        for p in parts])
    np.save(os.path.join(out, "subset.npy"), sub_id)
    meta = json.load(open(os.path.join(out, "meta.json")))
    print(f"merged: {meta['n_frames']} frames, {meta['n_atoms']} atoms "
          f"({time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
