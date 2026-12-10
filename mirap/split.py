# Copyright 2025 Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Train / validation splits of ``valid_ratio``: the split the trainer
makes, and :func:`export_validation`, which writes it out so that other
models can be trained and validated on exactly the same frames.

- xyz files: ``"stratified"`` (coverage-aware, the default) or ``"random"``;
  the same seed gives the same split.
- array datasets (10^8-frame sets): a random split drawn from the seed.

Usage::

    mirap split train.xyz --valid-ratio 0.1 --seed 0 --out split
    mirap split arrays/train --valid-ratio 0.01 --seed 0 --out split
"""

import argparse
import json
import os
from typing import Dict, List, Sequence, Tuple

import numpy as np

from .common.data import read_xyz, stratified_split_indices, valid_split_indices

STRATEGIES = ("stratified", "random")


def xyz_split(frames: Sequence[Dict], valid_ratio: float, seed: int,
              strategy: str = "stratified") -> Tuple[List[int], List[int], Dict]:
    """(train, valid, info) frame indices of xyz frames (``read_xyz`` dicts),
    in file order; ``info`` describes a stratified split."""
    if strategy == "stratified":
        return stratified_split_indices([(f["natoms"], f["species"]) for f in frames],
                                        valid_ratio, seed)
    if strategy == "random":
        tr, va = valid_split_indices(len(frames), valid_ratio, seed)
        return tr, va, {}
    raise ValueError(f"valid_strategy {strategy!r}: one of {STRATEGIES}")


def array_split(n_frames: int, valid_ratio: float, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    """(train, valid) frame indices of an array dataset of ``n_frames``
    frames: ``round(valid_ratio * n_frames)`` frames drawn at random."""
    if not 0.0 < valid_ratio < 1.0:
        raise ValueError(f"valid_ratio must be in (0, 1), got {valid_ratio}")
    n_val = max(1, int(round(valid_ratio * n_frames)))
    va = np.sort(np.random.default_rng(seed).choice(n_frames, n_val, replace=False))
    return np.setdiff1d(np.arange(n_frames), va), va


def xyz_blocks(path: str) -> List[str]:
    """The text of every frame of an (extended) xyz file, in file order."""
    with open(path) as f:
        lines = f.readlines()
    blocks, i = [], 0
    while i < len(lines):
        if not lines[i].strip():
            i += 1
            continue
        n = int(lines[i].split()[0])
        blocks.append("".join(lines[i:i + n + 2]))
        i += n + 2
    return blocks


def export_validation(train: str, out_dir: str, valid_ratio: float, seed: int,
                      valid_strategy: str = "stratified", energy_key: str = "energy"):
    """Write the split the trainer makes of ``train`` with ``valid_ratio``,
    ``seed`` (and ``valid_strategy`` for xyz files) to ``out_dir``:

    - an xyz file: ``train.xyz`` and ``valid.xyz``, the frames copied as they
      are in the file;
    - an array directory: ``train_frames.npy`` and ``valid_frames.npy``, the
      frame indices;

    and ``split.json`` (source, ratio, seed, strategy, frame counts).
    Returns the (train, valid) indices."""
    os.makedirs(out_dir, exist_ok=True)
    info = {"source": os.path.abspath(train), "valid_ratio": valid_ratio, "seed": seed}
    if os.path.isdir(train):
        n = json.load(open(os.path.join(train, "meta.json")))["n_frames"]
        tr, va = array_split(n, valid_ratio, seed)
        np.save(os.path.join(out_dir, "train_frames.npy"), tr)
        np.save(os.path.join(out_dir, "valid_frames.npy"), va)
        info["valid_strategy"] = "random"
    else:
        frames = read_xyz(train, energy_key=energy_key)
        tr, va, _ = xyz_split(frames, valid_ratio, seed, valid_strategy)
        blocks = xyz_blocks(train)
        if len(blocks) != len(frames):
            raise ValueError(f"{train}: {len(blocks)} frame blocks, {len(frames)} frames read")
        for name, idx in (("train", tr), ("valid", va)):
            with open(os.path.join(out_dir, f"{name}.xyz"), "w") as f:
                f.writelines(blocks[i] for i in idx)
        info["valid_strategy"] = valid_strategy
    info.update(n_train=len(tr), n_valid=len(va))
    with open(os.path.join(out_dir, "split.json"), "w") as f:
        json.dump(info, f, indent=1)
    return tr, va


def main(argv=None):
    p = argparse.ArgumentParser(prog="mirap split", description=(
        "Write the train / validation split of valid_ratio that mirap.train makes "
        "with the same seed."))
    p.add_argument("train", help="training xyz file or array directory")
    p.add_argument("--valid-ratio", type=float, required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--valid-strategy", choices=STRATEGIES, default="stratified",
                   help="xyz files (array datasets: random)")
    p.add_argument("--energy-key", default="energy")
    p.add_argument("--out", default="split")
    a = p.parse_args(argv)
    tr, va = export_validation(a.train, a.out, a.valid_ratio, a.seed, a.valid_strategy,
                               a.energy_key)
    print(f"{a.out}: {len(tr)} training and {len(va)} validation frames")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
