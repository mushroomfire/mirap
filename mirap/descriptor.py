# Copyright 2025 Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""
Per-atom descriptors of a MIRAP model, to analyse datasets (PCA, coverage)::

    mirap descriptor MODEL.pt DATA [--level fit|last] [--out descriptors.npz]
        [--dtype float32|float64] [--batch-atoms 20000] [--device auto]

Two levels of the model, with the per-atom energy linear in both,
``E_i = h . w_out(t) + x . lin_w(t) + e_ref(t)`` (plus the ZBL pairs):

- ``fit`` (x): what the fitting net reads. The standardised descriptor; for
  XL and X followed by the features of the message layers. S, M and L: a
  function of the atom's environment within the cutoffs only.
- ``last`` (h): the last hidden layer of the fitting net. Depends on the
  frame's composition as well (MoLE): the same x gives another h in a frame of
  another composition.

A model's descriptors are comparable only with each other: they are trained,
so another model has other coordinates. Writes one compressed NumPy archive:

| key | shape | content |
|---|---|---|
| ``descriptor`` | (atoms, D) | float32, atoms in frame order |
| ``types`` | (atoms,) | index into ``meta["type_names"]`` |
| ``natoms`` | (frames,) | atoms per frame |
| ``meta`` | () | JSON: level, model, data, type_names |
"""

import argparse
import json
import os
from typing import Dict, Optional, Tuple

import numpy as np
import torch

from .common.precision import full_fp32
from .model import MIRAPModel, frame_composition, geometry_args

LEVELS = ("fit", "last")


@torch.no_grad()
@full_fp32()
def features(model: MIRAPModel, batch: Dict) -> Tuple[torch.Tensor, torch.Tensor]:
    """(x, h) of a collated batch: the (N, F) input of the fitting net and its
    (N, H) last hidden layer, computed as :meth:`MIRAPModel.forward` does."""
    if model.charge is not None and model.charge.embeds:
        raise NotImplementedError("the descriptors of a model with charge, method \"embedding\", are not supported")
    geom = geometry_args(batch)[:6]
    types = batch["atom_types"]
    spins = batch.get("magmoms")
    sums = model.scatter_terms(*model.pair_terms(*geom, types, spins))
    x = (model.descriptor_from_sums(sums, types, spins) - model.q_mean) * model.q_inv_std
    if model.xnet is not None:
        xg = (geom[1], geom[4], geom[5])
        if model.x_subset:
            xg = tuple(t.index_select(0, model.x_pair_index(geom[1])) for t in xg)
        x = torch.cat([x, model.xnet(x, types, *xg)], dim=-1)
    elif model.mp is not None:
        x = torch.cat(model.message_features(x, types, geom), dim=-1)
    oh = torch.nn.functional.one_hot(types, model.num_types).to(x.dtype)
    h = torch.cat([x, oh @ model.type_emb], dim=-1)
    alpha = None
    if model.uses_composition:
        alpha = model.mole_weights(frame_composition(types, batch["struct_idx"], int(batch["num_structures"]),
                                                     model.num_types, x.dtype))
    for w, b in zip(model.w_hidden, model.b_hidden):
        if w.dim() == 3:
            inp = (alpha.unsqueeze(-1) * h.unsqueeze(1)).flatten(1)
            h = torch.nn.functional.silu(inp @ w.flatten(0, 1) + alpha @ b)
        else:
            h = torch.nn.functional.silu(h @ w + b)
    return x, h


def descriptors(model_path: str, data: str, level: str = "fit", dtype: str = "float32",
                batch_atoms: int = 20000, device: str = "auto", energy_key: str = "energy") -> Dict[str, np.ndarray]:
    """``descriptor``, ``types``, ``natoms`` of every frame of ``data`` (an XYZ
    file or an array directory), in the order of the set."""
    from .predict import open_frames
    from .train import iterate_lists, load_model, resolve_device
    if level not in LEVELS:
        raise ValueError(f"level {level!r}: one of {LEVELS}")
    dev = resolve_device(device)
    dt = {"float32": torch.float32, "float64": torch.float64}[dtype]
    model = load_model(model_path, device=dev, dtype=dt)
    store, lists = open_frames(data, model.cfg, dev, dt, batch_atoms, energy_key)
    out = {"descriptor": [], "types": [], "natoms": []}
    for b in iterate_lists(store, lists):
        d = features(model, b)[LEVELS.index(level)]
        out["descriptor"].append(d.to(torch.float32).cpu().numpy())
        out["types"].append(b["atom_types"].cpu().numpy())
        out["natoms"].append(b["natoms"].cpu().numpy().astype(np.int64))
    return {k: np.concatenate(v) for k, v in out.items()}


def main(argv: Optional[list] = None) -> int:
    from .train import load_model
    p = argparse.ArgumentParser(prog="mirap descriptor",
                                description=__doc__.split("\n\n")[0].strip())
    p.add_argument("model", help="checkpoint (.pt)")
    p.add_argument("data", help="extended-XYZ frames (labels not needed) or an array directory")
    p.add_argument("--level", default="fit", choices=LEVELS)
    p.add_argument("--out", default="descriptors.npz")
    p.add_argument("--dtype", default="float32", choices=("float32", "float64"))
    p.add_argument("--batch-atoms", type=int, default=20000)
    p.add_argument("--device", default="auto")
    p.add_argument("--energy-key", default="energy")
    a = p.parse_args(argv)
    arrays = descriptors(a.model, a.data, a.level, a.dtype, a.batch_atoms, a.device, a.energy_key)
    names = list(load_model(a.model).cfg.type_names)
    meta = {"level": a.level, "model": os.path.abspath(a.model), "data": os.path.abspath(a.data), "type_names": names}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    np.savez_compressed(a.out, **arrays, meta=np.array(json.dumps(meta)))
    print(f"{a.out}: {len(arrays['natoms'])} frames, {arrays['descriptor'].shape[0]} atoms, "
          f"D = {arrays['descriptor'].shape[1]} ({a.level})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
