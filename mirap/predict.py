# Copyright 2025 Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""
Predictions of a MIRAP checkpoint on a set of frames, next to their reference
labels, for parity plots::

    mirap predict MODEL.pt DATA [--out DIR] [--name test]
        [--dtype float32|float64] [--batch-atoms 20000] [--device auto]
    torchrun --standalone --nproc_per_node=K -m mirap.predict MODEL.pt DATA ...

``DATA`` is an extended-XYZ file or an array directory (mirap.arraydata);
writes ``DIR/<name>.npz`` (default ``./test.npz``). Under ``torchrun`` the
ranks share the batches (one GPU each) and rank 0 writes the file. Training
writes the same files for its sets with ``predict = true``
(``<out_dir>/predict/{train,valid,test}.npz``, the final model, on the ranks of
the training). One compressed NumPy archive per set, ``np.load("test.npz")``:

| key | shape | content |
|---|---|---|
| ``energy`` | (frames, 2) | energy per atom (eV/atom): reference, predicted |
| ``force`` | (atoms, 6) | forces (eV/Å): reference x y z, predicted x y z |
| ``stress`` | (frames, 12) | stress (GPa, positive under tension): reference xx yy zz yz xz xy, predicted xx yy zz yz xz xy |
| ``mforce`` | (atoms, 6) | models with spin: magnetic forces -dE/dm (eV/μB): reference x y z, predicted x y z |
| ``natoms`` | (frames,) | atoms per frame (the rows of ``force`` follow the frames) |
| ``meta`` | () | JSON: units, conventions, model, data, MAE and RMSE |

The frames are in the order of the set (the XYZ file; for a ``valid_ratio``
split the order of the split, which ``mirap.split`` writes out). Values are
float32 (computed in the run's precision, summed in float64). A label a frame
does not have is NaN (its reference columns) and is left out of the errors; an
XYZ file in which no frame has the energy key is an error (``--energy-key``
names the key of the reference energies). MoLE
models (global routing) take each frame's own composition. :mod:`mirap.plot`
draws the parity plots from these files.
"""

import argparse
import json
import os
from typing import Dict, List, Optional

import numpy as np
import torch

from .common.precision import full_fp32
from .report import EV_A3_TO_GPA, rel

# xx yy zz yz xz xy (Voigt) of a row-major 3x3 tensor
VOIGT = [0, 4, 8, 5, 2, 1]
UNITS = {"energy": "eV/atom", "force": "eV/A", "stress": "GPa (positive under tension)",
         "mforce": "eV/muB (-dE/dm)"}
KEYS = ("energy", "force", "stress", "natoms")


def _keys(arrays: Dict) -> tuple:
    """The arrays of a set: ``mforce`` only of a model with spin."""
    return KEYS + (("mforce",) if "mforce" in arrays else ())


@torch.no_grad()
@full_fp32()
def batch_arrays(efv, batch: Dict) -> Dict[str, np.ndarray]:
    """The prediction arrays of one collated batch (see the module docstring)."""
    with torch.enable_grad():
        ei, f, v, *mf = efv(batch, create_graph=False)
    ns, sidx = batch["num_structures"], batch["struct_idx"]
    dev, f64 = ei.device, torch.float64
    na = batch["natoms"].to(f64)
    et = torch.zeros(ns, dtype=f64, device=dev).index_add(0, sidx, ei.detach().to(f64)) / na
    vs = torch.zeros(ns, 9, dtype=f64, device=dev).index_add(0, sidx, v.detach().to(f64))
    to_gpa = -EV_A3_TO_GPA / batch["volumes"].to(f64)[:, None]            # stress = -virial / V
    nan = torch.tensor(float("nan"), dtype=f64, device=dev)
    e_ref = torch.where(batch["energy_mask"], batch["energy"].to(f64) / na, nan)
    f_ref = torch.where(batch["force_mask"].unsqueeze(-1), batch["forces"].to(f64), nan)
    s_ref = torch.where(batch["virial_mask"].unsqueeze(-1), batch["virial"].to(f64) * to_gpa, nan)
    f32 = np.float32
    spin = {}
    if mf:
        m_ref = torch.where(batch["mforce_mask"].unsqueeze(-1), batch["mforces"].to(f64), nan)
        spin["mforce"] = torch.cat([m_ref, mf[0].detach().to(f64)], 1).cpu().numpy().astype(f32)
    return {"energy": torch.stack([e_ref, et], 1).cpu().numpy().astype(f32),
            "force": torch.cat([f_ref, f.detach().to(f64)], 1).cpu().numpy().astype(f32),
            "stress": torch.cat([s_ref[:, VOIGT], (vs * to_gpa)[:, VOIGT]], 1).cpu().numpy().astype(f32),
            "natoms": batch["natoms"].cpu().numpy().astype(np.int64), **spin}


def _concat(chunks: List[Dict[str, np.ndarray]]) -> Dict[str, np.ndarray]:
    if not chunks:
        return {"energy": np.zeros((0, 2), np.float32), "force": np.zeros((0, 6), np.float32),
                "stress": np.zeros((0, 12), np.float32), "natoms": np.zeros(0, np.int64)}
    return {k: np.concatenate([c[k] for c in chunks]) for k in _keys(chunks[0])}


def predict_lists(efv, store, lists, comm=None, work_dir: str = ".") -> Optional[Dict[str, np.ndarray]]:
    """The predictions of the batches ``lists`` (frame-index lists of
    ``store``, in order). With ``comm`` (several ranks) each rank takes every
    world-th batch and writes its part to ``work_dir``; rank 0 returns the
    arrays in the order of ``lists``, the other ranks None."""
    from .train import iterate_lists
    rank, world = (comm.rank, comm.world) if comm is not None else (0, 1)
    mine = list(range(rank, len(lists), world))
    chunks = [batch_arrays(efv, b) for b in iterate_lists(store, [lists[k] for k in mine])]
    if world == 1:
        return _concat(chunks)
    os.makedirs(work_dir, exist_ok=True)
    part = os.path.join(work_dir, f".predict_part{rank}.npz")
    np.savez(part, order=np.array(mine, dtype=np.int64),
             **{f"{k}{j}": c[k] for j, c in enumerate(chunks) for k in _keys(c)})
    comm.barrier()
    out = None
    if comm.main:
        by_batch = {}
        for r in range(world):
            p = os.path.join(work_dir, f".predict_part{r}.npz")
            with np.load(p) as z:
                for j, k in enumerate(z["order"]):
                    by_batch[int(k)] = {key: z[f"{key}{j}"] for key in UNITS.keys() | set(KEYS)
                                        if f"{key}{j}" in z}
            os.remove(p)
        out = _concat([by_batch[k] for k in range(len(lists))])
    comm.barrier()
    return out


def errors(arrays: Dict[str, np.ndarray]) -> Dict[str, Dict[str, float]]:
    """MAE and RMSE of the energy (meV/atom), the force components (meV/Å) and
    the 6 stress components (GPa) over the frames that have the label, as
    training reports them."""
    out = {}
    for key, scale, unit in (("energy", 1e3, "meV/atom"), ("force", 1e3, "meV/A"), ("stress", 1.0, "GPa"),
                             ("mforce", 1e3, "meV/muB")):
        if key not in arrays:
            continue
        a = arrays[key].astype(np.float64)
        h = a.shape[1] // 2
        r, p = a[:, :h], a[:, h:]
        keep = ~np.isnan(r).any(1)
        d = (p[keep] - r[keep]).ravel() * scale
        out[key] = {"mae": float(np.abs(d).mean()) if d.size else float("nan"),
                    "rmse": float(np.sqrt((d * d).mean())) if d.size else float("nan"),
                    "n": int(keep.sum()), "unit": unit}
    return out


def save(path: str, arrays: Dict[str, np.ndarray], **meta) -> Dict:
    """Write ``path`` (.npz, compressed) and return the errors."""
    err = errors(arrays)
    info = {"units": UNITS, "columns": "reference first, then predicted",
            "stress_components": "xx yy zz yz xz xy", "errors": err, **meta}
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    np.savez_compressed(path, **{k: arrays[k] for k in _keys(arrays)}, meta=np.array(json.dumps(info)))
    return err


def summary(name: str, err: Dict, n: int) -> str:
    e, f, s = err["energy"], err["force"], err["stress"]
    return (f"{name}: {n} frames · MAE / RMSE E {e['mae']:.2f} / {e['rmse']:.2f} meV/atom · "
            f"F {f['mae']:.1f} / {f['rmse']:.1f} meV/Å · S {s['mae']:.4f} / {s['rmse']:.4f} GPa"
            + (f" · M {err['mforce']['mae']:.2f} / {err['mforce']['rmse']:.2f} meV/μB" if "mforce" in err else ""))


def open_frames(data: str, cfg, dev, dt, batch_atoms: int = 20000, energy_key: str = "energy",
                need_energy: bool = False):
    """(store, batch lists) of an XYZ file or an array directory: every frame
    once, in the order of the set, about ``batch_atoms`` atoms per batch. With
    ``need_energy`` an XYZ file in which no frame has ``energy_key`` is an
    error."""
    from .arraydata import ArrayStore
    from .common.data import read_xyz
    from .train import build_store
    if os.path.isdir(data):
        store = ArrayStore(data, dev, dt, cfg)
        return store, store.batch_lists(batch_atoms, 0)
    frames = read_xyz(data, energy_key=energy_key)
    if need_energy and frames and not any("energy" in f for f in frames):
        raise ValueError(f"{data}: no frame has the energy key {energy_key!r} (set the key with --energy-key)")
    lists, cur, acc = [], [], 0
    for i, f in enumerate(frames):
        n = len(f["species"])
        if cur and acc + n > batch_atoms:
            lists.append(cur)
            cur, acc = [], 0
        cur.append(i)
        acc += n
    if cur:
        lists.append(cur)
    return build_store(frames, cfg, dev, dt), lists


def predict(model_path: str, data: str, out_dir: str = ".", name: str = "test",
            dtype: str = "float32", batch_atoms: int = 20000, device: str = "auto",
            energy_key: str = "energy", log=print) -> Optional[Dict[str, Dict[str, float]]]:
    """Write ``out_dir/<name>.npz`` of ``model_path`` on ``data`` (an XYZ file
    or an array directory) and return the errors (rank 0; see the module
    docstring)."""
    from .distributed import init_distributed
    from .train import EFV, load_model, resolve_device
    comm = init_distributed(device)
    dev = comm.device or resolve_device(device)
    dt = {"float32": torch.float32, "float64": torch.float64}[dtype]
    model = load_model(model_path, device=dev, dtype=dt)
    store, lists = open_frames(data, model.cfg, dev, dt, batch_atoms, energy_key, need_energy=True)
    arrays = predict_lists(EFV(model, "eager"), store, lists, comm, out_dir)
    err = None
    if comm.main:
        path = os.path.join(out_dir, f"{name}.npz")
        err = save(path, arrays, set=name, model=os.path.abspath(model_path), data=os.path.abspath(data),
                   dtype=dtype)
        log(f"{summary(name, err, store.n)}  ({rel(path)})")
    comm.close()
    return err


def main(argv: Optional[list] = None) -> int:
    p = argparse.ArgumentParser(prog="mirap predict",
                                description=__doc__.split("\n\n")[0].strip())
    p.add_argument("model", help="checkpoint (.pt)")
    p.add_argument("data", help="extended-XYZ frames with reference labels, or an array directory")
    p.add_argument("--out", default=".", help="output directory (default: .)")
    p.add_argument("--name", default="test", help="the set's name: writes <name>.npz")
    p.add_argument("--dtype", default="float32", choices=("float32", "float64"))
    p.add_argument("--batch-atoms", type=int, default=20000)
    p.add_argument("--device", default="auto")
    p.add_argument("--energy-key", default="energy")
    a = p.parse_args(argv)
    predict(a.model, a.data, a.out, a.name, a.dtype, a.batch_atoms, a.device, a.energy_key)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
