# Copyright 2025 Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Check the units and signs of a converted array dataset against a trained
model: forces and stresses must agree with the model's predictions in scale
and sign (slope of labels on predictions ~ +1; a sign error gives -1, a
kBar / GPa slip a factor 10), and the energies up to per-element offsets.

usage: python check_labels.py CKPT ARRAYS [N_FRAMES] [OUT.json]

Prints the slopes (least squares through the origin), correlations and MAEs
of forces and stresses, the energy MAE before and after an L1 per-element
refit (offsets = a change of pseudopotentials or energy convention) and the
largest offsets.
"""
import json
import sys

import numpy as np
import torch

from mirap.arraydata import ArrayStore
from mirap.train import EFV, load_model


def l1_offsets(C, r, iters=50):
    """Per-element offsets d minimising sum |r - C d| (IRLS); C = composition
    fractions, r = per-atom energy residuals."""
    used = C.sum(0) > 0
    X = C[:, used]
    d = np.linalg.lstsq(X, r, rcond=None)[0]
    for _ in range(iters):
        w = np.sqrt(1.0 / np.maximum(np.abs(r - X @ d), 1e-4))
        d = np.linalg.lstsq(X * w[:, None], r * w, rcond=None)[0]
    out = np.zeros(C.shape[1])
    out[used] = d
    return out


def slope(pred, lab):
    pred, lab = pred.ravel(), lab.ravel()
    return float(pred @ lab / (pred @ pred)), float(np.corrcoef(pred, lab)[0, 1])


def main():
    ckpt, path = sys.argv[1], sys.argv[2]
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 20000
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(ckpt, dev)
    efv = EFV(model)
    store = ArrayStore(path, dev, torch.float32, model.cfg, max_frames=n, seed=0)
    T = model.num_types
    E, El, C, F, Fl, S, Sl = [], [], [], [], [], [], []
    for b in store.iterate(store.batch_lists(20000, 0)):
        with torch.enable_grad():
            ei, f, v = efv(b, create_graph=False)
        ns, si = b["num_structures"], b["struct_idx"]
        d64 = torch.float64
        e = torch.zeros(ns, dtype=d64, device=ei.device).index_add(0, si, ei.detach().double())
        w = torch.zeros(ns, 9, dtype=d64, device=ei.device).index_add(0, si, v.detach().double())
        vol = b["volumes"].double().unsqueeze(-1)
        comp = torch.zeros(ns * T, dtype=d64, device=ei.device).index_add(
            0, si * T + b["atom_types"], torch.ones_like(ei, dtype=d64)).view(ns, T)
        nat = b["natoms"].double()
        E.append((e / nat).cpu().numpy())
        El.append((b["energy"].double() / nat).cpu().numpy())
        C.append((comp / nat.unsqueeze(-1)).cpu().numpy())
        F.append(f.detach().double().cpu().numpy())
        Fl.append(b["forces"].double().cpu().numpy())
        S.append((-w / vol).cpu().numpy())                         # stress, eV/Å³
        Sl.append((-b["virial"].double() / vol).cpu().numpy())
    E, El, C = np.concatenate(E), np.concatenate(El), np.concatenate(C)
    F, Fl, S, Sl = (np.concatenate(x) for x in (F, Fl, S, Sl))
    r = E - El
    d = l1_offsets(C, r)
    r1 = r - C @ d
    names = model.cfg.type_names
    top = np.argsort(-np.abs(d))[:10]
    out = {
        "frames": int(len(E)), "atoms": int(len(F)),
        "force_slope_corr": slope(F, Fl), "force_mae_meV_A": 1000 * float(np.abs(F - Fl).mean()),
        "stress_slope_corr": slope(S, Sl), "stress_mae_meV_A3": 1000 * float(np.abs(S - Sl).mean()),
        "energy_mae_raw_meV_atom": 1000 * float(np.abs(r).mean()),
        "energy_mae_after_offsets_meV_atom": 1000 * float(np.abs(r1).mean()),
        "energy_slope_corr_after_offsets": slope(E - C @ d - (E - C @ d).mean(),
                                                 El - El.mean()),
        "largest_offsets_eV": {names[i]: round(float(-d[i]), 4) for i in top if d[i]},
        "label_ranges": {"|F| max eV/A": float(np.abs(Fl).max()),
                         "|stress| max GPa": float(np.abs(Sl).max() * 160.21766208)},
    }
    print(json.dumps(out, indent=1))
    if len(sys.argv) > 4:
        json.dump(out, open(sys.argv[4], "w"), indent=1)


if __name__ == "__main__":
    main()
