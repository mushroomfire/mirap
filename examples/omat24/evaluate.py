# Copyright 2025 Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Energy, force and stress errors of a MIRAP checkpoint on OMat24 array data,
per subset and overall: MAE and RMSE of the energy per atom (meV/atom), of the
force components (meV/A) and of the stress components (GPa, 9 per frame).

usage: python evaluate.py CKPT ARRAYS [BATCH_ATOMS]
"""
import sys

import numpy as np
import torch

from mirap.arraydata import ArrayStore
from mirap.report import EV_A3_TO_GPA
from mirap.train import EFV, load_model

ckpt, path = sys.argv[1], sys.argv[2]
batch_atoms = int(sys.argv[3]) if len(sys.argv) > 3 else 60000
dev = "cuda" if torch.cuda.is_available() else "cpu"
model = load_model(ckpt, dev)
efv = EFV(model)
store = ArrayStore(path, dev, torch.float32, model.cfg)
subset = np.load(f"{path}/subset.npy")
names = __import__("json").load(open(f"{path}/meta.json"))["subset_names"]
# per subset: frames, |dE|, dE^2, force components, |dF|, dF^2, stress components, |dS|, dS^2
acc = np.zeros((len(names), 9))
lists = store.batch_lists(batch_atoms, 0)
for idx, b in zip(lists, store.iterate(lists)):
    idx = np.sort(idx)
    with torch.enable_grad():
        ei, f, v = efv(b, create_graph=False)
    d = torch.float64
    ns, si = b["num_structures"], b["struct_idx"]
    E = torch.zeros(ns, dtype=d, device=ei.device).index_add(0, si, ei.detach().to(d))
    W = torch.zeros(ns, 9, dtype=d, device=ei.device).index_add(0, si, v.detach().to(d))
    nat = b["natoms"].to(d)
    de = ((E - b["energy"].to(d)) / nat).cpu().numpy()
    df = f.detach().to(d) - b["forces"].to(d)
    fa = torch.zeros(ns, dtype=d, device=ei.device).index_add(0, si, df.abs().sum(1)).cpu().numpy()
    fs = torch.zeros(ns, dtype=d, device=ei.device).index_add(0, si, (df * df).sum(1)).cpu().numpy()
    ds = ((W - b["virial"].to(d)) / b["volumes"].to(d).unsqueeze(-1)).cpu().numpy()
    rows = np.column_stack([np.ones_like(de), np.abs(de), de * de, 3 * nat.cpu().numpy(), fa, fs,
                            np.full_like(de, 9.0), np.abs(ds).sum(1), (ds * ds).sum(1)])
    np.add.at(acc, subset[idx], rows)


def line(name, r):
    nf, ea, es, nfc, fa, fs, nsc, sa, ss = r
    print(f"{name:26s} {int(nf):8d}  {1e3 * ea / nf:7.2f} {1e3 * np.sqrt(es / nf):8.2f}  "
          f"{1e3 * fa / nfc:7.2f} {1e3 * np.sqrt(fs / nfc):8.2f}  "
          f"{EV_A3_TO_GPA * sa / nsc:6.4f} {EV_A3_TO_GPA * np.sqrt(ss / nsc):7.4f}")


print(f"{'subset':26s} {'frames':>8s}  {'E mae':>7s} {'E rmse':>8s}  {'F mae':>7s} {'F rmse':>8s}  "
      f"{'S mae':>6s} {'S rmse':>7s}   (meV/atom, meV/A, GPa)")
for k, n in enumerate(names):
    if acc[k, 0]:
        line(n, acc[k])
line("ALL", acc.sum(0))
