# Copyright 2025 Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Check pair_style mirap/kk against the reference evaluator of the model file.

For each frame: write a LAMMPS data file, run `run 0` with mirap/kk, and compare
energy, forces and virial with mirap.export.energy_from_file (float64,
autograd forces). The cell is rotated to the lower-triangular LAMMPS
convention (triclinic cells included).

usage: check_lammps.py LMP MODEL_TXT MODEL_PT [N_FRAMES] [LMP_ARGS...]
env: XYZ=frames.xyz (default: the CrCoNi test frames), ELEMENTS="El1 El2 ..." (atom
     types, default: the elements in the frames), NOVIRIAL=1, LAUNCH="srun -n 1",
     PAIR_ARGS="chunk 100" (pair_style arguments, e.g. small chunks to test the chunked mode),
     PERATOM=1: also the per-atom energies (compute pe/atom) and virials (compute
     centroid/stress/atom and stress/atom, the pair style's per-atom path) against the reference's
     (worst Ei, Wi: largest error, eV),
     MODEL_CHECK=1: also compare the file with the checkpoint's PyTorch model (always
     for a MoLE checkpoint; a file merged for one composition needs frames of that
     composition), TOL=1e-4: exit with an error when a worst error
     (eV/atom, eV/A) is above it

The pair style picks its code paths by the GPU, the model and the number of atoms. These
environment variables of the pair style force the paths that one GPU would not take by itself,
so that one GPU can check them all:
  MIRAP_KK_NOGEN=1          ignore the generated readout that matches the model
  MIRAP_KK_DR2=0|1|2|3      architecture-independent readout: 0 off (generic kernels), 1 default
                            (readouts without a generated one, and small systems), 2 in place of
                            a generated one at every size, 3 as 2 checked against the generic kernels
  MIRAP_KK_DR2_ZBG=1        its backward keeps the Z adjoints in global scratch (short team scratch)
  MIRAP_KK_DR2_CSG=1        it reads the mix and probe coefficients from global memory
  MIRAP_KK_DR2_OBMAX=<rows> it stages at most this many dE/dq rows per phase
  MIRAP_KK_GENDIMS=<mask>   kernels compiled with the generated model's dimensions (0 off)
  MIRAP_KK_GENW=<mask>      warp-partitioned generated readout of layer 1 (1 forward, 2 backward)
  MIRAP_KK_MPGENW=<mask>    the same for the message layers
  MIRAP_KK_ANGP_NAC=<atoms> atoms per scratch chunk of the pair-balanced angular force kernel
Build switches for kernel development (kokkos/install.sh): MIRAP_DEV_TIERS="S M" (the generated
readouts of these tiers only), MIRAP_PTXAS=1 (ptxas resource usage at CMake configuration).
"""
import os
import shlex
import subprocess
import sys
import tempfile

import numpy as np
import torch

from mirap.common import ops
from mirap.common.data import read_xyz
from mirap.export import energy_from_file, read_mirap
from mirap.model import MIRAPConfig, geometry_args, message_virial
from mirap.train import build_store

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get("XYZ") or os.path.join(HERE, "..", "..", "tests", "data", "CrCoNi_train.xyz")
NKTV2P = 1.6021765e6          # LAMMPS metal units: pressure conversion

lmp, txt, pt = sys.argv[1:4]
nframes = int(sys.argv[4]) if len(sys.argv) > 4 else 4
lmp_args = sys.argv[5:] or ["-k", "on", "t", "4", "-sf", "kk", "-pk", "kokkos", "newton", "on", "neigh", "half"]
m = read_mirap(txt)
cfg = MIRAPConfig.from_dict(torch.load(pt, map_location="cpu", weights_only=False)["config"])
elements = m["types"]
MODEL_CHECK = cfg.mole_experts > 0 or os.environ.get("MODEL_CHECK", "0") == "1"
if MODEL_CHECK:
    from mirap.train import EFV, load_model
    efv = EFV(load_model(pt, dtype=torch.float64))


def model_reference(frame):
    """The checkpoint's model (a MoLE model reads the frame's composition)."""
    store = build_store([frame], cfg, torch.device("cpu"), torch.float64)
    ei, f, v = efv(store.collate([0]), create_graph=False)
    return (float(ei.detach().sum()), f.detach().numpy(),
            v.detach().sum(0).numpy().reshape(3, 3))


def reference(frame):
    store = build_store([frame], cfg, torch.device("cpu"), torch.float64)
    b = store.collate([0])
    g = geometry_args(b)
    rr = g[0].detach().clone().requires_grad_(True)
    ra = g[1].detach().clone().requires_grad_(True)
    # the file may hold a subset of the checkpoint's elements (--elements)
    remap = torch.tensor([m["types"].index(n) if n in m["types"] else -1 for n in cfg.type_names])
    # one message layer: the per-atom virials' part through its features h (mirap.model.message_virial)
    tap = {} if PERATOM and len(m.get("mp") or []) == 1 else None
    ei = energy_from_file(m, rr, ra, *g[2:6], remap[g[6]], tap=tap)
    grads = torch.autograd.grad(ei.sum(), [rr, ra] + ([tap["h_pairs"]] if tap else []), retain_graph=bool(tap))
    f, v = ops.accumulate_forces_virial(ei.shape[0], g[2], g[3], rr, grads[0], g[4], g[5], ra, grads[1],
                                        torch.float64, rr.device)
    if tap:
        message_virial(v.view(-1, 3, 3), tap, grads[2], rr, ra, *g[2:6])
    v = v.detach().numpy().reshape(-1, 3, 3)        # per atom, [a][b] = sum r_a F_b
    ei = ei.detach().numpy()
    return float(ei.sum()), f.detach().numpy(), v.sum(0), v, ei


def to_lammps_cell(cell):
    """Lower-triangular cell with the same metric (rotation R: new = old @ R)."""
    a, b, c = cell
    ax = np.linalg.norm(a)
    bx = b @ a / ax
    by = np.sqrt(b @ b - bx * bx)
    cx = c @ a / ax
    cy = (b @ c - bx * cx) / by
    cz = np.sqrt(c @ c - cx * cx - cy * cy)
    new = np.array([[ax, 0, 0], [bx, by, 0], [cx, cy, cz]])
    R = np.linalg.solve(cell, new)
    return new, R


# NOVIRIAL=1: the steps without a virial (no pressure in the thermo output): the
# pair style's force path that skips the virial; W is not checked
NOVIRIAL = os.environ.get("NOVIRIAL", "0") == "1"
THERMO_P = "" if NOVIRIAL else " pxx pyy pzz pxy pxz pyz"
PERATOM = os.environ.get("PERATOM", "0") == "1"
CV = [f"c_cv[{k}]" for k in range(1, 10)] + [f"c_sv[{k}]" for k in range(1, 7)] + ["c_pa"] if PERATOM else []
said = set()


def run_lammps(frame, tmp):
    cell = np.asarray(frame["cell"], dtype=np.float64).reshape(3, 3)
    new, R = to_lammps_cell(cell)
    pos = np.asarray(frame["positions"]) @ R
    types = [elements.index(s) + 1 for s in frame["species"]]
    with open(os.path.join(tmp, "frame.data"), "w") as f:
        f.write("mirap check\n\n%d atoms\n%d atom types\n\n" % (len(pos), len(elements)))
        f.write("0 %.12f xlo xhi\n0 %.12f ylo yhi\n0 %.12f zlo zhi\n" % (new[0, 0], new[1, 1], new[2, 2]))
        f.write("%.12f %.12f %.12f xy xz yz\n\nMasses\n\n" % (new[1, 0], new[2, 0], new[2, 1]))
        for t in range(len(elements)):
            f.write("%d 1.0\n" % (t + 1))
        f.write("\nAtoms # atomic\n\n")
        for k, (t, p) in enumerate(zip(types, pos)):
            f.write("%d %d %.12f %.12f %.12f\n" % (k + 1, t, *p))
    with open(os.path.join(tmp, "in.check"), "w") as f:
        f.write(f"""units metal
atom_style atomic
boundary p p p
box tilt large
read_data frame.data
pair_style mirap/kk {os.environ.get("PAIR_ARGS", "")}
pair_coeff * * {os.path.abspath(txt)} {' '.join(elements)}
neighbor 1.0 bin
thermo_style custom step pe vol{THERMO_P}
thermo_modify format float %.12g
{"compute cv all centroid/stress/atom NULL virial" if PERATOM else ""}
{"compute sv all stress/atom NULL virial" if PERATOM else ""}
{"compute pa all pe/atom pair" if PERATOM else ""}
dump d all custom 1 forces.dump id fx fy fz {' '.join(CV)}
dump_modify d sort id format float %.12g
run 0
""")
    launch = shlex.split(os.environ.get("LAUNCH", ""))       # e.g. "srun -n 1" inside a Slurm job
    out = subprocess.run([*launch, lmp, *lmp_args, "-in", "in.check", "-log", "log.check"], cwd=tmp,
                         capture_output=True, text=True)
    if out.returncode:
        # an error->all() under srun aborts before stdout is flushed: the log has it
        lp = os.path.join(tmp, "log.check")
        logt = open(lp).read()[-3000:] if os.path.exists(lp) else "(no log.check)"
        print(out.stdout[-3000:], out.stderr[-3000:], "--- log.check:", logt, sep="\n")
        raise SystemExit(f"LAMMPS failed (exit {out.returncode})")
    for l in out.stdout.splitlines():
        if l.startswith("mirap/kk:") and l not in said:
            said.add(l)
            print(l)
    log = open(os.path.join(tmp, "log.check")).read().splitlines()
    k = [i for i, l in enumerate(log) if l.split()[:2] == ["Step", "PotEng"]][0]
    vals = [float(x) for x in log[k + 1].split()]
    pe, vol, pxx, pyy, pzz, pxy, pxz, pyz = vals[1:] + [0.0] * 6 if NOVIRIAL else vals[1:]
    P = np.array([[pxx, pxy, pxz], [pxy, pyy, pyz], [pxz, pyz, pzz]])
    W = P * vol / NKTV2P
    d = open(os.path.join(tmp, "forces.dump")).read().splitlines()
    i0 = [k for k, l in enumerate(d) if l.startswith("ITEM: ATOMS id fx fy fz")][0] + 1
    cols = np.array([[float(x) for x in l.split()[1:]] for l in d[i0:i0 + len(pos)]])
    fl = cols[:, :3]
    wc = ws = ea = None
    if PERATOM:
        ea = cols[:, 18]
        # stress x volume = -W (bar A^3); centroid order xx yy zz xy xz yz yx zx zy, xy = r_x F_y
        c = -cols[:, 3:12] / NKTV2P
        wc = c[:, [0, 3, 4, 6, 1, 5, 7, 8, 2]].reshape(-1, 3, 3)
        s = -cols[:, 12:18] / NKTV2P
        ws = s[:, [0, 3, 4, 3, 1, 5, 4, 5, 2]].reshape(-1, 3, 3)
        wc, ws = R @ wc @ R.T, R @ ws @ R.T
    # back to the original frame
    return pe, fl @ R.T, R @ W @ R.T, wc, ws, ea


frames = read_xyz(DATA)[:nframes]
# the atom types are the elements present in the frames (the pair style
# selects them from a many-element model); ELEMENTS="Ni Cr Co" sets the order
present = {sp for fr in frames for sp in fr["species"]}
elements = (os.environ["ELEMENTS"].split() if os.environ.get("ELEMENTS")
            else [e for e in elements if e in present])
worst = {"E": 0.0, "F": 0.0, "W": 0.0}
if PERATOM:
    worst.update({"Ei": 0.0, "Wi centroid": 0.0, "Wi stress/atom": 0.0})
for n, fr in enumerate(frames):
    e_ref, f_ref, w_ref, wi_ref, ei_ref = reference(fr)
    with tempfile.TemporaryDirectory() as tmp:
        e, f, w, wc, ws, ea = run_lammps(fr, tmp)
    na = len(f_ref)
    de = abs(e - e_ref) / na
    df = np.abs(f - f_ref).max()
    dw = 0.0 if NOVIRIAL else np.abs(w - w_ref).max() / na
    worst.update({"E": max(worst["E"], de), "F": max(worst["F"], df), "W": max(worst["W"], dw)})
    print(f"frame {n}: {na} atoms  |dE|/N {de:.2e} eV  max|dF| {df:.2e} eV/A  "
          f"max|dW|/N {dw:.2e} eV   (|F| max {np.abs(f_ref).max():.2f})")
    if PERATOM:
        dea = np.abs(ea - ei_ref).max()
        dc = np.abs(wc - wi_ref).max()
        dsym = np.abs(ws - 0.5 * (wi_ref + wi_ref.transpose(0, 2, 1))).max()
        worst["Ei"] = max(worst["Ei"], dea)
        worst["Wi centroid"] = max(worst["Wi centroid"], dc)
        worst["Wi stress/atom"] = max(worst["Wi stress/atom"], dsym)
        print(f"         per atom: max|dEi| {dea:.2e} eV  centroid max|dWi| {dc:.2e} eV  "
              f"stress/atom (symmetric part) {dsym:.2e} eV  "
              f"(|Wi| max {np.abs(wi_ref).max():.2f}; sum - W {np.abs(wc.sum(0) - w).max():.1e})")
    if MODEL_CHECK:
        e_m, f_m, w_m = model_reference(fr)
        dm = {"E": abs(e_m - e_ref) / na, "F": np.abs(f_m - f_ref).max(),
              "W": np.abs(w_m - w_ref).max() / na}
        worst.update({f"{k} model-file": max(worst.get(f"{k} model-file", 0.0), v)
                      for k, v in dm.items()})
        print(f"         PyTorch model vs file: |dE|/N {dm['E']:.2e}  max|dF| {dm['F']:.2e}  "
              f"max|dW|/N {dm['W']:.2e}")
print("worst:", {k: f"{v:.2e}" for k, v in worst.items()})
tol = float(os.environ.get("TOL", "inf"))
bad = {k: v for k, v in worst.items() if not v <= tol}
if bad:
    raise SystemExit(f"errors above TOL={tol:g}: " + ", ".join(f"{k} {v:.2e}" for k, v in bad.items()))
