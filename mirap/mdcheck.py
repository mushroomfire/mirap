# Copyright 2025 Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""
Correctness checks of an MD engine running a MIRAP checkpoint, against the
model itself (:class:`mirap.calculator.MIRAPCalculator`, float64, eager)::

    mirap mdcheck CKPT --engine lammps --lmp LMP \\
        --pair "pair_style mirap/kk" --coeff "pair_coeff * * model.txt {elements}" \\
        [--lmp-args "-k on g 1 -sf kk -pk kokkos newton on neigh half"] [--launch "srun -n {n}"] [--ranks 2]
    mirap mdcheck CKPT --engine mdcalc [--dtype float32] [--compile auto]

Common: ``--elements "Cr Co Ni"`` (the alloy, default the model's first
three), ``--sizes "5 9"`` (fcc cells of 4 n³ atoms), ``--precision`` (the
engine's arithmetic, sets the tolerances: f32 or f64), ``--out report.json``.

The checks, on random fcc alloys of every size (displaced 0.08 Å):

1. **single point**: energy per atom, every force and the stress against the
   reference, for each size, for the full alloy and for its first element alone;
2. **repeatability**: the largest cell three times in fresh processes (fresh
   calculators): the spread of the forces (a run-dependent result is a bug);
3. **trajectory**: NVE at ``--temperature`` for ``--steps`` steps (1 fs; the
   neighbour lists are rebuilt on the way), the configuration and the engine's
   forces every ``--every`` steps against the reference on that configuration;
4. **energy conservation**: the drift of the total energy over that run
   (meV/atom/ps, from a linear fit);
5. **ranks** (LAMMPS, ``--ranks n``): run 0 of the largest cell on n MPI ranks
   against one rank.

Every check prints PASS / FAIL against its tolerance; the exit status is 1 if
any fails. The tolerances (``--tol-*``) default to the precision: float32
engines at the level of float32 rounding of these models, float64 engines at
float64 rounding.
"""

import argparse
import json
import os
import shlex
import subprocess
import sys
import tempfile
import time

import numpy as np

NKTV2P = 1.6021765e6          # LAMMPS metal units: bar = eV/Å³ × NKTV2P
EV_A3_GPA = 160.21766208
TOL = {   # precision: (dE meV/atom, dF max meV/Å, dF mean meV/Å, dS max GPa, repeat dF max meV/Å, drift meV/atom/ps)
    "f32": dict(e=0.1, f_max=5.0, f_mean=0.5, s=0.01, rep=1.0, drift=1.0),
    "f64": dict(e=1e-6, f_max=1e-5, f_mean=1e-6, s=1e-7, rep=1e-5, drift=1.0),
}


def alloy(n: int, elements, a: float, seed: int, disp: float = 0.08):
    """A random fcc solid solution of 4 n³ atoms, the elements in equal shares
    (as near as the count allows), positions displaced (normal, ``disp`` Å)."""
    from ase.build import bulk
    rng = np.random.default_rng(seed)
    at = bulk("Cu", "fcc", a=a, cubic=True) * (n, n, n)
    sym = np.array([elements[k % len(elements)] for k in range(len(at))])
    rng.shuffle(sym)
    at.set_chemical_symbols(sym.tolist())
    at.positions += rng.normal(0.0, disp, at.positions.shape)
    at.wrap()
    return at


class Reference:
    """The checkpoint's energy, forces and stress in float64, eager."""

    def __init__(self, ckpt: str, device: str):
        import torch
        from .calculator import MIRAPCalculator
        self.calc = MIRAPCalculator(ckpt, device=device, dtype=torch.float64)

    def __call__(self, atoms):
        a = atoms.copy()
        a.calc = self.calc
        return a.get_potential_energy(), a.get_forces().copy(), a.get_stress(voigt=False).copy()


# --------------------------------------------------------------------------- engines
class MDCalcEngine:
    """mirap.calculator.MIRAPMDCalculator (ASE), a fresh calculator per call."""

    def __init__(self, ckpt, device, dtype, compile_):
        self.ckpt, self.device, self.dtype, self.compile = ckpt, device, dtype, compile_

    def _calc(self):
        import torch
        from .calculator import MIRAPMDCalculator
        c = {"true": True, "false": False}.get(self.compile, self.compile)
        return MIRAPMDCalculator(self.ckpt, device=self.device, dtype=getattr(torch, self.dtype), compile=c,
                                 compile_after=0 if c == "auto" else 1000)

    def single(self, atoms):
        a = atoms.copy()
        a.calc = self._calc()
        return a.get_potential_energy(), a.get_forces().copy(), a.get_stress(voigt=False).copy()

    def trajectory(self, atoms, steps, every, temperature, seed):
        from ase import units
        from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary
        from ase.md.verlet import VelocityVerlet
        a = atoms.copy()
        a.calc = self._calc()
        MaxwellBoltzmannDistribution(a, temperature_K=temperature, rng=np.random.default_rng(seed))
        Stationary(a)
        dyn = VelocityVerlet(a, timestep=1.0 * units.fs)
        frames, etot = [], []

        def record():
            frames.append((a.positions.copy(), a.get_forces().copy()))
            etot.append((dyn.nsteps, a.get_potential_energy() + a.get_kinetic_energy()))
        dyn.attach(record, interval=every)
        dyn.run(steps)
        return frames, etot


class LammpsEngine:
    """A LAMMPS binary with the pair style lines given (``{elements}`` in
    ``--coeff`` is replaced by the element list)."""

    def __init__(self, lmp, pair, coeff, lmp_args, launch, elements):
        self.lmp, self.pair, self.coeff = lmp, pair, coeff.replace("{elements}", " ".join(elements))
        self.args = shlex.split(lmp_args)
        self.launch, self.elements = launch, list(elements)

    def _write_data(self, atoms, path):
        cell = np.asarray(atoms.cell)
        if np.abs(cell - np.diag(np.diag(cell))).max() > 1e-12:
            raise ValueError("mdcheck writes orthorhombic cells only")
        masses = {s: float(m) for s, m in zip(atoms.get_chemical_symbols(), atoms.get_masses())}
        with open(path, "w") as f:
            f.write(f"mirap mdcheck\n\n{len(atoms)} atoms\n{len(self.elements)} atom types\n\n")
            for k, ax in enumerate("xyz"):
                f.write(f"0 {cell[k, k]:.12f} {ax}lo {ax}hi\n")
            f.write("\nMasses\n\n")
            for t, s in enumerate(self.elements):
                f.write(f"{t + 1} {masses.get(s, 1.0):.6f}\n")
            f.write("\nAtoms # atomic\n\n")
            for k, (s, p) in enumerate(zip(atoms.get_chemical_symbols(), atoms.positions)):
                f.write(f"{k + 1} {self.elements.index(s) + 1} {p[0]:.12f} {p[1]:.12f} {p[2]:.12f}\n")

    def _run(self, tmp, body, ranks=1):
        with open(os.path.join(tmp, "in.check"), "w") as f:
            f.write(f"units metal\natom_style atomic\nboundary p p p\nread_data cell.data\n"
                    f"{self.pair}\n{self.coeff}\nneighbor 1.0 bin\n{body}")
        launch = shlex.split(self.launch.replace("{n}", str(ranks))) if self.launch else []
        out = subprocess.run([*launch, self.lmp, *self.args, "-in", "in.check", "-log", "log.check"], cwd=tmp,
                             capture_output=True, text=True)
        if out.returncode:
            lp = os.path.join(tmp, "log.check")
            tail = open(lp).read()[-2000:] if os.path.exists(lp) else out.stdout[-2000:] + out.stderr[-2000:]
            raise RuntimeError(f"LAMMPS failed (exit {out.returncode}):\n{tail}")
        return open(os.path.join(tmp, "log.check")).read().splitlines()

    @staticmethod
    def _thermo(log, first):
        """The thermo rows (lists of floats) of the run whose header starts with
        ``first``, up to its ``Loop time`` line; other lines inside the table
        (messages a style prints at its first step) are skipped."""
        rows, on, width = [], False, 0
        for line in log:
            w = line.split()
            if w[:1] == [first]:
                on, width = True, len(w)
                continue
            if on:
                if line.startswith("Loop time"):
                    on = False
                    continue
                try:
                    row = [float(x) for x in w]
                except ValueError:
                    continue
                if len(row) == width:
                    rows.append(row)
        return rows

    @staticmethod
    def _dump_frames(path):
        lines = open(path).read().splitlines()
        frames, i = [], 0
        while i < len(lines):
            if lines[i].startswith("ITEM: NUMBER OF ATOMS"):
                n = int(lines[i + 1])
            if lines[i].startswith("ITEM: ATOMS"):
                frames.append(np.array([[float(x) for x in l.split()] for l in lines[i + 1:i + 1 + n]]))
                i += n
            i += 1
        return frames

    def single(self, atoms, ranks=1):
        with tempfile.TemporaryDirectory() as tmp:
            self._write_data(atoms, os.path.join(tmp, "cell.data"))
            log = self._run(tmp, "compute pv all pressure NULL virial\n"
                                 "thermo_style custom step pe c_pv[1] c_pv[2] c_pv[3] c_pv[4] c_pv[5] c_pv[6]\n"
                                 "thermo_modify format float %.14g\n"
                                 "dump d all custom 1 f.dump id fx fy fz\n"
                                 "dump_modify d sort id format float %.14g\nrun 0\n", ranks)
            row = self._thermo(log, "Step")[0]
            f = self._dump_frames(os.path.join(tmp, "f.dump"))[0][:, 1:4]
        pe, (pxx, pyy, pzz, pxy, pxz, pyz) = row[1], row[2:8]
        P = np.array([[pxx, pxy, pxz], [pxy, pyy, pyz], [pxz, pyz, pzz]])
        return pe, f, -P / NKTV2P                       # stress, ASE sign (tensile positive), eV/Å³

    def trajectory(self, atoms, steps, every, temperature, seed):
        with tempfile.TemporaryDirectory() as tmp:
            self._write_data(atoms, os.path.join(tmp, "cell.data"))
            log = self._run(tmp, f"velocity all create {temperature} {seed} mom yes rot yes dist gaussian\n"
                                 "fix 1 all nve\ntimestep 0.001\n"
                                 f"thermo_style custom step pe ke etotal\nthermo {every}\n"
                                 "thermo_modify format float %.14g\n"
                                 f"dump d all custom {every} t.dump id x y z fx fy fz\n"
                                 f"dump_modify d sort id format float %.14g\nrun {steps}\n")
            rows = self._thermo(log, "Step")
            dumps = self._dump_frames(os.path.join(tmp, "t.dump"))
        frames = [(d[:, 1:4], d[:, 4:7]) for d in dumps]
        return frames, [(r[0], r[3]) for r in rows]


# --------------------------------------------------------------------------- checks
def main(argv=None):
    ap = argparse.ArgumentParser(prog="mirap mdcheck", description=__doc__.split("\n\n")[0])
    ap.add_argument("checkpoint")
    ap.add_argument("--engine", choices=("lammps", "mdcalc"), required=True)
    ap.add_argument("--lmp")
    ap.add_argument("--pair", default="pair_style mirap/kk")
    ap.add_argument("--coeff", default="pair_coeff * * mirap.txt {elements}")
    ap.add_argument("--lmp-args", default="-k on g 1 -sf kk -pk kokkos newton on neigh half")
    ap.add_argument("--launch", default="", help='e.g. "srun -n {n}" (needed for --ranks)')
    ap.add_argument("--ranks", type=int, default=1)
    ap.add_argument("--dtype", default="float32", help="mdcalc: the run precision")
    ap.add_argument("--compile", default="auto", help="mdcalc: true, false or auto")
    ap.add_argument("--device", default="cuda", help="mdcalc engine and the reference")
    ap.add_argument("--elements")
    ap.add_argument("--lattice", type=float, default=3.57, help="fcc lattice constant (Å)")
    ap.add_argument("--sizes", default="5 9", help="fcc cells of 4 n³ atoms")
    ap.add_argument("--structure", help="every check on this cell (ASE-readable, orthorhombic; .data: LAMMPS "
                    "atomic) instead of the fcc solid solutions: for systems an fcc cell does not suit")
    ap.add_argument("--precision", choices=("f32", "f64"), default="f32")
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--every", type=int, default=100)
    ap.add_argument("--temperature", type=float, default=600.0)
    ap.add_argument("--seed", type=int, default=7)
    for k in TOL["f32"]:
        ap.add_argument(f"--tol-{k.replace('_', '-')}", type=float)
    ap.add_argument("--out")
    args = ap.parse_args(argv)
    tol = {k: getattr(args, f"tol_{k}") if getattr(args, f"tol_{k}") is not None else v
           for k, v in TOL[args.precision].items()}

    import torch
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    types = list(ck["config"]["type_names"])
    elements = args.elements.split() if args.elements else types[:3]
    ref = Reference(args.checkpoint, args.device)
    if args.engine == "lammps":
        if not args.lmp:
            ap.error("--engine lammps needs --lmp")
        eng = LammpsEngine(args.lmp, args.pair, args.coeff, args.lmp_args, args.launch, elements)
    else:
        eng = MDCalcEngine(args.checkpoint, args.device, args.dtype, args.compile)
    sizes = [int(s) for s in args.sizes.split()]
    report = {"checkpoint": args.checkpoint, "engine": args.engine, "precision": args.precision,
              "elements": elements, "tolerances": tol, "checks": []}
    failed = 0

    def verdict(name, values, limits):
        nonlocal failed
        ok = all(values[k] <= limits[k] for k in limits)
        failed += not ok
        report["checks"].append({"check": name, **values, "pass": ok})
        vals = "  ".join(f"{k} {v:.3g}" for k, v in values.items())
        print(f"{'PASS' if ok else 'FAIL'}  {name:42s} {vals}", flush=True)

    def compare(e, f, s, e0, f0, s0, n):
        return {"dE_meV_atom": abs(e - e0) / n * 1e3, "dF_max_meV_A": float(np.abs(f - f0).max()) * 1e3,
                "dF_mean_meV_A": float(np.abs(f - f0).mean()) * 1e3,
                "dS_max_GPa": float(np.abs(s - s0).max()) * EV_A3_GPA}

    lim1 = {"dE_meV_atom": tol["e"], "dF_max_meV_A": tol["f_max"], "dF_mean_meV_A": tol["f_mean"],
            "dS_max_GPa": tol["s"]}
    # 1. single points
    if args.structure:
        from ase.io import read
        big = (read(args.structure, format="lammps-data", style="atomic") if args.structure.endswith(".data")
               else read(args.structure))
        if not set(big.get_chemical_symbols()) <= set(elements):
            ap.error(f"--structure has elements outside --elements {' '.join(elements)}")
        cases = [("structure", big)]
    else:
        cases = [(label, alloy(n, els, args.lattice, args.seed + n)) for n in sizes
                 for label, els in (("alloy", elements), (elements[0], elements[:1]))]
        big = alloy(sizes[-1], elements, args.lattice, args.seed + 1000)
    for label, at in cases:
        e0, f0, s0 = ref(at)
        e, f, s = eng.single(at)
        verdict(f"single point {label} {len(at)} atoms", compare(e, f, s, e0, f0, s0, len(at)), lim1)
    # 2. repeatability
    runs = [eng.single(big) for _ in range(3)]
    spread = max(float(np.abs(r[1] - runs[0][1]).max()) for r in runs[1:]) * 1e3
    verdict(f"repeatability {len(big)} atoms (3 runs)", {"spread_F_max_meV_A": spread},
            {"spread_F_max_meV_A": tol["rep"]})
    # 3. + 4. trajectory and energy conservation
    t0 = time.time()
    frames, etot = eng.trajectory(big, args.steps, args.every, args.temperature, args.seed)
    # every recorded step must be there (a lost thermo row would pass the drift check unseen)
    expect = args.steps // args.every + 1
    verdict(f"trajectory output {expect} thermo rows and frames",
            {"missing_rows": expect - len(etot), "missing_frames": expect - len(frames)},
            {"missing_rows": 0, "missing_frames": 0})
    worst = {"dF_max_meV_A": 0.0, "dF_mean_meV_A": 0.0}
    for pos, f in frames:
        at = big.copy()
        at.positions = pos
        _, f0, _ = ref(at)
        worst["dF_max_meV_A"] = max(worst["dF_max_meV_A"], float(np.abs(f - f0).max()) * 1e3)
        worst["dF_mean_meV_A"] = max(worst["dF_mean_meV_A"], float(np.abs(f - f0).mean()) * 1e3)
    verdict(f"trajectory {len(big)} atoms, {len(frames)} frames, {args.steps} steps", worst,
            {"dF_max_meV_A": tol["f_max"], "dF_mean_meV_A": tol["f_mean"]})
    st = np.array(etot)
    slope = np.polyfit(st[:, 0] * 1e-3, st[:, 1], 1)[0] / len(big) * 1e3 if len(st) > 1 else 0.0
    verdict(f"NVE drift {args.temperature:g} K, {args.steps} fs", {"drift_meV_atom_ps": abs(slope),
            "dE_tot_max_meV_atom": float(np.abs(st[:, 1] - st[0, 1]).max()) / len(big) * 1e3},
            {"drift_meV_atom_ps": tol["drift"]})
    report["trajectory_seconds"] = time.time() - t0
    # 5. ranks
    if args.engine == "lammps" and args.ranks > 1:
        e1, f1, s1 = eng.single(big, 1)
        en, fn, sn = eng.single(big, args.ranks)
        verdict(f"{args.ranks} ranks vs 1, {len(big)} atoms", compare(en, fn, sn, e1, f1, s1, len(big)), lim1)
    print(f"{'ALL PASS' if not failed else f'{failed} FAILED'}", flush=True)
    if args.out:
        json.dump(report, open(args.out, "w"), indent=1)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
