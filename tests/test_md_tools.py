# Copyright 2025 Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""The MD stability check (mirap/mdcheck.py: the LAMMPS engine against a
stand-in executable, the CLI's argument errors, NVE energy conservation of the
MD calculator), on a tiny CrCoNi model in float64."""

import json
import stat
import sys
import textwrap

import numpy as np
import pytest
import torch

pytest.importorskip("ase")
from ase import Atoms                                       # noqa: E402

from mirap import mdcheck                                   # noqa: E402
from mirap.common.data import read_xyz                      # noqa: E402
from mirap.model import MIRAPConfig, MIRAPModel             # noqa: E402
from mirap.train import (build_store, fit_energy_reference,  # noqa: E402
                         save_checkpoint)
from test_extrapolation import BASE, DATA                   # noqa: E402

F64 = torch.float64
ELEMENTS = ["Cr", "Co", "Ni"]


@pytest.fixture(scope="module")
def ckpt(tmp_path_factory):
    path = str(tmp_path_factory.mktemp("mdtools") / "model.pt")
    torch.manual_seed(0)
    frames = read_xyz(DATA)[:3]
    m = MIRAPModel(MIRAPConfig(**BASE, zbl=2.0), dtype=F64)
    store = build_store(frames, m.cfg, torch.device("cpu"), F64)
    with torch.no_grad():
        m.w_out.normal_(0.0, 0.3)         # a nonzero potential: the forces must matter
    fit_energy_reference(m, store)
    m.calibrate([store.collate(list(range(store.n)))])
    save_checkpoint(path, m)
    return path


# ---------------------------------------------------------------------------
# mdcheck: a LAMMPS stand-in with a known potential
# ---------------------------------------------------------------------------

A_LAT = 3.6            # period of the stand-in potential (Å)
AMP = 0.1              # eV
K_B = 8.617333262e-5   # eV/K
NKTV2P = mdcheck.NKTV2P
PRESSURE = np.array([1000.0, 2000.0, 3000.0, 400.0, 500.0, 600.0])   # bar, fixed

# Reads the data file and input script written by mdcheck.LammpsEngine, then
# writes the thermo log and dump files the engine parses back. The potential
# is E = -AMP * sum cos(2 pi x / A_LAT) over atoms and axes.
FAKE_LMP = textwrap.dedent('''\
    #!{python}
    import os, re, sys
    import numpy as np
    A_LAT, AMP, K_B = {a}, {amp}, {kb}
    PRESSURE = {pressure}
    args = sys.argv[1:]
    script = open(args[args.index("-in") + 1]).read()
    logname = args[args.index("-log") + 1]
    if os.environ.get("FAKE_LMP_FAIL"):
        open(logname, "w").write("ERROR: Unknown pair style mirap/kk\\n")
        sys.exit(3)
    lines = open("cell.data").read().splitlines()
    n = int(lines[2].split()[0])
    masses = {{}}
    ib = lines.index("Masses") + 2
    while lines[ib].strip():
        t, m = lines[ib].split()
        masses[int(t)] = float(m)
        ib += 1
    ia = lines.index("Atoms # atomic") + 2
    rows = [l.split() for l in lines[ia:ia + n]]
    pos = np.array([[float(v) for v in r[2:5]] for r in rows])
    mass = np.array([masses[int(r[1])] for r in rows]) * 1.0364269e-4        # eV ps^2 / A^2
    ranks = int(os.environ.get("FAKE_LMP_RANKS", "1"))

    def energy_forces(x):
        w = 2 * np.pi / A_LAT
        return -AMP * np.cos(w * x).sum(), -AMP * w * np.sin(w * x)

    def dump(f, step, cols):
        f.write(f"ITEM: TIMESTEP\\n{{step}}\\nITEM: NUMBER OF ATOMS\\n{{n}}\\nITEM: BOX BOUNDS pp pp pp\\n"
                "0 1\\n0 1\\n0 1\\nITEM: ATOMS id " + " ".join(cols[0]) + "\\n")
        for k in range(n):
            f.write(str(k + 1) + " " + " ".join(f"{{v:.14g}}" for v in cols[1][k]) + "\\n")

    log = open(logname, "w")
    log.write("LAMMPS stand-in\\n")
    if "run 0" in script:
        e, f = energy_forces(pos)
        if ranks > 1:
            f = f.copy()
            f[0, 0] += 1e-3
        log.write("   Step   PotEng   c_pv[1] c_pv[2] c_pv[3] c_pv[4] c_pv[5] c_pv[6]\\n")
        log.write(f"   0 {{e:.14g}} " + " ".join(f"{{p:.14g}}" for p in PRESSURE) + "\\n")
        log.write("Loop time of 0.1 on 1 procs for 0 steps with %d atoms\\n" % n)
        with open("f.dump", "w") as d:
            dump(d, 0, (["fx", "fy", "fz"], f))
    else:
        steps = int(re.search(r"^run (\\d+)", script, re.M).group(1))
        every = int(re.search(r"^thermo (\\d+)", script, re.M).group(1))
        temp, seed = re.search(r"^velocity all create (\\S+) (\\S+)", script, re.M).groups()
        v = np.random.default_rng(int(seed)).normal(size=(n, 3)) * np.sqrt(K_B * float(temp) / mass)[:, None]
        v -= (mass[:, None] * v).sum(0) / mass.sum()
        dt = 0.001
        log.write("   Step   PotEng   KinEng   TotEng\\n")
        td = open("t.dump", "w")
        for step in range(steps + 1):
            e, f = energy_forces(pos)
            if step:
                v += 0.5 * dt * f / mass[:, None]
            if step % every == 0:
                ke = 0.5 * (mass[:, None] * v * v).sum()
                log.write(f"   {{step}} {{e:.14g}} {{ke:.14g}} {{e + ke:.14g}}\\n")
                dump(td, step, (["x", "y", "z", "fx", "fy", "fz"], np.hstack([pos, f])))
            v += 0.5 * dt * f / mass[:, None]
            pos = pos + dt * v
        log.write("Loop time of 0.1 on 1 procs for %d steps with %d atoms\\n" % (steps, n))
''').format(python=sys.executable, a=A_LAT, amp=AMP, kb=K_B, pressure=PRESSURE.tolist())


class StandInReference:
    """The stand-in's potential, as mdcheck.Reference returns it."""

    def __init__(self, *args, **kw):
        pass

    def __call__(self, atoms):
        w = 2 * np.pi / A_LAT
        x = atoms.positions
        s = -PRESSURE[[0, 3, 4, 3, 1, 5, 4, 5, 2]].reshape(3, 3) / NKTV2P
        return -AMP * np.cos(w * x).sum(), -AMP * w * np.sin(w * x), s


@pytest.fixture
def fake_lmp(tmp_path):
    path = tmp_path / "lmp_fake"
    path.write_text(FAKE_LMP)
    path.chmod(path.stat().st_mode | stat.S_IEXEC)
    return str(path)


@pytest.fixture
def small_cell():
    return mdcheck.alloy(2, ELEMENTS, A_LAT, 1)


def test_lammps_engine_single_point_converts_units_and_order(fake_lmp, small_cell):
    """Energy and forces come back in the atom order of the data file; the
    pressure tensor (bar, compressive positive) becomes the ASE stress in eV/Å^3."""
    eng = mdcheck.LammpsEngine(fake_lmp, "pair_style x", "pair_coeff * * m {elements}", "", "", ELEMENTS)
    e, f, s = eng.single(small_cell)
    e0, f0, s0 = StandInReference()(small_cell)
    assert e == pytest.approx(e0, abs=1e-10)
    np.testing.assert_allclose(f, f0, atol=1e-10)
    np.testing.assert_allclose(s, s0, rtol=1e-12)
    assert s[0, 1] == s[1, 0] and s[0, 0] < 0           # P_xx > 0 is compressive: negative ASE stress


def test_lammps_engine_trajectory_rows_and_conservation(fake_lmp, small_cell):
    eng = mdcheck.LammpsEngine(fake_lmp, "pair_style x", "pair_coeff * * m {elements}", "", "", ELEMENTS)
    frames, etot = eng.trajectory(small_cell, steps=20, every=5, temperature=300.0, seed=3)
    assert [step for step, _ in etot] == [0, 5, 10, 15, 20] and len(frames) == 5
    pos, f = frames[2]
    assert pos.shape == f.shape == (len(small_cell), 3)
    np.testing.assert_allclose(f, StandInReference()(Atoms(positions=pos, cell=small_cell.cell, pbc=True))[1],
                               atol=1e-10)
    assert np.ptp([e for _, e in etot]) < 1e-3          # NVE: total energy constant to the integrator's error


def test_lammps_engine_writes_the_data_file_it_is_given(small_cell, tmp_path):
    """The data file lists every atom with the type index of its element and the box of the cell."""
    eng = mdcheck.LammpsEngine("lmp", "ps", "pc {elements}", "", "", ELEMENTS)
    assert eng.coeff == "pc Cr Co Ni"
    path = str(tmp_path / "cell.data")
    eng._write_data(small_cell, path)
    lines = open(path).read().splitlines()
    assert "32 atoms" in lines and "3 atom types" in lines
    i = lines.index("Atoms # atomic") + 2
    rows = [l.split() for l in lines[i:i + 32]]
    assert [ELEMENTS[int(r[1]) - 1] for r in rows] == small_cell.get_chemical_symbols()
    np.testing.assert_allclose([[float(v) for v in r[2:5]] for r in rows], small_cell.positions, atol=1e-10)
    box = [float(l.split()[1]) for l in lines if l.endswith(("xhi", "yhi", "zhi"))]
    np.testing.assert_allclose(box, small_cell.cell.diagonal())
    masses = lines[lines.index("Masses") + 2:lines.index("Masses") + 5]
    assert [m.split()[0] for m in masses] == ["1", "2", "3"] and float(masses[0].split()[1]) == pytest.approx(51.9961, rel=1e-3)


def test_lammps_engine_rejects_triclinic_cells(small_cell, tmp_path):
    eng = mdcheck.LammpsEngine("lmp", "ps", "pc", "", "", ELEMENTS)
    small_cell.set_cell(small_cell.cell @ np.array([[1, 0, 0], [0.1, 1, 0], [0, 0, 1]]))
    with pytest.raises(ValueError, match="orthorhombic"):
        eng._write_data(small_cell, str(tmp_path / "cell.data"))


def test_lammps_failure_reports_the_log_tail(fake_lmp, small_cell, monkeypatch):
    monkeypatch.setenv("FAKE_LMP_FAIL", "1")
    eng = mdcheck.LammpsEngine(fake_lmp, "ps", "pc", "", "", ELEMENTS)
    with pytest.raises(RuntimeError, match=r"LAMMPS failed \(exit 3\)[\s\S]*Unknown pair style"):
        eng.single(small_cell)


def test_launcher_gets_the_rank_count(fake_lmp, small_cell):
    """``{n}`` in --launch becomes the number of ranks; the stand-in reads it
    from the environment the launcher sets, and its rank-dependent force shows."""
    eng = mdcheck.LammpsEngine(fake_lmp, "ps", "pc", "", "env FAKE_LMP_RANKS={n}", ELEMENTS)
    f1 = eng.single(small_cell, ranks=1)[1]
    f3 = eng.single(small_cell, ranks=3)[1]
    assert abs(f3 - f1).max() == pytest.approx(1e-3, abs=1e-9)


@pytest.fixture
def stand_in_checkpoint(tmp_path, monkeypatch):
    """A file with only the config mdcheck reads, and the stand-in reference."""
    path = str(tmp_path / "m.pt")
    torch.save({"config": {"type_names": ELEMENTS}}, path)
    monkeypatch.setattr(mdcheck, "Reference", StandInReference)
    return path


def lammps_args(fake, *extra):
    return ["--engine", "lammps", "--lmp", fake, "--lmp-args", "", "--precision", "f64",
            "--lattice", str(A_LAT), "--sizes", "2", "--steps", "20", "--every", "10", *extra]


def test_main_lammps_all_checks_pass(stand_in_checkpoint, fake_lmp, tmp_path, capsys):
    out = tmp_path / "report.json"
    assert mdcheck.main([stand_in_checkpoint, *lammps_args(fake_lmp), "--out", str(out)]) == 0
    rep = json.load(open(out))
    names = [c["check"] for c in rep["checks"]]
    assert names[:2] == ["single point alloy 32 atoms", "single point Cr 32 atoms"]
    assert any(n.startswith("repeatability") for n in names) and any(n.startswith("NVE drift") for n in names)
    assert all(c["pass"] for c in rep["checks"]) and rep["elements"] == ELEMENTS
    text = capsys.readouterr().out
    assert "ALL PASS" in text and "FAIL" not in text


def test_main_lammps_ranks_check_fails_when_ranks_disagree(stand_in_checkpoint, fake_lmp, capsys):
    args = lammps_args(fake_lmp, "--ranks", "2", "--launch", "env FAKE_LMP_RANKS={n}")
    assert mdcheck.main([stand_in_checkpoint, *args]) == 1
    text = capsys.readouterr().out
    assert "FAIL  2 ranks vs 1, 32 atoms" in text and "1 FAILED" in text


def test_main_lammps_needs_the_executable(stand_in_checkpoint, capsys):
    with pytest.raises(SystemExit) as e:
        mdcheck.main([stand_in_checkpoint, "--engine", "lammps"])
    assert e.value.code == 2 and "--engine lammps needs --lmp" in capsys.readouterr().err


def test_main_structure_with_foreign_elements_is_refused(stand_in_checkpoint, tmp_path, capsys):
    from ase.io import write
    at = mdcheck.alloy(2, ["Cr", "Cu"], A_LAT, 0)
    write(tmp_path / "cu.extxyz", at)
    with pytest.raises(SystemExit) as e:
        mdcheck.main([stand_in_checkpoint, "--engine", "mdcalc", "--device", "cpu", "--structure",
                      str(tmp_path / "cu.extxyz")])
    assert e.value.code == 2 and "elements outside --elements Cr Co Ni" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# mdcheck: the MD calculator on a real model
# ---------------------------------------------------------------------------

def test_mdcalc_nve_conserves_energy_and_records_every_interval(ckpt):
    at = mdcheck.alloy(2, ELEMENTS, 3.6, 0)
    eng = mdcheck.MDCalcEngine(ckpt, "cpu", "float64", "false")
    frames, etot = eng.trajectory(at, steps=30, every=10, temperature=300.0, seed=1)
    assert [s for s, _ in etot] == [0, 10, 20, 30] and len(frames) == 4
    e = np.array([x for _, x in etot])
    assert np.abs(e - e[0]).max() / len(at) < 2e-3        # eV/atom over 30 fs
    assert not np.allclose(frames[0][0], frames[-1][0])   # the atoms moved


def test_mdcalc_single_point_matches_the_reference(ckpt):
    at = mdcheck.alloy(2, ELEMENTS, 3.6, 2)
    e, f, s = mdcheck.MDCalcEngine(ckpt, "cpu", "float64", "false").single(at)
    e0, f0, s0 = mdcheck.Reference(ckpt, "cpu")(at)
    assert abs(e - e0) / len(at) < 1e-9 and np.abs(f - f0).max() < 1e-8 and np.abs(s - s0).max() < 1e-10
