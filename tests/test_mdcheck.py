# Copyright 2025 Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""mirap.mdcheck on the MD calculator (CPU, float64): every check passes for
every model variant of md_models, and a broken engine fails them."""

import json

import numpy as np
import pytest

pytest.importorskip("ase")
import md_models                                     # noqa: E402

from mirap import mdcheck                             # noqa: E402

ckpt = md_models.ckpt
ARGS = ["--engine", "mdcalc", "--device", "cpu", "--dtype", "float64", "--compile", "false",
        "--precision", "f64", "--elements", "Cr Co Ni", "--lattice", "3.6", "--sizes", "2",
        "--steps", "20", "--every", "10"]


def test_passes(ckpt, tmp_path):
    out = tmp_path / "report.json"
    assert mdcheck.main([ckpt, *ARGS, "--out", str(out)]) == 0
    rep = json.load(open(out))
    assert rep["checks"] and all(c["pass"] for c in rep["checks"])


def test_detects_wrong_forces(ckpt, monkeypatch):
    """An engine whose forces are off by 1 meV/Å on one atom fails the
    single-point and trajectory checks."""
    single = mdcheck.MDCalcEngine.single

    def wrong(self, atoms):
        e, f, s = single(self, atoms)
        f = f.copy()
        f[0, 0] += 1e-3
        return e, f, s
    monkeypatch.setattr(mdcheck.MDCalcEngine, "single", wrong)
    assert mdcheck.main([ckpt, *ARGS]) == 1


def test_structure_file(ckpt, tmp_path):
    """--structure: every check on a given cell (here an extxyz file)."""
    from ase.io import write
    at = mdcheck.alloy(2, ["Cr", "Co", "Ni"], 3.6, 3)
    write(tmp_path / "cell.extxyz", at)
    out = tmp_path / "report.json"
    assert mdcheck.main([ckpt, *ARGS, "--structure", str(tmp_path / "cell.extxyz"), "--out", str(out)]) == 0
    rep = json.load(open(out))
    names = [c["check"] for c in rep["checks"]]
    assert names[0] == "single point structure 32 atoms" and len(names) == 5


def test_thermo_rows_around_style_messages():
    """mirap/kk prints messages after the first step (inside the thermo
    table): every row of the run is read, up to its Loop time line."""
    log = ["Per MPI rank memory allocation (min/avg/max) = 3.1 | 3.1 | 3.1 Mbytes",
           "   Step          PotEng         KinEng         TotEng    ",
           "         0  -15529.243      58.78   -15470.463",
           "mirap/kk: GEMM 1720 x 256 x 393 (A B^T): cublasSgemm, 0.290 ms (cublasSgemm 0.290 ms)",
           "",
           "       100  -15528.186      57.73   -15470.456",
           "WARNING: something 1 2",
           "       200  -15529.21       58.75   -15470.46",
           "Loop time of 0.6 on 1 procs for 200 steps with 1720 atoms",
           "     0  1  2  3"]
    rows = mdcheck.LammpsEngine._thermo(log, "Step")
    assert [r[0] for r in rows] == [0.0, 100.0, 200.0] and rows[1][3] == -15470.456


def test_alloy_composition():
    at = mdcheck.alloy(3, ["Cr", "Co", "Ni"], 3.6, 0)
    u, c = np.unique(at.get_chemical_symbols(), return_counts=True)
    assert len(at) == 108 and list(c) == [36, 36, 36]
