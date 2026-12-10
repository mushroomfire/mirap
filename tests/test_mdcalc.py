# Copyright 2025 Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""The MD calculator (Verlet lists, merged MoLE experts, CUDA graphs)
against the reference calculator, in float64: single points, moved atoms
(list reuse and rebuild), a change of structure and a short NVT run."""

import numpy as np
import pytest
import torch

ase = pytest.importorskip("ase")
from ase import units                                       # noqa: E402
from ase.md.nose_hoover_chain import NoseHooverChainNVT     # noqa: E402
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution  # noqa: E402

import md_models                                            # noqa: E402
from mirap.calculator import MIRAPCalculator, MIRAPMDCalculator   # noqa: E402
from mirap.common.runtime import ensure_triton_runtime      # noqa: E402

# the checkpoints (module fixture over the model variants) and structures of md_models
ckpt = md_models.ckpt
structures = md_models.structures

F64 = torch.float64
DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def results(calc, atoms):
    a = atoms.copy()
    a.calc = calc
    return a.get_potential_energy(), a.get_forces(), a.get_stress()


def needs_compile():
    """Compiling on the GPU needs Triton to launch kernels (a C compiler);
    without it the calculator stays eager (tests/test_runtime.py)."""
    if not ensure_triton_runtime("cuda"):
        pytest.skip("Triton cannot launch kernels here: the MD calculator does not compile")


def close(x, y, tol):
    (e1, f1, s1), (e2, f2, s2) = x, y
    assert abs(e1 - e2) < tol * max(1.0, abs(e1))
    np.testing.assert_allclose(f1, f2, atol=tol, rtol=0)
    np.testing.assert_allclose(s1, s2, atol=tol, rtol=0)


@pytest.mark.parametrize("device", DEVICES)
def test_matches_reference(ckpt, device):
    ref = MIRAPCalculator(ckpt, dtype=F64)
    md = MIRAPMDCalculator(ckpt, device=device, dtype=F64, skin=0.5)
    rng = np.random.default_rng(1)
    for atoms in structures() + structures(seed=2):
        if len(atoms) < 2:
            continue
        close(results(ref, atoms), results(md, atoms), 1e-9)
        for step in (0.05, 0.1, 0.4):       # within skin / 2, then a rebuild
            atoms = atoms.copy()
            atoms.positions += step * rng.standard_normal(atoms.positions.shape)
            close(results(ref, atoms), results(md, atoms), 1e-9)
    assert md.stats["builds"] < md.stats["calls"]
    if device == "cuda":
        assert md.stats["captures"] >= 1 and md.cuda_graph


@pytest.mark.parametrize("device", DEVICES)
def test_nvt_run(ckpt, device):
    """A short Nose-Hoover NVT run gives the same
    trajectory with both calculators."""
    atoms = structures()[3]
    traj = []
    for calc in (MIRAPCalculator(ckpt, dtype=F64),
                 MIRAPMDCalculator(ckpt, device=device, dtype=F64, skin=0.3)):
        a = atoms.copy()
        a.calc = calc
        MaxwellBoltzmannDistribution(a, temperature_K=1500, rng=np.random.default_rng(0))
        dyn = NoseHooverChainNVT(a, timestep=1.0 * units.fs, temperature_K=1500,
                                 tdamp=25 * units.fs)
        dyn.run(60)
        traj.append((a.positions.copy(), a.get_potential_energy()))
    np.testing.assert_allclose(traj[0][0], traj[1][0], atol=1e-8, rtol=0)
    assert abs(traj[0][1] - traj[1][1]) < 1e-8
    assert calc.stats["builds"] >= 2           # the run crossed the skin


def test_no_grad(ckpt):
    """Called inside ``torch.no_grad()`` (the forces need autograd)."""
    ref = MIRAPCalculator(ckpt, dtype=F64)
    md = MIRAPMDCalculator(ckpt, dtype=F64)
    atoms = structures()[3]
    with torch.no_grad():
        close(results(ref, atoms), results(md, atoms), 1e-9)


def test_float32(ckpt):
    """float32 model, float64 geometry: close to the float64 reference."""
    ref = MIRAPCalculator(ckpt, dtype=F64)
    md = MIRAPMDCalculator(ckpt, dtype=torch.float32)
    for atoms in structures():
        e1, f1, s1 = results(ref, atoms)
        e2, f2, s2 = results(md, atoms)
        assert abs(e1 - e2) < 1e-4 * max(1.0, abs(e1))
        np.testing.assert_allclose(f1, f2, atol=1e-4, rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Inductor + CUDA graphs")
def test_compiled_cuda(ckpt):
    """compile=True (one traced graph shared by all structures and merged
    expert sets) with CUDA graphs: the reference values in float64."""
    needs_compile()
    ref = MIRAPCalculator(ckpt, dtype=F64)
    md = MIRAPMDCalculator(ckpt, device="cuda", dtype=F64, skin=0.5, compile=True)
    rng = np.random.default_rng(3)
    for atoms in structures():
        if len(atoms) < 2:
            continue
        close(results(ref, atoms), results(md, atoms), 1e-9)
        atoms = atoms.copy()
        atoms.positions += 0.1 * rng.standard_normal(atoms.positions.shape)
        close(results(ref, atoms), results(md, atoms), 1e-9)
    assert md.cuda_graph and len(md._efvs) == 1


@pytest.mark.parametrize("device", DEVICES)
def test_fallback(ckpt, device, monkeypatch):
    """A compiled graph that fails (e.g. no C compiler) falls back
    to the eager force call with a warning, with the same results."""
    import mirap.train

    if device == "cuda":
        needs_compile()
    ref = MIRAPCalculator(ckpt, dtype=F64)            # its EFV is patched below
    expect = [results(ref, a) for a in structures()[3:5]]

    def fail(self, batch, create_graph):
        raise RuntimeError("Failed to find C compiler")
    monkeypatch.setattr(mirap.train.EFV, "__call__", fail)
    if device == "cuda":
        md = MIRAPMDCalculator(ckpt, device=device, dtype=F64, compile=True)
    else:                       # refused on the CPU; switched on to test the fallback
        md = MIRAPMDCalculator(ckpt, device=device, dtype=F64)
        md.compile = True
    with pytest.warns(UserWarning, match="compiled force graph failed"):
        close(expect[0], results(md, structures()[3]), 1e-9)
    assert not md.compile and md.efv is None
    close(expect[1], results(md, structures()[4]), 1e-9)


def test_compile_cpu(ckpt):
    """No Inductor off CUDA (its CPU force graph is wrong): compile=True is
    refused, "auto" stays eager."""
    with pytest.raises(ValueError, match="CUDA"):
        MIRAPMDCalculator(ckpt, dtype=F64, compile=True)
    md = MIRAPMDCalculator(ckpt, dtype=F64, compile="auto", compile_after=1)
    atoms = structures()[3]
    for _ in range(3):
        atoms.positions[0, 0] += 0.01
        results(md, atoms)
    assert md.stats["calls"] == 3
    assert md.compile is False and md.efv is None and not md._efvs


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Inductor + CUDA graphs")
def test_compile_auto(ckpt):
    """compile="auto": eager until a structure has had compile_after calls,
    compiled from then on (and at once for later structures)."""
    needs_compile()
    ref = MIRAPCalculator(ckpt, dtype=F64)
    md = MIRAPMDCalculator(ckpt, device="cuda", dtype=F64, compile="auto", compile_after=2)
    rng = np.random.default_rng(4)
    atoms = structures()[3]
    for step in range(4):
        a = atoms.copy()
        a.positions += 0.05 * step * rng.standard_normal(a.positions.shape)
        close(results(ref, a), results(md, a), 1e-9)
        assert (md.efv is not None) == (step >= 2)
    close(results(ref, structures()[4]), results(md, structures()[4]), 1e-9)
    assert md.efv is not None
