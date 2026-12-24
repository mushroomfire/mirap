# Copyright 2025 Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""MIRAP export: the kernel file reproduces the model's energies and forces."""

import numpy as np
import pytest
import torch

from mirap.export import energy_from_file, export_mirap, read_mirap, select_elements
from mirap.model import geometry_args
from mirap.train import EFV

from test_model import F64, VARIANTS, _setup

CASES = dict(VARIANTS)
CASES["percut"] = dict(cutoff_radial_per_type=[5.0, 4.6, 4.8],
                       cutoff_angular_per_type=[4.0, 3.6, 3.8])
CASES["zbl_typewise"] = dict(zbl=2.2, zbl_typewise_factor=0.7)
CASES["zbl_pairs"] = dict(zbl=2.2, zbl_pairs={"Co-Ni": [1.5, 2.9]})
CASES["zbl_pairs_only"] = dict(zbl_pairs={"Cr-Co": [1.2, 3.0], "Ni-Ni": [2.0, 2.8]})
# the ZBL takeover over the nearest neighbours of the frames (x = r / (R_a + R_b) ~ 0.85-0.95)
CASES["takeover"] = dict(zbl=2.2, zbl_typewise_factor=0.7, zbl_takeover=[0.8, 1.0],
                         zbl_takeover_pairs={"Co-Ni": [2.2, 2.6]})
CASES["film_couplings"] = dict(film_modes=2, probe_ranks=[3, 2, 1, 1],
                               couplings=[[2, 1, 1], [2, 2, 2]], diag_degrees=[3, 4],
                               gram_degrees=[1, 2], diag_triples=[[1, 1, 2], [2, 3, 3]])


@pytest.mark.parametrize("case", list(CASES))
def test_exported_file_reproduces_the_model(frames, case, tmp_path):
    model, store = _setup(frames, **CASES[case])
    path = tmp_path / "mirap.txt"
    export_mirap(model, str(path))
    m = read_mirap(str(path))
    batch = store.collate([0, 1, 2])
    ei_ref, f_ref, _ = EFV(model)(batch, create_graph=False)
    geom = geometry_args(batch)
    rr = geom[0].detach().clone().requires_grad_(True)
    ra = geom[1].detach().clone().requires_grad_(True)
    ei = energy_from_file(m, rr, ra, *geom[2:])
    torch.testing.assert_close(ei, ei_ref.detach(), atol=1e-8, rtol=1e-8)
    gr, ga = torch.autograd.grad(ei.sum(), [rr, ra])
    from mirap.common import ops
    f, _ = ops.accumulate_forces_virial(ei.shape[0], geom[2], geom[3], rr, gr,
                                        geom[4], geom[5], ra, ga, F64, rr.device)
    torch.testing.assert_close(f, f_ref.detach(), atol=1e-8, rtol=1e-7)


def test_another_format_version_is_refused(frames, tmp_path):
    """Files of another format version are refused with a clear message."""
    model, _ = _setup(frames)
    path = tmp_path / "mirap.txt"
    export_mirap(model, str(path))
    text = path.read_text()
    assert text.startswith("mirap 4\n")
    path.write_text("mirap 7" + text[len("mirap 4"):])
    with pytest.raises(ValueError, match="only 'mirap 4', 'mirap 5'"):
        read_mirap(str(path))


MANY = ["H", "Cr", "Fe", "Co", "O", "Ni"]      # the frames hold Cr, Co, Ni only


@pytest.mark.parametrize("case", ["two_layer", "percut"])
def test_element_subset_matches_the_full_model(frames, case, tmp_path):
    """A many-element model cut down to the elements of a system (export
    with ``elements``, or ``select_elements`` on the full file, as the pair
    style does) gives the full model's energies."""
    kw = dict(type_names=MANY, film_modes=2)
    if case == "two_layer":
        kw.update(neurons=[8, 6], type_embedding_dim=4)
    else:
        kw.update(cutoff_radial_per_type=[4.2, 5.0, 4.4, 4.6, 4.0, 4.8],
                  cutoff_angular_per_type=[3.2, 4.0, 3.4, 3.6, 3.0, 3.8])
    model, store = _setup(frames, **kw)
    with torch.no_grad():
        for name in ("gamma_rad", "beta_rad", "u_rad", "gamma_ang", "beta_ang", "u_ang"):
            getattr(model, name).normal_(0.0, 0.2)
        model.type_emb.normal_(0.0, 1.0)
    sub = ["Ni", "Cr", "Co"]
    export_mirap(model, str(tmp_path / "full.txt"))
    export_mirap(model, str(tmp_path / "sub.txt"), elements=sub)
    full, m_sub = read_mirap(str(tmp_path / "full.txt")), read_mirap(str(tmp_path / "sub.txt"))
    m_sel = select_elements(full, sub)
    for key in ("types", "T", "rc", "coef_rad", "coef_ang"):
        assert np.allclose(m_sel[key], m_sub[key]) if key != "types" else m_sel[key] == m_sub[key]
    geom = geometry_args(store.collate([0, 1, 2]))
    remap = torch.tensor([sub.index(n) if n in sub else -1 for n in MANY])
    e_full = energy_from_file(full, *geom[:6], geom[6])
    for m in (m_sub, m_sel):
        torch.testing.assert_close(energy_from_file(m, *geom[:6], remap[geom[6]]), e_full,
                                   atol=1e-10, rtol=1e-10)


def test_ase_calculator_matches_the_model(frames, tmp_path):
    """MIRAPCalculator gives the trainer's energies, forces and stress, and
    its forces are the negative energy gradient."""
    ase = pytest.importorskip("ase")
    from mirap.calculator import MIRAPCalculator
    from mirap.train import save_checkpoint
    model, store = _setup(frames, film_modes=2)
    save_checkpoint(tmp_path / "m.pt", model, {})
    fr = frames[0]
    atoms = ase.Atoms(fr["species"], positions=fr["positions"], cell=fr["cell"], pbc=True)
    atoms.calc = MIRAPCalculator(str(tmp_path / "m.pt"))
    ei, f_ref, v = EFV(model)(store.collate([0]), create_graph=False)
    assert abs(atoms.get_potential_energy() - float(ei.detach().sum())) < 1e-8
    assert np.abs(atoms.get_forces() - f_ref.detach().numpy()).max() < 1e-8
    w = v.detach().sum(0).numpy().reshape(3, 3)
    s = -w / atoms.get_volume()
    assert np.allclose(atoms.get_stress(voigt=False), s, atol=1e-10)
    # forces = -dE/dx (finite difference on one coordinate)
    h, x0 = 1e-5, atoms.positions.copy()
    for sgn in (1, -1):
        atoms.positions = x0
        atoms.positions[3, 1] += sgn * h
        e = atoms.get_potential_energy()
        if sgn == 1:
            ep = e
        else:
            em = e
    assert abs(-(ep - em) / (2 * h) - f_ref[3, 1].item()) < 1e-6


@pytest.mark.parametrize("elements", [["Cr", "Fe"], ["Cr", "Cr"]])
def test_export_refuses_unknown_or_repeated_elements(frames, tmp_path, elements):
    model, _ = _setup(frames)
    with pytest.raises(ValueError, match="unknown .* or repeated"):
        export_mirap(model, str(tmp_path / "m.txt"), elements=elements)
    assert not (tmp_path / "m.txt").exists()


@pytest.mark.parametrize("elements", [["Cr", "Fe"], ["Cr", "Cr"], []])
def test_select_elements_refuses_unknown_repeated_or_no_elements(frames, tmp_path, elements):
    model, _ = _setup(frames)
    export_mirap(model, str(tmp_path / "m.txt"))
    with pytest.raises(ValueError, match="unknown .*, empty or repeated"):
        select_elements(read_mirap(str(tmp_path / "m.txt")), elements)


def _checkpoint(frames, tmp_path, **kw):
    from mirap.train import save_checkpoint
    model, _ = _setup(frames, **kw)
    path = str(tmp_path / "m.pt")
    save_checkpoint(path, model)
    return path


@pytest.mark.parametrize("argv", [[], ["m.pt"], ["a", "b", "c"], ["m.pt", "m.txt", "--elements"],
                                  ["m.pt", "m.txt", "--composition"]])
def test_export_command_prints_its_usage_for_bad_arguments(argv, capsys):
    from mirap.export import main
    assert main(argv) == 2
    out = capsys.readouterr().out
    assert out.startswith("usage: mirap export CHECKPOINT.pt MODEL.txt")


def test_export_command_writes_the_file_and_ignores_a_composition_without_experts(
        frames, tmp_path, capsys):
    from mirap.export import main
    pt = _checkpoint(frames, tmp_path)
    out_file = str(tmp_path / "m.txt")
    assert main([pt, out_file, "--composition", "Cr", "Co:2"]) == 0
    out = capsys.readouterr().out
    assert "(--composition ignored: the model has no MoLE experts)" in out
    assert "outside the envelope" not in out
    assert read_mirap(out_file)["types"] == ["Cr", "Co", "Ni"]
    assert main([pt, out_file, "--elements", "Ni", "Cr"]) == 0
    assert "wrote" in capsys.readouterr().out
    assert read_mirap(out_file)["types"] == ["Ni", "Cr"]


def test_export_command_notes_a_model_outside_the_envelope(frames, tmp_path, capsys):
    from mirap.export import main
    pt = _checkpoint(frames, tmp_path, n_basis=16)
    assert main([pt, str(tmp_path / "m.txt")]) == 0
    out = capsys.readouterr().out
    assert "note: outside the envelope of pair_style mirap/kk (n_basis 16" in out
