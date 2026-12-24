# Copyright 2025 Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""The model file of MIRAP-X (``mirap 6``): it reproduces the model's energies
and forces, also cut down to some elements, with composition experts, ZBL, the
ZBL takeover and compressed; malformed files are refused."""

import numpy as np
import pytest
import torch

from mirap.export import energy_from_file, export_mirap, main, merge_experts, read_mirap, select_elements
from mirap.model import geometry_args
from mirap.train import save_checkpoint
from test_xnet import F64, VARIANTS, X, _efv, _setup, frames  # noqa: F401 (fixture)

CASES = dict(VARIANTS)
CASES["x_takeover"] = dict(zbl=2.2, zbl_typewise_factor=0.7, zbl_takeover=[0.8, 1.0],
                           xnet=dict(X, l_max=3, cutoff=3.5))
CASES["x_linear"] = dict(readout_linear=True, xnet=dict(X, l_max=1, layers=1, n_basis=3))


def _energy_forces(m, batch):
    geom = geometry_args(batch)
    rr, ra = (g.detach().clone().requires_grad_(True) for g in geom[:2])
    e = energy_from_file(m, rr, ra, *geom[2:])
    gr, ga = torch.autograd.grad(e.sum(), [rr, ra])
    f = torch.zeros(len(e), 3, dtype=F64)
    for g, i, j in ((gr, *geom[2:4]), (ga, *geom[4:6])):
        f = f.index_add(0, i, g).index_add(0, j, -g)
    return e.detach(), f


@pytest.mark.parametrize("case", list(CASES))
def test_the_file_reproduces_the_model(frames, case, tmp_path):  # noqa: F811
    model, store = _setup(frames, **CASES[case])
    path = str(tmp_path / "x.txt")
    export_mirap(model, path)
    assert open(path).read().startswith("mirap 6\n")
    m = read_mirap(path)
    for k in range(3):                        # (one structure at a time: experts are merged for a composition)
        batch = store.collate([k])
        e_ref, f_ref, _ = _efv(model, batch)
        e, f = _energy_forces(m, batch)
        torch.testing.assert_close(e, e_ref, atol=1e-11, rtol=1e-12)
        torch.testing.assert_close(f, f_ref, atol=1e-10, rtol=1e-10)


def test_every_number_of_the_layers_counts(frames, tmp_path):  # noqa: F811
    """No block of the layers may be written but never used: a change of any
    changes the energies, but of the maps m >= 1 of the first layer, whose
    input, features of degrees l >= 1, is still zero."""
    model, store = _setup(frames, **VARIANTS["x"])
    export_mirap(model, str(tmp_path / "x.txt"))
    m = read_mirap(str(tmp_path / "x.txt"))
    geom = geometry_args(store.collate([0]))
    ref = energy_from_file(m, *geom)
    x = m["xnet"]
    arrays = [x["init_w"], x["init_b"], x["out"][:1]]
    for y in x["layers"]:
        for v in y.values():
            arrays += [a for a in v if a is not None] if isinstance(v, list) else [v]
    unused = x["layers"][0]["maps"][1:]
    for a in arrays:
        old = a.copy()
        a += 0.1
        change = float((energy_from_file(m, *geom) - ref).abs().max())
        assert change == 0.0 if any(a is u for u in unused) else change > 1e-9
        a[...] = old
    torch.testing.assert_close(energy_from_file(m, *geom), ref, atol=0, rtol=0)


MANY = ["H", "Cr", "Fe", "Co", "O", "Ni"]      # the frames hold Cr, Co, Ni only


def test_an_element_subset_and_a_compressed_file(frames, tmp_path):  # noqa: F811
    model, store = _setup(frames, type_names=MANY, **VARIANTS["x_zbl"])
    sub = ["Ni", "Cr", "Co"]
    export_mirap(model, str(tmp_path / "full.txt.xz"))
    export_mirap(model, str(tmp_path / "sub.txt"), elements=sub)
    batch = store.collate([0, 1, 2])
    e_ref, f_ref, _ = _efv(model, batch)
    remap = torch.tensor([sub.index(n) if n in sub else -1 for n in MANY])
    full = read_mirap(str(tmp_path / "full.txt.xz"))
    torch.testing.assert_close(_energy_forces(full, batch)[0], e_ref, atol=1e-11, rtol=1e-12)
    batch = dict(batch, atom_types=remap[batch["atom_types"]])
    for m in (read_mirap(str(tmp_path / "sub.txt")), select_elements(full, sub)):
        e, f = _energy_forces(m, batch)
        torch.testing.assert_close(e, e_ref, atol=1e-11, rtol=1e-12)
        torch.testing.assert_close(f, f_ref, atol=1e-10, rtol=1e-10)


def test_the_command_writes_the_file_and_says_who_reads_it(frames, tmp_path, capsys):  # noqa: F811
    model, store = _setup(frames, **VARIANTS["x_mole"])
    pt, txt = str(tmp_path / "x.pt"), str(tmp_path / "x.txt")
    save_checkpoint(pt, model)
    assert main([pt, txt]) == 0
    out = capsys.readouterr().out
    assert "3 composition experts kept" in out
    assert "'mirap 6'" in out and "pair_style mirap/kk does not read it" in out and "envelope" not in out
    kept = merge_experts(read_mirap(txt), [2, 1, 1])
    assert main([pt, txt, "--composition", "Cr:2", "Co", "Ni"]) == 0
    assert "MoLE merged" in capsys.readouterr().out
    merged = read_mirap(txt)
    assert merged["gate"] is None
    geom = geometry_args(store.collate([0]))
    torch.testing.assert_close(energy_from_file(merged, *geom), energy_from_file(kept, *geom),
                               atol=1e-11, rtol=1e-12)


@pytest.mark.parametrize("old, new, message", [
    ("mirap 6\n", "mirap 4\n", "expected"),
    ("equivariant 8 ", "equivariant 7 ", "bad equivariant line"),
    ("\ncutoff 4.0\ninit", "\ncutoff 0.0\ninit", "cutoff of the equivariant layers"),
    ("\nlayer 2\n", "\nlayer 3\n", "out of order"),
])
def test_a_malformed_file_is_refused(frames, tmp_path, old, new, message):  # noqa: F811
    model, _ = _setup(frames, **VARIANTS["x"])
    path = tmp_path / "x.txt"
    export_mirap(model, str(path))
    text = path.read_text()
    assert text.count(old) == 1
    path.write_text(text.replace(old, new))
    with pytest.raises(ValueError, match=message):
        read_mirap(str(path))


def test_the_numbers_keep_double_precision(frames, tmp_path):  # noqa: F811
    model, _ = _setup(frames, **VARIANTS["x"])
    export_mirap(model, str(tmp_path / "x.txt"))
    x = read_mirap(str(tmp_path / "x.txt"))["xnet"]
    for y, layer in zip(x["layers"], model.xnet.layers):
        assert np.array_equal(y["maps"][1], layer.so2_m[0].weight.detach().numpy())
        assert np.array_equal(y["gate_b"], layer.gate.bias.detach().numpy())
