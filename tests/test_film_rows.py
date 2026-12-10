# Copyright 2025 Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""The film rows (γ, β, U): one per neighbour element."""

import os

import numpy as np
import pytest
import torch
from ase import Atoms

from mirap.export import energy_from_file, export_mirap, pair_coefficients, read_mirap
from mirap.model import MIRAPConfig, MIRAPModel, geometry_args
from mirap.train import EFV, TrainConfig, build_store, load_model, train

F64 = torch.float64
DATA = os.path.join(os.path.dirname(__file__), "data", "CrCoNi_train.xyz")
TYPES = ["Cr", "Co", "Ni"]
KW = dict(type_names=TYPES, cutoff_radial=5.0, cutoff_angular=4.0, widths=[8, 4, 3], n_basis=6,
          film_modes=2, neurons=[16])
TABLES = [f"{p}_{t}" for p in ("gamma", "beta", "u") for t in ("rad", "ang")]


def _model():
    """A model with non-trivial weights and film tables."""
    torch.manual_seed(0)
    model = MIRAPModel(MIRAPConfig(**KW), dtype=F64)
    with torch.no_grad():
        model.w_out.normal_(0.0, 0.3)
        for n in TABLES:
            getattr(model, n).normal_(0.0, 0.3)
        model.type_emb.normal_(0.0, 1.0)
    model.q_inv_std.fill_(0.5)
    return model


def _frame(seed=0, n=14, a=5.6):
    rng = np.random.default_rng(seed)
    cell = np.array([[a, 0, 0], [0.3, a * 0.97, 0], [-0.2, 0.1, a * 1.04]])
    pos = rng.random((n, 3)) @ cell
    atoms = Atoms([TYPES[k % 3] for k in range(n)], positions=pos, cell=cell, pbc=True)
    return {"natoms": n, "species": atoms.get_chemical_symbols(), "positions": atoms.positions,
            "cell": cell, "energy": 0.0, "forces": np.zeros((n, 3))}


def _energy_forces(model, frame):
    batch = build_store([frame], model.cfg, torch.device("cpu"), F64).collate([0])
    ei, f, _ = EFV(model)(batch, create_graph=False)
    return float(ei.sum().detach()), f.detach().numpy(), batch


def test_one_row_per_neighbour_element_and_the_model_file(tmp_path):
    nb = _model()
    T, W0 = 3, nb.widths[0]
    assert nb.gamma_rad.shape == (T, W0) and nb.u_ang.shape[0] == T
    frame = _frame()
    e_nb, f_nb, batch = _energy_forces(nb, frame)
    assert abs(f_nb).max() > 0.1
    # both radial paths (type sum and per-pair gather)
    assert nb.radial_type_sum
    nb.radial_type_sum = False
    e_g, f_g, _ = _energy_forces(nb, frame)
    nb.radial_type_sum = True
    assert e_g == pytest.approx(e_nb, abs=1e-12)
    np.testing.assert_allclose(f_g, f_nb, rtol=0, atol=1e-12)
    # the model file: per-pair tables, equal over the centre element
    c = pair_coefficients(nb, "rad")
    assert np.array_equal(c, np.broadcast_to(c[:1], c.shape))
    assert not np.array_equal(c[:, 0], c[:, 1])
    export_mirap(nb, str(tmp_path / "m.txt"))
    ef = energy_from_file(read_mirap(str(tmp_path / "m.txt")), *geometry_args(batch))
    assert float(ef.sum()) == pytest.approx(e_nb, abs=1e-10)


def test_training_and_loading(tmp_path):
    cfg = MIRAPConfig(**KW)
    tc = TrainConfig(train_xyz=DATA, valid_ratio=0.2, out_dir=str(tmp_path), epochs=2,
                     batch_size=4, device="cpu",
                     dtype="float64")
    model = train(cfg, tc, log=lambda *_: None)
    loaded = load_model(str(tmp_path / "mirap_final.pt"), dtype=F64)
    assert loaded.gamma_rad.shape == (3, cfg.widths[0])
    for k, p in model.state_dict().items():
        assert torch.equal(p, loaded.state_dict()[k]), k
    assert not os.path.exists(tmp_path / "mirap_last.pt")


