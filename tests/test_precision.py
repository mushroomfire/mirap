# Copyright 2025 Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Every evaluation of a model outside the training steps runs its float32
matrix products in full FP32 (mirap.common.precision), even when the caller
turned TF32 on (as training with ``tf32 = true`` does), and leaves the
caller's setting as it was."""

import os

import pytest
import torch
from ase.io import read

from mirap import predict as mpredict
from mirap.calculator import MIRAPCalculator
from mirap.common.data import read_xyz
from mirap.common.precision import full_fp32
from mirap.model import MIRAPConfig, MIRAPModel
from mirap.train import EFV, build_store, evaluate, refit_energy_reference, save_checkpoint

DATA = os.path.join(os.path.dirname(__file__), "data", "CrCoNi_train.xyz")
CFG = dict(type_names=["Cr", "Co", "Ni"], cutoff_radial=5.0, cutoff_angular=4.0, widths=[8, 4, 3],
           n_basis=6, neurons=[16], type_embedding_dim=4)


@pytest.fixture
def seen(monkeypatch):
    """The matmul precision at every call of the model, under a caller with TF32 on."""
    out = []
    forward = MIRAPModel.forward

    def spy(self, *a, **k):
        out.append(torch.get_float32_matmul_precision())
        return forward(self, *a, **k)

    monkeypatch.setattr(MIRAPModel, "forward", spy)
    old = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    yield out
    assert torch.get_float32_matmul_precision() == "high"      # the caller's setting is back
    torch.set_float32_matmul_precision(old)


def test_full_fp32_restores():
    old = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("medium")
    try:
        with full_fp32():
            assert torch.get_float32_matmul_precision() == "highest"
            assert not torch.backends.cuda.matmul.allow_tf32
        assert torch.get_float32_matmul_precision() == "medium"
        with pytest.raises(RuntimeError):
            with full_fp32():
                raise RuntimeError
        assert torch.get_float32_matmul_precision() == "medium"
    finally:
        torch.set_float32_matmul_precision(old)


def test_every_prediction_path_in_fp32(tmp_path, seen):
    torch.manual_seed(0)
    model = MIRAPModel(MIRAPConfig(**CFG), dtype=torch.float32)
    ck = str(tmp_path / "m.pt")
    save_checkpoint(ck, model, {})
    frames = read_xyz(DATA)[:3]
    store = build_store(frames, model.cfg, torch.device("cpu"), torch.float32)
    paths = {}

    def done(name):
        paths[name] = len(seen)
        assert seen and set(seen) == {"highest"}, name

    evaluate(EFV(model, "eager"), store, 2)
    done("evaluate")
    refit_energy_reference(model, EFV(model, "eager"), store, 2)
    done("refit")
    mpredict.predict(ck, DATA, str(tmp_path), "p", batch_atoms=250, device="cpu", log=lambda *_: None)
    done("predict")
    atoms = read(DATA, index=0)
    atoms.calc = MIRAPCalculator(ck, dtype=torch.float32)
    atoms.get_forces()
    done("calculator")
    assert len(set(paths.values())) == len(paths)               # each path called the model
