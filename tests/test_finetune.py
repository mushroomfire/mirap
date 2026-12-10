# Copyright 2025 Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Fine-tuning: ``init_from``, the function-preserving rescaling, the
energy-reference refit, dataset mixes (``ArrayMix``) and frozen parameters."""

import os
import re

import numpy as np
import pytest
import torch

from mirap import inputs
from mirap.arraydata import ArrayMix, ArrayStore, ArrayWriter
from mirap.common.data import read_xyz
from mirap.model import MIRAPConfig, MIRAPModel, resolve_config
from mirap.train import (EFV, TrainConfig, fold_scaling, freeze_parameters,
                         init_checkpoint, load_model, main, train)
from runlog import final_errors

F64 = torch.float64
DATA = os.path.join(os.path.dirname(__file__), "data", "CrCoNi_train.xyz")
TYPES = ["Cr", "Co", "Ni"]
CFG = dict(type_names=TYPES, cutoff_radial=5.0, cutoff_angular=4.0, widths=[8, 4, 3],
                n_basis=6, neurons=[16], type_embedding_dim=4)
# "other DFT settings": per-element energy offsets (eV per atom)
OFFSETS = {"Cr": 0.7, "Co": -0.4, "Ni": 0.25}
BASE = dict(epochs=3, batch_atoms=300, lr=2e-3, lr_min=2e-5, device="cpu",
                 dtype="float64", weight_decay=1e-3)


def _write_arrays(frames, out, offsets=None):
    w = ArrayWriter(str(out), TYPES)
    for f in frames:
        e = f["energy"] + (sum(offsets[s] for s in f["species"]) if offsets else 0.0)
        w.add(f["positions"], f["species"], f["cell"], e, f["forces"], virial=f["virial"])
    w.close()


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    """Arrays (plain and offset) and a model pre-trained on the plain ones."""
    d = tmp_path_factory.mktemp("ft")
    frames = read_xyz(DATA)
    _write_arrays(frames[:16], d / "tr")
    _write_arrays(frames[16:], d / "va")
    _write_arrays(frames[:16], d / "tr_off", OFFSETS)
    _write_arrays(frames[16:], d / "va_off", OFFSETS)
    tc = TrainConfig(train_arrays=str(d / "tr"), valid_arrays=str(d / "va"),
                     out_dir=str(d / "pre"), **BASE)
    train(MIRAPConfig(**CFG), tc, log=lambda *_: None)
    return d


def _start_valid_e(logs):
    return float(re.search(r"^start\s+valid MAE E (\S+)", "\n".join(logs), re.M).group(1))


@pytest.mark.parametrize("refit", ["refit", "keep"])
def test_refit_moves_the_references_to_the_new_convention(data, refit):
    """The loaded model on data with per-element offsets: the refit of the
    element references alone recovers the pre-trained error."""
    pre = final_errors(data / "pre")["valid"]["E_mae"]
    tc = TrainConfig(train_arrays=str(data / "tr_off"), valid_arrays=str(data / "va_off"),
                     out_dir=str(data / f"ft_{refit}"), init_from=str(data / "pre" / "mirap_final.pt"),
                     init_energy_ref=refit, **{**BASE, "epochs": 1})
    logs = []
    train(None, tc, log=logs.append)
    e0 = _start_valid_e(logs)
    if refit == "refit":
        # (the single offsets are not identifiable on near-equimolar CrCoNi
        # frames; the energies they give are)
        assert e0 == pytest.approx(pre, abs=0.05)             # meV/atom
        assert any("element references refit" in l for l in logs)
    else:
        assert e0 > 100.0


def test_model_section_must_match_the_checkpoint(data):
    path = str(data / "pre" / "mirap_final.pt")
    cfg, ck = init_checkpoint(path, None)
    # the checkpoint holds the resolved config
    assert dataclasses_equal(cfg, resolve_config(MIRAPConfig(**CFG))) and "state_dict" in ck
    init_checkpoint(path, MIRAPConfig(**CFG))                # the same: fine
    with pytest.raises(ValueError, match="neurons"):
        init_checkpoint(path, MIRAPConfig(**{**CFG, "neurons": [8]}))


def dataclasses_equal(a, b):
    import dataclasses
    return dataclasses.asdict(a) == dataclasses.asdict(b)


def test_recalibration_keeps_the_function(data):
    torch.manual_seed(0)
    cfg = MIRAPConfig(**{**CFG, "neurons": [16, 8]})
    model = MIRAPModel(cfg, dtype=F64)
    with torch.no_grad():
        model.w_out.normal_(0.0, 0.3)
        model.lin_w.normal_(0.0, 0.1)
    store = ArrayStore(str(data / "tr"), "cpu", F64, cfg)
    model.calibrate([store.collate(list(range(8)))])
    batch = store.collate(list(range(store.n)))
    e0, f0, _ = EFV(model)(batch, create_graph=False)
    old = (model.q_mean.clone(), model.q_inv_std.clone())
    model.calibrate([store.collate(list(range(8, 16)))])
    assert not torch.allclose(model.q_inv_std, old[1])
    fold_scaling(model, *old)
    e1, f1, _ = EFV(model)(batch, create_graph=False)
    torch.testing.assert_close(e1, e0, atol=1e-10, rtol=1e-10)
    torch.testing.assert_close(f1, f0, atol=1e-10, rtol=1e-10)


def test_array_mix_weights_and_label_masks(data):
    cfg = MIRAPConfig(**CFG)
    sets = [{"path": str(data / "tr"), "weight": 0.5},
            {"path": str(data / "va"), "weight": 2, "energy": False}]
    mix = ArrayMix(sets, "cpu", F64, cfg)
    n_tr = ArrayStore(str(data / "tr"), "cpu", F64, cfg).n
    n_va = mix.n - n_tr
    # an epoch: a random half of the first set, the second set twice
    ep = np.concatenate(mix.batch_lists(0, 4, np.random.default_rng(1), weighted=True))
    first, second = ep[ep < n_tr], ep[ep >= n_tr]
    assert len(first) == n_tr // 2 and len(np.unique(first)) == n_tr // 2
    assert len(second) == 2 * n_va and len(np.unique(second)) == n_va
    # evaluation lists: every frame once
    ev = np.concatenate(mix.batch_lists(0, 5))
    assert np.array_equal(np.sort(ev), np.arange(mix.n))
    # a batch across both sets: energies of the second set masked, labels as stored
    b = mix.collate([n_tr + 1, 2, 0])
    np.testing.assert_array_equal(b["energy_mask"].numpy(), [True, True, False])
    assert b["virial_mask"].all() and b["force_mask"].all()
    ref = ArrayStore(str(data / "tr"), "cpu", F64, cfg).collate([0, 2])
    torch.testing.assert_close(b["energy"][:2], ref["energy"])
    torch.testing.assert_close(b["forces"][:ref["N"]], ref["forces"])
    A, y = mix.composition_energy()
    assert len(y) == n_tr                        # only the set with energies


def test_finetune_on_a_mix_with_frozen_descriptor(data, tmp_path, capsys):
    """main() without a model section: the checkpoint's config; a mix of
    the offset data and a force/stress-only replay of the plain data;
    recalibrated scaling, frozen descriptor, compiled (fx) path."""
    init = str(data / "pre" / "mirap_final.pt")
    t = {**BASE, "epochs": 2, "out_dir": str(tmp_path / "run"), "init_from": init,
         "train_sets": [{"path": str(data / "tr_off")},
                        {"path": str(data / "tr"), "weight": 0.5, "energy": False}],
         "valid_arrays": [str(data / "va_off")], "freeze": ["descriptor"],
         "init_scaling": "recalibrate", "compile": True, "compile_backend": "fx"}
    path = tmp_path / "input.toml"
    inputs.write(str(path), {"train": t})
    assert main([str(path)]) == 0
    before = torch.load(init, weights_only=False)["state_dict"]
    after = torch.load(tmp_path / "run" / "mirap_final.pt", weights_only=False)["state_dict"]
    model = load_model(tmp_path / "run" / "mirap_final.pt", dtype=F64)
    fit = ("type_emb", "w_hidden.", "b_hidden.", "w_out", "lin_w", "e_ref", "q_")
    for k, p in model.named_parameters():
        if k.startswith(fit):
            continue
        torch.testing.assert_close(after[k], before[k], atol=0, rtol=0)   # frozen
    assert not torch.equal(after["w_out"], before["w_out"])
    # recalibration and refit leave the pre-trained error on the offset data
    pre = final_errors(data / "pre")["valid"]["E_mae"]
    out = capsys.readouterr().out
    assert _start_valid_e(out.splitlines()) == pytest.approx(pre, abs=0.05)
    assert "labels: forces stress" in out
    assert final_errors(tmp_path / "run")["valid"]["E_mae"] < 1.05 * pre


def test_freeze_groups():
    model = MIRAPModel(MIRAPConfig(**CFG), dtype=F64)
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    frozen = freeze_parameters(model, ["fitting"])
    assert "type_emb" in frozen and "w_hidden.0" in frozen and "w_out" in frozen
    assert {n for n, p in model.named_parameters() if p.requires_grad} == trainable - set(frozen)
    assert "w_rad" in trainable - set(frozen)
    with pytest.raises(ValueError, match="matches no parameter"):
        freeze_parameters(model, ["nonexistent"])
