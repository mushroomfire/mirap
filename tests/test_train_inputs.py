# Copyright 2025 Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""The training driver's input checks (every wrong key or value fails before
the data are read, with its reason), the less common options of short runs
(loss variants, accumulation and its out-of-memory retry, predictions, test
set, progress lines) and the command line."""

import dataclasses
import os

import numpy as np
import pytest
import torch

from mirap import inputs
from mirap.arraydata import ArrayMix, ArrayStore, ArrayWriter
from mirap.common.data import read_xyz
from mirap.model import MIRAPConfig
from mirap.train import (TrainConfig, build_store, calibration_batches, check_validation,
                         fit_energy_reference, freeze_parameters, main, micro_lists,
                         resolve_device, step_groups, store_atom_count, train)
from mirap.model import MIRAPModel
from runlog import final_errors

TYPES = ["Cr", "Co", "Ni"]
CFG = MIRAPConfig(type_names=TYPES, cutoff_radial=4.0, cutoff_angular=3.0, widths=[8, 4, 3],
                  n_basis=6, neurons=[16])
BASE = dict(epochs=2, batch_size=2, lr=3e-3, lr_min=1e-4, device="cpu", dtype="float64",
            warmup_epochs=0.5)


def _write_xyz(path, n_frames, seed, n_atoms=6):
    rng = np.random.default_rng(seed)
    with open(path, "w") as f:
        for k in range(n_frames):
            pos = rng.random((n_atoms, 3)) * 6.0
            vir = rng.normal(size=(3, 3))
            vir = (vir + vir.T).reshape(9)
            f.write(f"{n_atoms}\nLattice=\"6 0 0 0 6 0 0 0 6\" "
                    f"Properties=species:S:1:pos:R:3:force:R:3 energy={-3.0 * n_atoms + rng.normal():.8f} "
                    f"virial=\"{' '.join(f'{v:.6f}' for v in vir)}\"\n")
            for a in range(n_atoms):
                f.write(f"{TYPES[(a + k) % 3]} {' '.join(f'{v:.8f}' for v in pos[a])} "
                        f"{' '.join(f'{v:.8f}' for v in rng.normal(size=3) * 0.3)}\n")
    return str(path)


@pytest.fixture(scope="module")
def xyz(tmp_path_factory):
    d = tmp_path_factory.mktemp("trainxyz")
    return {"train": _write_xyz(d / "train.xyz", 6, 0), "valid": _write_xyz(d / "valid.xyz", 2, 1),
            "test": _write_xyz(d / "test.xyz", 2, 2)}


def _tc(xyz, out, **kw):
    return TrainConfig(**{**BASE, "train_xyz": xyz["train"], "valid_xyz": xyz["valid"],
                          "out_dir": str(out), **kw})


def _run(xyz, out, cfg=CFG, **kw):
    logs = []
    model = train(cfg, _tc(xyz, out, **kw), log=logs.append)
    return model, "\n".join(map(str, logs))


# ---------------------------------------------------------------------------
# inputs rejected before any data are read

def test_unknown_train_keys_are_listed():
    with pytest.raises(ValueError, match=r"unknown train keys: \['epochz', 'lrr'\]"):
        TrainConfig.from_dict({"epochs": 3, "lrr": 1, "epochz": 2})
    assert TrainConfig.from_dict({"epochs": 3}).epochs == 3


def test_validation_data_checks(xyz):
    check_validation(TrainConfig(train_xyz="a", valid_ratio=0.1))
    check_validation(TrainConfig(train_xyz="a", valid_arrays="v"))
    check_validation(TrainConfig(train_sets=["a"], valid_arrays=["v"]))
    with pytest.raises(ValueError, match="train_sets need valid_arrays"):
        check_validation(TrainConfig(train_sets=["a"], valid_ratio=0.1))
    with pytest.raises(ValueError, match="not both"):
        check_validation(TrainConfig(train_xyz="a", valid_arrays="v", valid_ratio=0.1))


@pytest.mark.parametrize("kw,match", [
    (dict(ddp_batch="each"), "ddp_batch 'each'"),
    (dict(init_scaling="reset"), "init_scaling 'reset'"),
    (dict(init_energy_ref="zero"), "init_energy_ref 'zero'"),
    (dict(compile_backend="eager"), "compile_backend 'eager': 'inductor' or 'fx'"),
    (dict(accumulate=0), "accumulate 0"),
    (dict(accumulate="2"), "accumulate '2'"),
    (dict(accumulate=True), "accumulate True"),
    (dict(accumulate=1.5), "accumulate 1.5"),
    (dict(train_sets=["a"], valid_arrays=["v"]), "not both"),
    (dict(train_xyz=None), "no training data: give train_xyz, train_arrays or train_sets"),
    (dict(valid_xyz=None), "give valid_xyz / valid_arrays, or valid_ratio"),
    (dict(valid_ratio=0.2), "not both"),
    (dict(compile=True), "compile with Inductor needs a CUDA device"),
])
def test_train_rejects_a_bad_input_with_its_reason(xyz, tmp_path, kw, match):
    with pytest.raises(ValueError, match=match):
        train(CFG, _tc(xyz, tmp_path, **kw), log=lambda *_: None)
    assert not os.path.exists(tmp_path / "train.log")            # nothing was started


def test_a_model_config_is_required_without_init_from(xyz, tmp_path):
    with pytest.raises(ValueError, match="a model config is required unless init_from is given"):
        train(None, _tc(xyz, tmp_path), log=lambda *_: None)


def test_an_architecture_outside_the_md_envelope_stops_before_the_data(xyz, tmp_path):
    wide = MIRAPConfig(**{**CFG.__dict__, "n_basis": 13})
    with pytest.raises(ValueError, match="outside the envelope of pair_style mirap/kk"):
        train(wide, _tc(xyz, tmp_path), log=lambda *_: None)
    assert not os.path.exists(tmp_path / "arrays")
    model, _ = _run(xyz, tmp_path / "run", wide, md_envelope=False, epochs=1)
    assert model.cfg.n_basis == 13


@pytest.mark.parametrize("kw,match", [
    (dict(energy_loss="rmse"), "energy_loss 'rmse': \"mae\" or \"squared\""),
    (dict(force_loss="huber"), "force_loss 'huber'"),
    (dict(stage2_start=1.0), "stage2_start in"),
    (dict(stage2_start=0.5, stage2_energy_factor=0.0), "stage2_energy_factor > 0"),
])
def test_loss_options_are_checked(xyz, tmp_path, kw, match):
    with pytest.raises(ValueError, match=match):
        train(CFG, _tc(xyz, tmp_path, **kw), log=lambda *_: None)


def test_freezing_a_name_that_matches_nothing_is_refused():
    model = MIRAPModel(CFG, dtype=torch.float64)
    with pytest.raises(ValueError, match="freeze: 'nope' matches no parameter"):
        freeze_parameters(model, ["nope"])
    frozen = freeze_parameters(model, ["embedding"])
    assert frozen == ["type_emb"] and not model.type_emb.requires_grad


def test_the_device_name_is_resolved():
    assert resolve_device("cpu") == torch.device("cpu")
    assert resolve_device("auto").type == ("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------------------
# helpers on stores

def test_store_atom_counts_and_micro_batches(xyz, tmp_path):
    frames = read_xyz(xyz["train"])
    host = build_store(frames, CFG, torch.device("cpu"), torch.float64)
    assert store_atom_count(host) == 36
    w = ArrayWriter(str(tmp_path / "a"), TYPES)
    for f in frames:
        w.add(f["positions"], f["species"], f["cell"], f["energy"], f["forces"],
              virial=f["virial"])
    w.close()
    one = ArrayStore(str(tmp_path / "a"), "cpu", torch.float64, CFG, max_frames=4)
    mix = ArrayMix([str(tmp_path / "a"), {"path": str(tmp_path / "a"), "weight": 2}],
                   "cpu", torch.float64, CFG, max_frames=6)
    assert store_atom_count(one) == 24
    assert store_atom_count(mix) == 6 * mix.n == 36
    lists = [[0, 1, 2, 3], [4, 5]]
    nat = np.full(6, 6)
    assert micro_lists(lists, nat, 1) == lists
    pieces = micro_lists(lists, nat, 2)
    assert [list(p) for p in pieces] == [[0, 1], [2, 3], [4], [5]]
    assert [len(g) for g in step_groups(iter(range(7)), 3)] == [3, 3]       # an incomplete group is dropped


def test_calibration_batches_cover_every_frame_in_a_seeded_order(xyz):
    frames = read_xyz(xyz["train"])
    store = build_store(frames, CFG, torch.device("cpu"), torch.float64)
    tc = TrainConfig(train_xyz="x", batch_size=4, seed=3)
    a = [b["energy"].tolist() for b in calibration_batches(store, tc)]
    b = [b["energy"].tolist() for b in calibration_batches(store, tc)]
    assert a == b and sorted(sum(a, [])) == sorted(f["energy"] for f in frames)
    assert [len(x) for x in a] == [4, 2]
    other = [x["energy"].tolist() for x in calibration_batches(store, TrainConfig(
        train_xyz="x", batch_size=4, seed=4))]
    assert other != a


def test_the_energy_reference_fit_skips_frames_without_an_energy(xyz):
    frames = read_xyz(xyz["train"])
    model = MIRAPModel(CFG, dtype=torch.float64)
    none = [dict(f) for f in frames]
    for f in none:
        del f["energy"]
    fit_energy_reference(model, build_store(none, CFG, torch.device("cpu"), torch.float64))
    assert not model.e_ref.any()                           # nothing to fit: unchanged
    part = [f if k % 2 else {kk: v for kk, v in f.items() if kk != "energy"}
            for k, f in enumerate(frames)]
    fit_energy_reference(model, build_store(part, CFG, torch.device("cpu"), torch.float64))
    assert model.e_ref.any()


# ---------------------------------------------------------------------------
# options of short runs

def test_squared_losses_and_the_second_stage_are_logged_and_train(xyz, tmp_path):
    model, log = _run(xyz, tmp_path / "r", energy_loss="squared", force_loss="squared",
                      stage2_start=0.5, stage2_energy_factor=4.0)
    assert "loss    energy squared, over its running MAE; forces squared" in log
    assert "lambda_e x 4 from step 3 of 6" in log
    assert "loss    stage 2 from step 3: lambda_e 80" in log
    assert all(np.isfinite(list(final_errors(tmp_path / "r")["valid"].values())))


def test_progress_lines_are_logged_every_n_steps(xyz, tmp_path):
    _, log = _run(xyz, tmp_path / "r", log_every=1, epochs=1)
    lines = [l for l in log.splitlines() if "atoms/s" in l]
    # (the first step only starts the clock)
    assert [l.split(" · ")[1] for l in lines] == ["step 2/3 (66.7 %)", "step 3/3 (100.0 %)"]
    assert all(l.startswith("  epoch 1/1 · ") and "loss " in l and "left " in l for l in lines)
    _, quiet = _run(xyz, tmp_path / "q", epochs=1)
    assert "atoms/s" not in quiet


def test_fixed_accumulation_is_logged_and_equals_the_whole_batch_step(xyz, tmp_path):
    ref, _ = _run(xyz, tmp_path / "a", batch_size=4, accumulate=1)
    acc, log = _run(xyz, tmp_path / "b", batch_size=4, accumulate=2)
    assert "accum   2 micro-batches per step and rank" in log
    for (n, p), q in zip(ref.named_parameters(), acc.parameters()):
        # e_ref is solved from sums whose order follows the micro-batches; every test frame has
        # the same composition, so only the solve's ridge fixes the split between the elements
        # (condition number 3e8) and rounding differences grow to ~1e-8 on some CPUs
        tol = dict(rtol=0.0, atol=1e-6) if n == "e_ref" else dict(rtol=1e-8, atol=1e-10)
        torch.testing.assert_close(p, q, msg=n, **tol)


def test_a_step_that_runs_out_of_memory_is_redone_in_more_micro_batches(xyz, tmp_path, monkeypatch):
    """accumulate "auto": the simulated out-of-memory (more than 12 atoms in a
    micro-batch) doubles the micro-batches, as a run with accumulate 2 does."""
    monkeypatch.setenv("MIRAP_TEST_OOM_ATOMS", "12")
    auto, log = _run(xyz, tmp_path / "a", batch_size=4, epochs=1)
    assert "out of GPU memory with micro-batches of ~24 atoms; 2 micro-batches per step" in log
    monkeypatch.delenv("MIRAP_TEST_OOM_ATOMS")
    fixed, _ = _run(xyz, tmp_path / "b", batch_size=4, epochs=1, accumulate=2)
    for (n, p), q in zip(auto.named_parameters(), fixed.parameters()):
        torch.testing.assert_close(p, q, rtol=1e-8, atol=1e-10, msg=n)


def test_out_of_memory_with_one_frame_per_micro_batch_is_an_error(xyz, tmp_path, monkeypatch):
    monkeypatch.setenv("MIRAP_TEST_OOM_ATOMS", "3")
    with pytest.raises(RuntimeError, match="out of GPU memory with one frame per micro-batch"):
        _run(xyz, tmp_path / "r", batch_size=2, epochs=1)
    monkeypatch.setenv("MIRAP_TEST_OOM_ATOMS", "3")
    with pytest.raises(torch.OutOfMemoryError, match="simulated"):
        _run(xyz, tmp_path / "s", batch_size=2, epochs=1, accumulate=1)


def test_predictions_and_the_test_set_are_written(xyz, tmp_path):
    out = tmp_path / "r"
    _, log = _run(xyz, out, predict=True, test_xyz=xyz["test"], epochs=1)
    for name, n in (("train", 6), ("valid", 2), ("test", 2)):
        z = np.load(out / "predict" / f"{name}.npz")
        assert z["energy"].shape == (n, 2) and z["natoms"].tolist() == [6] * n
        assert z["force"].shape == (6 * n, 6) and z["stress"].shape == (n, 12)
        assert f"predict/{name}.npz" in log and f"predict {name}: {n} frames" in log
    # the final model's errors are the predictions' (the stress too: the virial is symmetric)
    errs = final_errors(out)
    assert set(errs) == {"epoch", "valid", "test"}
    z = np.load(out / "predict" / "test.npz")
    assert errs["test"]["E_mae"] == pytest.approx(
        1000 * np.mean(np.abs(z["energy"][:, 0] - z["energy"][:, 1])), abs=1e-2)   # per atom
    assert os.path.exists(out / "mirap.txt") and "pair_style mirap/kk" in log


def test_the_valid_ratio_split_of_the_training_file_is_logged(xyz, tmp_path):
    _, log = _run(xyz, tmp_path / "r", valid_xyz=None, valid_ratio=0.34, valid_strategy="random",
                  epochs=1)
    assert "data    random split (seed 0)" in log
    assert "train 4 frames" in log and "valid 2 frames" in log


def test_converted_arrays_are_reused_until_the_file_changes(xyz, tmp_path):
    out = tmp_path / "r"
    _, first = _run(xyz, out, epochs=1)
    assert "written)" in first and "(reused)" not in first
    _, second = _run(xyz, out, epochs=1)
    assert second.count("(reused)") == 2 and "written)" not in second
    _write_xyz(tmp_path / "t.xyz", 6, 5)
    _, third = _run({**xyz, "train": str(tmp_path / "t.xyz")}, out, epochs=1)
    assert third.count("(reused)") == 1 and third.count("6 frames, written)") == 1


def test_the_array_path_splits_a_file_at_random_and_a_mix_needs_valid_arrays(xyz, tmp_path):
    frames = read_xyz(xyz["train"])
    w = ArrayWriter(str(tmp_path / "a"), TYPES)
    for f in frames:
        w.add(f["positions"], f["species"], f["cell"], f["energy"], f["forces"], virial=f["virial"])
    w.close()
    tc = TrainConfig(**{**BASE, "train_arrays": str(tmp_path / "a"), "valid_ratio": 0.34,
                        "out_dir": str(tmp_path / "r"), "epochs": 1})
    logs = []
    train(CFG, tc, log=logs.append)
    text = "\n".join(map(str, logs))
    assert "random split (seed 0) of" in text and "2 validation frames" in text
    assert "train 4 frames (24 atoms) · valid 2 frames" in text
    mix = dataclasses.replace(tc, train_arrays=None, valid_ratio=0.0,
                              train_sets=[str(tmp_path / "a")], valid_arrays=str(tmp_path / "a"),
                              out_dir=str(tmp_path / "m"))
    logs = []
    train(CFG, mix, log=logs.append)
    assert any("set " + str(tmp_path / "a") + ": 6 frames, weight 1 (6 frames per epoch)" in str(l)
               for l in logs)


# ---------------------------------------------------------------------------
# the command line

def test_main_prints_its_usage_for_the_wrong_number_of_arguments(capsys):
    assert main([]) == 2 and main(["a", "b"]) == 2
    assert "usage: mirap train input.toml" in capsys.readouterr().out


def test_main_runs_an_input_file_and_records_a_failure_in_the_log(xyz, tmp_path):
    t = {**BASE, "train_xyz": xyz["train"], "valid_xyz": xyz["valid"], "epochs": 1,
         "out_dir": str(tmp_path / "ok")}
    path = tmp_path / "in.toml"
    inputs.write(str(path), {"model": {k: v for k, v in dataclasses.asdict(CFG).items()
                                       if k in ("type_names", "cutoff_radial", "cutoff_angular",
                                                "widths", "n_basis", "neurons")},
                             "train": t})
    assert main([str(path)]) == 0
    assert os.path.exists(tmp_path / "ok" / "mirap_final.pt")
    bad = {**t, "out_dir": str(tmp_path / "bad"), "energy_loss": "rmse"}
    inputs.write(str(path), {"model": {"type_names": TYPES, "cutoff_radial": 4.0,
                                       "cutoff_angular": 3.0, "widths": [8, 4, 3],
                                       "n_basis": 6, "neurons": [16]}, "train": bad})
    with pytest.raises(ValueError, match="energy_loss"):
        main([str(path)])
    log = open(tmp_path / "bad" / "train.log", encoding="utf-8").read()
    assert "Traceback" in log and "energy_loss 'rmse'" in log


def test_widths_need_degrees_zero_and_one():
    for widths in ([8], []):
        with pytest.raises(ValueError, match="widths needs at least degrees 0 and 1"):
            MIRAPConfig(type_names=TYPES, cutoff_radial=4.0, cutoff_angular=3.0,
                        widths=widths).validate()


def test_efv_refuses_an_unknown_mode():
    from mirap.train import EFV
    with pytest.raises(ValueError, match="EFV mode 'bogus'"):
        EFV(MIRAPModel(CFG), mode="bogus")


def test_a_value_without_a_toml_form_is_refused():
    with pytest.raises(TypeError, match="no TOML form for set"):
        inputs.dumps({"a": {1, 2}})


def test_long_lists_wrap_and_read_back_exactly():
    import tomllib
    rng = np.random.default_rng(0)
    d = {"names": [f"El{i}" for i in range(89)], "values": rng.normal(size=60).tolist(),
         "n": 3}
    text = inputs.dumps(d)
    assert max(len(line) for line in text.splitlines()) <= 100
    assert text.count("\n") > 10
    assert tomllib.loads(text) == d


def test_allocator_default_sets_expandable_segments_unless_the_user_configured_it(monkeypatch):
    from mirap import train as mtrain
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
    for v in mtrain.ALLOC_CONF_VARS:
        monkeypatch.delenv(v, raising=False)
    mtrain.cuda_allocator_default()
    assert os.environ["PYTORCH_ALLOC_CONF"] == "expandable_segments:True"
    assert "PYTORCH_CUDA_ALLOC_CONF" not in os.environ          # the name PyTorch >= 2.9 deprecates
    monkeypatch.delenv("PYTORCH_ALLOC_CONF")
    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:128")
    mtrain.cuda_allocator_default()
    assert "PYTORCH_ALLOC_CONF" not in os.environ
