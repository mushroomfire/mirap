# Copyright 2025 Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""``resume``: a run stopped at its time limit and continued by later runs
with the same input is bitwise the uninterrupted run (weights, optimiser,
loss curve, best checkpoint, report); ``resume`` itself changes nothing."""

import dataclasses
import json
import os

import pytest
import torch

from mirap.model import MIRAPConfig
from mirap.train import CHECKPOINT_FILE, TrainConfig, load_model, train
from runlog import final_errors

DATA = os.path.join(os.path.dirname(__file__), "data", "CrCoNi_train.xyz")
TYPES = ["Cr", "Co", "Ni"]
VARIANTS = {
    "local": dict(),
    # Muon matrices and AdamW tables, message passing, experts
    "mp_mole": dict(mole_experts=2, mp=dict(channels=6, l_max=1, n_basis=5, hidden=8)),
}


def _cfg(variant):
    return MIRAPConfig(**dict(type_names=TYPES, cutoff_radial=5.0, cutoff_angular=4.0,
                                   widths=[8, 4, 3], n_basis=6, neurons=[16],
                                   **VARIANTS[variant]))


def _tc(out_dir, **kw):
    return TrainConfig(**dict(**{**dict(train_xyz=DATA, valid_ratio=0.2, out_dir=str(out_dir),
                                             epochs=4, batch_size=4, lr=3e-3, lr_min=1e-4,
                                             warmup_epochs=0.5, device="cpu", dtype="float64"),
                                 **kw}))


def _quiet(*a):
    pass


def _rows(run_dir):
    """loss.out without the time column."""
    with open(os.path.join(run_dir, "loss.out")) as f:
        return [r.split()[:-1] for r in f if not r.startswith("#")]


def _same_rows(run, ref):
    """The rows of ``ref``; a run stopped by its time limit also has the
    train errors of that epoch (xyz stores compute them at the end only)."""
    a, b = _rows(run), _rows(ref)
    assert len(a) == len(b)
    for x, y in zip(a, b):
        assert x[:3] == y[:3] and x[6:] == y[6:]
        assert all(u == v for u, v in zip(x[3:6], y[3:6]) if v != "nan"), (x, y)


def _same_checkpoint(a, b):
    ca = torch.load(a, weights_only=False)
    cb = torch.load(b, weights_only=False)
    assert ca["config"] == cb["config"]
    assert ca["state_dict"].keys() == cb["state_dict"].keys()
    for k in ca["state_dict"]:
        assert torch.equal(ca["state_dict"][k], cb["state_dict"][k]), k


def _report(run_dir):
    """The final model's epoch, errors and refit, as its train.log gives them."""
    with open(os.path.join(run_dir, "train.log"), encoding="utf-8") as fh:
        refit = [l for l in fh if "their change" in l][-1]
    return {**final_errors(run_dir), "refit": refit}


@pytest.mark.slow
@pytest.mark.parametrize("variant", ["local", "mp_mole"])
def test_continued_run_is_the_uninterrupted_run(tmp_path, variant):
    ref, on, cut = tmp_path / "ref", tmp_path / "on", tmp_path / "cut"
    cfg = _cfg(variant)
    train(cfg, _tc(ref), log=_quiet)
    # resume on, never interrupted: the same run
    train(cfg, _tc(on, resume=True), log=_quiet)
    assert (on / CHECKPOINT_FILE).exists() and (ref / CHECKPOINT_FILE).exists()
    # stopped after every epoch by the time limit, continued from the state
    logs = []
    tc = _tc(cut, resume=True, max_hours=1e-9)
    for k in range(1, 5):
        out = []
        train(None if k > 1 else cfg, tc, log=out.append)
        logs.append(out)
        epoch = torch.load(cut / CHECKPOINT_FILE, weights_only=False)["epoch"]
        assert epoch == k and len(_rows(cut)) == k
        meta = torch.load(cut / "mirap_final.pt", weights_only=False)["meta"]
        assert (meta["epoch"], meta["epochs"]) == (k, 4)     # equal: the run is finished
        r = json.loads((cut / "result.json").read_text())
        assert (r["epoch"], r["epochs"], r["finished"]) == (k, 4, k == 4)
        assert r["stopped"] == (None if k == 4 else "max_hours")
        if k < 4:
            assert any(f"time limit of {tc.max_hours:g} h reached after epoch {k}" in m for m in out)
    assert not any(m.startswith("resume ") for m in logs[0])
    assert any(m.startswith("resume ") and "after epoch 1 of 4 (step" in m for m in logs[1])
    for run in (on, cut):
        _same_checkpoint(ref / "mirap_final.pt", run / "mirap_final.pt")
        _same_rows(run, ref)
        assert _report(run) == _report(ref)
    # the state is a checkpoint with the optimiser state of the last epoch
    st_on = torch.load(on / CHECKPOINT_FILE, weights_only=False)
    st_cut = torch.load(cut / CHECKPOINT_FILE, weights_only=False)
    assert st_on["step"] == st_cut["step"] and st_on["rng"] == st_cut["rng"]
    for a, b in zip(st_on["optimizer"]["opts"], st_cut["optimizer"]["opts"]):
        assert a["state"].keys() == b["state"].keys()
        for i in a["state"]:
            for k, v in a["state"][i].items():
                assert torch.equal(v, b["state"][i][k]), (i, k)
    # (the state: the last epoch before the final refit of the energy references)
    m = load_model(str(cut / CHECKPOINT_FILE), dtype=torch.float64)
    sd = torch.load(ref / "mirap_final.pt", weights_only=False)["state_dict"]
    for k, v in m.state_dict().items():
        assert torch.equal(v, sd[k]) or k == "e_ref", k


def test_a_finished_run_is_kept(tmp_path):
    """A run that finds the state of its last epoch trains nothing: the
    final model and the loss rows stay."""
    cfg = _cfg("local")
    tc = _tc(tmp_path, epochs=2, resume=True)
    train(cfg, tc, log=_quiet)
    before = torch.load(tmp_path / "mirap_final.pt", weights_only=False)["state_dict"]
    rows, report = _rows(tmp_path), _report(tmp_path)
    train(cfg, tc, log=_quiet)
    final = torch.load(tmp_path / "mirap_final.pt", weights_only=False)
    after = final["state_dict"]
    assert (final["meta"]["epoch"], final["meta"]["epochs"]) == (2, 2)
    assert not list(tmp_path.glob("*.tmp"))
    for k in before:
        assert torch.equal(before[k], after[k]), k
    assert _rows(tmp_path) == rows and _report(tmp_path) == report
    assert not (tmp_path / "mirap_last.pt").exists()


@pytest.mark.slow
def test_rows_after_the_state_are_dropped(tmp_path):
    """A job killed between its loss row and its state: the epoch reruns,
    and its row is written once."""
    ref, cut = tmp_path / "ref", tmp_path / "cut"
    cfg = _cfg("local")
    train(cfg, _tc(ref, epochs=3), log=_quiet)
    tc = _tc(cut, epochs=3, resume=True, max_hours=1e-9)
    train(cfg, tc, log=_quiet)
    with open(cut / "loss.out", "a") as f:
        f.write("2 1.0 1.0 1.0 1.0 1.0 1.0 1.0 1.0 1.0\n")
    train(cfg, tc, log=_quiet)
    train(cfg, tc, log=_quiet)
    _same_rows(cut, ref)
    _same_checkpoint(ref / "mirap_final.pt", cut / "mirap_final.pt")


def test_the_model_must_be_the_states(tmp_path):
    cfg = _cfg("local")
    tc = _tc(tmp_path, epochs=2, resume=True, max_hours=1e-9)
    train(cfg, tc, log=_quiet)
    other = MIRAPConfig(**{**dataclasses.asdict(cfg), "neurons": [12]})
    with pytest.raises(ValueError, match="resume .*differs.*neurons"):
        train(other, tc, log=_quiet)
    train(None, tc, log=_quiet)                              # the state's model
    assert torch.load(tmp_path / CHECKPOINT_FILE, weights_only=False)["epoch"] == 2


@pytest.mark.slow
def test_checkpoint_interval(tmp_path):
    """checkpoint_every 3 of 4 epochs: the checkpoint after epoch 3 and after
    the last; 0: none; a stop by max_hours always writes one."""
    cfg = _cfg("local")
    seen = []
    train(cfg, _tc(tmp_path / "a", checkpoint_every=3, max_hours=1e-9), log=_quiet)
    seen.append(torch.load(tmp_path / "a" / CHECKPOINT_FILE, weights_only=False)["epoch"])
    train(cfg, _tc(tmp_path / "b", checkpoint_every=3), log=_quiet)
    seen.append(torch.load(tmp_path / "b" / CHECKPOINT_FILE, weights_only=False)["epoch"])
    train(cfg, _tc(tmp_path / "c", checkpoint_every=0), log=_quiet)
    assert seen == [1, 4] and not (tmp_path / "c" / CHECKPOINT_FILE).exists()
    assert (tmp_path / "c" / "mirap_final.pt").exists()


def test_result_file(tmp_path, monkeypatch):
    """result.json: the errors of the final model, the files it names, why there is
    no LAMMPS file; strict JSON; absent while a run goes on or after one that fails."""
    import mirap.train as mt

    def strict(path):
        return json.loads(path.read_text(encoding="utf-8"), parse_constant=lambda c: pytest.fail(c))
    cfg, tc = _cfg("local"), _tc(tmp_path, epochs=1)
    train(cfg, tc, log=_quiet)
    r = strict(tmp_path / "result.json")
    assert r["finished"] and r["lammps_error"] is None and "mirap.txt" in r["files"]
    assert all((tmp_path / f).exists() for f in r["files"])
    m = load_model(str(tmp_path / "mirap_final.pt"), dtype=torch.float64)
    assert list(r["energy_references"]) == list(m.cfg.type_names)
    assert list(r["energy_references"].values()) == pytest.approx(m.e_ref.tolist())
    assert set(r["errors"]) == set(r["frames"]) == set(r["atoms"]) and r["frames"]["train"] > 0
    assert all(v is None or v >= 0 for e in r["errors"].values() for v in e.values())

    def fail(*a, **k):
        assert not (tmp_path / "result.json").exists()
        raise RuntimeError("no export")
    monkeypatch.setattr(mt, "write_lammps_model", fail)
    train(cfg, tc, log=_quiet)
    assert "no export" in strict(tmp_path / "result.json")["lammps_error"]
    monkeypatch.setattr(mt, "refit_energy_reference", fail)
    with pytest.raises(RuntimeError):
        train(cfg, tc, log=_quiet)
    assert not (tmp_path / "result.json").exists()
    mt.write_result(str(tmp_path / "x.json"), {"a": [float("nan"), 1.0], "b": {"c": float("inf")}})
    assert strict(tmp_path / "x.json") == {"a": [None, 1.0], "b": {"c": None}}
