# Copyright 2025 Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Data-parallel training: ``torchrun`` with gloo on the CPU, float64.

The ranks' summed gradient must be the single-process gradient of the
global batch, and a multi-rank run must follow the single-process loss
curve. Those tests start several processes (~1 min in all), so they run
only with ``MIRAP_TEST_DDP=1``; the batch splitting and the gradient
reducer are tested in-process.

This file is also the worker of :func:`test_gradient_is_that_of_the_global_batch`
(``torchrun tests/test_ddp.py MODE DONE_PATH``).
"""

import os
import re
import subprocess
import sys

import numpy as np
import pytest
import torch

from mirap import inputs
from runlog import final_errors


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "tests", "data", "CrCoNi_train.xyz")
WEIGHTS = (20.0, 20.0, 5.0)              # TrainConfig's lambda_e, lambda_f, lambda_v
TYPES = ["Cr", "Co", "Ni"]

needs_ddp = pytest.mark.skipif(os.environ.get("MIRAP_TEST_DDP") != "1",
                               reason="starts processes; set MIRAP_TEST_DDP=1")


def _run(nproc, *args, cwd):
    """``python -m mirap.train`` (nproc 0) or ``torchrun`` with nproc ranks."""
    env = dict(os.environ, PYTHONPATH=ROOT + os.pathsep + os.environ.get("PYTHONPATH", ""),
               OMP_NUM_THREADS="1")
    cmd = [sys.executable]
    if nproc:
        cmd += ["-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={nproc}"]
    r = subprocess.run(cmd + list(args), cwd=cwd, env=env, capture_output=True, text=True,
                       timeout=900)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-6000:]
    return r.stdout


def _input(path, out_dir, model_keys=None, **train):
    model = dict(type_names=TYPES, cutoff_radial=5.0, cutoff_angular=4.0,
                      widths=[8, 4, 3], n_basis=6, neurons=[16], **(model_keys or {}))
    t = dict(out_dir=str(out_dir), epochs=3, lr=2e-3, lr_min=2e-5, device="cpu",
                  dtype="float64", weight_decay=1e-3, log_every=1)
    t.update(train)
    inputs.write(str(path), {"model": model, "train": t})
    return str(path)


def _step_losses(log):
    return [float(m.group(1)) for m in re.finditer(r"step [\d,]+/[\d,]+ .*?loss (\S+)", log)]


def _weights(run_dir):
    return torch.load(os.path.join(run_dir, "mirap_final.pt"), weights_only=False)["state_dict"]


def _compare_runs(single, multi, run1, run2, loss_rtol=1e-9, weight_atol=1e-6, e_ref_atol=1e-5):
    """e_ref: the final L1 refit (IRLS on normal equations summed over the
    ranks, in another order) agrees to a few 1e-6 eV."""
    a, b = _step_losses(single), _step_losses(multi)
    assert len(a) == len(b) > 0
    np.testing.assert_allclose(b, a, rtol=loss_rtol, atol=0)
    wa, wb = _weights(run1), _weights(run2)
    for k in wa:
        atol = e_ref_atol if k == "e_ref" and e_ref_atol else weight_atol
        torch.testing.assert_close(wb[k], wa[k], atol=atol, rtol=0)
    assert "replicas were identical at every check" in multi


def _write_arrays(frames, out):
    from mirap.arraydata import ArrayWriter
    w = ArrayWriter(str(out), TYPES)
    for f in frames:
        w.add(f["positions"], f["species"], f["cell"], f["energy"], f["forces"],
              virial=f["virial"])
    w.close()


# ---------------------------------------------------------------------------

@needs_ddp
@pytest.mark.parametrize("mode", ["global", "per_rank"])
def test_gradient_is_that_of_the_global_batch(tmp_path, mode):
    _run(3, os.path.abspath(__file__), mode, str(tmp_path / "ok"), cwd=ROOT)
    assert (tmp_path / "ok").read_text() == "ok"


@needs_ddp
def test_a_neutral_first_batch_leaves_no_parameter_of_the_charges_unreduced(tmp_path):
    """The reducer fixes its parameters at the first step: the frames of the
    first batch are neutral, those of the later ones charged."""
    _run(2, os.path.abspath(__file__), "charge", str(tmp_path / "ok"), cwd=ROOT)
    assert (tmp_path / "ok").read_text() == "ok"


@needs_ddp
def test_training_matches_single_process(tmp_path):
    """xyz data, per-epoch energy shift, test set: 2 ranks follow the
    1-process run."""
    kw = dict(train_xyz=DATA, valid_ratio=0.2, test_xyz=DATA, batch_size=5)
    one = _run(0, "-m", "mirap.train", _input(tmp_path / "a.toml", tmp_path / "a", **kw),
               cwd=tmp_path)
    two = _run(2, "-m", "mirap.train", _input(tmp_path / "b.toml", tmp_path / "b", **kw),
               cwd=tmp_path)
    _compare_runs(one, two, tmp_path / "a", tmp_path / "b")
    ra, rb = (final_errors(tmp_path / r) for r in ("a", "b"))
    assert rb["test"]["F_mae"] == pytest.approx(ra["test"]["F_mae"], abs=0.11)   # (one decimal in the log)


@needs_ddp
def test_resume_is_the_uninterrupted_run(tmp_path):
    """2 ranks (message passing, experts) stopped by the time limit after
    every epoch and continued from the state (resume): bitwise the
    uninterrupted 2-rank run, epoch by epoch."""
    kw = dict(train_xyz=DATA, valid_ratio=0.2, batch_size=5)
    mp = dict(mole_experts=2, mp=dict(channels=6, l_max=1, n_basis=5, hidden=8))
    _run(2, "-m", "mirap.train", _input(tmp_path / "a.toml", tmp_path / "a", mp, **kw), cwd=tmp_path)
    inp = _input(tmp_path / "b.toml", tmp_path / "b", mp, resume=True, max_hours=1e-9, **kw)
    logs = [_run(2, "-m", "mirap.train", inp, cwd=tmp_path) for _ in range(3)]
    assert "resume  " not in logs[0] and "after epoch 2 of 3" in logs[2]
    # the epochs' loss and errors (loss.out without the time column; the progress lines of the logs
    # leave out each run's first, compiling step)
    def rows(d):
        return [r.split()[:-1] for r in open(d / "loss.out") if not r.startswith("#")]
    assert rows(tmp_path / "b") == rows(tmp_path / "a")
    wa, wb = _weights(tmp_path / "a"), _weights(tmp_path / "b")
    assert wa.keys() == wb.keys()
    for k in wa:
        assert torch.equal(wa[k], wb[k]), k


@needs_ddp
def test_message_passing_training_matches_single_process(tmp_path):
    """Two message layers (mirap/mp.py), compiled (fx), hybrid Muon: 2 ranks
    follow the 1-process run and keep identical replicas."""
    mp = dict(n_basis=5, hidden=8,
              layers=[dict(channels=8, l_max=2), dict(channels=6, l_max=1)])
    kw = dict(train_xyz=DATA, valid_xyz=DATA, batch_size=5, compile=True, compile_backend="fx",
              model_keys=dict(mp=mp))
    one = _run(0, "-m", "mirap.train", _input(tmp_path / "a.toml", tmp_path / "a", **kw),
               cwd=tmp_path)
    two = _run(2, "-m", "mirap.train", _input(tmp_path / "b.toml", tmp_path / "b", **kw),
               cwd=tmp_path)
    assert "2 message layers" in one
    _compare_runs(one, two, tmp_path / "a", tmp_path / "b")


@needs_ddp
def test_mole_matches_single_process(tmp_path):
    """Composition-conditioned experts on four compositions, compiled (fx), hybrid Muon: 2 ranks follow the
    1-process run (frames of different compositions on different ranks)."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from test_mole import varied_xyz
    data = varied_xyz(tmp_path / "varied.xyz")
    keys = dict(type_embedding_dim=4,
                probe_ranks=[2, 2], gram_degrees=[1], diag_degrees=[2], mole_experts=3)
    kw = dict(train_xyz=data, valid_xyz=data, batch_size=5, compile=True, compile_backend="fx",
              model_keys=keys)
    one = _run(0, "-m", "mirap.train", _input(tmp_path / "a.toml", tmp_path / "a", **kw),
               cwd=tmp_path)
    two = _run(2, "-m", "mirap.train", _input(tmp_path / "b.toml", tmp_path / "b", **kw),
               cwd=tmp_path)
    assert "MoLE 3 experts" in one
    _compare_runs(one, two, tmp_path / "a", tmp_path / "b")


@needs_ddp
def test_array_training_with_a_node_shared_copy(tmp_path):
    """Array data through the shared-memory copy (here a plain directory)
    and the energy-reference refit; 3 ranks, so some ranks have fewer
    frames than others."""
    from mirap.common.data import read_xyz
    frames = read_xyz(DATA)
    _write_arrays(frames[:18], tmp_path / "tr")
    _write_arrays(frames[18:], tmp_path / "va")
    shm = tmp_path / "shm"
    shm.mkdir()
    kw = dict(train_arrays=str(tmp_path / "tr"), valid_arrays=str(tmp_path / "va"),
              batch_atoms=400, arrays_shm=str(shm))
    one = _run(0, "-m", "mirap.train", _input(tmp_path / "a.toml", tmp_path / "a", **kw),
               cwd=tmp_path)
    three = _run(3, "-m", "mirap.train", _input(tmp_path / "b.toml", tmp_path / "b", **kw),
                 cwd=tmp_path)
    assert "1 x shared copy in" in three
    assert os.listdir(shm) == []                  # unlinked once the ranks had opened it
    # the robust (iteratively reweighted L1) refit of the element references
    # turns the summation order of 3 ranks into ~2e-6 eV of e_ref
    _compare_runs(one, three, tmp_path / "a", tmp_path / "b", e_ref_atol=1e-5)


@needs_ddp
def test_finetune_on_a_mix_matches_single_process(tmp_path):
    """Fine-tuning from a checkpoint (element-reference refit at the start)
    on two array sets, one drawn at weight 0.5 without energies, each
    through its own node-shared copy; 2 ranks follow the 1-process run."""
    from mirap.common.data import read_xyz
    frames = read_xyz(DATA)
    _write_arrays(frames[:10], tmp_path / "s1")
    _write_arrays(frames[10:20], tmp_path / "s2")
    _write_arrays(frames[20:], tmp_path / "va")
    _run(0, "-m", "mirap.train", _input(tmp_path / "p.toml", tmp_path / "pre", epochs=1,
                                        train_arrays=str(tmp_path / "s1"),
                                        valid_arrays=str(tmp_path / "va"), batch_atoms=400),
         cwd=tmp_path)
    shm = tmp_path / "shm"
    shm.mkdir()
    kw = dict(init_from=str(tmp_path / "pre" / "mirap_final.pt"), batch_atoms=400,
              train_sets=[{"path": str(tmp_path / "s1")},
                          {"path": str(tmp_path / "s2"), "weight": 0.5, "energy": False}],
              valid_arrays=str(tmp_path / "va"), arrays_shm=str(shm))
    one = _run(0, "-m", "mirap.train", _input(tmp_path / "a.toml", tmp_path / "a", **kw),
               cwd=tmp_path)
    two = _run(2, "-m", "mirap.train", _input(tmp_path / "b.toml", tmp_path / "b", **kw),
               cwd=tmp_path)
    assert two.count("1 x shared copy in") == 2
    assert os.listdir(shm) == []
    start = re.compile(r"^start\s+valid MAE E (\S+)", re.M)
    assert start.search(two).group(1) == start.search(one).group(1)
    _compare_runs(one, two, tmp_path / "a", tmp_path / "b")


@needs_ddp
def test_per_rank_batches(tmp_path):
    kw = dict(train_xyz=DATA, valid_xyz=DATA, batch_size=3, ddp_batch="per_rank", epochs=2)
    out = _run(2, "-m", "mirap.train", _input(tmp_path / "b.toml", tmp_path / "b", **kw),
               cwd=tmp_path)
    # 24 frames in batches of 3 = 8 batches, two per step: 2 epochs of 4 steps, a progress line
    # for each but the first (it traces and compiles)
    assert "ddp_batch per_rank: 4 steps per epoch" in out
    assert len(_step_losses(out)) == 7
    assert "replicas were identical at every check" in out


@needs_ddp
def test_accumulate_on_ranks_matches_single_process(tmp_path):
    """2 ranks × 2 micro-batches each follow the 1-process run of the whole batches."""
    kw = dict(train_xyz=DATA, valid_ratio=0.2, batch_size=6)
    one = _run(0, "-m", "mirap.train", _input(tmp_path / "a.toml", tmp_path / "a", **kw),
               cwd=tmp_path)
    two = _run(2, "-m", "mirap.train", _input(tmp_path / "b.toml", tmp_path / "b", accumulate=2, **kw),
               cwd=tmp_path)
    assert "2 micro-batches per step and rank" in two
    _compare_runs(one, two, tmp_path / "a", tmp_path / "b")


@pytest.mark.slow
def test_accumulate_is_the_whole_batch(tmp_path):
    """Gradient accumulation: 3 micro-batches per step give the step of the
    whole batch (one process; float64, the losses and weights to rounding)."""
    kw = dict(train_xyz=DATA, valid_ratio=0.2, batch_size=7)
    one = _run(0, "-m", "mirap.train", _input(tmp_path / "a.toml", tmp_path / "a", **kw),
               cwd=tmp_path)
    acc = _run(0, "-m", "mirap.train", _input(tmp_path / "b.toml", tmp_path / "b", accumulate=3, **kw),
               cwd=tmp_path)
    assert "3 micro-batches per step and rank" in acc
    a, b = _step_losses(one), _step_losses(acc)
    assert len(a) == len(b) > 0
    np.testing.assert_allclose(b, a, rtol=1e-9, atol=0)
    wa, wb = _weights(tmp_path / "a"), _weights(tmp_path / "b")
    for k in wa:
        torch.testing.assert_close(wb[k], wa[k], atol=1e-5 if k == "e_ref" else 1e-6, rtol=0)


@pytest.mark.slow
def test_auto_accumulate_redoes_a_step_out_of_memory(tmp_path, monkeypatch):
    """accumulate "auto" (the default): a micro-batch of more than 400 atoms runs out of memory
    (simulated); the first step is redone in 2, then 4 micro-batches (7 frames of 108 atoms), and the
    run is that of accumulate 1 without the limit. Without an out-of-memory, auto is accumulate 1
    bitwise."""
    kw = dict(train_xyz=DATA, valid_ratio=0.2, batch_size=7)
    one = _run(0, "-m", "mirap.train", _input(tmp_path / "a.toml", tmp_path / "a", accumulate=1, **kw),
               cwd=tmp_path)
    auto = _run(0, "-m", "mirap.train", _input(tmp_path / "c.toml", tmp_path / "c", **kw), cwd=tmp_path)
    assert _step_losses(auto) == _step_losses(one) and "accum" not in auto
    monkeypatch.setenv("MIRAP_TEST_OOM_ATOMS", "400")
    oom = _run(0, "-m", "mirap.train", _input(tmp_path / "b.toml", tmp_path / "b", **kw), cwd=tmp_path)
    assert "out of GPU memory with micro-batches of ~756 atoms; 2 micro-batches" in oom
    assert "out of GPU memory with micro-batches of ~378 atoms; 4 micro-batches" in oom
    a, b = _step_losses(one), _step_losses(oom)
    assert len(a) == len(b) > 0
    np.testing.assert_allclose(b, a, rtol=1e-9, atol=0)
    wa, wb = _weights(tmp_path / "a"), _weights(tmp_path / "b")
    for k in wa:
        torch.testing.assert_close(wb[k], wa[k], atol=1e-5 if k == "e_ref" else 1e-6, rtol=0)
    state = torch.load(tmp_path / "b" / "mirap_checkpoint.pt", weights_only=False)
    assert state["accumulate"] == 4                  # resume goes on from there


def test_auto_accumulate_stops_when_one_frame_does_not_fit(tmp_path, monkeypatch):
    monkeypatch.setenv("MIRAP_TEST_OOM_ATOMS", "100")             # below one frame (108 atoms)
    with pytest.raises(AssertionError, match="one frame per micro-batch"):
        _run(0, "-m", "mirap.train", _input(tmp_path / "a.toml", tmp_path / "a", train_xyz=DATA,
                                            valid_ratio=0.2, batch_size=4), cwd=tmp_path)


@needs_ddp
def test_auto_accumulate_on_one_rank_keeps_the_ranks_together(tmp_path, monkeypatch):
    """Only rank 1 runs out of memory (simulated): it redoes its steps in more micro-batches while
    rank 0 waits; the 2-rank run is still that of one process."""
    kw = dict(train_xyz=DATA, valid_ratio=0.2, batch_size=8)
    one = _run(0, "-m", "mirap.train", _input(tmp_path / "a.toml", tmp_path / "a", accumulate=1, **kw),
               cwd=tmp_path)
    monkeypatch.setenv("MIRAP_TEST_OOM_ATOMS", "300")
    monkeypatch.setenv("MIRAP_TEST_OOM_RANKS", "1")
    two = _run(2, "-m", "mirap.train", _input(tmp_path / "b.toml", tmp_path / "b", **kw), cwd=tmp_path)
    assert "[rank 1] accum" in two and "\naccum   step" not in two     # rank 0 never needed it
    _compare_runs(one, two, tmp_path / "a", tmp_path / "b")


def test_accumulate_must_be_a_whole_number(tmp_path):
    with pytest.raises(AssertionError, match="accumulate 0"):      # (_run: the run fails)
        _run(0, "-m", "mirap.train", _input(tmp_path / "a.toml", tmp_path / "a", train_xyz=DATA,
                                            valid_ratio=0.2, accumulate=0), cwd=tmp_path)


# ---------------------------------------------------------------------------
# in-process

def test_micro_lists_split_each_step_by_atoms():
    from mirap.train import micro_lists, step_groups
    nat = np.array([10, 20, 30, 40, 50, 60])
    lists = [np.array([0, 1, 2]), np.array([3, 4, 5])]
    assert micro_lists(lists, nat, 1) == lists
    m = micro_lists(lists, nat, 2)
    assert len(m) == 4
    np.testing.assert_array_equal(np.concatenate(m), np.arange(6))
    groups = list(step_groups(iter(m), 2))
    assert len(groups) == 2 and all(len(g) == 2 for g in groups)
    # fewer frames than pieces: empty pieces
    m = micro_lists([np.array([0])], nat, 3)
    assert sorted(len(p) for p in m) == [0, 0, 1]


def test_split_by_atoms_balances_and_keeps_order():
    from mirap.distributed import split_by_atoms
    g = np.random.default_rng(0)
    for n, k in ((1500, 8), (20, 3), (3, 8), (1, 2)):
        nat = g.integers(1, 200, n)
        idx = np.arange(100, 100 + n)
        parts = split_by_atoms(idx, nat, k)
        assert len(parts) == k
        np.testing.assert_array_equal(np.concatenate(parts), idx)
        if n >= 20 * k:                       # within one frame of an even split
            sums = [nat[p - 100].sum() for p in parts]
            assert max(sums) - min(sums) <= 2 * nat.max()


class _FakeComm:
    """``world`` identical ranks: a sum multiplies by ``world``."""

    def __init__(self, rank, world):
        self.rank, self.world, self.device = rank, world, torch.device("cpu")

    def sum_(self, t):
        return t.mul_(self.world)

    def max_(self, t):
        return t

    def broadcast_(self, t, src=0):               # "rank 0" holds ones
        return t.fill_(1)


def test_rank_steps_global_and_per_rank():
    from mirap.distributed import rank_steps
    nat = np.arange(1, 31)
    lists = [np.arange(0, 7), np.arange(7, 14), np.arange(14, 21), np.arange(21, 30)]
    got = [rank_steps(lists, nat, _FakeComm(r, 3), "global") for r in range(3)]
    for s, l in enumerate(lists):                  # the ranks' shares make up each batch
        np.testing.assert_array_equal(np.concatenate([g[0][s] for g in got]), l)
    assert got[0][1] == [int(nat[l].sum()) for l in lists]
    got = [rank_steps(lists, nat, _FakeComm(r, 3), "per_rank") for r in range(3)]
    assert [len(g[0]) for g in got] == [2, 2, 2]   # ceil(4 / 3) steps
    np.testing.assert_array_equal(got[0][0][1], lists[3])
    assert len(got[1][0][1]) == len(got[2][0][1]) == 0
    assert got[0][1] == [int(nat[:21].sum()), int(nat[21:30].sum())]


def test_grad_reducer_sums_and_keeps_unused_parameters_gradient_free():
    from mirap.distributed import GradReducer
    a = torch.nn.Parameter(torch.ones(3, 2))
    b = torch.nn.Parameter(torch.ones(4))
    unused = torch.nn.Parameter(torch.ones(2))
    frozen = torch.nn.Parameter(torch.ones(2), requires_grad=False)
    red = GradReducer([a, b, unused, frozen], _FakeComm(0, 2))
    (a.sum() * 2 + (b * b).sum()).backward()
    red()
    torch.testing.assert_close(a.grad, torch.full((3, 2), 4.0))
    torch.testing.assert_close(b.grad, torch.full((4,), 4.0))
    assert unused.grad is None and frozen.grad is None
    a.grad = b.grad = None                        # a rank with no frames in a step
    red()
    torch.testing.assert_close(a.grad, torch.zeros(3, 2))
    assert unused.grad is None


def test_strided_parameters_keep_their_layout():
    """The readout probes are transposed views; NCCL takes only contiguous
    buffers, and the gradients must keep the parameter's layout."""
    from mirap.distributed import GradReducer, broadcast_tensors
    p = torch.nn.Parameter(torch.randn(4, 3).t())
    assert not p.is_contiguous()
    (p * torch.arange(12.0).view(3, 4)).sum().backward()
    ref = p.grad.clone()
    GradReducer([p], _FakeComm(0, 2))()
    assert p.grad.stride() == p.stride()
    torch.testing.assert_close(p.grad, 2 * ref)
    step = torch.zeros((), dtype=torch.int64)
    broadcast_tensors([p.data, step], _FakeComm(1, 2))
    assert p.stride() == (1, 3) and bool((p == 1).all()) and int(step) == 1

def test_rank_steps_refuses_an_unknown_batch_mode():
    from mirap.distributed import rank_steps
    with pytest.raises(ValueError, match="ddp_batch 'each'"):
        rank_steps([np.arange(4)], np.ones(4, dtype=np.int64), _FakeComm(0, 2), "each")


def test_distributed_training_refuses_other_devices(monkeypatch):
    from mirap.distributed import init_distributed
    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setenv("LOCAL_RANK", "0")
    with pytest.raises(ValueError, match="not on device 'mps'"):
        init_distributed("mps")


# ---------------------------------------------------------------------------
# worker: one step's summed gradient against the global batch in one process

def _worker(mode, done_path):
    """``mode``: ddp_batch, or "charge": global batches of a model with
    charge, the first of them neutral."""
    from mirap.common.data import read_xyz
    from mirap.distributed import GradReducer, init_distributed, rank_steps
    from mirap.model import MIRAPConfig, MIRAPModel
    from mirap.train import (EFV, batch_lists, batch_terms, build_store,
                             fit_energy_reference, iterate_steps, label_counts,
                             loss_from_terms, store_natoms)
    f64 = torch.float64
    comm = init_distributed("cpu")
    cfg = MIRAPConfig(**dict(type_names=TYPES, cutoff_radial=5.0, cutoff_angular=4.0,
                                  widths=[8, 4, 3], n_basis=6, neurons=[16]))
    frames = read_xyz(DATA)
    rng = np.random.default_rng(1)
    if mode == "charge":
        mode, cfg.charge = "global", dict(dielectric=5.0, neurons=[8])
        first = np.random.default_rng(1).permutation(len(frames))[:7]
        for k, f in enumerate(frames):
            f["charge"] = 0.0 if k in first else 1.0 + k % 2
    store = build_store(frames, cfg, torch.device("cpu"), f64)
    torch.manual_seed(0)
    model = MIRAPModel(cfg, dtype=f64)
    with torch.no_grad():
        model.w_out.normal_(0.0, 0.3)
    fit_energy_reference(model, store)
    model.calibrate([store.collate(list(range(store.n)))])
    efv = EFV(model)
    # 4 batches of 7 frames: the last is short, and in "global" mode with 3
    # ranks a rank gets 1 frame of it
    lists = batch_lists(store, 7, rng)
    if cfg.charge is not None:
        assert all(frames[k]["charge"] == 0 for k in lists[0]) and any(frames[k]["charge"] for k in lists[1])
    local, _ = rank_steps(lists, store_natoms(store), comm, mode)
    reduce_grads = GradReducer(model.parameters(), comm)

    def step_loss(batch, counts=None):
        ei, f, v = efv(batch, create_graph=True)
        t = batch_terms(ei, f, v, batch)
        if counts is not None:
            t.update(n_e=counts[0], n_f=counts[1], n_v=counts[2])
        return loss_from_terms(t, WEIGHTS)

    for s, batch in enumerate(iterate_steps(store, local)):
        model.zero_grad(set_to_none=True)
        counts = (label_counts(batch, f64) if batch is not None
                  else torch.zeros(5, dtype=f64))
        comm.sum_(counts)
        lval = torch.zeros((), dtype=f64)
        if batch is not None:
            lval = step_loss(batch, counts)
            lval.backward()
        reduce_grads()
        got = {k: p.grad.clone() for k, p in model.named_parameters() if p.grad is not None}
        lsum = comm.sum_(lval.detach().clone())
        idx = (lists[s] if mode == "global" else
               [i for l in lists[s * comm.world:(s + 1) * comm.world] for i in l])
        model.zero_grad(set_to_none=True)
        ref = step_loss(store.collate(list(idx)))
        ref.backward()
        want = {k: p.grad for k, p in model.named_parameters() if p.grad is not None}
        assert got.keys() == want.keys()
        torch.testing.assert_close(lsum, ref.detach(), rtol=1e-12, atol=0)
        for k in want:
            torch.testing.assert_close(got[k], want[k], rtol=1e-9, atol=1e-12)
    comm.barrier()
    if comm.main:
        with open(done_path, "w") as f:
            f.write("ok")
    comm.close()


if __name__ == "__main__":
    _worker(*sys.argv[1:3])

