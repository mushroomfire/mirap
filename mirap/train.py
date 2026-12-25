# Copyright 2025 Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""
MIRAP trainer.

Training reads array datasets (mirap.arraydata; neighbours searched on the
device per batch); xyz files are converted to arrays once. The xyz reader
and the host neighbour lists (mirap.common) serve the calculators,
prediction and the test set. The training recipe is fixed: an MAE loss over
the energy per atom, the per-atom force-error norm and the six virial
components per atom; hybrid Muon; a cosine schedule after a linear warmup;
gradients clipped at norm 10.

Compiled training (``mirap.common.compiled_autograd``): the
energy → autograd force graph is traced once with ``make_fx`` (parameters
as inputs), detach nodes stripped, and the graph compiled with dynamic
shapes.

Usage::

    mirap train input.toml
    torchrun --standalone --nproc_per_node=K -m mirap.train input.toml   # K GPUs

with ``input.toml`` holding a ``[model]`` table (:class:`MIRAPConfig` keys)
and a ``[train]`` table (:class:`TrainConfig` keys); ``#`` starts a comment,
and a key that is left out takes its default
(``examples/input-reference.toml`` lists every key). Under ``torchrun`` the trainer is data
parallel (:mod:`mirap.distributed`): by default each rank takes ~1/K of the
frames of every batch and the step is that of the single-device run.
"""

import dataclasses
import json
import math
import os
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from torch.func import functional_call
from torch.fx.experimental.proxy_tensor import make_fx

from .common.compiled_autograd import (apply_compile_patches, inductor_options,
                                 strip_detach)
from .common.data import read_xyz
from .common.datapath import StreamDataStore, iter_collated, preprocess_structures
from .charge import ChargeInput, charge_energies, host_deficit
from .common.precision import full_fp32
from .common.runtime import ensure_triton_runtime
from .arraydata import ArrayMix, ArrayStore, array_files, normalize_set, write_xyz_frames
from .distributed import (Comm, GradReducer, SharedArrays, broadcast_tensors,
                          init_distributed, max_divergence, model_state_tensors,
                          rank_steps, split_by_atoms)
from .model import (MIRAPConfig, MIRAPModel, centroid_virials, charged_energy_forces_virial, energy_forces_virial,
                    frame_composition, geometry_args, resolve_config)
from .optim import HybridMuon
from .split import array_split, xyz_split
from . import envelope, inputs, report, takeover
from .predict import predict_lists, save as save_predictions, summary as prediction_summary
from .report import EV_A3_TO_GPA

VIRIAL_6 = [0, 4, 8, 1, 5, 6]
MAX_GRAD_NORM = 10.0                      # gradient clipping (global norm)

@dataclasses.dataclass
class TrainConfig:
    """The ``"train"`` section of an input file. The recipe itself is fixed
    (see the module docstring)."""
    # xyz datasets are converted once into array directories in
    # <out_dir>/arrays (reused while the files and the split are unchanged)
    train_xyz: Optional[str] = None
    # array datasets (arraydata.py; for 10^8-frame sets such as OMat24),
    # used instead of the xyz files when given
    train_arrays: Optional[str] = None
    valid_arrays: Optional[str] = None
    test_arrays: Optional[str] = None
    valid_max_frames: int = 0             # periodic validation on a subset
    # atom budget per batch; 0 = batch_size frames; default (None): 30000 for
    # array datasets, batch_size frames for xyz files
    batch_atoms: Optional[int] = None
    arrays_in_memory: bool = True         # load the training arrays into RAM (random
                                          # batches from a memory map are latency-bound)
    # validation data (required): valid_xyz / valid_arrays, or valid_ratio, the
    # share of the training frames held out, drawn with seed (mirap.split:
    # export_validation writes the same split for other models)
    valid_xyz: Optional[str] = None
    valid_ratio: float = 0.0
    # "stratified": per (element combination, size class) stratum,
    # tiny cells (<= 4 atoms) and strata of < 20 frames all in training; "random"
    valid_strategy: str = "stratified"
    test_xyz: Optional[str] = None        # evaluated once, with the final model
    # write the final model's predictions of the training, validation and test
    # frames: <out_dir>/predict/{train,valid,test}.npz (mirap.predict)
    predict: bool = False
    energy_key: str = "energy"
    out_dir: str = "."
    epochs: int = 100
    batch_size: int = 8                   # frames per batch
    lr: float = 4e-3
    lr_min: float = 2e-6                  # cosine decay floor
    warmup_epochs: float = 1
    weight_decay: float = 1e-3
    # loss weights: energy per atom, per-atom force-error norm, virial per atom
    lambda_e: float = 20.0
    lambda_f: float = 20.0
    lambda_v: float = 5.0
    # models with spin: per-atom norm of the magnetic-force error (eV per Bohr magneton)
    lambda_m: float = 20.0
    # models with charge: how far the levels of the atoms of frames without defects (key host_gap) lie
    # inside the band gap (mean per atom, eV); zero once they are outside
    lambda_host: float = 5.0
    # "squared": the energy term is the square of the per-atom energy error
    # over twice its running mean (an exponential average of the batches'
    # energy MAE), so a frame at the typical error is weighed as by the MAE
    # and a frame k times worse k times as much (rare configurations with
    # large errors, e.g. a defect path among many bulk frames); "mae": the
    # MAE (the default)
    energy_loss: str = "mae"
    # "squared": the force term is the squared per-atom force-error norm over
    # twice its running mean, the same weighting per atom (an atom far off,
    # e.g. the one defect atom of a large cell, weighs as much as its error);
    # "mae": the mean per-atom force-error norm (the default)
    force_loss: str = "mae"
    # two stages: from this fraction of the training steps on (the cosine
    # schedule continues), the energy weight is lambda_e x
    # stage2_energy_factor; 0 = one stage
    stage2_start: float = 0.0
    stage2_energy_factor: float = 10.0
    device: str = "auto"
    dtype: str = "float32"
    tf32: bool = True                     # float32 matmuls on TF32 tensor cores (CUDA)
    compile: bool = False                 # make_fx + torch.compile
    # "inductor" (CUDA) | "fx" (the traced graph uncompiled: tests, CPU)
    compile_backend: str = "inductor"
    # MIRAP-X on CUDA: the messages through the fused edge operations
    # (mirap/xfused.py; the same gradients, about half the memory); false: the plain path
    fused: bool = True
    seed: int = 0
    eval_every: int = 1                   # training and validation errors every N epochs
    max_hours: float = 0.0                # training budget: stop (then evaluate) when
                                          # the next epoch would not fit
    # the checkpoint <out_dir>/mirap_checkpoint.pt, the whole training state
    # (weights, optimiser, step and learning rate, data order, random
    # generators), is written every checkpoint_every epochs, after the last
    # one and when max_hours stops the run (0: never)
    checkpoint_every: int = 1
    # continue from the checkpoint in out_dir, if there is one: jobs chained
    # with the same input (and max_hours) give the uninterrupted run
    resume: bool = False
    train_max_frames: int = 0             # array datasets: train on a random subset (0 = all)
    # a progress line of the training steps every log_every steps (epoch, step,
    # loss, speed, time left): refreshed in place on a terminal, else a log
    # line; 0: the epoch rows only (for runs whose epochs take long)
    log_every: int = 0
    # multi-GPU (torchrun): "global" = batch_atoms / batch_size is the batch of
    # one step, split across the ranks (the single-GPU run); "per_rank" = every
    # rank takes a full batch, so a step covers world_size batches
    ddp_batch: str = "global"
    # gradient accumulation: a rank's batch of a step in this many micro-batches of nearly equal atoms,
    # their gradients summed before the one optimiser step (the loss normalised over the whole batch):
    # the same step in about 1/accumulate of the memory, one micro-batch after the other. "auto": 1 to
    # start, doubled when a step runs out of GPU memory (the step redone with the same frames) or its
    # peak passes 92 % of the GPU memory (from the next step on); an integer fixes it
    accumulate: Union[int, str] = "auto"
    arrays_shm: str = "/dev/shm"          # node-shared copy of train_arrays ("" = off)
    # several array datasets mixed at sampling weights, instead of train_arrays:
    # [{"path": ..., "weight": 1.0, "energy": true, "forces": true, "stress": true}]
    # (arraydata.ArrayMix); valid_arrays may also be a list of paths
    train_sets: Optional[List] = None
    # fine-tuning: start from this checkpoint (its config and weights; the
    # input's "model" section may be omitted, and must match if given)
    init_from: Optional[str] = None
    init_scaling: str = "keep"            # keep | recalibrate (on the new data, folded
                                          # into the first layer: same function)
    init_energy_ref: str = "refit"        # refit (the loaded model on the new data) | keep
    # stop before training when pair_style mirap/kk would not run the architecture on its fast
    # path (mirap.envelope; false: research architectures, MD on the generic kernels)
    md_envelope: bool = True
    freeze: List[str] = dataclasses.field(default_factory=list)   # parameter-name
                                          # prefixes or "descriptor" / "fitting" / "embedding"

    @classmethod
    def from_dict(cls, d: Dict) -> "TrainConfig":
        """The ``"train"`` section of an input file; unknown keys fail."""
        unknown = set(d) - {f.name for f in dataclasses.fields(cls)}
        if unknown:
            raise ValueError(f"unknown train keys: {sorted(unknown)}")
        return cls(**d)


# ---------------------------------------------------------------------------
# Data

def _store_config(cfg: MIRAPConfig) -> Dict:
    """The cutoffs and elements the XYZ neighbour preprocessing needs."""
    return {
        "cutoff_radial": (max(cfg.cutoff_radial_per_type)
                          if cfg.cutoff_radial_per_type else cfg.cutoff_radial),
        "cutoff_angular": (max(cfg.cutoff_angular_per_type)
                           if cfg.cutoff_angular_per_type else cfg.cutoff_angular),
        "cutoff_radial_per_type": cfg.cutoff_radial_per_type,
        "cutoff_angular_per_type": cfg.cutoff_angular_per_type,
        "type_names": list(cfg.type_names),
        "charge": None if cfg.charge is None else cfg.charge.get("neutral_default", False),
    }


def build_store(frames, cfg: MIRAPConfig, device, dtype) -> StreamDataStore:
    """The frame store of XYZ frames with host neighbour lists (calculators,
    prediction, the test set; training converts XYZ data to arrays)."""
    np_dtype = np.float32 if dtype == torch.float32 else np.float64
    structures = preprocess_structures(frames, _store_config(cfg), dtype=np_dtype)
    return StreamDataStore(structures, device, dtype)


def batch_lists(store, batch_size, rng=None, batch_atoms: int = 0,
                weighted: bool = False) -> List:
    """Frame-index lists of the batches: ``batch_size`` frames (or ~``batch_atoms``
    atoms for an ``ArrayStore``), shuffled with ``rng``. ``weighted``: the
    frames of a training epoch (an :class:`ArrayMix` draws its sets at their
    weights; other stores take every frame once either way)."""
    if isinstance(store, ArrayStore):
        return store.batch_lists(batch_atoms, 0 if batch_atoms else batch_size, rng,
                                 weighted=weighted)
    order = np.arange(store.n) if rng is None else rng.permutation(store.n)
    return [order[s:s + batch_size].tolist() for s in range(0, store.n, batch_size)]


def iterate_lists(store, lists):
    """Collated device batches of ``lists``; the CPU half of the collate runs
    ahead in a background thread."""
    if isinstance(store, ArrayStore):
        return store.iterate(lists)
    return iter_collated(store, lists)


def iterate_steps(store, lists):
    """Batches of ``lists`` in order, ``None`` for an empty list (a rank
    without frames in a step)."""
    it = iterate_lists(store, [l for l in lists if len(l)])
    try:
        for l in lists:
            yield next(it) if len(l) else None
    finally:
        close = getattr(it, "close", None)
        if close is not None:
            close()


def micro_lists(lists, natoms: np.ndarray, accumulate: int) -> List:
    """Gradient accumulation: each step's frame list cut into ``accumulate``
    pieces of nearly equal atoms, flattened in order (``lists`` as they are
    for 1). A piece may be empty when a step has fewer frames."""
    if accumulate == 1:
        return list(lists)
    return [m for l in lists for m in split_by_atoms(l, natoms[np.asarray(l, dtype=np.int64)], accumulate)]


def step_groups(batches, accumulate: int):
    """The batches of :func:`iterate_steps` over :func:`micro_lists`, one list
    of ``accumulate`` per optimiser step (``None`` for an empty piece)."""
    group = []
    for b in batches:
        group.append(b)
        if len(group) == accumulate:
            yield group
            group = []


def store_natoms(store) -> np.ndarray:
    """Atom count of every frame, indexed by the frame ids of the lists."""
    return store.natoms_all if isinstance(store, ArrayStore) else np.asarray(store.natoms)


def store_atom_count(store) -> int:
    """Atoms of the frames a store holds (an array store may hold a sample of
    its arrays' frames)."""
    if isinstance(store, ArrayStore):           # a mix of array sets too (ArrayMix)
        return int(store.natoms_all[store.frames].sum())
    return int(np.asarray(store.natoms).sum())


# ---------------------------------------------------------------------------
# Energy / forces / virial, eager or traced

class EFV:
    """Energy, forces and virial of a batch (and, of a model with spin, the
    magnetic forces); ``mode`` is ``"eager"`` or a
    compile backend: ``"inductor"`` (torch.compile of the traced force
    graph) or ``"fx"`` (the traced graph, uncompiled)."""

    MODES = ("eager", "inductor", "fx")

    def __init__(self, model: MIRAPModel, mode: str = "eager"):
        if mode not in self.MODES:
            raise ValueError(f"EFV mode {mode!r}: choose from {self.MODES}")
        self.model = model
        if mode != "eager" and model.charge is not None:
            raise NotImplementedError("a model with charge runs eagerly (compile = false)")
        self.mode = mode
        self._compiled = None
        self._compiled_e = None
        if mode != "eager":
            apply_compile_patches()
            self.keys = [k for k, _ in model.named_parameters()] + \
                        [k for k, _ in model.named_buffers()]

    def _pvals(self):
        d = {**dict(self.model.named_parameters()),
             **dict(self.model.named_buffers())}
        return tuple(d[k] for k in self.keys)

    def _extra(self, extra) -> Dict:
        """The keyword arguments of the model behind the geometry: ``comp``
        (MoLE), ``x_pairs`` (MIRAP-X with a shorter cutoff) and ``spins`` (the
        magnetic moments) and ``charge`` (the total charges with the positions
        and cells), in that order."""
        m = self.model
        names = (["comp"] * m.uses_composition + ["x_pairs"] * m.x_subset + ["spins"] * (m.spin is not None)
                 + ["charge"] * (m.charge is not None))
        return dict(zip(names, extra))

    @staticmethod
    def _energy_fn(call, kw):
        """(``energy_fn``, spins) of :func:`mirap.model.energy_forces_virial`:
        ``call(rr, ra, kw)`` is the model on two pair-vector lists."""
        kw = dict(kw)
        spins = kw.pop("spins", None)
        if spins is None:
            return (lambda rr, ra: call(rr, ra, kw)), None
        return (lambda rr, ra, sp: call(rr, ra, {**kw, "spins": sp})), spins

    def _raw(self, pvals, rij_r, rij_a, pi_r, pj_r, pi_a, pj_a, types, *extra):
        pd = dict(zip(self.keys, pvals))
        fn, spins = self._energy_fn(lambda rr, ra, kw: functional_call(
            self.model, pd, (rr, ra, pi_r, pj_r, pi_a, pj_a, types), kw), self._extra(extra))
        return energy_forces_virial(self.model, fn, rij_r, rij_a, pi_r, pj_r,
                                    pi_a, pj_a, types, create_graph=True, spins=spins)

    def _energy(self, pvals, rij_r, rij_a, pi_r, pj_r, pi_a, pj_a, types, *extra):
        """Per-atom energies with ZBL, no forces."""
        m = self.model
        pd = dict(zip(self.keys, pvals)) if self.mode != "eager" else None
        kw = self._extra(extra)
        args = (rij_r, rij_a, pi_r, pj_r, pi_a, pj_a, types)
        ei = functional_call(m, pd, args, kw) if pd is not None else m(*args, **kw)
        if m.has_zbl:
            ei = ei.index_add(0, pi_a, m.zbl_pair(types, pi_a, pj_a, rij_a, need_grad=False)[0])
        return ei

    @torch.no_grad()
    def energies(self, batch):
        """Per-atom energies (ZBL included) without forces: the energy-only
        pass of the energy-reference refit, compiled like the force graph."""
        inputs = self._inputs(batch)
        if self.mode == "eager":
            return self._energy(None, *inputs)
        if self._compiled_e is None:
            gm = make_fx(lambda *a: self._energy(*a), tracing_mode="symbolic",
                         _allow_non_fake_inputs=True)(*self._prime_args(inputs[:7]))
            self._compiled_e = gm if self.mode == "fx" else torch.compile(
                gm, dynamic=True, options=inductor_options(self.model.xnet is not None))
        return self._compiled_e(self._pvals(), *inputs)

    def _inputs(self, batch):
        """Geometry arguments, plus the (N, T) frame composition of every
        atom for a MoLE model (``batch["atom_comp"]`` if given, else from
        ``struct_idx``; a batch without it is one frame) and, for MIRAP-X
        with a shorter cutoff, the indices of the pairs within it
        (``batch["x_pairs"]`` if given)."""
        geom = geometry_args(batch)
        m = self.model
        extra = ()
        if m.uses_composition:
            comp = batch.get("atom_comp")
            if comp is None:
                types = batch["atom_types"]
                if "struct_idx" in batch:
                    comp = frame_composition(types, batch["struct_idx"],
                                             int(batch["num_structures"]), m.num_types, m.dtype)
                else:
                    comp = frame_composition(types, torch.zeros_like(types), 1, m.num_types,
                                             m.dtype)
            extra += (comp,)
        if m.x_subset:
            xp = batch.get("x_pairs")              # given: e.g. the MD calculator's Verlet list
            extra += (m.x_pair_index(batch["rij_ang"]) if xp is None else xp,)
        if m.spin is not None:
            if "magmoms" not in batch:
                raise ValueError("a model with spin needs the magnetic moments of every frame "
                                 "(the column magmoms of the xyz file)")
            extra += (batch["magmoms"],)
        if m.charge is not None:
            extra += (ChargeInput(batch["charge"], batch["positions"], batch["cells"],
                                  [int(n) for n in batch["natoms"].tolist()]),)
        return geom + extra

    def _prime_args(self, geom):
        """Tracing inputs with prime atom / pair counts, so no batch dim can
        be specialised as a model dimension."""
        m = self.model
        dev, dt = geom[0].device, geom[0].dtype
        # make_fx gives equal input sizes one symbol: a count equal to a
        # parameter dimension (89 elements) would be specialised with it
        dims = {int(s) for t in self._pvals() for s in t.shape}
        na, npr, npa, nx = [p for p in (53, 101, 89, 97, 103, 107, 109, 113, 127, 131,
                                        137, 139, 149, 151, 157, 163, 167, 173, 179, 181)
                            if p not in dims][:4]
        g = torch.Generator().manual_seed(0)

        def rij(n, rc):
            v = torch.randn(n, 3, generator=g, dtype=torch.float64)
            v = v / v.norm(dim=1, keepdim=True)
            r = 1.0 + torch.rand(n, 1, generator=g, dtype=torch.float64) * (0.9 * rc - 1.0)
            return (v * r).to(device=dev, dtype=dt)

        types = (torch.arange(na) % m.num_types).to(dev)
        ints = [torch.randint(0, na, (k,), generator=g).to(dev)
                for k in (npr, npr, npa, npa)]
        extra = ()
        if m.uses_composition:                    # two frames of the tracing atoms
            sidx = (torch.arange(na) >= na // 2).long().to(dev)
            extra += (frame_composition(types, sidx, 2, m.num_types, dt),)
        if m.x_subset:
            extra += (torch.randint(0, npa, (nx,), generator=g).to(dev),)
        if m.spin is not None:
            extra += (torch.randn(na, 3, generator=g, dtype=torch.float64).to(device=dev, dtype=dt),)
        return (self._pvals(), rij(npr, m.rc_radial), rij(npa, m.rc_angular),
                *ints, types, *extra)

    def __call__(self, batch, create_graph: bool):
        inputs = self._inputs(batch)
        geom = inputs[:7]
        if self.mode == "eager":
            m = self.model
            if m.charge is not None:
                return charged_energy_forces_virial(m, geom, create_graph=create_graph,
                                                    **self._extra(inputs[7:]))
            rest = geom[2:]
            fn, spins = self._energy_fn(lambda rr, ra, kw: m(rr, ra, *rest, **kw),
                                        self._extra(inputs[7:]))
            return energy_forces_virial(m, fn, *geom, create_graph=create_graph, spins=spins)
        if self._compiled is None:
            gm = make_fx(lambda *a: self._raw(*a), tracing_mode="symbolic",
                         _allow_non_fake_inputs=True)(*self._prime_args(geom))
            strip_detach(gm)
            if self.mode == "fx":
                self._compiled = gm
            else:
                self._compiled = torch.compile(gm, dynamic=True,
                                               options=inductor_options(self.model.xnet is not None))
        if not create_graph:            # evaluation: the force graph, nothing kept for a backward
            with torch.no_grad():
                return self._compiled(self._pvals(), *inputs)
        return self._compiled(self._pvals(), *inputs)

    def centroid(self, batch):
        """Energies, forces and the per-atom virials in the centroid form of
        the site energies (eager; :func:`mirap.model.centroid_virials`)."""
        if self.model.charge is not None:
            raise NotImplementedError("the per-atom virial of a model with charge is not supported")
        inputs = self._inputs(batch)
        return centroid_virials(self.model, *inputs[:7], **self._extra(inputs[7:]))


def batch_terms(ei, forces, virial, batch, mforces=None, levels=None):
    """Per-batch sums for the loss (frame-weighted) and the metrics.
    ``mforces``: the magnetic forces of a model with spin; ``levels``: the
    (N, 2) levels of a model with charge (``ChargeModel.edges``), against the
    band gaps of the frames without defects."""
    dt = ei.dtype
    ns = batch["num_structures"]
    sidx = batch["struct_idx"]
    etot = torch.zeros(ns, dtype=dt, device=ei.device).index_add(0, sidx, ei)
    na = batch["natoms"]
    w = batch["weight"]
    out = {}
    em = batch["energy_mask"].to(dt)
    de = (etot - batch["energy"]) / na * em
    out.update(e=(de * de).sum(), n_e=em.sum())
    fm = batch["force_mask"].to(dt).unsqueeze(-1)
    df = (forces - batch["forces"]) * fm
    aw = w[sidx].unsqueeze(-1)
    out.update(f=(df * df).sum() / 3.0, n_f=fm.sum())
    vm = batch["virial_mask"].to(dt).unsqueeze(-1)
    vs = torch.zeros(ns, 9, dtype=dt, device=ei.device).index_add(0, sidx, virial)
    dv = (vs[:, VIRIAL_6] - batch["virial"][:, VIRIAL_6]) / na.unsqueeze(-1) * vm
    out.update(n_v=vm.sum())
    # unweighted errors for the metrics: per-frame |ΔE|/N, the force
    # components, the 6 independent stress components (stress = -W/V)
    ds = (vs[:, VIRIAL_6] - batch["virial"][:, VIRIAL_6]) / batch["volumes"].clamp(min=1e-9).unsqueeze(-1) * vm
    out.update(e_mae=de.abs().sum(), f_mae=df.abs().sum() / 3.0,
               s_mae=ds.abs().sum() / 6.0, s=(ds * ds).sum() / 6.0)
    # absolute-error sums for the loss (and the squared energy error, energy_loss "squared")
    out.update(e_abs=(w * de.abs()).sum(), e_sq=(w * de * de).sum(),
               f_sq=(aw[:, 0] * (df * df).sum(-1)).sum(),
               f_norm=(aw[:, 0] * torch.linalg.vector_norm(df, dim=-1)).sum(),
               v_abs=(w.unsqueeze(-1) * dv.abs()).sum() / 6.0)
    if mforces is not None:
        mm = batch["mforce_mask"].to(dt).unsqueeze(-1)
        dm = (mforces - batch["mforces"]) * mm
        out.update(m=(dm * dm).sum() / 3.0, n_m=mm.sum(), m_mae=dm.abs().sum() / 3.0,
                   m_norm=(aw[:, 0] * torch.linalg.vector_norm(dm, dim=-1)).sum())
    if levels is not None and "host" in batch:
        out["host"], out["n_h"] = host_deficit(levels, batch["host"], sidx)
    return out


def loss_from_terms(t, weights, e_scale=None, f_scale=None):
    """The loss of a batch: MAE of the energy per atom, of the per-atom
    force-error norm and of the virial components per atom, weighted by
    ``weights`` = (lambda_e, lambda_f, lambda_v, lambda_m: the per-atom norm
    of the magnetic-force error, models with spin, lambda_host: the mean depth
    of the levels of host atoms in the band gap, models with charge). With
    ``e_scale`` (eV/atom, energy_loss "squared") the energy term is the mean of the squared
    energy error per atom over 2 e_scale instead, with ``f_scale`` (eV/Å,
    force_loss "squared") the force term the mean squared force-error norm
    over 2 f_scale."""
    le, lf, lv, *lm = weights
    # a batch without labels of a kind has a zero sum there; clamping the
    # count (instead of testing it) keeps the step free of host syncs
    e = t["e_abs"] if e_scale is None else t["e_sq"] / (2.0 * e_scale)
    f = t["f_norm"] if f_scale is None else t["f_sq"] / (2.0 * f_scale)
    loss = (le * e / t["n_e"].clamp(min=1.0)
            + lf * f / t["n_f"].clamp(min=1.0)
            + lv * t["v_abs"] / t["n_v"].clamp(min=1.0))
    if "m_norm" in t:
        loss = loss + lm[0] * t["m_norm"] / t["n_m"].clamp(min=1.0)
    if "host" in t:
        loss = loss + lm[1] * t["host"] / t["n_h"].clamp(min=1.0)
    return loss


def label_counts(batch, dtype) -> torch.Tensor:
    """(n_e, n_f, n_v, n_m, n_h) of a batch, the denominators of :func:`batch_terms`."""
    mm, host = batch.get("mforce_mask"), batch.get("host")
    none = batch["natoms"].new_zeros((), dtype=dtype)
    return torch.stack([batch["energy_mask"].to(dtype).sum(),
                        batch["force_mask"].to(dtype).sum(),
                        batch["virial_mask"].to(dtype).sum(),
                        mm.to(dtype).sum() if mm is not None else none,
                        (batch["natoms"] * ~torch.isnan(host[:, 0])).to(dtype).sum() if host is not None else none])


@full_fp32()
def evaluate(efv: EFV, store, batch_size, batch_atoms: int = 0,
             comm: Optional[Comm] = None) -> Dict[str, float]:
    """Unweighted MAE and RMSE of the energy per atom (``E_mae``,
    ``E_rmse``: meV/atom), the force components (``F_*``: meV/Å) and the
    stress components (``S_*``: GPa), and for a model with spin of the
    magnetic-force components (``M_*``: meV per Bohr magneton). With ``comm`` the ranks share the
    batches and every rank returns the errors of the whole set."""
    spin = efv.model.spin is not None
    s = {k: 0.0 for k in ("e", "n_e", "f", "n_f", "s", "n_v", "e_mae", "f_mae", "s_mae")
         + (("m", "n_m", "m_mae") if spin else ())}
    lists = batch_lists(store, batch_size, batch_atoms=batch_atoms)
    shard = comm is not None and comm.world > 1
    if shard:
        lists = lists[comm.rank::comm.world]
    for batch in iterate_lists(store, lists):
        with torch.enable_grad():
            ei, f, v, *mf = efv(batch, create_graph=False)
        t = batch_terms(ei.detach(), f.detach(), v.detach(), batch, *(x.detach() for x in mf))
        for k in s:
            s[k] += t[k].double()           # summed on the device: no sync per batch
    if shard:
        v = comm.sum_(torch.stack([torch.as_tensor(x, dtype=torch.float64).to(comm.device)
                                   for x in s.values()]))
        s = dict(zip(s, v.tolist()))
    s = {k: float(v) for k, v in s.items()}
    def rm(a, n, unit):
        return (unit * math.sqrt(s[a] / s[n]) if s[n] > 0 else float("nan"))
    def ma(a, n, unit):
        return (unit * s[a] / s[n] if s[n] > 0 else float("nan"))
    out = {"E_mae": ma("e_mae", "n_e", 1000.0), "F_mae": ma("f_mae", "n_f", 1000.0),
           "S_mae": ma("s_mae", "n_v", EV_A3_TO_GPA), "E_rmse": rm("e", "n_e", 1000.0),
           "F_rmse": rm("f", "n_f", 1000.0), "S_rmse": rm("s", "n_v", EV_A3_TO_GPA)}
    if spin:
        out.update(M_mae=ma("m_mae", "n_m", 1000.0), M_rmse=rm("m", "n_m", 1000.0))
    return out


def loss_out_header(spin: bool = False) -> str:
    cols = ("E", "F", "S") + (("M",) if spin else ())
    return ("# mirap loss.out 3 · MAE: E meV/atom, F meV/Å, S GPa"
            + (", M (magnetic force) meV/μB" if spin else "") + "\n# epoch lr loss "
            + " ".join(f"{s}_{c}" for s in ("train", "valid") for c in cols) + " time_s\n")


def loss_out_row(epoch, lr, loss, tr, va, seconds, spin: bool = False) -> str:
    keys = ("E_mae", "F_mae", "S_mae") + (("M_mae",) if spin else ())
    return (f"{epoch} {lr:.4e} {loss:.6e} "
            + " ".join(f"{m.get(k, math.nan):.5g}" for m in (tr, va) for k in keys)
            + f" {seconds:.2f}\n")


# ---------------------------------------------------------------------------
# Initialisation

class EnergyShift:
    """Closed-form per-element energy reference: accumulate the weighted
    per-atom energy residual of every training batch against the frames'
    compositions, then shift ``e_ref`` by the least-squares correction at the
    end of the epoch."""

    def __init__(self, model: MIRAPModel, comm: Optional[Comm] = None):
        T = model.num_types
        dev, dt = model.e_ref.device, torch.float64
        self.model = model
        self.comm = comm or Comm()             # the sums of all ranks' batches
        self.a = torch.zeros(T, T, dtype=dt, device=dev)
        self.b = torch.zeros(T, dtype=dt, device=dev)

    @torch.no_grad()
    def add(self, ei, batch):
        T = self.model.num_types
        ns, sidx = batch["num_structures"], batch["struct_idx"]
        comp = torch.zeros(ns * T, dtype=torch.float64, device=ei.device).index_add(
            0, sidx * T + batch["atom_types"],
            torch.ones_like(ei, dtype=torch.float64)).view(ns, T)
        etot = torch.zeros(ns, dtype=torch.float64,
                           device=ei.device).index_add(0, sidx, ei.double())
        na = batch["natoms"].double()
        w = batch["weight"].double() * batch["energy_mask"].double() / (na * na)
        r = etot - batch["energy"].double()
        self.a += comp.T @ (w.unsqueeze(-1) * comp)
        self.b += comp.T @ (w * r)

    def snapshot(self):
        """The sums so far (a step redone after running out of memory restores them)."""
        return self.a.clone(), self.b.clone()

    def restore(self, snap):
        self.a.copy_(snap[0])
        self.b.copy_(snap[1])

    @torch.no_grad()
    def apply(self):
        T = self.a.shape[0]
        self.comm.sum_(self.a)
        self.comm.sum_(self.b)
        if float(self.a.trace()) > 0:
            lam = 1e-8 * float(self.a.trace()) / T
            eye = torch.eye(T, dtype=self.a.dtype, device=self.a.device)
            d = torch.linalg.solve(self.a + lam * eye, self.b)
            self.model.e_ref.sub_(d.to(self.model.e_ref.dtype))
        self.a.zero_()
        self.b.zero_()


@torch.no_grad()
@full_fp32()
def refit_energy_reference(model: MIRAPModel, efv, store, batch_size: int,
                           batch_atoms: int = 0, robust: bool = True, iters: int = 30,
                           comm: Optional[Comm] = None, chunk: int = 1_000_000):
    """Shift ``e_ref`` so the *current* model has no per-element energy bias
    on the frames of one training epoch of ``store`` (every frame; a mix at
    its sets' weights): an energy-only pass (``efv.energies``), then L1
    (IRLS; the estimator of the MAE loss) or, without ``robust``, least
    squares on the per-atom residuals.

    Memory: per frame its residual and, sparse, the fractions of the elements
    it holds (~45 bytes for a three-element frame); the normal equations and
    the residuals are computed in float64 over dense blocks of ``chunk``
    frames. With
    ``comm`` each rank evaluates a share of the batches and every normal-
    equation sum is all-reduced, so all ranks solve the same system."""
    comm = comm or Comm()
    T = model.num_types
    f64, dev = torch.float64, model.e_ref.device
    lists = batch_lists(store, batch_size, batch_atoms=batch_atoms, weighted=True)
    if comm.world > 1:
        lists = lists[comm.rank::comm.world]
    rs, ms, fis, els, fracs = [], [], [], [], []
    k = 0
    for batch in iterate_lists(store, lists):
        ei = efv.energies(batch)
        ns, sidx = batch["num_structures"], batch["struct_idx"]
        etot = torch.zeros(ns, dtype=f64, device=dev).index_add(0, sidx, ei.double())
        na = batch["natoms"].double()
        comp = torch.zeros(ns * T, dtype=torch.float32, device=dev).index_add(
            0, sidx * T + batch["atom_types"], torch.ones_like(ei, dtype=torch.float32)).view(ns, T)
        row, col = comp.nonzero(as_tuple=True)
        fis.append((row + k).int())
        els.append(col.short())
        fracs.append(comp[row, col] / na.float()[row])
        rs.append((etot - batch["energy"].double()) / na)
        ms.append(batch["energy_mask"])
        k += ns
    n = k

    def cat(parts, dtype):
        out = torch.cat(parts) if parts else torch.zeros(0, dtype=dtype, device=dev)
        parts.clear()
        return out
    r, m = cat(rs, f64), cat(ms, torch.bool).double()
    fi, el, fr = cat(fis, torch.int32), cat(els, torch.int16), cat(fracs, torch.float32)
    bounds = torch.arange(0, n + chunk, chunk, device=dev).clamp(max=n)
    ebounds = torch.searchsorted(fi, bounds.int()).tolist()
    bounds = bounds.tolist()

    def block(c):
        """The dense (frames, T) compositions of block c."""
        s0, s1 = bounds[c], bounds[c + 1]
        e0, e1 = ebounds[c], ebounds[c + 1]
        a = torch.zeros(s1 - s0, T, dtype=f64, device=dev)
        a[fi[e0:e1].long() - s0, el[e0:e1].long()] = fr[e0:e1].double()
        return a, slice(s0, s1)

    nblocks = len(bounds) - 1

    def normal(w):
        """(A^T W A, A^T W r), W = diag(w m), summed over the ranks."""
        M = torch.zeros(T, T, dtype=f64, device=dev)
        v = torch.zeros(T, dtype=f64, device=dev)
        for c in range(nblocks):
            a, sl = block(c)
            aw = a * (w[sl] * m[sl]).unsqueeze(-1)
            M += aw.T @ a
            v += aw.T @ r[sl]
        return comm.sum_(M), comm.sum_(v)

    def resid(d):
        out = torch.empty_like(r)
        for c in range(nblocks):
            a, sl = block(c)
            out[sl] = r[sl] - a @ d
        return out

    # frames holding each element (with an energy label), all ranks
    counts = comm.sum_(torch.zeros(T, dtype=f64, device=dev).index_add(
        0, el.long(), m[fi.long()])).long().cpu()
    M, v = normal(torch.ones_like(r))
    if float(M.trace()) == 0:
        return counts
    eye = 1e-8 * float(M.trace()) / T * torch.eye(T, dtype=f64, device=dev)
    d = torch.linalg.solve(M + eye, v)
    for _ in range(iters if robust else 0):
        M, v = normal(1.0 / resid(d).abs().clamp(min=1e-4))
        d = torch.linalg.solve(M + eye, v)
    model.e_ref.sub_(d.to(model.e_ref.dtype))
    return counts


@torch.no_grad()
def fit_energy_reference(model: MIRAPModel, store):
    """Per-element reference energies by ridge least squares on composition,
    so the network starts from the right per-atom energy scale. For a model
    with charge the mean energies of a positive and of a negative charge are
    fitted first (:func:`mirap.charge.charge_energies`)."""
    T = model.num_types
    if model.charge is not None:
        A, y = store.composition_energy(charge=True) if isinstance(store, ArrayStore) else store.composition_energy(T)
        counts, q = A[:, :T], A[:, T:]
        c = charge_energies(counts, q, y)
        lam = 1e-6 * np.trace(counts.T @ counts) / T
        e = np.linalg.solve(counts.T @ counts + lam * np.eye(T), counts.T @ (y - q @ c))
        model.e_ref.copy_(torch.from_numpy(e).to(model.e_ref))
        model.charge.set_offset(*c, store.host_gap() if isinstance(store, ArrayStore) else 0.0)
        return
    if isinstance(store, ArrayStore):
        A, y = store.composition_energy()
        lam = 1e-6 * np.trace(A.T @ A) / T
        e = np.linalg.solve(A.T @ A + lam * np.eye(T), A.T @ y)
        model.e_ref.copy_(torch.from_numpy(e).to(model.e_ref))
        return
    counts, energies = [], []
    at = store._at_all.numpy()
    for i in range(store.n):
        if not store.has_energy_flag[i]:
            continue
        a, b = store._nat_cum[i], store._nat_cum[i + 1]
        counts.append(np.bincount(at[a:b], minlength=T))
        energies.append(store.energy[i])
    if not counts:
        return
    A = np.asarray(counts, dtype=np.float64)
    y = np.asarray(energies)
    lam = 1e-6 * np.trace(A.T @ A) / T
    e = np.linalg.solve(A.T @ A + lam * np.eye(T), A.T @ y)
    model.e_ref.copy_(torch.from_numpy(e).to(model.e_ref))


def resolve_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def checkpoint(model: MIRAPModel, meta: Optional[Dict] = None) -> Dict:
    """``config`` (resolved), ``state_dict`` and ``meta``: the provenance
    (mirap version and commit, torch, date) and ``meta``'s entries (epoch,
    score, errors, ...); with spin also ``spin_range``, the largest moment of
    every element in the training data."""
    return {"config": dataclasses.asdict(model.cfg), "state_dict": model.state_dict(),
            **({} if model.spin is None else {"spin_range": model.spin.range}),
            "meta": {**report.run_meta(), **(meta or {})}}


def _save_whole(obj, path):
    """``torch.save``, written whole, then renamed: a job killed while
    writing leaves the previous file."""
    tmp = f"{path}.tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def save_checkpoint(path, model: MIRAPModel, meta: Optional[Dict] = None):
    _save_whole(checkpoint(model, meta), path)


def write_result(path: str, result: Dict):
    """``result.json``: strict JSON (null for a number that is not finite),
    written whole, then renamed."""
    def plain(x):
        if isinstance(x, dict):
            return {k: plain(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [plain(v) for v in x]
        return None if isinstance(x, float) and not math.isfinite(x) else x
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(plain(result), f, indent=1, ensure_ascii=False, allow_nan=False)
        f.write("\n")
    os.replace(tmp, path)


# energy_loss / force_loss "squared": the decay per step of the running energy MAE and mean force error
# (about the last 100 steps) and their floors (eV/atom, eV/Å)
E_SCALE_DECAY = 0.99
E_SCALE_MIN = 1e-6
F_SCALE_MIN = 1e-5
CHECKPOINT_FILE = "mirap_checkpoint.pt"   # the training state (resume)
FULL_INPUT_FILE = "input_full.toml"       # every key of the run, written at its start
FINAL_FILE = "mirap_final.pt"         # the trained model (final energy references)
LAMMPS_FILE = "mirap.txt"             # the trained model for pair_style mirap/kk (all tiers but X)
MLIAP_FILE = "mirap_mliap.pt"         # MIRAP-X: the trained model for pair_style mliap unified
PREDICT_DIR = "predict"               # predict = true: the final model's {train,valid,test}.npz
LOG_FILE = "train.log"                # every line of the screen output (appended on resume)
RESULT_FILE = "result.json"           # how the run ended, for scripts: written last, absent while it runs


def _tee(log, path: str):
    """``log`` that also appends each line to ``path`` (opened per line: the
    file is complete whenever the run stops). A resumed run's lines follow
    the earlier ones after a blank line."""
    if os.path.exists(path) and os.path.getsize(path) > 0:
        with open(path, "a", encoding="utf-8") as fh:
            fh.write("\n")

    def out(*args, **kwargs):
        log(*args, **kwargs)
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(" ".join(str(a) for a in args) + "\n")
    return out


def save_state(path, model: MIRAPModel, opt: HybridMuon, extra: Dict):
    """The training state of ``resume``: a checkpoint (``load_model`` reads
    it) with the optimiser state."""
    _save_whole({**checkpoint(model), "optimizer": opt.state_dict(), **extra}, path)


def load_model(path, device="cpu", dtype=torch.float32) -> MIRAPModel:
    ck = torch.load(path, map_location=device, weights_only=False)
    model = MIRAPModel(MIRAPConfig.from_dict(ck["config"]), dtype=dtype).to(device)
    model.load_state_dict(ck["state_dict"])
    if model.spin is not None:
        model.spin.range = ck.get("spin_range")
    ensure_triton_runtime(device)
    if model.xnet is not None and torch.device(device).type == "cuda":
        # the fused edge operations (second derivatives kept exact): the plain
        # path's single-row slices each add a full-size zero-filled gradient
        # in the backward
        model.xnet.fused(True)
    return model


def write_lammps_model(final_path: str, out_dir: str) -> Tuple[str, List[str]]:
    """The trained model ready for LAMMPS next to ``final_path``: ``mirap.txt``
    for ``pair_style mirap/kk`` (as ``mirap export``: every element,
    composition experts kept and merged by the pair style), or for MIRAP-X
    ``mirap_mliap.pt`` for ``pair_style mliap unified`` (as ``python -m
    mirap.lammps_mliap`` with its defaults: float32, fused, compiled at the
    first step in LAMMPS, uncompiled if that fails).
    Returns the file name and, for mirap.txt, the reasons its readouts run on
    the generic kernels (outside the envelope of the fast path)."""
    model = load_model(final_path, dtype=torch.float64)
    if model.xnet is not None:
        from .lammps_mliap import MIRAPLammps
        torch.save(MIRAPLammps(model, dtype=torch.float32), os.path.join(out_dir, MLIAP_FILE))
        return MLIAP_FILE, []
    from .envelope import check
    from .export import export_mirap
    export_mirap(model, os.path.join(out_dir, LAMMPS_FILE), None)
    return LAMMPS_FILE, check(model) if model.spin is None else []      # (moments: for MDAPY only)


# ---------------------------------------------------------------------------
# Fine-tuning

def init_checkpoint(path: str, cfg: Optional[MIRAPConfig], what: str = "init_from"):
    """(config, checkpoint) of ``init_from`` (or of the training state of
    ``resume``). The model section of the input may be omitted; if given, it
    must be the checkpoint's architecture, or for ``init_from`` that plus
    ``spin`` (:func:`load_without_spin`), ``charge``
    (:func:`fit_charge_energies`) or both. A resumed run whose input says
    ``zbl_takeover = "auto"`` keeps the windows it found at its start."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    ck_cfg = MIRAPConfig.from_dict(ck["config"])
    if cfg is not None:
        if what == "resume":
            cfg = takeover.resumed(cfg, ck_cfg)
        a, b = (dataclasses.asdict(resolve_config(c)) for c in (cfg, ck_cfg))
        diff = sorted(k for k in a if a[k] != b[k])
        if (diff and what == "init_from" and set(diff) <= {"spin", "charge"}
                and all(getattr(ck_cfg, k) is None for k in diff)):
            return dataclasses.replace(ck_cfg, **{k: a[k] for k in diff}), ck
        if diff:
            raise ValueError(f"{what} {path}: the model section differs from the "
                             f"checkpoint's config in {diff}; omit the model section")
    return ck_cfg, ck


def trained_spin_range(store, state: Optional[Dict], ck: Optional[Dict]) -> Optional[List[float]]:
    """The largest moment of every element that a run's model has seen: that of
    the training data, with the data of the checkpoint it starts from (``ck``)
    or that of the run it resumes (``state``). None: a model with spin whose
    checkpoint does not tell."""
    if state is not None and "spin_range" in state:
        return state["spin_range"]
    new = store.spin_range()
    if ck is None or MIRAPConfig.from_dict(ck["config"]).spin is None:
        return new
    old = ck.get("spin_range")
    return None if old is None else [max(a, b) for a, b in zip(old, new)]


@torch.no_grad()
def load_without_spin(model: MIRAPModel, sd: Dict, batches):
    """The weights ``sd`` of a model without spin into ``model``, the same
    architecture with spin: the weights of the spin features, in the fitting
    net, in the message layers and in the charge part, are zero, so the energy
    (and the charges) are the loaded model's whatever the moments, and the
    features' scaling comes from ``batches``."""
    D, D0 = model.dim, model.dim_geometry
    model.calibrate(batches)
    new = model.state_dict()
    for k, v in sd.items():
        if new[k].shape == v.shape:
            new[k].copy_(v)
            continue
        if k in ("q_mean", "q_inv_std"):
            new[k][:D0] = v
        elif k in ("lin_w", "w_hidden.0", "charge.w.0", "charge.w_total") or k.endswith(".w_h1"):
            # inputs: the descriptor (D), then the message features and the
            # type embedding, as far as the layer has them. lin_w (T, inputs),
            # charge.w_total (2, inputs), the others (..., inputs, H)
            a, b = (new[k], v) if k in ("lin_w", "charge.w_total") else (new[k].mT, v.mT)
            a.zero_()
            a[..., :D0] = b[..., :D0]
            a[..., D:] = b[..., D0:]
        else:
            raise ValueError(f"{k}: {tuple(v.shape)} in the checkpoint, {tuple(new[k].shape)} in the model")


CHARGE_FIT_FRAMES = 4096       # frames that give the first energies of the charges


@torch.no_grad()
def fit_charge_energies(model: MIRAPModel, store, batch_size: int, batch_atoms: int = 0):
    """The mean energies of a positive and of a negative charge
    (:func:`mirap.charge.charge_energies`) in what the energies of the model
    without charge leave of those of the data."""
    part, model.charge = model.charge, None
    try:
        efv, rows = EFV(model), []
        lists = batch_lists(store, batch_size, np.random.default_rng(0), batch_atoms)
        lists = lists[:max(1, int(CHARGE_FIT_FRAMES * len(lists) / max(store.n, 1)))]
        for batch in iterate_lists(store, lists):
            ei, ns = efv.energies(batch), batch["num_structures"]
            e = batch["energy"].double() - torch.zeros(ns, dtype=torch.float64, device=ei.device).index_add(
                0, batch["struct_idx"], ei.double())
            comp = torch.zeros(ns * model.num_types, dtype=torch.float64, device=ei.device).index_add(
                0, batch["struct_idx"] * model.num_types + batch["atom_types"], torch.ones_like(ei).double())
            q = batch["charge"].double()
            has = batch["energy_mask"]
            rows.append(torch.cat([comp.view(ns, -1), q.clamp(min=0.0).unsqueeze(1), (-q).clamp(min=0.0).unsqueeze(1),
                                   e.unsqueeze(1)], 1)[has].cpu().numpy())
    finally:
        model.charge = part
    rows = np.concatenate(rows)
    part.set_offset(*charge_energies(rows[:, :-3], rows[:, -3:-1], rows[:, -1]),
                    store.host_gap() if isinstance(store, ArrayStore) else 0.0)


@torch.no_grad()
def fold_scaling(model: MIRAPModel, mean_old: torch.Tensor, inv_old: torch.Tensor):
    """After a new descriptor scaling (``q_mean``, ``q_inv_std``), change the
    first fitting layer so the model computes the same function as with the
    old one: x_old = x_new · (s_old / s_new) + (m_new − m_old) · s_old.
    Models with message layers are refused: their layers read the scaled
    descriptor too."""
    if model.mp is not None:
        raise ValueError("init_scaling \"recalibrate\" is not supported for models with "
                         "message layers (mp): they read the scaled descriptor as well; "
                         "use \"keep\"")
    D = model.dim
    m1, s1 = model.q_mean.double(), model.q_inv_std.double()
    m0, s0 = mean_old.double(), inv_old.double()
    ratio, shift = s0 / s1, (m1 - m0) * s0
    w, b = model.w_hidden[0], model.b_hidden[0]
    if w.dim() == 2:                                # w (D + E, H), b (H,)
        wq = w[:D].double()
        b.add_((shift @ wq).to(b.dtype))
        w[:D] = (wq * ratio.unsqueeze(-1)).to(w.dtype)
    else:                                           # MoLE experts w (K, D + E, H), b (K, H)
        wq = w[:, :D].double()
        b.add_(torch.einsum("d,tdh->th", shift, wq).to(b.dtype))
        w[:, :D] = (wq * ratio.view(1, -1, 1)).to(w.dtype)
    if model.cfg.readout_linear:                    # lin_w (T, D …): the constant per element
        lw = model.lin_w[:, :D].double()
        model.e_ref.add_((lw @ shift).to(model.e_ref.dtype))
        model.lin_w[:, :D] = (lw * ratio).to(model.lin_w.dtype)


FREEZE_GROUPS = {"fitting": ("type_emb", "w_hidden.", "b_hidden.", "w_out", "lin_w", "mole_"),
                 "embedding": ("type_emb",)}


def freeze_parameters(model: MIRAPModel, patterns: List[str]) -> List[str]:
    """Stop training the parameters matching ``patterns``: name prefixes, or
    the groups ``"fitting"`` (fitting net and element embedding),
    ``"embedding"`` and ``"descriptor"`` (everything else: radial
    functions, their per-neighbour-element modulation, the readout's probes and mixes).
    Returns the frozen names."""
    frozen = []
    fit = FREEZE_GROUPS["fitting"]
    for pat in patterns:
        hit = []
        for n, p in model.named_parameters():
            if n == "e_ref":                       # set in closed form, never trained
                continue
            if pat == "descriptor":
                ok = not n.startswith(fit)
            elif pat in FREEZE_GROUPS:
                ok = n.startswith(FREEZE_GROUPS[pat])
            else:
                ok = n.startswith(pat)
            if ok:
                p.requires_grad_(False)
                hit.append(n)
        if not hit:
            raise ValueError(f"freeze: {pat!r} matches no parameter")
        frozen += [n for n in hit if n not in frozen]
    return frozen


# ---------------------------------------------------------------------------
# Training loop

def _silent(*args, **kwargs):
    pass


def calibration_batches(store, tc: TrainConfig):
    """The batches that fix the descriptor scaling: every training frame (a
    mix: one epoch at its sets' weights), in a random order drawn with
    seed + 1, so that the first batches, which also set the message-layer
    scalings, are a random sample."""
    rng = np.random.default_rng(tc.seed + 1)
    if isinstance(store, ArrayStore):
        return store.iterate(store.batch_lists(tc.batch_atoms, 0 if tc.batch_atoms else tc.batch_size,
                                               rng, weighted=True))
    idx = rng.permutation(store.n)
    lists = [idx[s:s + tc.batch_size].tolist() for s in range(0, store.n, tc.batch_size)]
    return iter_collated(store, lists)


def xyz_arrays(tc: TrainConfig, type_names: Sequence[str], comm, log=print,
               spin: bool = False, charge: bool = False) -> Dict[str, str]:
    """The xyz datasets of ``tc`` as array directories in ``<out_dir>/arrays``:
    ``train``, ``valid`` (``valid_xyz``, or the ``valid_ratio`` split of
    ``train_xyz``) and ``test``.
    Rank 0 writes them; a directory is reused while its source file, the
    split and the elements are unchanged."""
    root = os.path.join(tc.out_dir, "arrays")
    split = ({"valid_ratio": tc.valid_ratio, "valid_strategy": tc.valid_strategy,
              "seed": tc.seed} if tc.valid_ratio > 0 and not tc.valid_xyz else {})
    jobs = {"train": (tc.train_xyz, "train" if split else "all")}
    if tc.valid_xyz:
        jobs["valid"] = (tc.valid_xyz, "all")
    elif split:
        jobs["valid"] = (tc.train_xyz, "valid")
    if tc.test_xyz:
        jobs["test"] = (tc.test_xyz, "all")
    out = {name: os.path.join(root, name) for name in jobs}
    if comm.main:
        frames_of: Dict[str, List] = {}
        for name, (src, part) in jobs.items():
            st = os.stat(src)
            key = {"source": os.path.abspath(src), "size": st.st_size,
                   "mtime_ns": st.st_mtime_ns, "type_names": list(type_names),
                   "energy_key": tc.energy_key, "part": part, **({"spin": True} if spin else {}),
                   **({"charge": True} if charge else {}),
                   **(split if part != "all" else {})}
            meta_path = os.path.join(out[name], "meta.json")
            if os.path.exists(meta_path) and json.load(open(meta_path)).get("xyz") == key:
                log(f"data    {name}: {report.rel(src)} → {report.rel(out[name])} (reused)")
                continue
            if src not in frames_of:
                frames_of[src] = read_xyz(src, energy_key=tc.energy_key)
            frames = frames_of[src]
            if part != "all":
                # the split of mirap.split (export_validation writes the same)
                tr_idx, va_idx, info = xyz_split(frames, tc.valid_ratio, tc.seed,
                                                 tc.valid_strategy)
                if part == "train" and info:
                    ns = info["n_strata"]
                    log(f"data    stratified split (seed {tc.seed}): {ns} stratum"
                        + ("" if ns == 1 else "s")
                        + f", {info['n_tiny_frames']} tiny-cell and {info['n_rare_frames']} "
                        "rare-stratum frames kept in training"
                        + (" (fallback: random)" if info.get("fallback") else ""))
                elif part == "train":
                    log(f"data    random split (seed {tc.seed})")
                frames = [frames[i] for i in (tr_idx if part == "train" else va_idx)]
            write_xyz_frames(frames, out[name], type_names, {"xyz": key})
            log(f"data    {name}: {report.rel(src)} → {report.rel(out[name])} "
                f"({report.n(len(frames))} frames, written)")
    comm.barrier()
    return out


def check_validation(tc: TrainConfig):
    """A run needs validation data: a file, or a share of the training frames."""
    files = bool(tc.valid_xyz or tc.valid_arrays)
    if files == (tc.valid_ratio > 0):
        raise ValueError("validation data: give valid_xyz / valid_arrays, or valid_ratio "
                         "(the share of the training frames held out), not both")
    if not files and not 0.0 < tc.valid_ratio < 1.0:
        raise ValueError(f"valid_ratio must be in (0, 1), got {tc.valid_ratio}")
    if tc.train_sets and not tc.valid_arrays:
        raise ValueError("train_sets need valid_arrays")


def open_valid_arrays(tc: TrainConfig, device, dtype, cfg):
    """The validation store of array data: one path, or a list of paths."""
    if not tc.valid_arrays:
        return None
    if isinstance(tc.valid_arrays, (list, tuple)):
        return ArrayMix(tc.valid_arrays, device, dtype, cfg,
                        max_frames=tc.valid_max_frames, seed=tc.seed)
    return ArrayStore(tc.valid_arrays, device, dtype, cfg,
                      max_frames=tc.valid_max_frames, seed=tc.seed)


ALLOC_CONF_VARS = ("PYTORCH_ALLOC_CONF", "PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_HIP_ALLOC_CONF")


def cuda_allocator_default():
    """PyTorch's GPU allocator with expandable segments, unless the user
    configured it (``PYTORCH_ALLOC_CONF``, or the older
    ``PYTORCH_CUDA_ALLOC_CONF`` / ``PYTORCH_HIP_ALLOC_CONF``; effective before
    the first GPU allocation). The tensors of a step change size from batch to
    batch; with fixed segments the cache fragments until the GPU is full, and
    PyTorch then warns "memory allocation failed with OOM" before it frees its
    cache and retries."""
    if not any(v in os.environ for v in ALLOC_CONF_VARS) and not torch.cuda.is_initialized():
        os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"


def train(cfg: Optional[MIRAPConfig], tc: TrainConfig, log=print) -> MIRAPModel:
    """Train a model. Under ``torchrun`` (``WORLD_SIZE`` > 1) every rank runs
    this function: rank 0 logs and writes the outputs, and every rank ends
    with the same model. With ``tc.init_from``, ``cfg`` may be ``None`` (the
    checkpoint's config is used)."""
    cuda_allocator_default()
    if tc.ddp_batch not in ("global", "per_rank"):
        raise ValueError(f"ddp_batch {tc.ddp_batch!r}")
    if tc.init_scaling not in ("keep", "recalibrate"):
        raise ValueError(f"init_scaling {tc.init_scaling!r}")
    if tc.init_energy_ref not in ("refit", "keep"):
        raise ValueError(f"init_energy_ref {tc.init_energy_ref!r}")
    if tc.compile_backend not in ("inductor", "fx"):
        raise ValueError(f"compile_backend {tc.compile_backend!r}: 'inductor' or 'fx'")
    if tc.accumulate != "auto" and (not isinstance(tc.accumulate, int) or isinstance(tc.accumulate, bool)
                                    or tc.accumulate < 1):
        raise ValueError(f"accumulate {tc.accumulate!r}: \"auto\" or a whole number >= 1")
    if tc.train_sets and (tc.train_arrays or tc.train_xyz):
        raise ValueError("give train_sets or train_arrays / train_xyz, not both")
    array_input = bool(tc.train_arrays or tc.train_sets)
    if not (array_input or tc.train_xyz):
        raise ValueError("no training data: give train_xyz, train_arrays or train_sets")
    tc = dataclasses.replace(tc, batch_atoms=(tc.batch_atoms if tc.batch_atoms is not None
                                              else 30000 if array_input else 0))
    ck, state = None, None
    state_path = os.path.join(tc.out_dir, CHECKPOINT_FILE)
    if tc.resume and os.path.exists(state_path):
        cfg, state = init_checkpoint(state_path, cfg, "resume")
    elif tc.init_from:
        cfg, ck = init_checkpoint(tc.init_from, cfg)
    elif cfg is None:
        raise ValueError("a model config is required unless init_from is given")
    full_cfg = resolve_config(cfg)        # config errors now, before the data are read
    check_validation(tc)
    arch = MIRAPModel(cfg)
    # (a model must run in MD: pair_style mirap/kk stops on one past its hard limits, whatever md_envelope says)
    why = envelope.limits(arch)
    if why:
        raise ValueError("pair_style mirap/kk cannot run this architecture (" + "; ".join(why) + "): "
                         "reduce the widths, probe ranks, couplings or basis size")
    if tc.md_envelope and state is None and ck is None:
        # (an architecture pair_style mirap/kk does not run on its fast path: stop before the data)
        why = envelope.check(arch)
        if why:
            raise ValueError("the architecture is outside the envelope of pair_style mirap/kk ("
                             + "; ".join(why) + "): MD would run on its generic kernels, slower. "
                             "md_envelope = false trains it anyway")
    comm = init_distributed(tc.device)
    # evaluations and energy refits share the batches out over the ranks: a
    # rank's batch is its share of the global training batch, as in training
    # (and of a micro-batch with accumulate: eval_atoms follows accum, the current count)
    auto_accum = tc.accumulate == "auto"
    accum = 1 if auto_accum else tc.accumulate
    rank_atoms = (tc.batch_atoms // comm.world if comm.world > 1 and tc.ddp_batch == "global"
                  else tc.batch_atoms)
    eval_atoms = rank_atoms // accum
    if not comm.main:
        log = _silent
    torch.manual_seed(tc.seed)
    rng = np.random.default_rng(tc.seed)
    device = comm.device if comm.world > 1 else resolve_device(tc.device)
    dtype = {"float32": torch.float32, "float64": torch.float64}[tc.dtype]
    if tc.compile and cfg.charge is not None:
        raise ValueError("a model with charge trains eagerly: compile = false")
    if tc.compile and tc.compile_backend == "inductor" and device.type != "cuda":
        raise ValueError("compile with Inductor needs a CUDA device (its CPU code gives "
                         "wrong forces for the force graph); use compile_backend 'fx' "
                         "or compile false")
    # before the first kernel: where Triton cannot run (no C compiler), the run stays
    # eager (the fx backend needs no Triton) and the note goes to the log below
    triton_notes: List[str] = []
    backend = tc.compile_backend if tc.compile else "eager"
    if not ensure_triton_runtime(device, triton_notes.append) and backend == "inductor":
        backend = "eager"
    torch.set_float32_matmul_precision("high" if tc.tf32 else "highest")
    def write_full_input(full_cfg, tc):
        # every key at the value this run uses (the preset and the defaults
        # filled in), to read later whatever the code version
        # (the preset is expanded into the keys; naming it too would bring back
        # what the input unset)
        inputs.write(os.path.join(tc.out_dir, FULL_INPUT_FILE),
                     {"model": {**dataclasses.asdict(full_cfg), "preset": None},
                      "train": dataclasses.asdict(tc)},
                     header=f"mirap {report.version()} ({report.git_commit()}) · "
                     f"{time.strftime('%Y-%m-%d %H:%M:%S')}\nThe input of this run with every key "
                     "at the value it used: the defaults filled in"
                     + (f", the preset {full_cfg.preset} expanded" if full_cfg.preset else "")
                     + ".", unset=True)
    if comm.main:
        os.makedirs(tc.out_dir, exist_ok=True)
        if os.path.exists(os.path.join(tc.out_dir, RESULT_FILE)):
            os.remove(os.path.join(tc.out_dir, RESULT_FILE))     # of an earlier run
        write_full_input(full_cfg, tc)
        log = _tee(log, os.path.join(tc.out_dir, LOG_FILE))
    for line in report.banner_lines():
        log(line)
    log(report.system_line(device, dtype, tc.seed, comm.world, tc.tf32, backend))
    for line in triton_notes:
        log(line)
    log(f"output  {report.rel(tc.out_dir)}")

    t0 = time.time()
    valid_max = tc.valid_max_frames
    # xyz files on the array path: converted once, then read as arrays
    from_xyz = not array_input
    if from_xyz:
        paths = xyz_arrays(tc, cfg.type_names, comm, log, cfg.spin is not None, cfg.charge is not None)
        tc = dataclasses.replace(tc, train_arrays=paths["train"],
                                 valid_arrays=paths.get("valid"),
                                 test_arrays=paths.get("test"))
    if tc.train_sets:
        sets = [normalize_set(s) for s in tc.train_sets]
        mem, shared = [tc.arrays_in_memory] * len(sets), []
        if comm.world > 1 and tc.arrays_in_memory:
            for k, s in enumerate(sets):          # one node-shared copy per set
                sh = SharedArrays(s["path"], comm, tc.arrays_shm, array_files(s["path"]), log)
                s["path"], mem[k] = sh.path, sh.in_memory
                shared.append(sh)
        store = ArrayMix(sets, device, dtype, cfg, max_frames=tc.train_max_frames,
                         seed=tc.seed, in_memory=mem)
        # the training error and the energy-reference refits use a fixed
        # sample drawn in proportion to the sets' shares of an epoch
        tr_eval = ArrayMix(sets, device, dtype, cfg, max_frames=valid_max or 50_000,
                           seed=tc.seed + 2)
        for sh in shared:
            sh.release()
        for k, (s, p) in enumerate(zip(store.sets, store.parts)):
            labels = [n for n in ("energy", "forces", "stress") if s[n]]
            log(f"data    set {normalize_set(tc.train_sets[k])['path']}: {report.n(p.n)} frames, "
                f"weight {s['weight']:g} ({s['weight'] * p.n:,.0f} frames per epoch)"
                + ("" if len(labels) == 3 else ", labels: " + " ".join(labels)))
        vstore = open_valid_arrays(tc, device, dtype, cfg)
    elif tc.train_arrays:
        path, in_memory, shared = tc.train_arrays, tc.arrays_in_memory, None
        if comm.world > 1 and tc.arrays_in_memory:
            shared = SharedArrays(tc.train_arrays, comm, tc.arrays_shm,
                                  array_files(tc.train_arrays), log)
            path, in_memory = shared.path, shared.in_memory
        tr_frames = va_frames = None
        if tc.valid_ratio > 0 and not from_xyz:
            # the validation frames held out of the array file (the xyz path
            # split the file when it converted it)
            n = json.load(open(os.path.join(tc.train_arrays, "meta.json")))["n_frames"]
            tr_frames, va_frames = array_split(n, tc.valid_ratio, tc.seed)
            log(f"data    random split (seed {tc.seed}) of {tc.train_arrays}: "
                f"{report.n(len(va_frames))} validation frames")
        store = ArrayStore(path, device, dtype, cfg, max_frames=tc.train_max_frames,
                           seed=tc.seed, in_memory=in_memory, frames=tr_frames)
        # the training error on a fixed random sample of the training frames,
        # valid_max_frames of them (50,000 when 0); a smaller set whole
        sample = tc.valid_max_frames or 50_000
        tr_eval = store if store.n <= sample else ArrayStore(
            path, device, dtype, cfg, max_frames=sample, seed=tc.seed + 2, frames=tr_frames)
        vstore = (open_valid_arrays(tc, device, dtype, cfg) if va_frames is None else
                  ArrayStore(path, device, dtype, cfg, max_frames=tc.valid_max_frames,
                             seed=tc.seed, frames=va_frames))
        if shared is not None:
            shared.release()              # every store is open: unlink the copy
    tstore = None
    if tc.test_arrays:
        tstore = ArrayStore(tc.test_arrays, device, dtype, cfg)
    elif tc.test_xyz:
        tstore = build_store(read_xyz(tc.test_xyz, energy_key=tc.energy_key), cfg, device, dtype)
    log(f"data    train {report.n(store.n)} frames ({report.n(store_atom_count(store))} atoms)"
        + (f" · valid {report.n(vstore.n)} frames" if vstore else "")
        + (f" · test {report.n(tstore.n)} frames" if tstore else ""))
    log(f"        arrays loaded in {report.duration(time.time() - t0)}"
        + (" (with the conversion of the xyz files)" if from_xyz else "")
        + (" · training frames held in memory" if tc.arrays_in_memory else ""))
    if takeover.is_auto(cfg.zbl_takeover):
        # the ZBL takeover windows from the pair distances of the training frames
        # the checkpoint keeps them (resume, init_from)
        t1 = time.time()
        hist = takeover.histogram(iterate_lists(store, batch_lists(store, tc.batch_size, None,
                                                                   batch_atoms=tc.batch_atoms)),
                                  list(cfg.type_names))
        cfg = takeover.resolve(cfg, hist)
        full_cfg = resolve_config(cfg)
        if comm.main:
            write_full_input(full_cfg, tc)
        log(f"takeover windows from the training pair distances in {report.duration(time.time() - t1)}: "
            f"{len(cfg.zbl_takeover_pairs or {})} element pairs of {len(hist)} off the default "
            f"{list(takeover.DEFAULT)} (data edges capped at x = {cfg.zbl_takeover_cap:g})")

    model = MIRAPModel(cfg, dtype=dtype).to(device)
    if model.xnet is not None:
        model.xnet.fused(tc.fused and device.type == "cuda", hessian=False)
    if model.spin is not None:
        model.spin.range = trained_spin_range(store, state, ck)
        if model.spin.range is not None:
            log("spin    largest moments of the training data (μB): "
                + " ".join(f"{n} {m:.2f}" for n, m in zip(cfg.type_names, model.spin.range)))
    if state is not None:
        model.load_state_dict(state["state_dict"])
        log(f"resume  {state_path} after epoch {state['epoch']} of {tc.epochs} "
            f"(step {state['step']})")
    elif ck is None:
        fit_energy_reference(model, store)
        model.calibrate(calibration_batches(store, tc))
    else:
        old = MIRAPConfig.from_dict(ck["config"])
        grafted = cfg.spin is not None and old.spin is None
        charged = cfg.charge is not None and old.charge is None
        if grafted:
            load_without_spin(model, ck["state_dict"], calibration_batches(store, tc))
        else:
            missing, extra = model.load_state_dict(ck["state_dict"], strict=not charged)
            if extra or not all(k.startswith("charge.") for k in missing):
                raise ValueError(f"init_from {tc.init_from}: unknown weights {extra}, missing weights {missing}")
        if charged:
            fit_charge_energies(model, tr_eval, tc.batch_size, eval_atoms)
        ck = None
        log(f"init    from {tc.init_from}" + (" (without spin: the spin features start with zero weights)"
                                              if grafted else ""))
        if charged:
            log("init    a checkpoint without charge: equal levels on all atoms, "
                + " / ".join(f"{float(v):+.2f}" for v in model.charge.offset) + " eV")
        if tc.init_scaling == "recalibrate":
            old = (model.q_mean.clone(), model.q_inv_std.clone())
            model.calibrate(calibration_batches(store, tc))
            fold_scaling(model, *old)
            log("init    descriptor scaling recalibrated on the new data (folded into the "
                "first layer: the loaded function is unchanged)")
        if tc.init_energy_ref == "refit":
            # the loaded network on the new data's energy convention: only
            # the per-element references move (e.g. other pseudopotentials)
            before = model.e_ref.detach().clone()
            refit_energy_reference(model, EFV(model), tr_eval, tc.batch_size, eval_atoms,
                                   comm=comm)
            d = (model.e_ref.detach() - before).cpu()
            top = torch.argsort(d.abs(), descending=True)[:8].tolist()
            log("init    element references refit on the new data (eV): "
                + ", ".join(f"{cfg.type_names[i]} {float(d[i]):+.3f}" for i in top))
    frozen = freeze_parameters(model, tc.freeze) if tc.freeze else []
    # every rank built the same model from the same seed and data; the
    # broadcast makes the replicas bitwise identical
    broadcast_tensors(model_state_tensors(model), comm)

    efv = EFV(model, backend)
    # the per-neighbour-element modulation tables stay on AdamW, and so does the small
    # MoLE gate; the (K, H) expert biases are biases, not matrices: AdamW
    named = [(n + ".bias" if model.cfg.mole_experts and n.startswith("b_hidden.")
              else n, p) for n, p in model.named_parameters()]
    opt = HybridMuon(named, tc.lr, tc.weight_decay,
                     adam_names=("gamma_", "beta_", "u_", "type_emb", "mole_", "bias", "xs_",
                                 "lin_w"))
    for line in report.model_lines(model, opt.n_muon, opt.n_adam, len(frozen)):
        log(line)
    shift = EnergyShift(model, comm)
    reduce_grads = GradReducer(model.parameters(), comm)
    natoms = store_natoms(store)
    lists0, atoms0 = rank_steps(batch_lists(store, tc.batch_size, None, tc.batch_atoms,
                                            weighted=True),
                                natoms, comm, tc.ddp_batch)
    steps_per_epoch = len(lists0)
    per_step = sum(atoms0) / max(len(atoms0), 1)
    log(f"train   {tc.epochs} epoch" + ("s" if tc.epochs > 1 else "")
        + f" × {report.n(steps_per_epoch)} steps · "
        + (f"{report.n(tc.batch_atoms)} atoms" if tc.batch_atoms
           else f"{tc.batch_size} frame" + ("s" if tc.batch_size > 1 else ""))
        + f" per step · lr {tc.lr:.1e} → {tc.lr_min:.1e} (warmup "
        f"{report.n(round(tc.warmup_epochs * steps_per_epoch))} steps)"
        + (f" · λ E/F/V {tc.lambda_e:g}/{tc.lambda_f:g}/{tc.lambda_v:g}" if model.spin is None else
           f" · λ E/F/V/M {tc.lambda_e:g}/{tc.lambda_f:g}/{tc.lambda_v:g}/{tc.lambda_m:g}"))
    log("        energy references: least squares on the epoch's residuals after each epoch; "
        "the final model's: an L1 refit on every training frame")
    if comm.world > 1:
        log(f"ddp     {comm.world} ranks ({device.type}), ddp_batch {tc.ddp_batch}: "
            f"{steps_per_epoch} steps per epoch, {per_step:.0f} atoms per step "
            f"({per_step / comm.world:.0f} per rank)")
    if not auto_accum and accum > 1:
        log(f"accum   {accum} micro-batches per step and rank, their gradients summed "
            f"(~{per_step / comm.world / accum:.0f} atoms each)")
    if tc.init_from and state is None and vstore is not None:   # the loaded model on the new data
        va0 = evaluate(EFV(model), vstore, tc.batch_size, eval_atoms, comm)
        log("start   valid " + report.metrics_line(va0))
    total = tc.epochs * steps_per_epoch
    warm = tc.warmup_epochs * steps_per_epoch

    def lr_at(step):
        """Linear warmup from 0.1 lr, then cosine decay to lr_min."""
        if step < warm:
            return tc.lr * (0.1 + 0.9 * step / max(warm, 1))
        x = (step - warm) / max(total - warm, 1)
        return tc.lr_min + 0.5 * (tc.lr - tc.lr_min) * (1.0 + math.cos(math.pi * x))

    log_path = os.path.join(tc.out_dir, "loss.out")
    if comm.main and state is None:
        with open(log_path, "w") as f:
            f.write(loss_out_header(model.spin is not None))
    elif comm.main:                               # the rows up to the state's epoch
        with open(log_path) as f:
            rows = [r for r in f if r.startswith("#") or int(r.split()[0]) <= state["epoch"]]
        with open(log_path, "w") as f:
            f.writelines(rows)
    step = 0
    t_start = time.time()
    last_epoch = tc.epochs
    divergence = 0.0
    first = 1
    nan = {k: float("nan") for k in report.METRICS}
    tr = va = nan                           # the errors of the latest evaluation
    if state is not None:
        opt.load_state_dict(state["optimizer"])
        rng.bit_generator.state = state["rng"]
        torch.set_rng_state(state["torch_rng"])
        step, divergence = state["step"], state["divergence"]
        first = state["epoch"] + 1
        tr, va = state["train"], state["valid"]          # if no epoch is left
        if auto_accum:                                   # where the interrupted run had got to
            accum = state.get("accumulate", accum)
            eval_atoms = rank_atoms // accum
        e_scale, f_scale = state.get("energy_scale"), state.get("force_scale")
        state = None
    else:
        e_scale = f_scale = None
    for key in ("energy_loss", "force_loss"):
        if getattr(tc, key) not in ("mae", "squared"):
            raise ValueError(f"{key} {getattr(tc, key)!r}: \"mae\" or \"squared\"")
    if not 0.0 <= tc.stage2_start < 1.0 or tc.stage2_energy_factor <= 0:
        raise ValueError("stage2_start in [0, 1) and stage2_energy_factor > 0")
    squared = tc.energy_loss == "squared"
    f_squared = tc.force_loss == "squared"
    # energy_loss / force_loss "squared": the running energy MAE per atom (eV) and the running mean
    # per-atom force-error norm (eV/Å), the scales of the squared terms; exponential averages over
    # the steps of each rank's own batches (no communication: the summed gradients keep the replicas
    # identical)
    if e_scale is not None:
        e_scale = torch.tensor(e_scale, dtype=dtype, device=device)
    if f_scale is not None:
        f_scale = torch.tensor(f_scale, dtype=dtype, device=device)
    stage2_step = math.ceil(tc.stage2_start * total) if tc.stage2_start > 0 else None
    if squared or f_squared or stage2_step is not None:
        log("loss    energy " + ("squared, over its running MAE" if squared else "MAE")
            + "; forces " + ("squared, over their running mean error" if f_squared else "MAE")
            + (f"; lambda_e x {tc.stage2_energy_factor:g} from step {report.n(stage2_step)} of "
               f"{report.n(total)}" if stage2_step is not None else ""))

    def weights_at(s):
        """(lambda_e, lambda_f, lambda_v, lambda_m, lambda_host) of step ``s`` (the second stage's energy
        weight)."""
        f = tc.stage2_energy_factor if stage2_step is not None and s >= stage2_step else 1.0
        return (tc.lambda_e * f, tc.lambda_f, tc.lambda_v, tc.lambda_m, tc.lambda_host)
    progress = (report.Progress(sys.stdout.isatty(), log)
                if tc.log_every and comm.main else None)
    if progress is not None and progress.tty:
        log_lines = log

        def log(*args, **kwargs):           # the progress line is wiped first
            progress.clear()
            log_lines(*args, **kwargs)
    table = report.EpochTable(log, spin=model.spin is not None)
    # tests: a simulated out-of-memory in every micro-batch of more than MIRAP_TEST_OOM_ATOMS atoms (on
    # the ranks MIRAP_TEST_OOM_RANKS, comma-separated; all if unset)
    oom_atoms = int(os.environ.get("MIRAP_TEST_OOM_ATOMS") or 0)
    oom_ranks = os.environ.get("MIRAP_TEST_OOM_RANKS")
    oom_here = oom_atoms > 0 and (oom_ranks is None or str(comm.rank) in oom_ranks.split(","))
    note = log if comm.main else (lambda s: print(f"[rank {comm.rank}] {s}", flush=True))
    gpu_bytes = (torch.cuda.get_device_properties(device).total_memory if device.type == "cuda" else 0)
    if auto_accum and gpu_bytes:
        torch.cuda.reset_peak_memory_stats(device)

    def micro_steps(group, counts):
        """The forward and backward passes of a step's micro-batches, their gradients summed into
        ``.grad``; ``counts``: the label counts of the global batch (None: each batch's own). The loss,
        and this rank's sums of the energy error per atom, of the energy labels, of the per-atom
        force-error norm and of the force labels."""
        nonlocal e_scale, f_scale
        loss = torch.zeros((), dtype=dtype, device=device)
        e_sum = torch.zeros((), dtype=dtype, device=device)
        e_n = torch.zeros((), dtype=dtype, device=device)
        f_sum = torch.zeros((), dtype=dtype, device=device)
        f_n = torch.zeros((), dtype=dtype, device=device)
        weights = weights_at(step)
        for batch in group:
            if batch is None:                 # no frames on this rank (micro-batch) in this step
                continue
            if oom_here and int(batch["natoms"].sum()) > oom_atoms:
                raise torch.OutOfMemoryError(f"simulated: a micro-batch of more than {oom_atoms} atoms "
                                             "(MIRAP_TEST_OOM_ATOMS)")
            ei, fo, vi, *mf = efv(batch, create_graph=True)
            shift.add(ei.detach(), batch)
            terms = batch_terms(ei, fo, vi, batch, *mf,
                                levels=None if model.charge is None else model.charge.edges)
            e_sum = e_sum + terms["e_abs"].detach()
            e_n = e_n + terms["n_e"]
            f_sum = f_sum + terms["f_norm"].detach()
            f_n = f_n + terms["n_f"]
            if squared and e_scale is None:       # the first batch: its own MAE
                e_scale = (terms["e_abs"].detach() / terms["n_e"].clamp(min=1.0)).clamp(min=E_SCALE_MIN)
            if f_squared and f_scale is None:
                f_scale = (terms["f_norm"].detach() / terms["n_f"].clamp(min=1.0)).clamp(min=F_SCALE_MIN)
            if counts is not None:
                terms.update(n_e=counts[0], n_f=counts[1], n_v=counts[2], n_m=counts[3], n_h=counts[4])
            part = loss_from_terms(terms, weights, e_scale if squared else None,
                                   f_scale if f_squared else None)
            part.backward()                   # summed into .grad over the micro-batches
            loss = loss + part.detach()
        return loss, e_sum, e_n, f_sum, f_n

    def is_oom(e) -> bool:
        return isinstance(e, torch.OutOfMemoryError) or "out of memory" in str(e)

    log("")
    table.header()
    step0, t_steps = step, time.time()
    first_step = True               # the first step traces and compiles the force graph
    for epoch in range(first, tc.epochs + 1):
        model.train()
        te = time.time()
        loss_sum = torch.zeros((), dtype=torch.float64, device=device)
        lists, step_atoms = rank_steps(batch_lists(store, tc.batch_size, rng, tc.batch_atoms,
                                                   weighted=True),
                                       natoms, comm, tc.ddp_batch)
        win_loss = torch.zeros((), dtype=torch.float64, device=device)
        win_n, win_atoms, win_t = 0, 0, time.time()
        def epoch_groups(start):
            """The micro-batches of this epoch's steps from ``start`` on, ``accum`` per step."""
            return step_groups(iterate_steps(store, micro_lists(lists[start:], natoms, accum)), accum)

        groups = epoch_groups(0)
        for i in range(len(lists)):
            group = next(groups)
            for g in opt.param_groups:
                g["lr"] = lr_at(step)
            counts = None
            if comm.world > 1 or accum > 1:
                # the loss is normalised by the label counts of the global batch
                # (all ranks, all micro-batches)
                counts = sum((label_counts(b, dtype) for b in group if b is not None),
                             torch.zeros(5, dtype=dtype, device=device))
                if comm.world > 1:
                    comm.sum_(counts)
            opt.zero_grad(set_to_none=True)
            snap = shift.snapshot() if auto_accum else None
            done = False
            while True:
                # accumulate "auto": a rank out of memory redoes the step in twice the micro-batches
                # (the others keep their gradients and wait); all ranks agree before the reduce
                oom = False
                if not done:
                    try:
                        loss, e_sum, e_n, f_sum, f_n = micro_steps(group, counts)
                        done = True
                    except RuntimeError as e:
                        if not (auto_accum and is_oom(e)):
                            raise
                        oom = True
                any_oom = oom
                if auto_accum and comm.world > 1:
                    any_oom = float(comm.max_(torch.tensor(float(oom), device=device))) > 0
                if not any_oom:
                    break
                if oom:
                    opt.zero_grad(set_to_none=True)
                    shift.restore(snap)
                    if gpu_bytes:
                        torch.cuda.empty_cache()
                    frames = len(lists[i])
                    if accum >= frames:
                        raise RuntimeError(f"out of GPU memory with one frame per micro-batch (step {step + 1}, "
                                           f"{int(natoms[np.asarray(lists[i], dtype=np.int64)].max())} atoms "
                                           "in the largest frame): a smaller model or a larger GPU")
                    per = int(natoms[np.asarray(lists[i], dtype=np.int64)].sum()) // accum
                    accum *= 2
                    eval_atoms = rank_atoms // accum
                    note(f"accum   step {report.n(step + 1)}: out of GPU memory with micro-batches of "
                         f"~{report.n(per)} atoms; {accum} micro-batches per step from now on (the step redone)")
                    group = next(step_groups(iterate_steps(store, micro_lists([lists[i]], natoms, accum)), accum))
                    if counts is None:            # (one process, one batch until now)
                        counts = sum((label_counts(b, dtype) for b in group if b is not None),
                                     torch.zeros(5, dtype=dtype, device=device))
                    groups.close()
                    groups = epoch_groups(i + 1)
                    if gpu_bytes:
                        torch.cuda.reset_peak_memory_stats(device)
            reduce_grads()                        # the gradient of the global batch
            torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
            opt.step()
            # accumulate "auto": a step close to the GPU's memory -> twice the micro-batches from the
            # next step on (a larger batch would run out)
            if auto_accum and gpu_bytes and accum < len(lists[i]):
                peak = torch.cuda.max_memory_allocated(device)
                if peak > 0.92 * gpu_bytes:
                    accum *= 2
                    eval_atoms = rank_atoms // accum
                    note(f"accum   step {report.n(step + 1)}: peak {100.0 * peak / gpu_bytes:.0f} % of the GPU "
                         f"memory; {accum} micro-batches per step from the next step on")
                    groups.close()
                    groups = epoch_groups(i + 1)
                    torch.cuda.reset_peak_memory_stats(device)
            loss_sum += loss.detach()
            if squared:
                e_scale = torch.where(e_n > 0, E_SCALE_DECAY * e_scale + (1.0 - E_SCALE_DECAY)
                                      * (e_sum / e_n.clamp(min=1.0)), e_scale).clamp(min=E_SCALE_MIN)
            if f_squared:
                f_scale = torch.where(f_n > 0, E_SCALE_DECAY * f_scale + (1.0 - E_SCALE_DECAY)
                                      * (f_sum / f_n.clamp(min=1.0)), f_scale).clamp(min=F_SCALE_MIN)
            step += 1
            if step == stage2_step:
                log(f"loss    stage 2 from step {report.n(step)}: lambda_e {weights_at(step)[0]:g}")
            win_loss += loss.detach()
            win_n += 1
            win_atoms += step_atoms[i]
            if first_step:
                # throughput and ETA from the second step on: the first one
                # includes the tracing and compilation
                first_step = False
                if device.type == "cuda":
                    torch.cuda.synchronize()
                now = time.time()
                if efv.mode != "eager":
                    log(f"  compile  force graph traced and compiled in "
                        f"{report.duration(now - t_steps)} (the first step)")
                step0, t_steps = step, now
                win_loss.zero_()
                win_n, win_atoms, win_t = 0, 0, now
            if tc.log_every and step % tc.log_every == 0 and win_n:
                wl = float(comm.sum_(win_loss))
                if device.type == "cuda":
                    torch.cuda.synchronize()
                now = time.time()
                if progress is not None:
                    # left: the training steps of the whole run at the speed
                    # so far (the evaluations not included)
                    left = (now - t_steps) / max(step - step0, 1) * (total - step)
                    mem = report.memory_gib(device)
                    progress.show(
                        f"epoch {epoch}/{tc.epochs} · step {report.n(i + 1)}/{report.n(len(lists))}"
                        f" ({100.0 * (i + 1) / len(lists):.1f} %) · loss {wl / max(win_n, 1):.4g}"
                        f" · {report.n(win_atoms / max(now - win_t, 1e-9))} atoms/s"
                        + (f" · mem {mem:.1f} GiB" if mem is not None else "")
                        + f" · elapsed {report.hms(now - t_start)} · left {report.hms(left)}")
                win_loss.zero_()
                win_n, win_atoms, win_t = 0, 0, now
        groups.close()
        shift.apply()
        loss_sum = float(comm.sum_(loss_sum))
        # stop when the next epoch would not fit in max_hours (a job killed
        # mid-epoch at its walltime loses the final evaluation)
        now = time.time()
        out_of_time = (tc.max_hours > 0 and epoch < tc.epochs
                       and (now - t_start) + (now - te) > 3600.0 * tc.max_hours)
        if comm.world > 1:                        # all ranks stop together
            out_of_time = float(comm.max_(torch.tensor(float(out_of_time),
                                                       device=device))) > 0
        if out_of_time:
            last_epoch = epoch
        if not epoch % tc.eval_every or epoch == tc.epochs or out_of_time:
            tr = evaluate(efv, tr_eval, tc.batch_size, eval_atoms, comm)
            va = evaluate(efv, vstore, tc.batch_size, eval_atoms, comm) if vstore else nan
            if comm.world > 1:
                # the replicas must agree bitwise (identical summed gradients,
                # deterministic updates); re-synchronise from rank 0 if not
                state = model_state_tensors(model, opt)
                div = max_divergence(state, comm)
                divergence = max(divergence, div)
                if div > 0:
                    log(f"warning: the ranks' model states differ by up to {div:.3e}; "
                        "re-synchronised from rank 0")
                    broadcast_tensors(state, comm)
            dt = time.time() - te
            if device.type == "cuda":
                torch.cuda.synchronize()
            table.row(epoch, lr_at(step - 1), loss_sum / steps_per_epoch,
                      {"train": tr, "valid": va}, dt)
            if comm.main:
                with open(log_path, "a") as f:
                    f.write(loss_out_row(epoch, lr_at(step - 1), loss_sum / steps_per_epoch,
                                         tr, va, dt, model.spin is not None))
        if comm.main and tc.checkpoint_every and (epoch % tc.checkpoint_every == 0
                                                  or epoch == tc.epochs or out_of_time):
            save_state(os.path.join(tc.out_dir, CHECKPOINT_FILE), model, opt,
                       {"epoch": epoch, "step": step,
                        "divergence": divergence, "rng": rng.bit_generator.state,
                        "torch_rng": torch.get_rng_state(), "train": tr, "valid": va,
                        "accumulate": accum,
                        "energy_scale": float(e_scale) if e_scale is not None else None,
                        "force_scale": float(f_scale) if f_scale is not None else None})
        if out_of_time:
            log(f"stop    time limit of {tc.max_hours:g} h reached after epoch {epoch} "
                "(the next epoch would not fit)")
            break
    if progress is not None:
        progress.clear()
    log("")
    wall = time.time() - t_start
    log(f"done    {last_epoch} of {tc.epochs} epochs in {report.duration(wall)}"
        + (f" ({wall * comm.world / 3600:.2f} GPU·h)" if device.type == "cuda" else ""))
    if comm.world > 1:
        log(f"ddp     the {comm.world} replicas "
            + ("were identical at every check" if divergence == 0 else
               f"differed by up to {divergence:.3e} (re-synchronised)"))
    # the final model: the energy references refit (L1, the estimator of the
    # MAE loss) on every training frame (an energy-only pass), then its errors
    before = model.e_ref.detach().clone()
    t0 = time.time()
    counts = refit_energy_reference(model, efv, store, tc.batch_size, eval_atoms, comm=comm)
    t_refit = time.time() - t0
    change = 1000.0 * (model.e_ref.detach() - before).abs().double().cpu()
    big = int(change.argmax())
    med = float(change[counts > 0].median()) if bool((counts > 0).any()) else 0.0
    d = float(change[big])
    res = {"train": evaluate(efv, tr_eval, tc.batch_size, eval_atoms, comm)}
    if vstore:
        res["valid"] = evaluate(efv, vstore, tc.batch_size, eval_atoms, comm)
    if tstore:
        res["test"] = evaluate(efv, tstore, tc.batch_size, eval_atoms, comm)
    if comm.main:
        # the model, its provenance and how far the run got: its errors depend on the
        # data and the evaluation, and are in train.log, loss.out and the predictions
        save_checkpoint(os.path.join(tc.out_dir, FINAL_FILE), model,
                        {"epoch": last_epoch, "epochs": tc.epochs})
    log(f"final   epoch {last_epoch} · energy references refit (L1) on all {report.n(store.n)} "
        f"training frames in {report.duration(t_refit)}")
    log(f"        their change: median {med:.2f} meV, largest {d:.1f} meV "
        f"({model.cfg.type_names[big]}, in {report.n(int(counts[big]))} frames)")
    for k, v in ({k: v for k, v in res.items() if k != "train"} or res).items():
        log(f"        {k:5s} {report.metrics_line(v)}")
    # predict = true: the final model on every frame of each set (the ranks share the batches)
    predicted = []
    if tc.predict:
        pdir = os.path.join(tc.out_dir, PREDICT_DIR)
        for name, st in (("train", store), ("valid", vstore), ("test", tstore)):
            if not st:
                continue
            lists = batch_lists(st, tc.batch_size, batch_atoms=eval_atoms)      # every frame once, in order
            arrays = predict_lists(efv, st, lists, comm, pdir)
            if comm.main:
                err = save_predictions(os.path.join(pdir, f"{name}.npz"), arrays, set=name,
                                       epoch=last_epoch,
                                       model=os.path.abspath(os.path.join(tc.out_dir, FINAL_FILE)))
                predicted.append(f"{PREDICT_DIR}/{name}.npz")
                log(f"predict {prediction_summary(name, err, st.n)}")
    # the model for LAMMPS (a failure here costs the run nothing: the export commands do the same)
    md_files, md_error = [], None
    if comm.main:
        try:
            md, why = write_lammps_model(os.path.join(tc.out_dir, FINAL_FILE), tc.out_dir)
            md_files = [md]
            style = "mliap unified" if md == MLIAP_FILE else "mirap/kk"
            log(f"lammps  {md}: pair_style {style}" + (
                f" (generic readout kernels: {'; '.join(why)})" if why else "")
                if model.spin is None else f"mdapy   {md}: calculator MIRAP (LAMMPS has no magnetic moments)")
        except Exception as e:      # noqa: BLE001 (reported, the training result stands)
            md_error = f"{type(e).__name__}: {e}"
            log(f"lammps  no LAMMPS file written ({md_error}); "
                f"mirap export {FINAL_FILE} {LAMMPS_FILE} writes it")
    files = ([FINAL_FILE] + md_files + [FULL_INPUT_FILE, "loss.out", LOG_FILE] + predicted
             + ([CHECKPOINT_FILE] if tc.checkpoint_every else []))
    log(f"files   {report.rel(tc.out_dir)}/{{" + ", ".join(files + [RESULT_FILE]) + "}")
    if comm.main:
        sets = {k: st for k, st in (("train", store), ("valid", vstore), ("test", tstore)) if st}
        write_result(os.path.join(tc.out_dir, RESULT_FILE), {
            "finished": last_epoch == tc.epochs, "epoch": last_epoch, "epochs": tc.epochs,
            "stopped": None if last_epoch == tc.epochs else "max_hours",
            "files": files, "lammps_error": md_error,
            "frames": {k: int(st.n) for k, st in sets.items()},
            "atoms": {k: int(store_atom_count(st)) for k, st in sets.items()},
            "errors": res, "units": {"E": "meV/atom", "F": "meV/Å", "S": "GPa",
                                     **({"M": "meV/μB"} if any("M_mae" in e for e in res.values()) else {})},
            "energy_references": dict(zip(model.cfg.type_names, model.e_ref.detach().double().cpu().tolist())),
            "seed": tc.seed, **report.run_meta()})
    comm.close()
    return model


def main(argv: List[str] = None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1:
        print("usage: mirap train input.toml\n"
              "       torchrun --standalone --nproc_per_node=K -m mirap.train input.toml")
        return 2
    cuda_allocator_default()
    d = inputs.read(argv[0])
    # with init_from the model section may be left out (the checkpoint's)
    cfg = MIRAPConfig.from_dict(d["model"]) if d.get("model") else None
    tc = TrainConfig.from_dict(d["train"])
    try:
        train(cfg, tc)
    except BaseException:
        # the traceback goes to the run's log as well (rank 0, once it exists)
        path = os.path.join(tc.out_dir, LOG_FILE)
        if int(os.environ.get("RANK", "0")) == 0 and os.path.exists(path):
            import traceback
            with open(path, "a", encoding="utf-8") as fh:
                fh.write(traceback.format_exc())
        raise
    return 0


if __name__ == "__main__":
    sys.exit(main())
