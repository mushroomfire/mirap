# Copyright 2025 Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""MIRAP in LAMMPS through ML-IAP (``pair_style mliap unified``): the PyTorch
model itself, for the models that ``pair_style mirap/kk`` does not run
(MIRAP-X) and as a reference for the others.

LAMMPS (with the ML-IAP and PYTHON packages; KOKKOS for GPUs and for models
with message layers) passes the pairs of its owned atoms: the vectors
r_ij = x_j - x_i, the owned atom i and the neighbour j, an owned atom or a
ghost copy. :func:`pair_energy_gradients` returns the energies of the owned
atoms and dE/dr_ij, which LAMMPS turns into forces (F_i += dE/dr_ij,
F_j -= dE/dr_ij) and the virial. Models with message layers read the
features of the ghosts from their owners after every layer that a later one
reads (ML-IAP's forward exchange; its reverse exchange in the backward).

Write the LAMMPS model file:

    mirap lammps_mliap mirap_final.pt mirap_mliap.pt [--dtype float32|float64]
                                 [--composition Cr Co Ni] [--no-compile] [--no-fused] [--recompute]

and use it:

    pair_style mliap unified mirap_mliap.pt 0
    pair_coeff * * Cr Co Ni

A model with composition experts (MoLE) is merged for one composition: the
``--composition`` given, else that of the simulated atoms at the first step
(summed over the MPI ranks with mpi4py; without it, several ranks need
``--composition``). ``--composition dynamic``: merged again whenever the
composition changes (checked every step). MIRAP-X runs its edge operations fused
(:meth:`mirap.xnet.XNet.fused`; ``--no-fused``: the training path);
``--recompute`` computes its messages again in the force backward instead of
keeping their per-edge tensors (:meth:`mirap.xnet.XNet.recompute`: less
memory, more time). The MIRAP-X layers run through ``torch.compile``
(dynamic shapes), compiled at the first step of the run in LAMMPS, where
Inductor needs a C compiler; if compiling fails, the model runs uncompiled
(one line says why). ``--no-compile``: uncompiled from the start.
"""

import sys
from typing import Callable, Optional, Tuple

import torch

from .common.precision import full_fp32
from .common.runtime import ensure_triton_runtime
from .model import MIRAPModel

try:
    from lammps.mliap.mliap_unified_abc import MLIAPUnified
except ImportError:                                   # (without LAMMPS: the tests)
    class MLIAPUnified:
        def __init__(self, *args, **kwargs):
            pass


class _Exchange(torch.autograd.Function):
    """``x`` (N, F) with the ghost rows replaced by their owners' rows; the
    backward adds the ghosts' gradients to their owners (the ghost rows of
    ``x`` were discarded: their gradient is zero)."""

    @staticmethod
    def forward(ctx, x, data, nlocal: int):
        x = x.contiguous()
        out = torch.empty_like(x)
        data.forward_exchange(x, out, x.shape[1])
        ctx.data, ctx.nlocal = data, nlocal
        return out

    @staticmethod
    def backward(ctx, g):
        g = g.contiguous()
        out = torch.empty_like(g)
        ctx.data.reverse_exchange(g, out, g.shape[1])
        out[ctx.nlocal:] = 0
        return out, None, None


def exchange_fn(data, nlocal: int) -> Callable:
    return lambda x: _Exchange.apply(x, data, nlocal)


def _ranks_from_env() -> int:
    """The number of MPI ranks the launcher announces (1 if none)."""
    import os
    for k in ("OMPI_COMM_WORLD_SIZE", "PMI_SIZE", "MV2_COMM_WORLD_SIZE"):
        if os.environ.get(k, "").isdigit():
            return int(os.environ[k])
    return 1


def pair_energy_gradients(model: MIRAPModel, types, rij, pi, pj, nlocal: int,
                          exchange: Optional[Callable] = None) -> Tuple[torch.Tensor, torch.Tensor]:
    """(E_i of the owned atoms (nlocal,), dE/dr_ij (P, 3)) of a domain:
    ``types`` (N,) of the owned atoms and then the ghosts, the pairs (``rij``
    (P, 3), ``pi`` owned, ``pj`` any) of the owned atoms within the largest
    cutoff. The ZBL term included. ``exchange``: see
    :meth:`mirap.model.MIRAPModel.forward` (models with message layers)."""
    rij = rij.detach().requires_grad_(True)
    r = torch.linalg.vector_norm(rij.detach(), dim=1)
    ir = torch.nonzero(r < model._rc("rad", types, pi, pj)).squeeze(1)
    ia = torch.nonzero(r < model._rc("ang", types, pi, pj)).squeeze(1)
    rr, ra = rij.index_select(0, ir), rij.index_select(0, ia)
    pir, pjr, pia, pja = pi[ir], pj[ir], pi[ia], pj[ia]
    x_pairs = model.x_pair_index(ra.detach()) if model.x_subset else None
    ei = model(rr, ra, pir, pjr, pia, pja, types, x_pairs=x_pairs, exchange=exchange)[:nlocal]
    (g,) = torch.autograd.grad(ei.sum(), [rij])
    ei = ei.detach()
    if model.has_zbl:
        e_zbl, g_zbl = model.zbl_pair(types, pia, pja, ra.detach())
        ei = ei.index_add(0, pia, e_zbl.to(ei.dtype))
        g = g.index_add(0, ia, g_zbl.to(g.dtype))
    return ei, g


class MIRAPLammps(MLIAPUnified):
    """The ML-IAP unified model of a MIRAP model (see the module docstring)."""

    def __init__(self, model: MIRAPModel, dtype=torch.float32, composition=None, compile=True,
                 fused=True, recompute=False):
        super().__init__()
        if model.spin is not None:
            raise NotImplementedError("mirap ML-IAP: no magnetic moments yet (a model with spin)")
        if model.charge is not None:
            raise NotImplementedError("mirap ML-IAP: no charge states (a model with charge)")
        self.base = model.double().cpu().eval()
        self.dtype = dtype
        self.composition = composition
        self._merged_for = None                       # the counts of the current merge
        self.compile = compile
        self.fused = fused
        self.recompute = recompute
        self.element_types = list(model.cfg.type_names)
        rc = max([model.rc_radial, model.rc_angular] + [layer.rc for layer in model.mp_stack]
                 + ([model.xnet.rc] if model.xnet is not None else []))
        self.rcutfac = 0.5 * rc                       # ML-IAP's pair cutoff is 2 rcutfac
        self.ndescriptors = 1
        self.nparams = 1
        self.model = None

    def _counts(self, types_local) -> torch.Tensor:
        """(T,) element counts of the owned atoms of all ranks (mpi4py sums
        them; without it a run on several ranks needs ``--composition``)."""
        c = torch.bincount(types_local.cpu(), minlength=len(self.element_types)).double()
        try:
            from mpi4py import MPI
        except ImportError:
            MPI = None
        if MPI is not None and MPI.COMM_WORLD.Get_size() > 1:
            c = torch.as_tensor(MPI.COMM_WORLD.allreduce(c.numpy()))
        elif MPI is None and _ranks_from_env() > 1:
            raise RuntimeError("mirap ML-IAP: a model with composition experts on several MPI ranks needs "
                               "mpi4py (the composition of all ranks) or --composition")
        return c

    def _setup(self, types_local, device):
        if not ensure_triton_runtime(device, lambda line: print(f"mirap ML-IAP: {line}", flush=True)):
            self.compile = False
        m = self.base
        if m.uses_composition:
            from .mole import merge
            comp = self.composition
            if comp is None or comp == "dynamic":
                comp = self._merged_for = self._counts(types_local)
            m = merge(m, comp)
        model = MIRAPModel(m.cfg, dtype=self.dtype).to(device)
        model.load_state_dict(m.state_dict())
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        if model.xnet is not None:
            model.xnet.fused(self.fused).recompute(self.recompute)
        if self.compile and model.xnet is not None:
            # each layer on its own (the exchanges between them stay outside the graphs); one
            # compile thread: the worker pool does not run inside LAMMPS' interpreter
            import torch._inductor.config as inductor_config
            inductor_config.compile_threads = 1
            for layer in model.xnet.layers:
                # inplace_buffers off: see mirap.common.compiled_autograd.inductor_options
                layer.forward = torch.compile(layer.forward, dynamic=True, options={"inplace_buffers": False})
            self._compiled = False                    # (until its first step succeeds)
        self.model = model

    @full_fp32()
    def compute_forces(self, data):
        nlocal, npairs = int(data.nlocal), int(data.npairs)
        if nlocal == 0 or npairs == 0:
            return
        types = torch.as_tensor(data.elems).to(torch.int64)
        device = types.device
        if self.model is None:
            self._setup(types[:nlocal], device)
        elif self.composition == "dynamic" and self.base.uses_composition:
            # merged again when the composition of the simulated atoms changed
            if not torch.equal(self._counts(types[:nlocal]), self._merged_for):
                self._setup(types[:nlocal], device)
        m = self.model
        rij = torch.as_tensor(data.rij).to(device=device, dtype=self.dtype)
        pi = torch.as_tensor(data.pair_i).to(device=device, dtype=torch.int64)
        pj = torch.as_tensor(data.pair_j).to(device=device, dtype=torch.int64)
        ex = exchange_fn(data, nlocal) if (m.mp is not None or m.xnet is not None) else None
        if self.compile and m.xnet is not None and not getattr(self, "_compiled", False):
            # the first step compiles the layers: on failure (no C compiler, Inductor inside
            # LAMMPS' interpreter) the run continues uncompiled
            try:
                ei, g = pair_energy_gradients(m, types, rij, pi, pj, nlocal, ex)
                self._compiled = True
            except Exception as e:        # noqa: BLE001 (reported, the uncompiled model runs)
                print(f"mirap ML-IAP: torch.compile failed ({type(e).__name__}: {str(e).splitlines()[0][:200]}); "
                      "running uncompiled", flush=True)
                self.compile = False
                for layer in m.xnet.layers:
                    layer.__dict__.pop("forward", None)
                ei, g = pair_energy_gradients(m, types, rij, pi, pj, nlocal, ex)
        else:
            ei, g = pair_energy_gradients(m, types, rij, pi, pj, nlocal, ex)
        eatoms = torch.as_tensor(data.eatoms)
        eatoms.copy_(ei.to(eatoms.dtype).to(eatoms.device))
        data.energy = float(ei.sum())
        if hasattr(data, "update_pair_forces_gpu"):
            data.update_pair_forces_gpu(g.double())
        else:
            data.update_pair_forces(g.double().cpu().numpy())

    def compute_descriptors(self, data):
        pass

    def compute_gradients(self, data):
        pass


def main(argv=None):
    from .train import load_model

    argv = list(sys.argv[1:] if argv is None else argv)
    comp = None
    if "--composition" in argv:
        k = argv.index("--composition")
        e = next((j for j in range(k + 1, len(argv)) if argv[j].startswith("--")), len(argv))
        comp, argv = argv[k + 1:e], argv[:k] + argv[e:]
        comp = "dynamic" if comp == ["dynamic"] else comp
    flags = ("--no-compile", "--no-fused", "--recompute")
    compile_, fused, recompute = "--no-compile" not in argv, "--no-fused" not in argv, "--recompute" in argv
    argv = [a for a in argv if a not in flags]
    dtype = torch.float32
    if "--dtype" in argv:
        k = argv.index("--dtype")
        dtype = {"float32": torch.float32, "float64": torch.float64}[argv[k + 1]]
        argv = argv[:k] + argv[k + 2:]
    if len(argv) != 2:
        raise SystemExit("usage: mirap lammps_mliap MODEL.pt OUT.pt [--dtype float32|float64] "
                         "[--composition El ...] [--no-compile] [--no-fused] [--recompute]")
    obj = MIRAPLammps(load_model(argv[0], dtype=torch.float64), dtype=dtype, composition=comp, compile=compile_,
                      fused=fused, recompute=recompute)
    torch.save(obj, argv[1])
    print(f"{argv[1]}: ML-IAP unified model, elements {' '.join(obj.element_types)}, "
          f"pair cutoff {2 * obj.rcutfac} A")


if __name__ == "__main__":
    # through the package module: run as __main__, the saved object's class would be
    # __main__.MIRAPLammps, which LAMMPS cannot load
    from mirap.lammps_mliap import main as _main
    _main()
