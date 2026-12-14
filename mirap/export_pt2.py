# Copyright 2025 Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""A MIRAP model as an AOTInductor package (``.pt2``) for C++ (LAMMPS
``pair_style mirap/torch``): the PyTorch model, compiled ahead of time, with
no Python at run time. Any MIRAP model can be exported; it is the route of
MIRAP-X, which ``pair_style mirap/kk`` does not run.

The exported program computes, for the atoms of one domain (the owned atoms
of an MPI rank followed by their ghost copies),

    (r_ij (P, 3), i (P,), j (P,), types (N,), own (N,), rad (Pr,), ang (Pa,)[, x (Px,)])
        -> (E_i (N,), dE/dr_ij (P, 3))

- the pairs are those of the owned atoms i within the largest cutoff of the
  model, j an owned atom or a ghost; ``own`` is 1 for the owned atoms and 0
  for the ghosts (the energy is the sum of the owned atoms' E_i; the ghost
  rows of E_i are not used);
- ``rad`` and ``ang`` select the pairs of the radial and the angular list
  (within their cutoffs), ``x`` the angular pairs within the MIRAP-X cutoff
  (MIRAP-X with a shorter cutoff only);
- models with message layers (MIRAP-X, MP) read the features of the ghosts
  from their owners through the operator ``mirap::ghost_exchange`` (its
  backward ``mirap::ghost_reverse`` adds the ghosts' gradients to their
  owners): the host program registers both (LAMMPS: the forward and reverse
  communication of ``pair_style mirap/torch``; Python: :func:`domain`);
- the ZBL term is included; a model with composition experts (MoLE) is
  merged for one composition at export;
- LAMMPS adds F_i += dE/dr_ij and F_j -= dE/dr_ij and the virial
  -sum r_ij (x) dE/dr_ij.

The energy and its derivative are traced together (``make_fx`` through
``torch.autograd.grad``, the force graph of the trainer), exported with
dynamic numbers of atoms and pairs (``torch.export``) and compiled with
AOTInductor. MIRAP-X runs its edge operations fused on a GPU (Triton kernels
compiled into the package, :meth:`mirap.xnet.XNet.fused`); ``--recompute``
computes its messages again in the backward instead of keeping their
per-edge tensors (:meth:`mirap.xnet.XNet.recompute`: less memory, more
time). The package's metadata holds the elements, the cutoffs, the input
layout and the width of the exchanged rows.

    mirap export_pt2 MODEL.pt OUT.pt2 [--composition El ...] [--device cuda|cpu]
                               [--dtype float32|float64] [--no-fused] [--recompute]
"""

import contextlib
import json
import sys
from typing import Callable, Optional, Sequence

import torch

from .model import MIRAPModel

FORMAT = "mirap-pt2 2"

# ---------------------------------------------------------------------------
# the ghost exchange: implemented by the host program (LAMMPS: kokkos/torch),
# here by the domain object of :func:`domain` (Python, tests)

_DOMAINS = []


@contextlib.contextmanager
def domain(d):
    """Run packages and pair functions with ``d.forward(x)`` (the ghost rows
    of ``x`` (N, F) replaced by their owners' rows) and ``d.reverse(g)`` (the
    ghosts' rows added to their owners', the ghost rows zero) as the
    exchange operators."""
    _DOMAINS.append(d)
    try:
        yield d
    finally:
        _DOMAINS.pop()


@torch.library.custom_op("mirap::ghost_exchange", mutates_args=())
def ghost_exchange(x: torch.Tensor) -> torch.Tensor:
    return _DOMAINS[-1].forward(x)


@torch.library.custom_op("mirap::ghost_reverse", mutates_args=())
def ghost_reverse(g: torch.Tensor) -> torch.Tensor:
    return _DOMAINS[-1].reverse(g)


@ghost_exchange.register_fake
def _(x):
    return torch.empty_like(x)


@ghost_reverse.register_fake
def _(g):
    return torch.empty_like(g)


ghost_exchange.register_autograd(lambda ctx, g: ghost_reverse(g))


def pair_function(model: MIRAPModel) -> Callable:
    """The traced function: ``(rij, pi, pj, types, own, rad, ang[, x])`` ->
    (E_i, dE/dr_ij) (see the module docstring)."""
    if model.spin is not None:
        raise NotImplementedError("mirap export_pt2: no magnetic moments yet (a model with spin)")
    xsub = model.x_subset
    exchange = ghost_exchange if (model.mp is not None or model.xnet is not None) else None

    def fn(rij, pi, pj, types, own, rad, ang, *x):
        rij = rij.detach().requires_grad_(True)
        rr, ra = rij.index_select(0, rad), rij.index_select(0, ang)
        pir, pjr = pi.index_select(0, rad), pj.index_select(0, rad)
        pia, pja = pi.index_select(0, ang), pj.index_select(0, ang)
        ei = model(rr, ra, pir, pjr, pia, pja, types, x_pairs=x[0] if xsub else None, exchange=exchange)
        (g,) = torch.autograd.grad((ei * own).sum(), [rij])
        ei = ei.detach()
        if model.has_zbl:
            e_zbl, g_zbl = model.zbl_pair(types, pia, pja, ra.detach())
            ei = ei.index_add(0, pia, e_zbl.to(ei.dtype))
            g = g.index_add(0, ang, g_zbl.to(g.dtype))
        return ei, g
    return fn


def _primes(avoid: set, k: int):
    out, n = [], 53
    while len(out) < k:
        if all(n % d for d in range(2, int(n ** 0.5) + 1)) and n not in avoid:
            out.append(n)
        n += 2
    return out


def sample_inputs(model: MIRAPModel, device, dtype):
    """Tracing inputs with prime, distinct atom and pair counts (no count may
    be specialised as a model dimension), consistent index lists."""
    dims = {int(s) for p in model.parameters() for s in p.shape}
    px, n, pa, pr, p = _primes(dims, 5)                # px < n < pa < pr < p
    g = torch.Generator().manual_seed(0)
    v = torch.randn(p, 3, generator=g, dtype=torch.float64)
    v = v / v.norm(dim=1, keepdim=True) * (1.0 + torch.rand(p, 1, generator=g, dtype=torch.float64)
                                           * (0.9 * min(model.rc_radial, model.rc_angular) - 1.0))
    types = torch.arange(n) % model.num_types
    own = (torch.arange(n) < n // 2).to(torch.float64)
    pi = torch.randint(0, n // 2, (p,), generator=g)
    pj = torch.randint(0, n, (p,), generator=g)
    rad = torch.randperm(p, generator=g)[:pr].sort().values
    ang = torch.randperm(p, generator=g)[:pa].sort().values
    args = [v.to(dtype), pi, pj, types, own.to(dtype), rad, ang]
    if model.x_subset:
        args.append(torch.randperm(pa, generator=g)[:px].sort().values)
    return [a.to(device) for a in args]


def dynamic_shapes(model: MIRAPModel):
    from torch.export import Dim
    n, p = Dim("n_atoms", min=2), Dim("n_pairs", min=2)
    pr, pa = Dim("n_radial", min=1), Dim("n_angular", min=1)
    shapes = [{0: p}, {0: p}, {0: p}, {0: n}, {0: n}, {0: pr}, {0: pa}]
    if model.x_subset:
        shapes.append({0: Dim("n_x", min=1)})
    return tuple(shapes)


def metadata(model: MIRAPModel, dtype, exchange_width: int = 0) -> dict:
    cfg = model.cfg
    return {"format": FORMAT,
            "elements": " ".join(cfg.type_names),
            "cutoff_radial": repr(model.rc_radial), "cutoff_angular": repr(model.rc_angular),
            "cutoff_radial_per_type": json.dumps(cfg.cutoff_radial_per_type),
            "cutoff_angular_per_type": json.dumps(cfg.cutoff_angular_per_type),
            "cutoff_x": repr(model.xnet.rc if model.x_subset else 0.0),
            "dtype": str(dtype).replace("torch.", ""),
            "inputs": "rij pi pj types own rad ang" + (" x" if model.x_subset else ""),
            "exchange_width": str(exchange_width)}


def prepare(model: MIRAPModel, composition: Optional[Sequence[str]], dtype, device,
            fused: bool = True, recompute: bool = False) -> MIRAPModel:
    """The model as it is exported: experts merged, ``dtype``, on ``device``,
    no parameter gradients, MIRAP-X with fused edge operations (and its
    messages recomputed in the backward)."""
    m = model.double().cpu().eval()
    if m.uses_composition:
        if not composition:
            raise ValueError("a model with composition experts needs --composition")
        from .mole import merge
        m = merge(m, list(composition))
    out = MIRAPModel(m.cfg, dtype=dtype).to(device)
    out.load_state_dict(m.state_dict())
    out.eval()
    for p in out.parameters():
        p.requires_grad_(False)
    if out.xnet is not None:
        out.xnet.fused(fused).recompute(recompute)
    return out


@contextlib.contextmanager
def _dense_rotations():
    """MIRAP-X's edge rotations as dense batched products (CPU packages: the
    Triton kernels of mirap/rotop.py are CUDA only)."""
    from . import rotop, xnet
    saved = xnet.rotate
    xnet.rotate = rotop._rotate_ref
    try:
        yield
    finally:
        xnet.rotate = saved


@contextlib.contextmanager
def _no_opt_einsum():
    """einsum without opt_einsum: its contraction path reads the sizes and
    would fix the number of atoms in the traced graph."""
    saved = torch.backends.opt_einsum.enabled
    torch.backends.opt_einsum.enabled = False
    try:
        yield
    finally:
        torch.backends.opt_einsum.enabled = saved


def trace(m: MIRAPModel, dtype, dense: bool = False):
    """The pair function of a prepared model traced with symbolic sizes on
    the CPU (make_fx with real inputs is fragile on CUDA; the graph is moved
    after), and its sample inputs. ``dense``: the edge rotations as dense
    products (CPU packages)."""
    from torch.fx.experimental.proxy_tensor import make_fx

    from .xfused import compiled_ops

    args = sample_inputs(m, "cpu", dtype)
    # (the fused edge operations as triton_ops: AOTInductor compiles their kernels into the package)
    with (_dense_rotations() if dense else contextlib.nullcontext()), _no_opt_einsum(), compiled_ops():
        gm = make_fx(pair_function(m), tracing_mode="symbolic", _allow_non_fake_inputs=True)(*args)
    return gm, args


def program(m: MIRAPModel, gm, args):
    """The exported program of a traced pair function (dynamic numbers of
    atoms and pairs)."""
    return torch.export.export(gm, tuple(args), dynamic_shapes=dynamic_shapes(m), strict=False,
                               prefer_deferred_runtime_asserts_over_guards=True)


def export(model: MIRAPModel, path: str, composition=None, device="cuda", dtype=torch.float32,
           fused: bool = True, recompute: bool = False, inductor_configs: Optional[dict] = None) -> str:
    """Trace, export and compile ``model`` into the package ``path`` (the
    fused edge operations on a GPU only)."""
    m = prepare(model, composition, dtype, "cpu", fused and str(device) != "cpu", recompute)
    gm, args = trace(m, dtype, dense=str(device) == "cpu")
    ep = program(m, gm, args)
    if str(device) != "cpu":
        from torch.export.passes import move_to_device_pass
        ep = move_to_device_pass(ep, torch.device(device))
    # the widest per-atom rows the exchange passes (LAMMPS sizes its buffers by it)
    ops = (torch.ops.mirap.ghost_exchange.default, torch.ops.mirap.ghost_reverse.default)
    width = max([int(n.meta["val"].shape[1]) for n in gm.graph.nodes if n.target in ops] + [0])
    configs = {"aot_inductor.metadata": metadata(m, dtype, width)}
    if m.xnet is not None:              # see mirap.common.compiled_autograd.inductor_options
        configs["inplace_buffers"] = False
    if str(device) == "cpu":
        # Inductor's vectorised C++ for this graph does not compile (torch 2.11, clang, float64)
        configs["cpp.simdlen"] = 1
    configs.update(inductor_configs or {})
    return torch._inductor.aoti_compile_and_package(ep, package_path=path, inductor_configs=configs)


def main(argv=None):
    from .train import load_model

    argv = list(sys.argv[1:] if argv is None else argv)
    comp = None
    if "--composition" in argv:
        k = argv.index("--composition")
        e = next((j for j in range(k + 1, len(argv)) if argv[j].startswith("--")), len(argv))
        comp, argv = argv[k + 1:e], argv[:k] + argv[e:]
    opts = {"--device": "cuda", "--dtype": "float32"}
    for key in list(opts):
        if key in argv:
            k = argv.index(key)
            opts[key] = argv[k + 1]
            argv = argv[:k] + argv[k + 2:]
    fused, recompute = "--no-fused" not in argv, "--recompute" in argv
    argv = [a for a in argv if a not in ("--no-fused", "--recompute")]
    if len(argv) != 2:
        raise SystemExit("usage: mirap export_pt2 MODEL.pt OUT.pt2 [--composition El ...] "
                         "[--device cuda|cpu] [--dtype float32|float64] [--no-fused] [--recompute]")
    dtype = {"float32": torch.float32, "float64": torch.float64}[opts["--dtype"]]
    out = export(load_model(argv[0], dtype=torch.float64), argv[1], comp, opts["--device"], dtype, fused,
                 recompute)
    print(f"{out}: AOTInductor package for {opts['--device']}, {opts['--dtype']}")


if __name__ == "__main__":
    from mirap.export_pt2 import main as _main     # the package module, as in lammps_mliap
    _main()
