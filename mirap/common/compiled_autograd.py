# Copyright 2025 Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""torch.compile helpers of the compiled autograd-force path, used by
the MIRAP trainer (``mirap.train.EFV``).

The autograd force path computes forces as F = -dE/drij by a nested
``autograd.grad(create_graph=True)``, which torch.compile cannot lower
directly. The recipe:

  1. write (energy, forces) as a PURE function of (params+buffers, batch
     geometry) — parameters enter as function inputs, so a normal
     ``loss.backward()`` still fills ``model.parameters().grad``;
  2. ``make_fx`` trace it symbolically: the inner first-order gradient is
     materialized as ordinary FX ops (no runtime double-backward left);
  3. ``strip_detach``: make_fx wraps saved activations in aten.detach chains
     that would silently CUT the second-order path from the force loss back
     to the parameters (param grads come out wrong, rel err ~1) — the traced
     leaves are already detached, so every detach node is safe to drop;
  4. ``torch.compile`` the resulting graph with dynamic shapes
     (``inductor_options``), so ONE graph serves every batch size.
"""

import os
import torch


_PATCHED = False


def apply_compile_patches():
    """Process-global adjustments for a robust dynamic-shape compile.

    Idempotent. The key one is disabling opt_einsum: it flattens contraction
    operands and bakes the pair/atom count into a constant, forcing a
    recompile for EVERY distinct batch shape. The einsums here contract tiny
    angular dims, so the naive path costs nothing at runtime.
    """
    global _PATCHED
    if _PATCHED:
        return
    os.environ.setdefault("TORCHINDUCTOR_FX_GRAPH_CACHE", "1")
    # The submodule is not auto-imported on every torch version (e.g.
    # 2.7.x under ROCm) — import it before assigning.
    import torch.backends.opt_einsum
    torch.backends.opt_einsum.enabled = False
    try:
        torch._dynamo.config.recompile_limit = 64
        torch._dynamo.config.accumulated_recompile_limit = 256
    except Exception:
        pass
    _patch_cantsplit()
    from ..hip_atomics import install as _hip_fast_atomics
    _hip_fast_atomics()                 # ROCm only: hardware float atomics
    _PATCHED = True


def _patch_cantsplit():
    """The Inductor tiler does ``raise CantSplit`` with no args while
    CantSplit.__init__ requires them — a TypeError escapes instead of the
    catchable control-flow exception. Give it an arg-free constructor."""
    try:
        from torch._inductor.codegen.simd import CantSplit
    except Exception:
        try:
            from torch._inductor.exc import CantSplit
        except Exception:
            return
    if getattr(CantSplit, "_mirap_patched", False):
        return

    def __init__(self, expr=None, remaining=None):
        Exception.__init__(self)
        self.expr, self.remaining = expr, remaining

    CantSplit.__init__ = __init__
    CantSplit._mirap_patched = True


def strip_detach(gm):
    """Remove every aten.detach node from a make_fx graph (see module doc)."""
    det = torch.ops.aten.detach.default
    for n in list(gm.graph.nodes):
        if n.op == "call_function" and n.target == det:
            n.replace_all_uses_with(n.args[0])
            gm.graph.erase_node(n)
    gm.graph.lint()
    gm.recompile()
    return gm


def inductor_options(xnet: bool = False):
    """Conservative Inductor options: the default fusion/autotune pipeline is
    very slow on the large materialised second-order graph.

    ``xnet``: the graph contains MIRAP-X. In-place buffer reuse is switched
    off, because with it MIRAP-X inference graphs (no grad) can give wrong
    float32 energies and forces for larger frames."""
    opts = {
        "max_autotune": False,
        "shape_padding": True,
        "epilogue_fusion": False,
        "triton.cudagraphs": False,
        "max_fusion_size": 8,
        "triton.persistent_reductions": False,
        "triton.mix_order_reduction": False,
        "triton.max_tiles": 1,
    }
    if xnet:
        opts["inplace_buffers"] = False
    extra = os.environ.get("MIRAP_INDUCTOR_OPTIONS")    # a JSON dict merged into these (tests)
    if extra:
        import json
        opts.update(json.loads(extra))
    try:
        from torch._inductor import config as ic
        valid = ic.get_config_copy()
        opts = {k: v for k, v in opts.items() if k.replace("-", "_") in valid}
    except Exception:
        pass
    return opts
