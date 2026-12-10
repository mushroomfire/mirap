# Copyright 2025 Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""The LLVM IR rewrite and the graph pass of mirap.hip_atomics (run on any host)."""

import re

import torch
from torch.fx.experimental.proxy_tensor import make_fx

from mirap.hip_atomics import _ATOMIC, _tag_fadd, split_long_mm


def test_fadd_gets_both_metadata_kinds():
    ir = ('  %1 = atomicrmw fadd ptr addrspace(1) %4, float %3 syncscope("agent") '
          'monotonic, align 4, !dbg !19\n  ret void\n}\n!19 = !{}')
    out = _tag_fadd(ir)
    assert ("!dbg !19, !amdgpu.no.fine.grained.memory !20, "
            "!amdgpu.ignore.denormal.mode !20") in out
    assert out.endswith("!20 = !{}")
    assert _tag_fadd("ret void") == "ret void"


def test_inductor_atomic_line_is_respelled():
    line = "    tl.atomic_add(out_ptr0 + (x0 + 3*tmp4), tmp9, xmask, sem='relaxed')\n"
    assert re.sub(*_ATOMIC, line) == (
        "    tl.atomic_add(out_ptr0 + (x0 + 3*tmp4), tmp9, xmask, sem='relaxed', scope='gpu')\n")


def test_long_products_with_tiny_outputs_become_sums():
    def f(x, w, y):
        h = torch.tanh(x @ w)                        # (P, 6): a short contraction, kept
        return x.t() @ (h * y), h.t() @ x, h.t() @ h  # (2, 6), (6, 2) rewritten; (6, 6) above 16 entries

    x, w, y = torch.randn(40000, 2, dtype=torch.float64), torch.randn(2, 6, dtype=torch.float64), \
        torch.randn(40000, 6, dtype=torch.float64)
    gm = make_fx(f, tracing_mode="fake")(x, w, y)
    want = gm(x, w, y)
    assert split_long_mm(gm.graph, max_out=16) == 2
    gm.graph.lint()
    gm.recompile()
    assert sum(n.target is torch.ops.aten.mm.default for n in gm.graph.nodes) == 2
    for a, b in zip(gm(x, w, y), want):
        torch.testing.assert_close(a, b, rtol=1e-12, atol=1e-12)
