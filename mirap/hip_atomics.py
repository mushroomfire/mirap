# Copyright 2025 Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""
Hardware float atomics for the Triton kernels of torch.compile on AMD GPUs.

Triton (3.6, ROCm) emits a scatter-add as ``atomicrmw fadd`` without the
AMDGPU memory-model metadata. On gfx90a (MI250X) LLVM must then assume the
target may be fine-grained memory and that denormals must be kept, and
expands every float atomic add into a compare-and-swap loop
(``global_atomic_cmpswap``). Under address contention — pair terms summed
onto their centre atom, or the gradient of a per-type-pair table — the
loops retry and serialise.

HIP code avoids this with ``-munsafe-fp-atomics`` and ATen with
``unsafeAtomicAdd``, which both emit ``global_atomic_add_f32``. Here the
same is obtained by tagging each ``atomicrmw fadd`` of the LLVM IR with
``!amdgpu.no.fine.grained.memory`` and ``!amdgpu.ignore.denormal.mode``:
PyTorch tensors live in coarse-grained device memory, and the only change
in results is that the hardware adder flushes denormal (< 1.2e-38) sums.

:func:`install` sets this up for torch.compile on ROCm (nothing happens on
other devices):

- a Triton stage hook rewrites the LLVM IR of every kernel compiled in this
  process;
- the Triton source of each inductor kernel that contains an atomic add
  imports this module (so compile workers in other processes install the
  hook too) and spells its atomics with ``scope='gpu'`` — the default
  scope, so the same operation, but a different source text: kernels
  compiled before, with compare-and-swap loops, are not reused from the
  Triton cache;
- a post-grad pass with its own uuid keeps graphs compiled without
  the patch out of inductor's FX graph cache (it also runs :func:`split_long_mm`).

``MIRAP_HIP_FAST_ATOMICS=0`` disables it.
"""

import os
import re

_ATOMIC = (r"(tl\.atomic_add\(.*sem='relaxed')\)", r"\1, scope='gpu')")
_MARK = "import mirap.hip_atomics as _mirap_hip_atomics; _mirap_hip_atomics.install_triton_hook()"
_HOOKED = False
_PATCHED = False


def _tag_fadd(llir: str) -> str:
    """Add the two AMDGPU metadata kinds to every ``atomicrmw fadd``."""
    if "atomicrmw fadd" not in llir:
        return llir
    ids = [int(m) for m in re.findall(r"!(\d+)\b", llir)]
    node = max(ids, default=0) + 1
    tag = (f", !amdgpu.no.fine.grained.memory !{node}"
           f", !amdgpu.ignore.denormal.mode !{node}")
    out, n = [], 0
    for line in llir.split("\n"):
        if "atomicrmw fadd" in line and "amdgpu.no.fine.grained.memory" not in line:
            line += tag
            n += 1
        out.append(line)
    if n:
        out.append(f"!{node} = !{{}}")
    return "\n".join(out)


def install_triton_hook():
    """Rewrite the LLVM IR of the Triton kernels compiled in this process
    (AMD backend only)."""
    global _HOOKED
    if _HOOKED:
        return
    try:
        from triton import knobs
    except ImportError:
        return
    prev = knobs.runtime.add_stages_inspection_hook

    def hook(*args):
        if prev is not None:
            prev(*args)
        if len(args) < 3:
            return None
        stages, options = args[1], args[2]
        arch = str(getattr(options, "arch", "") or "")
        if not arch.startswith("gfx") or "llir" not in stages:
            return None
        make_llir = stages["llir"]
        stages["llir"] = lambda src, metadata: _tag_fadd(make_llir(src, metadata))
        return None

    knobs.runtime.add_stages_inspection_hook = hook
    _HOOKED = True


def _patch_inductor_codegen():
    from torch._inductor.codegen.triton import TritonKernel
    orig = TritonKernel.codegen_kernel
    if getattr(orig, "_mirap_hip_atomics", False):
        return

    def codegen_kernel(self, name=None):
        code = orig(self, name)
        if "tl.atomic_add(" not in code:
            return code
        code = re.sub(*_ATOMIC, code)
        head = "import triton.language as tl\n"
        if head in code:
            code = code.replace(head, head + _MARK + "\n", 1)
        return code

    codegen_kernel._mirap_hip_atomics = True
    TritonKernel.codegen_kernel = codegen_kernel


def _patch_async_compile():
    """User-defined Triton kernels (mirap.xfused through ``triton_op``) are compiled from their copied
    source in the compile workers too: mark the sources with atomics there as well."""
    try:
        from torch._inductor.async_compile import AsyncCompile
    except ImportError:
        return
    orig = AsyncCompile.triton
    if getattr(orig, "_mirap_hip_atomics", False):
        return

    def triton(self, kernel_name, source_code, *args, **kwargs):
        head = "import triton.language as tl\n"
        if isinstance(source_code, str) and "tl.atomic_add(" in source_code and _MARK not in source_code \
                and head in source_code:
            source_code = source_code.replace(head, head + _MARK + "\n", 1)
        return orig(self, kernel_name, source_code, *args, **kwargs)

    triton._mirap_hip_atomics = True
    AsyncCompile.triton = triton


def split_long_mm(graph, max_out: int = 64, min_k: int = 16384) -> int:
    """Matrix products with a tiny output and a long contraction, mostly the weight gradients of small
    layers summed over every pair ((1, P) @ (P, 4), (2, P) @ (P, 6)), run as one workgroup in hipBLASLt on
    AMD GPUs. Rewrite them as a broadcast product and a sum over P, which inductor lowers to one split
    reduction across the GPU. A symbolic contraction length (the pair or atom count) counts as long.
    Larger outputs stay GEMMs. Returns the number of products rewritten."""
    import torch
    aten = torch.ops.aten
    count = 0
    for n in list(graph.nodes):
        if n.op != "call_function" or n.target is not aten.mm.default:
            continue
        a, b = n.args
        va, vb = a.meta.get("val"), b.meta.get("val")
        if va is None or vb is None:
            continue
        M, K = va.shape
        N = vb.shape[1]
        if not (isinstance(M, int) and isinstance(N, int)) or M * N > max_out:
            continue
        if isinstance(K, int) and K < min_k:
            continue
        with graph.inserting_before(n):
            au = graph.call_function(aten.unsqueeze.default, (a, 2))
            bu = graph.call_function(aten.unsqueeze.default, (b, 0))
            pr = graph.call_function(aten.mul.Tensor, (au, bu))
            s = graph.call_function(aten.sum.dim_IntList, (pr, [1]))
        au.meta["val"] = va.unsqueeze(2)
        bu.meta["val"] = vb.unsqueeze(0)
        pr.meta["val"] = au.meta["val"] * bu.meta["val"]
        s.meta["val"] = pr.meta["val"].sum(1)
        n.replace_all_uses_with(s)
        graph.erase_node(n)
        count += 1
    return count


def _mark_inductor_cache():
    """A post-grad pass whose uuid enters inductor's cache keys, so
    graphs compiled without the patch are not loaded from the FX graph cache.
    The pass itself runs :func:`split_long_mm` (``MIRAP_HIP_SPLIT_MM``)."""
    from torch._inductor import config
    try:
        from torch._inductor.custom_graph_pass import CustomGraphPass
    except ImportError:
        return
    if config.post_grad_custom_post_pass is not None:
        return

    # MIRAP_HIP_SPLIT_MM: 0 off, 1 on (outputs up to 64 entries), n > 1: outputs up to n entries
    split = int(os.environ.get("MIRAP_HIP_SPLIT_MM", "1"))

    class _Marker(CustomGraphPass):
        def __call__(self, graph):
            if split:
                split_long_mm(graph, 64 if split == 1 else split)

        def uuid(self):
            return f"mirap.hip_atomics-3-{split}"

    config.post_grad_custom_post_pass = _Marker()


def install():
    """Hardware float atomics for the torch.compile kernels on ROCm."""
    global _PATCHED
    import torch
    if _PATCHED or not torch.version.hip:
        return
    if os.environ.get("MIRAP_HIP_FAST_ATOMICS", "1") == "0":
        return
    install_triton_hook()
    _patch_inductor_codegen()
    _patch_async_compile()
    _mark_inductor_cache()
    _PATCHED = True
