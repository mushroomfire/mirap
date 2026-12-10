# Copyright 2025 Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""
GPU runs on machines where Triton cannot launch kernels.

Triton compiles a small C module, its launcher, the first time it runs for a
given Triton version, Python version and CPU architecture, and caches it in
``~/.triton/cache`` (or ``TRITON_CACHE_DIR``). With no C compiler and no cached
launcher, every Triton kernel launch fails with "Failed to find C compiler" -
the usual state of a cluster's compute nodes unless a compiler module is
loaded.

Three things launch Triton kernels: ``torch.compile`` (Inductor), MIRAP's own
kernels (the neighbour search of training and the fused edge operations of
MIRAP-X), and, since PyTorch 2.12, ``torch._native``, which routes some
built-in CUDA ops through Triton in eager mode too (the outer-product ``bmm``
of the backward passes, for one), so a plain eager run would stop at its
first force evaluation. :func:`ensure_triton_runtime` probes Triton once per
process; when it cannot run, the built-in ops go back to the regular CUDA
kernels, MIRAP's kernels give way to the same maths in plain torch
operations, compiling stays off, and one message says why and how to fix it
for good.
"""

import warnings

import torch

_state = {"checked": False, "ok": True, "reason": "", "fallback": None, "told": False}


def _hand_back_builtin_ops():
    """Switch PyTorch's Triton-backed built-in ops back to the regular CUDA
    kernels; the clause of the message about it (None: PyTorch < 2.12, which
    has none)."""
    try:
        from torch._native.registry import deregister_op_overrides
    except ImportError:
        return None
    try:
        deregister_op_overrides(disable_dsl_names="triton")
    except Exception:                    # private API: if it moved, say how to do it by hand
        return "if a built-in op still fails, set TORCH_DISABLE_NATIVE_JIT=1 before starting Python"
    return "PyTorch's Triton-backed built-in ops run as regular CUDA kernels"


def triton_runtime_ok():
    """``(ok, reason)``: can Triton launch GPU kernels in this process?

    Initialising Triton's driver builds (or loads from the cache) the launcher,
    so this either succeeds for good or raises the error the first kernel
    launch would raise. Probed once per process; on failure the built-in ops
    are handed back to the regular CUDA kernels at once.
    """
    if not _state["checked"]:
        _state["checked"] = True
        try:
            from triton.runtime.driver import driver
        except Exception:                # no Triton: nothing launches Triton kernels
            return True, ""
        try:
            driver.active.get_current_device()
        except Exception as e:
            _state["ok"] = False
            _state["reason"] = (str(e).splitlines() or [type(e).__name__])[0]
            _state["fallback"] = _hand_back_builtin_ops()
    return _state["ok"], _state["reason"]


def ensure_triton_runtime(device, log=None) -> bool:
    """Whether Triton kernels can run on ``device``; ``True`` off CUDA.

    When they cannot (see the module docstring), the first call says so once,
    through ``log`` (one line) or a ``RuntimeWarning``; callers keep
    ``torch.compile`` off on ``False``.
    """
    if torch.device(device).type != "cuda":
        return True
    ok, reason = triton_runtime_ok()
    if ok:
        return True
    if not _state["told"]:
        _state["told"] = True
        meanwhile = ", ".join(s for s in (_state["fallback"], "MIRAP's Triton kernels give way to plain torch "
                                          "operations", "torch.compile stays off") if s)
        msg = (f"Triton cannot launch GPU kernels here ({reason}). It builds a small C launcher on first use, "
               f"cached in ~/.triton/cache afterwards: load a compiler (e.g. `module load gcc`) or set CC and "
               f"CXX. Meanwhile {meanwhile}.")
        if log is not None:
            log(f"warning: {msg}")
        else:
            warnings.warn(msg, RuntimeWarning, stacklevel=2)
    return False


def triton_launches(x: torch.Tensor) -> bool:
    """Whether a Triton kernel can run on the device of ``x``. Inside a graph
    that ``torch.compile`` traces, Triton runs (the compile needs it)."""
    if not x.is_cuda:
        return False
    if torch.compiler.is_compiling():
        return True
    return ensure_triton_runtime(x.device)
