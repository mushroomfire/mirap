# Copyright 2025 Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""
Hybrid Muon optimiser: matrix
parameters are updated with Muon — momentum, then the update orthogonalised
by a Newton–Schulz iteration — and everything else with AdamW.

Unlike ``torch.optim.Muon`` this accepts batched matrices ``(..., m, n)``
(e.g. the MoLE expert weights ``(K, D, H)``): every trailing
2-D slice is orthogonalised on its own. The update is rescaled to match the
RMS of an AdamW step (factor 0.2·sqrt(max(m, n))), so the same learning rate
serves both parameter groups.
"""

import math
from typing import Iterable, List, Tuple

import torch

_NS_COEFFS = (3.4445, -4.7750, 2.0315)      # quintic Newton–Schulz


def _orthogonalise(g: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Approximate U V^T of each trailing 2-D slice of ``g``."""
    x = g.float()
    transposed = x.shape[-2] > x.shape[-1]
    if transposed:
        x = x.transpose(-2, -1)
    x = x / (x.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    a, b, c = _NS_COEFFS
    for _ in range(steps):
        s = x @ x.transpose(-2, -1)
        x = a * x + (b * s + c * s @ s) @ x
    if transposed:
        x = x.transpose(-2, -1)
    return x.to(g.dtype)


def _bundles(shapes: List[Tuple[int, int, int]], small: float = 2e7) -> List[List[int]]:
    """Which of the matrices, given as (count, rows, columns) with rows <= columns, are filled up to one
    size: from the largest on, as long as this costs at most half as much again as the matrices need, or
    less than ``small`` more: work that takes no longer than the launches of one more batch."""
    def work(rows, columns):
        return rows * rows * (columns + rows / 2)

    out, R, C, count, own = [], 0, 0, 0, 0.0
    for i in sorted(range(len(shapes)), key=lambda i: -work(*shapes[i][1:])):
        n, r, c = shapes[i]
        mine = n * work(r, c)
        if out and work(max(R, r), max(C, c)) * (count + n) <= 1.5 * (own + mine) + small:
            out[-1].append(i)
            R, C, count, own = max(R, r), max(C, c), count + n, own + mine
        else:
            out.append([i])
            R, C, count, own = r, c, n, mine
    return out


def _orthogonalise_many(gs: List[torch.Tensor], steps: int = 5) -> List[torch.Tensor]:
    """:func:`_orthogonalise` of many matrices of different shapes in a few
    batches: the 2-D slices (transposed to wide) of like sizes are zero-padded
    to a common shape. Zero rows and columns stay zero through the
    Newton–Schulz iteration and do not change the norm, so the result is
    exact, and the iteration costs a few sets of batched GEMMs instead of one
    per parameter."""
    slices = []
    for g in gs:
        x = g.float().reshape(-1, *g.shape[-2:])
        if x.shape[-2] > x.shape[-1]:
            x = x.transpose(-2, -1)
        slices.append(x)
    out: List[torch.Tensor] = [None] * len(gs)
    small = 2e7 if gs[0].device.type == "cpu" else 1e9
    for bundle in _bundles([tuple(s.shape) for s in slices], small):
        R = max(slices[i].shape[-2] for i in bundle)
        C = max(slices[i].shape[-1] for i in bundle)
        x = torch.cat([torch.nn.functional.pad(slices[i], (0, C - slices[i].shape[-1], 0, R - slices[i].shape[-2]))
                       for i in bundle])
        x = _orthogonalise(x, steps)
        k = 0
        for i in bundle:
            g, s = gs[i], slices[i]
            y = x[k:k + s.shape[0], :s.shape[-2], :s.shape[-1]]
            k += s.shape[0]
            if g.shape[-2] > g.shape[-1]:
                y = y.transpose(-2, -1)
            out[i] = y.reshape(g.shape).to(g.dtype)
    return out


class BatchedMuon(torch.optim.Optimizer):
    def __init__(self, params, lr=1e-3, momentum=0.95, nesterov=True,
                 weight_decay=0.0, ns_steps=5):
        super().__init__(params, dict(lr=lr, momentum=momentum,
                                      nesterov=nesterov,
                                      weight_decay=weight_decay,
                                      ns_steps=ns_steps))

    @torch.no_grad()
    def step(self, closure=None):
        for group in self.param_groups:
            ps = [p for p in group["params"] if p.grad is not None]
            if not ps:
                continue
            grads = [p.grad for p in ps]
            bufs = []
            for p in ps:
                st = self.state[p]
                if "buf" not in st:
                    st["buf"] = torch.zeros_like(p)
                bufs.append(st["buf"])
            mom = group["momentum"]
            torch._foreach_mul_(bufs, mom)
            torch._foreach_add_(bufs, grads)
            us = torch._foreach_add(grads, bufs, alpha=mom) if group["nesterov"] else bufs
            us = _orthogonalise_many(us, group["ns_steps"])
            scales = [-group["lr"] * 0.2 * math.sqrt(max(p.shape[-2], p.shape[-1]))
                      for p in ps]
            if group["weight_decay"]:
                torch._foreach_mul_(ps, 1.0 - group["lr"] * group["weight_decay"])
            torch._foreach_add_(ps, torch._foreach_mul(us, scales))


class HybridMuon:
    """Muon for matrices (ndim >= 2 whose trailing dims are both > 1 and whose
    name does not start with one of ``adam_names``), AdamW with amsgrad for the rest.
    Exposes ``param_groups``, ``step`` and ``zero_grad`` like a single
    optimiser."""

    def __init__(self, named_params: Iterable, lr: float, weight_decay: float,
                 adam_names: Iterable[str] = ()):
        adam_names = tuple(adam_names)
        muon, adam = [], []
        for name, p in named_params:
            if not p.requires_grad:
                continue
            leaf = name.split(".")[-1]
            is_matrix = p.ndim >= 2 and p.shape[-1] > 1 and p.shape[-2] > 1
            if is_matrix and not any(leaf.startswith(a) for a in adam_names):
                muon.append(p)
            else:
                adam.append(p)
        self.opts: List[torch.optim.Optimizer] = []
        if muon:
            self.opts.append(BatchedMuon(muon, lr=lr, weight_decay=weight_decay))
        if adam:
            fused = all(p.is_cuda for p in adam) or None       # one kernel on GPUs
            self.opts.append(torch.optim.AdamW(adam, lr=lr, weight_decay=0.0,
                                               amsgrad=True, fused=fused))
        self.n_muon = sum(p.numel() for p in muon)
        self.n_adam = sum(p.numel() for p in adam)

    @property
    def param_groups(self):
        return [g for o in self.opts for g in o.param_groups]

    def step(self):
        for o in self.opts:
            o.step()

    def zero_grad(self, set_to_none=True):
        for o in self.opts:
            o.zero_grad(set_to_none=set_to_none)

    def state_dict(self):
        return {"opts": [o.state_dict() for o in self.opts]}

    def load_state_dict(self, state):
        """The state of a HybridMuon over the same parameters (each
        optimiser checks its groups' sizes)."""
        if len(state["opts"]) != len(self.opts):
            raise ValueError(f"optimiser state of {len(state['opts'])} optimisers, "
                             f"this one has {len(self.opts)}")
        for o, s in zip(self.opts, state["opts"]):
            o.load_state_dict(s)
