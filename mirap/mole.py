# Copyright 2025 Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""
Composition-conditioned mixture of linear experts (MoLE).

A MoLE model (``mole_experts`` K > 0) has K weight sets in the
hidden layers of its shared fitting net, mixed per frame by

    α(c) = softmax(g(c̄)),   c̄ = Σ_t c_t e_t,   W = Σ_k α_k W_k,  b = Σ_k α_k b_k,

with c the frame's element fractions and e_t a learned embedding. In MD the
composition is fixed, so :func:`merge` folds the experts into one weight set:
the result is a plain MIRAP model (same file format, same kernel, same MD
cost) that computes the MoLE model's energies for that composition.
"""

import dataclasses
from typing import Dict, Sequence, Union

import numpy as np
import torch

from .model import MIRAPConfig, MIRAPModel

Composition = Union[Dict[str, float], Sequence[str], Sequence[float], np.ndarray, torch.Tensor]


def composition_vector(model: MIRAPModel, composition: Composition) -> torch.Tensor:
    """(T,) element fractions (float64) of ``composition``: a dict
    {element: amount}, a list of element names (each counted once, or as
    often as it is repeated, e.g. the symbols of a structure), or a vector of
    T amounts in the model's type order. Amounts are normalised to sum 1."""
    names = list(model.cfg.type_names)
    T = len(names)
    if isinstance(composition, dict):
        c = torch.zeros(T, dtype=torch.float64)
        for el, x in composition.items():
            if el not in names:
                raise ValueError(f"composition: unknown element {el!r}")
            c[names.index(el)] += float(x)
    elif len(composition) and isinstance(composition[0], str):
        c = torch.zeros(T, dtype=torch.float64)
        for el in composition:
            if el not in names:
                raise ValueError(f"composition: unknown element {el!r}")
            c[names.index(el)] += 1.0
    else:
        c = torch.as_tensor(np.asarray(composition, dtype=np.float64)).reshape(-1)
        if c.numel() != T:
            raise ValueError(f"composition vector: {c.numel()} entries for {T} types")
    if bool((c < 0).any()) or float(c.sum()) <= 0:
        raise ValueError("composition: amounts must be >= 0 and not all zero")
    return c / c.sum()


def parse_composition(tokens: Sequence[str]) -> Dict[str, float]:
    """``["Cr", "Co", "Ni"]`` (equal amounts) or ``["Cr:1", "Co:1", "Ni:2"]``
    (``El:amount`` or ``El=amount``) → {element: amount}."""
    out: Dict[str, float] = {}
    for t in tokens:
        for sep in (":", "="):
            if sep in t:
                el, x = t.split(sep, 1)
                out[el] = out.get(el, 0.0) + float(x)
                break
        else:
            out[t] = out.get(t, 0.0) + 1.0
    return out


@torch.no_grad()
def expert_weights(model: MIRAPModel, composition: Composition) -> torch.Tensor:
    """α (K,) of ``composition``, in float64."""
    c = composition_vector(model, composition).to(model.e_ref.device)
    gate = {k: getattr(model, k).double() for k in
            ("mole_emb", "mole_w1", "mole_b1", "mole_w2", "mole_b2")}
    e = c @ gate["mole_emb"]
    g = torch.nn.functional.silu(e @ gate["mole_w1"] + gate["mole_b1"]) @ gate["mole_w2"] \
        + gate["mole_b2"]
    return torch.softmax(g, dim=-1)


@torch.no_grad()
def merge(model: MIRAPModel, composition: Composition) -> MIRAPModel:
    """The plain MIRAP model (no experts, no gate) that computes the MoLE
    ``model``'s energies, forces and virials for frames of ``composition``.
    The experts are merged in float64; everything else is copied."""
    if not model.cfg.mole_experts:
        raise ValueError("merge: the model has no MoLE experts")
    alpha = expert_weights(model, composition)
    cfg = MIRAPConfig(**{**dataclasses.asdict(model.cfg), "mole_experts": 0})
    with torch.random.fork_rng(devices=[]):
        plain = MIRAPModel(cfg, dtype=model.dtype).to(model.e_ref.device)
    sd = model.state_dict()
    state = {}
    for k, v in sd.items():
        if k.startswith("mole_"):
            continue
        if k.startswith(("w_hidden.", "b_hidden.")) and v.dim() == (3 if k[0] == "w" else 2):
            v = torch.tensordot(alpha, v.double(), dims=([0], [0])).to(v.dtype)
        state[k] = v
    plain.load_state_dict(state)
    if model.spin is not None:
        plain.spin.range = model.spin.range
    return plain.train(model.training)
