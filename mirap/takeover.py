# Copyright 2025 Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""
ZBL takeover: below the data edge of an element pair the distance the network
sees stops shrinking, and only ZBL changes with r there.

The network extrapolates where its training data hold no pairs, and an
additive ZBL does not stop it (spurious deep wells at short distances).
With the takeover, every pair input of the network (the descriptor's radial and
angular terms and its coordination normalisers, the message edges, the MIRAP-X edges) is evaluated at

    r_eff = r from r_out on,   r_out - w q(t) below,   q(t) = t - t³ + t⁴/2,
    t = min((r_out - r) / w, 1),   w = (r_out - r_in) / 2

while the directions keep the true r̂: r_eff follows r to second order at
r_out and stays at r_out - w/2 from r_out - w down (q(1) = 1/2, q'(1) = q''(1)
= 0). The network is evaluated only where its data are; the energy of a dimer
below the window is the network's at r_out - w/2 plus ZBL, with ZBL's own
switch.

Windows per element pair: ``zbl_takeover = [x_in, x_out]`` in units of R_a + R_b
(the covalent radii of the ZBL table) for every pair,
``zbl_takeover_pairs = {"A-B": [r_in, r_out]}`` (Å) over it. :func:`windows`
derives them from the pair distances of a training set (where the data end).

``zbl_takeover = "auto"``: the trainer computes the pair-distance
histogram of the training frames before it builds the model and replaces
"auto" by the default window and the pairs of :func:`windows` (the checkpoint
holds the windows, so a resumed or fine-tuned run keeps them). The cap of the
data edges, ``zbl_takeover_cap``, is 1.0 for up to 20 elements (a data set of
its own chemistry: every pair it holds ends just below its bonds) and 0.6
above (a universal set: most pairs are rare there, and a higher edge would
freeze the network at the bonding distance of a pair new to it). A pair whose
data begin beyond R_a + R_b (non-bonded contacts only) is frozen at its data
edge, and a pair the data do not hold at all at the radial cutoff: the network
does not see it and ZBL alone acts.
A model built from "auto" without data has the default window on every pair.
"""

import dataclasses
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from .common.constants import COVALENT_RADIUS, ELEMENTS

AUTO = "auto"
DEFAULT = (0.5, 0.6)          # [x_in, x_out] of the pairs without enough data
WIDTH = 0.1                   # x_out - x_in of a window from the data
N_EDGE = 10                   # the data edge: where a pair's histogram reaches this many pairs
BINS_PER_X = 100              # histogram bins of 0.01 in x
X_MAX = 4.0                   # the histogram covers x < X_MAX (pairs whose data begin beyond: no data)
N_BINS = int(X_MAX * BINS_PER_X)
CAP_TYPES = 20                # up to this many elements: the cap 1.0, else 0.6


def is_auto(takeover) -> bool:
    return isinstance(takeover, str) and takeover == AUTO


def auto_cap(type_names: List[str], cap: Optional[float]) -> float:
    """The cap of the data edges: ``cap``, or 1.0 for up to CAP_TYPES elements and 0.6 above."""
    if cap is not None:
        return float(cap)
    return 1.0 if len(type_names) <= CAP_TYPES else 0.6


def pair_windows(pairs: Dict[str, List[float]], type_names: List[str],
                 what: str = "zbl_takeover_pairs") -> Dict[Tuple[int, int], Tuple[float, float]]:
    """{"A-B": [r_in, r_out]} as {(a, b): (r_in, r_out)} over element indices, a <= b; checks the keys and windows."""
    out = {}
    for key, win in pairs.items():
        names = key.split("-")
        if len(names) != 2 or any(n not in type_names for n in names):
            raise ValueError(f"{what} key {key!r}: two elements of type_names joined by '-', e.g. \"H-O\"")
        a, b = sorted(type_names.index(n) for n in names)
        if (a, b) in out:
            raise ValueError(f"{what}: the pair {key!r} is given twice")
        if len(win) != 2 or not 0.0 <= float(win[0]) < float(win[1]):
            raise ValueError(f"{what} {key!r}: [r_in, r_out] with 0 <= r_in < r_out, got {win}")
        out[(a, b)] = (float(win[0]), float(win[1]))
    return out


def check(takeover, pairs: Optional[Dict[str, List[float]]], type_names: List[str], zbl: Optional[float],
          cap: Optional[float] = None):
    """Validate the takeover keys of a configuration."""
    if cap is not None and not (takeover is not None and 0.0 < float(cap) <= 1.5):
        raise ValueError(f"zbl_takeover_cap: a number in (0, 1.5] with zbl_takeover, got {cap}")
    if takeover is None and pairs is None:
        return
    if zbl is None:
        raise ValueError("zbl_takeover needs zbl: below r_in ZBL is the only repulsion")
    if isinstance(takeover, str) and not is_auto(takeover):
        raise ValueError(f"zbl_takeover: [x_in, x_out] or \"auto\", got {takeover!r}")
    if takeover is not None and not is_auto(takeover) and not (
            len(takeover) == 2 and 0.0 <= float(takeover[0]) < float(takeover[1])):
        raise ValueError(f"zbl_takeover is [x_in, x_out] with 0 <= x_in < x_out, got {takeover}")
    if pairs is not None:
        if takeover is None:
            raise ValueError("zbl_takeover_pairs needs zbl_takeover (the windows of the other pairs)")
        pair_windows(pairs, type_names)


def tables(type_names: List[str], takeover, pairs: Optional[Dict[str, List[float]]]
           ) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """(T, T) float64 r_in and r_out of every element pair, or None without a takeover ("auto" without data:
    the default window on every pair)."""
    if takeover is None:
        return None
    if is_auto(takeover):
        takeover = DEFAULT
    rad = torch.tensor([COVALENT_RADIUS[ELEMENTS.index(n)] for n in type_names], dtype=torch.float64)
    s = rad.view(-1, 1) + rad.view(1, -1)
    r_in, r_out = float(takeover[0]) * s, float(takeover[1]) * s
    for (a, b), (ri, ro) in pair_windows(pairs or {}, type_names).items():
        for x, y in ((a, b), (b, a)):
            r_in[x, y], r_out[x, y] = ri, ro
    return r_in, r_out


def clamp(r: torch.Tensor, types: torch.Tensor, pi: torch.Tensor, pj: torch.Tensor,
          r_in: torch.Tensor, r_out: torch.Tensor) -> torch.Tensor:
    """(P,) the distance the network sees: r from r_out on (bitwise), r_out - w q(t) below, q(t) = t - t³ + t⁴/2,
    t = min((r_out - r) / w, 1), w = (r_out - r_in) / 2 (C² at r_out, r_out - w/2 from r_out - w down)."""
    T = r_in.shape[0]
    k = types[pi] * T + types[pj]
    lo, hi = r_in.reshape(-1)[k], r_out.reshape(-1)[k]
    w = 0.5 * (hi - lo)
    t = ((hi - r) / w).clamp(0.0, 1.0)
    t2 = t * t
    return torch.where(r < hi, hi - w * (t - t2 * t + 0.5 * t2 * t2), r)


def windows(hist: Dict[str, List[int]], type_names: List[str], default: Tuple[float, float], x_cap: float,
            x_width: float, n_edge: int = 10, x_floor: float = 0.2,
            rc: Optional[float] = None) -> Dict[str, List[float]]:
    """``zbl_takeover_pairs`` from the pair distances of a training set (where its data end).

    ``hist``: {"A-B": counts over x = r / (R_a + R_b) in 0.01 bins from 0} (:func:`histogram`). The data edge x_d of an element pair is where the counts reach ``n_edge``
    pairs. Below x = 1 (data at bonding distances) the pair gets x_out = min(x_d, x_cap), at least x_floor +
    x_width, and x_in = x_out - x_width. ``x_cap`` keeps the network on at bonding distances of pairs that a
    universal data set holds few of (0.6); a molecular set, whose edges lie just below its bond lengths,
    needs none (1.0). With ``rc`` (the radial cutoff) and a histogram beyond x = 1: a pair whose data begin at x_d
    >= 1 (non-bonded contacts only) gets r_out = x_d (R_a + R_b), at most rc, and a pair with fewer than
    ``n_edge`` pairs (or none) r_out = rc, so that the network does not see it and ZBL alone acts (r_in = r_out -
    x_width (R_a + R_b)). Without them such pairs keep ``default`` ([x_in, x_out], the ``zbl_takeover`` of the
    model). Only the pairs whose window differs from the default are listed (in Å)."""
    out = {}
    rad = {n: COVALENT_RADIUS[ELEMENTS.index(n)] for n in type_names}
    far = rc is not None and any(len(v) > BINS_PER_X for v in hist.values())
    seen = set()

    def at(r_out, s):
        r_out = min(r_out, rc)
        return [round(r_out - x_width * s, 4), round(r_out, 4)]
    for key, counts in sorted(hist.items()):
        a, b = key.split("-")
        if a not in rad or b not in rad:
            continue
        seen.add(frozenset((a, b)))
        s = rad[a] + rad[b]
        c = np.cumsum(counts)
        if c[-1] < n_edge:
            if far:
                out[key] = at(rc, s)
            continue
        x_d = int(np.argmax(c >= n_edge)) / BINS_PER_X
        if x_d >= 1.0 and far:
            out[key] = at(x_d * s, s)
            continue
        x_out = round(max(min(x_d, x_cap), x_floor + x_width), 4)
        x_in = round(x_out - x_width, 4)
        if (x_in, x_out) != (round(default[0], 4), round(default[1], 4)):
            out[key] = [round(x_in * s, 4), round(x_out * s, 4)]
    if far:                                                # the pairs the data never hold
        for i, a in enumerate(type_names):
            for b in type_names[i:]:
                if frozenset((a, b)) not in seen:
                    out[f"{a}-{b}"] = at(rc, rad[a] + rad[b])
    return out


def histogram(batches, type_names: List[str]) -> Dict[str, List[int]]:
    """The pair-distance histogram of training batches ({"A-B": counts over x = r / (R_a + R_b) in N_BINS bins
    of 0.01 over [0, X_MAX)}, A before B in the type order), from their radial pair lists (each pair counted
    once): on the device of the batches."""
    T = len(type_names)
    counts, rad = None, None
    for b in batches:
        r = torch.linalg.vector_norm(b["rij_rad"].double(), dim=-1)
        t = b["atom_types"]
        ti, tj = t[b["pair_i_rad"]], t[b["pair_j_rad"]]
        if counts is None:
            counts = torch.zeros(T * T * N_BINS, dtype=torch.int64, device=r.device)
            rad = torch.tensor([COVALENT_RADIUS[ELEMENTS.index(n)] for n in type_names],
                               dtype=torch.float64, device=r.device)
        x = r / (rad[ti] + rad[tj])
        m = x < X_MAX
        lo, hi = torch.minimum(ti, tj)[m], torch.maximum(ti, tj)[m]
        key = (lo * T + hi) * N_BINS + (x[m] * BINS_PER_X).long().clamp(max=N_BINS - 1)
        counts += torch.bincount(key, minlength=T * T * N_BINS)
    if counts is None:
        return {}
    c = (counts.view(T, T, N_BINS) // 2).cpu().numpy()            # (the directed list holds each pair twice)
    return {f"{type_names[a]}-{type_names[b]}": c[a, b].tolist()
            for a in range(T) for b in range(a, T) if c[a, b].any()}


def resolve(cfg, hist: Dict[str, List[int]]):
    """``cfg`` with ``zbl_takeover = "auto"`` replaced by the default window and the pairs of :func:`windows`
    of the histogram (the pairs the configuration lists keep their windows); other configurations unchanged."""
    if not is_auto(cfg.zbl_takeover):
        return cfg
    cap = auto_cap(cfg.type_names, cfg.zbl_takeover_cap)
    rc = max(cfg.cutoff_radial_per_type) if cfg.cutoff_radial_per_type else float(cfg.cutoff_radial)
    pairs = windows(hist, cfg.type_names, DEFAULT, cap, WIDTH, N_EDGE, rc=rc)
    given = pair_windows(cfg.zbl_takeover_pairs or {}, cfg.type_names)
    for key in list(pairs):
        a, b = sorted(cfg.type_names.index(n) for n in key.split("-"))
        if (a, b) in given:
            del pairs[key]
    pairs.update(cfg.zbl_takeover_pairs or {})
    return dataclasses.replace(cfg, zbl_takeover=list(DEFAULT), zbl_takeover_pairs=pairs or None,
                               zbl_takeover_cap=cap)


def resumed(cfg, stored):
    """``cfg`` with ``zbl_takeover = "auto"`` replaced by the windows of ``stored``, the configuration in the
    checkpoint of the run that is resumed, which :func:`resolve` wrote there. Unchanged without "auto", or if
    ``stored`` cannot come from it: another cap, no windows from data, or another window of a listed pair."""
    if not is_auto(cfg.zbl_takeover) or stored.zbl_takeover is None or is_auto(stored.zbl_takeover):
        return cfg
    if (list(cfg.type_names) != list(stored.type_names) or tuple(stored.zbl_takeover) != DEFAULT
            or stored.zbl_takeover_cap != auto_cap(cfg.type_names, cfg.zbl_takeover_cap)):
        return cfg
    kept = pair_windows(stored.zbl_takeover_pairs or {}, stored.type_names)
    given = pair_windows(cfg.zbl_takeover_pairs or {}, cfg.type_names)
    if any(kept.get(pair) != window for pair, window in given.items()):
        return cfg
    return dataclasses.replace(cfg, zbl_takeover=stored.zbl_takeover, zbl_takeover_pairs=stored.zbl_takeover_pairs,
                               zbl_takeover_cap=stored.zbl_takeover_cap)


def main(argv=None):
    """mirap takeover HIST.json DEFAULT_IN DEFAULT_OUT X_CAP [X_WIDTH = 0.1] [N_EDGE = 10] [RC]: the
    TOML lines of zbl_takeover and zbl_takeover_pairs for the type names of the histogram file (RC: the radial
    cutoff, for the pairs without data at bonding distances; see :func:`windows`)."""
    import json
    import sys
    a = sys.argv[1:] if argv is None else argv
    d = json.load(open(a[0]))
    default = (float(a[1]), float(a[2]))
    names = sorted({n for k in d["pairs"] for n in k.split("-")}, key=ELEMENTS.index)
    w = windows(d["pairs"], names, default, float(a[3]), float(a[4]) if len(a) > 4 else 0.1,
                int(a[5]) if len(a) > 5 else 10, rc=float(a[6]) if len(a) > 6 else None)
    print(f"# ZBL takeover from {d.get('path', a[0])}: {len(w)} element pairs off the default {list(default)}")
    print(f"zbl_takeover = [{default[0]}, {default[1]}]")
    print("zbl_takeover_pairs = { " + ", ".join(f'"{k}" = [{v[0]}, {v[1]}]' for k, v in w.items()) + " }")


if __name__ == "__main__":
    main()
