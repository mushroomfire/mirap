# Copyright 2025 Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""
MIRAP-MP: message-passing layers on top of the local MIRAP layer.

The first layer is unchanged: it gives the standardised descriptor q̂_i.
A message layer passes one per-atom feature vector between atoms:

    h_j = F_h(q̂_j, t_j)                    k channels (what MD communicates)
    F_h = silu(q̂ W_1 + b_{t}) W_2           (``hidden`` > 0), or q̂ W_1 + b_t

    A_i[c, lm] = s_i⁻¹ Σ_j Φ_c(r_ij) Y_lm(r̂_ij) h_j[c],
                 c < W_l,  l = 0 .. l_max,  s_i = sqrt(Σ_j χ(r_ij)² + 1/4)

    m_i = A_i[c, 00]                         (``l_max`` = 0: scalar messages)
    m_i = Readout(A_i)                       (``l_max`` >= 1: angular messages;
                                              Gram, bispectrum, couplings)

    E_i = Fit([q̂_i, m̂_i], t_i)               m̂ = standardised m

Φ is a Chebyshev radial with the model's envelope at the message cutoff,
one Φ_c(r) = χ Σ_k W_kc f_k(r) for every element pair (the
elements enter through h_j and the fitting net). Degree l uses the
leading W_l channels of Φ and h (the layer-1 "shared" convention).

m_i depends on the positions within one cutoff of i and on the features
h_j of those neighbours, so a domain-decomposed MD code needs only one
cutoff of ghosts: compute h for the owned atoms, forward-communicate h
(k floats per atom), run the message pass, and reverse-communicate the
adjoint h̄ before the layer-1 backward.

The layer reuses the model's pair lists: the one with the smaller cutoff
that covers the message cutoff.

Several message layers (``layers``). Layer t takes the atom's current
representation x^(t) = [q̂, m̂^(1), …, m̂^(t-1)] in place of q̂:

    h^(t)_j = F_h^(t)(x^(t)_j, t_j)
    E_i     = Fit([q̂_i, m̂^(1)_i, …, m̂^(T)_i], t_i)

Every layer has its own radial, readout and scaling of m (set in order on
the calibration atoms, each after the layers before it). The receptive
field is T + 1 cutoffs, but MD still needs one cutoff of ghosts: per
extra layer one more forward communication of h^(t), one more message
edge scan forward and backward, and one more reverse communication of
h̄^(t).

Config: ``"mp": {"channels": 32, "l_max": 2, "n_basis": 8, "cutoff": 6.0}``
in the model section (keys of :class:`MPConfig`) is one layer; absent means
the one-layer (local) model. ``"mp": {<shared keys>, "layers": [{...},
{...}]}`` is one message layer per entry, each entry's keys over the
shared ones (``"layers": [{}, {}]`` repeats one layer).
"""

import dataclasses
import math
from typing import Dict, List, Optional

import torch
from torch import nn

from . import takeover
from .harmonics import real_harmonics
from .radial import chebyshev, envelope
from .readout import Readout


MP_CALIB_ATOMS = 300_000                  # atoms that set the initial scaling of m


@dataclasses.dataclass
class MPConfig:
    channels: int = 32                    # k: per-atom features h (communicated in MD)
    l_max: int = 0                        # 0: scalar messages; >= 1: angular messages
    widths: Optional[List[int]] = None    # W_l, l = 0..l_max (default [k, k/2, k/4, ..])
    n_basis: int = 8
    cutoff: Optional[float] = None        # default: the model's angular cutoff
    hidden: int = 64                      # hidden width of F_h (0 = linear)
    # readout of the angular messages (None = defaults below)
    probe_ranks: Optional[List[int]] = None     # default min(W_1, 4), then min(W_l, 2)
    gram_degrees: Optional[List[int]] = None    # default l = 1, 2
    diag_degrees: Optional[List[int]] = None    # default l >= 3
    triples: Optional[List[List[int]]] = None   # default all even triples
    couplings: Optional[List[List[int]]] = None  # default [[2, 1, 1]] for l_max >= 2
    diag_triples: List[List[int]] = dataclasses.field(default_factory=list)

    @classmethod
    def from_dict(cls, d: Dict) -> "MPConfig":
        names = {f.name for f in dataclasses.fields(cls)}
        unknown = set(d) - names
        if unknown:
            raise ValueError(f"unknown mp config keys: {sorted(unknown)}")
        return cls(**d)

    def resolved_widths(self) -> List[int]:
        if self.widths is not None:
            return [int(w) for w in self.widths]
        k = self.channels
        return [k] + [max(1, k >> l) for l in range(1, self.l_max + 1)]

    def validate(self):
        w = self.resolved_widths()
        if len(w) != self.l_max + 1:
            raise ValueError("mp widths needs one entry per degree 0..l_max")
        if min(w) < 1 or max(w) > self.channels:
            raise ValueError("mp widths must lie in 1..channels")
        if self.n_basis < 1 or self.hidden < 0:
            raise ValueError("mp n_basis >= 1 and hidden >= 0")


def layer_configs(d: Dict) -> List[MPConfig]:
    """The message layers of the model key ``mp``: a dict of
    :class:`MPConfig` keys is one layer; with ``layers`` (a list of dicts)
    there is one layer per entry, its keys over the dict's other keys."""
    d = dict(d)
    layers = d.pop("layers", None)
    if layers is None:
        mcs = [MPConfig.from_dict(d)]
    else:
        if not isinstance(layers, (list, tuple)) or not layers:
            raise ValueError("mp layers must be a non-empty list of dicts")
        mcs = [MPConfig.from_dict({**d, **dict(l)}) for l in layers]
    for mc in mcs:
        mc.validate()
    return mcs


def _scale_from_stats(s1, qmin, qmax, n):
    mean = s1 / n
    scale = qmax - qmin
    scale = torch.where(scale > 1e-8 * scale.max().clamp(min=1e-30), scale,
                        torch.ones_like(scale))
    return mean, 1.0 / scale


class MessagePassing(nn.Module):
    """One message-passing layer; ``forward`` returns the standardised
    message features m̂ (N, dim) and the features h it passed."""

    def __init__(self, cfg, d_in: int, dtype=torch.float32, mc: Optional[MPConfig] = None):
        """``cfg``: the model's :class:`MIRAPConfig`; ``mc``: this layer's
        settings (default: the single layer of ``cfg.mp``); ``d_in``: the
        size of the representation the features are computed from (the
        layer-1 descriptor, then the message features of earlier layers)."""
        super().__init__()
        if mc is None:
            mc = layer_configs(cfg.mp)
            if len(mc) != 1:
                raise ValueError("give the layer's MPConfig for a multi-layer mp")
            mc = mc[0]
        mc.validate()
        self.mc = mc
        T = cfg.num_types
        self.num_types = T
        W = mc.resolved_widths()
        self.widths = W
        self.l_max = mc.l_max
        self.w_rad = max(W)
        k, H, K = mc.channels, mc.hidden, mc.n_basis
        n_rad = self.w_rad

        # ---- pair list: the smaller list that covers the message cutoff
        def min_cut(scalar, per_type):
            return min(per_type) if per_type is not None else scalar
        rc_a = min_cut(cfg.cutoff_angular, cfg.cutoff_angular_per_type)
        rc_r = min_cut(cfg.cutoff_radial, cfg.cutoff_radial_per_type)
        self.rc = float(mc.cutoff if mc.cutoff is not None else rc_a)
        fits = [(c, ang) for c, ang in ((rc_a, True), (rc_r, False)) if self.rc <= c + 1e-9]
        if not fits:
            raise ValueError(f"mp cutoff {self.rc} exceeds both pair-list cutoffs "
                             f"({rc_r}, {rc_a})")
        self.use_angular_list = min(fits)[1]

        # ---- feature net F_h: q̂ (d_in) -> h (k); the per-element bias is a
        # table like the fitting net's embedding
        n1 = H if H > 0 else k
        self.w_h1 = nn.Parameter(torch.randn(d_in, n1, dtype=dtype) / math.sqrt(d_in))
        self.type_emb_h = nn.Parameter(0.5 * torch.randn(T, n1, dtype=dtype))
        if H > 0:
            self.w_h2 = nn.Parameter(torch.randn(H, k, dtype=dtype) / math.sqrt(H))

        # ---- radial Φ (P, n_rad)
        sig = 1.0 / math.sqrt(K)
        self.w_mp = nn.Parameter(sig * torch.randn(K, n_rad, dtype=dtype))

        # ---- the ZBL takeover windows of the edges (mirap.takeover; not saved:
        # it follows from the configuration)
        tk = takeover.tables(cfg.type_names, getattr(cfg, "zbl_takeover", None),
                             getattr(cfg, "zbl_takeover_pairs", None))
        self.has_takeover = tk is not None
        if self.has_takeover:
            self.register_buffer("takeover_rin_pair", tk[0].to(dtype), persistent=False)
            self.register_buffer("takeover_rout_pair", tk[1].to(dtype), persistent=False)

        # ---- readout of the message moments
        self.ro_widths = list(W)
        self.readout = None
        if self.l_max >= 1:
            Wr = self.ro_widths
            args = self._ro_args(mc, Wr)
            if any(kr > w for kr, w in zip(args[0], Wr[1:])):
                raise ValueError(f"mp probe_ranks {args[0]} exceed the widths {Wr[1:]}")
            self.readout = Readout(Wr, *args, dtype=dtype)
            self.dim = self.readout.dim()
        else:
            self.dim = W[0]
        self.register_buffer("m_mean", torch.zeros(self.dim, dtype=dtype))
        self.register_buffer("m_inv_std", torch.ones(self.dim, dtype=dtype))
        # a dict that :meth:`raw` fills with its features h, the features of the
        # pairs' neighbours and the pairs (mirap.model.centroid_virials); None: off
        self.tap: Optional[Dict] = None

    @staticmethod
    def _ro_args(mc: MPConfig, W: List[int]):
        """Positional :class:`Readout` arguments after ``widths``."""
        L = mc.l_max
        ranks = mc.probe_ranks or [min(W[l], 4 if l == 1 else 2) for l in range(1, L + 1)]
        gram = (mc.gram_degrees if mc.gram_degrees is not None
                else [l for l in (1, 2) if l <= L])
        diag = (mc.diag_degrees if mc.diag_degrees is not None
                else [l for l in range(3, L + 1) if l not in gram])
        def tup(xs):
            return (None if xs is None else [tuple(x) for x in xs])
        return ranks, gram, tup(mc.triples), tup(mc.couplings), diag, tup(mc.diag_triples)

    # ------------------------------------------------------------------
    def features(self, qs: torch.Tensor, types: torch.Tensor) -> torch.Tensor:
        """(N, k) per-atom features h = F_h of the standardised representation."""
        # a gather, not a one-hot GEMM: one_hot(types, T) has the constant
        # width T, and the GEMM would tie the traced table size to it, which
        # make_fx then shares with any batch size that equals T at tracing
        x = qs @ self.w_h1 + self.type_emb_h[types]
        if self.mc.hidden > 0:
            x = nn.functional.silu(x) @ self.w_h2
        return x

    def _radial(self, r, chi):
        """(P, W) Φ: the same radial functions for every element pair."""
        return (chebyshev(r, self.rc, self.mc.n_basis) * chi.unsqueeze(-1)) @ self.w_mp

    def raw(self, qs, types, rij_rad, rij_ang, pi_rad, pj_rad, pi_ang, pj_ang):
        """(N, dim) unstandardised message features and the features h;
        ``qs``: the standardised representation the features come from."""
        if self.use_angular_list:
            rij, pi, pj = rij_ang, pi_ang, pj_ang
        else:
            rij, pi, pj = rij_rad, pi_rad, pj_rad
        N, W = types.shape[0], self.widths
        wr = self.w_rad
        hv = self.features(qs, types)                             # (N, k)
        r_true = torch.linalg.vector_norm(rij, dim=-1)
        r = r_true
        if self.has_takeover:                                     # (Φ and the count see the frozen distance)
            r = takeover.clamp(r_true, types, pi, pj, self.takeover_rin_pair, self.takeover_rout_pair)
        chi = envelope(r, self.rc)
        phi = self._radial(r, chi)                                # (P, wr)
        hp = hv.index_select(0, pj)                               # (P, k)
        if self.tap is not None:
            self.tap.update(h=hv, h_pairs=hp, rij=rij, pi=pi, pj=pj)
        e = phi[:, :wr] * hp[:, :wr]                              # (P, wr)
        parts = [e[:, :W[0]]]
        if self.l_max >= 1:
            y = real_harmonics(rij / r_true.unsqueeze(-1), self.l_max)
            for l in range(1, self.l_max + 1):
                yl = y[:, l * l:(l + 1) * (l + 1)]
                parts.append((yl.unsqueeze(-1) * e[:, :W[l]].unsqueeze(1)).flatten(1))
        terms = torch.cat(parts, dim=-1) if len(parts) > 1 else parts[0]
        acc = torch.zeros((N, terms.shape[1]), dtype=terms.dtype,
                          device=terms.device).index_add(0, pi, terms)
        d = torch.zeros(N, dtype=chi.dtype, device=chi.device).index_add(0, pi, chi * chi)
        acc = acc / torch.sqrt(d + 0.25).unsqueeze(-1)
        if self.readout is None:
            return acc, hv
        blocks, off = [], 0
        for l, w in enumerate(W):
            size = (2 * l + 1) * w
            blocks.append(acc[:, off:off + size].view(N, 2 * l + 1, w))
            off += size
        return self.readout(blocks), hv

    def forward(self, qs, types, *geom):
        """(m̂, h): the standardised message features and the features h;
        ``geom`` = (rij_rad, rij_ang, pi_rad, pj_rad, pi_ang, pj_ang)."""
        m, h = self.raw(qs, types, *geom)
        return (m - self.m_mean) * self.m_inv_std, h

    @torch.no_grad()
    def set_scaling(self, stats: "ColumnStats"):
        """The scaling of m from the statistics of its raw values."""
        if stats.n == 0:
            return
        mean, inv = stats.scaling()
        self.m_mean.copy_(mean.to(self.m_mean.dtype))
        self.m_inv_std.copy_(inv.to(self.m_inv_std.dtype))


class ColumnStats:
    """Running column sums, squares, minima and maxima (float64)."""

    def __init__(self):
        self.s1 = self.s2 = self.mn = self.mx = None
        self.n = 0

    def add(self, x: torch.Tensor):
        x = x.double()
        if self.s1 is None:
            self.s1, self.s2 = x.sum(0), (x * x).sum(0)
            self.mn, self.mx = x.min(0).values, x.max(0).values
        else:
            self.s1, self.s2 = self.s1 + x.sum(0), self.s2 + (x * x).sum(0)
            self.mn = torch.minimum(self.mn, x.min(0).values)
            self.mx = torch.maximum(self.mx, x.max(0).values)
        self.n += x.shape[0]

    def scaling(self):
        """(mean, 1 / scale) as the descriptor calibration sets them."""
        return _scale_from_stats(self.s1, self.mn, self.mx, self.n)
