# Copyright 2025 Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""MIRAP-X: the equivariant message passing of MIRAP.

Every atom carries equivariant features h^l (2l+1, C), l = 0..L, through
all layers (a residual stream). One layer:

1. Edge embedding: e_ij = SiLU(W [f(r_ij), t_i, t_j]) from the enveloped
   Chebyshev basis f and the element embeddings t.
2. Messages by SO(2) convolution: the features [h_j, h_i] of both ends,
   scaled per degree and channel by a function of e_ij, are rotated into
   the edge frame (R e = z, mirap/so2.py), mixed by one linear map per
   order m <= m_max, the same matrix on the cos and the sin part, and
   rotated back. A map of that form commutes with the whole stabiliser of
   the edge in O(3) (rotations about z and reflections in planes through
   z), so with natural-parity features the model is O(3)-equivariant: a
   mirror image has the same energy. (The complex form [[A, -B], [B, A]]
   is only SO(3)-equivariant: B changes sign under those reflections.)
3. Attention: invariant scores from e_ij and the scalar features of both
   ends give a sigmoid weight per head and edge; the equivariant messages
   are scaled by it and by the envelope, summed over j and normalised by
   sqrt(Σ_j χ_ij² + 1/4).
Every sub-layer reads RMS-normalised features (pre-norm: one RMS per atom
over all degrees, with learned per-degree, per-channel scales), so the update of a layer does
not grow with the residual stream.

4. Node update: per-degree mixing of the summed messages, optional
   channel-wise Gaunt products h^l1 ⊗ h^l2 → l3 (natural parity, zero-
   initialised), then an RMS norm, a wide feed-forward net on
   the scalars and gated updates of the l > 0 features.

The residual outputs (message mixing, products, feed-forward, gated
updates) start at zero, so the stack starts as the identity on the
initial features h^0 = W [q̂, t] (q̂ the standardised MIRAP descriptor).
The output is the final (normalised) h^0, appended to q̂ as the fitting
net's input. Energies are summed and forces come by
autograd, as for every MIRAP model.
"""

import dataclasses
from typing import Dict, List, Optional, Tuple

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from . import takeover as _takeover
from .coupling import gaunt_tensor, is_coupled
from .radial import chebyshev, envelope
from .rotop import kept_orders, kept_rows, rotate
from .xfused import gather_rotate, rotate_scatter
from .rotop import pack
from .so2 import edge_frames, prepare_wigner, tangent_basis, wigner_blocks


@dataclasses.dataclass
class XConfig:
    channels: int = 64           # C per degree
    l_max: int = 2               # L
    m_max: Optional[int] = None  # orders kept in the SO(2) maps (None = L)
    layers: int = 3              # message-passing layers
    n_basis: int = 8             # Chebyshev functions of the edge embedding
    radial_hidden: int = 64      # width of the edge embedding e_ij (and of the attention net)
    type_dim: int = 32           # element embedding t of the edges and of h^0
    heads: int = 4               # attention heads (C % heads == 0)
    ffn_mult: int = 4            # hidden width of the feed-forward net: ffn_mult x C
    products: bool = True        # Gaunt products h^l1 ⊗ h^l2 → l3 in the update
    cutoff: Optional[float] = None   # None = the model's angular cutoff

    @classmethod
    def from_dict(cls, d: Dict) -> "XConfig":
        unknown = set(d) - {f.name for f in dataclasses.fields(cls)}
        if unknown:
            raise ValueError(f"xnet: unknown keys {sorted(unknown)}")
        return cls(**d)

    @property
    def orders(self) -> int:
        return self.l_max if self.m_max is None else self.m_max

    def validate(self, rc_max: float):
        if self.channels < 1 or self.layers < 1 or self.n_basis < 1 or self.radial_hidden < 1:
            raise ValueError("xnet: channels, layers, n_basis and radial_hidden must be >= 1")
        if self.l_max < 1:
            raise ValueError("xnet: l_max >= 1")
        if not 0 <= self.orders <= self.l_max:
            raise ValueError("xnet: 0 <= m_max <= l_max")
        if self.heads < 1 or self.channels % self.heads:
            raise ValueError("xnet: heads >= 1 dividing channels")
        if self.ffn_mult < 1 or self.type_dim < 1:
            raise ValueError("xnet: ffn_mult and type_dim >= 1")
        if self.cutoff is not None and not 0 < self.cutoff <= rc_max:
            raise ValueError(f"xnet: 0 < cutoff <= the angular cutoff ({rc_max})")


def product_paths(l_max: int):
    """(l1, l2, l3) with l1 <= l2, all <= l_max, coupled with natural parity."""
    return [(l1, l2, l3) for l1 in range(l_max + 1) for l2 in range(l1, l_max + 1)
            for l3 in range(l_max + 1) if is_coupled(l1, l2, l3)]


def _rows(x: torch.Tensor, rows: List[int]) -> torch.Tensor:
    """x[:, rows] by static slices."""
    return torch.cat([x[:, r:r + 1] for r in rows], dim=1)


def _rms(h: List[torch.Tensor], scale: torch.Tensor, eps: float = 1e-6) -> List[torch.Tensor]:
    """The blocks h^l divided by one per-atom RMS over all degrees (the mean
    over degrees of each block's mean square over orders and channels), times
    per-degree, per-channel scales. One norm for all degrees: a block that
    vanishes by symmetry (odd l at an inversion centre) stays near zero
    instead of being blown up to unit size."""
    ms = sum((x * x).mean(dim=(1, 2)) for x in h) / len(h)
    inv = torch.rsqrt(ms + eps).view(-1, 1, 1)
    return [x * inv * scale[l] for l, x in enumerate(h)]


class XLayer(nn.Module):
    def __init__(self, xc: XConfig, dtype=torch.float32):
        super().__init__()
        C, L, M, H, E = xc.channels, xc.l_max, xc.orders, xc.radial_hidden, xc.type_dim
        self.C, self.L, self.M, self.heads = C, L, M, xc.heads
        kw = dict(dtype=dtype)
        self.rad1 = nn.Linear(xc.n_basis + 2 * E, H, **kw)
        self.rad2 = nn.Linear(H, (L + 1) * 2 * C, **kw)
        self.att1 = nn.Linear(H + 2 * C, H, **kw)
        self.att2 = nn.Linear(H, xc.heads, **kw)
        self.so2_0 = nn.Linear((L + 1) * 2 * C, (L + 1) * C, bias=False, **kw)
        self.so2_m = nn.ModuleList([nn.Linear((L - m + 1) * 2 * C, (L - m + 1) * C, bias=False, **kw)
                                    for m in range(1, M + 1)])
        self.mix = nn.ModuleList([nn.Linear(C, C, bias=(l == 0), **kw) for l in range(L + 1)])
        # row bookkeeping: the rotated features keep the orders |m| <= M of
        # every block (mirap/rotop.py); order m of block l sits at row
        # rc_l + min(l, M) + m. Static python lists and slices (no index
        # tensors): advanced indexing on the degree axis compiles to
        # run-dependent results
        rc = [kept_rows(l - 1, M) if l else 0 for l in range(L + 1)]
        row = lambda l, m: rc[l] + kept_orders(l, M) + m                  # noqa: E731
        rows = [[row(l, 0) for l in range(L + 1)]]
        order = [(l, 0) for l in range(L + 1)]
        for m in range(1, M + 1):
            ls = list(range(m, L + 1))
            rows.append([row(l, m) for l in ls] + [row(l, -m) for l in ls])
            order += [(l, m) for l in ls] + [(l, -m) for l in ls]
        pos = {lm: i for i, lm in enumerate(order)}
        self.rows = rows
        self.back = [pos[(l, m)] for l in range(L + 1)
                     for m in range(-kept_orders(l, M), kept_orders(l, M) + 1)]
        self.paths = product_paths(L) if xc.products else []
        for i, (l1, l2, l3) in enumerate(self.paths):
            self.register_buffer(f"gaunt_{i}", gaunt_tensor(l1, l2, l3, dtype=dtype))
        # per-channel scales and product weights: names "xs_" (AdamW, not Muon)
        self.xs_prodw = nn.Parameter(torch.zeros(max(len(self.paths), 1), C, **kw))
        self.xs_pre = nn.Parameter(torch.ones(L + 1, C, **kw))
        self.xs_prod = nn.Parameter(torch.ones(L + 1, C, **kw))
        self.xs_norm = nn.Parameter(torch.ones(L + 1, C, **kw))
        F = xc.ffn_mult * C
        self.ffn1 = nn.Linear(C, F, **kw)
        self.ffn2 = nn.Linear(F, C, **kw)
        self.gate = nn.Linear(F, L * C, **kw)
        self.vec = nn.ModuleList([nn.Linear(C, C, bias=False, **kw) for _ in range(L)])
        # MD: compute the messages again in the backward instead of keeping the
        # per-edge tensors (XNet.recompute); the fused edge operations of
        # mirap/xfused.py (XNet.fused)
        self.recompute = False
        self.fused = False
        self.hessian = True
        # the residual outputs start at zero: the layer starts as the identity
        with torch.no_grad():
            for lin in list(self.mix) + [self.ffn2] + list(self.vec):
                lin.weight.zero_()
                if lin.bias is not None:
                    lin.bias.zero_()

    def forward(self, h: List[torch.Tensor], emb, pi, pj, f, fc, D, tb, inv_norm):
        C, L = self.C, self.L
        N = h[0].shape[0]
        act = nn.functional.silu
        # pre-norm: every sub-layer reads RMS-normalised features, so a layer's
        # update does not grow with the residual stream
        n = _rms(h, self.xs_pre)
        if self.recompute and torch.is_grad_enabled():
            # the per-edge tensors (most of the memory) are not kept for the
            # backward but computed again in it
            agg = checkpoint(self.messages, *n, emb, pi, pj, f, fc, D, tb, inv_norm, use_reentrant=False)
        else:
            agg = self.messages(*n, emb, pi, pj, f, fc, D, tb, inv_norm)
        out = []
        for l in range(L + 1):
            out.append(h[l] + self.mix[l](agg[:, l * l:(l + 1) * (l + 1)]))
        h = out
        if self.paths:
            n = _rms(h, self.xs_prod)
            add = [torch.zeros_like(x) for x in h]
            for i, (l1, l2, l3) in enumerate(self.paths):
                g = getattr(self, f"gaunt_{i}")
                add[l3] = add[l3] + torch.einsum("nac,nbc,abk->nkc", n[l1], n[l2], g) * self.xs_prodw[i]
            h = [x + a for x, a in zip(h, add)]
        n = _rms(h, self.xs_norm)
        hid = act(self.ffn1(n[0][:, 0]))
        g = torch.sigmoid(self.gate(hid)).view(N, L, C)
        new = [h[0] + self.ffn2(hid).unsqueeze(1)]
        for l in range(1, L + 1):
            new.append(h[l] + self.vec[l - 1](n[l]) * g[:, l - 1].unsqueeze(1))
        return new

    def messages(self, *args):
        """The summed messages (N, (L+1)^2, C) of the normalised features
        n^0 .. n^L (the first L+1 arguments): edge embedding, attention, the
        SO(2) convolution and the sum over the neighbours."""
        C, L, M = self.C, self.L, self.M
        n, (emb, pi, pj, f, fc, D, tb, inv_norm) = list(args[:L + 1]), args[L + 1:]
        P, N = pi.shape[0], n[0].shape[0]
        act = nn.functional.silu
        eh = act(self.rad1(torch.cat([f, emb.index_select(0, pi), emb.index_select(0, pj)], -1)))
        gains = self.rad2(eh).view(P, L + 1, 2 * C)
        s = n[0][:, 0, :]
        att = torch.sigmoid(self.att2(act(self.att1(
            torch.cat([eh, s.index_select(0, pi), s.index_select(0, pj)], -1)))))
        w = att.repeat_interleave(C // self.heads, dim=-1) * fc.unsqueeze(-1)
        if self.fused:
            return self._fused_messages(n, pi, pj, D, tb, gains, w) * inv_norm.view(N, 1, 1)
        w = w.unsqueeze(1)
        # the features of both ends, all degrees at once, in the edge frame
        # (D is block-diagonal over the degrees, stored packed)
        # (gathered per degree: one gather of the concatenated (N, nl, C) block
        # compiled to noisy, run-dependent results with Inductor)
        x = torch.cat([torch.cat([n[l].index_select(0, pj), n[l].index_select(0, pi)], dim=-1)
                       for l in range(L + 1)], dim=1)
        xr = rotate(D, x, False, L, M) * torch.cat(
            [gains[:, l:l + 1].expand(P, 2 * kept_orders(l, M) + 1, 2 * C) for l in range(L + 1)], dim=1)
        # SO(2) maps, one per order; +m and -m share the matrix
        # (flatten / unflatten, not reshape(P, -1): P may be 0, a structure without pairs)
        pieces = [self.so2_0(_rows(xr, self.rows[0]).flatten(1)).view(P, L + 1, C)]
        for m in range(1, M + 1):
            xm = _rows(xr, self.rows[m]).unflatten(1, (2, -1)).flatten(2)          # (P, 2, rows x 2C)
            pieces.append(self.so2_m[m - 1](xm).flatten(1).unflatten(1, (-1, C)))
        yy = torch.cat(pieces, dim=1)
        y = _rows(yy, self.back)                                      # (P, kept rows, C)
        msg = rotate(D, y, True, L, M) * w                            # Dᵀ: back to the lab frame
        return msg.new_zeros(N, msg.shape[1], C).index_add(0, pi, msg) * inv_norm.view(N, 1, 1)

    def _fused_messages(self, n, pi, pj, D, tb, gains, w):
        """The SO(2) convolution with the fused edge operations: the rotated,
        scaled features come in the order layout, so the input of each map is
        a block of them (+m and -m: two products with the same matrix). The
        blocks are a split (its backward is one concatenation; slices would
        each add a zero-filled full-size gradient)."""
        C, L, M = self.C, self.L, self.M
        P, N = pi.shape[0], n[0].shape[0]
        o = gather_rotate(torch.cat(n, dim=1), pi, pj, D, gains, tb, self.hessian, L, M)    # (P, rows, 2C)
        parts = torch.split(o, [L + 1] + [L - m + 1 for m in range(1, M + 1) for _ in range(2)], dim=1)
        pieces = [self.so2_0(parts[0].flatten(1)).view(P, L + 1, C)]
        for t, part in enumerate(parts[1:]):
            pieces.append(self.so2_m[t // 2](part.flatten(1)).unflatten(1, (-1, C)))
        return rotate_scatter(torch.cat(pieces, dim=1), D, w, pi, tb, self.hessian, N, L, M)


class XNet(nn.Module):
    """The MIRAP-X stack on the angular pair list; ``forward`` returns the
    (N, C) per-atom scalar features for the fitting net."""

    def __init__(self, num_types: int, d_q: int, xc: XConfig, rc: float, dtype=torch.float32,
                 takeover: Optional[Tuple[torch.Tensor, torch.Tensor]] = None):
        """``takeover``: the (T, T) r_in, r_out of the ZBL takeover windows of
        the edges (mirap.takeover), or None."""
        super().__init__()
        self.xc = xc
        C, L, E = xc.channels, xc.l_max, xc.type_dim
        self.rc = float(rc)
        self.has_takeover = takeover is not None
        if self.has_takeover:
            self.register_buffer("takeover_rin_pair", takeover[0].to(dtype), persistent=False)
            self.register_buffer("takeover_rout_pair", takeover[1].to(dtype), persistent=False)
        self.type_emb = nn.Parameter(torch.randn(num_types, E, dtype=dtype))
        self.init0 = nn.Linear(d_q + E, C, dtype=dtype)
        self.layers = nn.ModuleList([XLayer(xc, dtype) for _ in range(xc.layers)])
        self.xs_out = nn.Parameter(torch.ones(L + 1, C, dtype=dtype))
        self.out_dim = C
        prepare_wigner(L)

    def forward(self, q, types, rij, pi, pj, exchange=None):
        """``exchange``: see :meth:`mirap.model.MIRAPModel.forward` (the
        features of every layer but the last go to the ghost copies)."""
        xc = self.xc
        C, L = xc.channels, xc.l_max
        N = types.shape[0]
        r_true = torch.linalg.vector_norm(rij, dim=-1)
        r = r_true
        if self.has_takeover:                  # (f, the attention weights and the norm see the frozen distance)
            r = _takeover.clamp(r_true, types, pi, pj, self.takeover_rin_pair, self.takeover_rout_pair)
        fc = envelope(r, self.rc)
        f = chebyshev(r, self.rc, xc.n_basis) * fc.unsqueeze(-1)
        blocks = wigner_blocks(edge_frames(rij / r_true.unsqueeze(-1)), L)
        D = pack(blocks, xc.orders)
        # the fused operations project their gradients with respect to D onto the
        # rotations' tangent space at D (mirap/xfused.py); the basis follows the
        # edges, so second derivatives with respect to the positions stay exact
        # (XNet.fused(hessian=False): the basis a constant, as training needs)
        tb = tangent_basis(blocks, xc.orders) if self.layers[0].fused else D.new_empty(0)
        inv_norm = torch.rsqrt(fc.new_zeros(N).index_add(0, pi, fc * fc) + 0.25)
        emb = self.type_emb.index_select(0, types)
        h = [self.init0(torch.cat([q, emb], -1)).unsqueeze(1)]
        h += [q.new_zeros(N, 2 * l + 1, C) for l in range(1, L + 1)]
        for k, layer in enumerate(self.layers):
            h = layer(h, emb, pi, pj, f, fc, D, tb, inv_norm)
            if exchange is not None and k + 1 < len(self.layers):
                x = exchange(torch.cat([b.reshape(N, -1) for b in h], dim=1))
                h = [b.reshape(N, 2 * l + 1, C) for l, b in
                     enumerate(torch.split(x, [(2 * l + 1) * C for l in range(L + 1)], dim=1))]
        # the energy reads the scalars only (a norm of an l > 0 block is not
        # smooth where the block vanishes)
        return _rms(h, self.xs_out)[0][:, 0]

    def recompute(self, on: bool = True):
        """Compute every layer's messages again in the backward instead of
        keeping their per-edge tensors: about half the memory for energies
        and forces, at the cost of a second forward of the messages (MD; the
        same values)."""
        for layer in self.layers:
            layer.recompute = on
        return self

    def fused(self, on: bool = True, hessian: bool = True):
        """The messages through the fused edge operations of mirap/xfused.py
        (no per-edge copies of the rotated features; the same energies,
        forces, virials, force-loss gradients and second derivatives with
        respect to the positions up to rounding). ``hessian=False`` skips
        the work only the last of these need (training)."""
        for layer in self.layers:
            layer.fused = on
            layer.hessian = hessian
        return self
