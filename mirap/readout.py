# Copyright 2025 Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""
Invariant readout of degree-wise atomic moments.

Input: one block per degree, ``X[l]`` of shape ``(N, 2l+1, W_l)`` — the
moments ``A_{c l m}`` of N atoms with ``W_l`` radial channels (``X[0]`` has
shape ``(N, 1, W_0)``). Output: ``(N, D)`` rotation- and reflection-invariant
features. Everything here is atom-local; no neighbour list is touched.

Correlation orders produced (ν = number of moment factors):

- ν = 1  scalars       ``X[0]``                                    W_0
- ν = 2  channel Gram  ``G^l_{cc'} = Σ_m X̃_lmc X̃_lmc'``, c <= c'   W_l(W_l+1)/2
- ν = 3  bispectrum    ``Σ G^{l1l2l3} P_l1 P_l2 P_l3`` over even triples,
                       on low-rank probes ``P_l = X̃_l V_l`` (K_l columns)
- ν = 4  coupled norm  ``|w|^2`` with ``w = (P_l1 ⊗ P_l2)_L`` — an
                       equivariant intermediate

Same-channel blocks, cheap in D:

- ν = 2  diagonal Gram       ``Σ_m X̃_lmc^2``                     W_l
- ν = 3  same-channel triple ``Σ G^{l1l2l3} X̃_l1 c X̃_l2 c X̃_l3 c`` min W

``X̃_l = X_l + X_l M_l`` is a learned residual channel mix (zero-initialised).

Only the independent entries of symmetric contractions are emitted; an entry
that stands for an orbit of k equal entries is scaled by sqrt(k), so the
feature vector is isometric to the full tensor.
"""

import itertools
import math
from typing import Dict, List, Optional, Sequence, Tuple

import torch
from torch import nn

from .coupling import Triple, even_triples, gaunt_tensor, is_coupled


def _sym_entries(ranks: Sequence[int], equal: Sequence[Tuple[int, ...]]):
    """Independent index tuples of a tensor with axis ranks ``ranks`` that is
    symmetric within each group of axes in ``equal``; returns
    ``(flat_index, sqrt_multiplicity)``."""
    idx, scale = [], []
    for e in itertools.product(*(range(r) for r in ranks)):
        if any(tuple(e[a] for a in grp) != tuple(sorted(e[a] for a in grp))
               for grp in equal):
            continue
        mult = 1
        for grp in equal:
            vals = [e[a] for a in grp]
            m = math.factorial(len(vals))
            for v in set(vals):
                m //= math.factorial(vals.count(v))
            mult *= m
        flat = 0
        for a, r in zip(e, ranks):
            flat = flat * r + a
        idx.append(flat)
        scale.append(math.sqrt(mult))
    return idx, scale


def _nonzeros(g: torch.Tensor):
    """Per-axis indices and values of the nonzero entries of a Gaunt tensor."""
    nz = (g.abs() > 1e-12).nonzero()
    return nz.unbind(1), g[tuple(nz.T)]


def _unflatten(flat: torch.Tensor, ranks: Sequence[int]) -> List[torch.Tensor]:
    """Row-major flat indices of a tensor with axis sizes ``ranks`` -> one
    index tensor per axis."""
    out = []
    for r in reversed(ranks):
        out.append(flat % r)
        flat = flat // r
    return out[::-1]


def _flat_gather(m: torch.Tensor, a: torch.Tensor, k: int) -> torch.Tensor:
    """(nnz, F) column indices into a flattened ``(2l+1, K)`` block: order
    ``m`` of each nonzero, channel ``a`` of each output."""
    return m.unsqueeze(1) * k + a.unsqueeze(0)


def _take(x: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """``x[:, idx]`` for an index table ``idx`` of any shape, as
    ``index_select``: eager autograd then accumulates the gradient with
    ``index_add`` instead of the sort-based ``index_put`` of indexing."""
    return x.index_select(1, idx.reshape(-1)).view(x.shape[0], *idx.shape)


def _equal_axes(degrees: Sequence[int]) -> List[Tuple[int, ...]]:
    groups: Dict[int, List[int]] = {}
    for a, l in enumerate(degrees):
        groups.setdefault(l, []).append(a)
    return [tuple(g) for g in groups.values() if len(g) > 1]


class Readout(nn.Module):
    """Configurable invariant readout.

    Parameters
    ----------
    widths : channel widths ``W_l`` for ``l = 0..l_max``.
    probe_ranks : ``K_l`` for ``l = 1..l_max`` (``None`` → ``K_l = W_l``).
    gram_degrees : degrees that emit a channel Gram (default all ``l >= 1``
        not in ``diag_degrees``).
    triples : degree triples for ν = 3 (default every even triple).
    couplings : ``(l1, l2, L)`` paths for ν = 4 (default ``[(2, 1, 1)]`` when
        ``l_max >= 2``).
    diag_degrees : degrees that emit only the diagonal of the Gram (a degree
        must not be in both ``gram_degrees`` and ``diag_degrees``).
    diag_triples : degree triples contracted channel by channel.
    """

    def __init__(self, widths: Sequence[int],
                 probe_ranks: Optional[Sequence[int]] = None,
                 gram_degrees: Optional[Sequence[int]] = None,
                 triples: Optional[Sequence[Triple]] = None,
                 couplings: Optional[Sequence[Triple]] = None,
                 diag_degrees: Sequence[int] = (),
                 diag_triples: Sequence[Triple] = (),
                 dtype=torch.float32):
        super().__init__()
        self.widths = [int(w) for w in widths]
        self.l_max = len(self.widths) - 1
        L = self.l_max
        if probe_ranks is None:
            probe_ranks = self.widths[1:]
        self.ranks = [0] + [int(k) for k in probe_ranks]
        if len(self.ranks) != L + 1:
            raise ValueError("probe_ranks needs one entry per degree 1..l_max")
        self.gram_degrees = ([l for l in range(1, L + 1) if l not in diag_degrees]
                             if gram_degrees is None else list(gram_degrees))
        self.triples = (even_triples(L) if triples is None
                        else [tuple(t) for t in triples])
        if couplings is None:
            couplings = [(2, 1, 1)] if L >= 2 else []
        self.couplings = [tuple(c) for c in couplings]
        self.diag_degrees = list(diag_degrees)
        self.diag_triples = [tuple(t) for t in diag_triples]
        if set(self.diag_degrees) & set(self.gram_degrees):
            raise ValueError("a degree is in both gram_degrees and diag_degrees")
        for t in self.triples + self.couplings + self.diag_triples:
            if not is_coupled(*t):
                raise ValueError(f"path {t} does not couple")

        # Learned parameters.
        self.mix = nn.ParameterList(
            [nn.Parameter(torch.zeros(w, w, dtype=dtype)) if l > 0
             else nn.Parameter(torch.zeros(0, dtype=dtype), requires_grad=False)
             for l, w in enumerate(self.widths)])
        self.probe = nn.ParameterList()
        for l in range(L + 1):
            w, k = self.widths[l], self.ranks[l]
            if l == 0 or k == w:
                self.probe.append(nn.Parameter(torch.zeros(0, dtype=dtype),
                                               requires_grad=False))
                continue
            q, r = torch.linalg.qr(torch.randn(w, k, dtype=torch.float64))
            q = q * torch.sign(torch.diagonal(r))[None, :]
            self.probe.append(nn.Parameter(q.to(dtype)))
        # Fixed tables. Every contraction is written as gathers of the
        # nonzero Gaunt entries, a product and a sum over them, which the
        # compiler fuses into one kernel per family (a batched GEMM over
        # atoms with 3x3..9x9 matrices, as einsum would emit, is several
        # times slower on a GPU). The gathers are index_select, not indexing
        # (see _take).
        def buf(name, t):
            return (self.register_buffer(name, t, persistent=False))
        for l in self.gram_degrees:
            w = self.widths[l]
            row, col = torch.triu_indices(w, w)
            buf(f"gram_row_{l}", row)
            buf(f"gram_col_{l}", col)
            buf(f"gram_scale_{l}", torch.where(row == col, 1.0, math.sqrt(2.0)).to(dtype))
        self._n3 = {}
        for t in self.triples:
            name = "".join(map(str, t))
            ks = [self.ranks[l] for l in t]
            idx, sc = _sym_entries(ks, _equal_axes(t))
            (i, j, k), g = _nonzeros(gaunt_tensor(*t, dtype=dtype))
            ent = _unflatten(torch.tensor(idx), ks)            # a, b, c per output
            buf(f"t3_i_{name}", _flat_gather(i, ent[0], ks[0]))
            buf(f"t3_j_{name}", _flat_gather(j, ent[1], ks[1]))
            buf(f"t3_k_{name}", _flat_gather(k, ent[2], ks[2]))
            buf(f"t3_g_{name}", g.unsqueeze(-1))
            buf(f"t3_scale_{name}", torch.tensor(sc, dtype=dtype))
            self._n3[name] = len(idx)
        for t in self.diag_triples:
            name = "".join(map(str, t))
            (i, j, k), g = _nonzeros(gaunt_tensor(*t, dtype=dtype))
            buf(f"gd_i_{name}", i)
            buf(f"gd_j_{name}", j)
            buf(f"gd_k_{name}", k)
            buf(f"gd_g_{name}", g.view(1, -1, 1))
        self._n4 = {}
        for c in self.couplings:
            name = "".join(map(str, c))
            ks = [self.ranks[c[0]], self.ranks[c[1]]]
            eq = [(0, 1)] if c[0] == c[1] else []
            # Norms of an equivariant, not entries of a symmetric tensor:
            # only the orbit representative is kept, unscaled.
            idx, _ = _sym_entries(ks, eq)
            (i, j, k), g = _nonzeros(gaunt_tensor(*c, dtype=dtype))
            ent = _unflatten(torch.tensor(idx), ks)
            for m in range(2 * c[2] + 1):                      # one output order at a time
                s = k == m
                buf(f"c4_i_{name}_{m}", _flat_gather(i[s], ent[0], ks[0]))
                buf(f"c4_j_{name}_{m}", _flat_gather(j[s], ent[1], ks[1]))
                buf(f"c4_g_{name}_{m}", g[s].unsqueeze(-1))
            self._n4[name] = len(idx)

    # ------------------------------------------------------------------
    def dim(self) -> int:
        d = self.widths[0]
        d += sum(self.widths[l] * (self.widths[l] + 1) // 2
                 for l in self.gram_degrees)
        d += sum(self._n3.values())
        d += sum(self._n4.values())
        d += sum(self.widths[l] for l in self.diag_degrees)
        d += sum(min(self.widths[l] for l in t) for t in self.diag_triples)
        return d

    def per_pair_state(self) -> int:
        """S = Σ_l W_l (2l+1): accumulators per atom filled by the edge scan."""
        return sum(w * (2 * l + 1) for l, w in enumerate(self.widths))

    # ------------------------------------------------------------------
    def forward(self, X: List[torch.Tensor]) -> torch.Tensor:
        n = X[0].shape[0]
        mixed = [X[0]]
        for l in range(1, self.l_max + 1):
            m = self.mix[l]
            mixed.append(X[l] + X[l] @ m if m.numel() else X[l])

        def B(s):
            return (getattr(self, s))

        def gram_blocks():
            out = []
            for l in self.gram_degrees:
                b = mixed[l]
                g = (b.index_select(2, B(f"gram_row_{l}"))
                     * b.index_select(2, B(f"gram_col_{l}"))).sum(1)
                out.append(g * B(f"gram_scale_{l}"))
            return out

        probes = [None]
        for l in range(1, self.l_max + 1):
            v = self.probe[l]
            probes.append(mixed[l] @ v if v.numel() else mixed[l])
        x0 = X[0][:, 0, :]
        grams = gram_blocks()

        flat = [None] + [p.reshape(n, -1) for p in probes[1:]]   # (N, (2l+1) K_l)
        feats = [x0] + grams
        for t in self.triples:
            name = "".join(map(str, t))
            prod = (_take(flat[t[0]], B(f"t3_i_{name}")) * _take(flat[t[1]], B(f"t3_j_{name}"))
                    * _take(flat[t[2]], B(f"t3_k_{name}")))            # (N, nnz, F)
            feats.append((prod * B(f"t3_g_{name}")).sum(1) * B(f"t3_scale_{name}"))
        for c in self.couplings:
            name = "".join(map(str, c))
            nrm = 0.0
            for m in range(2 * c[2] + 1):
                w = (_take(flat[c[0]], B(f"c4_i_{name}_{m}"))
                     * _take(flat[c[1]], B(f"c4_j_{name}_{m}"))
                     * B(f"c4_g_{name}_{m}")).sum(1)                    # (N, F)
                nrm = nrm + w * w
            feats.append(nrm)
        feats += [(mixed[l] * mixed[l]).sum(1) for l in self.diag_degrees]
        for t in self.diag_triples:
            c = min(self.widths[l] for l in t)
            name = "".join(map(str, t))
            prod = (mixed[t[0]][:, :, :c].index_select(1, B(f"gd_i_{name}"))
                    * mixed[t[1]][:, :, :c].index_select(1, B(f"gd_j_{name}"))
                    * mixed[t[2]][:, :, :c].index_select(1, B(f"gd_k_{name}")))  # (N, nnz, c)
            feats.append((prod * B(f"gd_g_{name}")).sum(1))
        return torch.cat(feats, dim=-1)
