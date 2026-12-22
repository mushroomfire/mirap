# Copyright 2025 Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""
Magnetic moments as an input of the local descriptor (``spin`` in the model
section): E(positions, moments), with the magnetic force -dE/dm_i of every
atom.

The moment m_i (a vector, Bohr magneton) dresses the moments of the
neighbourhood, with radial functions of their own (Φ^s, the form of
mirap/model.py):

    B^{l,a}_{c m}(i) = Σ_j Φ^s_c(r_ij) Y_lm(r̂_ij) m_j^a        a = x, y, z
    Q^{ab}_c(i)      = Σ_j Φ^s_c(r_ij) m_j^a m_j^b

divided by the coordination normalisers of the geometric moments. Without
spin-orbit coupling the energy does not change when all moments are rotated
(or reversed) and the atoms are not, so every feature contracts the index a
on its own and the orders m on their own:

- |m_i|², |m_i|⁴                              the size of the moment
- m_i · B⁰_c                                  exchange, Σ_j J(r_ij) m_i·m_j
- B⁰_c · B⁰_c'                                the neighbours' order around i
- Σ_j |m_j|² Φ (the trace of Q), m_i Q_c m_i  the neighbours' sizes; biquadratic
- Σ_{m,a} B^l_c B^l_c'                        Σ_jk m_j·m_k P_l(cos θ_jik)
- b^l_c · b^l_c', b^l_c · A^l_c'  with b^l = Σ_a m_i^a B^{l,a}
                                              exchange that depends on the bond
                                              angles and on the geometry

The features are polynomials of the moments, even in them all together; they
follow the geometric ones in the descriptor. With all moments zero they are
zero and the model is one of the geometry only.
"""

import dataclasses
import math
from typing import Dict, List, Optional, Sequence

import torch
from torch import nn

_SQ2 = math.sqrt(2.0)


@dataclasses.dataclass
class SpinConfig:
    # channels of the spin moments of degree 0, 1, ...: degree 0 within
    # cutoff_radial, the others (their number shared: W_l <= W_1) within
    # cutoff_angular
    widths: List[int] = dataclasses.field(default_factory=lambda: [8, 4, 3])
    quadrupole: int = 2                       # channels of Q (0: without)
    # leading channels of the geometric moments A^l the b^l are contracted with
    geometry: int = 4
    # the moments of the neighbours within this distance only (Å; None: the
    # model's cutoffs). Small cells do not tell a far neighbour from the
    # periodic image of a near one: shorter than the distance at which the
    # images of the training cells begin
    cutoff: Optional[float] = None

    @classmethod
    def from_dict(cls, d: Dict) -> "SpinConfig":
        unknown = set(d) - {f.name for f in dataclasses.fields(cls)}
        if unknown:
            raise ValueError(f"unknown spin keys: {sorted(unknown)}")
        return cls(**d)

    def validate(self, widths: Sequence[int]):
        """``widths``: those of the model's geometric moments."""
        w = self.widths
        if not w or min(w) < 1:
            raise ValueError("spin: widths needs a positive number of channels per degree")
        if len(w) > len(widths):
            raise ValueError(f"spin: degrees up to {len(w) - 1}, the model's end at {len(widths) - 1}")
        if any(x > w[1] for x in w[2:]):
            raise ValueError("spin: the degrees above 0 share their radial functions: W_l <= W_1")
        if self.quadrupole < 0 or self.geometry < 0:
            raise ValueError("spin: quadrupole and geometry are numbers of channels (0: none)")
        if self.cutoff is not None and not self.cutoff > 0:
            raise ValueError("spin: cutoff is a distance in Å (or left out: the model's cutoffs)")


def quadratic(m: torch.Tensor) -> torch.Tensor:
    """(..., 6) products m^a m^b: xx yy zz and √2 (yz xz xy), so that the dot
    product of two of them is (m·n)²."""
    x, y, z = m.unbind(-1)
    return torch.stack([x * x, y * y, z * z, _SQ2 * y * z, _SQ2 * x * z, _SQ2 * x * y], dim=-1)


class SpinMoments(nn.Module):
    """The pair terms and the features of the spin moments. The radial
    functions are the model's (tags ``spr`` on the radial list: degree 0, then
    Q; ``spa`` on the angular list)."""

    def __init__(self, sc: SpinConfig, widths: Sequence[int], dtype=torch.float32):
        super().__init__()
        sc.validate(widths)
        self.sc = sc
        self.widths = list(sc.widths)
        self.l_max = len(self.widths) - 1
        self.wq = sc.quadrupole
        # the largest |m| of every element in the training data (kept in the checkpoint), or
        # None: not known
        self.range: Optional[List[float]] = None
        self.geometry = [0] + [min(sc.geometry, widths[l]) for l in range(1, self.l_max + 1)]
        for l, w in enumerate(self.widths):
            row, col = torch.triu_indices(w, w)
            self.register_buffer(f"row_{l}", row, persistent=False)
            self.register_buffer(f"col_{l}", col, persistent=False)
            self.register_buffer(f"scale_{l}", torch.where(row == col, 1.0, torch.tensor(_SQ2, dtype=torch.float64)).to(dtype),
                                 persistent=False)

    def within(self, rc):
        """The cutoff of the spin moments on a pair list of cutoff ``rc`` (a
        float or per pair)."""
        c = self.sc.cutoff
        if c is None:
            return rc
        return torch.clamp(rc, max=c) if torch.is_tensor(rc) else min(rc, c)

    @property
    def radial_channels(self) -> int:
        return self.widths[0] + self.wq

    @property
    def angular_channels(self) -> int:
        return self.widths[1] if self.l_max else 0

    def dim(self) -> int:
        tri = [w * (w + 1) // 2 for w in self.widths]
        return (2 + self.widths[0] + tri[0] + 2 * self.wq
                + sum(2 * tri[l] + self.widths[l] * self.geometry[l] for l in range(1, self.l_max + 1)))

    def pair_terms(self, amp_r, mj_r, amp_a, y, mj_a) -> Dict[str, torch.Tensor]:
        """Per-pair terms of the sums: ``spin_r`` (P, 3 W_0 + 6 W_q) on the
        radial list, ``spin_a`` (P, Σ_l 3 (2l+1) W_l) on the angular one.
        ``amp_*``: the radial functions, ``mj_*``: the neighbours' moments,
        ``y``: the harmonics of the angular pairs."""
        w0 = self.widths[0]
        r = [(mj_r.unsqueeze(-1) * amp_r[:, :w0].unsqueeze(1)).flatten(1)]
        if self.wq:
            r.append((quadratic(mj_r).unsqueeze(-1) * amp_r[:, w0:].unsqueeze(1)).flatten(1))
        out = {"spin_r": torch.cat(r, dim=-1)}
        if self.l_max:
            a = []
            for l in range(1, self.l_max + 1):
                ym = (y[:, l * l:(l + 1) * (l + 1)].unsqueeze(-1) * mj_a.unsqueeze(1)).flatten(1)
                a.append((ym.unsqueeze(-1) * amp_a[:, :self.widths[l]].unsqueeze(1)).flatten(1))
            out["spin_a"] = torch.cat(a, dim=-1)
        return out

    def _gram(self, x, l: int) -> torch.Tensor:
        """Σ_k x_kc x_kc', c <= c' of (N, k, W_l)."""
        row, col = getattr(self, f"row_{l}"), getattr(self, f"col_{l}")
        return (x.index_select(2, row) * x.index_select(2, col)).sum(1) * getattr(self, f"scale_{l}")

    def features(self, m, sr, sa, blocks) -> torch.Tensor:
        """(N, dim) features from the moments ``m`` (N, 3), the normalised sums
        ``sr`` / ``sa`` of :meth:`pair_terms` and the geometric moments
        ``blocks`` (degree l: (N, 2l+1, W_l))."""
        n, w0 = m.shape[0], self.widths[0]
        m2 = (m * m).sum(-1, keepdim=True)
        b0 = sr[:, :3 * w0].view(n, 3, w0)
        out = [m2, m2 * m2, (m.unsqueeze(-1) * b0).sum(1), self._gram(b0, 0)]
        if self.wq:
            q = sr[:, 3 * w0:].view(n, 6, self.wq)
            out += [q[:, :3].sum(1), (quadratic(m).unsqueeze(-1) * q).sum(1)]
        off = 0
        for l in range(1, self.l_max + 1):
            k, w = 2 * l + 1, self.widths[l]
            x = sa[:, off:off + 3 * k * w]
            off += 3 * k * w
            out.append(self._gram(x.view(n, 3 * k, w), l))
            b = (m.view(n, 1, 3, 1) * x.view(n, k, 3, w)).sum(2)                # (N, 2l+1, W_l)
            out.append(self._gram(b, l))
            g = self.geometry[l]
            if g:
                out.append((b.unsqueeze(-1) * blocks[l][:, :, :g].unsqueeze(2)).sum(1).flatten(1))
        return torch.cat(out, dim=-1)
