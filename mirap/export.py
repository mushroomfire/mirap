# Copyright 2025 Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""
Export a trained MIRAP model to the text file read by the MD kernels
(``pair_style mirap/kk``; MDAPY's calculator ``MIRAP``), and a reference
evaluator of that file.

**Compression.** Every radial amplitude of a trained model is, per neighbour
element b, a fixed Chebyshev expansion

    Φ^b_c(r) = χ(r) Σ_k C^b_{kc} f_k(r),   f_k = ½ (T_k(y) + 1),

because the film map is linear in the basis and f_0 ≡ 1 absorbs the β χ
term: C_{kc} = (1 + γ_c) W_{kc} + Σ_μ U_{cμ} V_{kμ} + δ_{k0} β_c. So the
kernel needs coefficient tables only; the film parameters (shared map, modes,
modulation) never reach it. The file stores them per element pair (a, b),
with the same entries for every centre a.

**Shared fitting net.** [q, e_t] W_1 + b_1 = q W_1q + (e_t W_1e + b_1): the
element embedding folds into a per-element first-layer bias.

**Readout.** Written as an ordered list of feature blocks with explicit
index tables (the nonzero Gaunt entries), so the kernel never computes
coupling coefficients and the feature order matches training exactly.

File format (whitespace separated; one keyword per line, then its numbers):

    mirap 4
    types T name_1 .. name_T
    cutoff rc_R rc_A                      (or: cutoff_per_type T rR_1 rA_1 ..)
    basis K                               radial and angular Chebyshev size
    widths L+1 W_0 .. W_L
    coef_rad  T*T*K*W_0 numbers           [a][b][k][c]
    coef_ang  T*T*K*W_1 numbers           [a][b][k][c]; degree l uses the channels c < W_l
    mix l W  + W*W numbers                (l = 1..L; X~ = X + X M, M[c][c'])
    probe l W K  + W*K numbers            (K == W: identity, no numbers)
    features n_blocks
      scalar W_0
      gram l n              + n rows: c1 c2 scale
      triple l1 l2 l3 nnz F + nnz rows: i j k g  + F rows: a b c scale
      coupling l1 l2 L F    + F rows: a b  + for m = 0..2L: nnz_m + rows i j g
      diag l W
      diag_triple l1 l2 l3 C nnz + nnz rows: i j k g
      norm                  (2 features: s_0, s_A)
    descriptor D
    q_mean D numbers
    q_inv_std D numbers
    fitting n_layers H_1 .. H_n           SiLU, one net for all elements
      W_1 (D*H_1, [in][out]), b_1 per element (T*H_1), further layers W b,
      w_out per element (T*H_n), e_ref (T)
    linear T*D numbers                    (optional) the linear term of the readout,
                                          E_i += w_t · x_i, per element [t][d] (D: the
                                          net's input without the element embedding)
    zbl T*T*12 numbers                    (optional) per pair [a][b]: K_C Z_a Z_b,
                                          1/screening length, r_inner, r_outer,
                                          a_1 b_1 .. a_4 b_4; on the angular pairs
    takeover T*T*2 numbers                (optional, after zbl) per pair [a][b]: r_in, r_out
                                          of the ZBL takeover (mirap/takeover.py): every
                                          radial function of the pair (radial, angular,
                                          message edges; envelope and basis) at r_eff = r
                                          from r_out on, r_out - w q(t) below, q(t) = t - t³
                                          + t⁴/2, t = min((r_out - r) / w, 1), w = (r_out -
                                          r_in) / 2; directions and ZBL at the true r
    end

**Composition experts** (MoLE, ``mirap/mole.py``): a model exported without a
composition keeps its experts. A line before ``fitting``

    experts K n l_1 .. l_n                the hidden layers l (0-based) with K experts

makes each of these layers K blocks (W, b) in the order of the experts (for
layer 0: W_1 and its per-element bias), and the gate follows ``linear``:

    gate E H_g  + T*E + E*H_g + H_g + H_g*K + K numbers
                                          embedding e_t, then w1 b1 w2 b2 of
                                          α = softmax(silu(c̄ w1 + b1) w2 + b2), c̄ = Σ_t c_t e_t

with c the element fractions of the simulated structure. W = Σ_k α_k W_k and
b = Σ_k α_k b_k (:func:`merge_experts`) give the plain net of a composition.

The envelope is the cosine one, χ(r) = ½ (cos(π r / r_c) + 1), with the
angular amplitudes χ Σ_k C_kc f_k. The moments are normalised by the
coordination, A_0 / sqrt(Σ_j χ² + 1/4) (radial list) and X / sqrt(Σ_j χ² + 1/4)
(angular list). The header is ``mirap 5`` for models with magnetic moments and
``mirap 6`` for MIRAP-X (both below); any other is refused.

**Message-passing layers** (MIRAP-MP, ``mirap/mp.py``): a model with message
layers has them between ``q_inv_std`` and ``fitting``:

    message_layers n
    message t                             (t = 1..n, in order)
      cutoff r_M
      basis K
      widths L+1 W_0 .. W_L               degree l uses channels c < W_l of Φ and h
      coef T*T*K*W_r numbers              [a][b][k][c], W_r = max W_l: Φ^{ab}_c =
                                          χ Σ_k C^{ab}_kc f_k (the same entries for every pair)
      feature_net H k d_in                h = silu(x W_1 + b_t) W_2 (H > 0) or
                                          x W_1 + b_t (H = 0); x = [q̂, m̂^(1), ..]
                                          (the first d_in columns of the net's input)
      w1 d_in*n_1 numbers                 [in][out], n_1 = H (or k)
      b1 T*n_1 numbers                    per element
      w2 H*k numbers                      (H > 0 only)
      mix / probe / features              the readout of the moments, as layer 1
                                          (no ``norm`` block)
      descriptor D_t
      m_mean D_t numbers
      m_inv_std D_t numbers

The moments are A_i[c, lm] = s_i⁻¹ Σ_j Φ^{t_i t_j}_c(r_ij) Y_lm(r̂_ij) h_j[c]
(``A[c, 00]`` without the harmonic), s_i = sqrt(Σ_j χ² + 1/4), over the pairs
with r_ij < r_M; the
fitting net then reads [q̂, m̂^(1), .., m̂^(n)] (its W_1 has D + Σ D_t rows).

**Magnetic moments** (a model with ``spin``, mirap/spin.py): the header is
``mirap 5``, and the file has the keywords

    mirap 5                               instead of ``mirap 4``: moments are an input
    ..
    coef_ang ..
    spin S+1 W^s_0 .. W^s_S               channels of the spin moments of degree 0..S
    spin_quadrupole W_q                   channels of Q (0: none)
    spin_geometry G                       degree l >= 1 is contracted with G_l = min(G, W_l)
                                          channels of the geometric moments
    spin_cutoff r_s                       (Å) a pair's spin radial functions end at
                                          r^s_c = min(r_s, r_c), r_c the cutoff of its list
    coef_spin_rad T*T*K*(W^s_0+W_q)       [a][b][k][c]; radial list: degree 0, then Q
    coef_spin_ang T*T*K*W^s_1             [a][b][k][c]; angular list, degree l uses c < W^s_l
                                          (S >= 1 only)
    spin_range T numbers                  (optional) the largest |m| of every element in the
                                          training data (Bohr magneton); 0: it never had a
                                          moment there. Without the line: not known
    mix ..
    features n_blocks                     the last block (after norm):
      spin F                              the F features below, in this order

Input: the moment m_i (3 components, Bohr magneton) of every atom; output
besides the forces: -dE/dm_i (eV per Bohr magneton). With the amplitudes
Φ^s_c = χ(r; r^s_c) Σ_k C^{ab}_kc f_k(r; r^s_c) and the normalisers s_0, s_A of
the geometric moments (their own cutoffs, no spin),

    B_c[a]       = s_0⁻¹ Σ_j Φ^s_c m_j^a                   c < W^s_0, radial list
    Q_c[ab]      = s_0⁻¹ Σ_j Φ^s_(W^s_0 + c) m_j^a m_j^b    c < W_q, radial list
    B^l_c[M, a]  = s_A⁻¹ Σ_j Φ^s_c Y_lM(r̂) m_j^a           c < W^s_l, angular list
    b^l_c[M]     = Σ_a m_i^a B^l_c[M, a]

the F features are, with g(c, c') = 1 for c = c', √2 for c < c' (rows c, then
c' >= c):

    |m_i|², |m_i|⁴
    m_i · B_c                             c = 0..W^s_0-1
    g B_c · B_c'                          c <= c'
    Q_c[xx] + Q_c[yy] + Q_c[zz]           c = 0..W_q-1
    m_i^a Q_c[ab] m_i^b                   c = 0..W_q-1
    for l = 1..S:
      g Σ_{M,a} B^l_c[M, a] B^l_c'[M, a]  c <= c'
      g Σ_M b^l_c[M] b^l_c'[M]            c <= c'
      Σ_M b^l_c[M] A^l_c'[M]              c = 0..W^s_l-1, then c' = 0..G_l-1;
                                          A^l: the normalised moments before ``mix``

S <= L, W^s_l >= 1, W^s_l <= W^s_1 for l >= 2, W_q >= 0, G >= 0 (0: no b·A
features), r_s > 0. The harmonics are those of the geometric moments; with a
``takeover`` line the amplitudes see r_eff, as the other radial functions, and
the directions the true r. ``mirap 5`` always has the spin keywords and one
``spin F`` block, the last, with the F of its sizes; ``mirap 4`` has neither.
The numbers have 17 significant digits (``mirap 4``: 11). With message layers
the spin features are among their inputs, so -dE/dm reaches as far as the
forces do.

**MIRAP-X** (a model with ``xnet``, mirap/xnet.py): the header is ``mirap 6``, and
the equivariant layers stand between ``q_inv_std`` and ``experts`` / ``fitting``:

    equivariant C L M n K H h F           channels, degree, orders m <= M of the maps, layers,
                                          basis size, width of the edge embedding, attention
                                          heads, hidden width of the feed-forward net
    cutoff r_X                            of the angular pairs, those with r < r_X
    init W (C*D), b (T*C)                 h^0 = W q̂ + b_t
    paths n                               the products h^l1 ⊗ h^l2 -> l3, each a row
      l1 l2 l3 nnz, then nnz times a b k g
    layer k                               (k = 1..n) its numbers, in this order:
      radial W (H*K), b_i (T*H), b_j (T*H)          e = silu(W f + b_i[t_i] + b_j[t_j])
      gains W ((L+1)*2C*H), b ((L+1)*2C)            per degree and input channel
      attention W_e (H*H), W_i (H*C), W_j (H*C), b (H), then W (h*H), b (h)
                                                    α = σ(W silu(W_e e + W_i s_i + W_j s_j + b) + b')
      maps W_m, m = 0..M ((L+1-m)*C * (L+1-m)*2C)   one per order, on +m and on -m
      mix W_l, l = 0..L (C*C), b (C) of l = 0
      scales of the three norms, (L+1)*C each       before the messages, the products, the net
      product weights n*C
      net W_1 (F*C), b (F), W_2 (C*F), b (C), gate W (L*C*F), b (L*C)
      vectors W_l, l = 1..L (C*C)
    out (L+1)*C numbers                   the scales of the last norm

These matrices are [out][in]. The numbers have 17 significant digits, and the
element embedding is folded into the biases per element. The features h^l
(2l+1, C) of an atom start as h^0 and zeros. n = norm(h, a) divides all degrees
by one root mean square, (1/(L+1) Σ_l mean_{m,c} (h^l)² + 1e-6)^(1/2), and
multiplies degree l by a[l]. One layer, over the pairs with r < r_X:

    n = norm(h, a_1), s = n^0
    x^l = D^l [n^l_j, n^l_i] * gains[l]   in the frame of the edge (R r̂ = z,
                                          mirap/so2.py); the orders |m| <= M
    y_m = W_m x_m                         x_m: the rows l = |m|..L of order m, one after the
                                          other; +m and -m with the same matrix
    A^l_i = Σ_j χ α (D^l)ᵀ y^l / sqrt(Σ_j χ² + 1/4)     channel c: head c // (C/h)
    h^l += W_l A^l (+ b for l = 0)
    n = norm(h, a_2);  h^l3 += w_p Σ_ab g_abk n^l1_a n^l2_b     summed over the paths p
    n = norm(h, a_3);  u = silu(W_1 n^0 + b);  h^0 += W_2 u + b;
    h^l += σ(gate u)[l] W_l n^l           (l >= 1)

The fitting net then reads [q̂, norm(h, out)^0] (its W_1 has D + C rows). A
``takeover`` line acts on f and χ, not on the directions. ``mirap 6`` has
neither message layers nor magnetic moments.

**Compressed files.** A file name ending in ``.xz``, ``.gz`` or ``.bz2`` is
written and read compressed; ``pair_style mirap/kk`` reads such a file through
the decompressor of LAMMPS.
"""

import bz2
import dataclasses
import gzip
import json
import lzma
import math
import os
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from .common.constants import ZBL_PARA
from .coupling import gaunt_tensor
from .model import MIRAPModel
from .readout import _nonzeros, _sym_entries, _equal_axes, _unflatten


# ---------------------------------------------------------------------------
# Compression

def _fold_film(W, V, gam, bet, u, T: int) -> np.ndarray:
    """(T, T, K, W) per-pair coefficients of a film radial: shared map W
    (K, W), modes V (K, R), per-pair γ, β (T², W) and U (T², W, R)."""
    W, V, gam, bet, u = (x.double() for x in (W, V, gam, bet, u))
    C = (1.0 + gam).unsqueeze(1) * W.unsqueeze(0) + torch.einsum("pcr,kr->pkc", u, V)
    C[:, 0, :] += bet                                          # f_0 = 1 carries β χ
    return C.reshape(T, T, W.shape[0], -1).cpu().numpy()


@torch.no_grad()
def pair_coefficients(model: MIRAPModel, tag: str) -> np.ndarray:
    """(T, T, K, W) per-pair Chebyshev coefficients of the ``tag`` ("rad" /
    "ang") amplitudes, the film map folded in."""
    T = model.num_types
    W, V, gam, bet, u = (getattr(model, f"{p}_{tag}") for p in ("w", "v", "gamma", "beta", "u"))
    gam, bet, u = (model.pair_table(x).reshape(T * T, *x.shape[1:]) for x in (gam, bet, u))
    return _fold_film(W, V, gam, bet, u, T)


@torch.no_grad()
def message_coefficients(layer) -> np.ndarray:
    """(T, T, K, W_r) per-pair coefficients of a message layer's radial Φ:
    the one map of every pair (the file keeps per-pair tables)."""
    T = layer.num_types
    W = layer.w_mp.double().cpu().numpy()
    return np.broadcast_to(W, (T, T) + W.shape)


# ---------------------------------------------------------------------------
# Readout feature program

def _feature_blocks(model: MIRAPModel) -> List[Tuple]:
    spin = [] if model.spin is None else [("spin", model.spin.dim())]
    return _readout_blocks(model.readout, True) + spin


def _readout_blocks(ro, norm: bool) -> List[Tuple]:
    """The feature program of a :class:`Readout` (``norm``: the two
    coordination normalisers follow, as layer 1 has them)."""
    W, R = ro.widths, ro.ranks
    blocks = [("scalar", W[0])]
    for l in ro.gram_degrees:
        row, col = torch.triu_indices(W[l], W[l])
        sc = getattr(ro, f"gram_scale_{l}").double()
        blocks.append(("gram", l, [(int(a), int(b), float(s)) for a, b, s in zip(row, col, sc)]))
    for t in ro.triples:
        ks = [R[l] for l in t]
        idx, sc = _sym_entries(ks, _equal_axes(t))
        (i, j, k), g = _nonzeros(gaunt_tensor(*t, dtype=torch.float64))
        a, b, c = _unflatten(torch.tensor(idx), ks)
        blocks.append(("triple", t, list(zip(i.tolist(), j.tolist(), k.tolist(), g.tolist())),
                       list(zip(a.tolist(), b.tolist(), c.tolist(), sc))))
    for cp in ro.couplings:
        ks = [R[cp[0]], R[cp[1]]]
        eq = [(0, 1)] if cp[0] == cp[1] else []
        idx, _ = _sym_entries(ks, eq)
        (i, j, k), g = _nonzeros(gaunt_tensor(*cp, dtype=torch.float64))
        a, b = _unflatten(torch.tensor(idx), ks)
        per_m = [list(zip(i[k == m].tolist(), j[k == m].tolist(), g[k == m].tolist()))
                 for m in range(2 * cp[2] + 1)]
        blocks.append(("coupling", cp, list(zip(a.tolist(), b.tolist())), per_m))
    for l in ro.diag_degrees:
        blocks.append(("diag", l, W[l]))
    for t in ro.diag_triples:
        (i, j, k), g = _nonzeros(gaunt_tensor(*t, dtype=torch.float64))
        blocks.append(("diag_triple", t, min(W[l] for l in t),
                       list(zip(i.tolist(), j.tolist(), k.tolist(), g.tolist()))))
    if norm:
        blocks.append(("norm",))
    return blocks


# ---------------------------------------------------------------------------
# Writing

def _num(xs, digits: int = 11) -> str:
    return " ".join(f"{float(x):.{digits - 1}e}" for x in np.asarray(xs, dtype=np.float64).reshape(-1))


def _num17(xs) -> str:
    return _num(xs, 17)


def _write_readout(out: List[str], ro, W: Sequence[int], blocks: List[Tuple], num=_num):
    """The mix, probe and feature lines of a readout (``ro`` None: scalars
    only, a message layer with l_max 0)."""
    L = len(W) - 1
    for l in range(1, L + 1):
        m = ro.mix[l]
        mm = m.detach().double() if m.numel() else torch.zeros(W[l], W[l], dtype=torch.float64)
        out.append(f"mix {l} {W[l]} " + num(mm))
    for l in range(1, L + 1):
        v = ro.probe[l]
        if v.numel():
            out.append(f"probe {l} {W[l]} {ro.ranks[l]} " + num(v.detach()))
        else:
            out.append(f"probe {l} {W[l]} {W[l]}")
    out.append(f"features {len(blocks)}")
    for b in blocks:
        kind = b[0]
        if kind == "scalar":
            out.append(f"scalar {b[1]}")
        elif kind == "gram":
            out.append(f"gram {b[1]} {len(b[2])}")
            out += [f"{c1} {c2} {s:.17g}" for c1, c2, s in b[2]]
        elif kind == "triple":
            t = b[1]
            out.append(f"triple {t[0]} {t[1]} {t[2]} {len(b[2])} {len(b[3])}")
            out += [f"{i} {j} {k} {g:.17g}" for i, j, k, g in b[2]]
            out += [f"{a} {bb} {c} {s:.17g}" for a, bb, c, s in b[3]]
        elif kind == "coupling":
            cp = b[1]
            out.append(f"coupling {cp[0]} {cp[1]} {cp[2]} {len(b[2])}")
            out += [f"{a} {bb}" for a, bb in b[2]]
            for rows in b[3]:
                out.append(f"{len(rows)}")
                out += [f"{i} {j} {g:.17g}" for i, j, g in rows]
        elif kind == "diag":
            out.append(f"diag {b[1]} {b[2]}")
        elif kind == "diag_triple":
            t = b[1]
            out.append(f"diag_triple {t[0]} {t[1]} {t[2]} {b[2]} {len(b[3])}")
            out += [f"{i} {j} {k} {g:.17g}" for i, j, k, g in b[3]]
        elif kind == "norm":
            out.append("norm")
        elif kind == "spin":
            out.append(f"spin {b[1]}")


def _write_message_layer(out: List[str], t: int, layer, d_in: int, sel: List[int], num=_num):
    """The ``message t`` block of layer ``layer`` (input size ``d_in``)."""
    mc = layer.mc
    W = list(layer.widths)
    out.append(f"message {t}")
    out.append(f"cutoff {layer.rc!r}")
    out.append(f"basis {mc.n_basis}")
    out.append(f"widths {len(W)} " + " ".join(map(str, W)))
    out.append("coef " + num(message_coefficients(layer)[np.ix_(sel, sel)]))
    H, k = mc.hidden, mc.channels
    out.append(f"feature_net {H} {k} {d_in}")
    out.append("w1 " + num(layer.w_h1.detach()))
    out.append("b1 " + num(layer.type_emb_h.detach()[sel]))
    if H > 0:
        out.append("w2 " + num(layer.w_h2.detach()))
    if layer.readout is None:
        _write_readout(out, None, W, [("scalar", W[0])], num)
    else:
        _write_readout(out, layer.readout, W, _readout_blocks(layer.readout, False), num)
    out.append(f"descriptor {layer.dim}")
    out.append("m_mean " + num(layer.m_mean))
    out.append("m_inv_std " + num(layer.m_inv_std))


def _write_equivariant(out: List[str], x, D: int, sel: List[int]):
    """The layers of MIRAP-X (``x``: an :class:`mirap.xnet.XNet`) on the ``D``
    standardised features; the element embedding folded into biases."""
    xc = x.xc
    C, L, H, K, E = xc.channels, xc.l_max, xc.radial_hidden, xc.n_basis, xc.type_dim
    emb = x.type_emb.double()[sel]
    out.append(f"equivariant {C} {L} {xc.orders} {xc.layers} {K} {H} {xc.heads} {xc.ffn_mult * C}")
    out.append(f"cutoff {x.rc!r}")
    w = x.init0.weight.double()
    out.append("init " + _num17(w[:, :D]))
    out.append(_num17(emb @ w[:, D:].T + x.init0.bias.double()))
    paths = x.layers[0].paths
    out.append(f"paths {len(paths)}")
    for i, (l1, l2, l3) in enumerate(paths):
        g = getattr(x.layers[0], f"gaunt_{i}").double()
        at = torch.nonzero(g).tolist()
        out.append(f"{l1} {l2} {l3} {len(at)}")
        out += [f"{a} {b} {k} {float(g[a, b, k]):.17g}" for a, b, k in at]
    for n, y in enumerate(x.layers):
        out.append(f"layer {n + 1}")
        w, a = y.rad1.weight.double(), y.att1.weight
        numbers = [w[:, :K], emb @ w[:, K:K + E].T + y.rad1.bias.double(), emb @ w[:, K + E:].T,
                   y.rad2.weight, y.rad2.bias,
                   a[:, :H], a[:, H:H + C], a[:, H + C:], y.att1.bias, y.att2.weight, y.att2.bias,
                   y.so2_0.weight, *(s.weight for s in y.so2_m),
                   *(s.weight for s in y.mix), y.mix[0].bias,
                   y.xs_pre, y.xs_prod, y.xs_norm, *([y.xs_prodw] if paths else []),
                   y.ffn1.weight, y.ffn1.bias, y.ffn2.weight, y.ffn2.bias, y.gate.weight, y.gate.bias,
                   *(s.weight for s in y.vec)]
        out += [_num17(v) for v in numbers]
    out.append("out " + _num17(x.xs_out))


@torch.no_grad()
def export_mirap(model: MIRAPModel, path: str, elements: Optional[Sequence[str]] = None):
    """Write ``model`` in the kernels' text format (see module docstring):
    ``mirap 4``, or for MDAPY only ``mirap 5`` (magnetic moments) and
    ``mirap 6`` (MIRAP-X).

    ``elements``: write only these elements (in this order), a smaller file
    for a many-element model. The pair style selects the elements a
    simulation maps by itself, so this is optional."""
    cfg, ro = model.cfg, model.readout
    if model.charge is not None:
        raise NotImplementedError("mirap.export: pair_style mirap/kk has no charge states (a model with "
                                  "charge); run it through MIRAPCalculator")
    from .envelope import limits
    why = limits(model)
    if why:
        raise ValueError("mirap.export: pair_style mirap/kk cannot run this model (" + "; ".join(why) + ")")
    names = list(cfg.type_names)
    if elements is None:
        sel = list(range(len(names)))
    else:
        missing = [e for e in elements if e not in names]
        if missing or len(set(elements)) != len(elements):
            raise ValueError(f"elements {list(elements)}: unknown {missing} or repeated")
        sel = [names.index(e) for e in elements]
    T = len(sel)
    W = list(ro.widths)
    L = len(W) - 1
    layers = model.mp_stack
    version = 6 if model.xnet is not None else 5 if model.spin is not None else 4
    num = _num if version == 4 else _num17
    out = [f"mirap {version}", f"types {T} " + " ".join(names[i] for i in sel)]
    if cfg.cutoff_radial_per_type:
        vals = [v for i in sel for v in (cfg.cutoff_radial_per_type[i], cfg.cutoff_angular_per_type[i])]
        out.append(f"cutoff_per_type {T} " + num(vals))
    else:
        out.append(f"cutoff {cfg.cutoff_radial} {cfg.cutoff_angular}")
    out.append(f"basis {model.n_basis}")
    out.append(f"widths {L + 1} " + " ".join(map(str, W)))
    for tag in ("rad", "ang"):
        out.append(f"coef_{tag} " + num(pair_coefficients(model, tag)[np.ix_(sel, sel)]))
    if model.spin is not None:
        sp = model.spin
        rs = sp.sc.cutoff if sp.sc.cutoff is not None else max(cfg.cutoff_radial, cfg.cutoff_angular)
        out.append(f"spin {len(sp.widths)} " + " ".join(map(str, sp.widths)))
        out += [f"spin_quadrupole {sp.wq}", f"spin_geometry {sp.sc.geometry}", f"spin_cutoff {float(rs)!r}"]
        for tag, name in (("spr", "rad"), ("spa", "ang"))[:2 if sp.l_max else 1]:
            out.append(f"coef_spin_{name} " + num(pair_coefficients(model, tag)[np.ix_(sel, sel)]))
        if sp.range is not None:
            out.append("spin_range " + num([sp.range[i] for i in sel]))
    _write_readout(out, ro, W, _feature_blocks(model), num)
    D = model.dim
    out.append(f"descriptor {D}")
    out.append("q_mean " + num(model.q_mean))
    out.append("q_inv_std " + num(model.q_inv_std))
    # message layers: layer t reads [q̂, m̂^(1), .., m̂^(t-1)], the net all of them
    if layers:
        out.append(f"message_layers {len(layers)}")
    for t, layer in enumerate(layers):
        _write_message_layer(out, t + 1, layer, D, sel, num)
        D += layer.dim
    if model.xnet is not None:
        _write_equivariant(out, model.xnet, D, sel)
        D += model.xnet.out_dim
    H = list(cfg.neurons)
    experts = sorted(cfg.expert_layers)
    if experts:
        out.append(f"experts {cfg.mole_experts} {len(experts)} " + " ".join(map(str, experts)))
    out.append(f"fitting {len(H)} " + " ".join(map(str, H)))
    emb = model.type_emb.double()
    for n, (w, b) in enumerate(zip(model.w_hidden, model.b_hidden)):
        # an expert layer: its K blocks (W_k, b_k) in turn
        for wk, bk in (zip(w.double(), b.double()) if w.dim() == 3 else [(w.double(), b.double())]):
            if n == 0:                                         # (D + E, H_1): b_1 per element
                out.append(num(wk[:D]))
                out.append(num((emb @ wk[D:] + bk)[sel]))     # (T, H_1)
            else:
                out.append(num(wk))
                out.append(num(bk))
    out.append(num(model.w_out[sel]))
    out.append(num(model.e_ref[sel]))
    if cfg.readout_linear:
        out.append("linear " + num(model.lin_w.double()[sel]))
    if experts:
        g = [model.mole_emb.double()[sel]] + [getattr(model, k).double() for k in
                                              ("mole_w1", "mole_b1", "mole_w2", "mole_b2")]
        out.append(f"gate {g[0].shape[1]} {g[1].shape[1]} " + " ".join(num(x) for x in g))
    if model.has_zbl:
        z = torch.cat([torch.stack([model.zbl_zizj_pair, model.zbl_a_inv_pair,
                                    model.zbl_rc_inner_pair, model.zbl_rc_outer_pair], -1),
                       _zbl_para(model)], -1).double()             # (T, T, 12)
        out.append("zbl " + num(z[sel][:, sel]))
    if model.has_takeover:
        w = torch.stack([model.takeover_rin_pair, model.takeover_rout_pair], -1).double()   # (T, T, 2)
        out.append("takeover " + num(w[sel][:, sel]))
    out.append("end")
    with open_model_file(path, "w") as f:
        f.write("\n".join(out) + "\n")


def _zbl_para(model: MIRAPModel) -> torch.Tensor:
    """(T, T, 8) universal screening constants a_1 b_1 .. a_4 b_4 (the
    file format holds them per pair)."""
    T = model.num_types
    return torch.tensor(ZBL_PARA, dtype=torch.float64).expand(T, T, 8)


# ---------------------------------------------------------------------------
# Reading and a reference evaluator (the specification of the MD kernel)

_COMPRESSED = {".xz": lzma.open, ".gz": gzip.open, ".bz2": bz2.open}


def open_model_file(path: str, mode: str = "r"):
    """A model file as text, compressed by the extension of its name (.xz, .gz, .bz2) or plain."""
    return _COMPRESSED.get(os.path.splitext(path)[1], open)(path, mode + "t")


class _Tokens:
    def __init__(self, text: str):
        self.t = text.split()
        self.i = 0

    def word(self) -> str:
        self.i += 1
        return self.t[self.i - 1]

    def int(self) -> int:
        return int(self.word())

    def float(self) -> float:
        return float(self.word())

    def floats(self, n: int) -> np.ndarray:
        a = np.array(self.t[self.i:self.i + n], dtype=np.float64)
        self.i += n
        return a

    def peek(self) -> str:
        return self.t[self.i]

    def expect(self, w: str):
        got = self.word()
        if got != w:
            raise ValueError(f"expected {w!r}, got {got!r}")


def _read_readout(tk: _Tokens, L: int):
    """mix, probe and feature blocks of a readout of degrees 1..L."""
    mix, probe = {}, {}
    for _ in range(L):
        tk.expect("mix")
        l, w = tk.int(), tk.int()
        mix[l] = tk.floats(w * w).reshape(w, w)
    for _ in range(L):
        tk.expect("probe")
        l, w, k = tk.int(), tk.int(), tk.int()
        probe[l] = None if k == w else tk.floats(w * k).reshape(w, k)
    tk.expect("features")
    blocks = []
    for _ in range(tk.int()):
        kind = tk.word()
        if kind == "scalar":
            blocks.append(("scalar", tk.int()))
        elif kind == "gram":
            l, n = tk.int(), tk.int()
            blocks.append(("gram", l, [(tk.int(), tk.int(), tk.float()) for _ in range(n)]))
        elif kind == "triple":
            t = (tk.int(), tk.int(), tk.int())
            nnz, F = tk.int(), tk.int()
            nz = [(tk.int(), tk.int(), tk.int(), tk.float()) for _ in range(nnz)]
            ent = [(tk.int(), tk.int(), tk.int(), tk.float()) for _ in range(F)]
            blocks.append(("triple", t, nz, ent))
        elif kind == "coupling":
            cp = (tk.int(), tk.int(), tk.int())
            F = tk.int()
            ent = [(tk.int(), tk.int()) for _ in range(F)]
            per_m = []
            for _ in range(2 * cp[2] + 1):
                per_m.append([(tk.int(), tk.int(), tk.float()) for _ in range(tk.int())])
            blocks.append(("coupling", cp, ent, per_m))
        elif kind == "diag":
            blocks.append(("diag", tk.int(), tk.int()))
        elif kind == "diag_triple":
            t = (tk.int(), tk.int(), tk.int())
            c, nnz = tk.int(), tk.int()
            blocks.append(("diag_triple", t, c, [(tk.int(), tk.int(), tk.int(), tk.float())
                                                 for _ in range(nnz)]))
        elif kind == "norm":
            blocks.append(("norm",))
        elif kind == "spin":
            blocks.append(("spin", tk.int()))
        else:
            raise ValueError(f"unknown feature block {kind!r}")
    return mix, probe, blocks


def _read_message_layer(tk: _Tokens, t: int, T: int) -> Dict:
    """One ``message t`` block (see the module docstring)."""
    tk.expect("message")
    if tk.int() != t:
        raise ValueError("MIRAP model file: message layers out of order")
    lay = {}
    tk.expect("cutoff")
    lay["rc"] = tk.float()
    tk.expect("basis")
    K = lay["K"] = tk.int()
    tk.expect("widths")
    W = lay["W"] = [tk.int() for _ in range(tk.int())]
    L = lay["L"] = len(W) - 1
    Wr = lay["Wr"] = max(W)
    tk.expect("coef")
    lay["coef"] = tk.floats(T * T * K * Wr).reshape(T, T, K, Wr)
    tk.expect("feature_net")
    H, k, d_in = tk.int(), tk.int(), tk.int()
    lay.update(hidden=H, k=k, d_in=d_in)
    n1 = H if H > 0 else k
    tk.expect("w1")
    lay["w1"] = tk.floats(d_in * n1).reshape(d_in, n1)
    tk.expect("b1")
    lay["b1"] = tk.floats(T * n1).reshape(T, n1)
    lay["w2"] = None
    if H > 0:
        tk.expect("w2")
        lay["w2"] = tk.floats(H * k).reshape(H, k)
    lay["mix"], lay["probe"], lay["blocks"] = _read_readout(tk, L)
    tk.expect("descriptor")
    D = lay["D"] = tk.int()
    tk.expect("m_mean")
    lay["m_mean"] = tk.floats(D)
    tk.expect("m_inv_std")
    lay["m_inv_std"] = tk.floats(D)
    return lay


def _read_equivariant(tk: _Tokens, T: int, D: int) -> Dict:
    """The layers of MIRAP-X on ``D`` features (see the module docstring)."""
    def mat(*shape):
        return tk.floats(int(np.prod(shape))).reshape(shape)

    tk.expect("equivariant")
    C, L, M, n, K, H, heads, F = (tk.int() for _ in range(8))
    if min(C, L, n, K, H, heads, F) < 1 or not 0 <= M <= L or C % heads:
        raise ValueError("MIRAP model file: bad equivariant line")
    x = dict(C=C, L=L, M=M, K=K, heads=heads, layers=[])
    tk.expect("cutoff")
    x["rc"] = tk.float()
    if not 0.0 < x["rc"] < math.inf:
        raise ValueError("MIRAP model file: the cutoff of the equivariant layers must be positive and finite")
    tk.expect("init")
    x["init_w"], x["init_b"] = mat(C, D), mat(T, C)
    tk.expect("paths")
    x["paths"] = []
    for _ in range(tk.int()):
        l1, l2, l3, nnz = (tk.int() for _ in range(4))
        g = np.zeros((2 * l1 + 1, 2 * l2 + 1, 2 * l3 + 1))
        for _ in range(nnz):
            at = tk.int(), tk.int(), tk.int()
            g[at] = tk.float()
        x["paths"].append((l1, l2, l3, g))
    for k in range(n):
        tk.expect("layer")
        if tk.int() != k + 1:
            raise ValueError("MIRAP model file: equivariant layers out of order")
        x["layers"].append(dict(
            rad_w=mat(H, K), rad_i=mat(T, H), rad_j=mat(T, H),
            gain_w=mat((L + 1) * 2 * C, H), gain_b=mat((L + 1) * 2 * C),
            att_e=mat(H, H), att_i=mat(H, C), att_j=mat(H, C), att_b=mat(H), att2_w=mat(heads, H), att2_b=mat(heads),
            maps=[mat((L + 1 - m) * C, (L + 1 - m) * 2 * C) for m in range(M + 1)],
            mix=[mat(C, C) for _ in range(L + 1)], mix_b=mat(C),
            pre=mat(L + 1, C), prod=mat(L + 1, C), norm=mat(L + 1, C), path_w=mat(len(x["paths"]), C),
            ffn1_w=mat(F, C), ffn1_b=mat(F), ffn2_w=mat(C, F), ffn2_b=mat(C),
            gate_w=mat(L * C, F), gate_b=mat(L * C), vec=[None] + [mat(C, C) for _ in range(L)]))
    tk.expect("out")
    x["out"] = mat(L + 1, C)
    return x


def _spin_dim(W: Sequence[int], wq: int, geometry: int, widths: Sequence[int]) -> int:
    """The number F of spin features (``widths``: those of the geometric moments)."""
    tri = [w * (w + 1) // 2 for w in W]
    return (2 + W[0] + tri[0] + 2 * wq
            + sum(2 * tri[l] + W[l] * min(geometry, widths[l]) for l in range(1, len(W))))


def _read_spin(tk: _Tokens, T: int, K: int, widths: Sequence[int]) -> Dict:
    """The spin keywords (see the module docstring)."""
    def need(ok: bool, what: str):
        if not ok:
            raise ValueError(f"MIRAP model file: {what}")

    tk.expect("spin")
    W = [tk.int() for _ in range(tk.int())]
    need(1 <= len(W) <= len(widths), f"spin degrees up to {len(W) - 1}, the model's end at {len(widths) - 1}")
    need(min(W) >= 1 and all(w <= W[1] for w in W[2:]), f"spin channels {W}: at least 1, W_l <= W_1")
    tk.expect("spin_quadrupole")
    wq = tk.int()
    tk.expect("spin_geometry")
    geometry = tk.int()
    need(wq >= 0 and geometry >= 0, "spin_quadrupole and spin_geometry must not be negative")
    tk.expect("spin_cutoff")
    rc = tk.float()
    need(0.0 < rc < math.inf, "spin_cutoff must be positive and finite")
    sp = {"W": W, "wq": wq, "geometry": geometry, "rc": rc, "coef_ang": None, "range": None,
          "F": _spin_dim(W, wq, geometry, widths)}
    tk.expect("coef_spin_rad")
    sp["coef_rad"] = tk.floats(T * T * K * (W[0] + wq)).reshape(T, T, K, W[0] + wq)
    if len(W) > 1:
        tk.expect("coef_spin_ang")
        sp["coef_ang"] = tk.floats(T * T * K * W[1]).reshape(T, T, K, W[1])
    if tk.peek() == "spin_range":
        tk.word()
        sp["range"] = tk.floats(T)
        need(bool(np.all((sp["range"] >= 0) & np.isfinite(sp["range"]))), "spin_range: one moment >= 0 per element")
    return sp


def read_mirap(path: str) -> Dict:
    """Parse an exported file into a dict of numpy arrays and index tables."""
    with open_model_file(path) as f:
        tk = _Tokens(f.read())
    tk.expect("mirap")
    version = tk.int()
    if version not in (4, 5, 6):
        raise ValueError(f"MIRAP model file: unsupported header 'mirap {version}': only 'mirap 4', 'mirap 5' "
                         "(magnetic moments) and 'mirap 6' (MIRAP-X) are read (re-export the model with this "
                         "version of mirap)")
    m = {}
    tk.expect("types")
    T = tk.int()
    m["types"] = [tk.word() for _ in range(T)]
    kw = tk.word()
    if kw == "cutoff":
        m["rc"] = (tk.float(), tk.float())
        m["rc_per_type"] = None
    else:
        tk.int()
        m["rc_per_type"] = tk.floats(2 * T).reshape(T, 2)
        m["rc"] = tuple(m["rc_per_type"].max(0))
    tk.expect("basis")
    K = tk.int()
    tk.expect("widths")
    W = [tk.int() for _ in range(tk.int())]
    L = len(W) - 1
    tk.expect("coef_rad")
    m["coef_rad"] = tk.floats(T * T * K * W[0]).reshape(T, T, K, W[0])
    tk.expect("coef_ang")
    m["coef_ang"] = tk.floats(T * T * K * W[1]).reshape(T, T, K, W[1])
    m["spin"] = _read_spin(tk, T, K, W) if version == 5 else None
    m["mix"], m["probe"], blocks = _read_readout(tk, L)
    spin_blocks = [(k, b[1]) for k, b in enumerate(blocks) if b[0] == "spin"]
    if spin_blocks != ([] if version != 5 else [(len(blocks) - 1, m["spin"]["F"])]):
        raise ValueError("MIRAP model file: 'mirap 5' has one 'spin F' feature block, the last, with the F of "
                         "its spin keywords; the other versions have none")
    tk.expect("descriptor")
    D = tk.int()
    tk.expect("q_mean")
    m["q_mean"] = tk.floats(D)
    tk.expect("q_inv_std")
    m["q_inv_std"] = tk.floats(D)
    m["mp"] = []
    m["xnet"] = _read_equivariant(tk, T, D) if version == 6 else None
    if version != 6 and tk.peek() == "message_layers":
        tk.word()
        d_fit = D
        for t in range(tk.int()):
            lay = _read_message_layer(tk, t + 1, T)
            if lay["d_in"] != d_fit:
                raise ValueError(f"MIRAP model file: message layer {t + 1} reads {lay['d_in']} "
                                 f"inputs, the layers before it give {d_fit}")
            m["mp"].append(lay)
            d_fit += lay["D"]
    D_fit = D + sum(lay["D"] for lay in m["mp"]) + (m["xnet"]["C"] if version == 6 else 0)
    n_exp, exp_layers = 0, []
    if tk.peek() == "experts":
        tk.word()
        n_exp = tk.int()
        exp_layers = [tk.int() for _ in range(tk.int())]
    tk.expect("fitting")
    n = tk.int()
    H = [tk.int() for _ in range(n)]
    if n_exp < 0 or n_exp == 1 or any(not 0 <= l < n for l in exp_layers):
        raise ValueError("MIRAP model file: bad experts line")

    def block(sw, sb):
        return tk.floats(int(np.prod(sw))).reshape(sw), tk.floats(int(np.prod(sb))).reshape(sb)

    def layer(i, sw, sb):
        # one block (W, b), or K stacked along a first axis for an expert layer
        if i not in exp_layers:
            return block(sw, sb)
        blocks = [block(sw, sb) for _ in range(n_exp)]
        return np.stack([w for w, _ in blocks]), np.stack([b for _, b in blocks])

    fit = {"H": H, "experts": {"K": n_exp, "layers": exp_layers} if n_exp else None}
    fit["w1"], fit["b1"] = layer(0, (D_fit, H[0]), (T, H[0]))
    fit["rest"] = [layer(i + 1, (a, b), (b,)) for i, (a, b) in enumerate(zip(H[:-1], H[1:]))]
    fit["w_out"] = tk.floats(T * H[-1]).reshape(T, H[-1])
    fit["e_ref"] = tk.floats(T)
    fit["linear"] = None
    if tk.peek() == "linear":
        tk.word()
        fit["linear"] = tk.floats(T * D_fit).reshape(T, D_fit)
    m["gate"] = None
    if n_exp:
        tk.expect("gate")
        E, Hg = tk.int(), tk.int()
        m["gate"] = {"emb": tk.floats(T * E).reshape(T, E), "w1": tk.floats(E * Hg).reshape(E, Hg),
                     "b1": tk.floats(Hg), "w2": tk.floats(Hg * n_exp).reshape(Hg, n_exp),
                     "b2": tk.floats(n_exp)}
    m["zbl"] = None
    if tk.peek() == "zbl":
        tk.word()
        m["zbl"] = tk.floats(T * T * 12).reshape(T, T, 12)
    m["takeover"] = None
    if tk.peek() == "takeover":
        tk.word()
        m["takeover"] = tk.floats(T * T * 2).reshape(T, T, 2)
    tk.expect("end")
    m.update(T=T, K=K, W=W, L=L, blocks=blocks, D=D, D_fit=D_fit, fit=fit)
    return m


def select_elements(m: Dict, elements: Sequence[str]) -> Dict:
    """The parsed model restricted to ``elements`` (in this order), exactly
    as the pair style cuts a model down to the elements a simulation maps
    (``MIRAPKK::select_types``)."""
    missing = [e for e in elements if e not in m["types"]]
    if missing or not elements or len(set(elements)) != len(elements):
        raise ValueError(f"elements {list(elements)}: unknown {missing}, empty or repeated")
    sel = [m["types"].index(e) for e in elements]
    ix = np.ix_(sel, sel)
    out = dict(m, types=list(elements), T=len(sel),
               coef_rad=m["coef_rad"][ix], coef_ang=m["coef_ang"][ix],
               zbl=None if m.get("zbl") is None else m["zbl"][ix],
               takeover=None if m.get("takeover") is None else m["takeover"][ix])
    if m.get("spin") is not None:
        out["spin"] = dict(m["spin"], **{k: m["spin"][k][ix] for k in ("coef_rad", "coef_ang")
                                         if m["spin"][k] is not None})
        if m["spin"]["range"] is not None:
            out["spin"]["range"] = m["spin"]["range"][sel]
    if m["rc_per_type"] is not None:
        out["rc_per_type"] = m["rc_per_type"][sel]
        out["rc"] = tuple(out["rc_per_type"].max(0))
    fit = dict(m["fit"])
    for k in ("w_out", "e_ref", "linear"):
        if m["fit"].get(k) is not None:
            fit[k] = m["fit"][k][sel]
    fit["b1"] = np.take(m["fit"]["b1"], sel, axis=-2)          # (T, H_1), experts (K, T, H_1)
    out["fit"] = fit
    if m.get("gate") is not None:
        out["gate"] = dict(m["gate"], emb=m["gate"]["emb"][sel])
    out["mp"] = [dict(lay, coef=lay["coef"][ix], b1=lay["b1"][sel]) for lay in m.get("mp", [])]
    if m.get("xnet") is not None:
        x = m["xnet"]
        out["xnet"] = dict(x, init_b=x["init_b"][sel],
                           layers=[dict(y, rad_i=y["rad_i"][sel], rad_j=y["rad_j"][sel]) for y in x["layers"]])
    return out


def merge_experts(m: Dict, fractions) -> Dict:
    """The parsed model with its composition experts merged for the element
    ``fractions`` (T,) of the simulated structure (the model's type order):
    α = softmax(silu(c̄ w1 + b1) w2 + b2), c̄ = Σ_t c_t e_t, W = Σ_k α_k W_k,
    b = Σ_k α_k b_k (as ``mirap.mole.merge`` and the pair style). A model
    without experts is returned as is."""
    fit = m["fit"]
    if not fit.get("experts"):
        return m
    c = np.asarray(fractions, dtype=np.float64)
    c = c / c.sum()
    g = m["gate"]
    z = (c @ g["emb"]) @ g["w1"] + g["b1"]
    a = (z / (1.0 + np.exp(-z))) @ g["w2"] + g["b2"]
    alpha = np.exp(a - a.max())
    alpha /= alpha.sum()

    def mix(x, i):
        return np.tensordot(alpha, x, axes=(0, 0)) if i in fit["experts"]["layers"] else x

    out = dict(fit, experts=None, w1=mix(fit["w1"], 0), b1=mix(fit["b1"], 0),
               rest=[(mix(w, i + 1), mix(b, i + 1)) for i, (w, b) in enumerate(fit["rest"])])
    return dict(m, fit=out, gate=None, alpha=alpha)


def _cheb(r, rc, K):
    t = r / rc - 1.0
    y = 2.0 * t * t - 1.0
    cols = [torch.ones_like(y), y]
    for _ in range(K - 2):
        cols.append(2.0 * y * cols[-1] - cols[-2])
    return 0.5 * (torch.stack(cols[:K], -1) + 1.0)


def _env(r, rc):
    x = torch.clamp(r / rc, max=1.0)
    return 0.5 * torch.cos(np.pi * x) + 0.5


def _takeover(m: Dict, r, ta, tb):
    """(P,) the distance the radial functions of the pairs see (r without a ``takeover`` line)."""
    if m.get("takeover") is None:
        return r
    win = torch.as_tensor(m["takeover"], dtype=r.dtype)[ta, tb]              # (P, 2)
    hi, w = win[:, 1], 0.5 * (win[:, 1] - win[:, 0])
    t = ((hi - r) / w).clamp(0.0, 1.0)
    return torch.where(r < hi, hi - w * (t - t ** 3 + 0.5 * t ** 4), r)


def energy_from_file(m: Dict, rij_rad, rij_ang, pi_rad, pj_rad, pi_ang, pj_ang,
                     types, tap: Optional[Dict] = None, spins=None) -> torch.Tensor:
    """Per-atom energies from the parsed file, written the way the kernel
    computes them (per-pair coefficient tables, feature program). Torch ops,
    so forces follow by autograd for testing. ``types`` are all atoms of the
    structure: a model with experts is merged for their composition.
    ``tap``: a dict that a model with one message layer fills like
    :class:`mirap.mp.MessagePassing` (for :func:`mirap.model.message_virial`).
    ``spins``: the (N, 3) magnetic moments (a ``mirap 5`` file)."""
    from .harmonics import real_harmonics
    dt = rij_rad.dtype
    if m.get("spin") is not None and spins is None:
        raise ValueError("a 'mirap 5' model needs the magnetic moments of the atoms (spins)")
    def t(a):
        return torch.as_tensor(a, dtype=dt)
    if m["fit"].get("experts"):
        m = merge_experts(m, np.bincount(np.asarray(types), minlength=m["T"]))
    N, W, L = types.shape[0], m["W"], m["L"]
    if m["rc_per_type"] is not None:
        rcr = t((m["rc_per_type"][:, 0][:, None] + m["rc_per_type"][:, 0][None, :]) / 2)
        rca = t((m["rc_per_type"][:, 1][:, None] + m["rc_per_type"][:, 1][None, :]) / 2)
        rc_r = rcr[types[pi_rad], types[pj_rad]]
        rc_a = rca[types[pi_ang], types[pj_ang]]
    else:
        rc_r, rc_a = m["rc"]
    # radial amplitudes -> A_0
    r = _takeover(m, torch.linalg.vector_norm(rij_rad, dim=-1), types[pi_rad], types[pj_rad])
    chi = _env(r, rc_r)
    f = _cheb(r, rc_r, m["K"]) * chi.unsqueeze(-1)
    C = t(m["coef_rad"])[types[pi_rad], types[pj_rad]]         # (P, K, W0)
    A0 = torch.zeros(N, W[0], dtype=dt).index_add(0, pi_rad, (f.unsqueeze(-1) * C).sum(1))
    d0 = torch.zeros(N, dtype=dt).index_add(0, pi_rad, chi * chi)
    # angular amplitudes -> A_lmc
    ra = torch.linalg.vector_norm(rij_ang, dim=-1)
    rae = _takeover(m, ra, types[pi_ang], types[pj_ang])
    chia = _env(rae, rc_a)
    fa = _cheb(rae, rc_a, m["K"]) * chia.unsqueeze(-1)
    Ca = t(m["coef_ang"])[types[pi_ang], types[pj_ang]]
    amp = (fa.unsqueeze(-1) * Ca).sum(1)
    da = torch.zeros(N, dtype=dt).index_add(0, pi_ang, chia * chia)
    y = real_harmonics(rij_ang / ra.unsqueeze(-1), L)
    X = [None]
    for l in range(1, L + 1):
        g = amp[:, :W[l]]
        term = y[:, l * l:(l + 1) ** 2].unsqueeze(-1) * g.unsqueeze(1)
        X.append(torch.zeros(N, 2 * l + 1, W[l], dtype=dt).index_add(0, pi_ang, term))
    s0 = torch.sqrt(d0 + 0.25)
    sa = torch.sqrt(da + 0.25)
    A0 = A0 / s0.unsqueeze(-1)
    X = [None] + [x / sa.view(-1, 1, 1) for x in X[1:]]
    sf = []
    if m.get("spin") is not None:
        sf = _spin_features(m["spin"], m["K"], spins, (r, rc_r, pi_rad, pj_rad), (rae, rc_a, pi_ang, pj_ang),
                            y, types, s0, sa, X)
    feats = _program(m, A0, X, [s0, sa], N, dt, sf)
    q = (torch.stack(feats, -1) - t(m["q_mean"])) * t(m["q_inv_std"])
    # message layers: layer t reads [q̂, m̂^(1), .., m̂^(t-1)], the net all of them
    reps = [q]
    if m.get("mp"):
        rc_a_min = (float(m["rc_per_type"][:, 1].min()) if m["rc_per_type"] is not None
                    else m["rc"][1])
        if tap is not None and len(m["mp"]) > 1:
            raise ValueError("tap: one message layer")
        for lay in m["mp"]:
            on_ang = lay["rc"] <= rc_a_min + 1e-9
            geom = (rij_ang, pi_ang, pj_ang) if on_ang else (rij_rad, pi_rad, pj_rad)
            reps.append(_message_layer(m, lay, torch.cat(reps, -1), types, *geom, takeover=m.get("takeover"),
                                       tap=tap))
        q = torch.cat(reps, -1)
    if m.get("xnet") is not None:
        q = torch.cat([q, _equivariant_layers(m, q, types, rij_ang, pi_ang, pj_ang)], -1)
    fit = m["fit"]
    act = torch.nn.functional.silu
    e = torch.zeros(N, dtype=dt)
    for ty in range(m["T"]):
        sel = types == ty
        if not sel.any():
            continue
        h = act(q[sel] @ t(fit["w1"]) + t(fit["b1"][ty]))
        for w, bb in fit["rest"]:
            h = act(h @ t(w) + t(bb))
        e[sel] = h @ t(fit["w_out"][ty]) + fit["e_ref"][ty]
        if fit.get("linear") is not None:
            e[sel] = e[sel] + q[sel] @ t(fit["linear"][ty])
    if m.get("zbl") is not None:
        # ZBL on the angular pairs, half of each pair energy per direction
        z = t(m["zbl"])[types[pi_ang], types[pj_ang]]              # (P, 12)
        zz, ainv, rci, rco = z[:, 0], z[:, 1], z[:, 2], z[:, 3]
        phi = (z[:, 4::2] * torch.exp(-z[:, 5::2] * (ra * ainv).unsqueeze(-1))).sum(-1)
        u = torch.clamp((ra - rci) / (rco - rci), 0.0, 1.0)
        fc = 0.5 * torch.cos(math.pi * u) + 0.5
        e_half = 0.5 * zz * phi / ra * fc * (ra < rc_a)
        e = e.index_add(0, pi_ang, e_half)
    return e


def _message_layer(m: Dict, lay: Dict, x, types, rij, pi, pj, takeover=None, tap=None):
    """(N, D_t) standardised message features m̂ of one layer from the
    representation ``x`` = [q̂, m̂^(1), ..] over the pairs (rij, pi, pj) of a
    list that covers the layer's cutoff (χ = 0 beyond it); ``takeover``: the
    (T, T, 2) windows of the ZBL takeover, or None; ``tap``: see
    :func:`energy_from_file`."""
    from .harmonics import real_harmonics
    dt = x.dtype
    def t(a):
        return torch.as_tensor(a, dtype=dt)
    N, W, L, Wr = types.shape[0], lay["W"], lay["L"], lay["Wr"]
    h = x @ t(lay["w1"]) + t(lay["b1"])[types]
    if lay["hidden"] > 0:
        h = torch.nn.functional.silu(h) @ t(lay["w2"])
    r = torch.linalg.vector_norm(rij, dim=-1)
    re = _takeover({"takeover": takeover}, r, types[pi], types[pj])
    chi = _env(re, lay["rc"])
    f = _cheb(re, lay["rc"], lay["K"]) * chi.unsqueeze(-1)
    C = t(lay["coef"])[types[pi], types[pj]]                       # (P, K, W_r)
    hp = h[pj]
    if tap is not None:
        tap.update(h=h, h_pairs=hp, rij=rij, pi=pi, pj=pj)
    e = (f.unsqueeze(-1) * C).sum(1) * hp[:, :Wr]                  # Φ_c h_j[c]
    A0 = torch.zeros(N, W[0], dtype=dt).index_add(0, pi, e[:, :W[0]])
    X = [None]
    if L >= 1:
        y = real_harmonics(rij / r.unsqueeze(-1), L)
        for l in range(1, L + 1):
            term = y[:, l * l:(l + 1) ** 2].unsqueeze(-1) * e[:, :W[l]].unsqueeze(1)
            X.append(torch.zeros(N, 2 * l + 1, W[l], dtype=dt).index_add(0, pi, term))
    s = torch.sqrt(torch.zeros(N, dtype=dt).index_add(0, pi, chi * chi) + 0.25)
    A0 = A0 / s.unsqueeze(-1)
    X = [None] + [a / s.view(-1, 1, 1) for a in X[1:]]
    feats = _program(lay, A0, X, [], N, dt)
    return (torch.stack(feats, -1) - t(lay["m_mean"])) * t(lay["m_inv_std"])


def _equivariant_layers(m: Dict, q, types, rij, pi, pj) -> torch.Tensor:
    """(N, C) the scalars that the layers of MIRAP-X give the fitting net, from
    the standardised features ``q`` over the angular pairs, as the module
    docstring writes them."""
    from .so2 import edge_frames, wigner_blocks
    x, dt, N = m["xnet"], q.dtype, types.shape[0]
    C, L, M = x["C"], x["L"], x["M"]
    act = torch.nn.functional.silu

    def t(a):
        return torch.as_tensor(a, dtype=dt)

    def norm(h, scale):
        ms = sum((b * b).mean(dim=(1, 2)) for b in h) / (L + 1)
        return [b * torch.rsqrt(ms + 1e-6).view(-1, 1, 1) * t(scale[l]) for l, b in enumerate(h)]

    r = torch.linalg.vector_norm(rij, dim=-1)
    near = torch.nonzero(r < x["rc"]).squeeze(1)
    r, rij, pi, pj = r[near], rij[near], pi[near], pj[near]
    P, ti, tj = len(near), types[pi], types[pj]
    D = wigner_blocks(edge_frames(rij / r.unsqueeze(-1)), L)                  # (P, 2l+1, 2l+1) each
    re = _takeover(m, r, ti, tj)
    chi = _env(re, x["rc"])
    f = _cheb(re, x["rc"], x["K"]) * chi.unsqueeze(-1)
    s = torch.sqrt(torch.zeros(N, dtype=dt).index_add(0, pi, chi * chi) + 0.25).view(N, 1, 1)
    h = [(q @ t(x["init_w"]).T + t(x["init_b"])[types]).unsqueeze(1)]
    h += [torch.zeros(N, 2 * l + 1, C, dtype=dt) for l in range(1, L + 1)]
    for y in x["layers"]:
        n = norm(h, y["pre"])
        e = act(f @ t(y["rad_w"]).T + t(y["rad_i"])[ti] + t(y["rad_j"])[tj])
        gains = (e @ t(y["gain_w"]).T + t(y["gain_b"])).view(P, L + 1, 1, 2 * C)
        s0 = n[0][:, 0]
        a = act(e @ t(y["att_e"]).T + s0[pi] @ t(y["att_i"]).T + s0[pj] @ t(y["att_j"]).T + t(y["att_b"]))
        a = torch.sigmoid(a @ t(y["att2_w"]).T + t(y["att2_b"])).repeat_interleave(C // x["heads"], dim=-1)
        edge = [D[l] @ torch.cat([n[l][pj], n[l][pi]], -1) * gains[:, l] for l in range(L + 1)]
        back = [[torch.zeros(P, C, dtype=dt)] * (2 * l + 1) for l in range(L + 1)]     # [l][l + m]
        for o in range(-M, M + 1):
            ls = range(abs(o), L + 1)
            z = torch.cat([edge[l][:, l + o] for l in ls], -1) @ t(y["maps"][abs(o)]).T
            for l, part in zip(ls, torch.split(z, C, dim=-1)):
                back[l][l + o] = part
        for l in range(L + 1):
            msg = D[l].transpose(1, 2) @ torch.stack(back[l], 1) * (a * chi.unsqueeze(-1)).unsqueeze(1)
            total = torch.zeros(N, 2 * l + 1, C, dtype=dt).index_add(0, pi, msg) / s
            h[l] = h[l] + total @ t(y["mix"][l]).T + (t(y["mix_b"]) if l == 0 else 0.0)
        n = norm(h, y["prod"])
        for (l1, l2, l3, g), w in zip(x["paths"], y["path_w"]):
            h[l3] = h[l3] + torch.einsum("nac,nbc,abk->nkc", n[l1], n[l2], t(g)) * t(w)
        n = norm(h, y["norm"])
        u = act(n[0][:, 0] @ t(y["ffn1_w"]).T + t(y["ffn1_b"]))
        gate = torch.sigmoid(u @ t(y["gate_w"]).T + t(y["gate_b"])).view(N, L, 1, C)
        h[0] = h[0] + (u @ t(y["ffn2_w"]).T + t(y["ffn2_b"])).unsqueeze(1)
        for l in range(1, L + 1):
            h[l] = h[l] + n[l] @ t(y["vec"][l]).T * gate[:, l - 1]
    return norm(h, x["out"])[0][:, 0]


def _spin_features(sp: Dict, K: int, mom, radial, angular, y, types, s0, sa, X) -> List[torch.Tensor]:
    """The features of a ``spin`` block, as the module docstring writes them.
    ``radial``, ``angular``: (distance, cutoff, i, j) of the pairs of the two
    lists; ``y``: the harmonics of the angular pairs; ``X``: the normalised
    geometric moments."""
    dt, N = mom.dtype, mom.shape[0]

    def amplitudes(coef, pairs):
        r, rc, pi, pj = pairs
        rc = torch.clamp(torch.as_tensor(rc, dtype=dt), max=sp["rc"])
        C = torch.as_tensor(coef, dtype=dt)[types[pi], types[pj]]                 # (P, K, C)
        return (_cheb(r, rc, K).unsqueeze(-1) * C).sum(1) * _env(r, rc).unsqueeze(-1)

    def total(pi, term, s):
        z = torch.zeros((N,) + tuple(term.shape[1:]), dtype=dt).index_add(0, pi, term)
        return z / s.view((N,) + (1,) * (term.dim() - 1))

    def pairs_of(x, w):
        """g Σ x_c x_c' of (N, w, ·), c <= c'."""
        return [(1.0 if c == d else math.sqrt(2.0)) * (x[:, c] * x[:, d]).sum(1)
                for c in range(w) for d in range(c, w)]

    W, wq = sp["W"], sp["wq"]
    pi, pj = radial[2:]
    phi, mj = amplitudes(sp["coef_rad"], radial), mom[pj]
    B = total(pi, torch.einsum("pc,pa->pca", phi[:, :W[0]], mj), s0)
    Q = total(pi, torch.einsum("pc,pa,pb->pcab", phi[:, W[0]:], mj, mj), s0)
    m2 = (mom ** 2).sum(1)
    out = [m2, m2 ** 2]
    out += [(mom * B[:, c]).sum(1) for c in range(W[0])]
    out += pairs_of(B, W[0])
    out += [Q[:, c, 0, 0] + Q[:, c, 1, 1] + Q[:, c, 2, 2] for c in range(wq)]
    out += [torch.einsum("na,nab,nb->n", mom, Q[:, c], mom) for c in range(wq)]
    if len(W) == 1:
        return out
    pi, pj = angular[2:]
    phi, mj = amplitudes(sp["coef_ang"], angular), mom[pj]
    for l in range(1, len(W)):
        Bl = total(pi, torch.einsum("pc,pk,pa->pcka", phi[:, :W[l]], y[:, l * l:(l + 1) ** 2], mj), sa)
        b = torch.einsum("na,ncka->nck", mom, Bl)
        out += pairs_of(Bl.flatten(2), W[l])
        out += pairs_of(b, W[l])
        out += [(b[:, c] * X[l][:, :, d]).sum(1) for c in range(W[l])
                for d in range(min(sp["geometry"], X[l].shape[2]))]
    return out


def _program(m: Dict, A0, X, extra, N: int, dt, spin=()) -> List[torch.Tensor]:
    """The feature program of a readout (``m``: its mix, probe and blocks)
    on the normalised scalars A0 (N, W_0) and moments X[l] (N, 2l+1, W_l);
    ``extra``, ``spin``: the values of a ``norm`` and of a ``spin`` block."""
    def t(a):
        return torch.as_tensor(a, dtype=dt)
    L = len(X) - 1
    mixed = [None] + [X[l] + X[l] @ t(m["mix"][l]) for l in range(1, L + 1)]
    probes = [None] + [mixed[l] if m["probe"][l] is None else mixed[l] @ t(m["probe"][l])
                       for l in range(1, L + 1)]
    feats = []
    for b in m["blocks"]:
        kind = b[0]
        if kind == "scalar":
            feats += [A0[:, c] for c in range(b[1])]
        elif kind == "gram":
            x = mixed[b[1]]
            feats += [s * (x[:, :, c1] * x[:, :, c2]).sum(1) for c1, c2, s in b[2]]
        elif kind == "triple":
            p1, p2, p3 = (probes[l] for l in b[1])
            for a, bb, c, s in b[3]:
                feats.append(s * sum(g * p1[:, i, a] * p2[:, j, bb] * p3[:, k, c]
                                     for i, j, k, g in b[2]))
        elif kind == "coupling":
            p1, p2 = probes[b[1][0]], probes[b[1][1]]
            for a, bb in b[2]:
                feats.append(sum(sum((g * p1[:, i, a] * p2[:, j, bb] for i, j, g in rows),
                                     torch.zeros(N, dtype=dt)) ** 2 for rows in b[3]))
        elif kind == "diag":
            x = mixed[b[1]]
            feats += [(x[:, :, c] ** 2).sum(1) for c in range(b[2])]
        elif kind == "diag_triple":
            x1, x2, x3 = (mixed[l] for l in b[1])
            for c in range(b[2]):
                feats.append(sum(g * x1[:, i, c] * x2[:, j, c] * x3[:, k, c]
                                 for i, j, k, g in b[3]))
        elif kind == "norm":
            feats += extra
        elif kind == "spin":
            feats += spin
    return feats


# ---------------------------------------------------------------------------
# The parameters for a training by MDAPY

TRAINING_FORMAT, TRAINING_VERSION = "mirap training", 1


def export_training(checkpoint: str, path: str) -> MIRAPModel:
    """Write the model of ``checkpoint`` as a NumPy archive from which
    ``mdapy.mlip.train_mirap`` can start a fine-tuning; returns the model.

    The arrays are the trained parameters, the energy references ``e_ref`` and
    the scaling of the descriptor (``q_mean``, ``q_inv_std``; of a message
    layer ``mp.m_mean``, ``mp.m_inv_std``), each under its name in the
    ``state_dict`` and in the precision of the checkpoint. ``header`` is a JSON
    text: ``format`` and its ``version``, the version of ``mirap`` that wrote
    the file, and ``model``, the resolved configuration, of a ZBL takeover with
    the windows of the model.

    A model with MIRAP-X layers, magnetic moments, charge or several message
    layers raises ValueError: MDAPY does not start from these."""
    from . import report, takeover
    from .train import load_model

    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)["state_dict"]
    model = load_model(checkpoint, dtype=saved["e_ref"].dtype)
    has = {"MIRAP-X layers (xnet)": model.xnet is not None,
           "magnetic moments (spin)": model.spin is not None,
           "charge": model.charge is not None,
           "several message layers (mp.layers)": len(model.mp_stack) > 1}
    has = [what for what, there in has.items() if there]
    if has:
        raise ValueError(f"{checkpoint}: MDAPY does not train a model with {' and '.join(has)}; "
                         "fine-tune it with mirap train (init_from)")
    arrays = {k: p for k, p in model.named_parameters() if p.numel()}
    arrays.update((k, b) for k, b in model.named_buffers()
                  if k in ("q_mean", "q_inv_std", "mp.m_mean", "mp.m_inv_std"))
    cfg = dataclasses.asdict(model.cfg)
    if takeover.is_auto(cfg["zbl_takeover"]):       # a model that saw no data has the default window
        cfg["zbl_takeover"] = list(takeover.DEFAULT)
    header = {"format": TRAINING_FORMAT, "version": TRAINING_VERSION, "mirap": report.version(),
              "model": cfg}
    # written whole, then renamed
    with open(f"{path}.tmp", "wb") as f:
        np.savez(f, header=np.array(json.dumps(header)),
                 **{k: v.detach().numpy() for k, v in arrays.items()})
    os.replace(f"{path}.tmp", path)
    return model


def main(argv: List[str] = None):
    import sys

    from .train import load_model

    argv = list(sys.argv[1:] if argv is None else argv)
    training = "--training" in argv
    if training and len(argv) == 3 and argv[1] == "--training" and argv[2].endswith(".npz"):
        try:
            model = export_training(argv[0], argv[2])
        except ValueError as error:
            raise SystemExit(f"mirap export: {error}")
        print(f"wrote {argv[2]}: the parameters of {len(model.cfg.type_names)} elements for a "
              "fine-tuning by MDAPY (train_mirap, start)")
        return 0
    opts = {}
    for flag in ("--composition", "--elements"):      # each takes the words up to the next flag
        if flag in argv:
            k = argv.index(flag)
            e = next((j for j in range(k + 1, len(argv)) if argv[j].startswith("--")),
                     len(argv))
            opts[flag] = argv[k + 1:e]
            argv = argv[:k] + argv[e:]
    elements, comp = opts.get("--elements"), opts.get("--composition")
    if training or len(argv) != 2 or elements == [] or comp == []:
        print("usage: mirap export CHECKPOINT.pt MODEL.txt[.xz] [--elements El1 El2 ...]\n"
              "       [--composition El1 El2 ... | El1:x1 El2:x2 ...]   (MoLE models: merge the\n"
              "       experts for this fixed composition; plain names = equal parts. Without it the\n"
              "       file keeps the experts and the MD engine merges them for the simulated atoms)\n"
              "   or: mirap export CHECKPOINT.pt --training MODEL.npz   (the parameters, for a\n"
              "       fine-tuning by MDAPY)")
        return 2
    model = load_model(argv[0], dtype=torch.float64)
    note = ""
    if model.cfg.mole_experts and comp is None:
        note = (f", {model.cfg.mole_experts} composition experts kept (merged by the MD engine for the "
                f"composition of the simulated atoms)")
    elif model.cfg.mole_experts:
        from .mole import expert_weights, merge, parse_composition
        c = parse_composition(comp)
        alpha = expert_weights(model, c)
        model = merge(model, c)
        note = (f", MoLE merged for {' '.join(f'{k}:{v:g}' for k, v in c.items())} "
                f"(alpha {' '.join(f'{float(a):.3f}' for a in alpha)})")
    elif comp is not None:
        note = " (--composition ignored: the model has no MoLE experts)"
    export_mirap(model, argv[1], elements)
    names = elements or model.cfg.type_names
    print(f"wrote {argv[1]}: {len(names)} elements "
          f"({' '.join(names) if len(names) <= 12 else ' '.join(names[:12]) + ' ...'}), "
          f"descriptor D = {model.dim}" + note)
    if model.spin is not None:
        print("note: a model with magnetic moments ('mirap 5'): pair_style mirap/kk does not read it")
        return 0
    if model.xnet is not None:
        print("note: a MIRAP-X model ('mirap 6'), for MDAPY's calculator MIRAP: pair_style mirap/kk does not read "
              "it (LAMMPS: mirap lammps_mliap or mirap export_pt2)")
        return 0
    from .envelope import check
    why = check(model)
    if why:
        print("note: outside the envelope of pair_style mirap/kk (" + "; ".join(why) + "): those readouts run "
              "on its generic kernels unless the build has their generated readout (kokkos/tools/gen_atom.py)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
