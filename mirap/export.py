# Copyright 2025 Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""
Export a trained MIRAP model to the text file read by the MD kernel
(``pair_style mirap/kk``), and a reference evaluator of that file.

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
(angular list). Any other header is refused.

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

**Compressed files.** A file name ending in ``.xz``, ``.gz`` or ``.bz2`` is
written and read compressed; ``pair_style mirap/kk`` reads such a file through
the decompressor of LAMMPS.
"""

import bz2
import gzip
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
    return _readout_blocks(model.readout, True)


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

def _num(xs) -> str:
    return " ".join(f"{float(x):.10e}" for x in np.asarray(xs, dtype=np.float64).reshape(-1))


def _write_readout(out: List[str], ro, W: Sequence[int], blocks: List[Tuple]):
    """The mix, probe and feature lines of a readout (``ro`` None: scalars
    only, a message layer with l_max 0)."""
    L = len(W) - 1
    for l in range(1, L + 1):
        m = ro.mix[l]
        mm = m.detach().double() if m.numel() else torch.zeros(W[l], W[l], dtype=torch.float64)
        out.append(f"mix {l} {W[l]} " + _num(mm))
    for l in range(1, L + 1):
        v = ro.probe[l]
        if v.numel():
            out.append(f"probe {l} {W[l]} {ro.ranks[l]} " + _num(v.detach()))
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


def _write_message_layer(out: List[str], t: int, layer, d_in: int, sel: List[int]):
    """The ``message t`` block of layer ``layer`` (input size ``d_in``)."""
    mc = layer.mc
    W = list(layer.widths)
    out.append(f"message {t}")
    out.append(f"cutoff {layer.rc!r}")
    out.append(f"basis {mc.n_basis}")
    out.append(f"widths {len(W)} " + " ".join(map(str, W)))
    out.append("coef " + _num(message_coefficients(layer)[np.ix_(sel, sel)]))
    H, k = mc.hidden, mc.channels
    out.append(f"feature_net {H} {k} {d_in}")
    out.append("w1 " + _num(layer.w_h1.detach()))
    out.append("b1 " + _num(layer.type_emb_h.detach()[sel]))
    if H > 0:
        out.append("w2 " + _num(layer.w_h2.detach()))
    if layer.readout is None:
        _write_readout(out, None, W, [("scalar", W[0])])
    else:
        _write_readout(out, layer.readout, W, _readout_blocks(layer.readout, False))
    out.append(f"descriptor {layer.dim}")
    out.append("m_mean " + _num(layer.m_mean))
    out.append("m_inv_std " + _num(layer.m_inv_std))


@torch.no_grad()
def export_mirap(model: MIRAPModel, path: str, elements: Optional[Sequence[str]] = None):
    """Write ``model`` in the kernel's text format (see module docstring).

    ``elements``: write only these elements (in this order), a smaller file
    for a many-element model. The pair style selects the elements a
    simulation maps by itself, so this is optional."""
    cfg, ro = model.cfg, model.readout
    if cfg.xnet is not None:
        raise NotImplementedError(
            "mirap.export: MIRAP-X (xnet) has no LAMMPS file format; run it through the "
            "ASE calculators")
    if model.spin is not None:
        raise NotImplementedError("mirap.export: pair_style mirap/kk has no magnetic moments yet (a model "
                                  "with spin); run it through MIRAPCalculator")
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
    out = ["mirap 4", f"types {T} " + " ".join(names[i] for i in sel)]
    if cfg.cutoff_radial_per_type:
        vals = [v for i in sel for v in (cfg.cutoff_radial_per_type[i], cfg.cutoff_angular_per_type[i])]
        out.append(f"cutoff_per_type {T} " + _num(vals))
    else:
        out.append(f"cutoff {cfg.cutoff_radial} {cfg.cutoff_angular}")
    out.append(f"basis {model.n_basis}")
    out.append(f"widths {L + 1} " + " ".join(map(str, W)))
    for tag in ("rad", "ang"):
        out.append(f"coef_{tag} " + _num(pair_coefficients(model, tag)[np.ix_(sel, sel)]))
    _write_readout(out, ro, W, _feature_blocks(model))
    D = model.dim
    out.append(f"descriptor {D}")
    out.append("q_mean " + _num(model.q_mean))
    out.append("q_inv_std " + _num(model.q_inv_std))
    # message layers: layer t reads [q̂, m̂^(1), .., m̂^(t-1)], the net all of them
    if layers:
        out.append(f"message_layers {len(layers)}")
    for t, layer in enumerate(layers):
        _write_message_layer(out, t + 1, layer, D, sel)
        D += layer.dim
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
                out.append(_num(wk[:D]))
                out.append(_num((emb @ wk[D:] + bk)[sel]))     # (T, H_1)
            else:
                out.append(_num(wk))
                out.append(_num(bk))
    out.append(_num(model.w_out[sel]))
    out.append(_num(model.e_ref[sel]))
    if cfg.readout_linear:
        out.append("linear " + _num(model.lin_w.double()[sel]))
    if experts:
        g = [model.mole_emb.double()[sel]] + [getattr(model, k).double() for k in
                                              ("mole_w1", "mole_b1", "mole_w2", "mole_b2")]
        out.append(f"gate {g[0].shape[1]} {g[1].shape[1]} " + " ".join(_num(x) for x in g))
    if model.has_zbl:
        z = torch.cat([torch.stack([model.zbl_zizj_pair, model.zbl_a_inv_pair,
                                    model.zbl_rc_inner_pair, model.zbl_rc_outer_pair], -1),
                       _zbl_para(model)], -1).double()             # (T, T, 12)
        out.append("zbl " + _num(z[sel][:, sel]))
    if model.has_takeover:
        w = torch.stack([model.takeover_rin_pair, model.takeover_rout_pair], -1).double()   # (T, T, 2)
        out.append("takeover " + _num(w[sel][:, sel]))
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


def read_mirap(path: str) -> Dict:
    """Parse an exported file into a dict of numpy arrays and index tables."""
    with open_model_file(path) as f:
        tk = _Tokens(f.read())
    tk.expect("mirap")
    version = tk.int()
    if version != 4:
        raise ValueError(f"MIRAP model file: unsupported header 'mirap {version}': only 'mirap 4' is "
                         "read (re-export the model with this version of mirap)")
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
    m["mix"], m["probe"], blocks = _read_readout(tk, L)
    tk.expect("descriptor")
    D = tk.int()
    tk.expect("q_mean")
    m["q_mean"] = tk.floats(D)
    tk.expect("q_inv_std")
    m["q_inv_std"] = tk.floats(D)
    m["mp"] = []
    if tk.peek() == "message_layers":
        tk.word()
        d_fit = D
        for t in range(tk.int()):
            lay = _read_message_layer(tk, t + 1, T)
            if lay["d_in"] != d_fit:
                raise ValueError(f"MIRAP model file: message layer {t + 1} reads {lay['d_in']} "
                                 f"inputs, the layers before it give {d_fit}")
            m["mp"].append(lay)
            d_fit += lay["D"]
    D_fit = D + sum(lay["D"] for lay in m["mp"])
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
                     types, tap: Optional[Dict] = None) -> torch.Tensor:
    """Per-atom energies from the parsed file, written the way the kernel
    computes them (per-pair coefficient tables, feature program). Torch ops,
    so forces follow by autograd for testing. ``types`` are all atoms of the
    structure: a model with experts is merged for their composition.
    ``tap``: a dict that a model with one message layer fills like
    :class:`mirap.mp.MessagePassing` (for :func:`mirap.model.message_virial`)."""
    from .harmonics import real_harmonics
    dt = rij_rad.dtype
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
    feats = _program(m, A0, X, [s0, sa], N, dt)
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


def _program(m: Dict, A0, X, extra, N: int, dt) -> List[torch.Tensor]:
    """The feature program of a readout (``m``: its mix, probe and blocks)
    on the normalised scalars A0 (N, W_0) and moments X[l] (N, 2l+1, W_l);
    ``extra``: the values of a ``norm`` block."""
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
    return feats


def main(argv: List[str] = None):
    import sys

    from .train import load_model

    argv = list(sys.argv[1:] if argv is None else argv)
    opts = {}
    for flag in ("--composition", "--elements"):      # each takes the words up to the next flag
        if flag in argv:
            k = argv.index(flag)
            e = next((j for j in range(k + 1, len(argv)) if argv[j].startswith("--")),
                     len(argv))
            opts[flag] = argv[k + 1:e]
            argv = argv[:k] + argv[e:]
    elements, comp = opts.get("--elements"), opts.get("--composition")
    if len(argv) != 2 or elements == [] or comp == []:
        print("usage: mirap export CHECKPOINT.pt MODEL.txt[.xz] [--elements El1 El2 ...]\n"
              "       [--composition El1 El2 ... | El1:x1 El2:x2 ...]   (MoLE models: merge the\n"
              "       experts for this fixed composition; plain names = equal parts. Without it the\n"
              "       file keeps the experts and the pair style merges them for the simulated atoms)")
        return 2
    model = load_model(argv[0], dtype=torch.float64)
    note = ""
    if model.cfg.mole_experts and comp is None:
        note = (f", {model.cfg.mole_experts} composition experts kept (merged by the pair style for the "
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
    from .envelope import check
    why = check(model)
    if why:
        print("note: outside the envelope of pair_style mirap/kk (" + "; ".join(why) + "): those readouts run "
              "on its generic kernels unless the build has their generated readout (kokkos/tools/gen_atom.py)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
