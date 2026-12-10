# Copyright 2025 Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Generate straight-line atom-stage kernels (readout forward / backward) of
pair_style mirap/kk for one model architecture.

usage: gen_atom.py MODEL_TXT OUT_DIR [--slot N] [--name NAME] [--mp G] [El1 El2 ...]
writes OUT_DIR/mirap_gen<N>.h and mirap_gen<N>_{fwd,bwd,fwdw,bwdw}.inc

A build of the pair style carries up to five generated readouts, one per
slot: 1, 2, 4 and 5 are the S, M, L and XL tiers of the default build
(kokkos/src, written by kokkos/tools/gen_tiers.sh), 3 (the default here) the
readout of one more architecture a build adds with MIRAP_GEN_DIR
(kokkos/install.sh). The macros of slot N are MIRAP_GEN<N>_*; NAME (default:
the model file's name) heads the generated files and is printed by the pair
style when the slot matches a model. The readouts of a model's message layers
go to mirap_gen_mp<G>, from G = 1 (MIRAP_GEN_DIR: 1 and 2) or the --mp G given
(3: the XL tier's).

The generated code depends on the architecture only: neither on the elements
a simulation maps in pair_coeff nor on their number (the element names are
optional and change nothing).

The feature program of the model file is flattened exactly as
mirap_model_kk.cpp does (same term arrays), every Z entry, probe and adjoint
becomes a named local variable, and every index and coupling coefficient a
compile-time constant; the model's weights (mix, probes, radial
coefficients, scaling) are still read from device memory, so one build
serves every model of the same architecture. The architecture is identified
by an FNV-1a checksum over the flattened program and its term weights
(literals in the emitted code; rounded to float32), computed the same way by
the C++ parser; on a mismatch the pair style uses its architecture-independent
readout (mirap_dr2_kk.h), or its generic kernels outside that readout's envelope.
"""
import os
import struct
import sys


from mirap.export import read_mirap, select_elements

FNV_OFF, FNV_PRIME, MASK = 1469598103934665603, 1099511628211, (1 << 64) - 1


def fnv(ints):
    h = FNV_OFF
    for v in ints:
        v &= 0xFFFFFFFF
        for sh in (0, 8, 16, 24):
            h ^= (v >> sh) & 0xFF
            h = (h * FNV_PRIME) & MASK
    return h


def weight_words(terms, at):
    """The weights (item ``at``) of the terms, rounded to float32, as 32-bit
    words: the emitted code has them as literals. The rounding keeps the
    last-bit differences of the coefficients between platforms (the Gaunt
    coefficients come from a quadrature) out of the checksum."""
    return [struct.unpack("<I", struct.pack("<f", float(t[at])))[0] for t in terms]


class Program:
    """The flattened feature program (mirrors MIRAPKK::read_mirap)."""

    def __init__(self, m):
        self.m = m
        T, W, L = m["T"], m["W"], m["L"]
        self.T, self.KR, self.W, self.L = T, m["K"], W, L
        self.ang_off, self.zx_off, self.zp_off, self.K, self.pid = {}, {}, {}, {}, {}
        s = 0
        for l in range(1, L + 1):
            self.ang_off[l] = s
            s += (2 * l + 1) * W[l]
        self.S_ang = s
        z = 0
        for l in range(1, L + 1):
            self.zx_off[l] = z
            z += (2 * l + 1) * W[l]
        self.mix_off, self.probe_off = {}, {}
        mo = 0
        for l in range(1, L + 1):
            self.mix_off[l] = mo
            mo += W[l] * W[l]
        po = 0
        for l in range(1, L + 1):
            v = m["probe"][l]
            if v is None:
                self.K[l], self.pid[l], self.zp_off[l] = W[l], 1, self.zx_off[l]
                self.probe_off[l] = po
            else:
                self.K[l], self.pid[l], self.zp_off[l] = v.shape[1], 0, z
                self.probe_off[l] = po
                z += (2 * l + 1) * v.shape[1]
                po += W[l] * v.shape[1]
        self.Z_size = z
        self.n_mix, self.n_probe = mo, po
        def zx(l, mm, c):
            return self.zx_off[l] + mm * W[l] + c
        def zp(l, mm, k):
            return self.zp_off[l] + mm * self.K[l] + k
        self.quad, self.cub, self.inter, self.sq = [], [], [], []
        # the triple blocks' structure (their features as sum_k Q_k(a, b) z(l3, k, c), Q_k(a, b) =
        # sum_ij g_ijk z(l1, i, a) z(l2, j, b) shared by the features of one (a, b)): per block the Gaunt
        # nonzeros (i, j, k, g) and the probe-index entries [(f, a, b, c, scale)]
        self.tri = []
        self.zp = zp
        f, ninter = 0, 0
        self.n_scalar, self.f_s0, self.f_sa = 0, -1, -1
        for b in m["blocks"]:
            kind = b[0]
            if kind == "scalar":
                self.n_scalar = b[1]
                f += b[1]
            elif kind == "gram":
                l = b[1]
                for c1, c2, sc in b[2]:
                    for mm in range(2 * l + 1):
                        self.quad.append((f, zx(l, mm, c1), zx(l, mm, c2), sc))
                    f += 1
            elif kind == "triple":
                (l1, l2, l3), nz, ent = b[1], b[2], b[3]
                blk = {"l": (l1, l2, l3), "nz": list(nz), "ent": []}
                for a, bb, c, sc in ent:
                    for i, j, k, g in nz:
                        self.cub.append((f, zp(l1, i, a), zp(l2, j, bb), zp(l3, k, c), sc * g))
                    blk["ent"].append((f, a, bb, c, sc))
                    f += 1
                self.tri.append(blk)
            elif kind == "coupling":
                (l1, l2, LL), ent, per_m = b[1], b[2], b[3]
                for a, bb in ent:
                    for mm in range(2 * LL + 1):
                        k = ninter
                        ninter += 1
                        for i, j, g in per_m[mm]:
                            self.inter.append((k, zp(l1, i, a), zp(l2, j, bb), g))
                        self.sq.append((f, k))
                    f += 1
            elif kind == "diag":
                l, w = b[1], b[2]
                for c in range(w):
                    for mm in range(2 * l + 1):
                        self.quad.append((f, zx(l, mm, c), zx(l, mm, c), 1.0))
                    f += 1
            elif kind == "diag_triple":
                (l1, l2, l3), C, nz = b[1], b[2], b[3]
                for c in range(C):
                    for i, j, k, g in nz:
                        self.cub.append((f, zx(l1, i, c), zx(l2, j, c), zx(l3, k, c), g))
                    f += 1
            elif kind == "norm":
                self.f_s0, self.f_sa = f, f + 1
                f += 2
        self.D, self.n_inter = f, ninter
        assert self.D == m["D"]
        # buffers of the emitted code: raw sums (angular block at OX), their
        # adjoints, the first column of the features in the net's input; a
        # message layer (set_message) has its own
        # raw row [X (S_ang) | sum chi^2 (2) | G (T K_R)]: the angular block and the normalisers at
        # fixed offsets, the radial type sums of the run's elements behind them (T a run-time value,
        # the member T of the pair style: one readout for any number of elements)
        self.mp, self.OX, self.raw, self.abar, self.qoff = False, 0, "d_raw", "d_abar", 0
        self.GS = self.S_ang + 2

    def set_message(self):
        """Message-layer readout (MIRAP-MP): raw moments [A_0 (W_0) | A_l>=1 |
        sum chi^2] in ml.raw, one normaliser for every degree, the scalar
        features A_0 / s directly (no radial type sums), adjoints in d_mp_bar,
        features at the running layer's columns of the net's input (ml.qoff:
        one generated readout serves every layer of the same program), the
        layer's own mix, probes and scaling (ml.*)."""
        self.mp, self.OX, self.raw, self.abar, self.qoff = True, self.W[0], "ml.raw", "d_mp_bar", _QOff()

    def checksum(self):
        ints = [self.KR, self.L] + [self.W[l] for l in range(self.L + 1)]
        ints += [self.K[l] for l in range(1, self.L + 1)] + [self.pid[l] for l in range(1, self.L + 1)]
        ints += [self.n_scalar, self.f_s0, self.f_sa,
                 self.D, self.n_inter, self.Z_size, len(self.quad), len(self.cub),
                 len(self.inter), len(self.sq)]
        for t in self.quad:
            ints += list(t[:3])
        for t in self.cub:
            ints += list(t[:4])
        for t in self.inter:
            ints += list(t[:3])
        for t in self.sq:
            ints += list(t)
        ints += weight_words(self.quad, 3) + weight_words(self.cub, 4) + weight_words(self.inter, 3)
        return fnv(ints)


def lit(x):
    return f"MIRAP_FLOAT({float(x):.17g})"


def emit_head(p, out):
    """Element, normalisers and the scalar channels A0."""
    if p.mp:
        emit_norm(p, out)
        emit_a0(p, out)
        return
    KR, W = p.KR, p.W
    OX = p.OX
    out.append("const int ti = d_type_map(type(d_ilist(ii)));")
    out.append(f"const MIRAP_FLOAT s0 = Kokkos::sqrt({p.raw}(ii, {OX + p.S_ang}) + MIRAP_FLOAT(0.25));")
    out.append(f"const MIRAP_FLOAT sa = Kokkos::sqrt({p.raw}(ii, {OX + p.S_ang + 1}) + MIRAP_FLOAT(0.25));")
    out.append("const MIRAP_FLOAT i0 = MIRAP_FLOAT(1) / s0, ia = MIRAP_FLOAT(1) / sa;")
    out.append(f"MIRAP_FLOAT a0[{W[0]}];")
    out.append(f"for (int c = 0; c < {W[0]}; c++) a0[c] = 0;")
    out.append(f"for (int b = 0; b < T; b++) for (int k = 0; k < {KR}; k++) {{")
    out.append(f"  const MIRAP_FLOAT g = {p.raw}(ii, {p.GS} + b * {KR} + k);")
    out.append(f"  const int base = ((ti * T + b) * {KR} + k) * {W[0]};")
    out.append("#pragma unroll")
    out.append(f"  for (int c = 0; c < {W[0]}; c++) a0[c] += g * d_coef_rad(base + c);")
    out.append("}")
    out.append(f"for (int c = 0; c < {W[0]}; c++) a0[c] *= i0;")


def emit_state(p, out):
    """Normalisers, A0, normalised X, mixed moments z*, probes, I*."""
    W, L = p.W, p.L
    OX = p.OX
    emit_head(p, out)
    # normalised X as x<index>
    for l in range(1, L + 1):
        for mm in range(2 * l + 1):
            for c in range(W[l]):
                k = p.ang_off[l] + mm * W[l] + c
                out.append(f"const MIRAP_FLOAT x{k} = {p.raw}(ii, {OX + k}) * ia;")
    # mixed moments
    for l in range(1, L + 1):
        wl, mo = W[l], p.mix_off[l]
        for mm in range(2 * l + 1):
            for c2 in range(wl):
                terms = [f"x{p.ang_off[l] + mm * wl + c2}"]
                terms += [f"x{p.ang_off[l] + mm * wl + c} * {cmix(p, mo + c * wl + c2)}" for c in range(wl)]
                out.append(f"MIRAP_FLOAT z{p.zx_off[l] + mm * wl + c2} = {' + '.join(terms)};")
    # probes
    for l in range(1, L + 1):
        if p.pid[l]:
            continue
        wl, kl, vo = W[l], p.K[l], p.probe_off[l]
        for mm in range(2 * l + 1):
            for k in range(kl):
                terms = [f"z{p.zx_off[l] + mm * wl + c} * {cprobe(p, vo + c * kl + k)}" for c in range(wl)]
                out.append(f"MIRAP_FLOAT z{p.zp_off[l] + mm * kl + k} = {' + '.join(terms)};")
    # coupled components
    by_k = {}
    for k, u, v, g in p.inter:
        by_k.setdefault(k, []).append(f"{lit(g)} * z{u} * z{v}")
    for k in range(p.n_inter):
        out.append(f"const MIRAP_FLOAT I{k} = {' + '.join(by_k.get(k, ['MIRAP_FLOAT(0)']))};")


# model coefficients read with compile-time indices (mix, probes, feature
# scale and shift) live by value in the functor (kc.v), i.e. in the kernel
# parameter bank, where an FFMA reads them without a load instruction.
# Layout: [mix | probe | scale (D) | shift (D)]; views when it gets too big
CONST_MAX = 6144
SLOTS = (1, 2, 3, 4, 5)           # 1, 2, 4, 5: the tiers of every build; 3: MIRAP_GEN_DIR


def const_layout(p):
    n_mix, n_probe = p.n_mix, p.n_probe
    n = n_mix + n_probe + 2 * p.D
    return n_mix, n_probe, n, n <= CONST_MAX


def cmix(p, k):
    if p.mp:
        return f"ml.mix({k})"
    return f"kc.v[{k}]" if const_layout(p)[3] else f"d_mix({k})"


def cprobe(p, k):
    if p.mp:
        return f"ml.probe({k})"
    n_mix, _, _, ok = const_layout(p)
    return f"kc.v[{n_mix + k}]" if ok else f"d_probe({k})"


def cscale(p, f):
    if p.mp:
        return f"ml.m_inv_std({f})"
    n_mix, n_probe, _, ok = const_layout(p)
    return f"kc.v[{n_mix + n_probe + f}]" if ok else f"d_q_inv_std({f})"


def cshift(p, f):
    if p.mp:
        return f"ml.m_shift({f})"
    n_mix, n_probe, _, ok = const_layout(p)
    return f"kc.v[{n_mix + n_probe + p.D + f}]" if ok else f"(-d_q_mean({f}) * d_q_inv_std({f}))"


def pair_groups(terms):
    """Greedy grouping of cubic terms (c, (u, v, w)) by a shared index pair:
    [((a, b), [(c, w), ...]), ...], so that sum c z_u z_v z_w becomes
    sum z_a z_b (sum c z_w), one FFMA per term."""
    rem = [(c, tuple(sorted(t))) for c, t in terms]
    out = []
    while rem:
        cnt = {}
        for _, t in rem:
            for pr in {(t[0], t[1]), (t[0], t[2]), (t[1], t[2])}:
                cnt[pr] = cnt.get(pr, 0) + 1
        best = max(sorted(cnt), key=lambda pr: cnt[pr])
        grp, keep = [], []
        for c, t in rem:
            if best in {(t[0], t[1]), (t[0], t[2]), (t[1], t[2])}:
                r = list(t)
                r.remove(best[0])
                r.remove(best[1])
                grp.append((c, r[0]))
            else:
                keep.append((c, t))
        out.append((best, grp))
        rem = keep
    return out


# The triple features of one probe pair (a, b) as sum_k Q_k z(l3, k, c) with Q_k(a, b) = sum_ij g_ijk z(l1, i, a)
# z(l2, j, b) computed once for them (and its adjoint once in the backward): fewer cubic terms
def tri_groups(p):
    """The factored triples: per triple block and probe pair (a, b) {"l3", "es": [(f, c, scale)], "qk": {k: [(g,
    u, v)]}}, the features of a group consecutive."""
    groups = []
    for blk in p.tri:
        l1, l2, l3 = blk["l"]
        byab = {}
        for f, a, b, c, sc in blk["ent"]:
            byab.setdefault((a, b), []).append((f, c, sc))
        for (a, b), es in byab.items():
            qk = {}
            for i, j, k, g in blk["nz"]:
                qk.setdefault(k, []).append((g, p.zp(l1, i, a), p.zp(l2, j, b)))
            fs = [f for f, _, _ in es]
            assert fs == list(range(fs[0], fs[0] + len(fs))), "the features of a probe pair are not consecutive"
            groups.append({"l3": l3, "es": es, "qk": qk})
    of = {f: n for n, g in enumerate(groups) for f, _, _ in g["es"]}
    return groups, of


def tri_zset(p, g):
    zz = set()
    for terms in g["qk"].values():
        for _, u, v in terms:
            zz.update((u, v))
    for _, c, _ in g["es"]:
        zz.update(p.zp(g["l3"], k, c) for k in g["qk"])
    return zz


def tri_fwd_code(p, g, z, store):
    """The group's Q_k and its features (z(e): an entry's expression; store(f, expr))."""
    out = [f"const MIRAP_FLOAT q{k} = " + " + ".join(f"{lit(gg)} * {z(u)} * {z(v)}" for gg, u, v in t) + ";"
           for k, t in sorted(g["qk"].items())]
    for f, c, sc in g["es"]:
        e = " + ".join(f"q{k} * {z(p.zp(g['l3'], k, c))}" for k in sorted(g["qk"]))
        out.append(store(f, f"{lit(sc)} * ({e})"))
    return out


def gen_fwd(p):
    out = []
    emit_state(p, out)
    tg, tof = tri_groups(p)
    feats = {}
    for f, u, v, c in p.quad:
        feats.setdefault(f, []).append(f"{lit(c)} * z{u} * z{v}")
    cub_f = {}
    for f, u, v, w, c in p.cub:
        if f not in tof:
            cub_f.setdefault(f, []).append((c, (u, v, w)))
    for f, ts in cub_f.items():
        for (a, b), grp in pair_groups(ts):
            inner = " + ".join(f"{lit(c)} * z{w}" for c, w in grp)
            feats.setdefault(f, []).append(f"z{a} * z{b} * ({inner})")
    for f, k in p.sq:
        feats.setdefault(f, []).append(f"I{k} * I{k}")
    fz = {}
    for f, u, v, c in p.quad:
        fz.setdefault(f, set()).update((u, v))
    for f, u, v, w, c in p.cub:
        fz.setdefault(f, set()).update((u, v, w))
    for f in range(p.D):
        if f in tof:                     # a factored triple group: at its first feature
            g = tg[tof[f]]
            if f == g["es"][0][0]:
                out.append("{")
                if "fwd" in OPAQUE:
                    out.append(opaque(tri_zset(p, g)))
                out.extend(tri_fwd_code(p, g, lambda e: f"z{e}", lambda ff, e: f"MIRAP_QSTORE({p.qoff + (ff)}, "
                                        f"({e}) * {cscale(p, ff)} + {cshift(p, ff)});"))
                out.append("}")
            continue
        if "fwd" in OPAQUE and fz.get(f):
            out.append(opaque(fz[f]))
        if f < p.n_scalar:
            e = f"a0[{f}]"
        elif f == p.f_s0:
            e = "s0"
        elif f == p.f_sa:
            e = "sa"
        else:
            e = " + ".join(feats.get(f, ["MIRAP_FLOAT(0)"]))
        # MIRAP_QSTORE: the pair style stores q
        out.append(f"MIRAP_QSTORE({p.qoff + (f)}, ({e}) * {cscale(p, f)} + {cshift(p, f)});")
    return out


def gen_bwd(p):
    W, L = p.W, p.L
    OX = p.OX
    out = []
    emit_state(p, out)
    # the scalar part first: radial type-sum adjoints and the s0 normaliser's adjoint depend only on
    # the scalar features and s0, so a0 and their adjoints die right here
    for f in list(range(p.n_scalar)) + [x for x in (p.f_s0, p.f_sa) if x >= 0]:
        out.append(f"const MIRAP_FLOAT ob{f} = MIRAP_QBAR({p.qoff + (f)}) * {cscale(p, f)};")
    if p.mp:
        # message layer: dE/dA_0 = ob / s; its share of the normaliser in t0
        for c in range(p.n_scalar):
            out.append(f"{p.abar}(ii, {c}) = ob{c} * i0;")
        t0 = " + ".join(f"ob{c} * a0[{c}]" for c in range(p.n_scalar)) or "MIRAP_FLOAT(0)"
        out.append(f"const MIRAP_FLOAT t0 = {t0};")
    else:
        emit_bwd_scalar(p, out)
    # adjoints as mutable locals, accumulated feature by feature, so each
    # dE/dq_f is live only while its terms are processed
    for zi in range(p.Z_size):
        out.append(f"MIRAP_FLOAT zb{zi} = 0;")
    for k in range(p.n_inter):
        out.append(f"MIRAP_FLOAT Ib{k} = 0;")
    tg, tof = tri_groups(p)
    per_f = {}
    for f, u, v, c in p.quad:
        per_f.setdefault(f, []).append(("q", u, v, c))
    for f, u, v, w, c in p.cub:
        per_f.setdefault(f, []).append(("c", u, v, w, c))
    for f, k in p.sq:
        per_f.setdefault(f, []).append(("s", k))
    n_f = 0
    for f in sorted(per_f):
        if f in tof and f != tg[tof[f]]["es"][0][0]:
            continue
        if SYNC and n_f and n_f % SYNC == 0:
            out.append("MIRAP_GEN_SYNC();")
        n_f += 1
        if f in tof:                    # a factored triple group
            out.extend(tri_bwd_code(p, tg[tof[f]], lambda e: f"z{e}", lambda e: f"zb{e}",
                                    "bwd" in OPAQUE, lambda e: True))
            continue
        out.append("{")
        out.append(f"const MIRAP_FLOAT ob = MIRAP_QBAR({p.qoff + (f)}) * {cscale(p, f)};")
        for t in per_f[f]:
            if t[0] == "q":
                _, u, v, c = t
                if u == v:
                    out.append(f"zb{u} += {lit(2 * c)} * ob * z{u};")
                else:
                    out.append(f"zb{u} += {lit(c)} * ob * z{v}; zb{v} += {lit(c)} * ob * z{u};")
            elif t[0] == "c":
                _, u, v, w, c = t
                out.append(f"zb{u} += {lit(c)} * ob * z{v} * z{w}; zb{v} += {lit(c)} * ob * z{u} * z{w}; "
                           f"zb{w} += {lit(c)} * ob * z{u} * z{v};")
            else:
                out.append(f"Ib{t[1]} += MIRAP_FLOAT(2) * ob * I{t[1]};")
        out.append("}")
    for k, u, v, g in p.inter:
        out.append(f"zb{u} += {lit(g)} * Ib{k} * z{v}; zb{v} += {lit(g)} * Ib{k} * z{u};")
    # probe adjoints feed the mixed-moment adjoints
    for l in range(1, L + 1):
        wl, kl, vo = W[l], p.K[l], p.probe_off[l]
        for mm in range(2 * l + 1):
            for c in range(wl):
                zi = p.zx_off[l] + mm * wl + c
                if not p.pid[l]:
                    terms = [f"zb{p.zp_off[l] + mm * kl + k} * {cprobe(p, vo + c * kl + k)}" for k in range(kl)]
                    out.append(f"zb{zi} += {' + '.join(terms)};")
    # mix backwards -> adjoints of the normalised X, written at once; the
    # normaliser sum reloads X instead of keeping it live
    out.append("MIRAP_FLOAT ta = 0;")
    for l in range(1, L + 1):
        wl, mo = W[l], p.mix_off[l]
        for mm in range(2 * l + 1):
            for c in range(wl):
                k = p.ang_off[l] + mm * wl + c
                terms = [f"zb{p.zx_off[l] + mm * wl + c}"]
                terms += [f"{cmix(p, mo + c * wl + c2)} * zb{p.zx_off[l] + mm * wl + c2}" for c2 in range(wl)]
                out.append(f"{{ const MIRAP_FLOAT v = {' + '.join(terms)}; "
                           f"ta += v * {p.raw}(ii, {OX + k}); {p.abar}(ii, {OX + k}) = v * ia; }}")
    if p.mp:
        # one normaliser s: dE/d(sum chi^2) = -(t0 + ta / s) / (2 s^2)
        out.append(f"{p.abar}(ii, {OX + p.S_ang}) = -MIRAP_FLOAT(0.5) * ia * ia * (t0 + ta * ia);")
    else:
        sab = f"ob{p.f_sa}" if p.f_sa >= 0 else "MIRAP_FLOAT(0)"
        out.append(f"{p.abar}(ii, {OX + p.S_ang + 1}) = ({sab} - ta * ia * ia) * MIRAP_FLOAT(0.5) * ia;")
    return out


def tri_bwd_code(p, g, z, zb, opq, mine):
    """The adjoints of a factored triple group: Q_k recomputed, Qb_k = sum_c ob_c sc_c z(l3, k, c), zb(l3, k, c)
    += ob_c sc_c Q_k, zb(u) += g Qb_k z(v), zb(v) += g Qb_k z(u); only the entries with mine(e)."""
    l3, es, qk = g["l3"], g["es"], g["qk"]
    out = ["{"]
    if opq:
        out.append(opaque(tri_zset(p, g)))
    for n, (f, c, sc) in enumerate(es):
        out.append(f"const MIRAP_FLOAT ob{n} = MIRAP_QBAR({p.qoff + (f)}) * {lit(sc)} * {cscale(p, f)};")
    w_mine = any(mine(p.zp(l3, k, c)) for _, c, _ in es for k in qk)
    uv_mine = any(mine(u) or mine(v) for t in qk.values() for _, u, v in t)
    if w_mine:
        for k, t in sorted(qk.items()):
            out.append(f"const MIRAP_FLOAT q{k} = " + " + ".join(f"{lit(gg)} * {z(u)} * {z(v)}" for gg, u, v in t) + ";")
        for n, (f, c, sc) in enumerate(es):
            for k in sorted(qk):
                e = p.zp(l3, k, c)
                if mine(e):
                    out.append(f"{zb(e)} += ob{n} * q{k};")
    if uv_mine:
        for k in sorted(qk):
            out.append(f"const MIRAP_FLOAT qb{k} = " + " + ".join(f"ob{n} * {z(p.zp(l3, k, c))}"
                                                                  for n, (f, c, sc) in enumerate(es)) + ";")
        contrib = {}
        for k, t in sorted(qk.items()):
            for gg, u, v in t:
                if mine(u):
                    contrib.setdefault(u, []).append(f"{lit(gg)} * (qb{k} * {z(v)})")
                if mine(v):
                    contrib.setdefault(v, []).append(f"{lit(gg)} * (qb{k} * {z(u)})")
        for e, terms in sorted(contrib.items()):
            out.append(f"{zb(e)} += {' + '.join(terms)};")
    out.append("}")
    return out if (w_mine or uv_mine) else []


def emit_bwd_scalar(p, out):
    """Layer 1: the radial type-sum adjoints and the s0 normaliser's adjoint
    (ob<c>: dE/dq of the scalar features, scaled)."""
    KR, W, OX = p.KR, p.W, p.OX
    out.append(f"for (int b = 0; b < T; b++) for (int k = 0; k < {KR}; k++) {{")
    out.append(f"  const int base = ((ti * T + b) * {KR} + k) * {W[0]};")
    out.append("  MIRAP_FLOAT v = 0;")
    for c in range(p.n_scalar):
        out.append(f"  v += ob{c} * d_coef_rad(base + {c});")
    out.append(f"  {p.abar}(ii, {p.GS} + b * {KR} + k) = v * i0;")
    out.append("}")
    t0 = " + ".join(f"ob{c} * a0[{c}]" for c in range(p.n_scalar))
    s0b = f"ob{p.f_s0}" if p.f_s0 >= 0 else "MIRAP_FLOAT(0)"
    out.append(f"{p.abar}(ii, {OX + p.S_ang}) = ({s0b} - ({t0}) * i0) * MIRAP_FLOAT(0.5) * i0;")


# MIRAP_OPAQUE barriers (empty asm on the z values a feature / row uses):
# no product of z computed for one feature or row is reused by a later one,
# so none lives across them (common subexpressions of the Gaunt terms
# otherwise pile up in registers and local memory)
OPAQUE = ("fwd", "bwd")
# MIRAP_GEN_SYNC() every SYNC features of the backward: a macro of the pair style
# (a no-op in its thread-per-atom kernels). 0: none
SYNC = 16


def opaque(zs):
    return " ".join(f"MIRAP_OPAQUE(z{z});" for z in sorted(zs))


# ---------------------------------------------------------------------------
# Warp-partitioned team readout (TagMIRAPGenFwdW / GenBwdW, MIRAP_KK_GENW): a
# team of 32 atoms, one per lane, and PW warps. The mixed moments and probes
# (Z) live in team scratch, ZS(k) = Z entry k of the lane's atom (stride 32:
# conflict-free). Each warp runs its own straight-line code (switch on the warp
# index w_), with every scratch offset a compile-time constant:
#   forward:  A. each warp computes the Z rows ((l, m) of the mixed moments
#             with their probes) of its row set into scratch; barrier;
#             B. each warp computes and stores the features of its feature set.
#   backward: A. as the forward; barrier;
#             B. each warp accumulates the adjoints of its own Z entries (a
#             mixed channel of every degree, or a probe channel of one degree)
#             in registers (the terms of every feature that touch them, z of the
#             other factors from scratch) and writes them to scratch; barrier;
#             C. each warp pushes the adjoints of its Z rows through the probes
#             and the mix and writes the raw-moment adjoints; the scalar part
#             (radial adjoints) as further items of the warps; barrier;
#             D. the normaliser adjoints from the warps' partial sums.
# The live set of a warp is its entries' adjoints (~Z / PW) instead of the whole
# Z, its adjoints and I of the thread-per-atom kernels (no local memory).
# MIRAP_WBAR() between features (defined by the kernel: __syncwarp() on CUDA,
# which ptxas does not move loads across; a no-op elsewhere): no scratch
# load or product is kept across them. dE/dq of a warp's features is loaded PF
# features ahead.
# On host backends the same code runs with one atom per team, the warps as a
# loop (MIRAP_GENW_FOR) and stride 1.
PW = 8
PF = 3
# MIRAP_PSYNC() every PSYNC features of a warp's code (0: none): a barrier of the warps
# that run the same partition in the sub-teams of a block (the kernel's choice; a no-op
# with one sub-team), which keeps them together in the instruction cache
PSYNC = 2


def zs(k):
    return f"ZS({k})"


def emit_norm(p, out):
    """Element and normalisers (every thread)."""
    if p.mp:
        out.append("const int ti = d_type_map(type(d_ilist(ii)));")
        out.append(f"const MIRAP_FLOAT sa = Kokkos::sqrt({p.raw}(ii, {p.OX + p.S_ang}) + MIRAP_FLOAT(0.25));")
        out.append("const MIRAP_FLOAT s0 = sa, ia = MIRAP_FLOAT(1) / sa, i0 = ia;")
        out.append("(void) ti; (void) s0; (void) i0;")
        return
    OX = p.OX
    out.append("const int ti = d_type_map(type(d_ilist(ii)));")
    out.append(f"const MIRAP_FLOAT s0 = Kokkos::sqrt({p.raw}(ii, {OX + p.S_ang}) + MIRAP_FLOAT(0.25));")
    out.append(f"const MIRAP_FLOAT sa = Kokkos::sqrt({p.raw}(ii, {OX + p.S_ang + 1}) + MIRAP_FLOAT(0.25));")
    out.append("const MIRAP_FLOAT i0 = MIRAP_FLOAT(1) / s0, ia = MIRAP_FLOAT(1) / sa;")
    out.append("(void) ti; (void) i0;")


def emit_a0(p, out, c0=0, c1=None):
    """The scalar channels A0 (normalised) c0 .. c1-1 as a0[c - c0]."""
    KR, W = p.KR, p.W
    c1 = W[0] if c1 is None else c1
    nc = c1 - c0
    if p.mp:
        out.append(f"MIRAP_FLOAT a0[{nc}];")
        out.append(f"for (int c = 0; c < {nc}; c++) a0[c] = {p.raw}(ii, {c0} + c) * i0;")
        return
    out.append(f"MIRAP_FLOAT a0[{nc}];")
    out.append(f"for (int c = 0; c < {nc}; c++) a0[c] = 0;")
    out.append(f"for (int b = 0; b < T; b++) for (int k = 0; k < {KR}; k++) {{")
    out.append(f"  const MIRAP_FLOAT g = {p.raw}(ii, {p.GS} + b * {KR} + k);")
    out.append(f"  const int base = ((ti * T + b) * {KR} + k) * {W[0]} + {c0};")
    out.append("#pragma unroll")
    out.append(f"  for (int c = 0; c < {nc}; c++) a0[c] += g * d_coef_rad(base + c);")
    out.append("}")
    out.append(f"for (int c = 0; c < {nc}; c++) a0[c] *= i0;")


def z_rows(p):
    """(l, m, mixed-moment entries, probe entries) of every Z row."""
    rows = []
    for l in range(1, p.L + 1):
        for mm in range(2 * l + 1):
            zx = [p.zx_off[l] + mm * p.W[l] + c for c in range(p.W[l])]
            zp = [] if p.pid[l] else [p.zp_off[l] + mm * p.K[l] + k for k in range(p.K[l])]
            rows.append((l, mm, zx, zp))
    return rows


def row_mix_cost(p, row):
    l = row[0]
    return p.W[l] * p.W[l] + (0 if p.pid[l] else p.K[l] * p.W[l]) + 2 * p.W[l] + len(row[3])


def lpt(items, cost, P):
    """Longest-processing-time assignment of items to P bins: [[item, ...]]."""
    bins, load = [[] for _ in range(P)], [0] * P
    for it in sorted(items, key=lambda it: -cost(it)):
        b = min(range(P), key=lambda b: load[b])
        bins[b].append(it)
        load[b] += cost(it)
    return bins, load


def emit_row_z(p, row, out):
    """One Z row into scratch: X~ of the row, its mixed moments, its probes."""
    l, mm, zx, zp = row
    OX = p.OX
    wl, kl, mo, vo = p.W[l], p.K[l], p.mix_off[l], p.probe_off[l]
    out.append("{")
    for c in range(wl):
        out.append(f"const MIRAP_FLOAT xr{c} = {p.raw}(ii, {OX + p.ang_off[l] + mm * wl + c}) * ia;")
    for c2 in range(wl):
        t = [f"xr{c2}"] + [f"xr{c} * {cmix(p, mo + c * wl + c2)}" for c in range(wl)]
        out.append(f"const MIRAP_FLOAT zr{c2} = {' + '.join(t)}; {zs(zx[c2])} = zr{c2};")
    for k, e in enumerate(zp):
        t = [f"zr{c} * {cprobe(p, vo + c * kl + k)}" for c in range(wl)]
        out.append(f"{zs(e)} = {' + '.join(t)};")
    out.append("}")
    out.append("MIRAP_WBAR();")


def feature_terms(p):
    """Per feature: quad terms (u, v, c), cubic groups ((a, b), [(c, w)]), sq components k."""
    quad, cub, sq = {}, {}, {}
    for f, u, v, c in p.quad:
        quad.setdefault(f, []).append((u, v, c))
    for f, u, v, w, c in p.cub:
        cub.setdefault(f, []).append((c, (u, v, w)))
    for f, k in p.sq:
        sq.setdefault(f, []).append(k)
    groups = {f: pair_groups(ts) for f, ts in cub.items()}
    return quad, groups, sq


def gen_fwd_w(p, P):
    quad, groups, sq = feature_terms(p)
    tg, tof = tri_groups(p)
    by_k = {}
    for k, u, v, g in p.inter:
        by_k.setdefault(k, []).append((u, v, g))
    out = []
    emit_norm(p, out)
    # A. Z rows
    rows = z_rows(p)
    bins, _ = lpt(rows, lambda r: row_mix_cost(p, r), P)
    out.append("MIRAP_GENW_FOR {")
    out.append("switch (w_) {")
    for w in range(P):
        out.append(f"case {w}: {{")
        for r in sorted(bins[w], key=lambda r: r[2][0]):
            emit_row_z(p, r, out)
        out.append("} break;")
    out.append("default: break;")
    out.append("}")
    out.append("}")
    out.append("MIRAP_GENW_SYNC();")

    # B. features (the scalar ones, s0 and sA as one item)
    def fcost(f):
        zset = set()
        n = 4
        for u, v, c in quad.get(f, []):
            zset.update((u, v))
            n += 2
        for (a, b), grp in groups.get(f, []):
            zset.update((a, b))
            zset.update(w for _, w in grp)
            n += len(grp) + 2
        for k in sq.get(f, []):
            for u, v, g in by_k.get(k, []):
                zset.update((u, v))
                n += 2
            n += 2
        return n + len(zset)
    # the scalar features in chunks of 16 channels (tuples (c0, c1); s0 and sA with the first)
    CH = 16
    scal = [(c0, min(c0 + CH, p.n_scalar)) for c0 in range(0, max(p.n_scalar, 1), CH)]
    items = scal + [("t", n) for n in range(len(tg))] + \
        [f for f in range(p.D) if f >= p.n_scalar and f not in (p.f_s0, p.f_sa) and f not in tof]
    def is_tri(it):
        return isinstance(it, tuple) and it[0] == "t"
    def cost(it):
        if is_tri(it):
            g = tg[it[1]]
            return 2 * sum(len(t) for t in g["qk"].values()) + 2 * len(g["es"]) * len(g["qk"]) + len(tri_zset(p, g))
        return 4 * p.KR * (2 * (it[1] - it[0]) + 1) + 4 * (it[1] - it[0]) if isinstance(it, tuple) \
            else fcost(it)
    def order(it):
        if is_tri(it):
            return tg[it[1]]["es"][0][0]
        return it[0] - p.D if isinstance(it, tuple) else it
    fbins, _ = lpt(items, cost, P)
    out.append("MIRAP_GENW_FOR {")
    out.append("switch (w_) {")
    for w in range(P):
        out.append(f"case {w}: {{")
        for n_it, it in enumerate(sorted(fbins[w], key=order)):
            if PSYNC and n_it and n_it % PSYNC == 0:
                out.append("MIRAP_PSYNC();")
            if is_tri(it):
                out.append("{")
                out.extend(tri_fwd_code(p, tg[it[1]], zs, lambda ff, e: f"MIRAP_QSTORE({p.qoff + (ff)}, "
                                        f"({e}) * {cscale(p, ff)} + {cshift(p, ff)});"))
                out.append("}")
                out.append("MIRAP_WBAR();")
                continue
            if isinstance(it, tuple):
                c0, c1 = it
                out.append("{")
                if c1 > c0:
                    emit_a0(p, out, c0, c1)
                for f in range(c0, c1):
                    out.append(f"MIRAP_QSTORE({p.qoff + (f)}, a0[{f - c0}] * {cscale(p, f)} + {cshift(p, f)});")
                if c0 == 0 and p.f_s0 >= 0:
                    out.append(f"MIRAP_QSTORE({p.qoff + (p.f_s0)}, s0 * {cscale(p, p.f_s0)} + {cshift(p, p.f_s0)});")
                if c0 == 0 and p.f_sa >= 0:
                    out.append(f"MIRAP_QSTORE({p.qoff + (p.f_sa)}, sa * {cscale(p, p.f_sa)} + {cshift(p, p.f_sa)});")
                out.append("}")
                out.append("MIRAP_WBAR();")
                continue
            f = it
            terms = []
            body = []
            for n_k, k in enumerate(sq.get(f, [])):
                e = " + ".join(f"{lit(g)} * {zs(u)} * {zs(v)}" for u, v, g in by_k.get(k, [])) or "MIRAP_FLOAT(0)"
                body.append(f"const MIRAP_FLOAT I{n_k} = {e};")
                terms.append(f"I{n_k} * I{n_k}")
            for u, v, c in quad.get(f, []):
                terms.append(f"{lit(c)} * {zs(u)} * {zs(v)}")
            for (a, b), grp in groups.get(f, []):
                inner = " + ".join(f"{lit(c)} * {zs(w)}" for c, w in grp)
                terms.append(f"{zs(a)} * {zs(b)} * ({inner})")
            e = " + ".join(terms) or "MIRAP_FLOAT(0)"
            out.append("{")
            out.extend(body)
            out.append(f"MIRAP_QSTORE({p.qoff + (f)}, ({e}) * {cscale(p, f)} + {cshift(p, f)});")
            out.append("}")
            out.append("MIRAP_WBAR();")
        out.append("} break;")
    out.append("default: break;")
    out.append("}")
    out.append("}")
    return out


def bwd_feature_code(p, f, ents, quad, cub_terms, sq, by_k):
    """Statements adding feature f's terms to the adjoints zb<u> of the entries ents
    (dE/dq of f in ob): per entry the sum of its terms, then one FFMA with ob."""
    contrib, pre = {}, []
    for u, v, c in quad.get(f, []):
        if u == v:
            if u in ents:
                contrib.setdefault(u, []).append(f"{lit(2 * c)} * {zs(u)}")
        else:
            if u in ents:
                contrib.setdefault(u, []).append(f"{lit(c)} * {zs(v)}")
            if v in ents:
                contrib.setdefault(v, []).append(f"{lit(c)} * {zs(u)}")
    for c, zz in cub_terms.get(f, []):
        for i, x in enumerate(zz):
            if x in ents:
                r0, r1 = [y for j, y in enumerate(zz) if j != i]
                contrib.setdefault(x, []).append(f"{lit(c)} * ({zs(r0)} * {zs(r1)})")
    for k in sq.get(f, []):
        tk = by_k.get(k, [])
        if not any(u in ents or v in ents for u, v, g in tk):
            continue
        e = " + ".join(f"{lit(g)} * {zs(u)} * {zs(v)}" for u, v, g in tk)
        pre.append(f"const MIRAP_FLOAT I{k} = {e};")
        for u, v, g in tk:
            if u in ents:
                contrib.setdefault(u, []).append(f"{lit(2 * g)} * (I{k} * {zs(v)})")
            if v in ents:
                contrib.setdefault(v, []).append(f"{lit(2 * g)} * (I{k} * {zs(u)})")
    if not contrib:
        return []
    return pre + [f"zb{u} += ob * ({' + '.join(t)});" for u, t in sorted(contrib.items())]


# the entries each warp accumulates the adjoints of: mixed channel c of every degree, or
# probe channel k of degree l, as items (the Gram and diagonal features touch few of them)
# the radial type-sum adjoints of the warp-partitioned backward: NS items over the elements
NS = 4


def gen_bwd_w(p, P):
    KR, W = p.KR, p.W
    OX = p.OX
    quad, groups, sq = feature_terms(p)
    cub_terms = {}
    for f, u, v, w, c in p.cub:
        cub_terms.setdefault(f, []).append((c, (u, v, w)))
    by_k = {}
    for k, u, v, g in p.inter:
        by_k.setdefault(k, []).append((u, v, g))
    tg, tof = tri_groups(p)
    rows = z_rows(p)
    # term occurrences per Z entry (backward updates)
    ocnt = {}
    for f, u, v, c in p.quad:
        for z in {u, v}:
            ocnt[z] = ocnt.get(z, 0) + 1
    for f, u, v, w, c in p.cub:
        for z in (u, v, w):
            ocnt[z] = ocnt.get(z, 0) + 1
    for k, u, v, g in p.inter:
        for z in (u, v):
            ocnt[z] = ocnt.get(z, 0) + 1
    # B. entries per warp
    items = {}
    for l, mm, zx, zp in rows:
        for c, e in enumerate(zx):
            items.setdefault(("x", c), []).append(e)
        for k, e in enumerate(zp):
            items.setdefault(("p", l, k), []).append(e)
    icost = {it: sum(3 * ocnt.get(e, 0) + 2 for e in es) for it, es in items.items()}
    bbins, load = lpt(list(items), lambda it: icost[it], P)
    # A. Z rows and C. their backward (probes, mix, raw-moment adjoints) per warp, with the
    # scalar part (radial type-sum adjoints) by neighbour element as items ("s", b)
    abins, _ = lpt(list(range(len(rows))), lambda r: row_mix_cost(p, rows[r]), P)
    if p.mp:            # message layer: scalar adjoints in chunks of 16 channels
        scal = [("s", c0) for c0 in range(0, p.n_scalar, 16)]
    else:               # the elements b = s, s + NS, ... (any number of them at run time)
        scal = [("s", s) for s in range(NS)]
    def ccost(it):
        if isinstance(it, tuple) and p.mp:
            return 6 * min(16, p.n_scalar - it[1])
        return (KR * (2 * W[0] + 4) + 2 * W[0]) if isinstance(it, tuple) else \
            (row_mix_cost(p, rows[it]) + 3 * len(rows[it][2]) + len(rows[it][3]))
    cbins, _ = lpt(scal + list(range(len(rows))), ccost, P)
    out = []
    emit_norm(p, out)
    out.append("MIRAP_GENW_FOR {")
    out.append("switch (w_) {")
    for w in range(P):
        out.append(f"case {w}: {{")
        for r in sorted(abins[w]):
            emit_row_z(p, rows[r], out)
        out.append("} break;")
    out.append("default: break;")
    out.append("}")
    out.append("}")
    out.append("MIRAP_GENW_SYNC();")
    # B. adjoints of each warp's entries: the features that touch them, in order; then (all
    # warps done reading z: MIRAP_GENW_BAR, a barrier of the block) into scratch as ZB
    out.append("MIRAP_GENW_FOR {")
    out.append("switch (w_) {")
    for w in range(P):
        out.append(f"case {w}: {{")
        ents = sorted(e for it in bbins[w] for e in items[it])
        es = set(ents)
        for e in ents:
            out.append(f"MIRAP_FLOAT zb{e} = 0;")
        code = {}
        for f in range(p.D):
            if f in tof:                 # a factored triple group: its share of the warp's entries
                g = tg[tof[f]]
                if f == g["es"][0][0]:
                    st = tri_bwd_code(p, g, zs, lambda e: f"zb{e}", False, lambda e, es=es: e in es)
                    if st:
                        code[f] = ("t", st)
                continue
            st = bwd_feature_code(p, f, es, quad, cub_terms, sq, by_k)
            if st:
                code[f] = ("f", st)
        fl = sorted(code)
        # dE/dq of the single features loaded PF ahead (the groups load theirs)
        ff = [f for f in fl if code[f][0] == "f"]
        npf = min(PF, len(ff))
        for s in range(npf):
            out.append(f"MIRAP_FLOAT qp{s} = MIRAP_QBAR({p.qoff + (ff[s])});")
        nf = 0
        for n, f in enumerate(fl):
            if PSYNC and n and n % PSYNC == 0:
                out.append("MIRAP_PSYNC();")
            kind, st = code[f]
            if kind == "t":
                out.append("MIRAP_WBAR();")
                out.extend(st)
                continue
            s = nf % PF
            out.append("{")
            out.append("MIRAP_WBAR();")
            out.append(f"const MIRAP_FLOAT ob = qp{s} * {cscale(p, f)};")
            if nf + PF < len(ff):
                out.append(f"qp{s} = MIRAP_QBAR({p.qoff + (ff[nf + PF])});")
            out.extend(st)
            out.append("}")
            nf += 1
        out.append("MIRAP_GENW_BAR();")
        for e in ents:
            out.append(f"ZB({e}) = zb{e};")
        out.append("} break;")
    out.append("default: MIRAP_GENW_BAR(); break;")
    out.append("}")
    out.append("}")
    out.append("MIRAP_GENW_SYNC();")
    # C. probes and mix backwards row by row, the raw-moment adjoints; the scalar part
    out.append("MIRAP_GENW_FOR {")
    out.append("switch (w_) {")
    for w in range(P):
        out.append(f"case {w}: {{")
        # scalar part: dE/dG_bk = i0 sum_c ob_c C_bk,c, and its share of the s0 adjoint:
        # sum_c ob_c a0_c = i0 sum_bk G_bk (sum_c ob_c C_bk,c), summed over the warps in D.
        out.append("MIRAP_FLOAT t0 = 0, ta = 0;")
        bs = sorted(it[1] for it in cbins[w] if isinstance(it, tuple))
        if bs and p.mp:
            # dE/dA_0 = ob / s; t0 += ob A_0 (raw)
            for c0 in bs:
                for c in range(c0, min(c0 + 16, p.n_scalar)):
                    out.append(f"{{ const MIRAP_FLOAT o = MIRAP_QBAR({p.qoff + c}) * {cscale(p, c)}; "
                               f"{p.abar}(ii, {c}) = o * i0; t0 += o * {p.raw}(ii, {c}); }}")
            out.append("MIRAP_WBAR();")
        elif bs and p.n_scalar:
            out.append("{")
            for f in range(p.n_scalar):
                out.append(f"const MIRAP_FLOAT ob{f} = MIRAP_QBAR({p.qoff + (f)}) * {cscale(p, f)};")
            for s0 in bs:
                out.append(f"for (int b = {s0}; b < T; b += {NS}) for (int k = 0; k < {KR}; k++) {{")
                out.append(f"  const int base = ((ti * T + b) * {KR} + k) * {W[0]};")
                out.append("  MIRAP_FLOAT v = 0;")
                for c in range(p.n_scalar):
                    out.append(f"  v += ob{c} * d_coef_rad(base + {c});")
                out.append(f"  {p.abar}(ii, {p.GS} + b * {KR} + k) = v * i0;")
                out.append(f"  t0 += v * {p.raw}(ii, {p.GS} + b * {KR} + k);")
                out.append("}")
            out.append("}")
            out.append("MIRAP_WBAR();")
        elif bs:
            for s0 in bs:
                out.append(f"for (int b = {s0}; b < T; b += {NS}) for (int k = 0; k < {KR}; k++) "
                           f"{p.abar}(ii, {p.GS} + b * {KR} + k) = 0;")
        for r in sorted(it for it in cbins[w] if not isinstance(it, tuple)):
            l, mm, zx, zp = rows[r]
            wl, kl, mo, vo = W[l], p.K[l], p.mix_off[l], p.probe_off[l]
            out.append("{")
            for c in range(wl):
                out.append(f"const MIRAP_FLOAT xr{c} = {p.raw}(ii, {OX + p.ang_off[l] + mm * wl + c});")
            for k in range(len(zp)):
                out.append(f"const MIRAP_FLOAT pb{k} = ZB({zp[k]});")
            for c in range(wl):
                t = [f"ZB({zx[c]})"] + [f"pb{k} * {cprobe(p, vo + c * kl + k)}" for k in range(len(zp))]
                out.append(f"const MIRAP_FLOAT xb{c} = {' + '.join(t)};")
            for c in range(wl):
                k = p.ang_off[l] + mm * wl + c
                t = [f"xb{c}"] + [f"{cmix(p, mo + c * wl + c2)} * xb{c2}" for c2 in range(wl)]
                out.append(f"{{ const MIRAP_FLOAT v = {' + '.join(t)}; "
                           f"ta += v * xr{c}; {p.abar}(ii, {OX + k}) = v * ia; }}")
            out.append("}")
            out.append("MIRAP_WBAR();")
        out.append(f"TS({w}) = ta; TS({P + w}) = t0;")
        out.append("} break;")
    out.append("default: break;")
    out.append("}")
    out.append("}")
    out.append("MIRAP_GENW_SYNC();")
    # D. normaliser adjoints (s0, sA) from the warps' partial sums
    out.append("MIRAP_GENW_FOR {")
    out.append("if (w_ == 0) {")
    out.append("const MIRAP_FLOAT ta = " + " + ".join(f"TS({w})" for w in range(P)) + ";")
    out.append("const MIRAP_FLOAT t0 = (" + " + ".join(f"TS({P + w})" for w in range(P)) + ") * i0;")
    if p.mp:
        out.append("(void) ta; (void) t0;")
        out.append(f"{p.abar}(ii, {OX + p.S_ang}) = -MIRAP_FLOAT(0.5) * ia * ia * (t0 + ta * ia);")
    else:
        s0b = f"(MIRAP_QBAR({p.qoff + (p.f_s0)}) * {cscale(p, p.f_s0)})" if p.f_s0 >= 0 else "MIRAP_FLOAT(0)"
        sab = f"(MIRAP_QBAR({p.qoff + (p.f_sa)}) * {cscale(p, p.f_sa)})" if p.f_sa >= 0 else "MIRAP_FLOAT(0)"
        out.append(f"{p.abar}(ii, {OX + p.S_ang}) = ({s0b} - t0 * i0) * MIRAP_FLOAT(0.5) * i0;")
        out.append(f"{p.abar}(ii, {OX + p.S_ang + 1}) = ({sab} - ta * ia * ia) * MIRAP_FLOAT(0.5) * ia;")
    out.append("}")
    out.append("}")
    return out, load


def main():
    args, slot, name, mp_first = sys.argv[1:], 3, None, 1
    for flag in ("--slot", "--name", "--mp"):
        if flag in args:
            k = args.index(flag)
            if flag == "--slot":
                slot = int(args[k + 1])
            elif flag == "--mp":
                mp_first = int(args[k + 1])
            else:
                name = args[k + 1]
            args = args[:k] + args[k + 2:]
    if len(args) < 2 or slot not in SLOTS or mp_first not in range(1, MP_GEN_MAX + 1):
        print(__doc__)
        return 2
    txt, outdir, elements = args[0], args[1], args[2:]
    m = read_mirap(txt)
    if elements:                       # (optional: the readout does not depend on the elements)
        m = select_elements(m, elements)
    p = Program(m)
    cs = p.checksum()
    os.makedirs(outdir, exist_ok=True)
    g = f"MIRAP_GEN{slot}"
    name = name or os.path.basename(txt)
    with open(os.path.join(outdir, f"mirap_gen{slot}.h"), "w") as f:
        f.write(f"// generated by kokkos/tools/gen_atom.py: readout {name} (slot {slot})\n")
        f.write(f"#define {g} 1\n#define {g}_NAME \"{name}\"\n")
        f.write(f"#define {g}_CHECKSUM {cs}ULL\n")
        f.write(f"#define {g}_D {p.D}\n#define {g}_SANG {p.S_ang}\n#define {g}_KRAD {p.KR}\n")
        # dimensions for the fast kernels' compile-time instantiation (only
        # models within the fast-path limits; any number of elements)
        if p.L <= 4 and p.KR <= 12:
            f.write(f"#define {g}_DIMS 1\n#define {g}_KR {p.KR}\n#define {g}_L {p.L}\n#define {g}_WA {p.W[1]}\n")
            for l in range(5):
                f.write(f"#define {g}_W{l} {p.W[l] if l <= p.L else 0}\n")
        n_mix, n_probe, n, ok = const_layout(p)
        if ok:
            f.write(f"#define {g}_NCONST {n}\n#define {g}_NMIX {n_mix}\n#define {g}_NPROBE {n_probe}\n")
        # the warp-partitioned team readout (mirap_gen<N>_fwdw.inc, mirap_gen<N>_bwdw.inc)
        f.write(f"#define {g}_P {PW}\n#define {g}_Z {p.Z_size}\n")
        # dE/dq^ read through MIRAP_QBAR (the pair style adds the readout's linear term there)
        f.write(f"#define {g}_QBAR 1\n")
    bwd = gen_bwd(p)
    bwdw, load = gen_bwd_w(p, PW)
    for part, body in (("fwd", gen_fwd(p)), ("bwd", bwd), ("fwdw", gen_fwd_w(p, PW)), ("bwdw", bwdw)):
        with open(os.path.join(outdir, f"mirap_gen{slot}_{part}.inc"), "w") as f:
            f.write("// generated by kokkos/tools/gen_atom.py\n")
            f.write("\n".join(body) + "\n")
    print(f"slot {slot}: checksum {cs}, D {p.D}, Z {p.Z_size}, terms quad {len(p.quad)} cub {len(p.cub)} "
          f"inter {len(p.inter)} sq {len(p.sq)}; team readout {PW} warps, backward work per warp "
          f"{min(load)}..{max(load)}")
    # message layers (MIRAP-MP): one readout per distinct layer program (layers
    # of the same architecture share it), at most MP_GEN of them
    done = []
    for lay in m.get("mp", []):
        q = message_program(m, lay)
        cs = message_checksum(q, lay["K"])
        if cs not in done and mp_first + len(done) <= (MP_GEN if mp_first <= MP_GEN else MP_GEN_MAX):
            done.append(cs)
            write_message(q, lay, mp_first + len(done) - 1, outdir, name)


# ---------------------------------------------------------------------------
# Message-layer readouts (MIRAP-MP): the same generators on the program of a
# message layer's moments (Program.set_message), into mirap_gen_mp<t>.h and
# mirap_gen_mp<t>_{fwd,bwd,fwdw,bwdw}.inc, t = 1 .. MP_GEN: the distinct layer
# programs in the order of their first layer; t = 3 (--mp 3) is the message
# layer of the XL tier in every build (kokkos/tools/gen_tiers.sh)
MP_GEN = 2
MP_GEN_MAX = 3


class _QOff:
    """The column offset of a message layer's features in the emitted code:
    ``qoff + f`` renders as ``ml.qoff + f``."""

    def __add__(self, f):
        return f"ml.qoff + {f}"


def message_program(m, lay):
    """The Program of message layer ``lay``."""
    mm = {"T": m["T"], "K": 0, "W": lay["W"], "L": lay["L"],
          "probe": lay["probe"], "blocks": lay["blocks"], "D": lay["D"]}
    p = Program(mm)
    p.set_message()
    return p


def message_checksum(p, KM):
    """FNV-1a over a message layer's program (MIRAPKK::message_checksum); not
    its place in the net's input, so equal layers share one readout."""
    ints = [0x6d657373, KM, p.L] + [p.W[l] for l in range(p.L + 1)]
    ints += [p.K[l] for l in range(1, p.L + 1)] + [p.pid[l] for l in range(1, p.L + 1)]
    ints += [p.n_scalar, p.D, p.n_inter, p.Z_size, len(p.quad), len(p.cub),
             len(p.inter), len(p.sq)]
    for t in p.quad:
        ints += list(t[:3])
    for t in p.cub:
        ints += list(t[:4])
    for t in p.inter:
        ints += list(t[:3])
    for t in p.sq:
        ints += list(t)
    ints += weight_words(p.quad, 3) + weight_words(p.cub, 4) + weight_words(p.inter, 3)
    return fnv(ints)


def write_message(p, lay, t, outdir, name):
    cs = message_checksum(p, lay["K"])
    with open(os.path.join(outdir, f"mirap_gen_mp{t}.h"), "w") as f:
        f.write(f"// generated by kokkos/tools/gen_atom.py: message readout {t} of {name}\n")
        f.write(f"#define MIRAP_GEN_MP{t} 1\n#define MIRAP_GEN_MP{t}_CHECKSUM {cs}ULL\n")
        f.write(f"#define MIRAP_GEN_MP{t}_D {p.D}\n#define MIRAP_GEN_MP{t}_Z {p.Z_size}\n")
        f.write(f"#define MIRAP_GEN_MP{t}_PW {PW}\n#define MIRAP_GEN_MP{t}_QBAR 1\n")
    bwdw, load = gen_bwd_w(p, PW)
    for name, body in ((f"mirap_gen_mp{t}_fwd.inc", gen_fwd(p)), (f"mirap_gen_mp{t}_bwd.inc", gen_bwd(p)),
                       (f"mirap_gen_mp{t}_fwdw.inc", gen_fwd_w(p, PW)), (f"mirap_gen_mp{t}_bwdw.inc", bwdw)):
        with open(os.path.join(outdir, name), "w") as f:
            f.write("// generated by kokkos/tools/gen_atom.py\n")
            f.write("\n".join(body) + "\n")
    print(f"message readout {t}: checksum {cs}, D {p.D}, Z {p.Z_size}, terms quad {len(p.quad)} "
          f"cub {len(p.cub)} inter {len(p.inter)} sq {len(p.sq)}; backward work per warp "
          f"{min(load)}..{max(load)}")


if __name__ == "__main__":
    main()
