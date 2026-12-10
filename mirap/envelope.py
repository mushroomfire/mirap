# Copyright 2025 Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""The envelope of ``pair_style mirap/kk``: the architectures that every build
of the pair style runs on its fast path (no per-model compilation).

The layer-1 readout of a model without a generated readout in the build runs
on the architecture-independent readout (``kokkos/src/mirap_dr2_kk.h``), whose
shape and warp work lists are built at startup and must fit fixed tables; the
descriptor and force kernels need ``l_max <= 4`` and at most 12 radial basis
functions. The readouts of the message layers of an MP model run on the same
kernels (a message layer of scalar messages, ``l_max`` 0, has a trivial
readout: the generic kernel). :func:`check` repeats the C++ shape builder
(``build`` in mirap_dr2_kk.h) on every readout of a model and returns the
reasons it falls outside, so that training can stop before it starts
(``md_envelope``) and the export can say so. A model outside the envelope
still runs in LAMMPS, on the generic kernels, slower; a model past the hard
limits of the pair style's buffers (:func:`limits`) does not run at all, so
training always refuses it and the export does not write it.

The limits are those of the C++ header (tests/test_envelope.py reads them
there). The backward stages dE/dq rows in team scratch (with the Z adjoints, or
those in global scratch when team scratch is short): the check assumes
``SCRATCH_REF`` bytes of team scratch per block (96 KiB, as on a V100; GPUs
with less, such as the MI250X with 64 KiB, may fall back to global scratch).
"""

from typing import List


LMAX = 4            # degrees of the readout
WMAX = 32           # channels and probe ranks of a degree >= 1
MAXBLK = 32         # feature blocks
MAXPH = 48          # backward phases
MAXPC = 160         # backward pieces
MAXTASK = 1024      # warp work items (forward and backward)
P = 8               # warps per team
SCH = 16            # scalar channels per backward slice
A = 32              # atoms per team (lanes)
KR_FAST = 12        # radial basis functions of the fast descriptor kernels
SCRATCH_REF = 96 * 1024
STAGE_CAP = 4096    # the most dE/dq rows the backward stages

# The hard limits of pair_style mirap/kk: its per-thread buffers (kokkos/src/pair_mirap_kokkos.h, MIRAPKK_limits)
# and its model reader (kokkos/src/mirap_model_kk.cpp). LAMMPS stops on a model past one of them, so training
# refuses such an architecture whatever md_envelope says (:func:`limits`).
MAX_K = 16          # radial and angular basis size
MAX_W0 = 64         # scalar channels W_0
MAX_WA = 64         # angular channels W_1
MAX_SANG = 512      # raw angular moments: sum over l >= 1 of (2l + 1) W_l
MAX_Z = 768         # Z buffer: the mixed moments and the probes
MAX_D = 1024        # descriptor size
MAX_INTER = 256     # coupled equivariant components: sum over the couplings of F (2L + 1)
MAX_L = 6           # degrees
MAX_LAYERS = 4      # hidden layers of the fitting net
MAX_MP = 8          # message layers
MAX_MW = 128        # message layer: radial channels (the widest W_l)
MAX_MK = 16         # message layer: basis size
MAX_MS = 1024       # message layer: raw moments, W_0 + sum over l >= 1 of (2l + 1) W_l
MAX_MZ = 1024       # message layer: Z buffer
MAX_MI = 512        # message layer: coupled equivariant components


def _d(l: int) -> int:
    return 2 * l + 1


def _blocks(ro, norm: bool = True):
    """(kind, l1, l2, l3, n) of a readout's feature blocks, in the order of the
    exported program (mirap.export._readout_blocks)."""
    W = ro.widths
    out = [("scalar", 0, 0, 0, W[0])]
    out += [("gram", l, l, l, W[l]) for l in ro.gram_degrees]
    out += [("triple",) + tuple(t) + (0,) for t in ro.triples]
    out += [("coupling",) + tuple(t) + (0,) for t in ro.couplings]
    out += [("diag", l, l, l, W[l]) for l in ro.diag_degrees]
    out += [("diag_triple",) + tuple(t) + (min(W[l] for l in t),) for t in ro.diag_triples]
    if norm:
        out.append(("norm", 0, 0, 0, 2))
    return out


def _tri_count(t, K3, a: int) -> int:
    return sum(K3[2] - (b if t[1] == t[2] else 0) for b in range(a if t[0] == t[1] else 0, K3[1]))


def buffers(ro) -> dict:
    """The buffer sizes of a :class:`Readout` as the pair style's model reader counts them: the raw angular
    moments, the Z buffer (mixed moments, then the probes of the degrees without identity probes) and the
    coupled equivariant components (a coupling (l1, l2, L) has F = K_l1 K_l2 entries, K (K + 1) / 2 for
    l1 = l2, of 2L + 1 components each)."""
    W, K, L = ro.widths, ro.ranks, ro.l_max
    s_ang = sum(_d(l) * W[l] for l in range(1, L + 1))
    z = s_ang + sum(_d(l) * K[l] for l in range(1, L + 1) if K[l] != W[l])
    inter = sum((K[a] * (K[a] + 1) // 2 if a == b else K[a] * K[b]) * _d(c) for a, b, c in ro.couplings)
    return {"S_ang": s_ang, "Z": z, "inter": inter}


def limits(model) -> List[str]:
    """The hard limits of pair_style mirap/kk that ``model`` (a :class:`MIRAPModel`) exceeds; empty when LAMMPS
    runs it. MIRAP-X models (an xnet) do not run on mirap/kk: no check."""
    if getattr(model, "xnet", None) is not None:
        return []
    why = []

    def cap(what: str, value: int, limit: int):
        if value > limit:
            why.append(f"{what} {value} (mirap/kk: at most {limit})")

    ro = model.readout
    b = buffers(ro)
    cap("l_max", ro.l_max, MAX_L)
    cap("basis size", model.n_basis, MAX_K)
    cap("scalar channels W_0", ro.widths[0], MAX_W0)
    cap("angular channels W_1", ro.widths[1], MAX_WA)
    cap("raw angular moments", b["S_ang"], MAX_SANG)
    cap("Z buffer", b["Z"], MAX_Z)
    cap("descriptor size", model.dim, MAX_D)
    cap("coupled components", b["inter"], MAX_INTER)
    cap("hidden layers", len(model.cfg.neurons), MAX_LAYERS)
    layers = list(getattr(model, "mp_stack", None) or [])
    cap("message layers", len(layers), MAX_MP)
    for t, layer in enumerate(layers):
        W = list(layer.widths)
        bm = buffers(layer.readout) if layer.readout is not None else {"S_ang": 0, "Z": 0, "inter": 0}
        p = f"message layer {t + 1}: "
        cap(p + "l_max", len(W) - 1, MAX_L)
        cap(p + "radial channels", max(W), MAX_MW)
        cap(p + "basis size", layer.mc.n_basis, MAX_MK)
        cap(p + "raw moments", W[0] + bm["S_ang"], MAX_MS)
        cap(p + "Z buffer", bm["Z"], MAX_MZ)
        cap(p + "coupled components", bm["inter"], MAX_MI)
    return why


def check(model, scratch: int = SCRATCH_REF) -> List[str]:
    """The reasons the readouts of ``model`` (a :class:`MIRAPModel`: layer 1
    and the message layers) are outside the envelope of mirap/kk; empty when
    they run on the fast path. MIRAP-X models (an xnet) do not run on
    mirap/kk: no check."""
    why = list(shape(model, scratch)["why"])
    for t, sh in enumerate(message_shapes(model, scratch)):
        why += [f"message layer {t + 1}: {w}" for w in sh["why"]]
    return why


def shape(model, scratch: int = SCRATCH_REF) -> dict:
    """The shape the C++ builder gives the layer-1 readout of ``model``: Z, the
    feature blocks, backward phases and pieces, an upper bound of the warp
    work items, and ``why`` (the reasons it is outside the envelope)."""
    if getattr(model, "xnet", None) is not None:
        return {"why": []}
    if model.n_basis > KR_FAST:
        return {"why": [f"n_basis {model.n_basis} (mirap/kk: up to {KR_FAST})"]}
    return readout_shape(model.readout, True, scratch)


def message_shapes(model, scratch: int = SCRATCH_REF) -> List[dict]:
    """:func:`readout_shape` of the readout of every message layer of an MP
    model (none for a local model; ``why`` empty for a layer of scalar
    messages)."""
    return [readout_shape(layer.readout, False, scratch) if layer.readout is not None else {"why": []}
            for layer in (getattr(model, "mp_stack", None) or [])]


def readout_shape(ro, norm: bool, scratch: int = SCRATCH_REF) -> dict:
    """The shape the C++ builder gives a :class:`Readout` (``norm``: the
    layer-1 readout, with the coordination normalisers; else a message
    layer's)."""
    W, K, L = ro.widths, ro.ranks, ro.l_max
    why = []
    if L < 1 or L > LMAX:
        why.append(f"l_max {L} (mirap/kk: 1 to {LMAX})")
    if any(W[l] > WMAX or K[l] > WMAX for l in range(1, L + 1)):
        why.append(f"widths and probe ranks of degrees >= 1 up to {WMAX} (got widths {W[1:]}, "
                   f"probe ranks {K[1:]})")
    if why:
        return {"why": why}
    for t in list(ro.triples) + list(ro.diag_triples):
        if list(t) != sorted(t):
            why.append(f"triple {tuple(t)}: degrees in ascending order")
    blocks = _blocks(ro, norm)
    if len(blocks) > MAXBLK:
        why.append(f"{len(blocks)} feature blocks (mirap/kk: up to {MAXBLK})")
    if why:
        return {"why": why}
    ident = [l > 0 and K[l] == W[l] for l in range(L + 1)]
    Z = sum(_d(l) * W[l] for l in range(1, L + 1)) + sum(_d(l) * K[l] for l in range(1, L + 1) if not ident[l])
    # forward items: mix rows, probe rows, feature tiles
    n_task = sum(_d(l) for l in range(1, L + 1)) + sum(_d(l) for l in range(1, L + 1) if not ident[l])
    for kind, l1, l2, l3, n in blocks:
        K3 = (K[l1], K[l2], K[l3])
        if kind == "scalar":
            n_task += (n + 7) // 8
        elif kind == "norm":
            n_task += 1
        elif kind == "gram":
            ti = 4 if l1 <= 2 else 2
            n_task += sum(len(range(ci - ci % 4, n, 4)) for ci in range(0, n, ti))
        elif kind == "diag":
            n_task += (n + 7) // 8
        elif kind in ("triple", "coupling"):
            n_task += sum((K3[1] - (a if l1 == l2 else 0) + 3) // 4 for a in range(K3[0]))
        elif kind == "diag_triple":
            n_task += (n + 3) // 4
    # backward: slices of the blocks, phases of at most obmax dE/dq rows, items per (piece, unit)
    sl = []
    for b, (kind, l1, l2, l3, n) in enumerate(blocks):
        K3 = (K[l1], K[l2], K[l3])
        if kind == "scalar":
            sl += [(b, c, min(c + SCH, n), min(c + SCH, n) - c) for c in range(0, n, SCH)]
        elif kind == "norm":
            sl.append((b, 0, 1, n))
        elif kind == "gram":
            sl += [(b, r, r + 1, n - r) for r in range(n)]
        elif kind in ("diag", "diag_triple"):
            sl += [(b, c, c + 1, 1) for c in range(n)]
        elif kind == "triple":
            sl += [(b, a, a + 1, _tri_count((l1, l2, l3), K3, a)) for a in range(K3[0])]
        else:
            sl += [(b, a, a + 1, K3[1] - (a if l1 == l2 else 0)) for a in range(K3[0])]
    W4 = [(w + 3) & ~3 for w in W]
    ncoef = sum(W[l] * W4[l] for l in range(1, L + 1)) * 2 + sum(
        W[l] * ((K[l] + 3) & ~3) + K[l] * W4[l] for l in range(1, L + 1) if not ident[l])
    cap = scratch // 4
    widest = max(s[3] for s in sl)
    # all in team scratch; else the Z adjoints, then also the coefficients in global memory (the pair style's
    # fallbacks)
    for nz, nc in ((2, ncoef), (1, ncoef), (1, 0)):
        fixed = nc + A * (nz * Z + 2)
        rows = min((cap - fixed) // A, STAGE_CAP) if cap > fixed else 0
        if rows > 0 and widest <= rows and nc + A * Z <= cap:
            break
    else:
        return {"why": why + [f"the backward's team scratch ({4 * (fixed + A * widest) // 1024} KiB for the widest "
                              f"block slice; {scratch // 1024} KiB assumed)"]}
    obmax = max(widest, min(rows, 128))
    phases = []
    f = 0
    for s in sl:
        if not phases or phases[-1][1] + s[3] > obmax:
            phases.append([[], 0])
        pcs = phases[-1][0]
        if pcs and pcs[-1][0] == s[0] and pcs[-1][2] == s[1]:
            pcs[-1][2] = s[2]
        else:
            pcs.append([s[0], s[1], s[2]])
        phases[-1][1] += s[3]
        f += s[3]
    if len(phases) > MAXPH:
        why.append(f"{len(phases)} backward phases (mirap/kk: up to {MAXPH})")
    n_pc = sum(len(p[0]) for p in phases)
    if n_pc > MAXPC:
        why.append(f"{n_pc} backward pieces (mirap/kk: up to {MAXPC})")
    for pcs, _ in phases:
        units = {}            # (l, e, probe) -> pieces touching it
        has_scalar = False
        for q, (b, lo, hi) in enumerate(pcs):
            kind, l1, l2, l3, n = blocks[b]
            t3, K3 = (l1, l2, l3), (K[l1], K[l2], K[l3])
            if kind == "scalar":
                has_scalar = True
            elif kind == "gram":
                for c in range(lo, n):
                    units.setdefault((l1, c, 0), set()).add(q)
            elif kind == "diag":
                for c in range(lo, hi):
                    units.setdefault((l1, c, 0), set()).add(q)
            elif kind == "diag_triple":
                for c in range(lo, hi):
                    for s in range(3):
                        if t3[s] not in t3[:s]:
                            units.setdefault((t3[s], c, 0), set()).add(q)
            elif kind in ("triple", "coupling"):
                for a in range(lo, hi):
                    for bb in range(a if l1 == l2 else 0, K3[1]):
                        c0 = (bb if l2 == l3 else 0) if kind == "triple" else 0
                        for c in range(c0, K3[2] if kind == "triple" else 1):
                            e3 = (a, bb, c)
                            for s in range(3 if kind == "triple" else 2):
                                l = t3[s]
                                units.setdefault((l, e3[s], 0 if ident[l] else 1), set()).add(q)
        n_task += sum(len(v) for v in units.values()) + (32 if has_scalar else 0)
    if n_task > MAXTASK:
        why.append(f"{n_task} warp work items (mirap/kk: up to {MAXTASK})")
    return {"why": why, "Z": Z, "blocks": len(blocks), "features": f, "phases": len(phases), "pieces": n_pc,
            "tasks": n_task, "obmax": obmax, "zb_global": nz == 1, "cs_global": nc == 0}
