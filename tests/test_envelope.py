# Copyright 2025 Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""The envelope of pair_style mirap/kk (mirap.envelope): the limits of the C++
header, the released tiers inside, larger architectures outside, and the
training's check."""

import os
import re

import pytest

from mirap import envelope
from mirap.model import MIRAPConfig, MIRAPModel
from mirap.train import TrainConfig, train

HERE = os.path.dirname(__file__)
HEADER = os.path.join(HERE, "..", "kokkos", "src", "mirap_dr2_kk.h")
DATA = os.path.join(HERE, "data", "CrCoNi_train.xyz")
EL = ["Cr", "Co", "Ni"]


def test_the_limits_are_those_of_the_kernel():
    src = open(HEADER).read()
    m = re.search(r"constexpr int MAXBLK = (\d+), MAXPH = (\d+), MAXPC = (\d+), MAXTASK = (\d+), "
                  r"WMAX = (\d+), LMAX = (\d+);", src)
    assert m, "the limits line of mirap_dr2_kk.h changed"
    assert tuple(map(int, m.groups())) == (envelope.MAXBLK, envelope.MAXPH, envelope.MAXPC, envelope.MAXTASK,
                                           envelope.WMAX, envelope.LMAX)
    assert int(re.search(r"constexpr int P = (\d+);", src).group(1)) == envelope.P
    assert int(re.search(r"constexpr int SCH = (\d+);", src).group(1)) == envelope.SCH


@pytest.mark.parametrize("name", ["S", "M", "L", "XL"])
def test_the_tiers_are_inside(name):
    model = MIRAPModel(MIRAPConfig.from_dict({"preset": name, "type_names": EL, "cutoff_radial": 6.0,
                                              "cutoff_angular": 5.0}))
    sh = envelope.shape(model)
    assert sh["why"] == [] and sh["features"] == model.dim
    for layer, ms in zip(model.mp_stack, envelope.message_shapes(model)):
        assert ms["why"] == [] and ms["features"] == layer.dim
    assert envelope.check(model) == []
    assert envelope.limits(model) == []


def test_message_layers_are_checked():
    model = MIRAPModel(MIRAPConfig.from_dict({"preset": "XL", "type_names": EL, "cutoff_radial": 6.0,
                                              "cutoff_angular": 5.0, "mp": {"widths": [64, 40, 16, 16]}}))
    assert envelope.shape(model)["why"] == []
    assert any(w.startswith("message layer 1:") and "up to 32" in w for w in envelope.check(model))


@pytest.mark.parametrize("keys, reason", [
    ({"widths": [16, 40, 6, 4]}, "up to 32"),
    ({"widths": [16, 8, 6, 4, 4, 2], "probe_ranks": [2, 2, 1, 1, 1]}, "l_max 5"),
    ({"n_basis": 16}, "n_basis 16"),
])
def test_wider_architectures_are_outside(keys, reason):
    model = MIRAPModel(MIRAPConfig.from_dict({"preset": "S", "type_names": EL, "cutoff_radial": 6.0,
                                              "cutoff_angular": 5.0, **keys}))
    assert any(reason in w for w in envelope.check(model))


def test_training_stops_outside_the_envelope(tmp_path):
    cfg = MIRAPConfig.from_dict({"preset": "S", "type_names": EL, "cutoff_radial": 5.0, "cutoff_angular": 4.0,
                                 "widths": [16, 40, 6, 4]})
    tc = TrainConfig(train_xyz=DATA, valid_ratio=0.1, out_dir=str(tmp_path), epochs=1, device="cpu")
    with pytest.raises(ValueError, match="outside the envelope"):
        train(cfg, tc, log=lambda *a: None)


def _triples(l_max):
    return [(a, b, c) for a in range(1, l_max + 1) for b in range(a, l_max + 1)
            for c in range(b, l_max + 1) if (a + b + c) % 2 == 0 and c <= a + b]


BIG = 1 << 22         # team scratch that never limits


@pytest.mark.parametrize("kw, scratch, reasons", [
    # a triple not in ascending degree order
    (dict(widths=[8, 4, 3], triples=[(2, 1, 1)]), envelope.SCRATCH_REF,
     ["triple (2, 1, 1): degrees in ascending order"]),
    # more feature blocks than the kernel holds
    (dict(widths=[8] * 5, probe_ranks=[4] * 4, diag_triples=_triples(4) * 2), envelope.SCRATCH_REF,
     ["34 feature blocks (mirap/kk: up to 32)"]),
    # a small team scratch cannot hold the widest block slice
    (dict(widths=[8, 8, 4]), 2 * 1024,
     ["the backward's team scratch (9 KiB for the widest block slice; 2 KiB assumed)"]),
    # more backward phases (then also more work items)
    (dict(widths=[16] * 4, probe_ranks=[16] * 3), envelope.SCRATCH_REF,
     ["49 backward phases (mirap/kk: up to 48)", "1609 warp work items (mirap/kk: up to 1024)"]),
    # more backward pieces (with the phases and work items of so wide a readout)
    (dict(widths=[32] * 5, probe_ranks=[32] * 4, triples=_triples(4)), BIG,
     ["209 backward phases (mirap/kk: up to 48)", "215 backward pieces (mirap/kk: up to 160)",
      "12507 warp work items (mirap/kk: up to 1024)"]),
    # only more warp work items
    (dict(widths=[16] * 4, probe_ranks=[12] * 3, diag_triples=_triples(3) * 2), envelope.SCRATCH_REF,
     ["1287 warp work items (mirap/kk: up to 1024)"]),
])
def test_readouts_outside_the_fast_path_give_their_reasons(kw, scratch, reasons):
    from mirap.readout import Readout
    ro = Readout(**kw)
    why = envelope.readout_shape(ro, True, scratch=scratch)["why"]
    assert why == reasons


# hard limits: a model past them does not run in LAMMPS (mirap.envelope.limits)
SRC = os.path.join(HERE, "..", "kokkos", "src")
C1 = dict(type_names=EL, cutoff_radial=6.0, cutoff_angular=4.0, n_basis=9, widths=[24, 12, 8, 6, 4],
          probe_ranks=[4, 2, 1, 1], gram_degrees=[1, 2], diag_degrees=[3, 4], couplings=[[2, 1, 1]],
          diag_triples=[[2, 2, 2], [1, 1, 2], [1, 2, 3], [2, 3, 3], [1, 3, 4]], film_modes=4, neurons=[40])
COUPLINGS = [[a, b, c] for a in range(1, 5) for b in range(1, 5) for c in range(1, 5)
             if abs(a - b) <= c <= a + b and (a + b + c) % 2 == 0]


def test_the_hard_limits_are_those_of_the_kernel():
    src = open(os.path.join(SRC, "pair_mirap_kokkos.h")).read()
    block = src[src.index("namespace MIRAPKK_limits"):]
    got = {k: int(v) for k, v in re.findall(r"constexpr int (MAX_\w+) = (\d+);", block[:block.index("}")])}
    for name in ("MAX_K", "MAX_W0", "MAX_WA", "MAX_SANG", "MAX_Z", "MAX_D", "MAX_INTER",
                 "MAX_MW", "MAX_MK", "MAX_MS", "MAX_MZ", "MAX_MI"):
        assert got[name] == getattr(envelope, name), name
    assert got["MAX_Y"] == (envelope.MAX_L + 1) ** 2
    assert int(re.search(r"constexpr int MAX_L = (\d+);",
                         open(os.path.join(SRC, "mirap_model_kk.h")).read()).group(1)) == envelope.MAX_L
    reader = open(os.path.join(SRC, "mirap_model_kk.cpp")).read()
    assert f"n > {envelope.MAX_MP}) throw" in reader and f"0..{envelope.MAX_MP} message layers" in reader
    assert f"n_layers > {envelope.MAX_LAYERS}) throw" in reader
    assert f"1..{envelope.MAX_LAYERS} hidden layers" in reader


def _file_buffers(path):
    """S_ang, Z, coupled components and D of each readout of a model file (layer 1, then the message
    layers), counted from the file as the pair style's reader counts them."""
    toks, out, i = open(path).read().split(), [], 0
    while i < len(toks):
        t = toks[i]
        if t == "widths":
            n = int(toks[i + 1])
            out.append({"W": list(map(int, toks[i + 2:i + 2 + n])), "K": {}, "inter": 0})
            i += 2 + n
        elif t == "probe" and out and toks[i + 1].isdigit():
            out[-1]["K"][int(toks[i + 1])] = int(toks[i + 3])
            i += 4
        elif t == "coupling" and out:
            out[-1]["inter"] += int(toks[i + 4]) * (2 * int(toks[i + 3]) + 1)
            i += 5
        elif t == "descriptor":
            out[-1]["D"] = int(toks[i + 1])
            i += 2
        else:
            i += 1
    res = []
    for c in out:
        W, L = c["W"], len(c["W"]) - 1
        s = sum((2 * l + 1) * W[l] for l in range(1, L + 1))
        z = s + sum((2 * l + 1) * c["K"][l] for l in range(1, L + 1) if c["K"][l] != W[l])
        res.append({"S_ang": s, "Z": z, "inter": c["inter"], "D": c["D"]})
    return res


@pytest.mark.parametrize("keys", [
    {**C1, "widths": [8, 6, 4, 4], "probe_ranks": [6, 2, 4], "triples": [[1, 1, 2]],
     "couplings": [[1, 1, 2], [2, 1, 1], [3, 3, 2]], "diag_degrees": [3],
     "diag_triples": [[1, 2, 3]]},
    {**C1, "mp": {"channels": 8, "l_max": 2, "probe_ranks": [2, 2], "couplings": [[1, 1, 2], [2, 1, 1]]}},
    {"preset": "XL", "type_names": EL, "cutoff_radial": 6.0, "cutoff_angular": 5.0},
])
def test_the_buffers_are_those_of_the_model_file(tmp_path, keys):
    from mirap.export import export_mirap
    model = MIRAPModel(MIRAPConfig.from_dict(keys))
    export_mirap(model, str(tmp_path / "m.txt"))
    got = [dict(envelope.buffers(model.readout), D=model.dim)]
    for layer in model.mp_stack:
        b = envelope.buffers(layer.readout) if layer.readout is not None else {"S_ang": 0, "Z": 0, "inter": 0}
        got.append(dict(b, D=layer.dim))
    assert got == _file_buffers(tmp_path / "m.txt")


# (the values of LAMMPS's error message for these models)
@pytest.mark.parametrize("keys, reasons", [
    ({"widths": [80, 12, 8, 6, 4]}, ["scalar channels W_0 80 (mirap/kk: at most 64)"]),
    ({"probe_ranks": [2, 2, 2, 2], "couplings": COUPLINGS}, ["coupled components 661 (mirap/kk: at most 256)"]),
    ({"widths": [32, 64, 40, 28, 20], "probe_ranks": [8, 8, 8, 8]},
     ["raw angular moments 768 (mirap/kk: at most 512)", "Z buffer 960 (mirap/kk: at most 768)",
      "descriptor size 5906 (mirap/kk: at most 1024)"]),
    ({"n_basis": 18}, ["basis size 18 (mirap/kk: at most 16)"]),
    ({"neurons": [16] * 5}, ["hidden layers 5 (mirap/kk: at most 4)"]),
    ({"mp": {"channels": 160, "l_max": 1, "probe_ranks": [2]}},
     ["message layer 1: radial channels 160 (mirap/kk: at most 128)"]),
    ({"mp": {"channels": 32, "l_max": 4, "widths": [32, 16, 16, 16, 16], "probe_ranks": [8, 8, 8, 8],
             "couplings": COUPLINGS}},
     ["message layer 1: coupled components 10012 (mirap/kk: at most 512)"]),
])
def test_models_past_the_hard_limits_give_their_reasons(keys, reasons):
    assert envelope.limits(MIRAPModel(MIRAPConfig(**{**C1, **keys}))) == reasons


def test_training_refuses_a_model_past_the_hard_limits(tmp_path):
    # (whatever md_envelope says: the model would not run in MD)
    cfg = MIRAPConfig(**{**C1, "widths": [80, 12, 8, 6, 4]})
    tc = TrainConfig(train_xyz=DATA, valid_ratio=0.1, out_dir=str(tmp_path), epochs=1, device="cpu",
                     md_envelope=False)
    with pytest.raises(ValueError, match=r"cannot run this architecture \(scalar channels W_0 80"):
        train(cfg, tc, log=lambda *a: None)


def test_export_refuses_a_model_past_the_hard_limits(tmp_path):
    from mirap.export import export_mirap
    model = MIRAPModel(MIRAPConfig(**{**C1, "mp": {"channels": 160, "l_max": 1, "probe_ranks": [2]}}))
    with pytest.raises(ValueError, match="message layer 1: radial channels 160"):
        export_mirap(model, str(tmp_path / "m.txt"))
    assert not (tmp_path / "m.txt").exists()
