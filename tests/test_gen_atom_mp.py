# Copyright 2025 Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""kokkos/tools/gen_atom.py on MIRAP-MP files: the layer-1 readout is that of
the local model, and one message readout is written per distinct layer
program (layers of one architecture share it)."""

import importlib.util
import os
import sys

import pytest

from mirap.export import export_mirap
from test_export_mp import A64, NET, _setup

GEN = os.path.join(os.path.dirname(__file__), "..", "kokkos", "tools", "gen_atom.py")


def _gen_main(argv):
    spec = importlib.util.spec_from_file_location("gen_atom", GEN)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    old = sys.argv
    try:
        sys.argv = ["gen_atom.py"] + argv
        mod.main()
    finally:
        sys.argv = old


def _files(d):
    return {f: open(os.path.join(d, f)).read() for f in sorted(os.listdir(d))}


@pytest.mark.parametrize("second", ["same", "other"])
def test_message_readouts(frames, tmp_path, second):
    layers = [{}, {}] if second == "same" else [{}, {"channels": 6, "l_max": 1, "widths": [6, 3],
                                                                  "probe_ranks": [2]}]
    model, _ = _setup(frames, **NET, mp=dict(A64, layers=layers))
    local, _ = _setup(frames, **NET)
    export_mirap(model, str(tmp_path / "mp.txt"))
    export_mirap(local, str(tmp_path / "local.txt"))
    _gen_main([str(tmp_path / "mp.txt"), str(tmp_path / "gmp")])
    _gen_main([str(tmp_path / "local.txt"), str(tmp_path / "gl")])
    gmp, gl = _files(tmp_path / "gmp"), _files(tmp_path / "gl")
    # layer 1: the local model's readout (the header names its source file)
    for f, text in gl.items():
        if f.endswith(".inc"):
            assert gmp[f] == text, f
    assert not any(f.startswith("mirap_gen_mp") for f in gl)
    n_mp = 1 if second == "same" else 2
    for t in range(1, 3):
        names = [f"mirap_gen_mp{t}.h"] + [f"mirap_gen_mp{t}_{k}.inc" for k in ("fwd", "bwd", "fwdw", "bwdw")]
        assert all((f in gmp) == (t <= n_mp) for f in names), (t, n_mp)
    hdr = gmp["mirap_gen_mp1.h"]
    assert "#define MIRAP_GEN_MP1_CHECKSUM" in hdr and "#define MIRAP_GEN_MP1_Z" in hdr
    # the message readout writes the running layer's columns and buffers
    body = gmp["mirap_gen_mp1_bwdw.inc"]
    assert "ml.qoff + " in body and "d_mp_bar(ii," in body and "d_raw(" not in body


def test_checksum_ignores_last_bit_differences_of_the_term_weights(frames, tmp_path):
    """The Gaunt coefficients come from a quadrature, whose last bits differ
    between platforms (BLAS): a model exported elsewhere must still match the
    generated readouts of the tiers; a real change of a weight must not."""
    import math
    spec = importlib.util.spec_from_file_location("gen_atom", GEN)
    g = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(g)
    local, _ = _setup(frames, **NET)
    export_mirap(local, str(tmp_path / "local.txt"))
    p = g.Program(g.read_mirap(str(tmp_path / "local.txt")))
    base = p.checksum()
    k = next(i for i, t in enumerate(p.cub) if t[4] != 0.0)
    t = p.cub[k]
    p.cub[k] = t[:4] + (math.nextafter(t[4], math.inf),)
    assert p.checksum() == base                     # one ulp of float64: the same readout
    p.cub[k] = t[:4] + (t[4] * (1 + 1e-5),)
    assert p.checksum() != base                     # another coefficient: another program
