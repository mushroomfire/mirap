# Copyright 2025 Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Per-pair ZBL windows (``zbl_pairs``): (r_inner, r_outer) of listed element
pairs over the ``zbl`` / ``zbl_typewise_factor`` default, or alone (ZBL on
the listed pairs only). The dimer energies are checked against the ZBL
formula written out independently here, the forces against finite
differences, and the checks of the keys and windows; the exported file is
covered by tests/test_export.py."""

import math

import numpy as np
import pytest
import torch

from mirap.model import MIRAPConfig, MIRAPModel
from mirap.train import load_model, save_checkpoint

F64 = torch.float64
TYPES = ["Cr", "Co", "Ni"]
Z = {"Cr": 24, "Co": 27, "Ni": 28}


def _cfg(**kw):
    return MIRAPConfig(**dict(**{**dict(type_names=TYPES, cutoff_radial=5.0,
                                             cutoff_angular=4.0, widths=[8, 4, 3], n_basis=6,
                                             neurons=[16], type_embedding_dim=4), **kw}))


def _model(**kw):
    torch.manual_seed(0)
    return MIRAPModel(_cfg(**kw), dtype=F64)


def zbl_energy(a, b, r, r_in, r_out):
    """ZBL pair energy (eV): e^2/(4 pi eps0) Z_a Z_b / r · phi(r / a_ab) ·
    f_s(r), the universal screening function and a cosine switch from 1 at
    r_in to 0 at r_out; 1 / a_ab = 2.134563 (Z_a^0.23 + Z_b^0.23)
    (a = 0.46848 Å / (...))."""
    za, zb = Z[a], Z[b]
    x = r * (za ** 0.23 + zb ** 0.23) * 2.134563
    phi = (0.18175 * math.exp(-3.1998 * x) + 0.50986 * math.exp(-0.94229 * x)
           + 0.28022 * math.exp(-0.4029 * x) + 0.02817 * math.exp(-0.20162 * x))
    t = min(max((r - r_in) / (r_out - r_in), 0.0), 1.0)
    return 14.399645 * za * zb / r * phi * (0.5 * math.cos(math.pi * t) + 0.5)


def _dimer_calc(model, tmp_path):
    """The energy and forces of dimers with the network's output off (the
    energy is then the ZBL term alone)."""
    from ase import Atoms
    from mirap.calculator import MIRAPCalculator
    with torch.no_grad():
        model.w_out.zero_()
        model.e_ref.zero_()
    save_checkpoint(str(tmp_path / "m.pt"), model, {})
    calc = MIRAPCalculator(str(tmp_path / "m.pt"), dtype=F64)

    def ef(a, b, r):
        at = Atoms(a + b, positions=[[0, 0, 0], [r, 0.3 * r, -0.2 * r]], cell=[30, 30, 30],
                   pbc=True)
        at.positions /= math.sqrt(1.0 + 0.09 + 0.04)
        at.calc = calc
        return at.get_potential_energy(), at.get_forces()
    return ef


def test_windows_over_the_default():
    m = _model(zbl=2.0, zbl_pairs={"Ni-Cr": [0.6, 1.4], "Co-Co": [1.0, 1.8]})
    ri, ro, zz = m.zbl_rc_inner_pair, m.zbl_rc_outer_pair, m.zbl_zizj_pair
    win = {("Cr", "Ni"): (0.6, 1.4), ("Ni", "Cr"): (0.6, 1.4), ("Co", "Co"): (1.0, 1.8)}
    for a in TYPES:
        for b in TYPES:
            i, j = TYPES.index(a), TYPES.index(b)
            assert (ri[i, j].item(), ro[i, j].item()) == win.get((a, b), (1.0, 2.0)), (a, b)
            assert zz[i, j].item() == pytest.approx(14.399645 * Z[a] * Z[b], rel=1e-6)
    tw = _model(zbl=2.4, zbl_typewise_factor=0.7, zbl_pairs={"Co-Ni": [0.5, 1.2]})
    assert (tw.zbl_rc_inner_pair[1, 2].item(), tw.zbl_rc_outer_pair[2, 1].item()) == (0.5, 1.2)
    assert tw.zbl_rc_inner_pair[0, 0].item() == 0.0 and tw.zbl_rc_outer_pair[0, 0].item() < 2.4


def test_listed_pairs_alone():
    m = _model(zbl_pairs={"Cr-Ni": [0.9, 2.1]})
    assert m.has_zbl
    on = (m.zbl_zizj_pair != 0).numpy()
    assert on[0, 2] and on[2, 0] and on.sum() == 2
    assert not _model().has_zbl


def test_dimer_energies_follow_the_formula(tmp_path):
    ef = _dimer_calc(_model(zbl=2.0, zbl_pairs={"Cr-Ni": [0.9, 1.6]}), tmp_path)
    for (a, b, win) in (("Cr", "Ni", (0.9, 1.6)), ("Ni", "Cr", (0.9, 1.6)),
                        ("Co", "Ni", (1.0, 2.0))):
        for r in (0.5, 0.95, 1.3, 1.59, 1.8, 1.99):
            e, _ = ef(a, b, r)
            assert e == pytest.approx(zbl_energy(a, b, r, *win), rel=1e-9, abs=1e-12), (a, b, r)
    for r in (1.6, 1.7, 2.5):
        e, f = ef("Cr", "Ni", r)
        assert e == 0.0 and np.abs(f).max() < 1e-12
    ef = _dimer_calc(_model(zbl_pairs={"Cr-Ni": [0.9, 2.1]}), tmp_path)
    assert ef("Cr", "Ni", 1.2)[0] == pytest.approx(zbl_energy("Cr", "Ni", 1.2, 0.9, 2.1), rel=1e-9)
    for a, b in (("Cr", "Cr"), ("Co", "Ni"), ("Ni", "Ni")):       # not listed: no ZBL
        e, f = ef(a, b, 0.8)
        assert e == 0.0 and np.abs(f).max() == 0.0


@pytest.mark.parametrize("r", [0.6, 1.0, 1.4, 1.75])
def test_forces_are_the_energy_gradient(tmp_path, r):
    """Inside the window, at both of its ends and on the bare part."""
    ef = _dimer_calc(_model(zbl_pairs={"Cr-Co": [0.9, 1.8]}), tmp_path)
    h = 1e-5
    e, f = ef("Cr", "Co", r)
    d = (ef("Cr", "Co", r + h)[0] - ef("Cr", "Co", r - h)[0]) / (2 * h)
    u = np.array([1.0, 0.3, -0.2]) / math.sqrt(1.13)
    np.testing.assert_allclose(f[1], -d * u, rtol=1e-6, atol=1e-8)
    np.testing.assert_allclose(f[0], -f[1], rtol=0, atol=1e-10)


def test_checkpoint_and_json_keys(tmp_path):
    m = _model(zbl=2.0, zbl_pairs={"Co-Cr": [0.7, 1.5]})
    save_checkpoint(str(tmp_path / "m.pt"), m, {})
    m2 = load_model(str(tmp_path / "m.pt"), dtype=F64)
    assert m2.cfg.zbl_pairs == {"Co-Cr": [0.7, 1.5]}
    for name in ("zbl_zizj_pair", "zbl_rc_inner_pair", "zbl_rc_outer_pair"):
        assert torch.equal(getattr(m, name), getattr(m2, name))
    with pytest.raises(ValueError, match="zbl_flexible"):
        MIRAPConfig.from_dict({"type_names": TYPES, "zbl_flexible": [[0.5, 1.0]]})


@pytest.mark.parametrize("kw, match", [
    (dict(zbl_pairs={"Cr-Fe": [0.5, 1.0]}), "two elements"),
    (dict(zbl_pairs={"Cr": [0.5, 1.0]}), "two elements"),
    (dict(zbl_pairs={"Cr-Ni": [1.0, 1.0]}), "r_inner < r_outer"),
    (dict(zbl_pairs={"Cr-Ni": [-0.1, 1.0]}), "r_inner < r_outer"),
    (dict(zbl_pairs={"Cr-Ni": [1.0]}), "r_inner < r_outer"),
    (dict(zbl_pairs={"Cr-Ni": [0.5, 1.0], "Ni-Cr": [0.5, 1.0]}), "twice"),
    (dict(zbl_typewise_factor=0.7), "needs zbl"),
    (dict(zbl=-1.0), "positive"),
])
def test_bad_keys_and_windows_are_refused(kw, match):
    with pytest.raises(ValueError, match=match):
        _model(**kw)


@pytest.mark.parametrize("kw", [dict(zbl=4.5), dict(zbl_pairs={"Cr-Ni": [1.0, 4.2]}),
                                dict(cutoff_radial_per_type=[5.0, 4.6, 4.8],
                                     cutoff_angular_per_type=[4.0, 3.0, 3.8],
                                     zbl_pairs={"Co-Co": [1.0, 3.2]})])
def test_outer_radius_within_the_angular_cutoff(kw):
    """ZBL runs on the angular pairs: an outer radius beyond a pair's angular
    cutoff would cut the switching function off."""
    with pytest.raises(ValueError, match="exceeds its angular cutoff"):
        _model(**kw)
    if "cutoff_angular_per_type" in kw:     # Co-Co 3.0; Co-Ni (3.0 + 3.8) / 2 = 3.4 is fine
        _model(**{**kw, "zbl_pairs": {"Co-Ni": [1.0, 3.2]}})
