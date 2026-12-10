# Copyright 2025 Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Typewise ZBL: the per-pair outer cutoff is min(factor (R_a + R_b), zbl),
with ``zbl`` as the cap. The CrCoNi
fixtures never reach the cap (0.7 · 2 · 1.47 = 2.06 Å); heavy elements do:
Cs has R = 2.787 Å, so Cs–I would reach 3.18 Å without the cap. The table, the energy and forces beyond the
cutoff and the exported kernel file all stop at the cap."""

import numpy as np
import pytest
import torch

from mirap.common.constants import COVALENT_RADIUS
from mirap.export import export_mirap, read_mirap
from mirap.model import MIRAPConfig, MIRAPModel
from mirap.train import save_checkpoint

F64 = torch.float64
Z = {"Cs": 55, "Pb": 82, "I": 53}
TYPES = ["Cs", "Pb", "I"]


def _model():
    cfg = MIRAPConfig(**dict(type_names=TYPES, cutoff_radial=6.0, cutoff_angular=4.0,
                                  widths=[8, 4, 3], n_basis=6, neurons=[16],
                                  type_embedding_dim=4, zbl=2.5, zbl_typewise_factor=0.7))
    torch.manual_seed(0)
    return MIRAPModel(cfg, dtype=F64)


def _pair_cutoff(a, b):
    return min(0.7 * (COVALENT_RADIUS[Z[a] - 1] + COVALENT_RADIUS[Z[b] - 1]), 2.5)


def test_pair_cutoff_table_capped_at_zbl():
    t = _model().zbl_rc_outer_pair
    assert float(t.max()) <= 2.5
    for a, ia in zip(TYPES, range(3)):
        for b, ib in zip(TYPES, range(3)):
            assert t[ia, ib].item() == pytest.approx(_pair_cutoff(a, b), abs=1e-12)
    assert t[0, 2].item() == 2.5                                    # Cs-I: capped (3.18 uncapped)
    assert t[1, 2].item() == pytest.approx(0.7 * (COVALENT_RADIUS[81] + COVALENT_RADIUS[52]))
    assert (_model().zbl_rc_inner_pair == 0).all()


def test_zbl_vanishes_beyond_the_cap(tmp_path):
    """With the network's output off, the energy of a Cs–I dimer is the ZBL
    term alone: positive inside 2.5 Å, exactly zero with zero force beyond."""
    from ase import Atoms
    from mirap.calculator import MIRAPCalculator
    model = _model()
    with torch.no_grad():
        model.w_out.zero_()
        model.e_ref.zero_()
    save_checkpoint(str(tmp_path / "m.pt"), model, {})
    calc = MIRAPCalculator(str(tmp_path / "m.pt"), dtype=F64)

    def ef(r):
        a = Atoms("CsI", positions=[[0, 0, 0], [r, 0, 0]], cell=[30, 30, 30], pbc=True)
        a.calc = calc
        return a.get_potential_energy(), a.get_forces()
    e, f = ef(2.3)
    assert e > 0 and abs(f[0, 0]) > 0
    for r in (2.51, 2.8, 3.1):
        e, f = ef(r)
        assert e == 0.0 and np.abs(f).max() < 1e-12


def test_exported_file_carries_the_capped_cutoffs(tmp_path):
    model = _model()
    export_mirap(model, str(tmp_path / "mirap.txt"))
    z = np.asarray(read_mirap(str(tmp_path / "mirap.txt"))["zbl"])
    rc_outer = z[..., 3]
    assert rc_outer.max() <= 2.5
    np.testing.assert_allclose(rc_outer, model.zbl_rc_outer_pair.numpy(), rtol=0, atol=1e-12)
