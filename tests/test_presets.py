# Copyright 2025 Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Presets: the released tiers by name; the run's input_full.toml."""

import dataclasses
import os

import pytest

from mirap import inputs
from mirap.common.constants import ELEMENTS
from mirap.model import MIRAPConfig, MIRAPModel, resolve_config
from mirap.presets import PRESETS
from mirap.train import TrainConfig, train

DATA = os.path.join(os.path.dirname(__file__), "data", "CrCoNi_train.xyz")
OMAT = [e for e in ELEMENTS[:94] if e not in ("Po", "At", "Rn", "Fr", "Ra")]   # the 89 of OMat24
# (radial, angular cutoff, parameters, descriptor size) of the tiers on the 89 elements, without
# readout_linear
TIERS = {"S": (6.0, 5.0, 317_557, 119), "M": (6.0, 5.0, 1_446_817, 393),
         "L": (6.0, 5.0, 4_966_041, 792), "XL": (6.0, 6.0, 8_267_801, 824),
         "X": (6.0, 6.0, 6_632_827, 411)}


@pytest.mark.parametrize("name", list(PRESETS))
def test_the_presets_are_the_released_tiers(name):
    assert len(OMAT) == 89
    rr, ra, n_par, dim = TIERS[name]
    d = {"preset": name, "type_names": OMAT, "cutoff_radial": rr, "cutoff_angular": ra}
    model = MIRAPModel(MIRAPConfig.from_dict({**d, "readout_linear": False}))
    assert sum(p.numel() for p in model.parameters()) == n_par and model.dim == dim
    # the default adds the linear term on the net's input without the element embedding
    model = MIRAPModel(MIRAPConfig.from_dict(d))
    d_fit = model.w_hidden[0].shape[-2] - model.cfg.type_embedding_dim
    assert model.lin_w.shape == (89, d_fit)
    assert sum(p.numel() for p in model.parameters()) == n_par + 89 * d_fit


def test_an_xl_checkpoint_keeps_its_net():
    # an XL model trained with neurons [512] over the preset's 3 x 384: a checkpoint stores the resolved config,
    # whose keys win over the preset, so it builds with its own net
    base = {"type_names": ["Cr", "Co", "Ni"], "cutoff_radial": 6.0, "cutoff_angular": 6.0}
    assert MIRAPConfig.from_dict({**base, "preset": "XL"}).neurons == [384, 384, 384]
    stored = dataclasses.asdict(MIRAPConfig.from_dict({**base, "preset": "XL", "neurons": [512]}))
    assert MIRAPConfig.from_dict(stored).neurons == [512]


def test_given_keys_override_the_preset():
    base = {"type_names": ["Cr", "Co", "Ni"], "cutoff_radial": 6.0, "cutoff_angular": 6.0}
    c = MIRAPConfig.from_dict({**base, "preset": "X", "mole_experts": 0, "xnet": {"layers": 6}})
    assert c.mole_experts == 0 and c.widths == PRESETS["X"]["widths"]
    assert c.xnet == {**PRESETS["X"]["xnet"], "layers": 6}
    c = MIRAPConfig.from_dict({**base, "preset": "XL", "mp": {"channels": 32}})
    assert c.mp == {**PRESETS["XL"]["mp"], "channels": 32}
    with pytest.raises(ValueError, match="preset"):
        MIRAPConfig.from_dict({**base, "preset": "XXL"})
    # false unsets a key (TOML has no null): ZBL off, with its typewise factor
    c = MIRAPConfig.from_dict({**base, "preset": "S", "zbl": False})
    assert c.zbl is None and c.zbl_typewise_factor is None
    MIRAPModel(c)
    c = MIRAPConfig.from_dict({**base, "preset": "X", "xnet": False})
    assert c.xnet is None
    # false turns the composition experts off as well (true does not say how many)
    c = MIRAPConfig.from_dict({**base, "preset": "M", "mole_experts": False})
    assert c.mole_experts == 0 and type(c.mole_experts) is int and not MIRAPModel(c).uses_composition
    with pytest.raises(ValueError, match="mole_experts"):
        MIRAPConfig.from_dict({**base, "preset": "M", "mole_experts": True})
    with pytest.raises(TypeError):                  # the elements and cutoffs stay required
        MIRAPConfig.from_dict({"preset": "S", "type_names": ["Cr"]})


def test_the_run_writes_every_key(tmp_path):
    # ZBL off: input_full.toml must not bring it back with the preset
    cfg = MIRAPConfig.from_dict({"preset": "S", "type_names": ["Cr", "Co", "Ni"],
                                 "cutoff_radial": 5.0, "cutoff_angular": 4.0, "mole_experts": 0,
                                 "zbl": False})
    tc = TrainConfig(train_xyz=DATA, valid_ratio=0.2, out_dir=str(tmp_path), epochs=1,
                     batch_size=8, device="cpu")
    train(cfg, tc, log=lambda *_: None)
    text = open(tmp_path / "input_full.toml").read()
    assert text.startswith("# mirap ") and "# test_xyz = (unset)" in text
    assert "the preset S expanded" in text and "# preset = (unset)" in text
    d = inputs.read(str(tmp_path / "input_full.toml"))
    assert dataclasses.asdict(resolve_config(MIRAPConfig.from_dict(d["model"]))) == \
        {**dataclasses.asdict(resolve_config(cfg)), "preset": None}
    assert TrainConfig.from_dict(d["train"]) == dataclasses.replace(tc, batch_atoms=0)
