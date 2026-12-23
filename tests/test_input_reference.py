# Copyright 2025 Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""examples/input-reference.toml lists every input key, is a valid input and
is what examples/input_reference.py makes from the current code and docs."""

import dataclasses
import os
import re
import sys
import tomllib

from mirap import inputs
from mirap.charge import ChargeConfig
from mirap.model import MIRAPConfig
from mirap.mp import MPConfig
from mirap.train import TrainConfig, check_validation
from mirap.xnet import XConfig

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REF = os.path.join(ROOT, "examples", "input-reference.toml")


def test_the_reference_is_up_to_date(tmp_path):
    sys.path.insert(0, os.path.join(ROOT, "examples"))
    import input_reference
    input_reference.main([str(tmp_path / "ref.toml")])
    assert open(tmp_path / "ref.toml").read() == open(REF).read(), \
        "run python examples/input_reference.py"


def test_the_reference_lists_every_key_and_loads():
    text = open(REF).read()
    parts = re.split(r"^(?:# )?\[{1,2}([\w.]+)\]{1,2}$", text, flags=re.M)
    tables = dict(zip(parts[1::2], parts[2::2]))
    for table, cls, skip in (("model", MIRAPConfig, {"mp", "xnet", "charge"}), ("model.mp", MPConfig, ()),
                             ("model.xnet", XConfig, ()), ("model.charge", ChargeConfig, ()),
                             ("train", TrainConfig, {"train_sets"})):
        for f in dataclasses.fields(cls):
            if f.name not in skip:
                assert re.search(rf"^(?:# )?{f.name} =", tables[table], re.M), (table, f.name)
    keys = "\n".join(re.findall(r"^# (\w+ = .*)$", tables["model.charge"], re.M))
    ChargeConfig.from_dict(tomllib.loads(keys)).validate()
    d = inputs.read(REF)
    MIRAPConfig.from_dict(d["model"]).validate()
    check_validation(TrainConfig.from_dict(d["train"]))
