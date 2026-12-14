# Copyright 2025 Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""The final errors and epoch of a training run, read from its ``train.log``
(the model file holds no errors)."""

import os
import re

LINE = re.compile(r"^\s+(train|valid|test)\s+MAE E (\S+) meV/atom · F (\S+) meV/Å · S (\S+) GPa(?: · M (\S+) meV/μB)?\s*$")


def final_errors(out_dir) -> dict:
    """{set: {"E_mae", "F_mae", "S_mae"}} of the final model (the lines after
    the last ``final`` line of ``out_dir/train.log``), and ``"epoch"``."""
    text = open(os.path.join(out_dir, "train.log"), encoding="utf-8").read().splitlines()
    start = max(i for i, l in enumerate(text) if l.startswith("final "))
    out = {"epoch": int(re.search(r"^final\s+epoch (\d+)", text[start]).group(1))}
    for line in text[start + 1:]:
        m = LINE.match(line)
        if m:
            out[m.group(1)] = {"E_mae": float(m.group(2)), "F_mae": float(m.group(3)),
                               "S_mae": float(m.group(4))}
            if m.group(5):                                  # a model with spin
                out[m.group(1)]["M_mae"] = float(m.group(5))
    return out
