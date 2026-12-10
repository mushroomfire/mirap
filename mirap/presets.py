# Copyright 2025 Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""The architectures of the released tiers: ``preset = "M"`` in the model
section stands for the keys below. The input still names
the elements and the cutoffs; a key it sets overrides the preset's (in
``mp`` and ``xnet`` key by key), and ``false`` unsets one (TOML has no null):
``zbl = false`` turns the preset's ZBL off (and its typewise factor).

The cutoffs of the released tiers (radial / angular, Å): S, M, L 6 / 5;
XL and X 6 / 6 (X: the MIRAP-X pairs within 5 Å).
"""

import copy
from typing import Dict

_L3 = dict(gram_degrees=[1, 2], diag_degrees=[3], couplings=[[2, 1, 1]],
           diag_triples=[[2, 2, 2], [1, 1, 2], [1, 2, 3], [2, 3, 3]])
_L4 = dict(gram_degrees=[1, 2], diag_degrees=[3, 4], couplings=[[2, 1, 1]],
           diag_triples=[[2, 2, 2], [1, 1, 2], [1, 2, 3], [2, 3, 3], [1, 3, 4]])
# the typewise ZBL; its takeover of the short pairs is an input option, off by default
_ZBL = dict(zbl=2.5, zbl_typewise_factor=0.7)
_EXPERTS = dict(mole_experts=8)

PRESETS: Dict[str, Dict] = {
    "S": dict(widths=[16, 8, 6, 4], probe_ranks=[2, 2, 1], **_L3,
              neurons=[128, 128], **_EXPERTS, **_ZBL),
    "M": dict(widths=[24, 12, 10, 8, 6], probe_ranks=[4, 4, 2, 2], **_L4,
              neurons=[256, 256], **_EXPERTS, **_ZBL),
    "L": dict(widths=[32, 16, 12, 8, 6], probe_ranks=[8, 4, 4, 2], **_L4,
              neurons=[384, 384, 384], **_EXPERTS, **_ZBL),
    "XL": dict(widths=[64, 16, 12, 8, 6], probe_ranks=[8, 4, 4, 2], **_L4,
                  neurons=[384, 384, 384], **_EXPERTS, **_ZBL,
                  mp=dict(channels=64, l_max=3, widths=[64, 32, 16, 16], probe_ranks=[8, 4, 2])),
    "X": dict(widths=[64, 16, 12, 8, 6], probe_ranks=[4, 2, 2, 1], **_L4,
              neurons=[384, 384, 384], **_EXPERTS, **_ZBL,
              xnet=dict(channels=64, l_max=4, layers=4, radial_hidden=64, type_dim=32, heads=4,
                        ffn_mult=4, cutoff=5.0)),
}


def expand(d: Dict) -> Dict:
    """The model keys of ``d`` with its ``preset`` filled in (the keys of
    ``d`` win; the ``mp`` / ``xnet`` dictionaries are merged key by key)."""
    name = d.get("preset")
    if name is None:
        return dict(d)
    if name not in PRESETS:
        raise ValueError(f"preset {name!r}: one of {sorted(PRESETS)}")
    out = copy.deepcopy(PRESETS[name])
    if d.get("zbl") in (False, None) and "zbl" in d and "zbl_typewise_factor" not in d:
        out.pop("zbl_typewise_factor", None)                  # ZBL off: its factor goes too
    for k, v in d.items():
        if k in ("mp", "xnet") and isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = {**out[k], **v}
        else:
            out[k] = v
    return out
