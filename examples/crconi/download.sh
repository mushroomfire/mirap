#!/bin/bash
# Copyright 2025 Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# The CrCoNi training and validation sets of the NEP-CrCoNi repository (MIT license):
#   https://github.com/mushroomfire/NEP-CrCoNi
#   Y.-C. Wu, T. Mäkinen, M. Alava and A. Esfandiarpour, Commun. Mater. 7, 245 (2026),
#   https://doi.org/10.1038/s43246-026-01245-3
# train.xyz: 3,030 frames (257,880 atoms); validation.xyz: 623 frames (67,416 atoms).
#   bash download.sh
set -euo pipefail
URL=https://raw.githubusercontent.com/mushroomfire/NEP-CrCoNi/main/datasets
for f in train.xyz validation.xyz; do
  [ -f "$f" ] || curl -fL -o "$f" "$URL/$f"
done
