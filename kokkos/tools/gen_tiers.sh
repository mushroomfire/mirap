#!/usr/bin/env bash
# Copyright 2025 Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# Write the generated readouts of the S, M, L and XL tiers into kokkos/src (slots 1, 2, 4
# and 5 of every build of pair_style mirap/kk; the XL message layer's as mirap_gen_mp3): the
# architectures of mirap/presets.py, from models with random weights (the generated code depends
# on the architecture only). Run it after a change of those presets or of tools/gen_atom.py, and
# commit the files.
#   kokkos/tools/gen_tiers.sh            (python: $PYTHON, default python3, with mirap and torch)
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY=${PYTHON:-python3}
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
"$PY" "$HERE/../check/make_model.py" "$TMP" rel_S rel_M rel_L rel_XL > /dev/null
"$PY" "$HERE/gen_atom.py" "$TMP/rel_S.txt" "$HERE/../src" --slot 1 --name S | tail -1
"$PY" "$HERE/gen_atom.py" "$TMP/rel_M.txt" "$HERE/../src" --slot 2 --name M | tail -1
"$PY" "$HERE/gen_atom.py" "$TMP/rel_L.txt" "$HERE/../src" --slot 4 --name L | tail -1
"$PY" "$HERE/gen_atom.py" "$TMP/rel_XL.txt" "$HERE/../src" --slot 5 --name XL --mp 3 | tail -2
