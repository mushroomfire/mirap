#!/bin/bash
# Copyright 2025 Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# Download and unpack OMat24 (Meta FAIR, CC-BY-4.0; https://huggingface.co/datasets/facebook/OMAT24):
# the training set (release 241018, 11 subsets, ~182 GB compressed) and the
# original validation set of the same release (1,077,382 frames).
#   bash download.sh [DEST]        (default: ./raw)
set -e
DEST=${1:-raw}
U=https://dl.fbaipublicfiles.com/opencatalystproject/data/omat/241018/omat
SUBSETS="rattled-300-subsampled rattled-500-subsampled rattled-1000-subsampled rattled-relax
         rattled-300 rattled-500 rattled-1000
         aimd-from-PBE-1000-npt aimd-from-PBE-1000-nvt aimd-from-PBE-3000-npt aimd-from-PBE-3000-nvt"
for split in val train; do
  mkdir -p $DEST/$split && cd $DEST/$split
  for s in $SUBSETS; do
    [ -f $s.done ] && continue
    wget -q -c $U/$split/$s.tar.gz && tar xzf $s.tar.gz && rm $s.tar.gz && touch $s.done
    echo "$split/$s: $(du -sh $s | cut -f1)"
  done
  cd - > /dev/null
done
