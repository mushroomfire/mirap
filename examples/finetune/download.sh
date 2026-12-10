#!/bin/bash
# Copyright 2025 Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# Download the Matbench Discovery fine-tuning data:
# - MPtrj (Deng et al. 2023, figshare 23713842, CC-BY-4.0): MPtrj_2022.9_full.json, 12.2 GB,
#   1,580,395 frames of 145,923 materials;
# - sAlex (Meta FAIR, OMat24 release 241018, CC-BY-4.0; https://huggingface.co/datasets/facebook/OMAT24):
#   train 10,447,765 frames (8.1 GB), val 553,218 frames (0.4 GB), as aselmdb shards.
#   bash download.sh [DEST]        (default: ./raw)
# The sAlex shards land in DEST/salex_{train,val}/salex/, the layout examples/omat24/convert.py reads.
set -e
DEST=${1:-raw}
mkdir -p $DEST/mptrj && cd $DEST
[ -f mptrj/MPtrj_2022.9_full.json ] || wget -q -c -O mptrj/MPtrj_2022.9_full.json \
    https://ndownloader.figshare.com/files/41619375
U=https://dl.fbaipublicfiles.com/opencatalystproject/data/omat/241018/sAlex
for split in val train; do
  mkdir -p salex_$split/salex
  [ -f salex_$split/done ] && continue
  wget -q -c $U/$split.tar.gz && tar xzf $split.tar.gz -C salex_$split/salex --strip-components=1 \
    && rm $split.tar.gz && touch salex_$split/done
  echo "sAlex $split: $(ls salex_$split/salex/*.aselmdb | wc -l) shards"
done
