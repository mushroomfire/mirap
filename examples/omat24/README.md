# OMat24: the released MIRAP models

This example trains the OMat24 bases of the released MIRAP family (tiers S,
M, L and XL; 89 elements) on the full OMat24 dataset (1.9 · 10⁹
atoms), evaluates them and runs them in LAMMPS. The data and the trained
models are not included; the models are distributed separately.

The full walkthrough is in the documentation:
[Training the OMat24 models](https://mushroomfire.github.io/mirap/models/omat24/).

| file | purpose |
|---|---|
| `download.sh` | download and unpack OMat24 (train + original validation release, 241018) |
| `convert.py` | aselmdb shards → mirap array datasets, in parallel |
| `input-s.toml`, `input-m.toml`, `input-l.toml`, `input-xl.toml`, `input-x.toml` | the training configurations of the five tiers: minimal inputs with `preset` (S, M, L, XL, X), the elements and the cutoffs |
| `evaluate.py` | per-subset MAE / RMSE of a checkpoint on array data (E meV/atom, F meV/Å, S GPa) |
| `in.crconi` | LAMMPS NPT of an equimolar CrCoNi alloy with the model |

Quick use of a trained model (`mirap-m-omat.pt`; the others work the same
way). The pair style merges the composition experts of a released model for
the simulated atoms:

```bash
mirap export mirap-m-omat.pt mirap_m.txt
lmp -k on g 1 -sf kk -pk kokkos newton on neigh half -in in.crconi -var model mirap_m.txt
```

Workflow from scratch:

```bash
bash download.sh raw                                  # ~182 GB compressed
python convert.py raw/train arrays/train 64           # ~106 GB of arrays
python convert.py raw/val arrays/val 64
mirap train input-m.toml                              # 12 epochs
torchrun --standalone --nproc_per_node=2 -m mirap.train input-xl.toml   # XL: 2 GPUs
torchrun --standalone --nproc_per_node=8 -m mirap.train input-x.toml      # MIRAP-X: 5 epochs, 8 GPUs
python evaluate.py run-m/mirap_final.pt arrays/val
```

OMat24 is released by Meta FAIR under CC-BY-4.0
(https://huggingface.co/datasets/facebook/OMAT24).
