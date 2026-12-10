# Training the OMat24 models

This page trains the OMat24 models (tiers S, M, L, XL and X, 89
elements) on the full OMat24 dataset, evaluates them and runs them in
LAMMPS. Fine-tuning from a trained model is described in
[Fine-tune a pretrained model](../tutorials/fine-tuning.md) (`examples/finetune/`).

The files are in `examples/omat24/`. The data and the trained models are not
included; the last steps work with any trained model and without the data.

| file | purpose |
|---|---|
| `download.sh` | download and unpack OMat24 |
| `convert.py` | aselmdb shards → mirap array datasets |
| `input-s.toml`, `input-m.toml`, `input-l.toml`, `input-xl.toml`, `input-x.toml` | the training configurations of the five tiers: minimal [preset](../guide/input-parameters.md#presets) inputs with the elements, the cutoffs and the run settings |
| `evaluate.py` | per-subset MAE and RMSE of a checkpoint |
| `in.crconi` | LAMMPS NPT of an equimolar CrCoNi alloy |

## 1. Data

[OMat24](https://huggingface.co/datasets/facebook/OMAT24) (Meta FAIR,
CC-BY-4.0) holds about 110 M DFT calculations (PBE/PBE+U, VASP) of bulk
inorganic structures (rattled structures, AIMD snapshots and relaxation
trajectories) of 89 elements. The example uses the training split and the
validation split of release 241018 (11 subsets each).

`download.sh` fetches both (about 182 GB compressed for the training set)
from `https://dl.fbaipublicfiles.com/opencatalystproject/data/omat/241018/omat/{train,val}/<subset>.tar.gz`:

```bash
bash download.sh raw            # raw/train/<subset>/*.aselmdb, raw/val/<subset>/*.aselmdb
```

## 2. Convert to array datasets

```bash
pip install ase
python convert.py raw/train arrays/train 64        # 64 processes
python convert.py raw/val   arrays/val   64
```

- Each `aselmdb` shard is converted in parallel into a part directory.
- The parts are then merged into one flat [array dataset](../guide/training-data.md#array-datasets)
  with a subset label per frame.
- Several jobs can share the work: run them with `--convert-only`, then
  run once more without it to merge.
- The result is about 25 bytes per atom plus the frame arrays.

## 3. Train

```bash
mirap train input-m.toml                    # or input-s.toml, input-l.toml
torchrun --standalone --nproc_per_node=2 -m mirap.train input-xl.toml   # XL: 2 GPUs
torchrun --standalone --nproc_per_node=8 -m mirap.train input-x.toml      # MIRAP-X: 5 epochs, 8 GPUs
```

The paths point to `arrays/train` and `arrays/val`; the output goes to
`run-s/`, `run-m/`, `run-l/`, `run-xl/` or `run-x/`. Every run writes
`input_full.toml` (every key at the value it used). The S, M, L and XL
configurations differ in the model (X is `preset = "X"`:
[Presets](../guide/input-parameters.md#presets)):

| | S | M | L | XL |
|---|---|---|---|---|
| widths ($l_\text{max}$) | [16, 8, 6, 4] (3) | [24, 12, 10, 8, 6] (4) | [32, 16, 12, 8, 6] (4) | [64, 16, 12, 8, 6] (4) |
| cutoffs, radial / angular | 6 / 5 Å | 6 / 5 Å | 6 / 5 Å | 6 / 6 Å |
| probes | [2, 2, 1] | [4, 4, 2, 2] | [8, 4, 4, 2] | [8, 4, 4, 2] |
| fitting net (SiLU) | 2 × 128 | 2 × 256 | 3 × 384 | 1 × 512 |
| message layers | – | – | – | 1 |

XL's one hidden layer of 512 is set in `input-xl.toml` (`neurons = [512]`)
over the preset's 3 × 384.

- **Common model settings:** composition experts (`mole_experts` 8), film
  radial functions with 4 modes (one row per neighbour element), a shared
  fitting network with a 32-dimensional element embedding, ZBL (`zbl` 2.5,
  `zbl_typewise_factor` 0.7); the message layer of XL has shared radial functions. The full settings are in
  [Input parameters](../guide/input-parameters.md#inputs-of-the-released-tiers).
- **Training,** the same for S, M, L and XL (MIRAP-X: 5 epochs, 8 GPUs):
    - MAE loss with the force-error norm, weights 20 / 20 / 5;
    - hybrid Muon, cosine learning rate $4 \cdot 10^{-3} \to 2 \cdot 10^{-6}$
      after a warmup of 0.05 epoch;
    - 30,000 atoms per batch, 12 epochs;
    - the descriptor scaling on every training frame;
    - validation on 50,000 frames every epoch;
    - `compile`, TF32 (the default), `resume`.
- **XL** is trained on two GPUs with `torchrun`
  (`ddp_batch` `"global"`: the same steps as one GPU,
  [multi-GPU training](../guide/training.md#multi-gpu-training)).
- **Memory:** the arrays are loaded into host RAM. Set
  `arrays_in_memory = false` to memory-map them instead (slower on
  network file systems).

The screen output is described in [Training](../guide/training.md#what-the-log-shows)
and [Outputs](../guide/outputs.md). At the end of the run the energy
references are refit by L1 on every training frame and the result is
saved as `mirap_final.pt`.

## 4. Evaluate

```bash
python evaluate.py run-m/mirap_final.pt arrays/val
```

It prints the MAE and RMSE per subset and overall: energy per atom
(meV/atom), force components (meV/Å) and stress components (GPa). An optional
third argument sets the atoms per model call (default 60000).

## 5. Molecular dynamics

Every tier has composition experts. The exported file keeps them,
and the pair style merges them for the composition of the simulated atoms
([Molecular dynamics § Composition experts](../md/lammps.md#composition-experts)):

```bash
mirap export run-m/mirap_final.pt mirap_m.txt
lmp -k on g 1 -sf kk -pk kokkos newton on neigh half -in in.crconi -var model mirap_m.txt
```

`in.crconi` builds a random fcc CrCoNi alloy of 4000 atoms at a lattice
constant of 3.522 Å (about the PBE value; the NPT run relaxes it) and runs
NPT at 300 K and 0 bar. The log starts with

```text
mirap/kk: 3 of the model's 89 elements in use: Cr Co Ni
mirap/kk: 8 composition experts, merged for the composition of the simulated atoms (at each run)
```

The same file works for any other system: change `create_box`, the masses
and the `pair_coeff` line.

## Using the model from Python

```python
from mirap.calculator import MIRAPCalculator
atoms.calc = MIRAPCalculator("run-m/mirap_final.pt", device="cuda")
```

See [Prediction in Python](../guide/prediction.md).
