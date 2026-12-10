# Fine-tune a pretrained model

Fine-tuning starts a training run from a trained model instead of from scratch. Use
it to move a [pretrained model](../models/index.md) to your own data or to the DFT
settings of another dataset. The worked example on this page is how the released
`-oam` models were made: the OMat24 bases moved to the settings of the Materials
Project (MPtrj and sAlex), as Matbench Discovery requires. Its files are in
`examples/finetune/`.

## 1. A pretrained model

Download the base model of the tier you want, for example `mirap-m-omat.pt`
([Pretrained models](../models/index.md)).

## 2. Data

Any training data works ([Training data](../guide/training-data.md)). For the
example, download MPtrj and sAlex and convert them to array datasets:

```bash
cd examples/finetune
bash download.sh raw         # MPtrj (12.2 GB JSON) and sAlex (aselmdb shards)
python convert_mptrj.py raw/mptrj/MPtrj_2022.9_full.json arrays/mptrj   # -> train, val (1 % of materials)
python ../omat24/convert.py raw/salex_train arrays/salex_train 32
python ../omat24/convert.py raw/salex_val arrays/salex_val 32
```

The MPtrj energy is the uncorrected VASP energy (Matbench Discovery applies the
MP2020 corrections to the prediction itself); MPtrj stresses are VASP's (kBar,
positive under compression) and become σ = −0.1 GPa · s.

## 3. Check the labels

Data converted from another code can carry unit or sign errors. `check_labels.py`
compares a converted set with the predictions of the pretrained model:

```bash
python check_labels.py mirap-m-omat.pt arrays/mptrj/val
```

Forces and stresses must follow the predictions with a slope near +1 (a sign error
gives −1, a unit slip a factor of 10). The energies agree up to one offset per
element, which a change of pseudopotentials causes; the trainer refits these offsets
at the start (below).

## 4. The input

The input names the pretrained model in `init_from` and has no `[model]` table: the
architecture comes from the checkpoint. `examples/finetune/input-m.toml`:

```toml
[train]
init_from = "mirap-m-omat.pt"
valid_arrays = "arrays/mptrj/val"
epochs = 1
batch_atoms = 30000
warmup_epochs = 0.1
lr = 3e-4
lr_min = 1e-6
weight_decay = 1e-3
lambda_e = 160.0
lambda_f = 20.0
lambda_v = 5.0
device = "cuda"
compile = true

[[train.train_sets]]
path = "arrays/mptrj/train"
weight = 8

[[train.train_sets]]
path = "arrays/salex_train"

[[train.train_sets]]
path = "omat24/arrays/train"
weight = 0.05
energy = false
```

- One epoch is every sAlex frame once, every MPtrj frame 8 times and a fresh 5 % of
  OMat24. `train_sets` mixes array datasets at these sampling weights
  ([Input parameters](../guide/input-parameters.md#data)).
- The replay of OMat24 keeps what the model knew. Its energies come from other DFT
  settings, so it enters with forces and stresses only (`energy = false`).
- The larger energy weight (`lambda_e`) raises the weight of the energies of the new
  data.
- `freeze` keeps groups of parameters fixed.

## 5. Train

```bash
mirap train input-m.toml
```

At the start the trainer:

1. takes the architecture and the weights from the checkpoint;
2. keeps the descriptor scaling (`init_scaling = "keep"`), or recalibrates it on the
   new data and folds the change into the first layer (`"recalibrate"`), so the loaded
   function is the same either way;
3. refits the element reference energies on the new data (`init_energy_ref = "refit"`)
   and logs the largest changes. A change of pseudopotentials shifts the energy of an
   element by a constant; the refit absorbs it before the first step;
4. logs the validation error of the loaded model as `start:`.

The optimiser and the learning-rate schedule start afresh; `epochs` counts epochs of
the new data. The output is that of any training run
([Training outputs](../guide/outputs.md)): `mirap_final.pt` and, for every tier but X,
`mirap.txt` for molecular dynamics.
