# Train and run a model

This tutorial takes a published dataset of the CrCoNi alloy to molecular
dynamics. You train a tier-M model, check its errors, run MD in LAMMPS and use
the model from Python. It assumes the [installation](../installation.md) is
done: the Python package, and LAMMPS with `pair_style mirap/kk` for the MD step.
The files are in `examples/crconi`. The outputs shown below come from one run on
one NVIDIA V100; your numbers will differ slightly.

```bash
cd examples/crconi
bash download.sh                                                     # train.xyz, validation.xyz
mirap train input.toml                                               # writes run/mirap_final.pt and run/mirap.txt
mirap plot run/loss.out --out loss.png                               # the learning curves
mirap predict run/mirap_final.pt validation.xyz --out pred --name validation
lmp -k on g 1 -sf kk -pk kokkos newton on neigh half -in in.crconi   # NPT MD with run/mirap.txt
```

## 1. Get the data

`download.sh` fetches the training set (3,030 frames, 257,880 atoms) and the
published validation set (623 frames) of the
[NEP-CrCoNi](https://github.com/mushroomfire/NEP-CrCoNi) repository (MIT
license; cite the paper named in `examples/crconi/README.md`). Both are extended
XYZ files with energies, forces and virials. Other formats and very large sets
are covered in [Training data](../guide/training-data.md).

## 2. Train

`input.toml` is the recipe for small and medium datasets
([Recommended recipes](../guide/training.md#recommended-recipes)):

```toml
[model]
preset = "M"                  # the architecture of tier M
type_names = ["Cr", "Co", "Ni"]
cutoff_radial = 6.0
cutoff_angular = 5.0
mole_experts = false          # a few elements: no composition experts

[train]
train_xyz = "train.xyz"
test_xyz = "validation.xyz"   # the published validation set, as the test set
valid_ratio = 0.1             # 10 % of train.xyz for validation during training
batch_size = 64               # frames per step
lr = 1e-3                     # the learning rate falls from lr to lr_min (cosine)
lr_min = 1e-6
stage2_start = 0.67           # the last third of the steps weighs the energy 10 times more
compile = true                # torch.compile on GPUs (needs a C compiler)
out_dir = "run"
```

The `preset` sets the architecture of a tier: S, M, L, XL or X (see
[Presets](../guide/input-parameters.md#presets) and
[Model family](../models/index.md)). Any key you give next to the preset
overrides the preset's value. The keys not given keep their defaults: 100
epochs, the loss weights 20 / 20 / 5 of energy, forces and stress, and an
evaluation every epoch. `examples/input-reference.toml` lists every key with
its default.

The run uses the GPU when there is one (`device = "auto"`). Without a GPU, set
`compile = false`; the run then takes much longer.

`mirap train input.toml` prints a header, one row per epoch and the final
errors. The errors are MAEs: E in meV/atom, F in meV/Å and S in GPa.
[What the log shows](../guide/training.md#what-the-log-shows) explains each line.

```text
system  torch 2.9.1+cu126 · 1 × Tesla V100-SXM2-16GB (16 GiB) · float32 (no TF32) · compiled (inductor) · seed 0
output  run
data    stratified split (seed 0): 12 stratums, 111 tiny-cell and 16 rare-stratum frames kept in training
data    train: train.xyz → run/arrays/train (2,739 frames, written)
data    valid: train.xyz → run/arrays/valid (291 frames, written)
data    test: validation.xyz → run/arrays/test (623 frames, written)
data    train 2,739 frames (231,480 atoms) · valid 291 frames · test 623 frames
        arrays loaded in 3.6 s (with the conversion of the xyz files) · training frames held in memory
model   3 elements · local layer rc 6 / 5 Å · widths [24, 12, 10, 8, 6] (l_max 4) · D 393
        fitting net [256, 256]
        ZBL typewise, r_out = min(0.7 (R_a + R_b), 2.5 Å), r_in = 0
        178,395 parameters (Muon 175,960 · AdamW 2,435)
train   100 epochs × 43 steps · 64 frames per step · lr 1.0e-03 → 1.0e-06 (warmup 43 steps) · λ E/F/V 20/20/5
        energy references: least squares on the epoch's residuals after each epoch; the final model's: an L1 refit on every training frame
loss    energy MAE; forces MAE; lambda_e x 10 from step 2,881 of 4,300

MAE: E meV/atom, F meV/Å, S GPa
epoch       lr      loss   train_E  train_F  train_S   valid_E  valid_F  valid_S      time
  compile  force graph traced and compiled in 0:03:37 (the first step)
    1  9.8e-04     23.08     70.29    318.3   2.7090     69.77    317.7   2.5333   0:05:05
    2  1.0e-03     11.79     32.65    194.4   2.2314     31.34    195.6   2.0357   0:00:02
   ...
   50  5.1e-04     2.363      3.36     54.8   0.1944      3.49     62.8   0.2057   0:00:02
   ...
   67  2.5e-04     2.203      2.82     51.9   0.1786      3.00     61.9   0.1938   0:00:02
   68  2.4e-04     2.686      2.67     52.3   0.2118      2.88     62.2   0.2134   0:00:02
   ...
  100  1.0e-06     2.343      1.02     51.8   0.1911      1.54     62.1   0.1958   0:00:02

done    100 of 100 epochs in 0:08:02 (0.13 GPU·h)
final   epoch 100 · energy references refit (L1) on all 2,739 training frames in 37.1 s
        their change: median 0.18 meV, largest 0.2 meV (Cr, in 1,905 frames)
        valid MAE E 1.53 meV/atom · F 62.1 meV/Å · S 0.1958 GPa
        test  MAE E 2.64 meV/atom · F 88.4 meV/Å · S 0.2066 GPa
lammps  mirap.txt: pair_style mirap/kk
files   run/{mirap_final.pt, mirap.txt, input_full.toml, loss.out, train.log, mirap_checkpoint.pt, result.json}
```

The first step traces and compiles the force graph, and the first epoch also
compiles the evaluation graph. After that, an epoch takes about 2 s.

The run writes to `run/`:

| file | content |
|---|---|
| `mirap_final.pt` | the trained model: its configuration, its weights and the versions it was trained with |
| `mirap.txt` | the trained model for LAMMPS (`pair_style mirap/kk`); MIRAP-X: `mirap_mliap.pt` (`pair_style mliap unified`) |
| `input_full.toml` | every input key at the value the run used (written at the start) |
| `loss.out` | the MAE per evaluated epoch |
| `train.log` | the screen output |
| `mirap_checkpoint.pt` | the whole training state (for `resume`) |

### The learning curves

`mirap plot` draws the loss and the errors of every epoch from `run/loss.out`:

```bash
mirap plot run/loss.out --out loss.png
```

![The loss and the training and validation errors of the energy, the forces and the stress over the 100 epochs](../assets/crconi-loss.png)

- The loss steps up at epoch 68, where the second stage starts
  (`stage2_start = 0.67`): the energy term weighs 10 times more from there
  on, and the energy error falls further while the force error stays.
- From about epoch 50 on, the validation error of the forces stays near
  62 meV/Å while the training error still falls: the model then learns the
  training frames rather than the potential energy surface. More epochs or
  smaller batches lower the training error, not the validation error, on a
  dataset of this size.

## 3. Check the errors

`mirap predict` evaluates a model on any labelled set. It writes the predictions
next to the reference labels. `mirap plot` then draws the parity plots:

```bash
mirap predict run/mirap_final.pt validation.xyz --out pred --name validation   # writes pred/validation.npz
mirap plot pred/validation.npz --out parity.png
```

```text
validation: 623 frames · MAE / RMSE E 2.64 / 3.72 meV/atom · F 88.4 / 127.9 meV/Å · S 0.2066 / 0.3311 GPa  (pred/validation.npz)
```

![Parity plots of the energy per atom, the force components and the stress components on the 623 validation frames](../assets/crconi-parity.png)

The same functions are available from Python; see
[Predictions and parity plots](../guide/prediction.md#predictions-and-parity-plots).

## 4. Run MD in LAMMPS

`in.crconi` is an ordinary LAMMPS input. It runs an NPT simulation of an
equimolar random CrCoNi solid solution: 256,000 atoms (40³ fcc unit cells),
300 K, 0 bar, 2000 steps. The MIRAP lines are:

```lammps
pair_style mirap/kk
pair_coeff * * ${model} Cr Co Ni      # one element per atom type
```

Run it on one GPU:

```bash
lmp -k on g 1 -sf kk -pk kokkos newton on neigh half -in in.crconi
```

`-var n N` sets the cell to N³ unit cells (4 N³ atoms), `-var model FILE`
another model file. On CPUs, use `-k on t 8` (8 threads) instead of `g 1`,
and a smaller cell, e.g. `-var n 10` (4,000 atoms).

The pair style reports in the log which kernels it uses:

```text
mirap/kk: shared fitting net as GEMMs (cuBLAS)
mirap/kk: generated readout M (slot 2) matches the model: in use
...
mirap/kk: fast kernels compiled for the model's dimensions: in use (mask 3)
mirap/kk: angular forces over pair-balanced teams (256 pairs per team)
mirap/kk: a GPU's atoms in chunks of 1048576 when it has more (pair_style mirap/kk chunk N|off)
```

Every build contains the fast readouts of the tiers S, M, L and XL. This model
has the tier-M architecture, so it runs on the M readout. A model with another
architecture runs on the generic kernels, or runs as fast if you generate a
readout for it. See
[One build for every model](../reference/kernel.md#one-build-for-every-model).

The cell relaxes from the starting lattice constant. Its edge length `cella`
settles near 141.5 Å (40 unit cells):

```text
   Step          Temp          PotEng         Press          Volume         Cella
         0   600           -1855557.5      12286.067      2796069.9      140.88
       100   305.25645     -1846369.5      765.29168      2836289.3      141.55227
       ...
      1900   299.23388     -1847073.6      6.9821008      2833428.4      141.50466
       ...
Loop time of 69.1542 on 1 procs for 2000 steps with 256000 atoms

Performance: 2.499 ns/day, 9.605 hours/ns, 28.921 timesteps/s, 7.404 Matom-step/s
```

### Speed and system size

The same input on the same V100 at five cell sizes:

| `-var n` | atoms | timesteps/s | Matom-step/s |
|---|---|---|---|
| 10 | 4,000 | 636 | 2.5 |
| 20 | 32,000 | 206 | 6.6 |
| 30 | 108,000 | 68.3 | 7.4 |
| 40 | 256,000 | 28.9 | 7.4 |
| 50 | 500,000 | 14.8 | 7.4 |

Every step has a fixed cost of about 1 ms, from the kernel launches, the
neighbour list and the NPT update, whatever the number of atoms. In a small
cell this cost dominates: 4,000 atoms run at under 40 % of the GPU's rate.
From about 10⁵ atoms per GPU the rate per atom stays nearly constant. Compare
the speed of models and GPUs on cells of this size.

`mirap.txt` holds every element of the model, and its composition experts if it
has any. `mirap export` writes the same file from any checkpoint. It has
options to keep a subset of the elements or to fix a composition; see
[Export](../reference/export.md).

## 5. Use the model from Python

The ASE calculator reads the checkpoint directly:

```python
from ase.io import read
from mirap.calculator import MIRAPCalculator

atoms = read("validation.xyz", index=0)
atoms.calc = MIRAPCalculator("run/mirap_final.pt", device="cuda")
print(atoms.get_potential_energy(), atoms.get_forces().shape)
```

It works with every ASE tool. For MD with ASE, `MIRAPMDCalculator` is the
faster calculator; see [Python](../guide/prediction.md).

## A pretrained model instead

The [pretrained models](../models/index.md) are universal (89 elements) and run
without training. Export one once. The pair style merges its composition
experts for the simulated atoms, and `pair_coeff` keeps only the elements you
map:

```bash
mirap export mirap-m-omat.pt mirap_m.txt
lmp -k on g 1 -sf kk -pk kokkos newton on neigh half -in in.crconi -var model mirap_m.txt
```

The log then names the elements in use:

```text
mirap/kk: 3 of the model's 89 elements in use: Cr Co Ni
```
