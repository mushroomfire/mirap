# Training

```bash
mirap train input.toml
```

The trainer converts XYZ files into array datasets (or opens the arrays),
fixes the descriptor scaling on every training frame, and trains for `epochs` epochs on one
device, or on several under `torchrun`. It writes the trained model, a loss log,
the final errors, a checkpoint and `input_full.toml` (every input key at the
value the run used: the preset and the defaults filled in) to `out_dir`. Every key of `input.toml` is listed in
[Input parameters](input-parameters.md) (and, with its default, in
`examples/input-reference.toml`, grouped as required, commonly set, set by
the preset, advanced and tests only), every file in
[Outputs](outputs.md). Stress is in GPa throughout (1 meV/Å³ =
0.16021766 GPa).

## What the log shows

The screen output of the tutorial [Train and run a model](../tutorials/first-model.md)
(tier M, one V100), with most epoch rows left out:

```text
 __  __ ___ ____      _    ____
|  \/  |_ _|  _ \    / \  |  _ \
| |\/| || || |_) |  / _ \ | |_) |
| |  | || ||  _ <  / ___ \|  __/
|_|  |_|___|_| \_\/_/   \_\_|

Moment-Invariant Radial–Angular Potential · version 1.0.0
author: Yongchao Wu, email: 934313174@qq.com
2026-12-10 16:41:24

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

- The header names the versions (with the git commit when mirap runs from a
  git checkout, `+` for local changes), the author, the data, the model and
  the schedule. `D` is the descriptor length.
- The `loss` line names the loss terms and, with `stage2_start`, the step
  from which the energy weighs `stage2_energy_factor` times more (the loss
  steps up there, at epoch 68).
- The first step traces and compiles the force graph (`compile`), and the
  first evaluated epoch compiles the evaluation graph: epoch 1 takes longer.
- Each evaluated epoch prints the MAE of the energy per atom (meV/atom), the
  force components (meV/Å) and the stress components (GPa), for the training
  set and the validation set, under the column names of `loss.out`. The
  training error is taken on a fixed random sample of `valid_max_frames`
  training frames (50,000 when 0; a smaller training set is evaluated
  whole), the same for XYZ and array data.
- There is no best-epoch selection: the model of the last epoch is the
  result.
- After each epoch the energy references are shifted by least squares on the
  residuals accumulated over the epoch (no extra pass). At the end they are
  refit (L1, the estimator of the MAE loss) on every training frame (a
  compiled energy-only pass; with several GPUs each rank takes a share).
  `mirap_final.pt` holds this model, and the `final` lines give its MAE on
  the validation and test sets.
- With `"log_every": N` a progress line of the training steps (`epoch e/E ·
  step s/S (x %) · loss · atoms/s · mem · elapsed · left`) is shown every N
  steps. On a terminal it is refreshed in place; otherwise (sbatch, a log
  file) it is an ordinary log line, appended every N steps. Use it for large
  datasets whose epochs take long (0, the default: the epoch rows only).
  `left` is the time left for the training steps of the whole run at the
  speed so far (the evaluations are not included).
- Validation data are required: `valid_xyz` / `valid_arrays`, or
  `valid_ratio` (a share of the training frames, not both). The log says
  which split was made; [Splitting for other models](#splitting-for-other-models)
  writes the same split to files.

## Recommended recipes

The training recipe itself is fixed: MAE with the per-atom force-error norm,
hybrid Muon, a linear warmup and then a cosine, gradients clipped at norm 10
([model equations](../theory.md#loss)). What changes
between datasets are the learning rate, the loss weights, the batch and the
number of epochs.

### Small and medium datasets (10³–10⁵ frames, a few elements)

Use a [preset](input-parameters.md#presets) without the composition
experts, a lower learning rate and smaller batches than for very large
datasets, and two stages:

```toml
[model]
preset = "M"
type_names = ["Cr", "Co", "Ni"]
cutoff_radial = 6.0
cutoff_angular = 5.0
mole_experts = false

[train]
train_xyz = "train.xyz"
test_xyz = "test.xyz"
valid_ratio = 0.1
batch_size = 64
lr = 1e-3
lr_min = 1e-6
stage2_start = 0.67
compile = true
```

- The other keys keep their defaults: 100 epochs, the loss weights
  20 / 20 / 5, `weight_decay` 10⁻³ and an evaluation every epoch.
- `stage2_start = 0.67` weighs the energy 10 times more
  (`stage2_energy_factor`) in the last third of the steps, for a lower
  energy error.
- Check the batch size and the number of epochs on the validation set, with
  the learning curves (`mirap plot run/loss.out`). Smaller batches and more
  epochs lower the training error. On a small dataset the validation and
  test errors stop following once the model fits the training frames
  rather than the potential energy surface (overfitting).
- Keep the experts off (`mole_experts = false`) on datasets with a few
  elements: they add parameters that such data cannot constrain.
- MAE losses look worse on RMSE metrics, because outlier frames count less.

### Very large datasets (for example OMat24)

- MAE with the force norm (20 / 20 / 5, one stage);
- hybrid Muon, cosine schedule from $4 \cdot 10^{-3}$ to $2 \cdot 10^{-6}$
  after a warmup of 0.05 epoch;
- 30,000 atoms per batch, 12 epochs;
- validation on 50,000 frames every epoch, `compile` and TF32;
- the energy references: least squares after each epoch, an L1 refit on every
  training frame at the end (automatic).

[Several GPUs](#multi-gpu-training) shorten the run. The configurations are
`examples/omat24/input-{s,m,l,xl,x}.toml` ([OMat24 example](../models/omat24.md));
the model is `preset = "S"`, `"M"`, `"L"`, `"XL"` or `"X"` with the 89
elements.

```toml
[train]
train_arrays = "arrays/train"
valid_arrays = "arrays/val"
valid_max_frames = 50000
epochs = 12
batch_atoms = 30000
warmup_epochs = 0.05
lr = 4e-3
lr_min = 2e-6
weight_decay = 1e-3
lambda_e = 20.0
lambda_f = 20.0
lambda_v = 5.0
device = "cuda"
compile = true
```

## Fine-tuning

`init_from` starts a run from a trained model instead of from scratch; the keys are in
[Input parameters](input-parameters.md#fine-tuning). A worked example is the tutorial
[Fine-tune a pretrained model](../tutorials/fine-tuning.md).

## Splitting for other models

`valid_ratio` splits the training frames by `seed`. To train and validate
another model on exactly the same frames, write the split out:

```bash
mirap split train.xyz --valid-ratio 0.1 --seed 0 --out split
mirap split arrays/train --valid-ratio 0.01 --seed 0 --out split
```

(`--valid-strategy stratified|random`, default `stratified`, for XYZ
files; `--energy-key` as in the input.) It makes the split of the trainer
with the same settings. For an XYZ file it writes `train.xyz` and
`valid.xyz` (the frames copied unchanged); for an array directory
`train_frames.npy` and `valid_frames.npy` (frame indices); and `split.json`
(source, ratio, seed, strategy, frame counts). The Array datasets are
split at random by the seed (numpy). From Python:
`mirap.split.export_validation(train, out_dir, valid_ratio, seed, valid_strategy)`.

## Output files

`mirap_final.pt`, `loss.out`, `input_full.toml` and
`mirap_checkpoint.pt` (the
whole training state; see `checkpoint_every`) are written to `out_dir`; XYZ
input is converted to `out_dir/arrays`. Their contents are in [Outputs](outputs.md).

## Multi-GPU training

```bash
torchrun --standalone --nproc_per_node=8 -m mirap.train input.toml
```

The input file is the same as for one GPU. `torchrun` starts one process
(a rank) per GPU and takes the module (`-m mirap.train`) in place of the
`mirap train` command; without it, `mirap train` trains on one device
exactly as before.

- **The same steps as on one GPU.** With the default `ddp_batch: "global"`,
  `batch_atoms` (or `batch_size`) remains the size of one optimiser step.
  Every batch is split across the GPUs by atom count. The label counts of
  the whole batch normalise each rank's loss, and the gradients are summed,
  so a step is the one-GPU step with the same batches, up to round-off.
  The learning rate and the schedule carry over unchanged.
- **Any batch on any GPU: gradient accumulation.** By default
  (`accumulate = "auto"`) a step that runs out of GPU memory is redone with
  each GPU's share cut into twice as many micro-batches of nearly equal
  atoms, and so on until it fits; a step whose peak passes 92 % of the GPU's
  memory doubles the count from the next step on. The micro-batches run one
  after the other, and their gradients are summed before the single
  optimiser step, with the loss normalised over the whole batch: the step is
  the same (up to round-off), and an epoch takes the same work, so a GPU
  runs at about its usual atoms per second. Only `batch_atoms` sets the
  optimisation. The log says when the count changed; it is kept in the
  checkpoint for `resume`. `accumulate = A` fixes it (for example 2 on half the GPUs that
  a recipe was written for).
- **Larger batches.** When the share of each GPU becomes too small to keep
  it busy, `ddp_batch: "per_rank"` gives every GPU a full `batch_atoms`
  budget. A step then covers K batches, and an epoch has K times fewer
  steps. This is a different optimisation (a K times larger batch) and may
  need another learning rate.
- **Identical replicas.** Rank 0 broadcasts the initial model. All ranks
  then apply the same summed gradient with the same deterministic
  optimiser, Muon's Newton–Schulz iteration included, so the replicas stay
  bitwise identical. The trainer checks this at every evaluation, over the
  weights and the optimiser state, and re-synchronises
  from rank 0 if they ever differ. The log reports the result.
- **Rank 0** writes the log, `loss.out` and the model files.
  The validation, the training-error sample, the energy-reference refit and
  the test evaluation are shared among the ranks and their sums
  all-reduced, so every rank ends each epoch with the same model.
- **One copy of the arrays per node.** The first rank of each node copies
  `train_arrays` (or each of `train_sets`) to `arrays_shm` (default
  `/dev/shm`), and all ranks of the
  node memory-map that copy. Once every rank has opened it, the files are
  unlinked: the memory lives as long as the processes, and nothing is left
  behind, even by a killed job. The OMat24 arrays are then held
  once per node instead of once per GPU. Slurm counts the copy against the job's memory: request the
  arrays plus ~4 GB per GPU (`--mem`). If the copy does not fit, the ranks
  fall back to private RAM copies when those fit, and otherwise to a memory
  map of the original files; the log says which.
- **XYZ data** is read and preprocessed by every rank. Convert large XYZ
  sets to arrays.

**Slurm, one node** (8 GPUs):

```bash
#!/bin/bash
#SBATCH --gpus=8
#SBATCH --cpus-per-task=64
#SBATCH --mem=200G
#SBATCH --time=12:00:00
export TORCHINDUCTOR_CACHE_DIR=/tmp/ic_${SLURM_JOB_ID}
torchrun --standalone --nproc_per_node=8 -m mirap.train input.toml
```

The run writes its screen output to `<out_dir>/train.log` as well, so the
job's own output file may be deleted.

**Several nodes:** one `torchrun` per node, with a common rendezvous:

```bash
#SBATCH --nodes=2 --ntasks-per-node=1 --gpus-per-node=8
head=$(scontrol show hostnames $SLURM_JOB_NODELIST | head -1)
srun torchrun --nnodes=$SLURM_NNODES --nproc_per_node=8 --rdzv_id=$SLURM_JOB_ID \
     --rdzv_backend=c10d --rdzv_endpoint=$head:29500 -m mirap.train input.toml
```

**Choosing `ddp_batch`.** The communication costs little. What limits
`"global"` mode is the share of each GPU: a step has a fixed cost of a few
milliseconds (kernel launches), so small per-GPU batches run a GPU below its
full rate. Keep at least about 10,000 atoms per GPU, or use `"per_rank"`.

## Speed and hardware

- **Devices.** CUDA and ROCm GPUs, CPUs and Apple MPS all work; see
  [Multi-GPU training](#multi-gpu-training) for several GPUs.
  Use `"compile": true` on GPUs; it needs a C compiler. Without one the run
  stays uncompiled and `train.log` says why (see
  [Installation](../installation.md)).
- **GPU memory.** The trainer sets PyTorch's CUDA allocator to expandable
  segments, unless `PYTORCH_ALLOC_CONF` (or the older `PYTORCH_CUDA_ALLOC_CONF`) is set. The batches change size
  from step to step, and with fixed segments the allocator's cache fragments
  until the GPU is full. PyTorch then warns "memory allocation failed with
  OOM" and frees its cache and retries; the run is not affected.
- **MIRAP-X on a GPU** trains through the fused edge operations (`fused`,
  default true; Triton kernels, `mirap/xfused.py`): the same gradients as the
  plain path, faster and in less memory. The first step compiles the kernels
  (a few minutes).
- **`max_hours`** stops training cleanly before a job's wall-time limit, and
  still writes `mirap_final.pt` and the final errors after its last epoch
  (`resume` continues from `mirap_checkpoint.pt`).
- **`checkpoint_every`** (epochs, default 1; 0: never) writes
  `<out_dir>/mirap_checkpoint.pt`, the whole training state: the weights,
  the optimiser state, the step (so the learning-rate position), the data
  order, the random generators and the latest errors. It is also written
  after the last epoch and when `max_hours` stops the run, and it is kept
  after the run. It is a crash-safety copy; the trained model is
  `mirap_final.pt`.
- **`resume: true`** continues a run across jobs from this checkpoint. A run
  that finds it in `out_dir` continues after the saved epoch. Chain jobs that use the same input
  and the same `max_hours` (for example with `sbatch --dependency=afterany`).
  The result is bitwise the uninterrupted run, on one process or several.
  `init_from` is different: it starts a new schedule from a checkpoint's
  weights ([Fine-tuning](#fine-tuning)).
