# Outputs

What `mirap.train`, `mirap.export` and `mirap.predict` write, and what the
trainer prints.

**Units.** Wherever MIRAP reports errors: energy in meV/atom, forces in
meV/Å, stress in GPa. The stress is $\boldsymbol\sigma = -\mathsf W / V$,
positive under tension (1 meV/Å³ = 0.16021766 GPa). The virial $\mathsf W$
is in eV (positive under compression).

## Screen output of the trainer

A sample is in [Training](training.md#what-the-log-shows). The
line types, in order:

| line | content |
|---|---|
| first lines | mirap version and git commit of the source (`+`: local changes), torch version, device, precision, seed, number of processes; then `author: …, email: …` |
| `output` | the output directory |
| `data` | the conversion of XYZ files into arrays (`written` or `reused`), the split into training and validation frames (stratified or random, with the seed), every training set with its weight, then the number of training, validation and test frames (and the atoms of the training set), and `arrays loaded in …` |
| `model` | elements, cutoffs, widths, fitting network; then message layers, MoLE experts, ZBL, descriptor length $D$, parameter counts (Muon / AdamW) and frozen tensors |
| `train` | epochs, steps per epoch, batch size, learning rate and warmup, loss weights; then which energy references are used |
| `ddp` | multi-GPU runs: ranks, steps per epoch, atoms per step |
| `init`, `start` | fine-tuning: the checkpoint, the refit element references (largest changes, eV) and the validation error of the loaded model |
| `resume` | a continued run: the checkpoint, its epoch and step |
| epoch table | a units line and the column names of `loss.out`, then one row per evaluated epoch (below) |
| progress line | with `log_every` N: `epoch e/E · step s/S (x %) · loss · atoms/s · mem · elapsed · left`, every N training steps. Refreshed in place on a terminal; otherwise an ordinary log line (indented two spaces), appended every N steps. `left` is the remaining time of the training steps of the whole run at the speed so far; evaluations are not included |
| `stop` | the `max_hours` limit was reached |
| `done` | epochs run and wall time; multi-GPU runs add a line on the agreement of the replicas |
| `final` | the last epoch, the refit of the energy references (frames, largest change of a reference), then the MAE of the final model on the validation and test sets |
| `files` | the files written |

**Epoch table.** Per evaluated epoch: the learning rate, the mean training
loss of the epoch and the MAE of E, F and S for the training sample and the
validation set, under the column names of `loss.out`. A `–` marks a set that
was not evaluated. There is no RMSE column and no best-epoch mark.

- The training error is measured at every evaluated epoch on a fixed random
  sample of the training frames: `valid_max_frames` frames (50,000 when 0);
  a smaller training set is evaluated whole. XYZ data are converted to
  arrays first and treated the same way.
- The loss in the table is the training loss of
  [the model equations](../theory.md#loss), averaged over
  the epoch.

## Files in `out_dir`

| file | written | content |
|---|---|---|
| `input_full.toml` | at the start | every input key at the value the run used (the preset and the defaults filled in; unset keys as `# key = (unset)` comment lines), with the code version, commit and date in its header: it records exactly what the run used, whatever later code versions change |
| `mirap_final.pt` | at the end | the trained model, with the refit energy references: its configuration, its weights and, in `meta`, the provenance (mirap version and commit, PyTorch version, date) and the epochs done; no errors (they depend on the data and the evaluation: `train.log`, `loss.out`, `predict/`) |
| `train.log` | from the start, line by line | every line of the screen output (the progress line of a terminal aside); a resumed run appends to it after a blank line; a traceback that stops the run is appended too |
| `mirap.txt` | at the end | the trained model for LAMMPS `pair_style mirap/kk`: every element, the composition experts kept (`mirap export` writes the same file). A model with magnetic moments: for [MDAPY](../md/mdapy.md#models-with-magnetic-moments) only |
| `mirap_mliap.pt` | at the end, MIRAP-X | instead of `mirap.txt`: the model for LAMMPS `pair_style mliap unified` (float32; its layers are compiled at the first step in LAMMPS, uncompiled if that fails; `mirap lammps_mliap` writes it with other options) |
| `loss.out` | every evaluated epoch | text table of the MAE |
| `result.json` | last | how the run ended, for scripts ([below](#resultjson)) |
| `mirap_checkpoint.pt` | every `checkpoint_every` epochs (default 1; 0: never), after the last epoch and when `max_hours` stops the run | the whole training state, kept after the run; `resume` continues from it |
| `arrays/{train,valid,test}/` | XYZ input, once | the converted array datasets |

At the end of the run the energy references of the last epoch's model are
refit by L1 on every training frame and the result is saved
as `mirap_final.pt`. There is no best checkpoint. The `final` screen lines
(and `train.log`) give its MAE; `predict = true` writes its predictions with
their MAE and RMSE. A run stopped by `max_hours` writes
`mirap_final.pt` after its last epoch too, and `mirap train` returns 0 as for a finished
run; `resume` continues from `mirap_checkpoint.pt`. `finished` of `result.json` tells
the two apart.

### `result.json`

Written after every other file, whole; removed when a run starts in the directory. While
it is missing the run goes on or was killed.

```python
import json

result = json.load(open("run/result.json"))
result["finished"], result["errors"]["valid"]["F_rmse"]   # meV/Å
```

| key | content |
|---|---|
| `finished` | all epochs of the input are done |
| `epoch`, `epochs` | the epochs done and those of the input |
| `stopped` | null, or `"max_hours"` |
| `files` | the files written, relative to `out_dir` |
| `lammps_error` | null, or why `mirap.txt` (MIRAP-X: `mirap_mliap.pt`) was not written |
| `frames`, `atoms` | their numbers in the `train`, `valid` and `test` sets that exist |
| `errors` | per set `E_mae`, `F_mae`, `S_mae`, `E_rmse`, `F_rmse`, `S_rmse` of the final model, with magnetic moments also `M_mae`, `M_rmse`; `train` on the training sample; null where no frame has the label |
| `units` | those of `E`, `F`, `S` and `M` |
| `energy_references` | per element (eV) |
| `seed`, `mirap`, `commit`, `torch`, `date` | the seed and the provenance |

### `loss.out`

Two comment lines, then one row per evaluated epoch:

```text
# mirap loss.out 3 · MAE: E meV/atom, F meV/Å, S GPa
# epoch lr loss train_E train_F train_S valid_E valid_F valid_S time_s
1 3.4000e-03 2.502138e+02 nan nan nan 283.15 5093.3 22.457 0.57
```

| column | meaning |
|---|---|
| `epoch`, `lr` | epoch number; learning rate at the end of the epoch |
| `loss` | mean training loss of the epoch |
| `train_E`, `train_F`, `train_S` | MAE on the training sample (meV/atom, meV/Å, GPa); `nan` when not evaluated |
| `valid_E`, `valid_F`, `valid_S` | the same on the validation set; `nan` without one |
| `train_M`, `valid_M` | models with `spin` only: MAE of the magnetic forces (meV/μB) |
| `time_s` | wall time of the epoch, including the evaluation (s) |

A resumed run truncates the file to the epoch of the state before it
continues. `mirap plot run/loss.out` draws the learning curves (`loss.png`): the
loss and the training and validation MAEs over the epochs.

### Checkpoints

`mirap_final.pt`, `mirap_checkpoint.pt` and the released model files are `torch.save` files holding a dictionary:

| key | content |
|---|---|
| `config` | the model configuration as a plain dictionary, resolved: every default is filled in (the readout lists, every message-layer key). It does not depend on the code's class names. |
| `state_dict` | the weights, including the descriptor scaling and the energy references |
| `meta` | provenance (below) |

`meta` holds `mirap` (version), `commit` (git commit of the source, `+` for
local changes, or null), `torch` and `date`. `mirap_final.pt` adds:

| key | content |
|---|---|
| `epoch` | the epochs done |
| `epochs` | the epochs of the input; a run stopped by `max_hours` has done fewer |

Released model files add `meta.info`, a model card (a dictionary that
describes the model: its name, architecture, data and training). The
trainer's own files do not have it.

### `mirap_checkpoint.pt`

The training state, which `resume` continues from. It has the model keys above, plus what a continued run needs: `optimizer` (the
optimiser state), `epoch`, `step`, `divergence`,
`rng` and `torch_rng` (the data-order and torch random states), and the
`train` and `valid` errors of the latest evaluation. It is written whole and
renamed, so a job killed while writing leaves the previous state.

### `arrays/`

For XYZ input the trainer converts the files once into array datasets,
`train/`, `valid/` and `test/` (the sets that exist). A directory is reused
while its source file (path, size, modification time), the elements, the
energy key and the split are unchanged; its `meta.json` has an `"xyz"` entry
with this provenance. The layout is that of
[array datasets](training-data.md#array-datasets); the
optional `weight.npy` and `labels.npy` appear when a frame has a `weight=`
other than 1 or lacks a label.

## Export

`mirap export` writes the text [model file](../reference/model-file.md) and
prints one line: the file, the elements, the descriptor length $D$ and, for
a MoLE model, the composition and the expert weights $\alpha$ of the merge.

## Prediction

`mirap predict MODEL DATA --out DIR --name NAME` writes
`DIR/NAME.npz`; training with `predict = true` writes
`<out_dir>/predict/{train,valid,test}.npz`. One compressed NumPy archive per set:

| key | shape | content |
|---|---|---|
| `energy` | (frames, 2) | energy per atom (eV/atom): reference, predicted |
| `force` | (atoms, 6) | forces (eV/Å): reference `x y z`, predicted `x y z` |
| `mforce` | (atoms, 6) | models with `spin` only: magnetic forces (eV/μB), in the same order |
| `stress` | (frames, 12) | stress −W/V (GPa, positive under tension): reference `xx yy zz yz xz xy`, predicted `xx yy zz yz xz xy` |
| `natoms` | (frames,) | atoms per frame |
| `meta` | () | JSON string: `units`, `columns`, `stress_components`, `errors`, the model, the data or set |

Float32 values, frames in the order of the set; a label that a frame lacks is
NaN. `errors` holds `energy`, `force` and `stress`, each with `mae`, `rmse`,
`n` (frames or atoms with the label) and `unit`; they equal the errors of
`mirap.train.evaluate` on the same frames (the stress over its 6
independent components). The screen shows the MAE of E, F
and S.

`mirap plot FILE.npz [FILE.npz ...]` draws `parity.png` from these files.
