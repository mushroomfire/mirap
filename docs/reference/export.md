# Export

A trained checkpoint is exported to a plain-text **model file** for the LAMMPS
pair style. Training writes it at its end, `mirap.txt` next to `mirap_final.pt`
(MIRAP-X: `mirap_mliap.pt` for ML-IAP, [MIRAP-X in LAMMPS](../md/mirap-x.md#ml-iap));
the export command writes it from any checkpoint, also with fewer elements or
a fixed composition:

```bash
mirap export run/mirap_final.pt mirap.txt
mirap export run/mirap_final.pt mirap_CrCoNi.txt --elements Cr Co Ni             # a subset
```

Options of `mirap export CHECKPOINT MODEL.txt`:

| option | meaning |
|---|---|
| `--elements El1 El2 …` | keep only these elements ([below](#many-element-models)) |
| `--composition El1 El2 …` or `El1:x1 El2:x2 …` | merge the composition experts for a fixed composition ([below](#models-with-composition-experts)); plain names mean equal parts; ignored, with a note, for a model without experts |

A name ending in `.xz`, `.gz` or `.bz2` (`mirap.txt.xz`) writes the file
compressed, as the released models are. The pair style and
`mirap.export.read_mirap` read such files as they are
([Molecular dynamics](../md/index.md)).

The model file of MIRAP-X (`mirap 6`) is for
[MDAPY's calculator `MIRAP`](../md/mdapy.md#mirap-x): `pair_style mirap/kk` does not
read it. In LAMMPS X runs through [ML-IAP](../md/mirap-x.md#ml-iap) or
[`.pt2`](#the-pytorch-model-in-c-pt2). For the other models the command prints a
note when the model lies outside the envelope of `pair_style mirap/kk` (generic
kernels).

The same from Python:

```python
import torch
from mirap.train import load_model
from mirap.export import export_mirap

model = load_model("run/mirap_final.pt", dtype=torch.float64)
export_mirap(model, "mirap.txt")                       # or elements=["Cr", "Co", "Ni"]
```

## What the export folds

The model file carries the model as the MD kernel evaluates it, not as it
was trained:

- **Radial functions.** Film radial functions are linear in the Chebyshev
  basis, so each element pair's radial function is written as plain
  coefficients:
  $C^{ab}_{kc} = (1 + \gamma^{ab}_c) W_{kc} + \sum_\mu U^{ab}_{c\mu} V_{k\mu} + \delta_{k0}\,\beta^{ab}_c$
  (the constant basis function $f_0 = 1$ carries the $\beta\chi$ term).
  The kernel never sees the film parameters.
- **Shared fitting net.** The element embedding enters only the first layer:
  $[\tilde{\mathbf q}, \mathbf e_t] W_1 + \mathbf b_1 = \tilde{\mathbf q}\, W_{1q} + (\mathbf e_t W_{1e} + \mathbf b_1)$.
  It becomes one first-layer bias vector per element.
- **Readout.** The invariants are written as an ordered list of feature
  blocks with their index tables (the nonzero Gaunt entries). The kernel
  therefore never computes coupling coefficients, and the feature order is
  exactly the training order.
- **Standardisation** ($\mu$, $1/\sigma$) and **ZBL** (per-pair tables of
  $Z_aZ_b$, screening length, switching radii and screening coefficients)
  are written as they are.

The format is documented in [Model file format](model-file.md).

## Many-element models

A universal model (many elements, as every released tier) is exported whole.
The per-pair tables of the 89² element pairs make up most of the file.

At `pair_coeff` the LAMMPS pair style keeps only the elements that the atom
types map to. It slices the pair tables and the per-element parameters; the
descriptor and the readout are the same for every element. A CrCoNi
simulation therefore runs a universal model as a three-element model:

```text
mirap/kk: 3 of the model's 89 elements in use: Cr Co Ni
```

`--elements Cr Co Ni` writes the same subset to a small file. Results
are identical. `mirap.export.select_elements(read_mirap(path), names)`
applies the same selection to a parsed file in Python.

## Models with composition experts

A model trained with `mole_experts` (a mixture of fitting-net experts
weighted by the frame's composition) is exported like any other. The file
keeps the experts and their gate, and the pair style merges them into one
plain net for the composition of the simulated atoms
([Molecular dynamics § Composition experts](../md/lammps.md#composition-experts)):

```bash
mirap export run/mirap_final.pt mirap.txt
```

The merge is exact: the gate reads the composition of the whole structure,
and each expert layer is linear in its weights, so the merged net computes
the expert model for that composition. It costs nothing per step.

`--composition` merges the experts for a fixed composition at export
instead (the file is that of an ordinary model):

```bash
mirap export run/mirap_final.pt mirap_CrCoNi.txt --composition Cr Co Ni             # equal parts
mirap export run/mirap_final.pt mirap_Cr2Ni.txt --composition Cr:2 Ni:1 --elements Cr Ni
```

In Python, `mirap.mole.merge(model, composition)` returns the merged model
(`composition`: element names, `{"Cr": 2, "Ni": 1}` or a fraction vector).
It reproduces the expert model exactly for structures of that composition.

## Message-passing models

Models with message layers (the XL tier, model key `mp`; one or more layers)
export the same way, in the same `mirap 4` file: after the layer-1 blocks it
holds every message layer's radial table (one table shared by the element pairs),
feature net, readout program and feature scaling, and the fitting
net's first layer reads the concatenation $[\hat{\mathbf q}, \hat{\mathbf m}^{(1)}, \dots]$
([Model file format](model-file.md)). Element selection and
the composition experts apply to them as to local models.

The LAMMPS pair style runs the layers with one cutoff of ghost atoms: each
layer's features $\mathbf h$ of the ghosts come from their owners by a
forward communication, and the gradients $\partial E/\partial \mathbf h$
of the ghosts go back to the owners by a reverse communication before the
backward pass of the layer below. `kokkos/tools/gen_atom.py` also generates the
readout of the message layers (one per distinct layer program).

## Parameters for fine-tuning in MDAPY

The model file is for molecular dynamics: the export folds parameters into tables, from
which a training cannot go on. `--training` writes the parameters themselves, as a NumPy
archive that needs no PyTorch to read:

```bash
mirap export mirap-m-omat.pt --training mirap-m-omat.npz
```

It is the start of a fine-tuning by the trainer of
[MDAPY](https://github.com/mushroomfire/mdapy) (`mdapy.mlip.train_mirap`), from MDAPY
[2.4.0rc1](../md/mdapy.md#new-from-240rc1-on) on. The archive holds the trained parameters, the energy
references and the descriptor scaling under their names in the checkpoint and in its
precision, and `header`, a JSON text with the format and its version, the version of mirap
and the `[model]` table. All elements and the composition experts are kept.

A model with a [ZBL takeover](../guide/input-parameters.md) keeps its windows; the released
models of the sizes S to XL trained on MPtrj and on SPICE have one.

Models with MIRAP-X layers, magnetic moments, charge or several message layers are refused:
[fine-tune](../tutorials/fine-tuning.md) these with `mirap train`.

## MIRAP-X

`mirap export` writes a model with MIRAP-X layers as a `mirap 6` file, with the
same options: `--elements`, `--composition` and compressed names. The element
embedding of the layers becomes biases per element; composition experts, ZBL and
its takeover are as in the other files.

## Checking an exported file

`mirap.export.read_mirap(path)` parses a model file, and
`mirap.export.energy_from_file(m, …)` evaluates it in float64 PyTorch,
exactly the way the kernel computes. This is the reference the kernel is
tested against:

- `tests/test_export.py` checks that the file reproduces the model's
  energies and forces, `tests/test_export_mp.py` and `tests/test_export_x.py`
  the same for message-passing models and MIRAP-X;
- `kokkos/check/check_lammps.py` checks LAMMPS against the file
  ([Installation § Check the build](../installation.md#3-check-the-build)).

## Limits

The file itself has no size limit, and the LAMMPS kernel none on the
number of elements in use; it limits a few buffer sizes. Details are in
[The mirap/kk kernel § Limits](kernel.md#limits).

## The PyTorch model in C++ (`.pt2`)

MIRAP-X has no `mirap/kk` kernel. It, and any other MIRAP model, can be
exported as an AOTInductor package: the PyTorch model with its
force backward, compiled ahead of time for one device and precision, run
by libtorch without Python (`pair_style mirap/torch`,
[MIRAP-X in LAMMPS § mirap/torch](../md/mirap-x.md#miraptorch)).

```bash
mirap export_pt2 run/mirap_final.pt model.pt2 --composition Cr Co Ni --device cuda --dtype float32
```

| option | default | meaning |
|---|---|---|
| `--device cuda\|cpu` | `cuda` | device type of the package |
| `--dtype float32\|float64` | `float32` | precision of the package |
| `--composition El …` | none | merge composition experts for this composition |
| `--no-fused` | fused | on a GPU, compile the training path instead of the fused edge operations |
| `--recompute` | off | recompute messages in the backward pass instead of storing them |

- A model with composition experts is merged for `--composition`.
- The package holds the elements, the cutoffs and the input layout in its
  metadata; it runs on the device type it was compiled for and with the
  libtorch of the PyTorch that exported it.
- `tests/test_export_pt2.py` checks a CPU package against the model on a
  domain with ghost atoms.
