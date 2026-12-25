# MIRAP in MDAPY

[MDAPY](https://github.com/mushroomfire/mdapy) runs every MIRAP model in Python, on CPUs
and on NVIDIA GPUs, without LAMMPS, in its molecular dynamics, minimisation and property
workflows: equations of state, elastic constants, phonons, defect energies,
thermal conductivity and more. It has two calculators for them:

| | `MIRAP` | [`Torch`](#every-model-through-pytorch) |
|---|---|---|
| models | S, M, L, XL and the models you train with these or other local and message-passing architectures; [X](#mirap-x) on a GPU | all, X included |
| reads | the model file of `mirap/kk` (`mirap.txt`, plain or compressed) | a package that `mirap export_pt2` compiles |
| kernels | MDAPY's own, without PyTorch; the whole step on the GPU | the PyTorch model, compiled; the steps of the dynamics on the CPU |
| MDAPY | 2.3.1 or newer | 2.4.0a2 or newer |

Take `MIRAP` for every model it runs: it is faster. `Torch` is for X on a CPU, or with
an MDAPY that does not read its model file yet.

## Install

```bash
pip install "mdapy>=2.3.1"           # CPUs
pip install "mdapy[cuda12]>=2.3.1"   # NVIDIA GPUs (CUDA 12)
```

[X](#every-model-through-pytorch) and [models with magnetic
moments](#models-with-magnetic-moments) need MDAPY 2.4.0a2 or newer, a pre-release that
pip installs only when it is named:

```bash
pip install "mdapy==2.4.0a2"           # CPUs
pip install "mdapy[cuda12]==2.4.0a2"   # NVIDIA GPUs (CUDA 12)
```

MDAPY does not need mirap: it reads the model file or the package only. `Torch` needs
PyTorch.

### New from 2.4.0rc1 on

MDAPY 2.4.0rc1, the next pre-release (`pip install --pre "mdapy[cuda12]"` once it is out), adds for MIRAP
models:

- **Training without PyTorch.** `mdapy.mlip.train_mirap` trains the sizes S, M, L and XL on one NVIDIA
  GPU with the recipe of `mirap train`, reads its input files, and writes the same `mirap.txt`
  ([training](https://mushroomfire.github.io/mdapy/mlip/training/)).
- **Fine-tuning.** `train_mirap(..., start="mirap-m-omat.npz")` starts from a pretrained model that
  [`mirap export --training`](../reference/export.md#parameters-for-fine-tuning-in-mdapy) has converted,
  or from an earlier training of its own.
- **Active learning.** `mdapy.mlip.ActiveLearning` runs the rounds of labels, training and dynamics, in
  one process or as Slurm jobs ([active learning](https://mushroomfire.github.io/mdapy/mlip/active-learning/)).
- **[MIRAP-X](#mirap-x) on the GPU** from its model file, without PyTorch and with far less memory than
  `Torch`.
- **Less memory and time on several GPUs.** S, M, L and XL need only the ghosts within one cutoff.
- **A fix for several GPUs.** Since MDAPY 2.3.0, dynamics on several GPUs in a slanted box, such as a
  hexagonal cell, could give wrong forces with atoms exactly on a face of the box, above all where atoms
  are held there. Its release notes tell which runs to repeat.

Take mirap for the training of X and of models with several message layers, magnetic moments or charge,
for training on several GPUs, and for the extrapolation grades.

## The model

A pretrained model comes from the releases of
[MIRAP_models](https://github.com/mushroomfire/MIRAP_models) as a compressed model
file, which MDAPY reads as it is:

```bash
wget https://github.com/mushroomfire/MIRAP_models/releases/download/v1.0/mirap-m-omat.txt.xz
```

A model you train is `run/mirap.txt` (training writes it at the end), or
`mirap export model.pt mirap.txt` for any checkpoint.

```python
from mdapy.calculators import MIRAP

potential = MIRAP("mirap-m-omat.txt.xz", device="cuda")   # device="cpu": on the CPU
```

| parameter | default | meaning |
|---|---|---|
| `path` | | the model file, plain or compressed (`.xz`, `.gz`, `.bz2`) |
| `device` | `"cpu"` | `"cpu"`, or `"cuda"` for an NVIDIA GPU |
| `precision` | `"mixed"` on GPUs | `"mixed"` or `"double"` on GPUs; the CPU computes in double precision |

As in `pair_style mirap/kk`, each system takes the part of the model for its own
elements, and the
[composition experts](lammps.md#composition-experts) are merged for its
composition. The calculator builds that model for the first system it is given
and again only when the elements or the composition change.

## Energies, forces and stress

```python
from mdapy.build import build_crystal

aluminium = build_crystal("fcc", 4.04, elements="Al", repeat=(4, 4, 4))
result = potential.compute(aluminium, ("energy", "forces", "virial"))
result.energy   # eV
result.forces   # (N, 3) eV/Å
result.stress   # (3, 3) GPa
```

`"atomic_energies"` and `"atomic_virials"` give the per-atom quantities; the
per-atom virials are the centroid form for models with at most one message layer.

## Relaxation and elastic constants

```python
from mdapy.properties.elastic import elastic_constants
from mdapy.simulation import minimize

cell = build_crystal("fcc", 4.04, elements="Al")
relaxed = minimize(cell, potential, cell="full", max_stress=1e-4).system
elastic = elastic_constants(relaxed, potential)
elastic.constants        # (6, 6) GPa
elastic.bulk_modulus()   # GPa
```

## Phonons

```python
from mdapy.properties.phonons import phonons, primitive_cell

result = phonons(primitive_cell(relaxed), potential)
bands = result.band_structure("fcc")   # Γ–X–U|K–Γ–L–W–X
dos = result.dos(20)                   # states per THz per atom
```

## Molecular dynamics

An NPT run of an equimolar CrCoNi solid solution, 32,000 atoms, on the GPU:

```python
from mdapy.build import build_crystal, random_alloy
from mdapy.simulation import MolecularDynamics

sites = build_crystal("fcc", 3.54, repeat=(20, 20, 20))
alloy = random_alloy(sites, {"Cr": 1, "Co": 1, "Ni": 1}, seed=1)

with MolecularDynamics(alloy, potential, timestep=0.001) as md:
    md.velocities(600, seed=1)
    md.run(20000, ensemble="npt", temperature=300, pressure=0.0, thermo=1000)
    md.thermo   # step, time, temperature, energies, volume, ...
```

On the GPU the whole run stays on the device, for systems of millions of atoms.
Started by `mpirun` or `srun`, the same script splits the box among the processes,
on the CPU or with a GPU each, and gives the run of one process:

```bash
pip install mpi4py
mpirun -np 4 python md.py                               # 4 GPUs of one node
srun -n 8 --gpus-per-task=1 --mpi=pmix python md.py    # 8 GPUs under Slurm
```

Each process computes its atoms and the ghosts around them, within twice the cutoff
and the cutoffs of the message layers (12 Å for S, M and L; 24 Å for XL; from 2.4.0rc1 on, 6 Å on GPUs), and mixes
the experts for the composition of all the atoms. See
[MDAPY on many processes](https://mushroomfire.github.io/mdapy/simulation/processes/).

## Descriptors

```python
descriptors = potential.descriptors(alloy)   # (N, D)
```

The input of the fitting net for each atom, as `mirap descriptor --level fit`
([Descriptors](../tutorials/active-learning.md#descriptors)). MDAPY's analyses of descriptors take
them, e.g. to choose frames for training.

## MIRAP-X

A model with MIRAP-X layers has a model file too, which `mirap export` writes from its
checkpoint:

```bash
mirap export mirap-x-omat.pt mirap-x-omat.txt.xz
```

```python
potential = MIRAP("mirap-x-omat.txt.xz", device="cuda")
```

It needs an NVIDIA GPU and MDAPY [2.4.0rc1](#new-from-240rc1-on) or newer, whose kernels are made for the
size of the preset `"X"`: 64 channels, `l_max` 4 and 4 heads, with any number of layers.
Composition experts are merged for the system, as for the other models. `descriptors`
and the per-atom virials of the heat flux are not available. Everything else, and every
other size, runs through `Torch`:

## Every model through PyTorch

`mirap export_pt2 --mdapy` compiles a model of any kind, X included, into a package for
MDAPY's calculator `Torch`:

```bash
mirap export_pt2 mirap-x-omat.pt x.pt2 --mdapy --composition Cr Co Ni --device cuda --dtype float32
```

```python
from mdapy.calculators import Torch

potential = Torch("x.pt2")   # in place of MIRAP(...) on this page
```

| option | default | meaning |
|---|---|---|
| `--composition` | | the elements of the system, one symbol for each atom of a formula unit (`Ni Ni Al`): a model with composition experts is merged for it. Other models do without |
| `--device` | `cuda` | `cuda` or `cpu`: where the package runs |
| `--dtype` | `float32` | `float32` or `float64` |

Compiling takes a few minutes and needs a C++ compiler; for a GPU also the CUDA toolkit,
found through `CUDA_HOME` (on a cluster e.g. `module load gcc cuda`). Running the package
needs neither. A package is tied to the kind of machine that compiled
it: make it on the GPU and the type of processor that will run it. `descriptors` and the
per-atom virials of the heat flux are those of `MIRAP` only.

## Models with magnetic moments

A model with [`spin`](../guide/input-parameters.md#magnetic-moments-spin) runs like any
other: training writes its `mirap.txt`, `mirap export` that of a checkpoint. The moments
are the column `magmoms` of the system:

```python
import numpy as np
from mdapy.build import build_crystal
from mdapy.calculators import MIRAP

potential = MIRAP("run/mirap.txt", device="cuda")
iron = build_crystal("bcc", 2.84, elements="Fe", repeat=8)
iron = iron.with_columns(magmoms=np.tile([0.0, 0.0, 2.2], (len(iron), 1)))   # μB
result = potential.compute(iron, ("energy", "forces", "virial", "mforces"))
result.mforces           # (N, 3) -dE/dm, eV/μB
potential.moment_range   # the largest moment of each element in the training data, μB
```

The moments, directions and sizes, move in MDAPY's
[spin-lattice dynamics](https://mushroomfire.github.io/mdapy/simulation/spin-lattice/).
Magnetic models need MDAPY 2.4.0a2 or newer ([Install](#install)) and run in one process,
on the CPU or one GPU. `pair_style mirap/kk` does not run them.

[`Torch`](#every-model-through-pytorch) runs them too.

## Which engine

| | `pair_style mirap/kk` | MDAPY `MIRAP` | MDAPY `Torch` | ASE `MIRAPMDCalculator` |
|---|---|---|---|---|
| models | S, M, L, XL and own models (not X), without magnetic moments | S, M, L, XL and own models; X on a GPU | all, X included | all, X included, without magnetic moments |
| hardware | NVIDIA and AMD GPUs, CPUs; many GPUs | CPUs, NVIDIA GPUs; many GPUs | CPUs, a GPU | CPUs, one GPU |
| precision | float32 | mixed or double (GPU), double (CPU) | float32 or float64 | float32 (MD) or float64 |
| needs | LAMMPS built with the mirap sources | MDAPY 2.3.1 or newer (magnetic moments: 2.4.0a2) | MDAPY 2.4.0a2 or newer, PyTorch | mirap, PyTorch, ASE |

MDAPY's documentation describes the calculators in full:
[MIRAP](https://mushroomfire.github.io/mdapy/simulation/potentials/mirap/) and
[Torch](https://mushroomfire.github.io/mdapy/simulation/potentials/torch/).
