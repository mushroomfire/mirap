# Molecular dynamics

A trained MIRAP model runs in LAMMPS or in Python, with MDAPY or ASE. Which
engine to use depends on the model:

| model | LAMMPS | Python |
|---|---|---|
| S, M, L, XL, and models you train with these presets or other local and message-passing architectures | **`pair_style mirap/kk`** ([LAMMPS with mirap/kk](lammps.md)) | MDAPY's `MIRAP` ([MIRAP in MDAPY](mdapy.md)), `MIRAPMDCalculator` ([Python](../guide/prediction.md#molecular-dynamics-with-ase)) |
| X (MIRAP-X layers) | `pair_style mliap unified` or `pair_style mirap/torch` ([MIRAP-X in LAMMPS](mirap-x.md)) | MDAPY's `MIRAP` on a GPU ([MIRAP in MDAPY](mdapy.md#mirap-x)) or `Torch` ([compiled PyTorch](mdapy.md#every-model-through-pytorch)), `MIRAPMDCalculator` |

- **`mirap/kk`** is the MD kernel of MIRAP: the whole step on the GPU (or on
  CPU threads) in float32, on one or many GPUs, up to tens of millions of
  atoms per GPU. Use it for every model it runs. It reads the model file that training writes
  (`run/mirap.txt`) or that `mirap export` writes from any checkpoint.
- **MIRAP-X** has no `mirap/kk` kernel. It runs as the PyTorch model, through
  LAMMPS' ML-IAP interface or through mirap's libtorch plugin
  `mirap/torch`. Both also run the other models, but `mirap/kk` runs those
  about 70 times faster in a twentieth of the memory.
- **MDAPY** (`mdapy.calculators.MIRAP`) reads the same model file as `mirap/kk`
  and runs it on CPUs or NVIDIA GPUs, one or many, in MDAPY's molecular dynamics and
  property workflows (elastic constants, phonons, defects, ...), with neither LAMMPS
  nor PyTorch. It runs X on a GPU from its own model file, or as a compiled PyTorch
  model with the calculator `Torch`.
- **ASE** (`MIRAPMDCalculator`) suits small systems, quick tests and workflows
  in Python. It runs every model, X included.

## The three LAMMPS pair styles

| | `mirap/kk` | `mliap unified` (ML-IAP) | `mirap/torch` |
|---|---|---|---|
| models | all but X | all | all |
| model file | `mirap.txt` (`mirap export`) | `mirap_mliap.pt` (`mirap lammps_mliap`) | `.pt2` (`mirap export_pt2`) |
| LAMMPS build | KOKKOS + the mirap sources | KOKKOS, ML-IAP, ML-SNAP, PYTHON | PLUGIN, plus the plugin built against libtorch |
| Python at run time | no | yes: PyTorch, mirap, cupy (GPU) | no |
| composition experts | merged at each `run`, or whenever the composition changes | merged at the first step, or whenever the composition changes | fixed when exporting |
| per-atom virial, heat flux | yes (S, M, L, XL) | pairwise form only, no heat flux | no |

[Installation](../installation.md) covers building each.

## Speed

A GPU reaches its full throughput only with enough atoms. Below about 10⁵
atoms per GPU, fixed costs per step (kernel launches, the neighbour list)
dominate, and the throughput in atom-steps per second falls with the system
size: a few thousand atoms run several times slower per atom than a million.
Benchmark at the size of the production run
([the tutorial](../tutorials/first-model.md#speed-and-system-size) shows a scan from 4,000 to 500,000 atoms).

## Checking an engine

[Checking an MD engine](check.md) compares an engine running a model with the
model itself: energies, forces and stresses, repeated runs, an NVE trajectory
and several MPI ranks.
