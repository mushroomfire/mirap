# MIRAP-X in LAMMPS

MIRAP-X has no `mirap/kk` kernel. LAMMPS runs it as the PyTorch model, in one
of two ways:

- **ML-IAP** (`pair_style mliap unified`): LAMMPS calls the model in its
  embedded Python interpreter.
- **`mirap/torch`**: a LAMMPS plugin of mirap runs the model compiled ahead
  of time (an AOTInductor package, `.pt2`) with libtorch, without Python.

Both run the same model, give the same energies and forces to float32
rounding, and run on several MPI ranks and GPUs. Both also run every other
MIRAP model, but for those `pair_style mirap/kk` is much faster
([Molecular dynamics](index.md)).

## Which one to use

| | ML-IAP | `mirap/torch` |
|---|---|---|
| model file | `mirap_mliap.pt`: written by training (MIRAP-X), or `mirap lammps_mliap` from any checkpoint, in seconds | `.pt2`: `mirap export_pt2`, a few minutes; for one device type, one precision and one libtorch version |
| LAMMPS build | packages KOKKOS (GPUs), ML-IAP, ML-SNAP, PYTHON | package PLUGIN, plus the plugin built against libtorch |
| on the MD machine | Python with PyTorch, mirap, the `lammps` package and cupy (GPUs); a C compiler for `torch.compile` | the libtorch of the exporting PyTorch; no Python |
| composition experts | merged for the simulated composition at the first step; `--composition dynamic` follows changes | fixed when exporting (`--composition`) |
| per-atom virial | the pairwise form (`compute stress/atom`); no centroid form, no heat flux | none |

- **ML-IAP** is the quicker start: training a MIRAP-X model already writes
  its file, and the composition experts adapt to the simulated system. It
  needs the Python environment of training on the machine that runs LAMMPS.
- **`mirap/torch`** suits production runs on clusters: the package loads in
  seconds without Python, and the run has no Python in its steps. Export a
  package for the composition you simulate.

MIRAP-X needs a few MB of GPU memory per atom (32,000 atoms took 112 GB
through `mirap/torch` on a GH200), and its throughput is of the order of 10⁴
atom-steps per second on one GPU, against 10⁶–10⁸ for the other tiers in
`mirap/kk`. Use it for systems of up to some ten thousand atoms.

## ML-IAP

Write the model file (training of a MIRAP-X model writes `mirap_mliap.pt`
next to `mirap_final.pt` already):

```bash
mirap lammps_mliap mirap_final.pt mirap_mliap.pt
mirap lammps_mliap mirap-x-omat.pt mirap_x_mliap.pt      # a released model
```

| option | default | meaning |
|---|---|---|
| `--dtype float32\|float64` | `float32` | precision of the run |
| `--composition El …`, `El:x …` or `dynamic` | the composition of the simulated atoms at the first step | how the composition experts are merged: for this composition, or again whenever the composition changes (checked every step) |
| `--no-compile` | compiled | run the MIRAP-X layers uncompiled from the start |
| `--no-fused` | fused | the training path instead of the fused edge operations |
| `--recompute` | off | compute the messages again in the force backward instead of keeping them: less memory, more time |

The input script:

```lammps
units metal
pair_style mliap unified mirap_mliap.pt 0
pair_coeff * * Cr Co Ni
```

Run `lmp` in the Python environment of mirap, with the `lammps` Python
package installed there ([Installation](../installation.md#ml-iap)):

```bash
lmp -k on g 1 -sf kk -pk kokkos newton on neigh half -in in.run
```

- `units metal` is required (ML-IAP does not check it).
- On GPUs the coupling passes the device arrays as cupy arrays: install
  cupy (`cupy-cuda12x`) next to PyTorch.
- The MIRAP-X layers are compiled (`torch.compile`) at the first step of
  the run, in LAMMPS' Python, where PyTorch's Inductor needs a C compiler. If
  compiling fails, the run goes on uncompiled, with the same results, and
  the log says why.
- On several MPI ranks the composition is summed over the ranks with mpi4py;
  without mpi4py, give `--composition`.
- A Python interpreter linked statically (conda's on macOS) cannot load the
  ML-IAP coupling through the `lammps` module; run the `lmp` executable.

## mirap/torch

Export the model with its force backward into an AOTInductor package:

```bash
mirap export_pt2 mirap_final.pt mirap_x.pt2 --composition Cr Co Ni --device cuda --dtype float32
```

| option | default | meaning |
|---|---|---|
| `--device cuda\|cpu` | `cuda` | device type of the package |
| `--dtype float32\|float64` | `float32` | precision of the package |
| `--composition El …` or `El:x …` | none | merge the composition experts for this composition (needed for a model with experts) |
| `--no-fused` | fused | on a GPU, compile the training path instead of the fused edge operations |
| `--recompute` | off | recompute the messages in the backward pass instead of storing them |

The export takes a few minutes (tracing the force graph and compiling it). It
needs a C++ compiler, and for an NVIDIA GPU the CUDA toolkit, found through
`CUDA_HOME`.
Load the package with the libtorch of the PyTorch that exported it; build the
plugin as in [Installation](../installation.md#pair_style-miraptorch).

```lammps
plugin load /path/to/build_torch/mirap_torch.so
units metal
atom_modify map yes
read_data system.data
pair_style mirap/torch mirap_x.pt2
pair_coeff * * Cr Co Ni
```

!!! warning "Required settings of `mirap/torch`"
    - `units metal` and `newton on` (the default), as for `mirap/kk`.
    - **`atom_modify map yes`** for a model with message layers (MIRAP-X,
      XL) on **one MPI rank**: the plugin finds the owner of every
      ghost atom through LAMMPS' atom map. On several ranks the ghosts come
      through LAMMPS' communication and no map is needed. It must come
      before `read_data` or `create_box`.

- Each MPI rank uses the GPU of its node-local rank modulo the GPUs of the
  node.
- The plugin sets PyTorch's CUDA allocator to expandable segments (unless
  `PYTORCH_ALLOC_CONF` or the older `PYTORCH_CUDA_ALLOC_CONF` is set), because the tensors of a step change
  size with the pair count. A cell too large for the GPU stops with an
  allocation error.
