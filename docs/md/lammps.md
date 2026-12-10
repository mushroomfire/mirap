# LAMMPS with mirap/kk

`pair_style mirap/kk` runs the S, M, L and XL models, and every model you
train that is not MIRAP-X, in LAMMPS. It keeps the whole step on the
device (neighbour pairs, descriptor, network, forces) and runs on NVIDIA and
AMD GPUs and on CPU threads from one source.
[Installation](../installation.md#lammps-with-pair_style-mirapkk) covers
building LAMMPS with it.

## Input script

```lammps
units metal
atom_style atomic
boundary p p p
read_data system.data

pair_style mirap/kk
pair_coeff * * mirap.txt Cr Co Ni          # one element per atom type
neighbor 1.0 bin
```

```bash
lmp -k on g 1 -sf kk -pk kokkos newton on neigh half -in in.run                  # one GPU
mpirun -np 4 lmp -k on g 4 -sf kk -pk kokkos newton on neigh half -in in.run     # 4 GPUs
lmp -k on t 8 -sf kk -pk kokkos newton on neigh half -in in.run                  # 8 CPU threads
```

!!! warning "Required settings"
    - **`units metal`** (eV, Å, ps): the units of the model. The pair style
      stops under any other unit style.
    - **KOKKOS on**: `-k on g N -sf kk` (GPUs) or `-k on t N -sf kk` (CPU
      threads), or `pair_style mirap/kk` written out. There is no
      non-KOKKOS `pair_style mirap`.
    - **`newton on`** and **half neighbour lists** (`-pk kokkos newton on
      neigh half`, the KOKKOS defaults). The pair style builds its own full
      list internally.

- **`mirap.txt`** is the model file that training writes next to
  `mirap_final.pt`; `mirap export` writes it from any checkpoint
  ([Export](../reference/export.md)). Compressed files (`mirap.txt.xz`,
  `.gz`, `.bz2`, as the models are released) are read as they are; this
  needs LAMMPS built with gzip support (`-D WITH_GZIP=on`, the default where
  `gzip` is found) and the decompressor on the `PATH`.
- **`pair_coeff * *`** takes one element name per atom type, in the order
  of the types. The names must be elements of the model; several types may
  map to the same element. Only the mapped elements are kept, so a
  universal model (89 elements) runs as a model of these elements. A `NULL`
  type does not interact through MIRAP; use it with `pair_style hybrid`.
- **`neighbor 1.0 bin`** (skin 1 Å) is enough, and faster than the metal
  default of 2 Å.

Complete NPT examples: `examples/crconi/in.crconi` with a model you train
([Train and run a model](../tutorials/first-model.md)) and
`examples/omat24/in.crconi` with a released model
([OMat24 example](../models/omat24.md#5-molecular-dynamics)).

## Options

```lammps
pair_style mirap/kk [experts auto|dynamic] [chunk N|off]
```

Both options have defaults that suit nearly every run:

| option | default | when to change it |
|---|---|---|
| `experts` | `auto`: the composition experts are merged for the simulated composition at the start of every `run` | `experts dynamic` when the composition changes **during** a run: atoms inserted or deleted (`fix deposit`, `fix evaporate`) or changing type (semi-grand canonical Monte Carlo). The pair style then checks the composition every step and merges again when it changed. |
| `chunk` | `1048576`: a GPU with more atoms evaluates them in chunks of this many | `chunk off` evaluates all atoms at once: at most 2 % faster above 10⁶ atoms per GPU (18 % for XL), with the per-atom buffers of every atom (M: 12.5 against 0.85 kB per atom). Up to N atoms per GPU nothing changes. Models with two or more message layers always run all atoms at once. |

Models without composition experts ignore `experts`. Everything else is
chosen by the pair style from the GPU, the model and the number of atoms;
the log names the kernels in use. A few environment variables tune memory
and the fitting GEMMs ([Kernel switches](../reference/kernel-switches.md)).

## Composition experts

Every released model has composition experts: fitting nets mixed by a gate
that reads the composition of the structure. The pair style merges them into
one net for the composition of the simulated atoms, counted over all MPI
ranks:

```text
mirap/kk: experts merged for Cr:43 Co:21 Ni:44 (alpha 0.3599 0.0620 0.0464 0.5317)
```

The merged net is exactly the expert model for that composition, at the cost
of a model without experts. The composition is that of the whole simulation
box, as in training. A file exported with `--composition`
([Export](../reference/export.md#models-with-composition-experts)) holds a
model already merged for a fixed composition.

## Stress and heat flux

| quantity | LAMMPS | `mirap/kk` |
|---|---|---|
| energy, forces | `thermo pe`, `dump … fx fy fz` | yes |
| global virial | pressure, `fix npt`, `compute pressure` | yes |
| per-atom energy | `compute pe/atom` | yes |
| per-atom virial | `compute centroid/stress/atom`, `compute stress/atom` | S, M, L, XL (up to one message layer) |
| heat flux | `compute heat/flux` with `compute centroid/stress/atom` | S, M, L, XL (up to one message layer) |

MIRAP writes the energy as a sum of site energies $U_i$, each depending on
the neighbours of atom $i$. The per-atom virial is the centroid form of
these site energies:

$$
\mathbf{W}_j = \sum_i (\mathbf{x}_j - \mathbf{x}_i) \otimes \mathbf{F}_j^{(i)},
\qquad \mathbf{F}_j^{(i)} = -\frac{\partial U_i}{\partial \mathbf{x}_j},
$$

the force on atom $j$ from the energy of atom $i$, times the position of
$j$ relative to $i$. With a message layer (XL), $U_i$ also depends on the
neighbours of its neighbours, and the sum runs over them too. It is not
symmetric. `compute centroid/stress/atom`
reads all nine components (the per-atom stress is $-\mathbf{W}_j$, in
pressure × volume). `compute stress/atom` reads its symmetric part. Both
add up to the virial of the whole box, so pressure and NPT are the same
either way.

For the heat flux (Green–Kubo thermal conductivity) use
`compute centroid/stress/atom`. With a many-body potential, the per-atom
virial of `compute stress/atom` gives wrong heat currents (see the warnings
in the LAMMPS documentation of
[compute heat/flux](https://docs.lammps.org/compute_heat_flux.html)).

```lammps
compute ke all ke/atom
compute pe all pe/atom
compute s all centroid/stress/atom NULL virial
compute flux all heat/flux ke pe s
```

The per-atom virial is computed only on the steps that a compute or a dump
asks for; the other steps run as before. Models with more than one message
layer stop with an error when a per-atom virial is requested.

## Precision and limits

- The kernels compute in float32; positions and forces keep LAMMPS' double
  precision. The float32 error (about 10⁻⁷ eV/atom in energy and 10⁻⁶ of the
  force scale) is far below any model error.
- MPI domain decomposition is exact to float32 rounding, even on a box
  smaller than two cutoffs.
- The kernel has buffer limits (descriptor size, channels, degree). Every
  released tier is within them, and training refuses an architecture
  outside them before it starts. They are listed in
  [The mirap/kk kernel](../reference/kernel.md#limits), with the kernels the
  log names.

## Troubleshooting

| message | cause and fix |
|---|---|
| `Unrecognized pair style 'mirap/kk'` | The sources are not installed, or the build predates `install.sh`. Rerun `install.sh`, then `cmake .` in the build directory, then build. |
| `pair_style mirap/kk requires newton on` | Use `-pk kokkos newton on`. |
| `use the default 'package kokkos neigh half'` | Do not request `neigh full`. |
| `pair_style mirap/kk requires units metal` | Use `units metal` (the model is in eV and Å). |
| `element X is not in the MIRAP model` | The `pair_coeff` names must be elements of the model. |
| `MIRAP model exceeds the limits of pair_style mirap/kk: ...` | The model is larger than the kernel's buffers (the message names the quantities); training and the export refuse such models. See [Limits](../reference/kernel.md#limits). |
| `the per-atom virial (…) of models with more than one message layer is not supported` | Per-atom virials and the heat flux need a model with at most one message layer (S, M, L, XL). |
| `cannot read the compressed MIRAP model file …` | LAMMPS was built without gzip support, or the decompressor (e.g. `xz`) is not on the `PATH`. Rebuild with `-D WITH_GZIP=on`, install the decompressor, or unpack the file (`xz -d mirap.txt.xz`). |
| `MIRAP model file: expected 'mirap', got …` | Not a MIRAP model file. |
| `MIRAP model file ends early` | The file is cut short (an incomplete download?). |
