# The mirap/kk kernel

How `pair_style mirap/kk` runs a model. Nothing here needs to be set to run
MD ([LAMMPS with mirap/kk](../md/lammps.md)); this page explains the lines of
the LAMMPS log and the limits of the kernel.

## One build for every model

One build of `mirap/kk` runs every MIRAP model, of any architecture and with
any number of elements. The per-atom stage (the invariants forward and
backward) comes in two forms:

- **Generated readouts** of the released tiers S, M, L and XL (its
  layer 1 and its message layer) are compiled into every build.
  `kokkos/tools/gen_atom.py` flattens the feature program of an architecture
  into straight-line code, with every index and coupling coefficient a
  compile-time constant; the files of the tiers are in `kokkos/src`
  (`mirap_gen1*`, `mirap_gen2*`, `mirap_gen4*`, `mirap_gen5*`,
  `mirap_gen_mp3*`, written by `kokkos/tools/gen_tiers.sh` from
  `mirap/presets.py`). They make the build long; use parallel jobs. In a GPU
  build the generated readouts are compiled for the GPU only.
- **The architecture-independent readout** runs every other architecture
  (retrained models of other shapes, custom models): one compiled kernel
  pair reads the model's shape at startup and contracts each block with the
  Gaunt coefficients of its degree triple. Its limits: degrees up to 4, at
  most 32 channels and probe ranks per degree and 32 feature blocks, work
  lists within the kernel's tables (`mirap.envelope` repeats the check in
  Python; training stops before it starts on an architecture outside, unless
  `md_envelope = false`). A model beyond them runs on the generic kernels
  (correct, slower). The architecture-independent readout is somewhat slower
  than a generated one.

A checksum over the feature program, its indices and its coupling
coefficients (to float32 precision) identifies the architecture. At startup the pair style says
which form a model uses:

```text
mirap/kk: generated readout M (slot 2) matches the model: in use
mirap/kk: fast kernels compiled for the model's dimensions: in use (mask 3)
```

```text
mirap/kk: no generated readout of this build matches the model
mirap/kk: architecture-independent readout: in use (21 blocks, 7 backward phases, 99 kB team scratch)
```

- The generated code depends on the architecture only: not on the weights,
  nor on which elements a simulation uses or how many. Every model of a
  released tier, retrained or not, runs on its generated readout.
- A build can carry the generated readout of one more architecture (slot 3),
  for production runs of a model that is not a tier:

  ```bash
  python kokkos/tools/gen_atom.py mirap.txt gen/
  MIRAP_GEN_DIR=gen ./kokkos/install.sh /path/to/lammps && cmake --build /path/to/lammps/build -j 16
  ```

  The readout of a wide architecture takes long to compile.
  `MIRAP_GEN_SHARED=1 ./kokkos/install.sh …` keeps the slot-3 files out of
  the LAMMPS tree; each build then names its directory with
  `-D MIRAP_GEN_INCLUDE=<dir>`, so that one tree serves several builds.

## Shared fitting networks

Wide shared networks such as the `[384, 384, 384]` of the L and XL
tiers or the `[512]` of the released XL run as
matrix products over all atoms: one GEMM per layer in the forward and
backward pass, with elementwise kernels for the bias, activation and
output.

- **Libraries:** cuBLAS on CUDA builds, rocBLAS on HIP builds.
- **3xTF32** (CUDA builds with the CUTLASS headers `install.sh` downloads, on Ampere, Ada and
  Hopper GPUs): every operand is split into two TF32 parts and the
  products run on the tensor cores at FP32 accuracy, faster than FP32
  cuBLAS. Hopper uses mirap's
  own `wgmma` kernel, Ampere and Ada CUTLASS's. `MIRAP_KK_GEMM3X=0` turns it
  off. `MIRAP_CUTLASS_DIR=<checkout>` (when running `install.sh`) uses another
  CUTLASS copy, `MIRAP_CUTLASS_DIR=none` none (cuBLAS).
- **On the host:** a portable kernel, used for hidden layers wider than
  256.

The log says

```text
mirap/kk: shared fitting net as GEMMs (cuBLAS)
mirap/kk: FP32 GEMMs as 3xTF32 on the tensor cores
```

(the second line with 3xTF32).

On the host, networks with hidden layers of at most 256 run in
thread-per-atom kernels instead (a fused one for one hidden layer); wider
ones, and models with message layers, as GEMMs.

## Message layers

MIRAP-MP models (one or more message layers, such as XL) run
with the same input script. The pair style needs only the usual ghost
atoms within one cutoff (+ skin): per layer it computes the features
$\mathbf h$ of the owned atoms, sends them to the ghosts (a forward
communication), builds the message moments over each atom's neighbours,
and adds their readout to the fitting net's input. In the backward pass
the gradients $\partial E/\partial \mathbf h$ collected on ghost atoms go
back to their owners (a reverse communication) before the layer below is
differentiated. This works across MPI ranks and for cells smaller than
twice the cutoff.

The message layer of the XL tier has its generated readout in every
build (`mirap_gen_mp3_*`). Other message layers run on the
architecture-independent kernels of layer 1 (within the same limits; a
layer of scalar messages, `l_max` 0, has a trivial readout and runs on the
generic kernel), or on generated readouts that `kokkos/tools/gen_atom.py`
writes per distinct message-layer program (`mirap_gen_mp1_*`,
`mirap_gen_mp2_*`), compiled into a build with `MIRAP_GEN_DIR`. The log
shows which readout each layer uses:

```text
mirap/kk: message layer 1: cutoff 6, l_max 3, widths 64 32 16 16, 64 features h (64 hidden), 1016 message features, readout generated (3)
```

## Limits

The buffer limits are `MIRAPKK_limits` in `kokkos/src/pair_mirap_kokkos.h`.
A larger model stops with "exceeds the limits of pair_style mirap/kk",
followed by the quantities exceeded. Training refuses such an architecture
before it starts, and the export does not write it
(`mirap.envelope.limits`). Every released tier is within them.

| quantity | limit |
|---|---|
| elements in use | none |
| radial / angular basis size | 16 |
| scalar channels W₀, angular channels | 64 |
| l_max | 6 |
| descriptor size D (the local descriptor) | 1024 |
| raw angular moments, Σ_{l≥1} (2l+1) W_l | 512 |
| Z buffer (the moments and the probes) | 768 |
| coupled components, Σ (2L+1) F over the couplings | 256 |
| hidden layers | 4, any width (the per-atom kernels up to 256 neurons; wider layers run as GEMMs) |

- **Fast path:** l_max ≤ 4 and basis size ≤ 12, any number of elements (the
  radial sums are taken in blocks of 4 elements, one pass over the
  neighbours per block). Other models run the generic kernels.
- **Message layers:** at most 8, each with at most 128 radial channels,
  basis size 16, l_max 6 (the GPU pair kernels: l_max 4), 1024 moments, 1024
  Z buffer entries and 512 coupled components. The fitting net then runs as
  GEMMs (its input is $D + \sum_t D_t$ wide).
- **Precision.** The kernels compute in float32; positions and forces keep
  LAMMPS' double precision at the interface. `-DMIRAP_DOUBLE` in
  `CMAKE_CXX_FLAGS` builds the kernels in double precision.

The environment variables that select kernels are in
[Kernel switches](kernel-switches.md).
