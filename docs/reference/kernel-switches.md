# Kernel switches

Environment variables that `pair_style mirap/kk` reads when it starts. MD needs none of them:
the pair style chooses its kernels by itself, by the GPU (NVIDIA or AMD, its generation, its
shared memory), the model and the number of atoms. The pair style's own options (`experts`, `chunk`) are in
[LAMMPS with mirap/kk](../md/lammps.md#input-script).

| variable | default | effect |
|---|---|---|
| `MIRAP_KK_FITROWS=<rows>` | 262144 for models with message layers (whose fitting input is wide), all rows at once for local models | rows per block of the FP32 fitting GEMMs; the hidden-layer buffers are one block high. Fewer rows: less device memory for very large systems; `0`: one block |
| `MIRAP_KK_GEMM3X=0` | `1` | the FP32 fitting GEMMs with cuBLAS instead of 3xTF32 on the tensor cores (3xTF32 needs a CUDA build with CUTLASS, which `install.sh` downloads, and an Ampere, Ada or Hopper GPU) |
| `MIRAP_KK_MEMLOG=<n>` | off | at the n-th force call, log the device memory of the pair style's buffers and of the LAMMPS arrays it reads (MB and bytes per atom), and the used device memory (CUDA) |

## Developer switches

For benchmarks and tests of the kernel only. Each selects another code path for the same model;
none changes the model or what it computes beyond floating-point rounding.

| variable | default | effect |
|---|---|---|
| `MIRAP_KK_NOGEN=1` | off | ignore the generated readout of the first layer that matches the model: that readout then runs as for a model without one (see `MIRAP_KK_DR2`). The generated readouts of message layers stay |
| `MIRAP_KK_DR2=<0..3>` | `1` | the architecture-independent readout. `0`: the generic per-atom kernels instead; `1`: where no generated readout matches, and for small systems on GPUs; `2`: also where one matches; `3`: as `2`, and its result is compared with that of the generic kernels (the largest differences are logged, the generic result is kept) |
| `MIRAP_KK_DR2_ZBG=1` | off | the architecture-independent readout keeps its Z adjoints in global scratch, as when the team scratch is too small |
| `MIRAP_KK_DR2_CSG=1` | off | as `MIRAP_KK_DR2_ZBG=1`, and the readout coefficients are read from global memory |
| `MIRAP_KK_DR2_OBMAX=<rows>` | 4096 | at most this many staging rows of the architecture-independent readout's backward pass (more phases, as on a GPU with less scratch) |
| `MIRAP_KK_GENW=<mask>` | NVIDIA: `3` for readouts of more than 200 features, else `2`; other GPUs: `0` | the warp-partitioned form of the first layer's generated readout: `1` forward, `2` backward. NVIDIA GPUs only; on the host, its loop form |
| `MIRAP_KK_MPGENW=<mask>` | NVIDIA: `3`; other GPUs: `0` | the same for the generated readouts of the message layers |
| `MIRAP_KK_GENDIMS=<mask>` | GPUs: `3`; host: `1` (where the generated readout's dimensions apply) | the kernels compiled for the generated model's dimensions: `1` descriptor, `2` radial forces, `4` angular forces of the flat kernel; `0`: none |
| `MIRAP_KK_ANGP_NAC=<n>` | from the mean number of angular pairs per atom, at most 32 | atoms per scratch chunk of the pair-balanced angular-force kernel |

## Build switches

Read by `kokkos/install.sh` and `kokkos/compile/*.sh`, not by the running pair style:

| variable | effect |
|---|---|
| `MIRAP_GEN_DIR=<dir>` | `install.sh`: also install the generated readout written by `gen_atom.py` into `<dir>` (slot 3 and the message layers') |
| `MIRAP_GEN_SHARED=1` | `install.sh`: keep the slot-3 files out of the LAMMPS tree; each build names its directory with `-D MIRAP_GEN_INCLUDE=<dir>` |
| `MIRAP_CUTLASS_DIR=<dir>\|none` | `install.sh`, `compile/cuda.sh`: use another CUTLASS checkout; `none`: cuBLAS GEMMs only |

`-DMIRAP_DOUBLE` in `CMAKE_CXX_FLAGS` selects double precision in the kernels.
