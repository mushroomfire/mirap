# Installation

What to install depends on what you do:

| to | install |
|---|---|
| train, predict, export; MD with ASE | the [Python package](#python-package) |
| run S, M, L, XL (or your own non-X models) in LAMMPS | the Python package and [LAMMPS with `pair_style mirap/kk`](#lammps-with-pair_style-mirapkk) |
| run MIRAP-X in LAMMPS | the Python package and LAMMPS with [ML-IAP](#ml-iap) or the [`mirap/torch` plugin](#pair_style-miraptorch) ([which one](md/mirap-x.md#which-one-to-use)) |

## Python package

Requirements: Python ≥ 3.11 and PyTorch ≥ 2.9.

1. Install PyTorch for your hardware (CUDA, ROCm or CPU), following
   [pytorch.org](https://pytorch.org/get-started/locally/). Install it
   first: otherwise `pip` installs its default PyTorch build.
2. Install mirap (the package on PyPI is `pymirap`; it is imported as `mirap`
   and installs the `mirap` command):

```bash
pip install pymirap
```

`pip install "pymirap[ase]"` also installs ASE, for the ASE calculator
(`mirap.calculator`) and the OMat24 data conversion.

Optional components:

| component | needed for |
|---|---|
| Triton (ships with PyTorch's CUDA and ROCm wheels) | the fast GPU neighbour search of [array datasets](guide/training-data.md#array-datasets) and the fused edge operations of MIRAP-X |
| a C compiler | Triton on the GPU: `"compile": true` in training (`torch.compile`), the GPU kernels above, and with PyTorch ≥ 2.12 some built-in eager GPU ops |
| `ase` | the ASE calculator (`mirap.calculator`) and the OMat24 data conversion |

Triton builds a small C launcher the first time it runs and caches it in
`~/.triton/cache`. On a GPU node without a C compiler (common on clusters
unless a compiler module is loaded), mirap notices this before its first GPU
kernel and runs everything uncompiled, with plain PyTorch operations in place
of the Triton kernels; one warning (in training, a line of `train.log`) says
so. Load a compiler (e.g. `module load gcc`) or set `CC` and `CXX` for the
fast paths.

Check the installation:

```bash
mirap --help          # the version and the tools: mirap train, mirap predict, ...
```

The package installs the `mirap` command; `mirap TOOL ARGS` is the same as
`python -m mirap.TOOL ARGS`, which also works from a source tree on
`PYTHONPATH`.

### From the source

For development, install the repository in editable mode with the test
dependencies and run the tests:

```bash
git clone https://github.com/mushroomfire/mirap.git
cd mirap
pip install -e ".[dev]"
pytest tests          # GPU-only tests are skipped on a CPU
```

## LAMMPS with `pair_style mirap/kk`

Needed only for molecular dynamics in LAMMPS; training, prediction in Python
and the export of model files need only the Python package. The sources are
in `kokkos/` of the repository:

```bash
git clone https://github.com/mushroomfire/mirap.git
```

The pair style is a LAMMPS KOKKOS style. The same source builds for NVIDIA
GPUs (CUDA), for AMD GPUs (HIP, `kokkos/compile/hip.sh`) and for CPUs
(OpenMP or serial).

!!! note "AMD GPUs: Kokkos' stream-ordered allocation"
    For HIP, Kokkos allocates through a memory pool by default
    (`Kokkos_ENABLE_IMPL_HIP_MALLOC_ASYNC`). A freed neighbour list then
    stays in the pool while LAMMPS allocates a larger one, and a GPU filled
    with tens of millions of atoms runs out of memory at a neighbour-list
    rebuild. `kokkos/compile/hip.sh` builds with
    `-D Kokkos_ENABLE_IMPL_HIP_MALLOC_ASYNC=OFF`; add it when you build
    otherwise. CUDA builds are not affected (the option is off for CUDA).

### Requirements

- **LAMMPS** with the KOKKOS package, built with CMake. Tested versions:
    - the stable release **22 Jul 2025** (update 4);
    - the development branch of **2 Sep 2026**.

    The Kokkos type names changed between the two. `kokkos/src/mirap_compat.h`
    selects the right ones.
- A C++17 compiler. For NVIDIA GPUs, the CUDA toolkit (12.x); the CUDA build
  links cuBLAS, which ships with the toolkit. For AMD GPUs, ROCm.
- CMake ≥ 3.20.
- The mirap Python package, for exporting models and generating kernels.

Get LAMMPS if you do not have a source tree:

```bash
git clone -b stable https://github.com/lammps/lammps.git lammps
```

### 1. Install the sources into the LAMMPS tree

```bash
./kokkos/install.sh /path/to/lammps
```

This copies `kokkos/src/*` into `lammps/src/KOKKOS/` and appends a marked
block to `lammps/cmake/Modules/Packages/KOKKOS.cmake` that registers the
style, and on CUDA builds links cuBLAS. Run it again after updating mirap.
`./kokkos/install.sh /path/to/lammps --uninstall` removes everything.

The build runs every MIRAP model but X ([The mirap/kk kernel § one build for
every model](reference/kernel.md#one-build-for-every-model)). Optionally it
carries the generated readout of one more architecture: install with
`MIRAP_GEN_DIR=gen ./kokkos/install.sh /path/to/lammps`.

### 2. Build LAMMPS

=== "NVIDIA GPU (CUDA)"

    A complete example, from the sources to `lmp`, for H100 GPUs:

    ```bash
    git clone https://github.com/mushroomfire/mirap.git
    git clone -b stable https://github.com/lammps/lammps.git lammps
    # on a cluster, load the compilers first, e.g.: module load gcc cuda cmake openmpi
    LAMMPS_DIR=$PWD/lammps ARCH=HOPPER90 BUILD_DIR=$PWD/lammps/build_cuda JOBS=16 \
      bash mirap/kokkos/compile/cuda.sh
    ```

    The script runs `install.sh`, configures LAMMPS with
    `cmake/presets/kokkos-cuda.cmake` and the package list
    `kokkos/compile/packages.cmake` ([other LAMMPS packages](#other-lammps-packages)),
    and builds `lmp` in `BUILD_DIR`. Its settings:

    | variable | meaning |
    |---|---|
    | `LAMMPS_DIR` | the LAMMPS source tree (required) |
    | `ARCH` | the Kokkos architecture of the GPU (required): `VOLTA70` (V100), `AMPERE80` (A100), `ADA89` (L40S), `HOPPER90` (H100, H200, GH200) |
    | `BUILD_DIR` | the build directory (default: `kokkos/build_cuda_$ARCH` in the mirap checkout) |
    | `JOBS` | parallel compile jobs (default 8) |
    | `MPI=off` | a build without MPI (default: with MPI) |
    | `PACKAGES` | another package list than `kokkos/compile/packages.cmake` |
    | `EXTRA_CMAKE` | more CMake options, e.g. `"-D FFT=KISS"` |
    | `MIRAP_GEN_DIR` | the generated readout of one more architecture |
    | `MIRAP_CUTLASS_DIR` | another CUTLASS checkout, or `none` (see below) |

    - The generated readouts of the tiers are the longest compiles (several
      minutes and up to 3 GB of memory per unit); give the build enough memory
      for `JOBS` of them. They are compiled for the GPU only: `mirap/kk/host`
      in a GPU build runs the dense readout.
    - On Ampere, Ada and Hopper GPUs the fitting GEMMs run as 3xTF32 on the
      tensor cores, at FP32 accuracy
      ([The mirap/kk kernel § shared fitting networks](reference/kernel.md#shared-fitting-networks)).
      They need the headers of NVIDIA's CUTLASS (BSD-3-Clause), which
      `install.sh` downloads once (git, its `include/` only) into
      `lammps/lib/mirap-cutlass`. `MIRAP_CUTLASS_DIR=<CUTLASS checkout>` uses
      another copy, `MIRAP_CUTLASS_DIR=none` none: the GEMMs then run with
      cuBLAS, as they do when the download fails.

    The same by hand (other packages as `-D PKG_<NAME>=on`, here EXTRA-FIX):

    ```bash
    cd /path/to/lammps && mkdir build_cuda && cd build_cuda
    cmake -C ../cmake/presets/kokkos-cuda.cmake \
      -D CMAKE_CXX_COMPILER=$PWD/../lib/kokkos/bin/nvcc_wrapper \
      -D Kokkos_ENABLE_CUDA=ON -D Kokkos_ARCH_VOLTA70=ON -D Kokkos_ENABLE_CUDA_LAMBDA=ON \
      -D PKG_KOKKOS=on -D BUILD_MPI=on -D CMAKE_BUILD_TYPE=Release -D CMAKE_CXX_STANDARD=17 \
      -D PKG_EXTRA-FIX=on \
      ../cmake
    cmake --build . -j 16
    ```

=== "CPU (OpenMP)"

    ```bash
    LAMMPS_DIR=/path/to/lammps BUILD_DIR=/path/to/lammps/build_omp \
      bash kokkos/compile/openmp.sh
    ```

    On macOS, install `libomp` with Homebrew first; the script finds it.
    The CPU build is mainly for testing and small systems. It builds without
    MPI unless `MPI=on` is set; `JOBS`, `PACKAGES` and `EXTRA_CMAKE` work as for
    CUDA.

The executable is `lmp` in the build directory. Check that the pair style is
there:

```bash
/path/to/lammps/build_cuda/lmp -h | grep mirap
```

#### Other LAMMPS packages

The build scripts (`cuda.sh`, `hip.sh`, `openmp.sh`) build LAMMPS with the
KOKKOS package, which holds `mirap/kk`, and with the packages listed in
`kokkos/compile/packages.cmake`. To build more, add their names to that
list, for example `EXTRA-FIX` and `RIGID`:

```cmake
set(MIRAP_LAMMPS_PACKAGES
  EXTRA-FIX
  RIGID
)
```

- The names are those of the
  [LAMMPS package list](https://docs.lammps.org/Packages_list.html).
- To leave the file of the repository unchanged (for `git pull`), copy it and
  pass the copy: `PACKAGES=$PWD/my_packages.cmake bash mirap/kokkos/compile/cuda.sh`.
- Packages whose styles have KOKKOS versions (MANYBODY, MOLECULE, …) compile
  those for the GPU too, which lengthens the build.
- CMake keeps the packages of a build directory: to drop one again, build in a
  new directory.

### 3. Check the build

`kokkos/check/check_lammps.py` runs single-point calculations in LAMMPS and
compares energies, forces and virials with the float64 reference
implementation of the model file:

```bash
python kokkos/check/check_lammps.py /path/to/lmp model.txt model.pt 4 \
    -k on g 1 -sf kk -pk kokkos newton on neigh half
```

- The arguments are the executable, the exported model file, its
  checkpoint (for the cutoffs), the number of frames, and the LAMMPS
  switches (default: 4 OpenMP threads).
- `XYZ=frames.xyz` selects the frames. The default is the CrCoNi test
  frames in `tests/data`.
- `ELEMENTS="Ni Cr Co"` sets the atom types.
- `NOVIRIAL=1` checks the path LAMMPS takes on steps without virial
  output.
- `LAUNCH="srun -n 1"` prefixes the LAMMPS command.

Expected output of a correct float32 build:

```text
frame 0: 108 atoms  |dE|/N 4.04e-09 eV  max|dF| 5.75e-07 eV/A  max|dW|/N 1.88e-08 eV   (|F| max 0.98)
...
worst: {'E': '8.63e-08', 'F': '7.79e-07', 'W': '4.61e-08'}
```

Energy errors around 10⁻⁷ eV/atom and force errors around 10⁻⁶ of the force
scale are float32 rounding. Errors of 10⁻³ or more indicate a bug.

## LAMMPS for MIRAP-X

MIRAP-X runs in LAMMPS as the PyTorch model, through ML-IAP or through the
`mirap/torch` plugin; [MIRAP-X in LAMMPS](md/mirap-x.md#which-one-to-use)
compares the two. Either can be built into the same LAMMPS as `mirap/kk`.

### ML-IAP

`pair_style mliap unified` needs LAMMPS with the ML-IAP, ML-SNAP and PYTHON
packages, built against the Python environment of mirap, as shared libraries
(for the `lammps` Python package). On GPUs, KOKKOS passes the device arrays
to Python as cupy arrays.

1. In the Python environment of mirap, install what the coupling needs:

    ```bash
    pip install cython setuptools cupy-cuda12x      # cupy only for GPUs
    ```

2. Build LAMMPS with these packages, here with the CUDA script of
   [step 2](#2-build-lammps) (`mirap/kk` included):

    ```bash
    cat > mliap_packages.cmake <<'END'
    set(MIRAP_LAMMPS_PACKAGES ML-IAP ML-SNAP PYTHON)
    foreach(pkg IN LISTS MIRAP_LAMMPS_PACKAGES)
      set(PKG_${pkg} ON CACHE BOOL "" FORCE)
    endforeach()
    END
    LAMMPS_DIR=$PWD/lammps ARCH=HOPPER90 BUILD_DIR=$PWD/lammps/build_mliap \
      PACKAGES=$PWD/mliap_packages.cmake \
      EXTRA_CMAKE="-D MLIAP_ENABLE_PYTHON=on -D BUILD_SHARED_LIBS=on -D Python_EXECUTABLE=$(which python)" \
      bash mirap/kokkos/compile/cuda.sh
    ```

3. Install the `lammps` Python package of this build into the same
   environment:

    ```bash
    cmake --build lammps/build_mliap --target install-python
    python -c "import lammps.mliap"
    ```

LAMMPS runs the model in this Python environment: start `lmp` of this build
with the environment active ([MIRAP-X in LAMMPS § ML-IAP](md/mirap-x.md#ml-iap)).

### pair_style mirap/torch

`pair_style mirap/torch` is a LAMMPS plugin in `kokkos/torch`, linked against
libtorch. It needs LAMMPS with the PLUGIN package (add `PLUGIN` to the
package list of [Other LAMMPS packages](#other-lammps-packages)).

Build the plugin against that LAMMPS tree and the libtorch of the PyTorch
that exports the models. `LAMMPS_MPI=on` matches a LAMMPS built with MPI (the
default of `cuda.sh`); leave it out for `MPI=off`.

```bash
cmake -S mirap/kokkos/torch -B build_torch -D LAMMPS_SOURCE_DIR=$PWD/lammps/src -D LAMMPS_MPI=on \
      -D CMAKE_PREFIX_PATH=$(python -c "import torch; print(torch.utils.cmake_prefix_path)")
cmake --build build_torch            # build_torch/mirap_torch.so
```

The input script loads it with `plugin load build_torch/mirap_torch.so`
([MIRAP-X in LAMMPS § mirap/torch](md/mirap-x.md#miraptorch)). A package
(`.pt2`) runs only with the libtorch of the PyTorch that exported it: rebuild
the plugin and export the packages again after updating PyTorch.
