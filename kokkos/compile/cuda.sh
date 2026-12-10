#!/bin/bash
# Copyright 2025 Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# NVIDIA GPUs, one architecture.
#   LAMMPS_DIR=... ARCH=VOLTA70|AMPERE80|HOPPER90 [BUILD_DIR=...] bash compile/cuda.sh
#   SKIP_INSTALL=1: the sources are already installed (parallel builds from one tree)
#   LAMMPS packages besides KOKKOS: compile/packages.cmake (PACKAGES=<file>: another list); EXTRA_CMAKE: more -D
#   The FP32 GEMMs run as 3xTF32 (Ampere, Ada, Hopper) with the CUTLASS headers install.sh downloads;
#   MIRAP_CUTLASS_DIR=<CUTLASS checkout> uses another copy, MIRAP_CUTLASS_DIR=none cuBLAS
set -e
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
: "${LAMMPS_DIR:?set LAMMPS_DIR}"
: "${ARCH:?set ARCH}"
BUILD_DIR="${BUILD_DIR:-$REPO/build_cuda_$ARCH}"
[ "${SKIP_INSTALL:-0}" = 1 ] || "$REPO/install.sh" "$LAMMPS_DIR"
mkdir -p "$BUILD_DIR" && cd "$BUILD_DIR"
cmake -C "$LAMMPS_DIR/cmake/presets/kokkos-cuda.cmake" -C "${PACKAGES:-$REPO/compile/packages.cmake}" \
  -D CMAKE_CXX_COMPILER="$LAMMPS_DIR/lib/kokkos/bin/nvcc_wrapper" \
  -D BUILD_MPI=${MPI:-on} -D BUILD_SHARED_LIBS=OFF \
  -D Kokkos_ENABLE_CUDA=ON -D Kokkos_ARCH_${ARCH}=ON -D Kokkos_ENABLE_CUDA_LAMBDA=ON \
  -D CMAKE_BUILD_TYPE=Release -D CMAKE_CXX_STANDARD=17 -D PKG_KOKKOS=on \
  ${MIRAP_CUTLASS_DIR:+-D MIRAP_CUTLASS_DIR=$MIRAP_CUTLASS_DIR} $EXTRA_CMAKE "$LAMMPS_DIR/cmake"
cmake --build . -j "${JOBS:-8}"
echo "built $BUILD_DIR/lmp"
