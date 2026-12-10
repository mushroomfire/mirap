#!/bin/bash
# Copyright 2025 Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# AMD GPUs (HIP / ROCm), one architecture, e.g. MI250X (VEGA90A, the default of LAMMPS's
# kokkos-hip preset; a second architecture flag makes Kokkos stop).
#   LAMMPS_DIR=... [ARCH=VEGA90A] [BUILD_DIR=...] bash compile/hip.sh
#   LAMMPS packages besides KOKKOS: compile/packages.cmake (PACKAGES=<file>: another list); EXTRA_CMAKE: more -D
# Load the ROCm toolchain first (and the same modules at run time).
# The shared fitting net then runs as rocBLAS GEMMs (install.sh links rocBLAS).
# Kokkos' stream-ordered allocation (IMPL_HIP_MALLOC_ASYNC, on by default for HIP) is turned off: with it a
# freed neighbour list stays in the memory pool when LAMMPS allocates a larger one, and large systems run out of
# memory at a neighbour-list rebuild.
set -e
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
: "${LAMMPS_DIR:?set LAMMPS_DIR}"
ARCH="${ARCH:-VEGA90A}"
BUILD_DIR="${BUILD_DIR:-$REPO/build_hip_$ARCH}"
"$REPO/install.sh" "$LAMMPS_DIR"
mkdir -p "$BUILD_DIR" && cd "$BUILD_DIR"
cmake -C "$LAMMPS_DIR/cmake/presets/kokkos-hip.cmake" -C "${PACKAGES:-$REPO/compile/packages.cmake}" \
  -D CMAKE_CXX_COMPILER=hipcc \
  -D BUILD_MPI=${MPI:-on} -D BUILD_SHARED_LIBS=OFF \
  -D Kokkos_ENABLE_HIP=ON -D Kokkos_ARCH_${ARCH}=ON -D Kokkos_ENABLE_IMPL_HIP_MALLOC_ASYNC=OFF \
  -D CMAKE_BUILD_TYPE=Release -D CMAKE_CXX_STANDARD=17 -D PKG_KOKKOS=on \
  $EXTRA_CMAKE "$LAMMPS_DIR/cmake"
cmake --build . -j "${JOBS:-8}"
echo "built $BUILD_DIR/lmp"
