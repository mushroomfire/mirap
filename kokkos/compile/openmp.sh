#!/bin/bash
# Copyright 2025 Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# Kokkos OpenMP build (macOS with Homebrew libomp, or Linux).
#   LAMMPS_DIR=/path/to/lammps [BUILD_DIR=...] bash compile/openmp.sh
#   LAMMPS packages besides KOKKOS: compile/packages.cmake (PACKAGES=<file>: another list); EXTRA_CMAKE: more -D
set -e
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
: "${LAMMPS_DIR:?set LAMMPS_DIR}"
BUILD_DIR="${BUILD_DIR:-$REPO/build_openmp}"
"$REPO/install.sh" "$LAMMPS_DIR"
mkdir -p "$BUILD_DIR" && cd "$BUILD_DIR"
OMP=()
if [ "$(uname)" = Darwin ]; then
  LIBOMP="$(brew --prefix libomp)"
  OMP=(-D OpenMP_CXX_FLAGS="-Xpreprocessor -fopenmp -I$LIBOMP/include" -D OpenMP_CXX_LIB_NAMES=omp
       -D OpenMP_C_FLAGS="-Xpreprocessor -fopenmp -I$LIBOMP/include" -D OpenMP_C_LIB_NAMES=omp
       -D OpenMP_omp_LIBRARY="$LIBOMP/lib/libomp.dylib")
fi
cmake -C "$LAMMPS_DIR/cmake/presets/kokkos-openmp.cmake" -C "${PACKAGES:-$REPO/compile/packages.cmake}" \
  -D Kokkos_ENABLE_OPENMP=ON \
  -D BUILD_MPI=${MPI:-off} "${OMP[@]}" -D CMAKE_BUILD_TYPE=Release -D CMAKE_CXX_STANDARD=17 \
  -D PKG_KOKKOS=on $EXTRA_CMAKE "$LAMMPS_DIR/cmake"
cmake --build . -j "${JOBS:-8}"
echo "built $BUILD_DIR/lmp"
