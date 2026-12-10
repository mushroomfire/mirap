# Copyright 2025 Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
#
# The LAMMPS packages that kokkos/compile/{cuda,hip,openmp}.sh build besides KOKKOS (which holds
# pair_style mirap/kk). Add the packages your simulations need to the list, by their LAMMPS names
# (https://docs.lammps.org/Packages_list.html), e.g. EXTRA-FIX, RIGID, REPLICA, MANYBODY.
# PACKAGES=<file> makes the scripts read another file of this form instead.
#
# CMake keeps the settings of a build directory: to drop a package again, build in a new directory
# or add -D PKG_<NAME>=off to EXTRA_CMAKE.

set(MIRAP_LAMMPS_PACKAGES
  # EXTRA-FIX
  # RIGID
)

foreach(pkg IN LISTS MIRAP_LAMMPS_PACKAGES)
  set(PKG_${pkg} ON CACHE BOOL "" FORCE)
endforeach()
