# Copyright 2025 Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# pair_style mirap/torch as a LAMMPS plugin (plugin load mirap_torch.so), linked against libtorch.
#   cmake -S kokkos/torch -B build -D LAMMPS_SOURCE_DIR=<lammps>/src \
#         -D CMAKE_PREFIX_PATH=$(python -c "import torch; print(torch.utils.cmake_prefix_path)") [-D LAMMPS_MPI=on]
#   cmake --build build
# LAMMPS needs the PLUGIN package and shared libraries (BUILD_SHARED_LIBS=on) or exported symbols.
cmake_minimum_required(VERSION 3.18)
project(mirap_torch LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 20)   # recent libtorch headers need C++20
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(LAMMPS_SOURCE_DIR "" CACHE PATH "the src directory of the LAMMPS tree the plugin is loaded into")
option(LAMMPS_MPI "LAMMPS was built with MPI (otherwise its STUBS)" OFF)
if(NOT EXISTS "${LAMMPS_SOURCE_DIR}/lammpsplugin.h")
  message(FATAL_ERROR "LAMMPS_SOURCE_DIR must be a LAMMPS src directory with the PLUGIN package (lammpsplugin.h)")
endif()
find_package(Torch REQUIRED)
add_library(mirap_torch MODULE mirap_torch_plugin.cpp pair_mirap_torch.cpp)
target_include_directories(mirap_torch PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${LAMMPS_SOURCE_DIR})
if(LAMMPS_MPI)
  find_package(MPI REQUIRED COMPONENTS CXX)
  target_link_libraries(mirap_torch PRIVATE MPI::MPI_CXX)
else()
  target_include_directories(mirap_torch PRIVATE ${LAMMPS_SOURCE_DIR}/STUBS)
endif()
target_link_libraries(mirap_torch PRIVATE ${TORCH_LIBRARIES})
set_target_properties(mirap_torch PROPERTIES PREFIX "" SUFFIX ".so")
if(CMAKE_SYSTEM_NAME STREQUAL Darwin)
  set_target_properties(mirap_torch PROPERTIES LINK_FLAGS "-Wl,-undefined,dynamic_lookup")
else()
  set_target_properties(mirap_torch PROPERTIES LINK_FLAGS "-rdynamic")
endif()
