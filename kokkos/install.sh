#!/usr/bin/env bash
# Copyright 2025 Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# Drop the mirap/kk sources into a LAMMPS tree and register them in KOKKOS.cmake.
#   ./install.sh <LAMMPS_ROOT>              install
#   ./install.sh <LAMMPS_ROOT> --uninstall  remove
# Every build has the generated readouts of the S, M, L and XL tiers (slots 1, 2, 4 and 5,
# and the XL message layer's mirap_gen_mp3; kokkos/src).
# MIRAP_GEN_DIR=<dir>: one more, of tools/gen_atom.py (slot 3, and the message layers'
# readouts of a MIRAP-MP model; default: none).
# MIRAP_GEN_SHARED=1: the slot-3 files stay out of the tree; each build names its
# directory with -D MIRAP_GEN_INCLUDE=<dir> (one tree, several builds with different readouts).
# MIRAP_DEV_TIERS="S M": a development build with the generated readouts of these tiers only.
# Files are copied only when they changed (unchanged sources are not recompiled).
# CUTLASS (NVIDIA, BSD-3-Clause; its headers only) for the 3xTF32 GEMMs of CUDA builds: downloaded once
# (git, its include/ only) into CUTLASS_DIR below, by default <LAMMPS_ROOT>/lib/mirap-cutlass;
# MIRAP_CUTLASS_DIR=<checkout> uses another one, MIRAP_CUTLASS_DIR=none none (cuBLAS GEMMs).
set -euo pipefail
SRC="$(cd "$(dirname "${BASH_SOURCE[0]}")/src" && pwd)"
ROOT="$(cd "$1" && pwd)"
CUTLASS_VERSION=v3.9.2
CUTLASS_DIR="${MIRAP_CUTLASS_DIR:-$ROOT/lib/mirap-cutlass}"
KK="$ROOT/src/KOKKOS"
CM="$ROOT/cmake/Modules/Packages/KOKKOS.cmake"
FILES=(pair_mirap_kokkos.cpp pair_mirap_kokkos_mp.cpp pair_mirap_kokkos.h mirap_model_kk.cpp mirap_model_kk.h
       pair_mirap_kokkos_mpgen.h pair_mirap_kokkos_mpgen.cpp pair_mirap_kokkos_mpgen_bwd.cpp
       pair_mirap_kokkos_gen.h pair_mirap_kokkos_gen1.cpp pair_mirap_kokkos_gen2.cpp pair_mirap_kokkos_gen3.cpp
       pair_mirap_kokkos_gen4.cpp pair_mirap_kokkos_gen5.cpp pair_mirap_kokkos_gen1_bwd.cpp pair_mirap_kokkos_gen2_bwd.cpp
       pair_mirap_kokkos_gen3_bwd.cpp pair_mirap_kokkos_gen4_bwd.cpp pair_mirap_kokkos_gen5_bwd.cpp
       mirap_compat.h mirap_dr2_kk.h mirap_dr2_kk.cpp mirap_gaunt.h mirap_gemm3x.h mirap_gemm3x.cu
       mirap_gen1.h mirap_gen1_fwd.inc mirap_gen1_bwd.inc mirap_gen1_fwdw.inc mirap_gen1_bwdw.inc
       mirap_gen2.h mirap_gen2_fwd.inc mirap_gen2_bwd.inc mirap_gen2_fwdw.inc mirap_gen2_bwdw.inc
       mirap_gen4.h mirap_gen4_fwd.inc mirap_gen4_bwd.inc mirap_gen4_fwdw.inc mirap_gen4_bwdw.inc
       mirap_gen5.h mirap_gen5_fwd.inc mirap_gen5_bwd.inc mirap_gen5_fwdw.inc mirap_gen5_bwdw.inc
       mirap_gen_mp3.h mirap_gen_mp3_fwd.inc mirap_gen_mp3_bwd.inc mirap_gen_mp3_fwdw.inc mirap_gen_mp3_bwdw.inc)
GEN=(mirap_gen3.h mirap_gen3_fwd.inc mirap_gen3_bwd.inc mirap_gen3_fwdw.inc mirap_gen3_bwdw.inc
     mirap_gen_mp1.h mirap_gen_mp1_fwd.inc mirap_gen_mp1_bwd.inc mirap_gen_mp1_fwdw.inc mirap_gen_mp1_bwdw.inc
     mirap_gen_mp2.h mirap_gen_mp2_fwd.inc mirap_gen_mp2_bwd.inc mirap_gen_mp2_fwdw.inc mirap_gen_mp2_bwdw.inc)
B="# --- MIRAP_KOKKOS_PATCH BEGIN (kokkos/install.sh) ---"
E="# --- MIRAP_KOKKOS_PATCH END ---"
strip() { awk -v b="$B" -v e="$E" '$0==b{s=1;next} $0==e{s=0;next} !s{print}' "$CM" > "$CM.tmp"; }
put() { cmp -s "$1" "$2" || cp "$1" "$2"; }
# a header of GEN without a readout: a placeholder (the dependency scan of the build then sees the
# file change when a readout is installed later)
stub() { echo "// no generated readout here (kokkos/install.sh: MIRAP_GEN_DIR, MIRAP_DEV_TIERS)" > "$KK/$1.tmp"; put "$KK/$1.tmp" "$KK/$1"; rm -f "$KK/$1.tmp"; }
if [[ "${2:-}" == "--uninstall" ]]; then
  for f in "${FILES[@]}" "${GEN[@]}"; do rm -f "$KK/$f"; done
  rm -rf "$ROOT/lib/mirap-cutlass"          # (the default download only)
  strip; mv "$CM.tmp" "$CM"; echo "removed mirap/kk from $ROOT"; exit 0
fi
if [[ "$CUTLASS_DIR" != none && ! -f "$CUTLASS_DIR/include/cute/tensor.hpp" ]]; then
  echo "downloading the CUTLASS $CUTLASS_VERSION headers into $CUTLASS_DIR"
  rm -rf "$CUTLASS_DIR"
  if git clone -q --depth 1 --filter=blob:none --sparse -b "$CUTLASS_VERSION" https://github.com/NVIDIA/cutlass.git \
       "$CUTLASS_DIR" 2> /dev/null && git -C "$CUTLASS_DIR" sparse-checkout set include 2> /dev/null; then :
  else
    echo "  (download failed: CUDA builds use cuBLAS for the GEMMs; MIRAP_CUTLASS_DIR=<checkout> to give one)"
    rm -rf "$CUTLASS_DIR"
  fi
fi
[[ -f "$CUTLASS_DIR/include/cute/tensor.hpp" ]] || CUTLASS_DIR=none
for f in "${FILES[@]}"; do put "$SRC/$f" "$KK/$f"; done
# MIRAP_DEV_TIERS="S M" (kernel development only: shorter builds): the generated readouts of the other
# tiers left out, whose models then run with the architecture-independent readout. Default: all
if [[ -n "${MIRAP_DEV_TIERS:-}" ]]; then
  for t in S M L XL; do
    [[ " $MIRAP_DEV_TIERS " == *" $t "* ]] && continue
    case $t in S) n=1 ;; M) n=2 ;; L) n=4 ;; XL) n=5 ;; esac
    stub "mirap_gen$n.h"; rm -f "$KK/mirap_gen${n}_"*.inc
    if [[ $t == XL ]]; then stub mirap_gen_mp3.h; rm -f "$KK/mirap_gen_mp3_"*.inc; fi
  done
  echo "development build: the generated readouts of $MIRAP_DEV_TIERS only"
fi
if [[ "${MIRAP_GEN_SHARED:-0}" == 1 ]]; then
  for f in "${GEN[@]}"; do rm -f "$KK/$f"; done
  echo "generated readout of slot 3: from each build's MIRAP_GEN_INCLUDE"
elif [[ -n "${MIRAP_GEN_DIR:-}" ]]; then        # one more generated readout (tools/gen_atom.py)
  if [[ ! -f "$MIRAP_GEN_DIR/mirap_gen3.h" && ! -f "$MIRAP_GEN_DIR/mirap_gen_mp1.h" ]]; then
    echo "MIRAP_GEN_DIR=$MIRAP_GEN_DIR: no mirap_gen3.h or mirap_gen_mp1.h (run kokkos/tools/gen_atom.py MODEL.txt $MIRAP_GEN_DIR)" >&2
    exit 1
  fi
  for f in "${GEN[@]}"; do
    if [[ -f "$MIRAP_GEN_DIR/$f" ]]; then put "$MIRAP_GEN_DIR/$f" "$KK/$f"
    elif [[ "$f" == *.h ]]; then stub "$f"
    else rm -f "$KK/$f"; fi
  done
  echo "generated readout of slot 3 from $MIRAP_GEN_DIR"
else
  for f in "${GEN[@]}"; do if [[ "$f" == *.h ]]; then stub "$f"; else rm -f "$KK/$f"; fi; done
fi
strip
cat >> "$CM.tmp" <<EOC
$B
if(EXISTS \${KOKKOS_PKG_SOURCES_DIR}/pair_mirap_kokkos.h)
  AddStyleHeader(\${KOKKOS_PKG_SOURCES_DIR}/pair_mirap_kokkos.h PAIR)
  target_sources(lammps PRIVATE
    \${KOKKOS_PKG_SOURCES_DIR}/pair_mirap_kokkos.cpp
    \${KOKKOS_PKG_SOURCES_DIR}/pair_mirap_kokkos_mp.cpp
    \${KOKKOS_PKG_SOURCES_DIR}/pair_mirap_kokkos_mpgen.cpp
    \${KOKKOS_PKG_SOURCES_DIR}/pair_mirap_kokkos_mpgen_bwd.cpp
    \${KOKKOS_PKG_SOURCES_DIR}/pair_mirap_kokkos_gen1.cpp
    \${KOKKOS_PKG_SOURCES_DIR}/pair_mirap_kokkos_gen2.cpp
    \${KOKKOS_PKG_SOURCES_DIR}/pair_mirap_kokkos_gen3.cpp
    \${KOKKOS_PKG_SOURCES_DIR}/pair_mirap_kokkos_gen4.cpp
    \${KOKKOS_PKG_SOURCES_DIR}/pair_mirap_kokkos_gen5.cpp
    \${KOKKOS_PKG_SOURCES_DIR}/pair_mirap_kokkos_gen1_bwd.cpp
    \${KOKKOS_PKG_SOURCES_DIR}/pair_mirap_kokkos_gen2_bwd.cpp
    \${KOKKOS_PKG_SOURCES_DIR}/pair_mirap_kokkos_gen3_bwd.cpp
    \${KOKKOS_PKG_SOURCES_DIR}/pair_mirap_kokkos_gen4_bwd.cpp
    \${KOKKOS_PKG_SOURCES_DIR}/pair_mirap_kokkos_gen5_bwd.cpp
    \${KOKKOS_PKG_SOURCES_DIR}/mirap_dr2_kk.cpp
    \${KOKKOS_PKG_SOURCES_DIR}/mirap_model_kk.cpp)
  # the generated readout of slot 3 of this build (MIRAP_GEN_SHARED=1 installs)
  if(MIRAP_GEN_INCLUDE)
    target_include_directories(lammps BEFORE PRIVATE \${MIRAP_GEN_INCLUDE})
  endif()
  # the shared fitting net runs as cuBLAS GEMMs on CUDA builds
  if(Kokkos_ENABLE_CUDA)
    find_package(CUDAToolkit REQUIRED)
    target_link_libraries(lammps PRIVATE CUDA::cublas CUDA::cublasLt)
    set_property(SOURCE \${KOKKOS_PKG_SOURCES_DIR}/pair_mirap_kokkos.cpp \${KOKKOS_PKG_SOURCES_DIR}/pair_mirap_kokkos_mp.cpp
                 APPEND PROPERTY COMPILE_DEFINITIONS MIRAP_CUBLAS)
    # ... and as 3xTF32 on the tensor cores (mirap_gemm3x.cu, its own object for sm_80 and sm_90a) on an
    # Ampere, Ada or Hopper build, with the CUTLASS headers install.sh downloaded (or -D MIRAP_CUTLASS_DIR=<checkout>;
    # none: cuBLAS only)
    if(NOT DEFINED MIRAP_CUTLASS_DIR)
      set(MIRAP_CUTLASS_DIR "$CUTLASS_DIR")
    endif()
    if(MIRAP_CUTLASS_DIR AND NOT MIRAP_CUTLASS_DIR STREQUAL "none" AND
       (Kokkos_ARCH_HOPPER90 OR Kokkos_ARCH_AMPERE80 OR Kokkos_ARCH_AMPERE86 OR Kokkos_ARCH_ADA89))
      if(NOT EXISTS "\${MIRAP_CUTLASS_DIR}/include/cute/tensor.hpp")
        message(FATAL_ERROR "mirap/kk: MIRAP_CUTLASS_DIR=\${MIRAP_CUTLASS_DIR} has no CUTLASS headers "
                "(include/cute/tensor.hpp): give a CUTLASS checkout, or -D MIRAP_CUTLASS_DIR=none for cuBLAS GEMMs")
      endif()
      # (Kokkos' nvcc_wrapper gives the other sources their architecture: none from CMake)
      set(CMAKE_CUDA_ARCHITECTURES OFF)
      enable_language(CUDA)
      set_target_properties(lammps PROPERTIES CUDA_ARCHITECTURES OFF)
      add_library(mirap_gemm3x OBJECT \${KOKKOS_PKG_SOURCES_DIR}/mirap_gemm3x.cu)
      set_target_properties(mirap_gemm3x PROPERTIES CUDA_ARCHITECTURES OFF CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
      target_compile_options(mirap_gemm3x PRIVATE -gencode=arch=compute_80,code=sm_80 -gencode=arch=compute_90a,code=sm_90a
                             --expt-relaxed-constexpr)
      target_include_directories(mirap_gemm3x PRIVATE \${MIRAP_CUTLASS_DIR}/include)
      target_sources(lammps PRIVATE \$<TARGET_OBJECTS:mirap_gemm3x>)
      set_property(SOURCE \${KOKKOS_PKG_SOURCES_DIR}/pair_mirap_kokkos.cpp APPEND PROPERTY COMPILE_DEFINITIONS MIRAP_GEMM3X)
      message(STATUS "mirap/kk: 3xTF32 GEMMs with CUTLASS \${MIRAP_CUTLASS_DIR}")
    endif()
  endif()
  # ... and as rocBLAS GEMMs on HIP builds
  if(Kokkos_ENABLE_HIP)
    if(DEFINED ENV{ROCM_PATH})
      list(APPEND CMAKE_PREFIX_PATH \$ENV{ROCM_PATH})
    endif()
    find_package(rocblas REQUIRED)
    target_link_libraries(lammps PRIVATE roc::rocblas)
    set_property(SOURCE \${KOKKOS_PKG_SOURCES_DIR}/pair_mirap_kokkos.cpp \${KOKKOS_PKG_SOURCES_DIR}/pair_mirap_kokkos_mp.cpp
                 APPEND PROPERTY COMPILE_DEFINITIONS MIRAP_ROCBLAS)
  endif()
  if(DEFINED ENV{MIRAP_PTXAS})
    set_source_files_properties(\${KOKKOS_PKG_SOURCES_DIR}/pair_mirap_kokkos.cpp \${KOKKOS_PKG_SOURCES_DIR}/pair_mirap_kokkos_mp.cpp
      \${KOKKOS_PKG_SOURCES_DIR}/pair_mirap_kokkos_gen1.cpp \${KOKKOS_PKG_SOURCES_DIR}/pair_mirap_kokkos_gen2.cpp
      \${KOKKOS_PKG_SOURCES_DIR}/pair_mirap_kokkos_gen3.cpp \${KOKKOS_PKG_SOURCES_DIR}/pair_mirap_kokkos_gen4.cpp
      \${KOKKOS_PKG_SOURCES_DIR}/pair_mirap_kokkos_gen5.cpp \${KOKKOS_PKG_SOURCES_DIR}/mirap_dr2_kk.cpp
      \${KOKKOS_PKG_SOURCES_DIR}/pair_mirap_kokkos_gen1_bwd.cpp \${KOKKOS_PKG_SOURCES_DIR}/pair_mirap_kokkos_gen2_bwd.cpp
      \${KOKKOS_PKG_SOURCES_DIR}/pair_mirap_kokkos_gen3_bwd.cpp \${KOKKOS_PKG_SOURCES_DIR}/pair_mirap_kokkos_gen4_bwd.cpp
      \${KOKKOS_PKG_SOURCES_DIR}/pair_mirap_kokkos_gen5_bwd.cpp
      \${KOKKOS_PKG_SOURCES_DIR}/pair_mirap_kokkos_mpgen.cpp \${KOKKOS_PKG_SOURCES_DIR}/pair_mirap_kokkos_mpgen_bwd.cpp
      PROPERTIES COMPILE_OPTIONS "-Xptxas=-v")
  endif()
endif()
$E
EOC
put "$CM.tmp" "$CM"; rm -f "$CM.tmp"      # (unchanged: no CMake re-run)
echo "installed mirap/kk into $ROOT"
