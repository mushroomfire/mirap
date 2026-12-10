/* ----------------------------------------------------------------------
   Copyright 2025 Yongchao Wu
   This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
   If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

   pair_style mirap/kk: the generated readouts of the message layers
   (tools/gen_atom.py: mirap_gen_mp<G>_*.inc, one per distinct layer
   program), thread per atom and warp-partitioned teams, compiled in two
   translation units: pair_mirap_kokkos_mpgen.cpp (the forward) and
   pair_mirap_kokkos_mpgen_bwd.cpp, which set MIRAP_PART = 0 / 1 (they
   compile in parallel with the rest of the pair style).
------------------------------------------------------------------------- */

#include "pair_mirap_kokkos.h"
#if __has_include("mirap_gen_mp1.h")
#include "mirap_gen_mp1.h"
#endif
#if __has_include("mirap_gen_mp2.h")
#include "mirap_gen_mp2.h"
#endif
#if __has_include("mirap_gen_mp3.h")
#include "mirap_gen_mp3.h"
#endif

#include "comm.h"
#include "utils.h"

using namespace LAMMPS_NS;

namespace {
// warps of the partitioned generated readouts (tools/gen_atom.py PW)
#if defined(MIRAP_GEN_MP1_PW)
constexpr int MP_PW = MIRAP_GEN_MP1_PW;
#else
constexpr int MP_PW = 8;
#endif
}    // namespace

/* ----------------------------------------------------------------------
   generated readouts of the message layers (tools/gen_atom.py: one per
   distinct layer program, mirap_gen_mp<G>_*.inc): thread per atom, and the
   warp-partitioned team version (as the layer-1 readout, Z in team scratch)
------------------------------------------------------------------------- */

#if defined(MIRAP_GEN_MP1) || defined(MIRAP_GEN_MP2) || defined(MIRAP_GEN_MP3)
#define MIRAP_MPW_HEAD(ZN)                                                                                   \
  constexpr bool gpu_ =                                                                                        \
      !Kokkos::SpaceAccessibility<Kokkos::HostSpace, typename DeviceType::memory_space>::accessible;          \
  constexpr int A_ = gpu_ ? 32 : 1, P_ = MP_PW, ZR_ = ZN + 2 * MP_PW;                                          \
  const int tr_ = team.team_rank(), lane_ = tr_ % A_, wi_ = tr_ / A_;                                          \
  const int warp_ = wi_ % P_, sub_ = wi_ / P_, S_ = gpu_ ? team.team_size() / (32 * P_) : 1;                   \
  const int iraw_ = (team.league_rank() * S_ + sub_) * A_ + lane_;                                             \
  const int ii = iraw_ < inum_step ? iraw_ : inum_step - 1;                                                    \
  MIRAP_FLOAT *const sc_ = (MIRAP_FLOAT *) team.team_scratch(0).get_shmem(                                     \
      sizeof(MIRAP_FLOAT) * (gpu_ ? (size_t) 32 * S_ * ZR_ : (size_t) ZR_ + ZN));                              \
  MIRAP_FLOAT *const zs_ = sc_ + sub_ * A_ * ZR_ + lane_;                                                      \
  MIRAP_FLOAT *const zb_ = gpu_ ? zs_ : sc_ + ZR_;                                                             \
  const int w0_ = gpu_ ? warp_ : 0, w1_ = gpu_ ? warp_ + 1 : P_;                                               \
  (void) S_; (void) zb_;
#define ZS(k) zs_[(k) * A_]
#define ZB(k) zb_[(k) * A_]
#define MIRAP_GENW_FOR for (int w_ = w0_; w_ < w1_; w_++)
#define MIRAP_GENW_SYNC() team.team_barrier()
#if defined(__CUDA_ARCH__)
#define MIRAP_WBAR() __syncwarp()
#define MIRAP_GENW_BAR() asm volatile("bar.sync 15, %0;" ::"r"(team.team_size()) : "memory")
#define MIRAP_PSYNC()                                                                                          \
  do {                                                                                                         \
    if (S_ > 1) asm volatile("bar.sync %0, %1;" ::"r"(warp_ + 1), "r"(32 * S_) : "memory");                   \
  } while (0)
#else
#define MIRAP_WBAR() ((void) 0)
#define MIRAP_GENW_BAR() ((void) 0)
#define MIRAP_PSYNC() ((void) 0)
#endif
#endif

#if MIRAP_PART == 0
template <class DeviceType>
template <int G>
KOKKOS_INLINE_FUNCTION void PairMIRAPKokkos<DeviceType>::operator()(TagMIRAPMPGenFwd<G>, const int &ii) const
{
#define MIRAP_QSTORE(f, v) d_q(ii, f) = (v)
#define MIRAP_GEN_SYNC() ((void) 0)
  if constexpr (G == 1) {
#ifdef MIRAP_GEN_MP1
#include "mirap_gen_mp1_fwd.inc"
#endif
  } else if constexpr (G == 2) {
#ifdef MIRAP_GEN_MP2
#include "mirap_gen_mp2_fwd.inc"
#endif
  } else {
#ifdef MIRAP_GEN_MP3
#include "mirap_gen_mp3_fwd.inc"
#endif
  }
#undef MIRAP_GEN_SYNC
#undef MIRAP_QSTORE
  (void) ii;
}

template <class DeviceType>
template <int G>
KOKKOS_INLINE_FUNCTION void PairMIRAPKokkos<DeviceType>::operator()(TagMIRAPMPGenFwdW<G>,
                                                                   const team_member &team) const
{
#define MIRAP_QSTORE(f, v) d_q(ii, f) = (v)
  if constexpr (G == 1) {
#ifdef MIRAP_GEN_MP1
    MIRAP_MPW_HEAD(MIRAP_GEN_MP1_Z)
#include "mirap_gen_mp1_fwdw.inc"
#endif
  } else if constexpr (G == 2) {
#ifdef MIRAP_GEN_MP2
    MIRAP_MPW_HEAD(MIRAP_GEN_MP2_Z)
#include "mirap_gen_mp2_fwdw.inc"
#endif
  } else {
#ifdef MIRAP_GEN_MP3
    MIRAP_MPW_HEAD(MIRAP_GEN_MP3_Z)
#include "mirap_gen_mp3_fwdw.inc"
#endif
  }
#undef MIRAP_QSTORE
  (void) team;
}

#else
template <class DeviceType>
template <int G>
KOKKOS_INLINE_FUNCTION void PairMIRAPKokkos<DeviceType>::operator()(TagMIRAPMPGenBwd<G>, const int &ii) const
{
#define MIRAP_GEN_SYNC() ((void) 0)
  if constexpr (G == 1) {
#ifdef MIRAP_GEN_MP1
#include "mirap_gen_mp1_bwd.inc"
#endif
  } else if constexpr (G == 2) {
#ifdef MIRAP_GEN_MP2
#include "mirap_gen_mp2_bwd.inc"
#endif
  } else {
#ifdef MIRAP_GEN_MP3
#include "mirap_gen_mp3_bwd.inc"
#endif
  }
#undef MIRAP_GEN_SYNC
  (void) ii;
}

template <class DeviceType>
template <int G>
KOKKOS_INLINE_FUNCTION void PairMIRAPKokkos<DeviceType>::operator()(TagMIRAPMPGenBwdW<G>,
                                                                   const team_member &team) const
{
#define TS(p) zs_[(ZN_ + (p)) * A_]
  if constexpr (G == 1) {
#ifdef MIRAP_GEN_MP1
    constexpr int ZN_ = MIRAP_GEN_MP1_Z;
    MIRAP_MPW_HEAD(MIRAP_GEN_MP1_Z)
#include "mirap_gen_mp1_bwdw.inc"
#endif
  } else if constexpr (G == 2) {
#ifdef MIRAP_GEN_MP2
    constexpr int ZN_ = MIRAP_GEN_MP2_Z;
    MIRAP_MPW_HEAD(MIRAP_GEN_MP2_Z)
#include "mirap_gen_mp2_bwdw.inc"
#endif
  } else {
#ifdef MIRAP_GEN_MP3
    constexpr int ZN_ = MIRAP_GEN_MP3_Z;
    MIRAP_MPW_HEAD(MIRAP_GEN_MP3_Z)
#include "mirap_gen_mp3_bwdw.inc"
#endif
  }
#undef TS
  (void) team;
}

#endif

#if defined(MIRAP_GEN_MP1) || defined(MIRAP_GEN_MP2) || defined(MIRAP_GEN_MP3)
#undef MIRAP_MPW_HEAD
#undef ZS
#undef ZB
#undef MIRAP_GENW_FOR
#undef MIRAP_GENW_SYNC
#undef MIRAP_WBAR
#undef MIRAP_GENW_BAR
#undef MIRAP_PSYNC
#endif

template <class DeviceType>
template <class TAG, int NT, int MB>
bool PairMIRAPKokkos<DeviceType>::launch_mp_genw_lb(int league, int ts, size_t scr, bool last)
{
  Kokkos::TeamPolicy<DeviceType, TAG, Kokkos::LaunchBounds<NT, MB>> pol(league, ts, 1);
  pol.set_scratch_size(0, Kokkos::PerTeam(scr));
  const size_t smax = Kokkos::TeamPolicy<DeviceType>::scratch_size_max(0);
  const int tmax = scr > smax ? 0 : pol.team_size_max(*this, Kokkos::ParallelForTag());
  if (scr > smax || tmax < ts) {
    if (last && genw_said < 4 && comm->me == 0) {
      if (scr > smax)
        utils::logmesg(lmp, "mirap/kk: message readout: partitioned teams of {} threads need {} B of shared "
                            "memory, at most {} B a team on this GPU: a thread per atom\n", ts, scr, smax);
      else
        utils::logmesg(lmp, "mirap/kk: message readout: partitioned teams of {} threads with {} B of shared "
                            "memory do not fit this GPU (at most {} threads): a thread per atom\n", ts, scr, tmax);
    }
    if (last) genw_said++;
    return false;
  }
  Kokkos::parallel_for(pol, *this);
  return true;
}

// the partitioned readout of a message layer (Z entries): sub-teams of 32 atoms, as
// launch_genw; false when no team size fits the GPU's scratch
template <class DeviceType>
template <class TAG>
bool PairMIRAPKokkos<DeviceType>::launch_mp_genw(int inum, int S, int Z)
{
  constexpr int P = MP_PW;
  if constexpr (on_host) {
    Kokkos::TeamPolicy<DeviceType, TAG> pol(inum, 1, 1);
    pol.set_scratch_size(0, Kokkos::PerTeam(sizeof(MIRAP_FLOAT) * (2 * Z + 2 * P)));
    Kokkos::parallel_for(pol, *this);
    return true;
  } else if constexpr (on_hip) {
    (void) inum; (void) S; (void) Z;     // (NVIDIA only: mp_genw is 0 on AMD GPUs; not compiled there)
    return false;
  } else {
  auto scr_of = [&](int s) { return sizeof(MIRAP_FLOAT) * 32 * s * (Z + 2 * P); };
  auto league = [&](int s) { return (inum + 32 * s - 1) / (32 * s); };
  if constexpr (128 * P <= 1024)
    if (S >= 4 && launch_mp_genw_lb<TAG, 128 * P, 8 / P>(league(4), 128 * P, scr_of(4))) return true;
  // (GPUs whose shared memory holds fewer teams than the launch bound asks for fall through)
  if (S < 2) return false;
  if (launch_mp_genw_lb<TAG, 64 * P, 16 / P>(league(2), 64 * P, scr_of(2))) return true;
  return launch_mp_genw_lb<TAG, 64 * P, 8 / P>(league(2), 64 * P, scr_of(2), true);
  }
}

// the generated readout G of the running layer: partitioned teams (mp_genw) or a thread per atom
template <class DeviceType>
void PairMIRAPKokkos<DeviceType>::mp_gen_readout(int g, std::integral_constant<bool, MIRAP_PART == 1>, int inum)
{
  const int Z = ml.Z_size;
  auto run = [&](auto gc) {
    constexpr int G = decltype(gc)::value;
#if MIRAP_PART == 0
    if ((mp_genw & 1) && launch_mp_genw<TagMIRAPMPGenFwdW<G>>(inum, genw_s_fwd, Z)) return;
    Kokkos::parallel_for(Kokkos::RangePolicy<DeviceType, TagMIRAPMPGenFwd<G>>(0, inum), *this);
#else
    if ((mp_genw & 2) && launch_mp_genw<TagMIRAPMPGenBwdW<G>>(inum, genw_s_bwd, Z)) return;
    Kokkos::parallel_for(Kokkos::RangePolicy<DeviceType, TagMIRAPMPGenBwd<G>>(0, inum), *this);
#endif
  };
  (void) Z;
#ifdef MIRAP_GEN_MP1
  if (g == 1) run(std::integral_constant<int, 1>{});
#endif
#ifdef MIRAP_GEN_MP2
  if (g == 2) run(std::integral_constant<int, 2>{});
#endif
#ifdef MIRAP_GEN_MP3
  if (g == 3) run(std::integral_constant<int, 3>{});
#endif
  (void) run;
}

namespace LAMMPS_NS {
template void PairMIRAPKokkos<LMPDeviceType>::mp_gen_readout(int, std::integral_constant<bool, MIRAP_PART == 1>, int);
// (a GPU build: none for LMPHostType, see gen_built)
}  // namespace LAMMPS_NS
