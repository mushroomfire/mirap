/* ----------------------------------------------------------------------
   Copyright 2025 Yongchao Wu
   This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
   If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

   pair_style mirap/kk: the generated readout of one slot (tools/gen_atom.py:
   mirap_gen<N>.h and mirap_gen<N>_{fwd,bwd,fwdw,bwdw}.inc), compiled in two
   translation units, pair_mirap_kokkos_gen<N>.cpp (the forward) and
   pair_mirap_kokkos_gen<N>_bwd.cpp, which set MIRAP_SLOT = N and MIRAP_PART = 0 / 1
   (all compile in parallel; an empty slot compiles to nothing).

   Straight-line code, every index a compile-time constant, the per-atom state
   in named locals: thread per atom (TagMIRAPGenFwd / Bwd) and the
   warp-partitioned team version (TagMIRAPGenFwdW / BwdW). On GPUs a team of
   the latter is S sub-teams of 32 atoms (one per lane) and P warps; each warp
   runs its own part of the straight-line code (switch on its index w_), with
   the sub-team's Z rows, the backward's adjoints and partial sums in team
   scratch [entry][lane]. The code's barriers: MIRAP_GENW_SYNC() the team
   (uniform), MIRAP_GENW_BAR() all threads of the team from inside the warps'
   parts (a named barrier with a count), MIRAP_PSYNC() the warps of one part in
   the sub-teams (lockstep in the instruction cache), MIRAP_WBAR() between
   features (__syncwarp: no load is moved across it). On the host a team is one
   atom and the warps' parts run one after the other (the backward's adjoints
   then in a separate block).
------------------------------------------------------------------------- */

#include "pair_mirap_kokkos.h"

#include "comm.h"
#include "utils.h"

#if MIRAP_SLOT == 1 && defined(MIRAP_GEN1)
#define MIRAP_S_P MIRAP_GEN1_P
#define MIRAP_S_Z MIRAP_GEN1_Z
#define MIRAP_S_FWD "mirap_gen1_fwd.inc"
#define MIRAP_S_BWD "mirap_gen1_bwd.inc"
#define MIRAP_S_FWDW "mirap_gen1_fwdw.inc"
#define MIRAP_S_BWDW "mirap_gen1_bwdw.inc"
#ifndef MIRAP_GEN1_QBAR
#error "mirap/kk: the generated readout of slot 1 predates MIRAP_QBAR: regenerate it with kokkos/tools/gen_atom.py"
#endif
#elif MIRAP_SLOT == 2 && defined(MIRAP_GEN2)
#define MIRAP_S_P MIRAP_GEN2_P
#define MIRAP_S_Z MIRAP_GEN2_Z
#define MIRAP_S_FWD "mirap_gen2_fwd.inc"
#define MIRAP_S_BWD "mirap_gen2_bwd.inc"
#define MIRAP_S_FWDW "mirap_gen2_fwdw.inc"
#define MIRAP_S_BWDW "mirap_gen2_bwdw.inc"
#ifndef MIRAP_GEN2_QBAR
#error "mirap/kk: the generated readout of slot 2 predates MIRAP_QBAR: regenerate it with kokkos/tools/gen_atom.py"
#endif
#elif MIRAP_SLOT == 3 && defined(MIRAP_GEN3)
#define MIRAP_S_P MIRAP_GEN3_P
#define MIRAP_S_Z MIRAP_GEN3_Z
#define MIRAP_S_FWD "mirap_gen3_fwd.inc"
#define MIRAP_S_BWD "mirap_gen3_bwd.inc"
#define MIRAP_S_FWDW "mirap_gen3_fwdw.inc"
#define MIRAP_S_BWDW "mirap_gen3_bwdw.inc"
#ifndef MIRAP_GEN3_QBAR
#error "mirap/kk: the generated readout of slot 3 predates MIRAP_QBAR: regenerate it with kokkos/tools/gen_atom.py"
#endif
#elif MIRAP_SLOT == 4 && defined(MIRAP_GEN4)
#define MIRAP_S_P MIRAP_GEN4_P
#define MIRAP_S_Z MIRAP_GEN4_Z
#define MIRAP_S_FWD "mirap_gen4_fwd.inc"
#define MIRAP_S_BWD "mirap_gen4_bwd.inc"
#define MIRAP_S_FWDW "mirap_gen4_fwdw.inc"
#define MIRAP_S_BWDW "mirap_gen4_bwdw.inc"
#ifndef MIRAP_GEN4_QBAR
#error "mirap/kk: the generated readout of slot 4 predates MIRAP_QBAR: regenerate it with kokkos/tools/gen_atom.py"
#endif
#elif MIRAP_SLOT == 5 && defined(MIRAP_GEN5)
#define MIRAP_S_P MIRAP_GEN5_P
#define MIRAP_S_Z MIRAP_GEN5_Z
#define MIRAP_S_FWD "mirap_gen5_fwd.inc"
#define MIRAP_S_BWD "mirap_gen5_bwd.inc"
#define MIRAP_S_FWDW "mirap_gen5_fwdw.inc"
#define MIRAP_S_BWDW "mirap_gen5_bwdw.inc"
#ifndef MIRAP_GEN5_QBAR
#error "mirap/kk: the generated readout of slot 5 predates MIRAP_QBAR: regenerate it with kokkos/tools/gen_atom.py"
#endif
#endif

#ifdef MIRAP_S_P

using namespace LAMMPS_NS;

// the warp-partitioned readout: S sub-teams of 32 atoms per team, MB teams per SM of the
// launch bound (the register cap: 64 at 1024 threads an SM, 128 at 512); the host: one atom per team
template <class DeviceType>
template <class TAG, int NT, int MB>
bool PairMIRAPKokkos<DeviceType>::launch_genw_lb(int league, int ts, size_t scr, bool last)
{
  Kokkos::TeamPolicy<DeviceType, TAG, Kokkos::LaunchBounds<NT, MB>> pol(league, ts, 1);
  pol.set_scratch_size(0, Kokkos::PerTeam(scr));
  const size_t smax = Kokkos::TeamPolicy<DeviceType>::scratch_size_max(0);
  const int tmax = scr > smax ? 0 : pol.team_size_max(*this, Kokkos::ParallelForTag());
  if (scr > smax || tmax < ts) {   // (the team's scratch does not fit this GPU)
    if (last && genw_said < 2 && comm->me == 0) {   // (the last try; the readout falls back)
      if (scr > smax)
        utils::logmesg(lmp, "mirap/kk: partitioned readout: teams of {} threads need {} B of shared memory, at "
                            "most {} B a team on this GPU: a thread per atom\n", ts, scr, smax);
      else
        utils::logmesg(lmp, "mirap/kk: partitioned readout: teams of {} threads with {} B of shared memory do not "
                            "fit this GPU (at most {} threads): a thread per atom\n", ts, scr, tmax);
    }
    if (last) genw_said++;
    return false;
  }
  Kokkos::parallel_for(pol, *this);
  return true;
}

// P warps, Z entries per atom; false: no team size fits the GPU's scratch
template <class DeviceType>
template <class TAG, int P, int Z>
bool PairMIRAPKokkos<DeviceType>::launch_genw(int inum, int S)
{
  if constexpr (on_host) {
    Kokkos::TeamPolicy<DeviceType, TAG> pol(inum, 1, 1);
    pol.set_scratch_size(0, Kokkos::PerTeam(sizeof(MIRAP_FLOAT) * (2 * Z + 2 * P)));
    Kokkos::parallel_for(pol, *this);
    return true;
  } else if constexpr (on_hip) {
    (void) inum; (void) S;     // (NVIDIA only: gen_w is 0 on AMD GPUs)
    return false;
  } else {
  // four sub-teams (one 1024-thread team an SM for 8 warps), then two (two 512-thread teams an
  // SM): the largest whose scratch fits the GPU; then two at one team an SM, at 128 registers
  // (wide readouts on GPUs of 96 KB of shared memory an SM); else a thread per atom
  auto scr_of = [&](int s) { return sizeof(MIRAP_FLOAT) * 32 * s * (Z + 2 * P); };
  auto league = [&](int s) { return (inum + 32 * s - 1) / (32 * s); };
  if constexpr (128 * P <= 1024)
    if (S >= 4 && launch_genw_lb<TAG, 128 * P, 8 / P>(league(4), 128 * P, scr_of(4))) return true;
  if (S < 2) return false;
  if (launch_genw_lb<TAG, 64 * P, 16 / P>(league(2), 64 * P, scr_of(2))) return true;
  return launch_genw_lb<TAG, 64 * P, 8 / P>(league(2), 64 * P, scr_of(2), true);
  }
}

#if MIRAP_PART == 0
template <class DeviceType>
KOKKOS_FUNCTION void PairMIRAPKokkos<DeviceType>::operator()(TagMIRAPGenFwd<MIRAP_SLOT>, const int &ii) const
{
#define MIRAP_QSTORE(f, v) d_q(ii, f) = (v)
#define MIRAP_GEN_SYNC() ((void) 0)
#include MIRAP_S_FWD
#undef MIRAP_GEN_SYNC
#undef MIRAP_QSTORE
}
#else
template <class DeviceType>
KOKKOS_FUNCTION void PairMIRAPKokkos<DeviceType>::operator()(TagMIRAPGenBwd<MIRAP_SLOT>, const int &ii) const
{
#define MIRAP_GEN_SYNC() ((void) 0)
#include MIRAP_S_BWD
#undef MIRAP_GEN_SYNC
}
#endif

#define MIRAP_GENW_HEAD                                                                                        \
  constexpr bool gpu_ =                                                                                        \
      !Kokkos::SpaceAccessibility<Kokkos::HostSpace, typename DeviceType::memory_space>::accessible;          \
  constexpr int A_ = gpu_ ? 32 : 1, P_ = MIRAP_S_P, ZR_ = MIRAP_S_Z + 2 * MIRAP_S_P;                           \
  const int tr_ = team.team_rank(), lane_ = tr_ % A_, wi_ = tr_ / A_;                                          \
  const int warp_ = wi_ % P_, sub_ = wi_ / P_, S_ = gpu_ ? team.team_size() / (32 * P_) : 1;                   \
  const int iraw_ = (team.league_rank() * S_ + sub_) * A_ + lane_;                                             \
  const int ii = iraw_ < inum_step ? iraw_ : inum_step - 1;                                                    \
  MIRAP_FLOAT *const sc_ = (MIRAP_FLOAT *) team.team_scratch(0).get_shmem(                                     \
      sizeof(MIRAP_FLOAT) * (gpu_ ? (size_t) 32 * S_ * ZR_ : (size_t) ZR_ + MIRAP_S_Z));                       \
  MIRAP_FLOAT *const zs_ = sc_ + sub_ * A_ * ZR_ + lane_;                                                      \
  MIRAP_FLOAT *const zb_ = gpu_ ? zs_ : sc_ + ZR_;                                                             \
  const int w0_ = gpu_ ? warp_ : 0, w1_ = gpu_ ? warp_ + 1 : P_;                                               \
  (void) S_; (void) zb_;
#define ZS(k) zs_[(k) * A_]
#define ZB(k) zb_[(k) * A_]
#define TS(p) zs_[(MIRAP_S_Z + (p)) * A_]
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

#if MIRAP_PART == 0
template <class DeviceType>
KOKKOS_FUNCTION void PairMIRAPKokkos<DeviceType>::operator()(TagMIRAPGenFwdW<MIRAP_SLOT>,
                                                            const team_member &team) const
{
  MIRAP_GENW_HEAD
#define MIRAP_QSTORE(f, v) d_q(ii, f) = (v)
#include MIRAP_S_FWDW
#undef MIRAP_QSTORE
}
#else
template <class DeviceType>
KOKKOS_FUNCTION void PairMIRAPKokkos<DeviceType>::operator()(TagMIRAPGenBwdW<MIRAP_SLOT>,
                                                            const team_member &team) const
{
  MIRAP_GENW_HEAD
#include MIRAP_S_BWDW
}
#endif

#undef MIRAP_GENW_HEAD
#undef ZS
#undef ZB
#undef TS
#undef MIRAP_GENW_FOR
#undef MIRAP_GENW_SYNC
#undef MIRAP_WBAR
#undef MIRAP_GENW_BAR
#undef MIRAP_PSYNC

// forward: q^ of the atoms of the list in d_q (from d_raw); backward: the adjoints of the raw
// moments in d_abar (from d_qbar)
template <class DeviceType>
void PairMIRAPKokkos<DeviceType>::gen_readout(std::integral_constant<int, MIRAP_SLOT>,
                                              std::integral_constant<bool, MIRAP_PART == 1>, int inum)
{
#if MIRAP_PART == 0
  if ((gen_w & 1) && launch_genw<TagMIRAPGenFwdW<MIRAP_SLOT>, MIRAP_S_P, MIRAP_S_Z>(inum, genw_s_fwd)) return;
  launch_gen<TagMIRAPGenFwd<MIRAP_SLOT>>(inum, 0);
#else
  if ((gen_w & 2) && launch_genw<TagMIRAPGenBwdW<MIRAP_SLOT>, MIRAP_S_P, MIRAP_S_Z>(inum, genw_s_bwd)) return;
  if constexpr (on_hip) launch_gen<TagMIRAPGenBwd<MIRAP_SLOT>>(inum, gen_lb_bwd);
  else launch_gen<TagMIRAPGenBwd<MIRAP_SLOT>, 4>(inum, gen_lb_bwd);     // (min blocks per SM)
#endif
}

namespace LAMMPS_NS {
template void PairMIRAPKokkos<LMPDeviceType>::gen_readout(std::integral_constant<int, MIRAP_SLOT>,
                                                          std::integral_constant<bool, MIRAP_PART == 1>, int);
// (a GPU build: none for LMPHostType, see gen_built)
}  // namespace LAMMPS_NS

#endif
