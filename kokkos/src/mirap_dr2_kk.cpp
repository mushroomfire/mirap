/* ----------------------------------------------------------------------
   Copyright 2025 Yongchao Wu
   This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
   If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

   The kernels of the architecture-independent readout (mirap_dr2_kk.h), in
   their own translation unit.
------------------------------------------------------------------------- */

#include "pair_mirap_kokkos.h"

#include "mirap_dr2_kk.h"

namespace MIRAPKK_dr2 {

template <class DeviceType, class TAG, int B>
void run(const Readout<DeviceType> &r, int league, int ts, size_t scr, size_t scr1)
{
  constexpr int A = Readout<DeviceType>::A;
  Kokkos::TeamPolicy<DeviceType, TAG, Kokkos::LaunchBounds<A * P, B>> pol(league, ts, 1);
  pol.set_scratch_size(0, Kokkos::PerTeam(scr));
  if (scr1) pol.set_scratch_size(1, Kokkos::PerTeam(scr1));
  Kokkos::parallel_for(std::is_same_v<TAG, TagFwd> ? "mirap:dr2_fwd" : "mirap:dr2_bwd", pol, r);
}

// 256-thread teams; registers capped for three teams per SM (two for the backward of a wide readout, Z > 256),
// fewer when that many teams' scratch does not fit an SM (Kokkos sizes the team for the launch bound's teams per SM)
template <class DeviceType> void launch(const Readout<DeviceType> &r, bool bwd, int lb)
{
  constexpr int A = Readout<DeviceType>::A;
  const int league = (r.n + A - 1) / A, ts = A == 1 ? 1 : A * P;
  const size_t scr = sizeof(MIRAP_FLOAT) * scratch_elems(r.S, bwd, A);
  const size_t scr1 = bwd ? sizeof(MIRAP_FLOAT) * scratch1_elems(r.S, A) : 0;
  int b = bwd ? (lb ? lb : r.S.Z > 256 ? 2 : 3) : 3;
  while (b > 1 && !teams_fit<DeviceType>(b, scr)) b--;
  if (bwd) {
    if (b == 3) run<DeviceType, TagBwd, 3>(r, league, ts, scr, scr1);
    else if (b == 2) run<DeviceType, TagBwd, 2>(r, league, ts, scr, scr1);
    else run<DeviceType, TagBwd, 1>(r, league, ts, scr, scr1);
  } else {
    if (b == 3) run<DeviceType, TagFwd, 3>(r, league, ts, scr, 0);
    else if (b == 2) run<DeviceType, TagFwd, 2>(r, league, ts, scr, 0);
    else run<DeviceType, TagFwd, 1>(r, league, ts, scr, 0);
  }
}

template void launch<LMPDeviceType>(const Readout<LMPDeviceType> &, bool, int);
#ifdef LMP_KOKKOS_GPU
template void launch<LMPHostType>(const Readout<LMPHostType> &, bool, int);
#endif

}  // namespace MIRAPKK_dr2
