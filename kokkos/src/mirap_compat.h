/* -*- c++ -*- ----------------------------------------------------------
   Copyright 2025 Yongchao Wu
   This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
   If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

   LAMMPS/Kokkos type names that changed on 2 Sep 2026 (X_FLOAT / F_FLOAT /
   E_FLOAT merged into KK_FLOAT and KK_ACC_FLOAT, views renamed, per-atom
   accumulators became TransformViews). The version is detected by whether
   ArrayTypes has t_kkfloat_1d_3; every name is dependent so only the
   matching specialisation is parsed.
------------------------------------------------------------------------- */

#ifndef LMP_MIRAP_COMPAT_H
#define LMP_MIRAP_COMPAT_H

#include "kokkos_base.h"
#include "kokkos_type.h"

#include <type_traits>

namespace LAMMPS_NS {
namespace mirapkk {

template <class> struct device_arraytypes { using type = ArrayTypes<LMPDeviceType>; };

template <class AT, class = void> struct unified_floats : std::false_type {};
template <class AT>
struct unified_floats<AT, std::void_t<typename AT::t_kkfloat_1d_3>> : std::true_type {};

template <class DeviceType, bool Unified> struct kk_types;

template <class DeviceType> struct kk_types<DeviceType, true> {    // 2 Sep 2026 and later
  using AT = ArrayTypes<DeviceType>;
  using DAT = typename device_arraytypes<DeviceType>::type;
  using value_type = typename AT::t_kkfloat_1d::value_type;
  using t_x_rr = typename AT::t_kkfloat_1d_3_randomread;
  using t_f = typename AT::t_kkfloat_1d_3;
  using t_eatom = typename AT::t_kkacc_1d;
  using k_eatom_type = typename DAT::ttransform_kkacc_1d;
};

template <class DeviceType> struct kk_types<DeviceType, false> {   // 22 Jul 2025
  using AT = ArrayTypes<DeviceType>;
  using DAT = typename device_arraytypes<DeviceType>::type;
  using value_type = typename AT::t_x_array::value_type;
  using t_x_rr = typename AT::t_x_array_randomread;
  using t_f = typename AT::t_f_array;
  using t_eatom = typename AT::t_efloat_1d;
  using k_eatom_type = typename DAT::tdual_efloat_1d;
};

template <class DeviceType>
using types = kk_types<DeviceType, unified_floats<ArrayTypes<LMPDeviceType>>::value>;

// sync<LMPHostType>() targets the Kokkos host mirror of a TransformView, not
// the double * LAMMPS reads; sync_host() is right for both view kinds
template <class View> inline void sync_to_host(View &v) { v.sync_host(); }

// the buffer type of KokkosBase's pair communication: DAT::tdual_xfloat_1d in older
// LAMMPS versions, DAT::tdual_double_1d in newer ones (renamed separately from the
// float types above), detected from the signature of pack_reverse_comm_kokkos
template <class B, class D = ArrayTypes<LMPDeviceType>, class = void> struct comm_buf {
  using type = typename D::tdual_xfloat_1d;
};
template <class B, class D>
struct comm_buf<B, D,
                std::enable_if_t<std::is_same<decltype(&B::pack_reverse_comm_kokkos),
                                              int (B::*)(int, int, typename D::tdual_double_1d &)>::value>> {
  using type = typename D::tdual_double_1d;
};
using comm_buf_t = typename comm_buf<KokkosBase>::type;

}    // namespace mirapkk
}    // namespace LAMMPS_NS

#endif
