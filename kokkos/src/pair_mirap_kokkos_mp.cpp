/* ----------------------------------------------------------------------
   Copyright 2025 Yongchao Wu
   This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
   If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

   pair_style mirap/kk: the message-passing layers of MIRAP-MP models
   (mirap/mp.py, see mirap.export). The math mirrors
   mirap.export._message_layer.

   Per step, after the layer-1 readout has written q^ into the first D
   columns of the fitting net's input d_q, for each layer t:
     h      = F(x) for the owned atoms (x: the first d_in columns of d_q):
              GEMM, bias + silu, GEMM -> h(i, c)
     forward communication of h to the ghosts (one cutoff of ghosts suffices:
              every h_j comes from j's owner)
     A_i    = s_i^-1 sum_j Phi_c(r_ij) Y_lm(r^_ij) h_j[c] over the full list
     m^_i   = (Readout(A_i) - m_mean) * m_inv_std -> d_q columns qoff..
   then the fitting net on all of d_q, and backwards (last layer first):
     readout backward: dE/dm^ (d_qbar columns qoff..) -> dE/dA (raw moments)
     pair backward: pair forces (F_i += g, F_j -= g, atomics) and
              dE/dh_j[c] += dE/de_ijc Phi_c (atomics, ghosts included)
     reverse communication of the ghosts' dE/dh to their owners
     feature net backward: d_qbar columns 0..d_in += dE/dh dh/dx (GEMMs)
   The layer-1 readout backward then reads the complete dE/dq^.
------------------------------------------------------------------------- */

#include "pair_mirap_kokkos.h"
#include "mirap_dr2_kk.h"
// the generated readouts of the message layers (tools/gen_atom.py): 1 and 2 of a build's
// MIRAP_GEN_DIR, 3 the message layer of the XL tier (kokkos/src, every build)
#if __has_include("mirap_gen_mp1.h")
#include "mirap_gen_mp1.h"
#endif
#if __has_include("mirap_gen_mp2.h")
#include "mirap_gen_mp2.h"
#endif
#if __has_include("mirap_gen_mp3.h")
#include "mirap_gen_mp3.h"
#endif
#if (defined(MIRAP_GEN_MP1) && !defined(MIRAP_GEN_MP1_QBAR)) || \
    (defined(MIRAP_GEN_MP2) && !defined(MIRAP_GEN_MP2_QBAR)) || \
    (defined(MIRAP_GEN_MP3) && !defined(MIRAP_GEN_MP3_QBAR))
#error "mirap/kk: a generated message readout predates MIRAP_QBAR: regenerate it with kokkos/tools/gen_atom.py"
#endif

#include "atom_kokkos.h"
#include "comm.h"
#include "error.h"
#include "utils.h"

#include <cmath>
#include <cstdlib>
#include <limits>
#include <string>
#include <vector>

using namespace LAMMPS_NS;
using namespace MIRAPKK_limits;

namespace {
constexpr double MP_PI = 3.14159265358979323846;

// cosine envelope chi(r) and dchi/dr, as mirap.radial.envelope
KOKKOS_INLINE_FUNCTION void mp_envelope(const MIRAP_FLOAT r, const MIRAP_FLOAT rc, MIRAP_FLOAT &chi, MIRAP_FLOAT &dchi)
{
  if (r >= rc) {
    chi = 0;
    dchi = 0;
    return;
  }
  const MIRAP_FLOAT x = r / rc;
  const MIRAP_FLOAT a = MIRAP_FLOAT(MP_PI) * x;
  chi = MIRAP_FLOAT(0.5) * Kokkos::cos(a) + MIRAP_FLOAT(0.5);
  dchi = -MIRAP_FLOAT(0.5 * MP_PI) * Kokkos::sin(a) / rc;
}

// f_k = (T_k(y) + 1) / 2, y = 2 (r/rc - 1)^2 - 1, and d f_k / d r
KOKKOS_INLINE_FUNCTION void mp_basis(const MIRAP_FLOAT r, const MIRAP_FLOAT rc, const int nk, MIRAP_FLOAT *fk,
                                     MIRAP_FLOAT *dfk)
{
  const MIRAP_FLOAT t = r / rc - MIRAP_FLOAT(1);
  const MIRAP_FLOAT y = MIRAP_FLOAT(2) * t * t - MIRAP_FLOAT(1);
  const MIRAP_FLOAT dy = MIRAP_FLOAT(4) * t / rc;
  MIRAP_FLOAT tm = 1, tc = y, dm = 0, dc = 1;
  fk[0] = 1;
  dfk[0] = 0;
  if (nk > 1) {
    fk[1] = MIRAP_FLOAT(0.5) * (y + MIRAP_FLOAT(1));
    dfk[1] = MIRAP_FLOAT(0.5) * dy;
  }
  for (int k = 2; k < nk; k++) {
    const MIRAP_FLOAT tn = MIRAP_FLOAT(2) * y * tc - tm;
    const MIRAP_FLOAT dn = MIRAP_FLOAT(2) * tc + MIRAP_FLOAT(2) * y * dc - dm;
    fk[k] = MIRAP_FLOAT(0.5) * (tn + MIRAP_FLOAT(1));
    dfk[k] = MIRAP_FLOAT(0.5) * dn * dy;
    tm = tc; tc = tn; dm = dc; dc = dn;
  }
}

// the same, written straight to the staged pair records of the GPU pair kernels (no local
// arrays); DERIV false: f_k only
template <bool DERIV>
KOKKOS_INLINE_FUNCTION void mp_basis_to(const MIRAP_FLOAT r, const MIRAP_FLOAT rc, const int nk, MIRAP_FLOAT *fk,
                                        MIRAP_FLOAT *dfk)
{
  const MIRAP_FLOAT t = r / rc - MIRAP_FLOAT(1);
  const MIRAP_FLOAT y = MIRAP_FLOAT(2) * t * t - MIRAP_FLOAT(1);
  const MIRAP_FLOAT dy = MIRAP_FLOAT(4) * t / rc;
  MIRAP_FLOAT tm = 1, tc = y, dm = 0, dc = 1;
  fk[0] = 1;
  if constexpr (DERIV) dfk[0] = 0;
  if (nk > 1) {
    fk[1] = MIRAP_FLOAT(0.5) * (y + MIRAP_FLOAT(1));
    if constexpr (DERIV) dfk[1] = MIRAP_FLOAT(0.5) * dy;
  }
  for (int k = 2; k < nk; k++) {
    const MIRAP_FLOAT tn = MIRAP_FLOAT(2) * y * tc - tm;
    fk[k] = MIRAP_FLOAT(0.5) * (tn + MIRAP_FLOAT(1));
    if constexpr (DERIV) {
      const MIRAP_FLOAT dn = MIRAP_FLOAT(2) * tc + MIRAP_FLOAT(2) * y * dc - dm;
      dfk[k] = MIRAP_FLOAT(0.5) * dn * dy;
      dm = dc; dc = dn;
    }
    tm = tc; tc = tn;
  }
  (void) dfk; (void) dm; (void) dc;
}

// pair records of the GPU pair kernels in team scratch. TB (the radial functions from the spline
// tables): a multiple of 4 floats, the harmonics as 128-bit words read once per pair (forward: Y_lm
// in groups of 4 from word 4; backward: (dY_x, dY_y, dY_z, Y) per harmonic from word 8), written
// with 128-bit stores (conflict-free: 8 lanes per phase at a 16-byte offset each). Else an odd
// number of floats (no bank conflicts when the lanes write their records word by word)
KOKKOS_INLINE_FUNCTION int mp_rec_fwd(const int KM, const int NY, const int TB)
{
  return TB ? 4 + 4 * ((NY - 1 + 3) / 4) : (3 + KM + (NY - 1)) | 1;
}
KOKKOS_INLINE_FUNCTION int mp_rec_bwd(const int KM, const int NY, const int TB)
{
  return TB ? 8 + 4 * (NY - 1) : (8 + 2 * KM + 4 * (NY - 1)) | 1;
}

// Schmidt-normalised real harmonics of the unit vector u, degrees 0..L (as
// mirap.harmonics); dY (optional): gradients of the polynomials in u (the
// caller projects them onto the tangent plane)
KOKKOS_INLINE_FUNCTION void mp_harmonics(const int L, const MIRAP_FLOAT ux, const MIRAP_FLOAT uy, const MIRAP_FLOAT uz,
                                         MIRAP_FLOAT *Y, MIRAP_FLOAT *dY)
{
  constexpr int ML = MIRAPKK::MAX_L;
  MIRAP_FLOAT cm[ML + 1], sm[ML + 1], cx[ML + 1], cy[ML + 1], sx[ML + 1], sy[ML + 1];
  cm[0] = 1; sm[0] = 0; cx[0] = cy[0] = sx[0] = sy[0] = 0;
  for (int m = 0; m < L; m++) {
    cm[m + 1] = ux * cm[m] - uy * sm[m];
    sm[m + 1] = ux * sm[m] + uy * cm[m];
    cx[m + 1] = cm[m] + ux * cx[m] - uy * sx[m];
    cy[m + 1] = ux * cy[m] - sm[m] - uy * sy[m];
    sx[m + 1] = sm[m] + ux * sx[m] + uy * cx[m];
    sy[m + 1] = ux * sy[m] + cm[m] + uy * cy[m];
  }
  for (int m = 0; m <= L; m++) {
    MIRAP_FLOAT dfact = 1;
    for (int k = 1; k < 2 * m; k += 2) dfact *= MIRAP_FLOAT(k);
    MIRAP_FLOAT qp = dfact, dqp = 0, qp2 = 0, dqp2 = 0;
    for (int l = m; l <= L; l++) {
      MIRAP_FLOAT q, dq;
      if (l == m) { q = qp; dq = dqp; }
      else if (l == m + 1) { q = MIRAP_FLOAT(2 * m + 1) * uz * qp; dq = MIRAP_FLOAT(2 * m + 1) * (qp + uz * dqp); }
      else {
        q = (MIRAP_FLOAT(2 * l - 1) * uz * qp - MIRAP_FLOAT(l + m - 1) * qp2) / MIRAP_FLOAT(l - m);
        dq = (MIRAP_FLOAT(2 * l - 1) * (qp + uz * dqp) - MIRAP_FLOAT(l + m - 1) * dqp2) / MIRAP_FLOAT(l - m);
      }
      if (l > m) { qp2 = qp; dqp2 = dqp; qp = q; dqp = dq; }
      MIRAP_FLOAT ratio = 1;
      for (int k = l - m + 1; k <= l + m; k++) ratio /= MIRAP_FLOAT(k);
      const MIRAP_FLOAT nrm = Kokkos::sqrt((m == 0 ? MIRAP_FLOAT(1) : MIRAP_FLOAT(2)) * ratio);
      const int ic = l * l + l + m;
      Y[ic] = nrm * q * cm[m];
      if (dY) {
        dY[3 * ic] = nrm * q * cx[m];
        dY[3 * ic + 1] = nrm * q * cy[m];
        dY[3 * ic + 2] = nrm * dq * cm[m];
      }
      if (m > 0) {
        const int is = l * l + l - m;
        Y[is] = nrm * q * sm[m];
        if (dY) {
          dY[3 * is] = nrm * q * sx[m];
          dY[3 * is + 1] = nrm * q * sy[m];
          dY[3 * is + 2] = nrm * dq * sm[m];
        }
      }
    }
  }
}

KOKKOS_INLINE_FUNCTION MIRAP_FLOAT mp_sigmoid(const MIRAP_FLOAT z)
{
  return MIRAP_FLOAT(1) / (MIRAP_FLOAT(1) + Kokkos::exp(-z));
}

// lanes of the GPU pair kernels' teams: one warp (CUDA) or wavefront (HIP)
#if defined(KOKKOS_ENABLE_HIP)
constexpr int MP_VL = 64;
#else
constexpr int MP_VL = 32;
#endif
// launch bound of the pair kernels: on AMD GPUs at least 2 wavefronts per SIMD, 256 registers (HIP compiles
// an unbounded kernel for 1024-thread blocks: 128 registers, which the pair kernels spill); none elsewhere
#if defined(KOKKOS_ENABLE_HIP)
using MPPairLB = Kokkos::LaunchBounds<MP_VL, 2>;
#else
using MPPairLB = Kokkos::LaunchBounds<>;
#endif

// lane shuffles of a team that is one warp / wavefront (the GPU pair kernels; never run on host
// backends, where they are identities)
KOKKOS_INLINE_FUNCTION MIRAP_FLOAT mp_shfl_xor(const MIRAP_FLOAT v, const int m)
{
#if defined(__CUDA_ARCH__)
  return __shfl_xor_sync(0xffffffffu, v, m);
#elif defined(__HIP_DEVICE_COMPILE__)
  return __shfl_xor(v, m, 64);
#else
  (void) m;
  return v;
#endif
}
KOKKOS_INLINE_FUNCTION MIRAP_FLOAT mp_shfl(const MIRAP_FLOAT v, const int src)
{
#if defined(__CUDA_ARCH__)
  return __shfl_sync(0xffffffffu, v, src);
#elif defined(__HIP_DEVICE_COMPILE__)
  return __shfl(v, src, 64);
#else
  (void) src;
  return v;
#endif
}

// sum over the lanes of a team that is one warp / wavefront (every lane gets it)
KOKKOS_INLINE_FUNCTION MIRAP_FLOAT mp_lane_sum(MIRAP_FLOAT v)
{
  for (int o = MP_VL / 2; o > 0; o >>= 1) v += mp_shfl_xor(v, o);
  return v;
}

// the lane sums of 8 values (two pairs' dE/dr and dE/du): halving exchanges (each lane
// keeps half of what it holds and adds its partner's other half), then a butterfly over
// the rest; the first pair's sums (v0..v3) end in lanes 0 .. VL/2 - 1, the second's (v4..v7)
// in lanes VL/2 .. VL - 1 (as v0..v3): lanes 0 and VL/2 take one pair each
KOKKOS_INLINE_FUNCTION void mp_lane_sum8(const int lane, MIRAP_FLOAT &v0, MIRAP_FLOAT &v1, MIRAP_FLOAT &v2,
                                         MIRAP_FLOAT &v3, const MIRAP_FLOAT v4, const MIRAP_FLOAT v5,
                                         const MIRAP_FLOAT v6, const MIRAP_FLOAT v7)
{
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
  constexpr int H = MP_VL / 2, Q = MP_VL / 4, E = MP_VL / 8;
  auto half = [&](MIRAP_FLOAT a, MIRAP_FLOAT b, const int m) {
    const bool up = lane & m;
    const MIRAP_FLOAT keep = up ? b : a, send = up ? a : b;
    return keep + mp_shfl_xor(send, m);
  };
  const MIRAP_FLOAT k0 = half(v0, v4, H), k1 = half(v1, v5, H), k2 = half(v2, v6, H), k3 = half(v3, v7, H);
  const MIRAP_FLOAT m0 = half(k0, k2, Q), m1 = half(k1, k3, Q);
  MIRAP_FLOAT s = half(m0, m1, E);
  for (int o = E / 2; o > 0; o >>= 1) s += mp_shfl_xor(s, o);
  // lane L holds value 4 b_H + 2 b_Q + b_E of L
  const int g = lane & H;
  v0 = mp_shfl(s, g); v1 = mp_shfl(s, g + E); v2 = mp_shfl(s, g + 2 * E); v3 = mp_shfl(s, g + 3 * E);
#else
  (void) lane; (void) v0; (void) v1; (void) v2; (void) v3; (void) v4; (void) v5; (void) v6; (void) v7;
#endif
}

// a channel's radial function and (DERIV) its r-derivative from the spline table: the cubic of
// interval row at t
template <bool DERIV>
KOKKOS_FORCEINLINE_FUNCTION MIRAP_FLOAT mp_tab_eval(const mirap_v4 &g, const MIRAP_FLOAT t, const MIRAP_FLOAT inv_dr,
                                                    MIRAP_FLOAT &d)
{
  if constexpr (DERIV) d = ((MIRAP_FLOAT(3) * g.w * t + MIRAP_FLOAT(2) * g.z) * t + g.y) * inv_dr;
  (void) inv_dr; (void) d;
  return ((g.w * t + g.z) * t + g.y) * t + g.x;
}

// the harmonics of a TB forward record (groups of 4 from word 4) into registers: 128-bit loads
template <int NY>
KOKKOS_FORCEINLINE_FUNCTION void mp_load_y4(const MIRAP_FLOAT *rp, MIRAP_FLOAT *y)
{
  constexpr int NQ = (NY - 1 + 3) / 4;
#pragma unroll
  for (int q = 0; q < NQ; q++) {
    const mirap_v4 v = reinterpret_cast<const mirap_v4 *>(rp + 4)[q];
    y[4 * q] = v.x; y[4 * q + 1] = v.y; y[4 * q + 2] = v.z; y[4 * q + 3] = v.w;
  }
}

// compaction of the lanes with ok: pos = the lane's place among them, cnt = their number
template <class TM>
KOKKOS_INLINE_FUNCTION void mp_compact(const TM &team, int *flag, const int lane, const bool ok, int &pos, int &cnt)
{
#if defined(__CUDA_ARCH__)
  (void) team; (void) flag;
  const unsigned b = __ballot_sync(0xffffffffu, ok);
  pos = __popc(b & ((1u << lane) - 1u));
  cnt = __popc(b);
#elif defined(__HIP_DEVICE_COMPILE__)
  (void) team; (void) flag;
  const unsigned long long b = __ballot(ok);
  pos = __popcll(b & ((1ull << lane) - 1ull));
  cnt = __popcll(b);
#else
  flag[lane] = ok ? 1 : 0;
  team.team_barrier();
  pos = cnt = 0;
  for (int k = 0; k < team.team_size(); k++) {
    cnt += flag[k];
    if (k < lane) pos += flag[k];
  }
  team.team_barrier();
#endif
}

// harmonics with the degree a compile-time constant: the loops unrolled by static_for, so the
// normalisations are constant expressions (hnrm's square root is an iteration)
template <int LM, bool DERIV>
KOKKOS_INLINE_FUNCTION void mp_harmonics_t(const MIRAP_FLOAT ux, const MIRAP_FLOAT uy, const MIRAP_FLOAT uz,
                                           MIRAP_FLOAT *Y, MIRAP_FLOAT *dY)
{
  using MIRAPKK_angp::static_for;
  MIRAP_FLOAT cm = 1, sm = 0, cx = 0, cy = 0, sx = 0, sy = 0;
  static_for<LM + 1>([&](auto mc) {
    constexpr int m = decltype(mc)::value;
    if constexpr (m == 1) {
      cm = ux; sm = uy; cx = 1; cy = 0; sx = 0; sy = 1;
    } else if constexpr (m > 1) {
      const MIRAP_FLOAT cmn = ux * cm - uy * sm, smn = ux * sm + uy * cm;
      const MIRAP_FLOAT cxn = cm + ux * cx - uy * sx, cyn = ux * cy - sm - uy * sy;
      const MIRAP_FLOAT sxn = sm + ux * sx + uy * cx, syn = ux * sy + cm + uy * cy;
      cm = cmn; sm = smn; cx = cxn; cy = cyn; sx = sxn; sy = syn;
    }
    constexpr MIRAP_FLOAT df = MIRAP_FLOAT(MIRAPKK_angp::dfact(m));
    MIRAP_FLOAT qp = df, dqp = 0, qp2 = 0, dqp2 = 0;
    static_for<LM + 1 - m>([&](auto lc) {
      constexpr int l = m + decltype(lc)::value;
      MIRAP_FLOAT q, dq;
      if constexpr (l == m) {
        q = qp; dq = dqp;
      } else if constexpr (l == m + 1) {
        q = MIRAP_FLOAT(2 * m + 1) * uz * qp;
        dq = MIRAP_FLOAT(2 * m + 1) * (qp + uz * dqp);
      } else {
        q = (MIRAP_FLOAT(2 * l - 1) * uz * qp - MIRAP_FLOAT(l + m - 1) * qp2) * MIRAP_FLOAT(1.0 / (l - m));
        dq = (MIRAP_FLOAT(2 * l - 1) * (qp + uz * dqp) - MIRAP_FLOAT(l + m - 1) * dqp2) * MIRAP_FLOAT(1.0 / (l - m));
      }
      if constexpr (l > m) { qp2 = qp; dqp2 = dqp; qp = q; dqp = dq; }
      constexpr MIRAP_FLOAT nrm = MIRAP_FLOAT(MIRAPKK_angp::hnrm(l, m));
      constexpr int ic = l * l + l + m;
      Y[ic] = nrm * q * cm;
      if constexpr (DERIV) {
        dY[3 * ic] = nrm * q * cx;
        dY[3 * ic + 1] = nrm * q * cy;
        dY[3 * ic + 2] = nrm * dq * cm;
      }
      if constexpr (m > 0) {
        constexpr int is = l * l + l - m;
        Y[is] = nrm * q * sm;
        if constexpr (DERIV) {
          dY[3 * is] = nrm * q * sx;
          dY[3 * is + 1] = nrm * q * sy;
          dY[3 * is + 2] = nrm * dq * sm;
        }
      }
    });
  });
  (void) dY;
}

// neighbour record of the GPU pair kernels in team scratch (ints as their bits)
KOKKOS_INLINE_FUNCTION void mp_put_int(MIRAP_FLOAT *p, const int v)
{
  int *q = reinterpret_cast<int *>(p);
  *q = v;
}
KOKKOS_INLINE_FUNCTION int mp_get_int(const MIRAP_FLOAT *p)
{
  return *reinterpret_cast<const int *>(p);
}

// the spline table of a message layer's radial functions G_c(r) = chi(r) sum_k f_k(r) coef[a][b][k][c]
// (MIRAPMsg::tab), in double: G and dG/dr on the knots r = q dr, per interval the cubic Hermite polynomial
// in t = r / dr - q through them (a + b t + c t^2 + d t^3; computed here, the kernels' derivative has no
// cancellation). With the ZBL takeover the kernels read the table at r_eff (PairMIRAPKokkos::takeover)
template <class DeviceType>
Kokkos::View<const mirap_v4 *, DeviceType, Kokkos::MemoryTraits<Kokkos::RandomAccess>>
mp_spline_table(const MIRAPKK::MirapMessage &ms, const int T, const double dr, int &nq)
{
  const int KM = ms.KM, Wr = ms.Wr;
  const double rc = ms.rc;
  nq = (int) (rc / dr) + 2;
  Kokkos::View<mirap_v4 *, DeviceType> d("mirap:mp:tab", (size_t) T * T * nq * Wr);
  auto h = Kokkos::create_mirror_view(d);
  std::vector<double> G((size_t) (nq + 1) * Wr), dG((size_t) (nq + 1) * Wr), fk(KM), dfk(KM);
  for (int ab = 0; ab < T * T; ab++) {
    const double *cf = ms.coef.data() + (size_t) ab * KM * Wr;
    for (int q = 0; q <= nq; q++) {
      const double r = q * dr;
      double chi = 0, dchi = 0;
      if (r < rc) {
        chi = 0.5 * std::cos(MP_PI * r / rc) + 0.5;
        dchi = -0.5 * MP_PI * std::sin(MP_PI * r / rc) / rc;
      }
      // f_k = (T_k(y) + 1) / 2, y = 2 (r/rc - 1)^2 - 1 (as mp_basis)
      const double x = r / rc - 1, y = 2 * x * x - 1, dy = 4 * x / rc;
      double tm = 1, tc = y, dm = 0, dc = 1;
      fk[0] = 1; dfk[0] = 0;
      if (KM > 1) { fk[1] = 0.5 * (y + 1); dfk[1] = 0.5 * dy; }
      for (int k = 2; k < KM; k++) {
        const double tn = 2 * y * tc - tm, dn = 2 * tc + 2 * y * dc - dm;
        fk[k] = 0.5 * (tn + 1); dfk[k] = 0.5 * dn * dy;
        tm = tc; tc = tn; dm = dc; dc = dn;
      }
      for (int c = 0; c < Wr; c++) {
        double sv = 0, dsv = 0;
        for (int k = 0; k < KM; k++) {
          sv += fk[k] * cf[(size_t) k * Wr + c];
          dsv += dfk[k] * cf[(size_t) k * Wr + c];
        }
        G[(size_t) q * Wr + c] = chi * sv;
        dG[(size_t) q * Wr + c] = (dchi * sv + chi * dsv) * dr;
      }
    }
    for (int q = 0; q < nq; q++)
      for (int c = 0; c < Wr; c++) {
        const double g0 = G[(size_t) q * Wr + c], g1 = G[(size_t) (q + 1) * Wr + c];
        const double d0 = dG[(size_t) q * Wr + c], d1 = dG[(size_t) (q + 1) * Wr + c];
        mirap_v4 &e = h(((size_t) ab * nq + q) * Wr + c);
        e.x = (MIRAP_FLOAT) g0;
        e.y = (MIRAP_FLOAT) d0;
        e.z = (MIRAP_FLOAT) (3 * (g1 - g0) - 2 * d0 - d1);
        e.w = (MIRAP_FLOAT) (2 * (g0 - g1) + d0 + d1);
      }
  }
  Kokkos::deep_copy(d, h);
  return d;
}
}    // namespace

/* ----------------------------------------------------------------------
   model upload and buffers
------------------------------------------------------------------------- */

template <class DeviceType> void PairMIRAPKokkos<DeviceType>::upload_mp()
{
  const auto &m = model;
  mp_layers.clear();
  for (auto *&r : mp_dr2) {
    delete r;
    r = nullptr;
  }
  mp_kmax = mp_smax = mp_n1max = 0;
  mp_cap_all = mp_cap_atoms = 0;
  if (n_mp == 0) {
    ml = MIRAPMsg<DeviceType>();
    comm_forward = comm_reverse = 0;
    return;
  }
  auto fview = [](const std::vector<double> &v, const std::string &name) {
    Kokkos::View<MIRAP_FLOAT *, DeviceType> d(name, v.size() ? v.size() : 1);
    auto h = Kokkos::create_mirror_view(d);
    for (size_t k = 0; k < v.size(); k++) h(k) = (MIRAP_FLOAT) v[k];
    Kokkos::deep_copy(d, h);
    return d;
  };
  auto iview = [](const std::vector<int> &v, const std::string &name) {
    Kokkos::View<int *, DeviceType> d(name, v.size() ? v.size() : 1);
    auto h = Kokkos::create_mirror_view(d);
    for (size_t k = 0; k < v.size(); k++) h(k) = v[k];
    Kokkos::deep_copy(d, h);
    return d;
  };
  for (int t = 0; t < n_mp; t++) {
    const MIRAPKK::MirapMessage &ms = m.mp[t];
    const MIRAPKK::MirapProgram &ro = ms.ro;
    MIRAPMsg<DeviceType> d;
    d.L = ro.L; d.KM = ms.KM; d.Wr = ms.Wr; d.S = ms.S;
    d.k = ms.k; d.hidden = ms.hidden; d.n1 = ms.hidden > 0 ? ms.hidden : ms.k; d.d_in = ms.d_in;
    d.D = ro.D; d.qoff = ms.qoff;
    d.rc = (MIRAP_FLOAT) ms.rc;
    for (int l = 0; l <= MIRAPKK::MAX_L; l++) {
      d.W[l] = ro.W[l]; d.ang_off[l] = ro.ang_off[l]; d.zx_off[l] = ro.zx_off[l]; d.zp_off[l] = ro.zp_off[l];
      d.K[l] = ro.K[l]; d.probe_identity[l] = ro.probe_identity[l]; d.mix_off[l] = ro.mix_off[l];
      d.probe_off[l] = ro.probe_off[l];
    }
    d.hl = d.L + 1;
    while (d.hl > 1 && d.W[d.hl - 1] <= MP_VL / 2) d.hl--;
    d.Z_size = ro.Z_size; d.n_inter = ro.n_inter; d.n_scalar = ro.n_scalar;
    d.n_quad = (int) ro.quad_f.size(); d.n_cub = (int) ro.cub_f.size();
    d.n_inter_terms = (int) ro.inter_k.size(); d.n_sq = (int) ro.sq_f.size();
    std::string over;
    auto cap = [&](const char *what, int value, int limit) {
      if (value > limit)
        over += (over.empty() ? "" : ", ") + std::string(what) + " " + std::to_string(value) + " > " + std::to_string(limit);
    };
    cap("radial channels", d.Wr, MAX_MW);
    cap("basis size", d.KM, MAX_MK);
    cap("raw moments", d.S, MAX_MS);
    cap("Z buffer", d.Z_size, MAX_MZ);
    cap("coupled components", d.n_inter, MAX_MI);
    cap("harmonics (l_max + 1)^2", (d.L + 1) * (d.L + 1), MAX_Y);
    if (!over.empty())
      error->all(FLERR, "MIRAP message layer {} exceeds the limits of pair_style mirap/kk: {}", t + 1, over);
    const std::string tag = "mirap:mp" + std::to_string(t + 1) + ":";
    d.coef = fview(ms.coef, tag + "coef");
    d.w1 = fview(ms.w1, tag + "w1");
    d.b1 = fview(ms.b1, tag + "b1");
    d.w2 = fview(ms.w2, tag + "w2");
    gemm3x_reset();
    d.mix = fview(ro.mix, tag + "mix");
    d.probe = fview(ro.probe, tag + "probe");
    d.quad_f = iview(ro.quad_f, tag + "quad_f");
    d.quad_u = iview(ro.quad_u, tag + "quad_u");
    d.quad_v = iview(ro.quad_v, tag + "quad_v");
    d.quad_c = fview(ro.quad_c, tag + "quad_c");
    d.cub_f = iview(ro.cub_f, tag + "cub_f");
    d.cub_u = iview(ro.cub_u, tag + "cub_u");
    d.cub_v = iview(ro.cub_v, tag + "cub_v");
    d.cub_w = iview(ro.cub_w, tag + "cub_w");
    d.cub_c = fview(ro.cub_c, tag + "cub_c");
    d.inter_k = iview(ro.inter_k, tag + "inter_k");
    d.inter_u = iview(ro.inter_u, tag + "inter_u");
    d.inter_v = iview(ro.inter_v, tag + "inter_v");
    d.inter_c = fview(ro.inter_c, tag + "inter_c");
    d.sq_f = iview(ro.sq_f, tag + "sq_f");
    d.sq_k = iview(ro.sq_k, tag + "sq_k");
    d.m_mean = fview(ms.m_mean, tag + "m_mean");
    d.m_inv_std = fview(ms.m_inv_std, tag + "m_inv_std");
    {
      std::vector<double> sh(ms.m_mean.size());
      for (size_t f = 0; f < sh.size(); f++) sh[f] = -ms.m_mean[f] * ms.m_inv_std[f];
      d.m_shift = fview(sh, tag + "m_shift");
    }
    // the generated readout whose program matches the layer's
    mp_gen_of[t] = 0;
    {
      const unsigned long long cs = MIRAPKK::message_checksum(m, t);
      (void) cs;
#ifdef MIRAP_GEN_MP1
      if (cs == MIRAP_GEN_MP1_CHECKSUM) mp_gen_of[t] = 1;
#endif
#ifdef MIRAP_GEN_MP2
      if (cs == MIRAP_GEN_MP2_CHECKSUM) mp_gen_of[t] = 2;
#endif
#ifdef MIRAP_GEN_MP3
      if (!mp_gen_of[t] && cs == MIRAP_GEN_MP3_CHECKSUM) mp_gen_of[t] = 3;
#endif
      if (!gen_built) mp_gen_of[t] = 0;
    }
    mp_kmax = d.k > mp_kmax ? d.k : mp_kmax;
    mp_smax = d.S > mp_smax ? d.S : mp_smax;
    mp_n1max = d.n1 > mp_n1max ? d.n1 : mp_n1max;
    mp_layers.push_back(d);
    std::string why = setup_mp_dr2(t);
    if (comm->me == 0)
      utils::logmesg(lmp,
                     "mirap/kk: message layer {}: cutoff {}, l_max {}, widths {}, {} features h ({} hidden), "
                     "{} message features, readout {}\n",
                     t + 1, ms.rc, ro.L, [&] {
                       std::string w;
                       for (int l = 0; l <= ro.L; l++) w += (l ? " " : "") + std::to_string(ro.W[l]);
                       return w;
                     }(), ms.k, ms.hidden, ro.D,
                     mp_gen_of[t] && !mp_dr2[t] ? "generated (" + std::to_string(mp_gen_of[t]) + ")"
                     : mp_gen_of[t] && mp_dr2_mode < 2
                         ? "generated (" + std::to_string(mp_gen_of[t]) + "), architecture-independent " +
                               (mp_dr2_below == std::numeric_limits<int>::max()
                                    ? std::string("in use")
                                    : fmt::format("below {} atoms per GPU", mp_dr2_below))
                     : mp_dr2[t] ? std::string("architecture-independent") +
                                       (mp_dr2[t]->S.cs_global ? " (coefficients in global memory)"
                                        : mp_dr2[t]->S.zb_global ? " (Z adjoints in global scratch)" : "")
                                 : "generic" + (why.empty() ? std::string() : " (" + why + ")"));
  }
  // the halo exchanges send h / dE/dh of one layer at a time (k floats per atom)
  comm_forward = comm_reverse = mp_kmax;
  // partitioned generated readouts: default on NVIDIA GPUs (named barriers), off elsewhere
  {
    const char *gw = std::getenv("MIRAP_KK_MPGENW");
    mp_genw = gw && gw[0] ? std::atoi(gw) & 3 : (cc_major > 0 ? 3 : 0);
    if (vlen > 1 && cc_major == 0) mp_genw = 0;
  }
  // GPU pair kernels (warp per atom) for layers of up to 4 x VL channels and l_max 4
  mp_warp = vlen > 1;
  for (const auto &d : mp_layers)
    if (d.Wr > 4 * MP_VL || d.L > 4) mp_warp = 0;
  // pair records the backward stages at a time: 16 (fewer: less scratch per team)
  mp_ch = 16 < MP_VL ? 16 : MP_VL;
  // the GPU pair kernels' radial functions from spline tables of knot spacing dr. In single
  // precision only: the interpolation error (about FP32 rounding at dr 0.02 A) would show in double
  {
    mp_tab = mp_warp && sizeof(MIRAP_FLOAT) == 4;
    const double dr = 0.02;
    double mb = 0;
    if (mp_tab)
      for (int t = 0; t < n_mp; t++) {
        auto &d = mp_layers[t];
        d.tab = mp_spline_table<DeviceType>(m.mp[t], T, dr, d.tab_nq);
        d.tab_inv_dr = (MIRAP_FLOAT) (1.0 / dr);
        mb += sizeof(mirap_v4) * d.tab.extent(0) / 1e6;
      }
    if (comm->me == 0 && mp_tab)
      utils::logmesg(lmp, "mirap/kk: message radial functions as spline tables: dr {} A, {:.1f} MB\n", dr, mb);
  }
  if (comm->me == 0)
    utils::logmesg(lmp, "mirap/kk: message pair passes: {}\n",
                   mp_warp ? "one warp per atom, lanes over the channels" : "thread per atom (generic)");
  ml = mp_layers[0];
}

// per-layer buffers (moments and the first feature-net GEMM per local atom, h per
// owned + ghost atom) and the shared ones; grown with the atom capacity
template <class DeviceType> void PairMIRAPKokkos<DeviceType>::grow_mp(int nall_now)
{
  const bool atoms = mp_cap_atoms != cap_atoms;
  const bool all = nall_now > mp_cap_all;
  if (!atoms && !all) {
    if (vatom_on && (int) d_mp_hv[0].extent(0) < mp_cap_all) grow_mp_virial();
    return;
  }
  if (all) mp_cap_all = (int) (1.2 * nall_now) + 8;
  for (auto &d : mp_layers) {
    if (atoms) {
      d.raw = t_float_2d_left("mirap:mp_raw", cap_atoms, d.S + 1);
      d.z1 = t_float_2d_left("mirap:mp_z1", cap_atoms, d.n1);
    }
    if (all) d.h = Kokkos::View<MIRAP_FLOAT **, Kokkos::LayoutRight, DeviceType>("mirap:mp_h", mp_cap_all, d.k);
  }
  if (atoms) {
    d_mp_bar = t_float_2d_left("mirap:mp_bar", cap_atoms, mp_smax + 1);
    d_mp_a = t_float_2d_left("mirap:mp_a", cap_atoms, mp_n1max);
    d_mp_g = t_float_2d_left("mirap:mp_g", cap_atoms, mp_kmax);
  }
  if (all) d_mp_hbar = Kokkos::View<MIRAP_FLOAT **, Kokkos::LayoutRight, DeviceType>("mirap:mp_hbar", mp_cap_all, mp_kmax);
  mp_cap_atoms = cap_atoms;
  if (vatom_on && (int) d_mp_hv[0].extent(0) < mp_cap_all) grow_mp_virial();
}

// g^a of the per-atom virial (allocated at the first step that asks for it)
template <class DeviceType> void PairMIRAPKokkos<DeviceType>::grow_mp_virial()
{
  for (int a = 0; a < 3; a++)
    d_mp_hv[a] = Kokkos::View<MIRAP_FLOAT **, Kokkos::LayoutRight, DeviceType>("mirap:mp_hv", mp_cap_all, mp_kmax);
}

// dE/dh (and g^a on per-atom virial steps) of the owned atoms and ghosts zeroed
template <class DeviceType> void PairMIRAPKokkos<DeviceType>::mp_zero_hbar(int k)
{
  // (one entry per thread: coalesced)
  const auto hb = d_mp_hbar;
  if (vatom_on) {
    const auto h0 = d_mp_hv[0], h1 = d_mp_hv[1], h2 = d_mp_hv[2];
    Kokkos::parallel_for(
        Kokkos::RangePolicy<typename DeviceType::execution_space, Kokkos::IndexType<int64_t>>(0, (int64_t) nall * k),
        KOKKOS_LAMBDA(const int64_t n) { hb(n / k, n % k) = h0(n / k, n % k) = h1(n / k, n % k) = h2(n / k, n % k) = 0; });
  } else
    Kokkos::parallel_for(
        Kokkos::RangePolicy<typename DeviceType::execution_space, Kokkos::IndexType<int64_t>>(0, (int64_t) nall * k),
        KOKKOS_LAMBDA(const int64_t n) { hb(n / k, n % k) = 0; });
}

/* ----------------------------------------------------------------------
   the step: forward (before the fitting net), backward (after it)
------------------------------------------------------------------------- */

template <class DeviceType> void PairMIRAPKokkos<DeviceType>::mp_feat_fwd(int t, int inum, bool z1_only)
{
  ml = mp_layers[t];
  mp_layer_now = t;
  if (z1_only && ml.hidden == 0) return;    // (the backward of a linear net needs no z1)
  const int ldq = (int) d_q.stride(1);
  // feature net: z1 = x W1 (x: the first d_in columns of the net's input)
  gemm(true, inum, ml.n1, ml.d_in, d_q.data(), ldq, ml.w1.data(), ml.n1, ml.z1.data(), (int) ml.z1.stride(1));
  if (z1_only) return;
  if (ml.hidden > 0) {
    Kokkos::parallel_for(Kokkos::RangePolicy<DeviceType, TagMIRAPMPFeatAct>(0, inum), *this);
    gemm(true, inum, ml.k, ml.hidden, d_mp_a.data(), (int) d_mp_a.stride(1), ml.w2.data(), ml.k, d_mp_g.data(),
         (int) d_mp_g.stride(1));
  }
  mp_feat_pass(inum, false);
}

template <class DeviceType> void PairMIRAPKokkos<DeviceType>::mp_halo_fwd(int t)
{
  ml = mp_layers[t];
  mp_layer_now = t;
  // h to the ghosts
  mp_comm_k = ml.k;
  comm->forward_comm(this);
  mp_host_end(true);
}

template <class DeviceType> void PairMIRAPKokkos<DeviceType>::mp_moments(int t, int inum)
{
  ml = mp_layers[t];
  mp_layer_now = t;
  // moments, readout -> m^ in the net's input
  if (mp_warp) launch_mp_pairs(inum, false);
  else Kokkos::parallel_for(Kokkos::RangePolicy<DeviceType, TagMIRAPMPPair>(0, inum), *this);
  launch_mp_readout(inum, false);
}

template <class DeviceType> void PairMIRAPKokkos<DeviceType>::mp_forward(int inum)
{
  grow_mp(nall);
  for (int t = 0; t < n_mp; t++) {
    mp_feat_fwd(t, inum);
    mp_halo_fwd(t);
    mp_moments(t, inum);
  }
}

template <class DeviceType> void PairMIRAPKokkos<DeviceType>::mp_bwd_pairs(int t, int inum, bool zero_hbar)
{
  ml = mp_layers[t];
  mp_layer_now = t;
  // dE/dm^ -> dE/dA (raw moments and the coordination sum)
  launch_mp_readout(inum, true);
  // pair forces and dE/dh of every neighbour (owned or ghost)
  if (zero_hbar) mp_zero_hbar(ml.k);
  if (mp_warp) launch_mp_pairs(inum, true);
  else Kokkos::parallel_for(Kokkos::RangePolicy<DeviceType, TagMIRAPMPPairBwd>(0, inum), *this);
}

template <class DeviceType> void PairMIRAPKokkos<DeviceType>::mp_halo_rev(int t)
{
  ml = mp_layers[t];
  mp_layer_now = t;
  // the ghosts' dE/dh to their owners
  mp_comm_k = ml.k;
  comm->reverse_comm(this);
  mp_host_end(false);
}

// acc: d_qbar[:, 0..d_in) += dE/dh dh/dx (the net's adjoint is there); else it is set (the
// columns d_in..D zeroed: the chunked mode, where the net's adjoint was applied before)
template <class DeviceType> void PairMIRAPKokkos<DeviceType>::mp_feat_bwd(int t, int inum, bool acc)
{
  ml = mp_layers[t];
  mp_layer_now = t;
  mp_feat_pass(inum, true);
  const int ldqb = (int) d_qbar.stride(1);
  if (!acc && ml.d_in < D) {
    auto qb = d_qbar;
    const int d0 = ml.d_in, d1 = D;
    Kokkos::parallel_for(
        Kokkos::RangePolicy<typename DeviceType::execution_space>(0, (int64_t) inum * (d1 - d0)),
        KOKKOS_LAMBDA(const int64_t n) { qb((int) (n % inum), d0 + (int) (n / inum)) = 0; });
  }
  const int beta = acc ? 1 : 0;
  if (ml.hidden > 0) {
    gemm(false, inum, ml.hidden, ml.k, d_mp_g.data(), (int) d_mp_g.stride(1), ml.w2.data(), ml.k, d_mp_a.data(),
         (int) d_mp_a.stride(1));
    Kokkos::parallel_for(Kokkos::RangePolicy<DeviceType, TagMIRAPMPFeatBack2>(0, inum), *this);
    gemm(false, inum, ml.d_in, ml.hidden, d_mp_a.data(), (int) d_mp_a.stride(1), ml.w1.data(), ml.hidden,
         d_qbar.data(), ldqb, beta);
  } else {
    gemm(false, inum, ml.d_in, ml.k, d_mp_g.data(), (int) d_mp_g.stride(1), ml.w1.data(), ml.k, d_qbar.data(),
         ldqb, beta);
  }
}

template <class DeviceType> void PairMIRAPKokkos<DeviceType>::mp_backward(int inum)
{
  for (int t = n_mp - 1; t >= 0; t--) {
    mp_bwd_pairs(t, inum, true);
    mp_halo_rev(t);
    mp_feat_bwd(t, inum, true);
  }
}

// Chunked MD of a model with one message layer (pair_style ... chunk N): the stages run over all
// chunks in turn, so that only h and dE/dh (k floats per atom and ghost) live across chunks;
// every other buffer is sized by the chunk.
//   1  (per chunk) descriptor, layer-1 readout -> q^; feature net -> h of the chunk's atoms
//      halo: h to the ghosts
//   2  (per chunk) descriptor, q^ again; moments of the layer from the complete h, readout
//      -> m^; fitting net -> energy, dE/dq^ (direct) and dE/dm^; readout adjoint, pair forces
//      and dE/dh (atomic adds into the complete dE/dh); the layer-1 readout backward and
//      forces with the direct dE/dq^; ZBL
//      halo: dE/dh of the ghosts to their owners
//   3  (per chunk) descriptor, q^ again; feature net backward from the complete dE/dh ->
//      dE/dq^ (through h); the layer-1 readout backward and forces with it
// The forces are linear in dE/dq^ (J^T dE/dq^), so the direct part and the part through h
// are applied one after the other, and no D-wide adjoint is kept between the stages.
template <class DeviceType> void PairMIRAPKokkos<DeviceType>::compute_stream_mp(int inum_all, int cchunk)
{
  const auto full = d_ilist;
  grow_mp(nall);
  auto slice = [&](int i0) {
    const int inum = cchunk < inum_all - i0 ? cchunk : inum_all - i0;
    inum_step = inum;
    d_ilist = Kokkos::subview(full, std::make_pair(i0, i0 + inum));
    return inum;
  };
  mp_zero_hbar(mp_layers[0].k);
  for (int i0 = 0; i0 < inum_all; i0 += cchunk) {
    const int inum = slice(i0);
    stream_first = i0 == 0;
    path3_forward(inum);
    mp_feat_fwd(0, inum);
  }
  mp_halo_fwd(0);
  for (int i0 = 0; i0 < inum_all; i0 += cchunk) {
    const int inum = slice(i0);
    stream_first = false;
    path3_forward(inum);
    mp_moments(0, inum);
    launch_fitting(inum);
    mp_bwd_pairs(0, inum, false);
    path3_backward(inum);
    zbl_energy(inum);
  }
  mp_halo_rev(0);
  // (the readout's linear term entered with the direct dE/dq^ of stage 2, not again here)
  lin_bwd = 0;
  for (int i0 = 0; i0 < inum_all; i0 += cchunk) {
    const int inum = slice(i0);
    path3_forward(inum);
    mp_feat_fwd(0, inum, true);
    mp_feat_bwd(0, inum, false);
    path3_backward(inum);
  }
  lin_bwd = has_linear;
  d_ilist = full;
}

// Per-atom virial of a model with one message layer: the part through the features h of the
// neighbours (mirap.model.centroid_virials). The energy E_i depends on h_j of its neighbours j,
// h_j on the pairs (j, k) of the descriptor of j; with x_i - x_k = (x_i - x_j) + (x_j - x_k) the
// second part is the pair form of the layer-1 pairs (their forces from the total dE/dh), the
// first adds W_k^a += G^a_jk, W_j^a -= G^a_jk with
//   g_j^a = sum_i (x_i - x_j)^a dE_i/dh_j,   G^a_jk = d(g^a_j . h_j)/dr_jk.
// The pair backward sums g^a next to dE/dh (the ghosts' to their owners here); per direction a,
// the feature net's and the layer-1 backward run from g^a with the pair passes' forces in d_fv:
// F^a_k = -dPhi^a/dx_k for Phi^a = sum_j g^a_j . h_j, W[:, a, :] -= F^a. Without chunks they read
// the step's forward state (descriptor sums, q^, the feature net's z1: no backward writes them);
// chunked, each chunk's forward runs again first (the chunked mode's stage 3).
template <class DeviceType> void PairMIRAPKokkos<DeviceType>::mp_virial(int inum_all, int cchunk)
{
  const auto full = d_ilist;
  const auto f_md = f;
  const auto hbar = d_mp_hbar;
  const int fbuf_md = fbuf, inum_md = inum_step;
  for (int a = 0; a < 3; a++) {
    d_mp_hbar = d_mp_hv[a];
    mp_halo_rev(0);
  }
  if ((int) d_fv.extent(0) < nall)
    d_fv = typename KK::t_f(Kokkos::view_alloc(std::string("mirap:fv"), Kokkos::WithoutInitializing),
                            (int) (1.2 * nall) + 1);
  f = d_fv;
  fbuf = 0;
  vatom_on = 0;      // (the passes' pair terms are not energies' pair terms)
  lin_bwd = 0;       // (the readout's linear term is not part of h)
  stream_first = 0;
  const bool refwd = cchunk < inum_all;
  // d_cv's column of W^{ab} (LAMMPS' order xx yy zz xy xz yz yx zx zy)
  static constexpr int col[3][3] = {{0, 3, 4}, {6, 1, 5}, {7, 8, 2}};
  for (int a = 0; a < 3; a++) {
    const auto fv = d_fv;
    Kokkos::parallel_for(
        Kokkos::RangePolicy<DeviceType>(0, nall), KOKKOS_LAMBDA(const int j) { fv(j, 0) = fv(j, 1) = fv(j, 2) = 0; });
    d_mp_hbar = d_mp_hv[a];
    for (int i0 = 0; i0 < inum_all; i0 += cchunk) {
      const int inum = cchunk < inum_all - i0 ? cchunk : inum_all - i0;
      inum_step = inum;
      d_ilist = Kokkos::subview(full, std::make_pair(i0, i0 + inum));
      if (refwd) {
        path3_forward(inum);
        mp_feat_fwd(0, inum, true);
      }
      mp_feat_bwd(0, inum, false);
      path3_backward(inum);
    }
    const auto cv = d_cv;
    const int c0 = col[a][0], c1 = col[a][1], c2 = col[a][2];
    Kokkos::parallel_for(
        Kokkos::RangePolicy<DeviceType>(0, nall), KOKKOS_LAMBDA(const int j) {
          cv(j, c0) -= fv(j, 0);
          cv(j, c1) -= fv(j, 1);
          cv(j, c2) -= fv(j, 2);
        });
  }
  d_ilist = full;
  f = f_md;
  d_mp_hbar = hbar;
  fbuf = fbuf_md;
  inum_step = inum_md;
  vatom_on = 1;
  lin_bwd = has_linear;
}

/* ----------------------------------------------------------------------
   feature net, elementwise
------------------------------------------------------------------------- */

// a = silu(z1 + b1_t) (the second GEMM's input)
template <class DeviceType>
KOKKOS_INLINE_FUNCTION void PairMIRAPKokkos<DeviceType>::operator()(TagMIRAPMPFeatAct, const int &ii) const
{
  const int ti = d_type_map(type(d_ilist(ii)));
  const int n1 = ml.n1, bo = (ti >= 0 ? ti : 0) * n1;
  for (int o = 0; o < n1; o++) {
    const MIRAP_FLOAT z = ml.z1(ii, o) + ml.b1(bo + o);
    d_mp_a(ii, o) = z * mp_sigmoid(z);
  }
}

// h = the second GEMM's output (or z1 + b1_t of a linear net)
template <class DeviceType>
KOKKOS_INLINE_FUNCTION void PairMIRAPKokkos<DeviceType>::operator()(TagMIRAPMPFeatOut, const int &ii) const
{
  const int i = d_ilist(ii);
  const int ti = d_type_map(type(i));
  const int k = ml.k, bo = (ti >= 0 ? ti : 0) * ml.n1;
  for (int c = 0; c < k; c++) {
    ml.h(i, c) = ml.hidden > 0 ? d_mp_g(ii, c) : ml.z1(ii, c) + ml.b1(bo + c);
  }
}

// dE/dh of the owned atoms (complete after the reverse communication) -> d_mp_g
template <class DeviceType>
KOKKOS_INLINE_FUNCTION void PairMIRAPKokkos<DeviceType>::operator()(TagMIRAPMPFeatBack, const int &ii) const
{
  const int i = d_ilist(ii);
  for (int c = 0; c < ml.k; c++) d_mp_g(ii, c) = d_mp_hbar(i, c);
}

// the same two passes on GPUs as tiles of 32 atoms in team scratch: h (atom-major) and the
// GEMM matrices (column-major) both read and written coalesced
template <class DeviceType>
KOKKOS_INLINE_FUNCTION void PairMIRAPKokkos<DeviceType>::operator()(TagMIRAPMPFeatOutT, const team_member &team) const
{
  const int k = ml.k, kp = k + 1, n1 = ml.n1, a0 = 32 * team.league_rank();
  const int t = team.team_rank(), nt = team.team_size();
  MIRAP_FLOAT *tile = (MIRAP_FLOAT *) team.team_scratch(0).get_shmem(sizeof(MIRAP_FLOAT) * 32 * kp);
  for (int e = t; e < 32 * k; e += nt) {      // (atom fastest: the column-major reads)
    const int a = e % 32, c = e / 32, ii = a0 + a;
    if (ii < mp_inum) {
      MIRAP_FLOAT u;
      if (ml.hidden > 0) u = d_mp_g(ii, c);
      else {
        const int ti = d_type_map(type(d_ilist(ii)));
        u = ml.z1(ii, c) + ml.b1((ti >= 0 ? ti : 0) * n1 + c);
      }
      tile[a * kp + c] = u;
    }
  }
  team.team_barrier();
  for (int e = t; e < 32 * k; e += nt) {      // (channel fastest: the atom-major writes)
    const int a = e / k, c = e % k, ii = a0 + a;
    if (ii < mp_inum) ml.h(d_ilist(ii), c) = tile[a * kp + c];
  }
}

template <class DeviceType>
KOKKOS_INLINE_FUNCTION void PairMIRAPKokkos<DeviceType>::operator()(TagMIRAPMPFeatBackT, const team_member &team) const
{
  const int k = ml.k, kp = k + 1, a0 = 32 * team.league_rank();
  const int t = team.team_rank(), nt = team.team_size();
  MIRAP_FLOAT *tile = (MIRAP_FLOAT *) team.team_scratch(0).get_shmem(sizeof(MIRAP_FLOAT) * 32 * kp);
  for (int e = t; e < 32 * k; e += nt) {
    const int a = e / k, c = e % k, ii = a0 + a;
    if (ii < mp_inum) tile[a * kp + c] = d_mp_hbar(d_ilist(ii), c);
  }
  team.team_barrier();
  for (int e = t; e < 32 * k; e += nt) {
    const int a = e % 32, c = e / 32, ii = a0 + a;
    if (ii < mp_inum) d_mp_g(ii, c) = tile[a * kp + c];
  }
}

// h (bwd false) or dE/dh of the owned atoms (bwd true): tiled on GPUs, thread per atom on the host
template <class DeviceType> void PairMIRAPKokkos<DeviceType>::mp_feat_pass(int inum, bool bwd)
{
  mp_inum = inum;
  if (mp_warp) {
    const size_t scr = sizeof(MIRAP_FLOAT) * 32 * (ml.k + 1);
    if (bwd) {
      Kokkos::TeamPolicy<DeviceType, TagMIRAPMPFeatBackT> pol((inum + 31) / 32, 256, 1);
      pol.set_scratch_size(0, Kokkos::PerTeam(scr));
      Kokkos::parallel_for(pol, *this);
    } else {
      Kokkos::TeamPolicy<DeviceType, TagMIRAPMPFeatOutT> pol((inum + 31) / 32, 256, 1);
      pol.set_scratch_size(0, Kokkos::PerTeam(scr));
      Kokkos::parallel_for(pol, *this);
    }
  } else if (bwd)
    Kokkos::parallel_for(Kokkos::RangePolicy<DeviceType, TagMIRAPMPFeatBack>(0, inum), *this);
  else
    Kokkos::parallel_for(Kokkos::RangePolicy<DeviceType, TagMIRAPMPFeatOut>(0, inum), *this);
}

// dE/dz1 = (dE/da) silu'(z1 + b1_t), in place in d_mp_a
template <class DeviceType>
KOKKOS_INLINE_FUNCTION void PairMIRAPKokkos<DeviceType>::operator()(TagMIRAPMPFeatBack2, const int &ii) const
{
  const int ti = d_type_map(type(d_ilist(ii)));
  const int n1 = ml.n1, bo = (ti >= 0 ? ti : 0) * n1;
  for (int o = 0; o < n1; o++) {
    const MIRAP_FLOAT z = ml.z1(ii, o) + ml.b1(bo + o);
    const MIRAP_FLOAT sg = mp_sigmoid(z);
    d_mp_a(ii, o) *= sg * (MIRAP_FLOAT(1) + z * (MIRAP_FLOAT(1) - sg));
  }
}

/* ----------------------------------------------------------------------
   moments: raw(ii, :) = [A_0 | A_l (l >= 1, [m][c]) | sum chi^2]
------------------------------------------------------------------------- */

template <class DeviceType>
KOKKOS_INLINE_FUNCTION void PairMIRAPKokkos<DeviceType>::operator()(TagMIRAPMPPair, const int &ii) const
{
  const auto &M = ml;
  const int i = d_ilist(ii);
  const int ti = d_type_map(type(i));
  const int S = M.S, W0 = M.W[0], Wr = M.Wr, KM = M.KM, L = M.L;
  MIRAP_FLOAT A[MAX_MS], fk[MAX_MK], dfk[MAX_MK], Y[MAX_Y], phi[MAX_MW];
  for (int s = 0; s < S; s++) A[s] = 0;
  MIRAP_FLOAT dsum = 0;
  if (ti >= 0) {
    const KK_REAL xi = x(i, 0), yi = x(i, 1), zi = x(i, 2);
    const MIRAP_FLOAT rc = M.rc;
    const int jnum = d_numneigh(i);
    for (int jj = 0; jj < jnum; jj++) {
      const int j = d_neighbors(i, jj) & NEIGHMASK;
      const int tj = d_type_map(type(j));
      if (tj < 0) continue;
      const MIRAP_FLOAT dx = x(j, 0) - xi, dy = x(j, 1) - yi, dz = x(j, 2) - zi;
      const MIRAP_FLOAT rsq = dx * dx + dy * dy + dz * dz;
      if (rsq >= rc * rc) continue;
      const MIRAP_FLOAT r = Kokkos::sqrt(rsq);
      MIRAP_FLOAT chi, dchi, dq;
      const MIRAP_FLOAT re = takeover(r, ti * T + tj, dq);
      mp_envelope(re, rc, chi, dchi);
      mp_basis(re, rc, KM, fk, dfk);
      const int base = (ti * T + tj) * KM * Wr;
      for (int c = 0; c < Wr; c++) {
        MIRAP_FLOAT s = 0;
        for (int k = 0; k < KM; k++) s += fk[k] * M.coef(base + k * Wr + c);
        phi[c] = chi * s * M.h(j, c);                    // e_c = Phi_c h_j[c]
      }
      for (int c = 0; c < W0; c++) A[c] += phi[c];
      if (L > 0) {
        const MIRAP_FLOAT ir = MIRAP_FLOAT(1) / r;
        mp_harmonics(L, dx * ir, dy * ir, dz * ir, Y, nullptr);
        for (int l = 1; l <= L; l++) {
          const int wl = M.W[l], o = W0 + M.ang_off[l];
          for (int mm = 0; mm < 2 * l + 1; mm++) {
            const MIRAP_FLOAT y = Y[l * l + mm];
            for (int c = 0; c < wl; c++) A[o + mm * wl + c] += y * phi[c];
          }
        }
      }
      dsum += chi * chi;
    }
  }
  for (int s = 0; s < S; s++) M.raw(ii, s) = A[s];
  M.raw(ii, S) = dsum;
}

/* ----------------------------------------------------------------------
   readout of the moments (generic, table driven): normalised A_0 and X,
   mixed moments and probes Z, coupled components I
------------------------------------------------------------------------- */

template <class DeviceType>
KOKKOS_INLINE_FUNCTION void PairMIRAPKokkos<DeviceType>::mp_state(const int ii, MIRAP_FLOAT *A0, MIRAP_FLOAT *X,
                                                                  MIRAP_FLOAT &is, MIRAP_FLOAT *Z,
                                                                  MIRAP_FLOAT *I) const
{
  const auto &M = ml;
  const int W0 = M.W[0], S = M.S;
  is = MIRAP_FLOAT(1) / Kokkos::sqrt(M.raw(ii, S) + MIRAP_FLOAT(0.25));
  for (int c = 0; c < W0; c++) A0[c] = M.raw(ii, c) * is;
  for (int k = 0; k < S - W0; k++) X[k] = M.raw(ii, W0 + k) * is;
  for (int l = 1; l <= M.L; l++) {
    const int wl = M.W[l], xo = M.ang_off[l], zo = M.zx_off[l], mo = M.mix_off[l];
    for (int mm = 0; mm < 2 * l + 1; mm++)
      for (int c2 = 0; c2 < wl; c2++) {
        MIRAP_FLOAT s = X[xo + mm * wl + c2];
        for (int c = 0; c < wl; c++) s += X[xo + mm * wl + c] * M.mix(mo + c * wl + c2);
        Z[zo + mm * wl + c2] = s;
      }
    if (!M.probe_identity[l]) {
      const int kl = M.K[l], po = M.zp_off[l], vo = M.probe_off[l];
      for (int mm = 0; mm < 2 * l + 1; mm++)
        for (int k = 0; k < kl; k++) {
          MIRAP_FLOAT s = 0;
          for (int c = 0; c < wl; c++) s += Z[zo + mm * wl + c] * M.probe(vo + c * kl + k);
          Z[po + mm * kl + k] = s;
        }
    }
  }
  for (int k = 0; k < M.n_inter; k++) I[k] = 0;
  for (int t = 0; t < M.n_inter_terms; t++)
    I[M.inter_k(t)] += M.inter_c(t) * Z[M.inter_u(t)] * Z[M.inter_v(t)];
}

// m^ -> d_q(ii, qoff + f); the term lists are sorted by feature
template <class DeviceType>
KOKKOS_INLINE_FUNCTION void PairMIRAPKokkos<DeviceType>::operator()(TagMIRAPMPRdFwd, const int &ii) const
{
  const auto &M = ml;
  MIRAP_FLOAT A0[MAX_MW], X[MAX_MS], Z[MAX_MZ], I[MAX_MI], is;
  mp_state(ii, A0, X, is, Z, I);
  int tq = 0, tc = 0, ts = 0;
  for (int f = 0; f < M.D; f++) {
    MIRAP_FLOAT v = f < M.n_scalar ? A0[f] : MIRAP_FLOAT(0);
    for (; tq < M.n_quad && M.quad_f(tq) == f; tq++) v += M.quad_c(tq) * Z[M.quad_u(tq)] * Z[M.quad_v(tq)];
    for (; tc < M.n_cub && M.cub_f(tc) == f; tc++)
      v += M.cub_c(tc) * Z[M.cub_u(tc)] * Z[M.cub_v(tc)] * Z[M.cub_w(tc)];
    for (; ts < M.n_sq && M.sq_f(ts) == f; ts++) {
      const MIRAP_FLOAT w = I[M.sq_k(ts)];
      v += w * w;
    }
    d_q(ii, M.qoff + f) = (v - M.m_mean(f)) * M.m_inv_std(f);
  }
}

// dE/dm^ (d_qbar columns qoff..) -> d_mp_bar(ii, :): dE/d(raw moments), dE/d(sum chi^2)
template <class DeviceType>
KOKKOS_INLINE_FUNCTION void PairMIRAPKokkos<DeviceType>::operator()(TagMIRAPMPRdBwd, const int &ii) const
{
  const auto &M = ml;
  MIRAP_FLOAT A0[MAX_MW], X[MAX_MS], Z[MAX_MZ], I[MAX_MI], is;
  MIRAP_FLOAT Zb[MAX_MZ], Ib[MAX_MI];
  mp_state(ii, A0, X, is, Z, I);
  const int W0 = M.W[0], S = M.S, q0 = M.qoff;
  const int ti = d_type_map(type(d_ilist(ii)));
  for (int k = 0; k < M.Z_size; k++) Zb[k] = 0;
  for (int k = 0; k < M.n_inter; k++) Ib[k] = 0;
  for (int t = 0; t < M.n_quad; t++) {
    const int f = M.quad_f(t);
    const MIRAP_FLOAT w = M.quad_c(t) * MIRAP_QBAR(q0 + f) * M.m_inv_std(f);
    const int u = M.quad_u(t), v = M.quad_v(t);
    const MIRAP_FLOAT zu = Z[u], zv = Z[v];
    Zb[u] += w * zv;
    Zb[v] += w * zu;
  }
  for (int t = 0; t < M.n_cub; t++) {
    const int f = M.cub_f(t);
    const MIRAP_FLOAT w = M.cub_c(t) * MIRAP_QBAR(q0 + f) * M.m_inv_std(f);
    const int u = M.cub_u(t), v = M.cub_v(t), s = M.cub_w(t);
    const MIRAP_FLOAT zu = Z[u], zv = Z[v], zs = Z[s];
    Zb[u] += w * zv * zs;
    Zb[v] += w * zu * zs;
    Zb[s] += w * zu * zv;
  }
  for (int t = 0; t < M.n_sq; t++) {
    const int f = M.sq_f(t), k = M.sq_k(t);
    Ib[k] += MIRAP_FLOAT(2) * MIRAP_QBAR(q0 + f) * M.m_inv_std(f) * I[k];
  }
  for (int t = 0; t < M.n_inter_terms; t++) {
    const MIRAP_FLOAT w = M.inter_c(t) * Ib[M.inter_k(t)];
    const int u = M.inter_u(t), v = M.inter_v(t);
    const MIRAP_FLOAT zu = Z[u], zv = Z[v];
    Zb[u] += w * zv;
    Zb[v] += w * zu;
  }
  // probes and mix backwards -> dE/d(normalised moments), summed against them for the normaliser
  MIRAP_FLOAT tsum = 0;
  for (int c = 0; c < W0; c++) {
    const MIRAP_FLOAT ab = c < M.n_scalar ? MIRAP_QBAR(q0 + c) * M.m_inv_std(c) : MIRAP_FLOAT(0);
    tsum += ab * A0[c];
    d_mp_bar(ii, c) = ab * is;
  }
  for (int l = 1; l <= M.L; l++) {
    const int wl = M.W[l], xo = M.ang_off[l], zo = M.zx_off[l], mo = M.mix_off[l];
    if (!M.probe_identity[l]) {
      const int kl = M.K[l], po = M.zp_off[l], vo = M.probe_off[l];
      for (int mm = 0; mm < 2 * l + 1; mm++)
        for (int c = 0; c < wl; c++) {
          MIRAP_FLOAT s = 0;
          for (int k = 0; k < kl; k++) s += Zb[po + mm * kl + k] * M.probe(vo + c * kl + k);
          Zb[zo + mm * wl + c] += s;
        }
    }
    for (int mm = 0; mm < 2 * l + 1; mm++)
      for (int c = 0; c < wl; c++) {
        MIRAP_FLOAT s = Zb[zo + mm * wl + c];
        for (int c2 = 0; c2 < wl; c2++) s += M.mix(mo + c * wl + c2) * Zb[zo + mm * wl + c2];
        tsum += s * X[xo + mm * wl + c];
        d_mp_bar(ii, W0 + xo + mm * wl + c) = s * is;
      }
  }
  // A_n = A_raw / s, s = sqrt(sum chi^2 + 1/4): dE/d(sum chi^2) = -tsum / (2 s^2)
  d_mp_bar(ii, S) = -MIRAP_FLOAT(0.5) * tsum * is * is;
}

/* ----------------------------------------------------------------------
   pair backward: forces and dE/dh of the neighbours
------------------------------------------------------------------------- */

template <class DeviceType>
KOKKOS_INLINE_FUNCTION void PairMIRAPKokkos<DeviceType>::operator()(TagMIRAPMPPairBwd, const int &ii) const
{
  const auto &M = ml;
  const int i = d_ilist(ii);
  const int ti = d_type_map(type(i));
  if (ti < 0) return;
  const int S = M.S, W0 = M.W[0], Wr = M.Wr, KM = M.KM, L = M.L;
  MIRAP_FLOAT Ab[MAX_MS], fk[MAX_MK], dfk[MAX_MK], Y[MAX_Y], dY[3 * MAX_Y];
  for (int s = 0; s < S; s++) Ab[s] = d_mp_bar(ii, s);
  const MIRAP_FLOAT db = d_mp_bar(ii, S);
  const KK_REAL xi = x(i, 0), yi = x(i, 1), zi = x(i, 2);
  const MIRAP_FLOAT rc = M.rc;
  MIRAP_FLOAT fix = 0, fiy = 0, fiz = 0;
  const int jnum = d_numneigh(i);
  for (int jj = 0; jj < jnum; jj++) {
    const int j = d_neighbors(i, jj) & NEIGHMASK;
    const int tj = d_type_map(type(j));
    if (tj < 0) continue;
    const MIRAP_FLOAT dx = x(j, 0) - xi, dy = x(j, 1) - yi, dz = x(j, 2) - zi;
    const MIRAP_FLOAT rsq = dx * dx + dy * dy + dz * dz;
    if (rsq >= rc * rc) continue;
    const MIRAP_FLOAT r = Kokkos::sqrt(rsq);
    const MIRAP_FLOAT ir = MIRAP_FLOAT(1) / r;
    const MIRAP_FLOAT ux = dx * ir, uy = dy * ir, uz = dz * ir;
    MIRAP_FLOAT chi, dchi, dq;
    const MIRAP_FLOAT re = takeover(r, ti * T + tj, dq);
    mp_envelope(re, rc, chi, dchi);
    mp_basis(re, rc, KM, fk, dfk);
    if (L > 0) mp_harmonics(L, ux, uy, uz, Y, dY);
    const int base = (ti * T + tj) * KM * Wr;
    MIRAP_FLOAT de = MIRAP_FLOAT(2) * db * chi * dchi;      // dE/dr
    MIRAP_FLOAT gux = 0, guy = 0, guz = 0;                  // dE/du (before the projection)
    for (int c = 0; c < Wr; c++) {
      MIRAP_FLOAT s = 0, ds = 0;
      for (int k = 0; k < KM; k++) {
        const MIRAP_FLOAT cc = M.coef(base + k * Wr + c);
        s += fk[k] * cc;
        ds += dfk[k] * cc;
      }
      const MIRAP_FLOAT phi = chi * s, dphi = dchi * s + chi * ds;
      const MIRAP_FLOAT hj = M.h(j, c);
      // dE/de_c (e_c = Phi_c h_j[c]) and its angular part
      MIRAP_FLOAT eb = c < W0 ? Ab[c] : MIRAP_FLOAT(0);
      MIRAP_FLOAT bx = 0, by = 0, bz = 0;
      for (int l = 1; l <= L; l++) {
        const int wl = M.W[l];
        if (c >= wl) continue;
        const int o = W0 + M.ang_off[l];
        for (int mm = 0; mm < 2 * l + 1; mm++) {
          const MIRAP_FLOAT a = Ab[o + mm * wl + c];
          const int iy = l * l + mm;
          eb += a * Y[iy];
          bx += a * dY[3 * iy];
          by += a * dY[3 * iy + 1];
          bz += a * dY[3 * iy + 2];
        }
      }
      Kokkos::atomic_add(&d_mp_hbar(j, c), eb * phi);
      if (vatom_on) hvadd(j, c, eb * phi, -dx, -dy, -dz);
      de += eb * hj * dphi;
      const MIRAP_FLOAT e = phi * hj;
      gux += e * bx;
      guy += e * by;
      guz += e * bz;
    }
    const MIRAP_FLOAT ud = gux * ux + guy * uy + guz * uz;
    de *= dq;
    const MIRAP_FLOAT gx = (gux - ud * ux) * ir + de * ux;
    const MIRAP_FLOAT gy = (guy - ud * uy) * ir + de * uy;
    const MIRAP_FLOAT gz = (guz - ud * uz) * ir + de * uz;
    fix += gx; fiy += gy; fiz += gz;
    fadd(j, 0, -gx);
    fadd(j, 1, -gy);
    fadd(j, 2, -gz);
    vpair(j, dx, dy, dz, gx, gy, gz);
  }
  fadd(i, 0, fix);
  fadd(i, 1, fiy);
  fadd(i, 2, fiz);
}

/* ----------------------------------------------------------------------
   GPU pair kernels: one team = one warp (wavefront) = one atom; lane owns
   the channels c = lane + VL s. Rounds of neighbours: the lanes stage one
   neighbour each (geometry, basis, harmonics), compacted to the pairs within
   the cutoff, in scratch; then all lanes walk the staged pairs over their
   channels, two pairs at a time (independent load and reduction chains).
------------------------------------------------------------------------- */

template <class DeviceType>
template <int LM, int CS, int AS, int TB, bool TK>
KOKKOS_INLINE_FUNCTION void PairMIRAPKokkos<DeviceType>::operator()(TagMIRAPMPPairW<LM, CS, AS, TB, TK>,
                                                                   const team_member &team) const
{
  constexpr int NY = (LM + 1) * (LM + 1), VL = MP_VL;
  const auto &M = ml;
  const int ii = team.league_rank(), lane = team.team_rank();
  const int i = d_ilist(ii);
  const int ti = d_type_map(type(i));
  const int KM = M.KM, Wr = M.Wr, W0 = M.W[0];
  // j, tj, chi | f_k | Y_lm (l >= 1); TB: j, table row, t, chi^2 | Y_lm
  const int R = mp_rec_fwd(KM, NY, TB), YO = TB ? 4 : 3 + KM;
  MIRAP_FLOAT *rec =
      (MIRAP_FLOAT *) team.team_scratch(0).get_shmem_aligned(sizeof(MIRAP_FLOAT) * (VL * R + VL), sizeof(mirap_v4));
  int *flag = (int *) (rec + VL * R);
  MIRAP_FLOAT A[CS][NY];
#pragma unroll
  for (int s = 0; s < CS; s++)
#pragma unroll
    for (int y = 0; y < NY; y++) A[s][y] = 0;
  // the half-team degrees l >= HL (AS 1, every W_l <= VL / 2 there): of two pairs, lanes 0 .. VL / 2 - 1 add the
  // first's to their channel, lane VL / 2 + c the second's to channel c (in its unused A[0] there; summed at the end)
  constexpr int HL = AS == 1 && LM >= 2 ? 2 : LM + 1;
  const bool duo = HL <= LM && M.hl <= HL;
  MIRAP_FLOAT dsum = 0;
  const int jnum = ti >= 0 ? d_numneigh(i) : 0;
  const KK_REAL xi = x(i, 0), yi = x(i, 1), zi = x(i, 2);
  const MIRAP_FLOAT rc = M.rc;
  for (int base = 0; base < jnum; base += VL) {
    // stage: lane -> neighbour base + lane; the pairs within the cutoff compacted
    int j = -1, tj = -1;
    MIRAP_FLOAT dx = 0, dy = 0, dz = 0, rsq = 0;
    if (base + lane < jnum) {
      j = d_neighbors(i, base + lane) & NEIGHMASK;
      tj = d_type_map(type(j));
      dx = x(j, 0) - xi; dy = x(j, 1) - yi; dz = x(j, 2) - zi;
      rsq = dx * dx + dy * dy + dz * dz;
    }
    const bool ok = j >= 0 && tj >= 0 && rsq < rc * rc;
    int cnt, pos;
    mp_compact(team, flag, lane, ok, pos, cnt);
    if (ok) {
      MIRAP_FLOAT *rr = rec + pos * R;
      const MIRAP_FLOAT r = Kokkos::sqrt(rsq);
      MIRAP_FLOAT chi, dchi, dq;
      const MIRAP_FLOAT re = takeover_t<TK>(r, ti * T + tj, dq);   // (the radial functions at r_eff)
      mp_envelope(re, rc, chi, dchi);
      if constexpr (TB) {
        const MIRAP_FLOAT u = re * M.tab_inv_dr;
        const int q0 = (int) u;
        mp_put_int(rr + 1, (ti * T + tj) * M.tab_nq + q0);
        rr[2] = u - (MIRAP_FLOAT) q0;
        rr[3] = chi * chi;
      } else {
        mp_basis_to<false>(re, rc, KM, rr + 3, nullptr);
        mp_put_int(rr + 1, tj);
        rr[2] = chi;
      }
      if constexpr (LM > 0) {
        MIRAP_FLOAT Y[NY];
        const MIRAP_FLOAT ir = MIRAP_FLOAT(1) / r;
        mp_harmonics_t<LM, false>(dx * ir, dy * ir, dz * ir, Y, nullptr);
        if constexpr (TB) {
#pragma unroll
          for (int q = 0; q < (NY - 1 + 3) / 4; q++)
            reinterpret_cast<mirap_v4 *>(rr + YO)[q] =
                mirap_v4{Y[1 + 4 * q], 4 * q + 2 < NY ? Y[4 * q + 2] : MIRAP_FLOAT(0),
                         4 * q + 3 < NY ? Y[4 * q + 3] : MIRAP_FLOAT(0), 4 * q + 4 < NY ? Y[4 * q + 4] : MIRAP_FLOAT(0)};
        } else {
#pragma unroll
          for (int y = 1; y < NY; y++) rr[YO + y - 1] = Y[y];
        }
      }
      mp_put_int(rr, j);
    }
    team.team_barrier();
    int p0 = 0;
    // two pairs at a time (independent load and accumulation chains)
    auto two = [&](const MIRAP_FLOAT *ra, const MIRAP_FLOAT *rb, auto dc) {
      constexpr bool D = decltype(dc)::value && HL <= LM;
      constexpr int NL = D ? HL * HL : NY;        // the harmonics both pairs need in every lane
      const int ja = mp_get_int(ra), jb = mp_get_int(rb);
      const int ca = TB ? mp_get_int(ra + 1) * Wr : (ti * T + mp_get_int(ra + 1)) * KM * Wr;
      const int cbb = TB ? mp_get_int(rb + 1) * Wr : (ti * T + mp_get_int(rb + 1)) * KM * Wr;
      const MIRAP_FLOAT chia = ra[2], chib = rb[2];        // TB: t
      const MIRAP_FLOAT *fa = ra + 3, *fb = rb + 3;
      const MIRAP_FLOAT *rh = lane < VL / 2 ? ra : rb;    // (D: the half-team degrees' record)
      MIRAP_FLOAT ya4[4 * ((NY - 1 + 3) / 4) + 1], yb4[4 * ((NY - 1 + 3) / 4) + 1], yh4[4 * ((NY - 1 + 3) / 4) + 1];
      if constexpr (TB && LM > 0) {
        mp_load_y4<NL>(ra, ya4);
        mp_load_y4<NL>(rb, yb4);
        if constexpr (D) mp_load_y4<NY>(rh, yh4);
      }
      const MIRAP_FLOAT *Ya = TB ? ya4 : ra + YO, *Yb = TB ? yb4 : rb + YO, *Yh = TB ? yh4 : rh + YO;
      dsum += TB ? ra[3] + rb[3] : chia * chia + chib * chib;
      MIRAP_FLOAT ha[CS], hb[CS], ea[CS], eb[CS];
#pragma unroll
      for (int s = 0; s < CS; s++) {
        const int c = lane + VL * s;
        const bool in = c < Wr;
        ha[s] = in ? M.h(ja, c) : MIRAP_FLOAT(0);
        hb[s] = in ? M.h(jb, c) : MIRAP_FLOAT(0);
        ea[s] = 0;
        eb[s] = 0;
        if (in) {
          if constexpr (TB) {
            MIRAP_FLOAT d_;
            ea[s] = mp_tab_eval<false>(M.tab(ca + c), chia, 0, d_) * ha[s];
            eb[s] = mp_tab_eval<false>(M.tab(cbb + c), chib, 0, d_) * hb[s];
          } else {
            MIRAP_FLOAT sa = 0, sb = 0;
            for (int k = 0; k < KM; k++) {
              sa += fa[k] * M.coef(ca + k * Wr + c);
              sb += fb[k] * M.coef(cbb + k * Wr + c);
            }
            ea[s] = chia * sa * ha[s];
            eb[s] = chib * sb * hb[s];
          }
        }
      }
#pragma unroll
      for (int s = 0; s < CS; s++) {
        const int c = lane + VL * s;
        if (c < Wr) {
          if (c < W0) A[s][0] += ea[s] + eb[s];
#pragma unroll
          for (int l = 1; l <= LM; l++)
            if (s < AS && (!D || l < HL) && c < M.W[l]) {
#pragma unroll
              for (int mm = 0; mm < 2 * l + 1; mm++)
                A[s][l * l + mm] += Ya[l * l + mm - 1] * ea[s] + Yb[l * l + mm - 1] * eb[s];
            }
        }
      }
      if constexpr (D) {
        const MIRAP_FLOAT eo = mp_shfl_xor(eb[0], VL / 2);
        const MIRAP_FLOAT eh = lane < VL / 2 ? ea[0] : eo;
        const int c = lane & (VL / 2 - 1);
#pragma unroll
        for (int l = HL; l <= LM; l++)
          if (c < M.W[l]) {
#pragma unroll
            for (int mm = 0; mm < 2 * l + 1; mm++) A[0][l * l + mm] += Yh[l * l + mm - 1] * eh;
          }
      }
    };
    for (; p0 + 1 < cnt; p0 += 2) {
      const MIRAP_FLOAT *ra = rec + p0 * R, *rb = ra + R;
      if constexpr (HL <= LM) {
        if (duo) {
          two(ra, rb, std::true_type{});
          continue;
        }
      }
      two(ra, rb, std::false_type{});
    }
    for (int p = p0; p < cnt; p++) {
      const MIRAP_FLOAT *rp = rec + p * R;
      const int jp = mp_get_int(rp), tp = mp_get_int(rp + 1);
      const MIRAP_FLOAT chi = rp[2];                       // TB: t
      const MIRAP_FLOAT *fk = rp + 3;
      MIRAP_FLOAT y4[4 * ((NY - 1 + 3) / 4) + 1];
      if constexpr (TB && LM > 0) mp_load_y4<NY>(rp, y4);
      const MIRAP_FLOAT *Y = TB ? y4 : rp + YO;
      const int cb = TB ? tp * Wr : (ti * T + tp) * KM * Wr;
      dsum += TB ? rp[3] : chi * chi;
      MIRAP_FLOAT hj[CS];
#pragma unroll
      for (int s = 0; s < CS; s++) hj[s] = lane + VL * s < Wr ? M.h(jp, lane + VL * s) : MIRAP_FLOAT(0);
#pragma unroll
      for (int s = 0; s < CS; s++) {
        const int c = lane + VL * s;
        if (c < Wr) {
          MIRAP_FLOAT e;
          if constexpr (TB) {
            MIRAP_FLOAT d_;
            e = mp_tab_eval<false>(M.tab(cb + c), chi, 0, d_) * hj[s];
          } else {
            MIRAP_FLOAT sv = 0;
            for (int k = 0; k < KM; k++) sv += fk[k] * M.coef(cb + k * Wr + c);
            e = chi * sv * hj[s];
          }
          if (c < W0) A[s][0] += e;
#pragma unroll
          for (int l = 1; l <= LM; l++)
            if (s < AS && c < M.W[l]) {
#pragma unroll
              for (int mm = 0; mm < 2 * l + 1; mm++) A[s][l * l + mm] += Y[l * l + mm - 1] * e;
            }
        }
      }
    }
    team.team_barrier();
  }
  if (duo) {     // lane VL / 2 + c's half-team sums to lane c
#pragma unroll
    for (int y = HL * HL; y < NY; y++) {
      const MIRAP_FLOAT o = mp_shfl_xor(A[0][y], VL / 2);
      if (lane < VL / 2) A[0][y] += o;
    }
  }
#pragma unroll
  for (int s = 0; s < CS; s++) {
    const int c = lane + VL * s;
    if (c < Wr) {
      if (c < W0) M.raw(ii, c) = A[s][0];
#pragma unroll
      for (int l = 1; l <= LM; l++)
        if (s < AS && c < M.W[l]) {
          const int o = W0 + M.ang_off[l];
#pragma unroll
          for (int mm = 0; mm < 2 * l + 1; mm++) M.raw(ii, o + mm * M.W[l] + c) = A[s][l * l + mm];
        }
    }
  }
  if (lane == 0) M.raw(ii, M.S) = dsum;
}

template <class DeviceType>
template <int LM, int CS, int AS, int TB, bool TK, bool VA>
KOKKOS_INLINE_FUNCTION void PairMIRAPKokkos<DeviceType>::operator()(TagMIRAPMPPairBwdW<LM, CS, AS, TB, TK, VA>,
                                                                   const team_member &team) const
{
  constexpr int NY = (LM + 1) * (LM + 1), VL = MP_VL;
  const auto &M = ml;
  const int ii = team.league_rank(), lane = team.team_rank();
  const int i = d_ilist(ii);
  const int ti = d_type_map(type(i));
  const int KM = M.KM, Wr = M.Wr, W0 = M.W[0];
  // j, tj, ux, uy, uz, 1/r, chi, dchi | f_k | df_k | Y_lm (l >= 1) | dY_lm (3 each) (TB: j, table
  // row, ux, uy, uz, 1/r, t, 2 chi dchi | (dY_x, dY_y, dY_z, Y)_lm); CH records (the pairs of a round of VL
  // neighbours staged CH at a time: less scratch per team)
  const int R = mp_rec_bwd(KM, NY, TB), CH = mp_ch, YO = TB ? 8 : 8 + 2 * KM;
  MIRAP_FLOAT *rec =
      (MIRAP_FLOAT *) team.team_scratch(0).get_shmem_aligned(sizeof(MIRAP_FLOAT) * (CH * R + VL), sizeof(mirap_v4));
  int *flag = (int *) (rec + CH * R);
  // the lane's moment adjoints; the half-team degrees l >= HL (AS 1, every W_l <= VL / 2 there): lane VL / 2 + c
  // also holds channel c's there (of two pairs, lanes 0 .. VL / 2 - 1 take the first's, the others the second's)
  constexpr int HL = AS == 1 && LM >= 2 ? 2 : LM + 1;
  const bool duo = HL <= LM && M.hl <= HL;
  MIRAP_FLOAT Ab[CS][NY];
#pragma unroll
  for (int s = 0; s < CS; s++) {
    const int c = lane + VL * s;
#pragma unroll
    for (int y = 0; y < NY; y++) Ab[s][y] = 0;
    if (c < Wr) {
      if (c < W0) Ab[s][0] = d_mp_bar(ii, c);
#pragma unroll
      for (int l = 1; l <= LM; l++)
        if (s < AS && c < M.W[l]) {
          const int o = W0 + M.ang_off[l];
#pragma unroll
          for (int mm = 0; mm < 2 * l + 1; mm++) Ab[s][l * l + mm] = d_mp_bar(ii, o + mm * M.W[l] + c);
        }
    }
  }
  if (duo && lane >= VL / 2) {
#pragma unroll
    for (int l = HL; l <= LM; l++)
      if (lane - VL / 2 < M.W[l]) {
        const int o = W0 + M.ang_off[l];
#pragma unroll
        for (int mm = 0; mm < 2 * l + 1; mm++) Ab[0][l * l + mm] = d_mp_bar(ii, o + mm * M.W[l] + lane - VL / 2);
      }
  }
  const MIRAP_FLOAT db = d_mp_bar(ii, M.S);
  MIRAP_FLOAT fix = 0, fiy = 0, fiz = 0;
  const int jnum = ti >= 0 ? d_numneigh(i) : 0;
  const KK_REAL xi = x(i, 0), yi = x(i, 1), zi = x(i, 2);
  const MIRAP_FLOAT rc = M.rc;
  // the half-team degrees of a record: (dE/de_c, its angular part) of the lane's channel lane % (VL / 2)
  auto pair_hi = [&](const MIRAP_FLOAT *rp, MIRAP_FLOAT &eb, MIRAP_FLOAT &bx, MIRAP_FLOAT &by, MIRAP_FLOAT &bz) {
    const int c = lane & (VL / 2 - 1);
    const MIRAP_FLOAT *Y = rp + YO, *dY = Y + (NY - 1);
    eb = 0; bx = 0; by = 0; bz = 0;
#pragma unroll
    for (int l = HL; l <= LM; l++)
      if (c < M.W[l]) {
#pragma unroll
        for (int mm = 0; mm < 2 * l + 1; mm++) {
          const MIRAP_FLOAT a = Ab[0][l * l + mm];
          const int y = l * l + mm - 1;
          if constexpr (TB) {
            const mirap_v4 w = reinterpret_cast<const mirap_v4 *>(rp + 8)[y];
            eb += a * w.w;
            bx += a * w.x;
            by += a * w.y;
            bz += a * w.z;
          } else {
            eb += a * Y[y];
            bx += a * dY[3 * y];
            by += a * dY[3 * y + 1];
            bz += a * dY[3 * y + 2];
          }
        }
      }
  };
  // dE/dr, dE/du (x, y, z) of one pair: the lane's channels, the degrees below lt (the others' sums in he .. hz)
  auto pair_part = [&](const MIRAP_FLOAT *rp, const int jp, const int cb, const MIRAP_FLOAT *hj, const int lt,
                       const MIRAP_FLOAT he, const MIRAP_FLOAT hx, const MIRAP_FLOAT hy, const MIRAP_FLOAT hz,
                       MIRAP_FLOAT &de, MIRAP_FLOAT &gx, MIRAP_FLOAT &gy, MIRAP_FLOAT &gz) {
    const MIRAP_FLOAT chi = rp[6], dchi = rp[7];      // TB: t, 2 chi dchi
    const MIRAP_FLOAT *fk = rp + 8, *dfk = rp + 8 + KM, *Y = rp + YO, *dY = Y + (NY - 1);
    de = 0; gx = 0; gy = 0; gz = 0;
    MIRAP_FLOAT mx = 0, my = 0, mz = 0;          // -r_ij (per-atom virial steps)
    if constexpr (VA) {
      const MIRAP_FLOAT mr = -MIRAP_FLOAT(1) / rp[5];
      mx = rp[2] * mr; my = rp[3] * mr; mz = rp[4] * mr;
    }
#pragma unroll
    for (int s = 0; s < CS; s++) {
      const int c = lane + VL * s;
      if (c < Wr) {
        MIRAP_FLOAT phi, dphi;
        if constexpr (TB)
          phi = mp_tab_eval<true>(M.tab(cb + c), chi, M.tab_inv_dr, dphi);
        else {
          MIRAP_FLOAT sv = 0, dsv = 0;
          for (int k = 0; k < KM; k++) {
            const MIRAP_FLOAT cc = M.coef(cb + k * Wr + c);
            sv += fk[k] * cc;
            dsv += dfk[k] * cc;
          }
          phi = chi * sv;
          dphi = dchi * sv + chi * dsv;
        }
        MIRAP_FLOAT eb = c < W0 ? Ab[s][0] : MIRAP_FLOAT(0), bx = 0, by = 0, bz = 0;
        if (s == 0) { eb += he; bx += hx; by += hy; bz += hz; }
#pragma unroll
        for (int l = 1; l <= LM; l++)
          if (s < AS && l < lt && c < M.W[l]) {
#pragma unroll
            for (int mm = 0; mm < 2 * l + 1; mm++) {
              const MIRAP_FLOAT a = Ab[s][l * l + mm];
              const int y = l * l + mm - 1;
              if constexpr (TB) {          // (dY_x, dY_y, dY_z, Y): one 128-bit load
                const mirap_v4 w = reinterpret_cast<const mirap_v4 *>(rp + 8)[y];
                eb += a * w.w;
                bx += a * w.x;
                by += a * w.y;
                bz += a * w.z;
              } else {
                eb += a * Y[y];
                bx += a * dY[3 * y];
                by += a * dY[3 * y + 1];
                bz += a * dY[3 * y + 2];
              }
            }
          }
        Kokkos::atomic_add(&d_mp_hbar(jp, c), eb * phi);
        if constexpr (VA) hvadd(jp, c, eb * phi, mx, my, mz);
        de += eb * hj[s] * dphi;
        const MIRAP_FLOAT e = phi * hj[s];
        gx += e * bx;
        gy += e * by;
        gz += e * bz;
      }
    }
  };
  // the pair force from the summed parts (lane 0)
  auto pair_force = [&](const MIRAP_FLOAT *rp, const int jp, MIRAP_FLOAT de, const MIRAP_FLOAT gx,
                        const MIRAP_FLOAT gy, const MIRAP_FLOAT gz) {
    const MIRAP_FLOAT ux = rp[2], uy = rp[3], uz = rp[4], ir = rp[5];
    de += TB ? db * rp[7] : MIRAP_FLOAT(2) * db * rp[6] * rp[7];
    if constexpr (TK) {                    // the radial functions are at r_eff: dE/dr = dE/dr_eff dr_eff/dr
      MIRAP_FLOAT dq;
      takeover_t<TK>(MIRAP_FLOAT(1) / ir, TB ? mp_get_int(rp + 1) / M.tab_nq : ti * T + mp_get_int(rp + 1), dq);
      de *= dq;
    }
    const MIRAP_FLOAT ud = gx * ux + gy * uy + gz * uz;
    const MIRAP_FLOAT Fx = (gx - ud * ux) * ir + de * ux;
    const MIRAP_FLOAT Fy = (gy - ud * uy) * ir + de * uy;
    const MIRAP_FLOAT Fz = (gz - ud * uz) * ir + de * uz;
    fix += Fx; fiy += Fy; fiz += Fz;
    fadd(jp, 0, -Fx);
    fadd(jp, 1, -Fy);
    fadd(jp, 2, -Fz);
    if constexpr (VA) {
      const MIRAP_FLOAT r = MIRAP_FLOAT(1) / ir;
      vpair(jp, ux * r, uy * r, uz * r, Fx, Fy, Fz);
    }
  };
  for (int base = 0; base < jnum; base += VL) {
    int j = -1, tj = -1;
    MIRAP_FLOAT dx = 0, dy = 0, dz = 0, rsq = 0;
    if (base + lane < jnum) {
      j = d_neighbors(i, base + lane) & NEIGHMASK;
      tj = d_type_map(type(j));
      dx = x(j, 0) - xi; dy = x(j, 1) - yi; dz = x(j, 2) - zi;
      rsq = dx * dx + dy * dy + dz * dz;
    }
    const bool ok = j >= 0 && tj >= 0 && rsq < rc * rc;
    int cnt, pos;
    mp_compact(team, flag, lane, ok, pos, cnt);
    for (int s0 = 0; s0 < cnt; s0 += CH) {
    const int nb = cnt - s0 < CH ? cnt - s0 : CH;
    if (ok && pos >= s0 && pos < s0 + CH) {
      MIRAP_FLOAT *rr = rec + (pos - s0) * R;
      const MIRAP_FLOAT r = Kokkos::sqrt(rsq), ir = MIRAP_FLOAT(1) / r;
      const MIRAP_FLOAT ux = dx * ir, uy = dy * ir, uz = dz * ir;
      MIRAP_FLOAT chi, dchi, dq;
      const MIRAP_FLOAT re = takeover_t<TK>(r, ti * T + tj, dq);   // (dq: in pair_force)
      mp_envelope(re, rc, chi, dchi);
      if constexpr (TB) {
        const MIRAP_FLOAT u = re * M.tab_inv_dr;
        const int q0 = (int) u;
        mp_put_int(rr + 1, (ti * T + tj) * M.tab_nq + q0);
        rr[6] = u - (MIRAP_FLOAT) q0;
        rr[7] = MIRAP_FLOAT(2) * chi * dchi;
      } else {
        mp_basis_to<true>(re, rc, KM, rr + 8, rr + 8 + KM);
        mp_put_int(rr + 1, tj);
        rr[6] = chi; rr[7] = dchi;
      }
      if constexpr (LM > 0) {
        MIRAP_FLOAT Y[NY], dY[3 * NY];
        mp_harmonics_t<LM, true>(ux, uy, uz, Y, dY);
        if constexpr (TB) {
#pragma unroll
          for (int y = 1; y < NY; y++)
            reinterpret_cast<mirap_v4 *>(rr + 8)[y - 1] = mirap_v4{dY[3 * y], dY[3 * y + 1], dY[3 * y + 2], Y[y]};
        } else {
          MIRAP_FLOAT *ry = rr + YO, *rdy = ry + (NY - 1);
#pragma unroll
          for (int y = 1; y < NY; y++) {
            ry[y - 1] = Y[y];
            rdy[3 * (y - 1)] = dY[3 * y];
            rdy[3 * (y - 1) + 1] = dY[3 * y + 1];
            rdy[3 * (y - 1) + 2] = dY[3 * y + 2];
          }
        }
      }
      mp_put_int(rr, j);
      rr[2] = ux; rr[3] = uy; rr[4] = uz; rr[5] = ir;
    }
    team.team_barrier();
    // two pairs at a time: their loads and lane sums are independent
    int p = 0;
    auto two = [&](const MIRAP_FLOAT *ra, const MIRAP_FLOAT *rb, auto dc) {
      constexpr bool D = decltype(dc)::value && HL <= LM;
      const int ja = mp_get_int(ra), jb = mp_get_int(rb);
      const int ca = TB ? mp_get_int(ra + 1) * Wr : (ti * T + mp_get_int(ra + 1)) * KM * Wr;
      const int cbb = TB ? mp_get_int(rb + 1) * Wr : (ti * T + mp_get_int(rb + 1)) * KM * Wr;
      MIRAP_FLOAT ha[CS], hb[CS];
#pragma unroll
      for (int s = 0; s < CS; s++) {
        const bool in = lane + VL * s < Wr;
        ha[s] = in ? M.h(ja, lane + VL * s) : MIRAP_FLOAT(0);
        hb[s] = in ? M.h(jb, lane + VL * s) : MIRAP_FLOAT(0);
      }
      MIRAP_FLOAT he = 0, hx = 0, hy = 0, hz = 0, ke = 0, kx = 0, ky = 0, kz = 0;
      if constexpr (D) {
        pair_hi(lane < VL / 2 ? ra : rb, he, hx, hy, hz);
        ke = mp_shfl_xor(he, VL / 2); kx = mp_shfl_xor(hx, VL / 2);
        ky = mp_shfl_xor(hy, VL / 2); kz = mp_shfl_xor(hz, VL / 2);
        if (lane >= VL / 2) { he = hx = hy = hz = 0; ke = kx = ky = kz = 0; }
      }
      MIRAP_FLOAT da, xa, ya, za, dbb, xb, yb, zb;
      pair_part(ra, ja, ca, ha, D ? HL : LM + 1, he, hx, hy, hz, da, xa, ya, za);
      pair_part(rb, jb, cbb, hb, D ? HL : LM + 1, ke, kx, ky, kz, dbb, xb, yb, zb);
      // lanes 0 and VL/2 take one pair each
      mp_lane_sum8(lane, da, xa, ya, za, dbb, xb, yb, zb);
      if ((lane & (VL / 2 - 1)) == 0) {
        const bool second = lane;
        pair_force(second ? rb : ra, second ? jb : ja, da, xa, ya, za);
      }
    };
    for (; p + 1 < nb; p += 2) {
      const MIRAP_FLOAT *ra = rec + p * R, *rb = ra + R;
      if constexpr (HL <= LM) {
        if (duo) {
          two(ra, rb, std::true_type{});
          continue;
        }
      }
      two(ra, rb, std::false_type{});
    }
    if (p < nb) {
      const MIRAP_FLOAT *ra = rec + p * R;
      const int ja = mp_get_int(ra);
      const int ca = TB ? mp_get_int(ra + 1) * Wr : (ti * T + mp_get_int(ra + 1)) * KM * Wr;
      MIRAP_FLOAT ha[CS];
#pragma unroll
      for (int s = 0; s < CS; s++) ha[s] = lane + VL * s < Wr ? M.h(ja, lane + VL * s) : MIRAP_FLOAT(0);
      MIRAP_FLOAT da, xa, ya, za;
      pair_part(ra, ja, ca, ha, LM + 1, 0, 0, 0, 0, da, xa, ya, za);
      da = mp_lane_sum(da);
      xa = mp_lane_sum(xa);
      ya = mp_lane_sum(ya);
      za = mp_lane_sum(za);
      if (lane == 0) pair_force(ra, ja, da, xa, ya, za);
    }
    team.team_barrier();
    }
  }
  if ((lane & (VL / 2 - 1)) == 0 && ti >= 0) {
    fadd(i, 0, fix);
    fadd(i, 1, fiy);
    fadd(i, 2, fiz);
  }
}

template <class DeviceType>
template <int LM, int CS, int AS, int TB, bool TK>
void PairMIRAPKokkos<DeviceType>::launch_mp_pair(int inum, bool bwd)
{
  constexpr int NY = (LM + 1) * (LM + 1);
  if (bwd) {
    const size_t scr = sizeof(MIRAP_FLOAT) * (mp_ch * mp_rec_bwd(ml.KM, NY, TB) + MP_VL) + sizeof(mirap_v4);
    auto run = [&](auto va) {
      Kokkos::TeamPolicy<DeviceType, TagMIRAPMPPairBwdW<LM, CS, AS, TB, TK, decltype(va)::value>, MPPairLB> pol(
          inum, MP_VL, 1);
      pol.set_scratch_size(0, Kokkos::PerTeam(scr));
      Kokkos::parallel_for(pol, *this);
    };
    if (vatom_on) run(std::true_type{});
    else run(std::false_type{});
  } else {
    const size_t scr = sizeof(MIRAP_FLOAT) * MP_VL * (mp_rec_fwd(ml.KM, NY, TB) + 1) + sizeof(mirap_v4);
    Kokkos::TeamPolicy<DeviceType, TagMIRAPMPPairW<LM, CS, AS, TB, TK>, MPPairLB> pol(inum, MP_VL, 1);
    pol.set_scratch_size(0, Kokkos::PerTeam(scr));
    Kokkos::parallel_for(pol, *this);
  }
}

// the instantiation for the running layer's l_max and channel slots
template <class DeviceType> void PairMIRAPKokkos<DeviceType>::launch_mp_pairs(int inum, bool bwd)
{
  if (inum <= 0) return;
  // channel slots (lane + VL s), and whether only the first holds angular channels (W_l <= VL
  // for l >= 1: the other slots' angular code and registers are dropped)
  const int cs = (ml.Wr + MP_VL - 1) / MP_VL;
  int wa = 0;
  for (int l = 1; l <= ml.L; l++) wa = ml.W[l] > wa ? ml.W[l] : wa;
  const bool a1 = wa <= MP_VL;
  // the radial functions from the spline tables in single precision (always there: upload_mp), from the basis
  // in double; one instantiation per build
  constexpr int TBV = sizeof(MIRAP_FLOAT) == 4 ? 1 : 0;
  if (TBV != (ml.tab_nq > 0 ? 1 : 0)) error->one(FLERR, "mirap/kk: message spline tables out of step");
#define MIRAP_MP_TB(LMV, CSV, ASV) launch_mp_pair<LMV, CSV, ASV, TBV, TKV>(inum, bwd)
#define MIRAP_MP_CS(LMV)                                                                   \
  switch (cs) {                                                                            \
    case 1: MIRAP_MP_TB(LMV, 1, 1); break;                                                 \
    case 2: a1 ? MIRAP_MP_TB(LMV, 2, 1) : MIRAP_MP_TB(LMV, 2, 2); break;                   \
    case 3: a1 ? MIRAP_MP_TB(LMV, 3, 1) : MIRAP_MP_TB(LMV, 3, 3); break;                   \
    default: a1 ? MIRAP_MP_TB(LMV, 4, 1) : MIRAP_MP_TB(LMV, 4, 4); break;                  \
  }
  with_tk([&](auto tk) {
    constexpr bool TKV = decltype(tk)::value;
    switch (ml.L) {
      case 0: MIRAP_MP_CS(0) break;
      case 1: MIRAP_MP_CS(1) break;
      case 2: MIRAP_MP_CS(2) break;
      case 3: MIRAP_MP_CS(3) break;
      default: MIRAP_MP_CS(4) break;
    }
  });
#undef MIRAP_MP_CS
#undef MIRAP_MP_TB
}

/* ----------------------------------------------------------------------
   the architecture-independent readout (mirap_dr2_kk.h) of a message layer
   without a generated readout. MIRAP_KK_DR2=0: the generic kernels instead;
   2: also where a generated readout matches; 3: as 2, checked against the
   generic kernels (tests)
------------------------------------------------------------------------- */

template <class DeviceType> std::string PairMIRAPKokkos<DeviceType>::setup_mp_dr2(int t)
{
  using namespace MIRAPKK_dr2;
  const char *e = std::getenv("MIRAP_KK_DR2");
  mp_dr2_mode = e && e[0] ? std::atoi(e) : 1;
  if (mp_dr2_mode == 0 || (mp_gen_of[t] && mp_dr2_mode < 2 && mp_dr2_below <= 0)) return "";
  const MIRAPKK::MirapMessage &ms = model.mp[t];
  auto *r = new Readout<DeviceType>();
  std::string why;
  const char *zg = std::getenv("MIRAP_KK_DR2_ZBG");
  if (!fit<DeviceType>(ms.ro, T, 0, true, zg && zg[0] == '1', r->S, why)) {
    delete r;
    return why;
  }
  // the staged coefficients and the (scale, shift) of every feature
  const std::vector<double> c = coef_layout(r->S, ms.ro);
  const int Dm = ms.ro.D;
  Kokkos::View<MIRAP_FLOAT *, DeviceType> dc("mirap:mp_dr2_coef", c.empty() ? 1 : c.size());
  Kokkos::View<MIRAP_FLOAT *, DeviceType> ds("mirap:mp_dr2_ss", 2 * Dm);
  auto hc = Kokkos::create_mirror_view(dc);
  auto hs = Kokkos::create_mirror_view(ds);
  for (size_t k = 0; k < c.size(); k++) hc(k) = (MIRAP_FLOAT) c[k];
  for (int f = 0; f < Dm; f++) {
    hs(2 * f) = (MIRAP_FLOAT) ms.m_inv_std[f];
    hs(2 * f + 1) = (MIRAP_FLOAT) (-ms.m_mean[f] * ms.m_inv_std[f]);
  }
  Kokkos::deep_copy(dc, hc);
  Kokkos::deep_copy(ds, hs);
  r->coef = dc;
  r->ss = ds;
  mp_dr2[t] = r;
  return "";
}

template <class DeviceType> void PairMIRAPKokkos<DeviceType>::launch_mp_dr2(int inum, bool bwd)
{
  using namespace MIRAPKK_dr2;
  Readout<DeviceType> &r = *mp_dr2[mp_layer_now];
  const int q0 = ml.qoff, Dm = ml.D;
  r.raw = ml.raw;
  r.q = Kokkos::subview(d_q, Kokkos::ALL, Kokkos::make_pair(q0, q0 + Dm));
  r.qbar = Kokkos::subview(d_qbar, Kokkos::ALL, Kokkos::make_pair(q0, q0 + Dm));
  r.abar = d_mp_bar;
  r.ilist = d_ilist;
  r.type = type;
  r.type_map = d_type_map;
  r.lin = lin_bwd ? d_linear : t_float_1d_ra();
  r.lin_ld = Dfit;
  r.lin_off = q0;
  r.n = inum;
  launch(r, bwd);
  if (mp_dr2_mode != 3) return;
  // (tests) the generic kernel's result next to dr2's: the largest difference per column, the worst
  // columns printed; the generic result is kept
  t_float_2d_left out = bwd ? d_mp_bar : d_q;
  t_float_2d_left keep("mirap:mp_dr2_check", out.extent(0), out.extent(1));
  Kokkos::deep_copy(keep, out);
  if (bwd) Kokkos::parallel_for(Kokkos::RangePolicy<DeviceType, TagMIRAPMPRdBwd>(0, inum), *this);
  else Kokkos::parallel_for(Kokkos::RangePolicy<DeviceType, TagMIRAPMPRdFwd>(0, inum), *this);
  const int c0 = bwd ? 0 : q0, c1 = bwd ? ml.S + 1 : q0 + Dm;
  auto h_new = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), keep);
  auto h_ref = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), out);
  double worst = 0;
  int nbad = 0;
  for (int c = c0; c < c1; c++) {
    double dmax = 0, scale = 1e-12;
    int at = 0;
    for (int i = 0; i < inum; i++) {
      const double d = std::fabs((double) h_new(i, c) - (double) h_ref(i, c));
      scale = std::max(scale, std::fabs((double) h_ref(i, c)));
      if (d > dmax) {
        dmax = d;
        at = i;
      }
    }
    worst = std::max(worst, dmax / scale);
    if (dmax > 1e-4 * scale && nbad++ < 8)
      utils::logmesg(lmp, "mirap/kk mp dr2 check {} (layer {}): column {} atom {}: dr2 {} generic {} (scale {})\n",
                     bwd ? "backward" : "forward", mp_layer_now + 1, c, at, (double) h_new(at, c),
                     (double) h_ref(at, c), scale);
  }
  utils::logmesg(lmp, "mirap/kk mp dr2 check {} (layer {}): {} columns, {} differ, largest relative difference "
                 "{:.2e}\n", bwd ? "backward" : "forward", mp_layer_now + 1, c1 - c0, nbad, worst);
}

// the readout of the running layer: dr2 when set up for it (with a generated version too: below
// mp_dr2_below atoms), else its generated version (partitioned or thread per atom) when one
// matches, else the generic kernels
template <class DeviceType> void PairMIRAPKokkos<DeviceType>::launch_mp_readout(int inum, bool bwd)
{
  if (inum <= 0) return;
  if (mp_dr2[mp_layer_now] && (!mp_gen_of[mp_layer_now] || mp_dr2_mode >= 2 || inum < mp_dr2_below)) {
    launch_mp_dr2(inum, bwd);
    return;
  }
  const int g = mp_gen_of[mp_layer_now];
  if constexpr (gen_built) {      // (braces: avoids an nvcc problem with a bare nested if)
    if (g >= 1 && g <= 3) {          // (pair_mirap_kokkos_mpgen.h)
      if (bwd) mp_gen_readout(g, std::true_type{}, inum);
      else mp_gen_readout(g, std::false_type{}, inum);
      return;
    }
  }
  if (bwd) Kokkos::parallel_for(Kokkos::RangePolicy<DeviceType, TagMIRAPMPRdBwd>(0, inum), *this);
  else Kokkos::parallel_for(Kokkos::RangePolicy<DeviceType, TagMIRAPMPRdFwd>(0, inum), *this);
}

/* ----------------------------------------------------------------------
   halo exchanges of the running layer: h forward, dE/dh reverse
   (k = mp_comm_k values per atom). The device versions run when the pair
   style runs on a device; the host versions otherwise (host backends,
   classic communication)
------------------------------------------------------------------------- */

template <class DeviceType>
int PairMIRAPKokkos<DeviceType>::pack_forward_comm_kokkos(int n, DAT::tdual_int_1d k_sendlist,
                                                          mirapkk::comm_buf_t &buf, int, int *)
{
  auto list = k_sendlist.template view<DeviceType>();
  auto b = buf.template view<DeviceType>();
  auto h = ml.h;
  const int k = mp_comm_k;
  // (one value per thread: coalesced)
  Kokkos::parallel_for(
      Kokkos::RangePolicy<typename DeviceType::execution_space>(0, n * k),
      KOKKOS_LAMBDA(const int e) { b(e) = h(list(e / k), e % k); });
  return n * k;
}

template <class DeviceType>
void PairMIRAPKokkos<DeviceType>::unpack_forward_comm_kokkos(int n, int first, mirapkk::comm_buf_t &buf)
{
  auto b = buf.template view<DeviceType>();
  auto h = ml.h;
  const int k = mp_comm_k;
  Kokkos::parallel_for(
      Kokkos::RangePolicy<typename DeviceType::execution_space>(0, n * k),
      KOKKOS_LAMBDA(const int e) { h(first + e / k, e % k) = (MIRAP_FLOAT) b(e); });
}

template <class DeviceType>
int PairMIRAPKokkos<DeviceType>::pack_reverse_comm_kokkos(int n, int first, mirapkk::comm_buf_t &buf)
{
  auto b = buf.template view<DeviceType>();
  auto hb = d_mp_hbar;
  const int k = mp_comm_k;
  Kokkos::parallel_for(
      Kokkos::RangePolicy<typename DeviceType::execution_space>(0, n * k),
      KOKKOS_LAMBDA(const int e) { b(e) = hb(first + e / k, e % k); });
  return n * k;
}

template <class DeviceType>
void PairMIRAPKokkos<DeviceType>::unpack_reverse_comm_kokkos(int n, DAT::tdual_int_1d k_sendlist,
                                                             mirapkk::comm_buf_t &buf)
{
  auto list = k_sendlist.template view<DeviceType>();
  auto b = buf.template view<DeviceType>();
  auto hb = d_mp_hbar;
  const int k = mp_comm_k;
  // (one swap's list holds every atom once: no two threads add to the same row)
  Kokkos::parallel_for(
      Kokkos::RangePolicy<typename DeviceType::execution_space>(0, n * k),
      KOKKOS_LAMBDA(const int e) { hb(list(e / k), e % k) += (MIRAP_FLOAT) b(e); });
}

// the host side of an exchange: the first host pack / unpack copies the array to the host
// (once for all swaps), mp_host_end copies it back after the exchange
template <class DeviceType> void PairMIRAPKokkos<DeviceType>::mp_host_begin(bool fwd)
{
  if (mp_hm_state) return;
  Kokkos::fence();
  const auto &src = fwd ? ml.h : d_mp_hbar;
  mp_hm = Kokkos::create_mirror_view(src);
  Kokkos::deep_copy(mp_hm, src);
  mp_hm_state = 1;
}

template <class DeviceType> void PairMIRAPKokkos<DeviceType>::mp_host_end(bool fwd)
{
  if (!mp_hm_state) return;
  Kokkos::deep_copy(fwd ? ml.h : d_mp_hbar, mp_hm);
  mp_hm_state = 0;
}

template <class DeviceType>
int PairMIRAPKokkos<DeviceType>::pack_forward_comm(int n, int *list, double *buf, int, int *)
{
  mp_host_begin(true);
  const int k = mp_comm_k;
  for (int m = 0; m < n; m++)
    for (int c = 0; c < k; c++) buf[m * k + c] = mp_hm(list[m], c);
  return n * k;
}

template <class DeviceType> void PairMIRAPKokkos<DeviceType>::unpack_forward_comm(int n, int first, double *buf)
{
  mp_host_begin(true);
  const int k = mp_comm_k;
  for (int m = 0; m < n; m++)
    for (int c = 0; c < k; c++) mp_hm(first + m, c) = (MIRAP_FLOAT) buf[m * k + c];
}

template <class DeviceType> int PairMIRAPKokkos<DeviceType>::pack_reverse_comm(int n, int first, double *buf)
{
  mp_host_begin(false);
  const int k = mp_comm_k;
  for (int m = 0; m < n; m++)
    for (int c = 0; c < k; c++) buf[m * k + c] = mp_hm(first + m, c);
  return n * k;
}

template <class DeviceType> void PairMIRAPKokkos<DeviceType>::unpack_reverse_comm(int n, int *list, double *buf)
{
  mp_host_begin(false);
  const int k = mp_comm_k;
  for (int m = 0; m < n; m++)
    for (int c = 0; c < k; c++) mp_hm(list[m], c) += (MIRAP_FLOAT) buf[m * k + c];
}

namespace LAMMPS_NS {
#define MIRAP_MP_INSTANTIATE(DT)                                                                                  \
  template void PairMIRAPKokkos<DT>::upload_mp();                                                              \
  template void PairMIRAPKokkos<DT>::mp_host_begin(bool);                                                      \
  template void PairMIRAPKokkos<DT>::mp_host_end(bool);                                                        \
  template void PairMIRAPKokkos<DT>::grow_mp(int);                                                             \
  template void PairMIRAPKokkos<DT>::mp_forward(int);                                                          \
  template void PairMIRAPKokkos<DT>::mp_backward(int);                                                         \
  template void PairMIRAPKokkos<DT>::compute_stream_mp(int, int);                                              \
  template void PairMIRAPKokkos<DT>::mp_virial(int, int);                                                      \
  template int PairMIRAPKokkos<DT>::pack_forward_comm_kokkos(int, DAT::tdual_int_1d, mirapkk::comm_buf_t &, int, \
                                                             int *);                                           \
  template void PairMIRAPKokkos<DT>::unpack_forward_comm_kokkos(int, int, mirapkk::comm_buf_t &);              \
  template int PairMIRAPKokkos<DT>::pack_reverse_comm_kokkos(int, int, mirapkk::comm_buf_t &);                 \
  template void PairMIRAPKokkos<DT>::unpack_reverse_comm_kokkos(int, DAT::tdual_int_1d, mirapkk::comm_buf_t &); \
  template int PairMIRAPKokkos<DT>::pack_forward_comm(int, int *, double *, int, int *);                       \
  template void PairMIRAPKokkos<DT>::unpack_forward_comm(int, int, double *);                                  \
  template int PairMIRAPKokkos<DT>::pack_reverse_comm(int, int, double *);                                     \
  template void PairMIRAPKokkos<DT>::unpack_reverse_comm(int, int *, double *);
MIRAP_MP_INSTANTIATE(LMPDeviceType)
#ifdef LMP_KOKKOS_GPU
MIRAP_MP_INSTANTIATE(LMPHostType)
#endif
#undef MIRAP_MP_INSTANTIATE
}  // namespace LAMMPS_NS
