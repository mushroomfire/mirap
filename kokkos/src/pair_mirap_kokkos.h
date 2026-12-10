/* -*- c++ -*- ----------------------------------------------------------
   Copyright 2025 Yongchao Wu
   This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
   If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

   pair_style mirap/kk : MIRAP machine-learning potential (mirap),
   Kokkos (Serial / OpenMP / CUDA / HIP from one source).

   Per MD step, one thread per local atom in every kernel:
     BuildLists   compact radial / angular lists from the full list
     Descriptor   radial type sums G[b][k] = sum_{j of type b} chi f_k,
                  raw angular moments X_lmc = sum_j Y_lm(r^) amp_c(r),
                  coordination sums d0 = sum chi^2 (radial list), dA = sum chi^2 (angular list)
     AtomForward  contraction A0 = G C_rad, normalisation, channel mix,
                  probes, the feature program -> standardised q
     Fitting      shared MLP (per-element first bias and output): E_i, dE/dq
     AtomBackward the feature program backwards -> adjoints of G, X, d0, dA
     Force        per pair g_ij = dE_i/dr_ij from the adjoints;
                  F_i += g_ij, F_j -= g_ij (atomic; ghosts via newton)
   The virial is LAMMPS' f dot r over owned and ghost atoms.
------------------------------------------------------------------------- */

#ifdef PAIR_CLASS
// clang-format off
PairStyle(mirap/kk,PairMIRAPKokkos<LMPDeviceType>);
PairStyle(mirap/kk/device,PairMIRAPKokkos<LMPDeviceType>);
PairStyle(mirap/kk/host,PairMIRAPKokkos<LMPHostType>);
// clang-format on
#else

#ifndef LMP_PAIR_MIRAP_KOKKOS_H
#define LMP_PAIR_MIRAP_KOKKOS_H

#include "kokkos_base.h"
#include "kokkos_type.h"
#include "neigh_list_kokkos.h"
#include "pair.h"
#include "pair_kokkos.h"

#include "mirap_compat.h"
#include "mirap_model_kk.h"

// the generated readouts of this build (kokkos/tools/gen_atom.py), one per slot: 1, 2, 4 and 5
// the S, M, L and XL tiers (kokkos/src, every build), 3 one more architecture (MIRAP_GEN_DIR,
// optional)
#include "mirap_gen1.h"
#include "mirap_gen2.h"
#if __has_include("mirap_gen3.h")
#include "mirap_gen3.h"
#endif
#include "mirap_gen4.h"
#include "mirap_gen5.h"

#include <type_traits>
#include <utility>

#ifdef MIRAP_DOUBLE
typedef double MIRAP_FLOAT;
#else
typedef float MIRAP_FLOAT;
#endif

// barriers the generated code puts between its parts (empty asm: values / memory
// operations are not moved across them; nothing on the host)
#if defined(__CUDA_ARCH__) && defined(MIRAP_DOUBLE)
#define MIRAP_OPAQUE(x) asm volatile("" : "+d"(x))
#elif defined(__CUDA_ARCH__)
#define MIRAP_OPAQUE(x) asm volatile("" : "+f"(x))
#else
#define MIRAP_OPAQUE(x) ((void) 0)
#endif

// dE/dq^_c of atom ii (element ti) in the readouts' backward: the net's adjoint (d_qbar) plus
// the linear term's v_ti,c (saves a separate pass over d_qbar)
#define MIRAP_QBAR(c) (lin_bwd ? d_qbar(ii, c) + d_linear(ti * Dfit + (c)) : d_qbar(ii, c))

// the coefficients of the generated readouts by value (MIRAPGenConst): room for the largest slot
#define MIRAP_KC_A 1
#if defined(MIRAP_GEN1_NCONST) && MIRAP_GEN1_NCONST > MIRAP_KC_A
#define MIRAP_KC_B MIRAP_GEN1_NCONST
#else
#define MIRAP_KC_B MIRAP_KC_A
#endif
#if defined(MIRAP_GEN2_NCONST) && MIRAP_GEN2_NCONST > MIRAP_KC_B
#define MIRAP_KC_C MIRAP_GEN2_NCONST
#else
#define MIRAP_KC_C MIRAP_KC_B
#endif
#if defined(MIRAP_GEN4_NCONST) && MIRAP_GEN4_NCONST > MIRAP_KC_C
#define MIRAP_KC_D MIRAP_GEN4_NCONST
#else
#define MIRAP_KC_D MIRAP_KC_C
#endif
#if defined(MIRAP_GEN5_NCONST) && MIRAP_GEN5_NCONST > MIRAP_KC_D
#define MIRAP_KC_E MIRAP_GEN5_NCONST
#else
#define MIRAP_KC_E MIRAP_KC_D
#endif
#if defined(MIRAP_GEN3_NCONST) && MIRAP_GEN3_NCONST > MIRAP_KC_E
#define MIRAP_KC_MAX MIRAP_GEN3_NCONST
#else
#define MIRAP_KC_MAX MIRAP_KC_E
#endif

namespace MIRAPKK_dr2 {
template <class> struct Readout;             // mirap_dr2_kk.h
}

namespace LAMMPS_NS {

// position, model type and owner (the local atom a ghost images; itself
// for an owned atom) of one atom: one 32-byte sector per neighbour gather
template <class R> struct alignas(4 * sizeof(R)) MIRAPPos {
  R x, y, z;
  int t, o;
};

// dimensions at compile time for the fast kernels: Dims<0> the fast-path bounds (runtime
// sizes, guarded loops), Dims<N> those of the generated readout of slot N (exact bounds)
namespace MIRAPKK_gen {
// the fast kernels take the elements in blocks of TB (the radial type sums of a block in
// registers): any number of elements, one pass over the pairs per block
constexpr int TB = 4;
template <int TIER> struct Dims {
  static constexpr int KR = 12, L = 4, WA = 12;
  static KOKKOS_INLINE_FUNCTION constexpr int w(int) { return 1; }
};
#define MIRAP_GEN_DIMS_OF(N)                                                                                \
  template <> struct Dims<N> {                                                                              \
    static constexpr int KR = MIRAP_GEN##N##_KR, L = MIRAP_GEN##N##_L, WA = MIRAP_GEN##N##_WA;              \
    static KOKKOS_INLINE_FUNCTION constexpr int w(int l)                                                    \
    {                                                                                                       \
      return l == 0 ? MIRAP_GEN##N##_W0 : l == 1 ? MIRAP_GEN##N##_W1 : l == 2 ? MIRAP_GEN##N##_W2           \
          : l == 3 ? MIRAP_GEN##N##_W3 : l == 4 ? MIRAP_GEN##N##_W4 : 0;                                    \
    }                                                                                                       \
  };
#ifdef MIRAP_GEN1_DIMS
MIRAP_GEN_DIMS_OF(1)
#endif
#ifdef MIRAP_GEN2_DIMS
MIRAP_GEN_DIMS_OF(2)
#endif
#ifdef MIRAP_GEN3_DIMS
MIRAP_GEN_DIMS_OF(3)
#endif
#ifdef MIRAP_GEN4_DIMS
MIRAP_GEN_DIMS_OF(4)
#endif
#ifdef MIRAP_GEN5_DIMS
MIRAP_GEN_DIMS_OF(5)
#endif
#undef MIRAP_GEN_DIMS_OF
// angular moments of degrees below l, and all of them
template <int TIER> KOKKOS_INLINE_FUNCTION constexpr int ang_off(int l)
{
  int s = 0;
  for (int q = 1; q < l; q++) s += (2 * q + 1) * Dims<TIER>::w(q);
  return s;
}
template <int TIER> constexpr int S_ang = ang_off<TIER>(Dims<TIER>::L + 1);
}  // namespace MIRAPKK_gen

// team scratch layout of TagMIRAPAngPairs (dimensions of a generated readout):
// rows padded to channel quads (128-bit loads), block strides of an odd
// number of quads (successive blocks start in different bank groups)
namespace MIRAPKK_angp {
KOKKOS_INLINE_FUNCTION constexpr int odd4(int n) { return (n / 4) % 2 ? n : n + 4; }
template <int TIER> struct AngP {
  using GD = MIRAPKK_gen::Dims<TIER>;
  static KOKKOS_INLINE_FUNCTION constexpr int wp(int l) { return (GD::w(l) + 3) / 4 * 4; }
  static KOKKOS_INLINE_FUNCTION constexpr int xo(int l)
  {
    int s = 0;
    for (int q = 1; q < l; q++) s += (2 * q + 1) * wp(q);
    return s;
  }
  static constexpr int WQ = (GD::WA + 3) / 4;             // channel quads
  static constexpr int CST = odd4(GD::KR * WQ * 4);       // coefficient block of one element pair: [k][e]
  static constexpr int SP = xo(GD::L + 1);                // padded adjoint rows of one atom: [l][m][e]
  // + F_i (3) and the dA adjoint; from RB the radial adjoints (radf: the radial forces of the
  // angular pairs here): the type sums' [b][k] (TB blocks) and that of sum chi^2
  static constexpr int RB = SP + 4;
  static constexpr int SW = odd4(RB + (MIRAPKK_gen::TB * GD::KR + 4) / 4 * 4);
  // the staged descriptor by degree groups (CB = 0): the last degree of the first
  // group, which splits the angular moments most evenly (one group up to 100 moments)
  static KOKKOS_INLINE_FUNCTION constexpr int deg_split()
  {
    const int tot = MIRAPKK_gen::S_ang<TIER>;
    if (tot <= 100) return GD::L;
    int best = GD::L, cost = tot;
    for (int l = 1; l < GD::L; l++) {
      const int a = MIRAPKK_gen::ang_off<TIER>(l + 1), c = a > tot - a ? a : tot - a;
      if (c < cost) { cost = c; best = l; }
    }
    return best;
  }
  static KOKKOS_INLINE_FUNCTION constexpr int wmax(int la, int lz)
  {
    int m = 0;
    for (int l = la; l <= lz; l++) m = GD::w(l) > m ? GD::w(l) : m;
    return m;
  }
};
// Schmidt normalisation of Y_lm and the double factorial (2m - 1)!!, as harmonics_t
KOKKOS_INLINE_FUNCTION constexpr double csqrt(double x)
{
  double r = x > 1 ? x : 1;
  for (int i = 0; i < 80; i++) r = 0.5 * (r + x / r);
  return r;
}
KOKKOS_INLINE_FUNCTION constexpr double hnrm(int l, int m)
{
  double ratio = 1;
  for (int k = l - m + 1; k <= l + m; k++) ratio /= double(k);
  return csqrt((m == 0 ? 1.0 : 2.0) * ratio);
}
KOKKOS_INLINE_FUNCTION constexpr double dfact(int m)
{
  double d = 1;
  for (int k = 1; k < 2 * m; k += 2) d *= double(k);
  return d;
}
// f(integral_constant<int, I>) for I = 0 .. N-1: loop indices that are
// constant expressions (offsets and coefficients folded at compile time)
template <class F, int... I>
KOKKOS_FORCEINLINE_FUNCTION void static_for_impl(F &&f, std::integer_sequence<int, I...>)
{
  (f(std::integral_constant<int, I>{}), ...);
}
template <int N, class F> KOKKOS_FORCEINLINE_FUNCTION void static_for(F &&f)
{
  static_for_impl(static_cast<F &&>(f), std::make_integer_sequence<int, N>{});
}
}  // namespace MIRAPKK_angp

// index of the lowest set bit (m != 0)
KOKKOS_FORCEINLINE_FUNCTION int mirap_ctz(const unsigned m)
{
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
  return __ffs(m) - 1;
#else
  return __builtin_ctz(m);
#endif
}

// four channels (one 128-bit load in single precision)
struct alignas(4 * sizeof(MIRAP_FLOAT)) mirap_v4 {
  MIRAP_FLOAT x, y, z, w;
};

// one message-passing layer on the device (MIRAPKK::MirapMessage): sizes, the
// layer's model arrays and its per-step buffers. The pair style keeps every
// layer in a host-side list and copies the running one into its member ml
// (static member accesses in the kernels)
template <class DeviceType> struct MIRAPMsg {
  typedef Kokkos::View<const MIRAP_FLOAT *, DeviceType, Kokkos::MemoryTraits<Kokkos::RandomAccess>> fv;
  typedef Kokkos::View<const int *, DeviceType, Kokkos::MemoryTraits<Kokkos::RandomAccess>> iv;
  int L = 0, KM = 0, Wr = 0, S = 0;
  int k = 0, hidden = 0, n1 = 0, d_in = 0, D = 0, qoff = 0;
  MIRAP_FLOAT rc = 0;
  int W[MIRAPKK::MAX_L + 1] = {0}, ang_off[MIRAPKK::MAX_L + 1] = {0}, zx_off[MIRAPKK::MAX_L + 1] = {0};
  int zp_off[MIRAPKK::MAX_L + 1] = {0}, K[MIRAPKK::MAX_L + 1] = {0}, probe_identity[MIRAPKK::MAX_L + 1] = {0};
  int mix_off[MIRAPKK::MAX_L + 1] = {0}, probe_off[MIRAPKK::MAX_L + 1] = {0};
  int Z_size = 0, n_inter = 0, n_scalar = 0, n_quad = 0, n_cub = 0, n_inter_terms = 0, n_sq = 0;
  // the GPU pair kernels' half-team degrees: from hl on every W_l fits half a warp (L + 1: none)
  int hl = 0;
  fv coef, w1, b1, w2, mix, probe, quad_c, cub_c, inter_c, m_mean, m_inv_std, m_shift;
  iv quad_f, quad_u, quad_v, cub_f, cub_u, cub_v, cub_w, inter_k, inter_u, inter_v, sq_f, sq_k;
  // h of the owned atoms and (forward communication) the ghosts, [atom][c]
  Kokkos::View<MIRAP_FLOAT **, Kokkos::LayoutRight, DeviceType> h;
  // raw moments and sum chi^2 [ii][s] (s = S), the first feature-net GEMM's output
  Kokkos::View<MIRAP_FLOAT **, Kokkos::LayoutLeft, DeviceType> raw, z1;
  // the radial functions G_c(r) = chi(r) sum_k f_k(r) coef[ti][tj][k][c] as cubic Hermite
  // splines on the knots r = q dr (the GPU pair kernels; empty: basis and coefficients per
  // pair): per interval q and channel c the cubic in t = r / dr - q, [ti tj][q][c]
  Kokkos::View<const mirap_v4 *, DeviceType, Kokkos::MemoryTraits<Kokkos::RandomAccess>> tab;
  int tab_nq = 0;
  MIRAP_FLOAT tab_inv_dr = 0;
};

namespace MIRAPKK_limits {
constexpr int MAX_STAGE = 8192;  // coefficient tables staged in team scratch (floats; larger: read in place)
constexpr int MAX_K = 16;        // basis size
constexpr int MAX_WA = 64;       // angular amplitude channels
constexpr int MAX_W0 = 64;       // scalar channels
constexpr int MAX_SANG = 512;    // raw angular moments
constexpr int MAX_Z = 768;       // Z buffer
constexpr int MAX_D = 1024;      // descriptor (XL: 824)
constexpr int MAX_INTER = 256;   // coupled equivariant components
constexpr int MAX_H = 256;       // hidden neurons per layer
constexpr int MAX_Y = 49;        // (L_max + 1)^2 for L_max = 6
// message layers (the generic thread-per-atom kernels' per-thread arrays)
constexpr int MAX_MW = 128;      // radial channels W_r
constexpr int MAX_MK = 16;       // basis size
constexpr int MAX_MS = 1024;     // raw moments S
constexpr int MAX_MZ = 1024;     // Z buffer
constexpr int MAX_MI = 512;      // coupled equivariant components
}  // namespace MIRAPKK_limits

struct TagMIRAPBuildLists {};
struct TagMIRAPDescriptor {};
struct TagMIRAPAtomForward {};
struct TagMIRAPFitting {};
struct TagMIRAPLinear {};
struct TagMIRAPAtomBackward {};
struct TagMIRAPForce {};
template <int H> struct TagMIRAPFit1 {};   // one hidden layer of H neurons, thread per atom
// fast paths (l_max <= 4, K <= 12, shared angular amplitudes):
// thread per atom, all per-pair and per-atom accumulators in registers
struct TagMIRAPDescFast {};
// the radial pair forces alone (the angular ones by TagMIRAPAngFlat / AngPairs):
// the angular code, dead in this pass, is not compiled in (fewer registers)
struct TagMIRAPForceRad {};
// TIER: the fast kernels for the dimensions of the generated readout of slot TIER (1..5; 0: the
// fast-path bounds with runtime sizes). TK: the model has the ZBL takeover (takeover_t; a model
// without it runs kernels without its code)
template <int TIER, bool TK> struct TagMIRAPForceRadG {};
// the fast descriptor with the angular coefficient table staged in team scratch
template <int CB, int TIER, bool TK> struct TagMIRAPDescFastT {};   // CB: angular channels per block
struct TagMIRAPPackPos {};        // pack positions and model types for the gathers
// angular forces with the pairs of several atoms flattened over one team
template <int TIER, bool TK> struct TagMIRAPAngFlat {};
// angular forces, the dimensions of a generated readout: every team takes the same
// number of consecutive pairs (global pair offsets), channel quads as 128-bit
// scratch loads, the harmonics recurrence fused into the adjoint contraction
template <int TIER, bool TK> struct TagMIRAPAngPairs {};
// ZBL on the angular pairs (thread per atom, full list, atomic forces)
template <bool P> struct TagMIRAPZbl {};
// shared fitting net as GEMMs (all weights shared; silu): bias +
// activation of layer fl (the last layer also energy and output adjoint),
// adjoint through layer fl's activation
struct TagMIRAPFitAct {};
struct TagMIRAPFitBack {};
// the FP32 silu passes (fit_rz layout), two consecutive atoms per thread (64-bit
// loads and stores), the layer kind at compile time (LAST: energy and output adjoint)
template <bool LAST> struct TagMIRAPFitActS {};
struct TagMIRAPFitBackS {};
// message-passing layers (MIRAP-MP, pair_mirap_kokkos_mp.cpp): the feature net's
// elementwise passes (bias + silu; bias -> h of the owned atoms; their
// adjoints), the moment pass over the full list (owned atoms), the generic
// readout forward / backward, the pair backward (forces, dE/dh of the neighbours)
struct TagMIRAPMPFeatAct {};
struct TagMIRAPMPFeatOut {};
struct TagMIRAPMPFeatBack {};
struct TagMIRAPMPFeatBack2 {};
struct TagMIRAPMPFeatOutT {};
struct TagMIRAPMPFeatBackT {};
struct TagMIRAPMPPair {};
struct TagMIRAPMPRdFwd {};
struct TagMIRAPMPRdBwd {};
struct TagMIRAPMPPairBwd {};
// GPU versions of the moment pass and the pair backward: one warp (wavefront) per
// atom, the lanes over the radial channels c = lane + VL s (s < CS), the neighbours'
// geometry staged in team scratch by the lanes over pairs; dE/dh_j atomics coalesced
// over the channels. LM: the layer's l_max; TB: the radial functions from the layer's spline
// table (MIRAPMsg::tab) instead of the basis and coefficients; TK: the ZBL takeover; VA: the
// per-atom virial's sums (steps that ask for it only: the other steps run the kernel without them)
template <int LM, int CS, int AS, int TB, bool TK> struct TagMIRAPMPPairW {};
template <int LM, int CS, int AS, int TB, bool TK, bool VA> struct TagMIRAPMPPairBwdW {};
// generated readouts of the message layers (kokkos/tools/gen_atom.py: mirap_gen_mp<G>_*.inc,
// one per distinct layer program G = 1..3), thread per atom and warp-partitioned teams
template <int G> struct TagMIRAPMPGenFwd {};
template <int G> struct TagMIRAPMPGenBwd {};
template <int G> struct TagMIRAPMPGenFwdW {};
template <int G> struct TagMIRAPMPGenBwdW {};
// generated straight-line readout of slot N (kokkos/tools/gen_atom.py; pair_mirap_kokkos_gen<N>.cpp),
// thread per atom
template <int N> struct TagMIRAPGenFwd {};
template <int N> struct TagMIRAPGenBwd {};
// warp-partitioned team readout (kokkos/tools/gen_atom.py: mirap_gen<N>_fwdw.inc, mirap_gen<N>_bwdw.inc;
// MIRAP_KK_GENW bit mask: 1 forward, 2 backward): sub-teams of 32 atoms (one per lane)
// and MIRAP_GEN<N>_P warps, the atoms' Z in team scratch, each warp its own straight-line
// part of the readout
template <int N> struct TagMIRAPGenFwdW {};
template <int N> struct TagMIRAPGenBwdW {};

template <class DeviceType> class PairMIRAPKokkos : public Pair, public KokkosBase {
 public:
  typedef DeviceType device_type;
  typedef ArrayTypes<DeviceType> AT;
  typedef mirapkk::types<DeviceType> KK;
  typedef typename KK::value_type KK_REAL;     // positions / forces (X_FLOAT, F_FLOAT)
  typedef EV_FLOAT value_type;
  typedef Kokkos::View<MIRAP_FLOAT *, DeviceType> t_float_1d;
  typedef Kokkos::View<const MIRAP_FLOAT *, DeviceType, Kokkos::MemoryTraits<Kokkos::RandomAccess>> t_float_1d_ra;
  typedef Kokkos::View<int *, DeviceType> t_int_1d;
  typedef Kokkos::View<const int *, DeviceType, Kokkos::MemoryTraits<Kokkos::RandomAccess>> t_int_1d_ra;
  typedef Kokkos::View<MIRAP_FLOAT **, Kokkos::LayoutLeft, DeviceType> t_float_2d_left;
  typedef Kokkos::View<int **, Kokkos::LayoutLeft, DeviceType> t_int_2d_left;
  typedef Kokkos::View<int **, Kokkos::LayoutRight, DeviceType> t_int_2d_right;
  typedef Kokkos::View<MIRAP_FLOAT **, Kokkos::LayoutRight, DeviceType> t_float_2d_right;

  PairMIRAPKokkos(class LAMMPS *);
  ~PairMIRAPKokkos() override;
  void compute(int, int) override;
  void settings(int, char **) override;
  void coeff(int, char **) override;
  void init_style() override;
  double init_one(int, int) override;
  // public: CUDA extended lambdas may not live in private/protected members
  void build_lists(int inum);
  void descriptor_fast(int inum);

  KOKKOS_INLINE_FUNCTION void operator()(TagMIRAPBuildLists, const int &ii) const;
  KOKKOS_INLINE_FUNCTION void operator()(TagMIRAPDescriptor, const int &ii) const;
  KOKKOS_INLINE_FUNCTION void operator()(TagMIRAPAtomForward, const int &ii) const;
  KOKKOS_INLINE_FUNCTION void operator()(TagMIRAPFitting, const int &ii) const;
  KOKKOS_INLINE_FUNCTION void operator()(TagMIRAPLinear, const int &ii) const;
  KOKKOS_INLINE_FUNCTION void operator()(TagMIRAPAtomBackward, const int &ii) const;
  KOKKOS_INLINE_FUNCTION void operator()(TagMIRAPForce, const int &ii) const;

  typedef typename Kokkos::TeamPolicy<DeviceType>::member_type team_member;
  template <int H> KOKKOS_INLINE_FUNCTION void operator()(TagMIRAPFit1<H>, const int &ii) const;
  template <int H> KOKKOS_INLINE_FUNCTION void fit1_atom(const int ii, const int ti) const;
  // the generated readout of slot N: its kernels and their launch (forward: q^ in d_q;
  // backward: the adjoints from d_qbar), defined in pair_mirap_kokkos_gen<N>.cpp only
#define MIRAP_GEN_SLOT_MEMBERS(N)                                                                           \
  KOKKOS_FUNCTION void operator()(TagMIRAPGenFwd<N>, const int &ii) const;                                  \
  KOKKOS_FUNCTION void operator()(TagMIRAPGenBwd<N>, const int &ii) const;                                  \
  KOKKOS_FUNCTION void operator()(TagMIRAPGenFwdW<N>, const team_member &team) const;                       \
  KOKKOS_FUNCTION void operator()(TagMIRAPGenBwdW<N>, const team_member &team) const;                       \
  void gen_readout(std::integral_constant<int, N>, std::false_type, int inum);                             \
  void gen_readout(std::integral_constant<int, N>, std::true_type, int inum);
  MIRAP_GEN_SLOT_MEMBERS(1)
  MIRAP_GEN_SLOT_MEMBERS(2)
  MIRAP_GEN_SLOT_MEMBERS(3)
  MIRAP_GEN_SLOT_MEMBERS(4)
  MIRAP_GEN_SLOT_MEMBERS(5)
#undef MIRAP_GEN_SLOT_MEMBERS
  KOKKOS_INLINE_FUNCTION void operator()(TagMIRAPDescFast, const int &ii) const;
  KOKKOS_INLINE_FUNCTION void operator()(TagMIRAPPackPos, const int &j) const;
  template <int TIER, bool TK>
  KOKKOS_INLINE_FUNCTION void operator()(TagMIRAPAngFlat<TIER, TK>, const team_member &team) const;
  template <int TIER, bool TK>
  KOKKOS_INLINE_FUNCTION void operator()(TagMIRAPAngPairs<TIER, TK>, const team_member &team) const;

  template <int TIER, bool TK>
  KOKKOS_INLINE_FUNCTION void ang_pair_fused(const int ii, const int ti, const int jj, const KK_REAL xi,
                                             const KK_REAL yi, const KK_REAL zi, const MIRAP_FLOAT *xb,
                                             const MIRAP_FLOAT *cang, MIRAP_FLOAT &gx, MIRAP_FLOAT &gy,
                                             MIRAP_FLOAT &gz) const;
  template <bool P> KOKKOS_INLINE_FUNCTION void operator()(TagMIRAPZbl<P>, const int &ii) const;
  KOKKOS_INLINE_FUNCTION void operator()(TagMIRAPFitAct, const int &ii) const;
  KOKKOS_INLINE_FUNCTION void operator()(TagMIRAPFitBack, const int &ii) const;
  template <bool LAST> KOKKOS_INLINE_FUNCTION void operator()(TagMIRAPFitActS<LAST>, const int &k) const;
  KOKKOS_INLINE_FUNCTION void operator()(TagMIRAPFitBackS, const int &k) const;
  // message layers (pair_mirap_kokkos_mp.cpp)
  KOKKOS_INLINE_FUNCTION void operator()(TagMIRAPMPFeatAct, const int &ii) const;
  KOKKOS_INLINE_FUNCTION void operator()(TagMIRAPMPFeatOut, const int &ii) const;
  KOKKOS_INLINE_FUNCTION void operator()(TagMIRAPMPFeatBack, const int &ii) const;
  KOKKOS_INLINE_FUNCTION void operator()(TagMIRAPMPFeatBack2, const int &ii) const;
  KOKKOS_INLINE_FUNCTION void operator()(TagMIRAPMPFeatOutT, const team_member &team) const;
  KOKKOS_INLINE_FUNCTION void operator()(TagMIRAPMPFeatBackT, const team_member &team) const;
  KOKKOS_INLINE_FUNCTION void operator()(TagMIRAPMPPair, const int &ii) const;
  KOKKOS_INLINE_FUNCTION void operator()(TagMIRAPMPRdFwd, const int &ii) const;
  KOKKOS_INLINE_FUNCTION void operator()(TagMIRAPMPRdBwd, const int &ii) const;
  KOKKOS_INLINE_FUNCTION void operator()(TagMIRAPMPPairBwd, const int &ii) const;
  template <int LM, int CS, int AS, int TB, bool TK>
  KOKKOS_INLINE_FUNCTION void operator()(TagMIRAPMPPairW<LM, CS, AS, TB, TK>, const team_member &team) const;
  template <int LM, int CS, int AS, int TB, bool TK, bool VA>
  KOKKOS_INLINE_FUNCTION void operator()(TagMIRAPMPPairBwdW<LM, CS, AS, TB, TK, VA>, const team_member &team) const;
  template <int LM, int CS, int AS, int TB, bool TK> void launch_mp_pair(int inum, bool bwd);
  void launch_mp_pairs(int inum, bool bwd);
  template <int G> KOKKOS_INLINE_FUNCTION void operator()(TagMIRAPMPGenFwd<G>, const int &ii) const;
  template <int G> KOKKOS_INLINE_FUNCTION void operator()(TagMIRAPMPGenBwd<G>, const int &ii) const;
  template <int G>
  KOKKOS_INLINE_FUNCTION void operator()(TagMIRAPMPGenFwdW<G>, const team_member &team) const;
  template <int G>
  KOKKOS_INLINE_FUNCTION void operator()(TagMIRAPMPGenBwdW<G>, const team_member &team) const;
  template <class TAG, int NT, int MB> bool launch_mp_genw_lb(int league, int ts, size_t scr, bool last = false);
  template <class TAG> bool launch_mp_genw(int inum, int S, int Z);
  void launch_mp_readout(int inum, bool bwd);
  // the generated readout g of the running layer, forward / backward (pair_mirap_kokkos_mpgen.h)
  void mp_gen_readout(int g, std::false_type, int inum);
  void mp_gen_readout(int g, std::true_type, int inum);
  KOKKOS_INLINE_FUNCTION void mp_state(const int ii, MIRAP_FLOAT *A0, MIRAP_FLOAT *X, MIRAP_FLOAT &is,
                                       MIRAP_FLOAT *Z, MIRAP_FLOAT *I) const;
  // the message layers' halo exchanges: h of the running layer to the ghosts
  // (forward), the ghosts' dE/dh to their owners (reverse)
  int pack_forward_comm_kokkos(int, DAT::tdual_int_1d, mirapkk::comm_buf_t &, int, int *) override;
  void unpack_forward_comm_kokkos(int, int, mirapkk::comm_buf_t &) override;
  int pack_reverse_comm_kokkos(int, int, mirapkk::comm_buf_t &) override;
  void unpack_reverse_comm_kokkos(int, DAT::tdual_int_1d, mirapkk::comm_buf_t &) override;
  int pack_forward_comm(int, int *, double *, int, int *) override;
  void unpack_forward_comm(int, int, double *) override;
  int pack_reverse_comm(int, int, double *) override;
  void unpack_reverse_comm(int, int *, double *) override;
  void mp_forward(int inum);
  void mp_backward(int inum);
  void mp_feat_pass(int inum, bool bwd);
  // the pieces of one layer's forward / backward (mp_forward / mp_backward call them in
  // turn; the chunked MD mode runs each over all chunks before the next, see compute())
  void mp_feat_fwd(int t, int inum, bool z1_only = false);   // h of the owned atoms of the list (z1_only: the net's first GEMM)
  void mp_halo_fwd(int t);                  // h to the ghosts
  void mp_moments(int t, int inum);         // moments and readout -> m^ in d_q
  void mp_bwd_pairs(int t, int inum, bool zero_hbar);   // readout adjoint, pair forces, dE/dh
  void mp_halo_rev(int t);                  // the ghosts' dE/dh to their owners
  void mp_feat_bwd(int t, int inum, bool acc);          // dE/dq^ (+)= dE/dh dh/dx -> d_qbar
  void path3_forward(int inum);             // descriptor and layer-1 readout -> d_q, raw sums
  void path3_backward(int inum);            // readout adjoint to the forces (the net's adjoint in d_qbar)
  void compute_stream_mp(int inum_all, int cchunk);   // chunked MD of a model with a message layer
  void mp_virial(int inum_all, int cchunk); // per-atom virial: the part through h (one message layer)
  void mp_zero_hbar(int k);                 // dE/dh (and g^a) of the owned atoms and ghosts zeroed
  void zbl_energy(int inum);                // ZBL forces and the energy of the atoms of the list
  template <int TIER, bool TK>
  KOKKOS_INLINE_FUNCTION void ang_pair(const int ii, const int i, const int ti, const int jj,
                                       const KK_REAL xi, const KK_REAL yi, const KK_REAL zi,
                                       const MIRAP_FLOAT dab, const MIRAP_FLOAT *xb,
                                       const MIRAP_FLOAT *cang, MIRAP_FLOAT *fi) const;
  template <int CB, int TIER, bool TK>
  KOKKOS_INLINE_FUNCTION void operator()(TagMIRAPDescFastT<CB, TIER, TK>, const team_member &team) const;
  template <int CB, int TIER, bool TK>
  KOKKOS_INLINE_FUNCTION void desc_fast(const int ii, const MIRAP_FLOAT *cang, const int cs) const;
  template <int TIER, int LA, int LZ, bool TK>
  KOKKOS_INLINE_FUNCTION void desc_ang_deg(const int ii, const int ti, const KK_REAL xi, const KK_REAL yi,
                                           const KK_REAL zi, const int na, const MIRAP_FLOAT *cang,
                                           const int cs) const;
  template <int CB, int TIER, int LB, bool TK> void launch_desc_team(int inum);
  template <int TIER, bool TK> KOKKOS_INLINE_FUNCTION void force_rad(const int ii) const;   // radial forces
  KOKKOS_INLINE_FUNCTION void operator()(TagMIRAPForceRad, const int &ii) const;
  template <int TIER, bool TK>
  KOKKOS_INLINE_FUNCTION void operator()(TagMIRAPForceRadG<TIER, TK>, const int &ii) const;
  // f(std::true_type) for a model with the ZBL takeover, else f(std::false_type): the kernels of the
  // force path take it at compile time (TK), so that a model without it runs none of its code
  template <class F> void with_tk(F &&f)
  {
    if (has_takeover) f(std::true_type{});
    else f(std::false_type{});
  }
  // f(std::integral_constant<int, N>) for the slot N of the generated readout in use (0: none; on
  // the host: the kernels of slot N are compiled when the build has it)
  template <class F> void with_tier(F &&f)
  {
    switch (gen) {
#ifdef MIRAP_GEN1_DIMS
      case 1: f(std::integral_constant<int, 1>{}); return;
#endif
#ifdef MIRAP_GEN2_DIMS
      case 2: f(std::integral_constant<int, 2>{}); return;
#endif
#ifdef MIRAP_GEN3_DIMS
      case 3: f(std::integral_constant<int, 3>{}); return;
#endif
#ifdef MIRAP_GEN4_DIMS
      case 4: f(std::integral_constant<int, 4>{}); return;
#endif
#ifdef MIRAP_GEN5_DIMS
      case 5: f(std::integral_constant<int, 5>{}); return;
#endif
      default: f(std::integral_constant<int, 0>{});
    }
  }
  void gen_readout_slot(int inum, bool bwd);   // the generated readout of slot gen
  template <int LM, bool DERIV>
  KOKKOS_INLINE_FUNCTION void harmonics_t(MIRAP_FLOAT ux, MIRAP_FLOAT uy, MIRAP_FLOAT uz,
                                          MIRAP_FLOAT *Y, MIRAP_FLOAT *dY) const;
  template <int KM>
  KOKKOS_INLINE_FUNCTION void radial_basis_t(MIRAP_FLOAT r, MIRAP_FLOAT rc, MIRAP_FLOAT *fk,
                                             MIRAP_FLOAT *dfk) const;
  template <int KM>
  KOKKOS_INLINE_FUNCTION void radial_basis_ti(MIRAP_FLOAT r, MIRAP_FLOAT rc, MIRAP_FLOAT irc, MIRAP_FLOAT *fk,
                                              MIRAP_FLOAT *dfk) const;

 protected:
  // ---- helpers
  KOKKOS_INLINE_FUNCTION void radial_basis(MIRAP_FLOAT r, MIRAP_FLOAT rc, int K, MIRAP_FLOAT *f,
                                           MIRAP_FLOAT *df) const;
  KOKKOS_INLINE_FUNCTION void envelope(MIRAP_FLOAT r, MIRAP_FLOAT rc, MIRAP_FLOAT &chi,
                                       MIRAP_FLOAT &dchi) const;
  // the same with the cutoff's inverse given (the fast kernels' pair loops)
  KOKKOS_INLINE_FUNCTION void envelope_i(MIRAP_FLOAT r, MIRAP_FLOAT rc, MIRAP_FLOAT irc, MIRAP_FLOAT &chi,
                                         MIRAP_FLOAT &dchi) const;
  // the ZBL takeover (mirap/takeover.py): the distance the radial functions (envelope and basis) of the
  // element pair ``pair`` (= a T + b) see, r_eff = r from r_out on, r_out - w q(t) below, q(t) = t - t^3 +
  // t^4/2, t = min((r_out - r) / w, 1), w = (r_out - r_in) / 2: constant (r_out - w/2) from r_out - w down, so
  // that only ZBL changes with r there. dq = dr_eff/dr multiplies the pair's radial derivative; directions
  // keep the true r. A pair from r_out on, or a model without the takeover, is left alone (bitwise). Defined
  // here: the message kernels (pair_mirap_kokkos_mp.cpp) call it too. takeover_t<TK>: the force path's
  // kernels, which know at compile time whether the model has it (with_tk); takeover: the generic kernels
  template <bool TK>
  KOKKOS_INLINE_FUNCTION MIRAP_FLOAT takeover_t(MIRAP_FLOAT r, int pair, MIRAP_FLOAT &dq) const
  {
    dq = 1;
    if constexpr (!TK) {
      (void) pair;
      return r;
    } else {
      const MIRAP_FLOAT hi = d_takeover(2 * pair + 1);
      if (r >= hi) return r;
      const MIRAP_FLOAT w = MIRAP_FLOAT(0.5) * (hi - d_takeover(2 * pair)), t = (hi - r) / w;
      if (t >= MIRAP_FLOAT(1)) {
        dq = 0;
        return hi - MIRAP_FLOAT(0.5) * w;
      }
      const MIRAP_FLOAT t2 = t * t;
      dq = MIRAP_FLOAT(1) - t2 * (MIRAP_FLOAT(3) - MIRAP_FLOAT(2) * t);
      return hi - w * (t - t2 * (t - MIRAP_FLOAT(0.5) * t2));
    }
  }
  KOKKOS_INLINE_FUNCTION MIRAP_FLOAT takeover(MIRAP_FLOAT r, int pair, MIRAP_FLOAT &dq) const
  {
    return has_takeover ? takeover_t<true>(r, pair, dq) : takeover_t<false>(r, pair, dq);
  }
  KOKKOS_INLINE_FUNCTION void harmonics(MIRAP_FLOAT ux, MIRAP_FLOAT uy, MIRAP_FLOAT uz, MIRAP_FLOAT *Y,
                                        MIRAP_FLOAT *dY) const;
  KOKKOS_INLINE_FUNCTION void atom_state(const int ii, const int ti, MIRAP_FLOAT *A0, MIRAP_FLOAT *X,
                                         MIRAP_FLOAT &s0, MIRAP_FLOAT &sa, MIRAP_FLOAT *Z,
                                         MIRAP_FLOAT *I) const;

  template <int H> void launch_fit1(int inum);
  // DeviceType runs on the host / on an AMD GPU
  static constexpr bool on_host = Kokkos::SpaceAccessibility<typename DeviceType::execution_space, Kokkos::HostSpace>::accessible;
#ifdef KOKKOS_ENABLE_HIP
  static constexpr bool on_hip = std::is_same<typename DeviceType::execution_space, Kokkos::HIP>::value;
#else
  static constexpr bool on_hip = false;
#endif
  // the generated readouts (layer 1, message layers) of this DeviceType: in a GPU build for the device only (the
  // host copies would only add build time; mirap/kk/host there runs the dense readout)
#ifdef LMP_KOKKOS_GPU
  static constexpr bool gen_built = !on_host;
#else
  static constexpr bool gen_built = true;
#endif
  // a thread-per-atom kernel (a generated readout, the radial forces) with the register cap lb:
  // 128 threads and lb blocks per SM (0: none). Every cap is a kernel of its own (the generated
  // readouts are slow to compile): only the caps in LBS (those the defaults choose on
  // some GPU of the build's backend) are compiled, the host runs the plain one
  template <class TAG, int... LBS> void launch_gen(int inum, int lb)
  {
    bool done = false;
    if constexpr (!on_host)
      ((lb == LBS && !done
            ? (Kokkos::parallel_for(Kokkos::RangePolicy<DeviceType, TAG, Kokkos::LaunchBounds<128, LBS>>(0, inum), *this),
               done = true)
            : false),
       ...);
    if (!done) Kokkos::parallel_for(Kokkos::RangePolicy<DeviceType, TAG>(0, inum), *this);
  }
  // the warp-partitioned readout of P warps and Z entries per atom (pair_mirap_kokkos_gen.h)
  template <class TAG, int P, int Z> bool launch_genw(int inum, int S);
  template <class TAG, int NT, int MB> bool launch_genw_lb(int league, int ts, size_t scr, bool last = false);
  template <int TIER, bool TK, class EXEC> void launch_angp(const EXEC &ex, size_t scr);
  void launch_fitting(int inum);
  void launch_net(int inum);
  void fitting_gemm(int inum);
  // C (m x n) = A (m x k) op(B) [+ C (beta 1)]: column-major, op(B) = B^T when tb (cuBLAS
  // on CUDA builds with MIRAP_CUBLAS, rocBLAS on HIP builds with MIRAP_ROCBLAS, a plain kernel otherwise)
  void gemm(bool tb, int m, int n, int k, const MIRAP_FLOAT *A, int lda, const MIRAP_FLOAT *B, int ldb,
            MIRAP_FLOAT *C, int ldc, int beta = 0);
  void *blas_handle();

  void allocate();
  void upload_model();
  void upload_fitting();                     // the fitting net's weights (again after a merge)
  void gemm3x_reset();                       // (GEMM weights uploaded: drop the split copies)
  void merge_for_composition();              // composition experts: merged for the atoms' composition
  void upload_mp();                 // the message layers (pair_mirap_kokkos_mp.cpp)
  void grow_mp(int nall_now);
  void grow_mp_virial();
  void grow_atoms(int inum, int maxneigh);
  void mem_report(int inum_all);

  // ---- model (host copy + scalars used on the device). The host copy is
  // held by reference: every kernel launch copies the functor, and a member
  // copy of its vectors (fitting weights, term lists: MBs) would cost host
  // time at every launch
  MIRAPKK::MirapHost &model;
  int T, KR, L, WA, D, S_ang, S_raw, Z_size, n_inter, n_scalar, f_s0, f_sa;
  // message layers: their number, the fitting net's input width D + sum D_t (= D
  // without layers), the running layer (a copy of mp_layers[t]), all layers (host
  // side, by reference as model), the widest h / moments / first feature-net layer
  int n_mp = 0, Dfit = 0, mp_kmax = 0, mp_smax = 0, mp_n1max = 0, mp_comm_k = 0;
  int mp_ch = 16;                   // pair records staged at a time by the GPU pair backward
  int mp_inum = 0;                  // owned atoms of the running step (the tiled feature passes)
  int mp_warp = 0;                  // GPU pair kernels TagMIRAPMPPair(Bwd)W (else the generic ones)
  int mp_tab = 0;                   // their radial functions from spline tables
  // the generated readout of each layer (0: none, the generic kernels; 1..3: mirap_gen_mp<G>),
  // the running layer, the partitioned readout (bit mask 1 forward, 2 backward; MIRAP_KK_MPGENW)
  int mp_gen_of[8] = {0}, mp_layer_now = 0, mp_genw = 0;
  // the architecture-independent readout of each layer without a generated one (or nullptr: the
  // generic kernels); its (scale, shift) per feature
  MIRAPKK_dr2::Readout<DeviceType> *mp_dr2[8] = {nullptr};
  int mp_dr2_mode = 1;                      // MIRAP_KK_DR2 (3: checked against the generic kernels)
  std::string setup_mp_dr2(int t);          // "" or why the layer's readout is outside dr2's envelope
  void launch_mp_dr2(int inum, bool bwd);
  MIRAPMsg<DeviceType> ml;
  std::vector<MIRAPMsg<DeviceType>> &mp_layers;
  // shared per-step buffers of the layers: dE/dh of owned atoms and ghosts [atom][c],
  // the moment adjoints [ii][s], the feature net's hidden activations / adjoints and
  // its output / output adjoint [ii][*]
  Kokkos::View<MIRAP_FLOAT **, Kokkos::LayoutRight, DeviceType> d_mp_hbar;
  // host halo exchanges (host backends, or legacy communication on a GPU): one host copy of
  // h / dE/dh for all swaps of an exchange (the array itself when the host can read it)
  typename Kokkos::View<MIRAP_FLOAT **, Kokkos::LayoutRight, DeviceType>::host_mirror_type mp_hm;
  int mp_hm_state = 0;              // 1: mp_hm holds the running exchange's array
  void mp_host_begin(bool fwd);
  void mp_host_end(bool fwd);
  t_float_2d_left d_mp_bar, d_mp_a, d_mp_g;
  int mp_cap_all = 0, mp_cap_atoms = 0;
  int W[MIRAPKK::MAX_L + 1], ang_off[MIRAPKK::MAX_L + 1];
  int zx_off[MIRAPKK::MAX_L + 1], zp_off[MIRAPKK::MAX_L + 1], K[MIRAPKK::MAX_L + 1];
  int probe_identity[MIRAPKK::MAX_L + 1], mix_off[MIRAPKK::MAX_L + 1], probe_off[MIRAPKK::MAX_L + 1];
  int n_layers, H[4];
  int n_quad, n_cub, n_inter_terms, n_sq;
  MIRAP_FLOAT rc_r_max, rc_a_max;

  // ---- model on the device
  t_float_1d_ra d_coef_rad, d_coef_ang, d_rc_r_pair, d_rc_a_pair, d_mix, d_probe;
  t_float_1d_ra d_irc_r_pair, d_irc_a_pair;   // 1 / cutoff per element pair (no division per pair)
  t_float_1d_ra d_zbl;              // [a][b][12], see MirapHost::zbl
  int has_zbl = 0;
  t_float_1d_ra d_takeover;         // [a][b][2]: r_in, r_out of the ZBL takeover, see MirapHost::takeover
  int has_takeover = 0;
  // composition experts: merged for the element counts of the owned atoms of all ranks at the first
  // step of each run (exp_pending, set by init_style), or every step (pair_style mirap/kk experts dynamic)
  int exp_dynamic = 0, exp_pending = 0, exp_merges = 0;
  std::vector<double> exp_amount;           // the counts of the current merge
  int has_linear = 0;                       // the readout's linear term (d_linear, T*Dfit)
  int lin_bwd = 0;                          // the readouts' backward adds v (MIRAP_QBAR): has_linear, but
                                            // off for the part through h (chunked message layer)
  int fit_gemm = 0;                 // shared fitting net by GEMMs
  int fl = 0;                       // layer of TagMIRAPFitAct / TagMIRAPFitBack
  int fit_inum = 0;                 // atoms of the element-wise fitting passes
  int fit_r0 = 0;                   // the first of them (FP32 net in blocks of rows; else 0)
  int memlog = 0, memlog_step = 0;  // MIRAP_KK_MEMLOG=<n>: memory report at the n-th compute call
  int chunk_atoms = 1048576;        // pair_style ... chunk N (0: off)
  int stream_chunk = 0;             // atoms per chunk of the memory-saving MD mode (0: off)
  int stream_on = 0, stream_first = 0, stream_wmax = 0;   // this step is chunked; first chunk; widest angular list
  int fit_rows = 0;                 // rows per block of the FP32 net (MIRAP_KK_FITROWS; 0: all at once)
  int fit_rz = 0, fit_rz_on = 0;    // FP32 silu: z kept, silu' recomputed (fit_rz; this step)
  int fit_s = 0;                    // FP32 silu passes TagMIRAPFitActS / BackS
  t_float_2d_left d_fa0, d_fa1, d_fa2, d_fa3, d_fb;   // activations, then adjoints; GEMM scratch
  t_float_2d_left d_fd0, d_fd1, d_fd2, d_fd3;         // silu' (FP32 GEMMs only)
  void *blas = nullptr;             // cublasHandle_t or rocblas_handle
  // FP32 GEMM plans chosen by timing once per shape (gemm_tune; cuBLAS builds)
  void *gemm_tuner = nullptr;
  int gemm_tune = 0, gemm_calls = 0;
  // MIRAP_KK_GEMM3X (default 1): the FP32 GEMMs as 3xTF32 on the tensor cores (Ampere, Ada, Hopper)
  // (mirap_gemm3x.cu; builds with MIRAP_CUTLASS_DIR); 2 = in use, 0 = cuBLAS. g3x: its cache
  int gemm3x = 0;
  void *g3x = nullptr;
  t_int_1d_ra d_quad_f, d_quad_u, d_quad_v, d_cub_f, d_cub_u, d_cub_v, d_cub_w;
  t_int_1d_ra d_inter_k, d_inter_u, d_inter_v, d_sq_f, d_sq_k;
  t_float_1d_ra d_quad_c, d_cub_c, d_inter_c, d_q_mean, d_q_inv_std, d_w_out, d_e_ref,
      d_linear;
  t_float_1d_ra d_fit_w0, d_fit_w1, d_fit_w2, d_fit_w3, d_fit_b0, d_fit_b1, d_fit_b2, d_fit_b3;
  t_int_1d_ra d_type_map;       // LAMMPS type -> model type (-1: none)

  // ---- per-step data
  typename KK::t_x_rr x;
  typename KK::t_f f;
  typename AT::t_int_1d_randomread type;
  typename AT::t_int_1d_randomread d_ilist;
  typename AT::t_int_1d_randomread d_numneigh;
  typename AT::t_neighbors_2d_randomread d_neighbors;
  t_int_1d d_nr, d_na;
  t_int_2d_left d_nbr_r, d_nbr_a;
  // the full list's pairs within the radial cutoff as a bit mask [ii][word] (desc_fast writes it,
  // force_rad walks its set bits)
  t_int_2d_left d_rmask;
  // radf: the radial forces of the pairs within the angular cutoff summed in TagMIRAPAngPairs
  // (one force atomic per pair for both); the mask then holds only the radial-only pairs
  int radf = 0;
  t_float_2d_left d_raw, d_q, d_qbar, d_abar;
  t_float_1d d_ei;
  int cap_atoms = 0, cap_neigh = 0;
  int cap_r = 0, cap_a = 0;         // compact list capacities (grown on overflow)
  int want_cap_a = 0;               // fast path: angular list capacity for the next step
  int stage_coef = 1;               // coefficient table in team scratch
  int team_threads = 128;           // threads (atoms) per team of the staged kernels
  int flat_atoms = 1;               // atoms per team of the flattened kernel (from the mean count)
  int flat_threads = 128;
  // TagMIRAPAngPairs (ang_pairs): pairs per team, atoms per scratch chunk,
  // teams; d_aoff: first angular pair of each atom (exclusive scan of d_na,
  // d_aoff(inum) = all pairs); d_tstart: the atom of each team's first pair
  int ang_pairs = 0, angp_P = 256, angp_nac = 8, angp_nac_env = 0, angp_teams = 0, gen_ok = 0;
  // d_tstart: one entry per team of angp_P pairs (angp_teams0 entries)
  int angp_teams0 = 0;
  t_int_1d d_aoff, d_tstart;
  // fbuf (AMD GPUs): the forces of the pair style summed in a MIRAP_FLOAT buffer [atom][xyz] (atomic adds
  // of half the bytes) and added to LAMMPS' f once per step; 0: atomic adds into f (fadd)
  int fbuf = 0;
  Kokkos::View<MIRAP_FLOAT **, Kokkos::LayoutRight, DeviceType> d_ff;
  KOKKOS_FORCEINLINE_FUNCTION void fadd(const int j, const int d, const MIRAP_FLOAT v) const
  {
#ifdef KOKKOS_ENABLE_CUDA
    // (NVIDIA GPUs: f only, no branch in the hot loops)
    if constexpr (std::is_same<typename DeviceType::execution_space, Kokkos::Cuda>::value) {
      Kokkos::atomic_add(&f(j, d), (KK_REAL) v);
      return;
    }
#endif
    if (fbuf) Kokkos::atomic_add(&d_ff(j, d), v);
    else Kokkos::atomic_add(&f(j, d), (KK_REAL) v);
  }
  int gen_dims = 0;                 // kernels with the generated model's dimensions (bit mask, MIRAP_KK_GENDIMS)
  // coefficients the generated kernels read with compile-time indices, by
  // value: they travel in the kernel parameter bank (no load instructions)
  struct MIRAPGenConst {
    MIRAP_FLOAT v[MIRAP_KC_MAX];
  } kc;
  int gen_lb_bwd = 0;               // register cap of the generated backward (launch_gen)
  int rad_lb = 0;                   // the same for TagMIRAPForceRadG
  int genw_said = 0;                // partitioned readout launches that did not fit (logged)
  // warp-partitioned readout (MIRAP_KK_GENW bit mask); per direction the most sub-teams of 32
  // atoms per team (launch_genw: the largest count up to it whose scratch fits)
  int gen_w = 0, genw_s_fwd = 2, genw_s_bwd = 2;
  int desc_lb = 3;                  // launch bound (blocks per SM) of the staged descriptor
  int desc_deg = 0;                 // staged descriptor by degree groups
  // the defaults of gen_lb_bwd, gen_w, genw_s_bwd and desc_deg for the generated readout in use
  // (gen_d features; 0: none); MIRAP_KK_GENW sets gen_w
  void gen_defaults(int gen_d);
  int cc_major = 0;                 // compute capability of the GPU (CUDA builds; 0 otherwise)
  Kokkos::View<MIRAPPos<KK_REAL> *, DeviceType> d_pos;   // packed positions (fast kernels)

  int fast = 0;                 // the model qualifies for the fast paths
  int gen = 0;                  // the slot (1..5) of the compiled generated readout that matches the model; 0: none
  // the architecture-independent readout (mirap_dr2_kk.h) for the layer-1 readout of a model without a
  // matching generated one (outside the functor: its shape is large)
  int dr2_on = 0;               // 1: in use (2: also over a matching generated one; 3: checked against the generic kernels)
  int dr2_below = 0;            // dr2 in place of a matching generated readout below these atoms per pass
  int mp_dr2_below = 0;         // the same for the message layers
  // the layer-1 readout of a pass of inum atoms by dr2 although a generated one matches
  bool gen_dr2(int inum) const { return dr2_on && (dr2_on >= 2 || inum < dr2_below); }
  MIRAPKK_dr2::Readout<DeviceType> *dr2 = nullptr;
  void setup_dr2();
  void launch_dr2(int inum, bool bwd);
  int vlen = 1;                 // vector length (32 on GPUs)

  typename KK::k_eatom_type k_eatom;
  typename KK::t_eatom d_eatom;

  // per-atom virial (compute stress/atom, centroid/stress/atom): the centroid form of site
  // energies, W_j += (x_j - x_i) (x) F_j^(i) with F_j^(i) = -dE_i/dr_ij for every pair term of
  // the energy of atom i, summed in d_cv [atom][xx yy zz xy xz yz yx zx zy] (LAMMPS' order,
  // xy = r_x F_y) on the steps that ask for it (vatom_on); vatom gets its symmetric part
  int vatom_on = 0;
  Kokkos::View<double *[9], Kokkos::LayoutRight, DeviceType> d_cv;
  int vatom_rows = 0, cvatom_rows = 0;    // rows of the host arrays vatom, cvatom
  // a message layer: g_j^a = sum_i (x_i - x_j)^a dE_i/dh_j per direction a [atom][c] (the pair
  // backward sums them next to dE/dh), and the forces of the passes of mp_virial
  Kokkos::View<MIRAP_FLOAT **, Kokkos::LayoutRight, DeviceType> d_mp_hv[3];
  typename KK::t_f d_fv;
  // g^a_j += m^a v for the pair (i, j): m = -r_ij, v = dE_i/dh_j[c]
  KOKKOS_FORCEINLINE_FUNCTION void hvadd(const int j, const int c, const MIRAP_FLOAT v, const MIRAP_FLOAT mx,
                                         const MIRAP_FLOAT my, const MIRAP_FLOAT mz) const
  {
    Kokkos::atomic_add(&d_mp_hv[0](j, c), mx * v);
    Kokkos::atomic_add(&d_mp_hv[1](j, c), my * v);
    Kokkos::atomic_add(&d_mp_hv[2](j, c), mz * v);
  }
  void peratom_virial_begin();
  void peratom_virial_end();
  KOKKOS_FORCEINLINE_FUNCTION void vpair(const int j, const MIRAP_FLOAT dx, const MIRAP_FLOAT dy,
                                         const MIRAP_FLOAT dz, const MIRAP_FLOAT gx, const MIRAP_FLOAT gy,
                                         const MIRAP_FLOAT gz) const
  {
    if (!vatom_on) return;
    const double rx = dx, ry = dy, rz = dz, fx = -gx, fy = -gy, fz = -gz;
    Kokkos::atomic_add(&d_cv(j, 0), rx * fx);
    Kokkos::atomic_add(&d_cv(j, 1), ry * fy);
    Kokkos::atomic_add(&d_cv(j, 2), rz * fz);
    Kokkos::atomic_add(&d_cv(j, 3), rx * fy);
    Kokkos::atomic_add(&d_cv(j, 4), rx * fz);
    Kokkos::atomic_add(&d_cv(j, 5), ry * fz);
    Kokkos::atomic_add(&d_cv(j, 6), ry * fx);
    Kokkos::atomic_add(&d_cv(j, 7), rz * fx);
    Kokkos::atomic_add(&d_cv(j, 8), rz * fy);
  }

  int neighflag;
  int nlocal, nall, eflag, vflag;
  int inum_step;

  friend void pair_virial_fdotr_compute<PairMIRAPKokkos>(PairMIRAPKokkos *);
};

}  // namespace LAMMPS_NS

#endif
#endif
