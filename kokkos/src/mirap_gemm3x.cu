/* ----------------------------------------------------------------------
   Copyright 2025 Yongchao Wu
   This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
   If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

   mirap/kk: 3xTF32 fitting GEMMs (see mirap_gemm3x.h).
   Compiled for sm_80 and sm_90a.

   Hopper: a tile of A (128 rows x 32 k) is TMA-loaded into shared memory (M-major,
   128-byte swizzle), read into registers and split there (cvt.rna.tf32:
   the big part, then the rounded rest); the weights are split once into
   two TF32 matrices (N x K, K-major) and TMA-loaded per k tile. Per k8 step
   three register-A wgmma (As Bb, Ab Bs, Ab Bb); two warpgroups per CTA
   (128 x 128 tiles), a 4-stage TMA pipeline on mbarriers. Each k tile is
   summed on the tensor cores from zero and added to FP32 registers.
------------------------------------------------------------------------- */

#include "mirap_gemm3x.h"

#include <cstdint>
#include <map>
#include <tuple>

#include <cute/tensor.hpp>

#include "cutlass/arch/barrier.h"
#include "cutlass/device_kernel.h"
#include "cutlass/gemm/device/gemm.h"
#include "cutlass/pipeline/sm90_pipeline.hpp"

using namespace cute;

// (a named namespace: the host stubs of the kernels must name their parameter types)
namespace mirap_gemm3x_impl {

constexpr int BM = 128, BN = 128, BK = 32, PIPE = 4;
using Tiler = decltype(make_shape(Int<BM>{}, Int<BN>{}, Int<BK>{}));
using SLA = decltype(tile_to_shape(GMMA::Layout_MN_SW128_Atom<float>{}, make_shape(Int<BM>{}, Int<BK>{}, Int<PIPE>{})));
using SLB = decltype(tile_to_shape(GMMA::Layout_K_SW128_Atom<tfloat32_t>{},
                                   make_shape(Int<BN>{}, Int<BK>{}, Int<PIPE>{})));
using TiledMma = decltype(make_tiled_mma(SM90_64x128x8_F32TF32TF32_RS_TN<>{}, Layout<Shape<_2, _1, _1>>{}));

// The column strides of A and C are 64-bit: an (atoms x features) operand of a few million atoms has more than
// 2^31 elements, and a 32-bit col * ld would wrap around.
auto tma_a_of(const float *A, int m, int k, int lda)
{
  Tensor mA = make_tensor(make_gmem_ptr(A), make_shape(m, k), make_stride(Int<1>{}, (int64_t) lda));
  return make_tma_atom(SM90_TMA_LOAD{}, mA, SLA{}(_, _, 0), make_shape(Int<BM>{}, Int<BK>{}));
}
auto tma_b_of(const uint32_t *B, int n, int k, int kp)
{
  Tensor mB = make_tensor(make_gmem_ptr((const tfloat32_t *) B), make_shape(n, k), make_stride(kp, Int<1>{}));
  return make_tma_atom(SM90_TMA_LOAD{}, mB, SLB{}(_, _, 0), make_shape(Int<BN>{}, Int<BK>{}));
}
using TmaA = decltype(tma_a_of(nullptr, 1, 1, 4));
using TmaB = decltype(tma_b_of(nullptr, 1, 1, 4));

struct Smem {
  alignas(128) cute::ArrayEngine<float, cosize_v<SLA>> A;
  alignas(128) cute::ArrayEngine<tfloat32_t, cosize_v<SLB>> Bb;
  alignas(128) cute::ArrayEngine<tfloat32_t, cosize_v<SLB>> Bs;
  uint64_t full[PIPE];
  uint64_t empty[PIPE];
};

__device__ __forceinline__ uint32_t tf32_rna(float x)
{
  uint32_t r;
  asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(x));
  return r;
}

__global__ __launch_bounds__(256, 1) void gemm3x_kernel(int M, int N, int K, int nN, CUTLASS_GRID_CONSTANT TmaA const tma_a,
                                                        CUTLASS_GRID_CONSTANT TmaB const tma_bb,
                                                        CUTLASS_GRID_CONSTANT TmaB const tma_bs, float *Cp, int ldc,
                                                        int beta)
{
  TiledMma mma;
  Tiler tiler;
  Tensor mA = tma_a.get_tma_tensor(make_shape(M, K));
  Tensor mB = tma_bb.get_tma_tensor(make_shape(N, K));
  Tensor mC = make_tensor(make_gmem_ptr(Cp), make_shape(M, N), make_stride(Int<1>{}, (int64_t) ldc));
  // the n tiles of one m tile in consecutive blocks (they share the A tile in L2)
  auto coord = make_coord((int) (blockIdx.x / nN), (int) (blockIdx.x % nN), _);
  Tensor gA = local_tile(mA, tiler, coord, Step<_1, X, _1>{});    // (BM, BK, k)
  Tensor gB = local_tile(mB, tiler, coord, Step<X, _1, _1>{});    // (BN, BK, k)
  Tensor gC = local_tile(mC, tiler, coord, Step<_1, _1, X>{});    // (BM, BN)
  Tensor cC = local_tile(make_identity_tensor(make_shape(M, N)), tiler, coord, Step<_1, _1, X>{});

  extern __shared__ char smem_raw[];
  Smem &sm = *reinterpret_cast<Smem *>(smem_raw);
  Tensor sA = make_tensor(make_smem_ptr(sm.A.begin()), SLA{});
  Tensor sBb = make_tensor(make_smem_ptr(sm.Bb.begin()), SLB{});
  Tensor sBs = make_tensor(make_smem_ptr(sm.Bs.begin()), SLB{});
  auto [tAgA, tAsA] = tma_partition(tma_a, Int<0>{}, Layout<_1>{}, group_modes<0, 2>(sA), group_modes<0, 2>(gA));
  auto [tBgB, tBsBb] = tma_partition(tma_bb, Int<0>{}, Layout<_1>{}, group_modes<0, 2>(sBb), group_modes<0, 2>(gB));
  auto [tBgB2, tBsBs] = tma_partition(tma_bs, Int<0>{}, Layout<_1>{}, group_modes<0, 2>(sBs), group_modes<0, 2>(gB));
  constexpr int tx_bytes = sizeof(make_tensor_like(tensor<0>(tAsA))) + 2 * sizeof(make_tensor_like(tensor<0>(tBsBb)));

  const int n_k = size<1>(tAgA);
  int k_tile_count = n_k, k_tile = 0;
  const int warp_idx = cutlass::canonical_warp_idx_sync();
  const bool lane_pred = cute::elect_one_sync();
  using FullBar = cutlass::arch::ClusterTransactionBarrier;
  using EmptyBar = cutlass::arch::ClusterBarrier;
  if (warp_idx == 0 && lane_pred) {
    for (int p = 0; p < PIPE; p++) {
      FullBar::init(&sm.full[p], 1);
      EmptyBar::init(&sm.empty[p], size(mma));
    }
  }
  cutlass::arch::fence_barrier_init();
  __syncthreads();
  // (one thread: the TMA loads of k tile k_tile into stage p)
#define MIRAP_G3X_LOAD(p)                                                                       \
  do {                                                                                          \
    FullBar::arrive_and_expect_tx(&sm.full[p], tx_bytes);                                       \
    copy(tma_a.with(sm.full[p]), tAgA(_, k_tile), tAsA(_, p));                                  \
    copy(tma_bb.with(sm.full[p]), tBgB(_, k_tile), tBsBb(_, p));                                \
    copy(tma_bs.with(sm.full[p]), tBgB2(_, k_tile), tBsBs(_, p));                               \
  } while (0)
  for (int p = 0; p < PIPE; p++) {
    if (warp_idx == 0 && lane_pred && k_tile_count > 0) MIRAP_G3X_LOAD(p);
    --k_tile_count;
    ++k_tile;
  }

  ThrMMA thr = mma.get_thread_slice(threadIdx.x);
  Tensor tCsA = thr.partition_A(sA);                           // (MMA, MMA_M, MMA_K, P), float
  Tensor tCrBb = thr.make_fragment_B(thr.partition_B(sBb));    // descriptors
  Tensor tCrBs = thr.make_fragment_B(thr.partition_B(sBs));
  Tensor tCrAb = thr.partition_fragment_A(sA(_, _, 0));        // registers, TF32
  Tensor tCrAs = thr.partition_fragment_A(sA(_, _, 0));
  Tensor tCgC = thr.partition_C(gC);
  Tensor tCcC = thr.partition_C(cC);
  Tensor tCrC = thr.make_fragment_C(tCgC);     // one k tile (tensor cores)
  Tensor tCrM = make_fragment_like(tCrC);      // the sum (FP32 registers)
  clear(tCrM);
  auto vb = recast<uint32_t>(tCrAb);
  auto vs = recast<uint32_t>(tCrAs);

  auto rs = cutlass::PipelineState<PIPE>();
  auto ws = cutlass::PipelineState<PIPE>();
  for (int kt = 0; kt < n_k; kt++) {
    const int rp = rs.index();
    FullBar::wait(&sm.full[rp], rs.phase());
    Tensor sAk = tCsA(_, _, _, rp);
    CUTE_UNROLL
    for (int i = 0; i < size(tCrAb); i++) {
      const float a = sAk(i);
      const uint32_t b = tf32_rna(a);
      vb(i) = b;
      vs(i) = tf32_rna(a - __uint_as_float(b));
    }
    clear(tCrC);
    warpgroup_fence_operand(vb);
    warpgroup_fence_operand(vs);
    warpgroup_fence_operand(tCrC);
    warpgroup_arrive();
    gemm(mma, tCrAs, tCrBb(_, _, _, rp), tCrC);
    gemm(mma, tCrAb, tCrBs(_, _, _, rp), tCrC);
    gemm(mma, tCrAb, tCrBb(_, _, _, rp), tCrC);
    warpgroup_commit_batch();
    warpgroup_wait<0>();
    warpgroup_fence_operand(tCrC);
    warpgroup_fence_operand(vb);
    warpgroup_fence_operand(vs);
    CUTE_UNROLL
    for (int i = 0; i < size(tCrC); i++) tCrM(i) += tCrC(i);
    EmptyBar::arrive(&sm.empty[rp]);
    ++rs;
    if (warp_idx == 0 && lane_pred && k_tile_count > 0) {
      const int wp = ws.index();
      EmptyBar::wait(&sm.empty[wp], ws.phase());
      MIRAP_G3X_LOAD(wp);
      ++ws;
    }
    --k_tile_count;
    ++k_tile;
  }
#undef MIRAP_G3X_LOAD
  CUTE_UNROLL
  for (int i = 0; i < size(tCrM); i++)
    if (elem_less(tCcC(i), make_coord(M, N))) tCgC(i) = beta ? tCgC(i) + tCrM(i) : tCrM(i);
}

// Ampere / Ada (sm_80 code): CUTLASS's own 3xTF32 (mma.sync, OpMultiplyAddFastF32, operands split in
// registers)
template <class LB>
using Sm80Gemm = cutlass::gemm::device::Gemm<
    float, cutlass::layout::ColumnMajor, float, LB, float, cutlass::layout::ColumnMajor, float,
    cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80, cutlass::gemm::GemmShape<128, 64, 16>,
    cutlass::gemm::GemmShape<64, 32, 16>, cutlass::gemm::GemmShape<16, 8, 8>,
    cutlass::epilogue::thread::LinearCombination<float, 4, float, float>,
    cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>, 4, 4, 4, false, cutlass::arch::OpMultiplyAddFastF32>;

template <class LB>
bool sm80_gemm(int m, int n, int k, const float *A, int lda, const float *B, int ldb, float *C, int ldc, bool beta,
               cudaStream_t s)
{
  using G = Sm80Gemm<LB>;
  G op;
  typename G::Arguments args({m, n, k}, {A, lda}, {B, ldb}, {C, ldc}, {C, ldc}, {1.0f, beta ? 1.0f : 0.0f});
  if (op.can_implement(args) != cutlass::Status::kSuccess) return false;    // (alignment: 4 floats)
  if (op.initialize(args, nullptr, s) != cutlass::Status::kSuccess) return false;
  return op(s) == cutlass::Status::kSuccess;
}

// Bb + Bs = B' (n x kp, K-major; columns k .. kp - 1 zero), B'(r, c) = op(B)(c, r)
__global__ void split_kernel(const float *B, int ldb, int tb, int n, int k, int kp, uint32_t *bb, uint32_t *bs)
{
  const long t = (long) blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (long) n * kp) return;
  const int r = (int) (t / kp), c = (int) (t - (long) r * kp);
  const float w = c < k ? (tb ? B[r + (size_t) c * ldb] : B[c + (size_t) r * ldb]) : 0.0f;
  const uint32_t b = tf32_rna(w);
  bb[t] = b;
  bs[t] = tf32_rna(w - __uint_as_float(b));
}

}    // namespace mirap_gemm3x_impl

namespace mirap_gemm3x {
using namespace mirap_gemm3x_impl;

struct Split {
  uint32_t *bb = nullptr, *bs = nullptr;
  int kp = 0;
  TmaB tb_big, tb_small;
};

struct Cache {
  int arch = 0;                                                         // 90 (wgmma), 80 (CUTLASS sm80)
  std::map<std::tuple<const float *, int, int, int, int>, Split> w;     // (B, tb, n, k, ldb)
  std::map<std::tuple<const float *, int, int, int>, TmaA> a;          // (A, m, k, lda)
};

// 90: compute capability 9.0 (the wgmma kernel, sm_90a); 80: 8.x (CUTLASS sm80); 0: none
static int device_arch()
{
  int dev = 0, major = 0, minor = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) return 0;
  cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
  cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
  if (major == 9 && minor == 0) {
    cudaFuncAttributes fa;      // (an sm_90a image of the kernel for this device)
    if (cudaFuncGetAttributes(&fa, gemm3x_kernel) != cudaSuccess) {
      cudaGetLastError();
      return 0;
    }
    return cudaFuncSetAttribute(gemm3x_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sizeof(Smem)) ==
                   cudaSuccess
               ? 90
               : 0;
  }
  return major == 8 ? 80 : 0;
}

bool supported() { return device_arch() > 0; }

Cache *create()
{
  Cache *c = new Cache();
  c->arch = device_arch();
  return c;
}

void reset(Cache *c)
{
  if (!c) return;
  for (auto &kv : c->w) {
    cudaFree(kv.second.bb);
    cudaFree(kv.second.bs);
  }
  c->w.clear();
  c->a.clear();
}

void destroy(Cache *c)
{
  reset(c);
  delete c;
}

bool gemm(Cache *c, bool tb, int m, int n, int k, const float *A, int lda, const float *B, int ldb, float *C,
          int ldc, bool beta, cudaStream_t s)
{
  if (m <= 0 || n <= 0) return true;
  if (c->arch == 80) {
    if (tb) return sm80_gemm<cutlass::layout::RowMajor>(m, n, k, A, lda, B, ldb, C, ldc, beta, s);
    return sm80_gemm<cutlass::layout::ColumnMajor>(m, n, k, A, lda, B, ldb, C, ldc, beta, s);
  }
  if (c->arch != 90) return false;
  if (k <= 0 || (reinterpret_cast<uintptr_t>(A) & 15) || (lda & 3)) return false;    // (TMA: 16-byte strides)
  auto wk = std::make_tuple(B, (int) tb, n, k, ldb);
  auto it = c->w.find(wk);
  if (it == c->w.end()) {
    Split sp;
    sp.kp = (k + 3) / 4 * 4;
    const size_t ne = (size_t) n * sp.kp;
    if (cudaMalloc(&sp.bb, ne * 4) != cudaSuccess) return false;
    if (cudaMalloc(&sp.bs, ne * 4) != cudaSuccess) {
      cudaFree(sp.bb);
      return false;
    }
    split_kernel<<<(unsigned) ((ne + 255) / 256), 256, 0, s>>>(B, ldb, tb, n, k, sp.kp, sp.bb, sp.bs);
    sp.tb_big = tma_b_of(sp.bb, n, k, sp.kp);
    sp.tb_small = tma_b_of(sp.bs, n, k, sp.kp);
    it = c->w.emplace(wk, sp).first;
  }
  auto ak = std::make_tuple(A, m, k, lda);
  auto ia = c->a.find(ak);
  if (ia == c->a.end()) {
    if (c->a.size() > 64) c->a.clear();     // (the row count changes with the atoms of the rank)
    ia = c->a.emplace(ak, tma_a_of(A, m, k, lda)).first;
  }
  const int nN = (n + BN - 1) / BN, nM = (m + BM - 1) / BM;
  gemm3x_kernel<<<(unsigned) ((long) nN * nM), 256, sizeof(Smem), s>>>(m, n, k, nN, ia->second, it->second.tb_big,
                                                                       it->second.tb_small, C, ldc, beta ? 1 : 0);
  return cudaGetLastError() == cudaSuccess;
}

}    // namespace mirap_gemm3x
