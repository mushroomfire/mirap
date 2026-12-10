/* ----------------------------------------------------------------------
   Copyright 2025 Yongchao Wu
   This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
   If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

   pair_style mirap/kk — see pair_mirap_kokkos.h for the kernel pipeline.
   The math mirrors mirap.export.energy_from_file.
------------------------------------------------------------------------- */

#include "pair_mirap_kokkos.h"
#include "mirap_dr2_kk.h"

// vendor BLAS for the fitting GEMMs: 1 = cuBLAS (CUDA), 2 = rocBLAS (HIP)
#if defined(MIRAP_CUBLAS) && defined(KOKKOS_ENABLE_CUDA)
#include <cublasLt.h>
#include <cublas_v2.h>
#define MIRAP_VENDOR_BLAS 1
#define MIRAP_VENDOR_BLAS_IS_CUBLAS true
#elif defined(MIRAP_ROCBLAS) && defined(KOKKOS_ENABLE_HIP)
#include <rocblas/rocblas.h>
#define MIRAP_VENDOR_BLAS 2
#endif

#ifndef MIRAP_VENDOR_BLAS_IS_CUBLAS
#define MIRAP_VENDOR_BLAS_IS_CUBLAS false
#endif

// 3xTF32 FP32 GEMMs on the tensor cores (mirap_gemm3x.cu: CUDA builds with MIRAP_CUTLASS_DIR)
#if MIRAP_VENDOR_BLAS == 1 && defined(MIRAP_GEMM3X) && !defined(MIRAP_DOUBLE)
#include "mirap_gemm3x.h"
#define MIRAP_G3X 1
#endif

#include "atom_kokkos.h"
#include "atom_masks.h"
#include "error.h"
#include "utils.h"
#include "comm.h"
#include "force.h"
#include "kokkos.h"
#include "memory_kokkos.h"
#include "neigh_request.h"
#include "neighbor.h"
#include "platform.h"
#include "update.h"

#include <algorithm>
#include <cmath>
#include <map>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

using namespace LAMMPS_NS;
using namespace MIRAPKK_limits;

#if MIRAP_VENDOR_BLAS == 1 && !defined(MIRAP_DOUBLE)
#include <array>
namespace {
// The FP32 fitting GEMMs, C (m x n) = A (m x k) op(B), column-major: for every shape the
// fastest of cublasSgemm, the algorithms of the cuBLASLt heuristic (FP32 compute) and two
// column blocks (the first a multiple of 128 columns), timed once on the first call.
struct MirapGemmTuner {
  struct Plan {
    int kind = 0;                   // 0 cublasSgemm, 1 cuBLASLt algo, 2 column blocks
    int n1 = 0;
    cublasLtMatmulAlgo_t algo;
    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatrixLayout_t la = nullptr, lb = nullptr, lc = nullptr;
    int m = -1;
    float ms = 0, ms0 = 0;          // chosen, cublasSgemm
    std::string what;
  };
  std::map<std::array<long, 7>, Plan> plans;
  cublasLtHandle_t lt = nullptr;
  void *ws = nullptr;
  size_t wsz = size_t(32) << 20;
  ~MirapGemmTuner()
  {
    for (auto &kv : plans) release(kv.second);
    if (lt) cublasLtDestroy(lt);
    if (ws) cudaFree(ws);
  }
  static void release(Plan &p)
  {
    if (p.op) cublasLtMatmulDescDestroy(p.op);
    if (p.la) cublasLtMatrixLayoutDestroy(p.la);
    if (p.lb) cublasLtMatrixLayoutDestroy(p.lb);
    if (p.lc) cublasLtMatrixLayoutDestroy(p.lc);
    p.op = nullptr; p.la = p.lb = p.lc = nullptr;
  }
  // the descriptors of plan p for m rows
  bool layouts(Plan &p, bool tb, int m, int n, int k, int lda, int ldb, int ldc)
  {
    if (p.op && p.m == m) return true;
    release(p);
    const cublasOperation_t na = CUBLAS_OP_N, ob = tb ? CUBLAS_OP_T : CUBLAS_OP_N;
    if (cublasLtMatmulDescCreate(&p.op, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) return false;
    cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSA, &na, sizeof(na));
    cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSB, &ob, sizeof(ob));
    if (cublasLtMatrixLayoutCreate(&p.la, CUDA_R_32F, m, k, lda) != CUBLAS_STATUS_SUCCESS) return false;
    if (cublasLtMatrixLayoutCreate(&p.lb, CUDA_R_32F, tb ? n : k, tb ? k : n, ldb) != CUBLAS_STATUS_SUCCESS) return false;
    if (cublasLtMatrixLayoutCreate(&p.lc, CUDA_R_32F, m, n, ldc) != CUBLAS_STATUS_SUCCESS) return false;
    p.m = m;
    return true;
  }
  cublasStatus_t run(cublasHandle_t hb, cudaStream_t s, Plan &p, bool tb, int m, int n, int k, const float *A,
                     int lda, const float *B, int ldb, float *C, int ldc)
  {
    const float one = 1, zero = 0;
    const cublasOperation_t ob = tb ? CUBLAS_OP_T : CUBLAS_OP_N;
    if (p.kind == 1) {
      if (!layouts(p, tb, m, n, k, lda, ldb, ldc)) return CUBLAS_STATUS_NOT_SUPPORTED;
      return cublasLtMatmul(lt, p.op, &one, A, p.la, B, p.lb, &zero, C, p.lc, C, p.lc, &p.algo, ws, wsz, s);
    }
    if (p.kind == 2) {      // columns [0, n1) and [n1, n); op(B) = B (the dE/dq GEMM)
      cublasStatus_t st = cublasSgemm(hb, CUBLAS_OP_N, ob, m, p.n1, k, &one, A, lda, B, ldb, &zero, C, ldc);
      if (st != CUBLAS_STATUS_SUCCESS) return st;
      return cublasSgemm(hb, CUBLAS_OP_N, ob, m, n - p.n1, k, &one, A, lda, B + (size_t) p.n1 * ldb, ldb, &zero,
                         C + (size_t) p.n1 * ldc, ldc);
    }
    return cublasSgemm(hb, CUBLAS_OP_N, ob, m, n, k, &one, A, lda, B, ldb, &zero, C, ldc);
  }
  // the plan of this shape (timed now if new); nullptr: use cublasSgemm
  Plan *plan(cublasHandle_t hb, cudaStream_t s, bool tb, int m, int n, int k, const float *A, int lda,
             const float *B, int ldb, float *C, int ldc, bool &fresh)
  {
    fresh = false;
    const long mb = m > 0 ? (long) (4.0 * std::log2((double) m)) : 0;
    const std::array<long, 7> key{tb, mb, n, k, lda, ldb, ldc};
    auto it = plans.find(key);
    if (it != plans.end()) return &it->second;
    if (!lt && cublasLtCreate(&lt) != CUBLAS_STATUS_SUCCESS) return nullptr;
    if (!ws && cudaMalloc(&ws, wsz) != cudaSuccess) return nullptr;
    std::vector<Plan> cand(1);      // cublasSgemm
    {
      Plan p;
      if (layouts(p, tb, m, n, k, lda, ldb, ldc)) {
        cublasLtMatmulPreference_t pref;
        cublasLtMatmulPreferenceCreate(&pref);
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wsz, sizeof(wsz));
        cublasLtMatmulHeuristicResult_t res[5];
        int nres = 0;
        cublasLtMatmulAlgoGetHeuristic(lt, p.op, p.la, p.lb, p.lc, p.lc, pref, 5, res, &nres);
        cublasLtMatmulPreferenceDestroy(pref);
        for (int i = 0; i < nres; i++) {
          if (res[i].state != CUBLAS_STATUS_SUCCESS) continue;
          Plan q;
          q.kind = 1;
          q.algo = res[i].algo;
          int id = -1, tile = -1;
          size_t sz;
          cublasLtMatmulAlgoConfigGetAttribute(&q.algo, CUBLASLT_ALGO_CONFIG_ID, &id, sizeof(id), &sz);
          cublasLtMatmulAlgoConfigGetAttribute(&q.algo, CUBLASLT_ALGO_CONFIG_TILE_ID, &tile, sizeof(tile), &sz);
          q.what = "cuBLASLt algo " + std::to_string(id) + " tile " + std::to_string(tile);
          cand.push_back(q);
        }
      }
      release(p);
    }
    cand[0].what = "cublasSgemm";
    if (!tb && n > 128 && n % 128) {
      Plan q;
      q.kind = 2;
      q.n1 = n / 128 * 128;
      q.what = "cublasSgemm in columns " + std::to_string(q.n1) + " + " + std::to_string(n - q.n1);
      cand.push_back(q);
    }
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    int best = 0;
    for (size_t c = 0; c < cand.size(); c++) {
      float t = 1e30f;
      for (int r = 0; r < 4; r++) {      // the first run warms up
        cudaEventRecord(e0, s);
        const cublasStatus_t st = run(hb, s, cand[c], tb, m, n, k, A, lda, B, ldb, C, ldc);
        cudaEventRecord(e1, s);
        cudaEventSynchronize(e1);
        if (st != CUBLAS_STATUS_SUCCESS) { t = 1e30f; break; }
        float ms = 0;
        cudaEventElapsedTime(&ms, e0, e1);
        if (r > 0 && ms < t) t = ms;
      }
      cand[c].ms = t;
      // another plan only if it is at least 3 % faster than cublasSgemm (timing noise)
      if (t < cand[best].ms && t < 0.97f * cand[0].ms) best = (int) c;
    }
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    Plan chosen = cand[best];
    chosen.ms0 = cand[0].ms;
    for (size_t c = 0; c < cand.size(); c++)
      if ((int) c != best) release(cand[c]);
    fresh = true;
    return &(plans[key] = chosen);
  }
};
}    // namespace
#endif

namespace {
constexpr double PI = 3.14159265358979323846;
// 16-byte vector of weights (one 128-bit load on GPUs)
struct alignas(16) mirap_f4 {
  float x, y, z, w;
};
}

/* ---------------------------------------------------------------------- */

template <class DeviceType>
PairMIRAPKokkos<DeviceType>::PairMIRAPKokkos(LAMMPS *lmp) :
    Pair(lmp), model(*new MIRAPKK::MirapHost()), mp_layers(*new std::vector<MIRAPMsg<DeviceType>>())
{
  respa_enable = 0;
  reverse_comm_device = 1;          // the message layers' dE/dh to the owners on the device
  single_enable = 0;
  restartinfo = 0;
  one_coeff = 1;
  manybody_flag = 1;
  centroidstressflag = CENTROID_AVAIL;      // (the centroid form of the site energies)
  kokkosable = 1;
  atomKK = (AtomKokkos *) atom;
  execution_space = ExecutionSpaceFromDevice<DeviceType>::space;
  datamask_read = X_MASK | F_MASK | TYPE_MASK | ENERGY_MASK | VIRIAL_MASK;
  datamask_modify = F_MASK | ENERGY_MASK | VIRIAL_MASK;
  // vlen: 32 on GPUs, 1 on the host
  vlen = Kokkos::SpaceAccessibility<Kokkos::HostSpace, typename DeviceType::memory_space>::accessible
             ? 1 : 32;
  // the descriptor's coefficient tables staged in team scratch on GPUs (on the host a team is one thread)
  stage_coef = vlen > 1;
  if (vlen == 1) team_threads = 1;
  // register caps of the generated kernels (launch bounds of 128 threads and 0 = none, 2 or
  // 4 blocks per SM): the forward none, the backward's in gen_defaults
  // threads per team of the flattened angular kernel
  if (vlen == 1) flat_threads = 1;
  // TagMIRAPAngPairs for the angular forces on GPUs (needs the generated model's dimensions; on the host a
  // team is one thread and would stage the tables per pair), angp_P pairs (threads) per team
  ang_pairs = vlen > 1;
  if (vlen == 1) angp_P = 1;
  // MIRAP_KK_ANGP_NAC: atoms per scratch chunk (tests of the chunk loop; default from the mean count)
  const char *apn = std::getenv("MIRAP_KK_ANGP_NAC");
  angp_nac_env = apn ? std::atoi(apn) : 0;
#ifdef KOKKOS_ENABLE_CUDA
  if constexpr (std::is_same<typename DeviceType::execution_space, Kokkos::Cuda>::value) {
    int dev = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, dev);
  }
#endif
  // defaults that depend on the GPU.
  // cuda: an NVIDIA GPU
  const bool cuda = cc_major > 0, hopper = cc_major >= 9;
  // the forces summed in a single-precision buffer, added to f once per step, on the GPUs other than
  // NVIDIA's (not compiled for NVIDIA: fadd)
  fbuf = vlen > 1 && !cuda;
  // blocks per SM of the staged descriptor's launch bound: 4 on Hopper, 3 on the other NVIDIA
  // GPUs; on AMD GPUs the bound counts waves per SIMD and 3 would spill, so 2
  desc_lb = hopper ? 4 : vlen > 1 && !cuda ? 2 : 3;
  // register cap of the radial-force kernel (TagMIRAPForceRadG; as the generated kernels'):
  // 2 on AMD GPUs (without a launch bound HIP assumes 1024-thread blocks and caps the
  // registers, which spills), none elsewhere
  rad_lb = vlen > 1 && !cuda ? 2 : 0;
  auto geti = [](const char *name, int def) {
    const char *v = std::getenv(name);
    return v && v[0] ? std::atoi(v) : def;
  };
  // on NVIDIA GPUs: FP32 silu nets keep the hidden GEMM outputs z and recompute silu' in the backward
  // pass, with the specialised FP32 silu passes (two atoms per thread); every FP32 fitting GEMM
  // shape is timed once (from the third force call), see MirapGemmTuner
  fit_rz = cuda;
  fit_s = cuda;
  gemm_tune = cuda;
  // MIRAP_KK_GEMM3X=0: the FP32 fitting GEMMs with cuBLAS, not as 3xTF32
  gemm3x = geti("MIRAP_KK_GEMM3X", 1) ? 1 : 0;
  gen_defaults(0);
}

// the defaults that depend on the generated readout in use (D features; 0: none); MIRAP_KK_GENW
// sets gen_w
template <class DeviceType> void PairMIRAPKokkos<DeviceType>::gen_defaults(int gen_d)
{
  const bool cuda = cc_major > 0, hopper = cc_major >= 9;
  auto geti = [](const char *name, int def) {
    const char *v = std::getenv(name);
    return v && v[0] ? std::atoi(v) : def;
  };
  // the generated backward capped at 128 registers (four 128-thread blocks per SM) on sm_90
  // for wide readouts (D > 200), whose live set is in local memory anyway; a narrow one
  // nearly fits 255 registers and the cap would make it spill
  gen_lb_bwd = hopper && gen_d > 200 ? 4 : 0;
  // the staged descriptor's angular moments by degree groups where one group holds them all
  // (one pass over the pairs instead of one per 4 channels), not for two groups
  int deg = 0;
  with_tier([&](auto t) {
    constexpr int N = decltype(t)::value;
    if constexpr (N > 0) deg = MIRAPKK_angp::AngP<N>::deg_split() == MIRAPKK_gen::Dims<N>::L ? 1 : 0;
  });
  desc_deg = deg;
  // MIRAP_KK_GENW bit mask: the warp-partitioned readout (1 forward, 2 backward). Default on
  // NVIDIA GPUs: both for wide readouts (D > 200), the backward only for a narrow one (its
  // thread-per-atom forward is faster). NVIDIA GPUs only (named barriers); on the host its
  // loop form (tests)
  gen_w = geti("MIRAP_KK_GENW", cuda ? (gen_d > 200 ? 3 : 2) : 0) & 3;
  if (vlen > 1 && !cuda) gen_w = 0;
  // (sub-teams per team of the backward: four for wide readouts, two for narrow ones)
  genw_s_bwd = gen_d > 200 ? 4 : 2;
  // Small systems: below dr2_below atoms per pass (a GPU's atoms) the team readout dr2
  // replaces the matching generated readout of layer 1, below mp_dr2_below that of a
  // message layer (a thread per atom leaves most of the GPU idle when there are few atoms; the
  // descriptor and force kernels of the generated dimensions stay)
  const bool amd = vlen > 1 && !cuda;
  dr2_below = amd ? 50000 : cuda ? 14000 : 0;
  mp_dr2_below = amd ? std::numeric_limits<int>::max() : cuda ? 50000 : 0;
}

template <class DeviceType> PairMIRAPKokkos<DeviceType>::~PairMIRAPKokkos()
{
  if (copymode) return;
  delete dr2;
  for (auto *r : mp_dr2) delete r;
  delete &model;
  delete &mp_layers;
#if MIRAP_VENDOR_BLAS == 1
#ifndef MIRAP_DOUBLE
  delete (MirapGemmTuner *) gemm_tuner;
#endif
#ifdef MIRAP_G3X
  mirap_gemm3x::destroy((mirap_gemm3x::Cache *) g3x);
#endif
  if (blas) cublasDestroy((cublasHandle_t) blas);
#elif MIRAP_VENDOR_BLAS == 2
  if (blas) rocblas_destroy_handle((rocblas_handle) blas);
#endif
  memoryKK->destroy_kokkos(k_eatom, eatom);
  if (allocated) {
    memory->destroy(setflag);
    memory->destroy(cutsq);
  }
}

template <class DeviceType> void PairMIRAPKokkos<DeviceType>::allocate()
{
  allocated = 1;
  const int n = atom->ntypes;
  memory->create(setflag, n + 1, n + 1, "pair:setflag");
  memory->create(cutsq, n + 1, n + 1, "pair:cutsq");
  for (int i = 1; i <= n; i++)
    for (int j = i; j <= n; j++) setflag[i][j] = 0;
}

// pair_style mirap/kk [experts auto|dynamic] [chunk N|off]
//   experts: composition experts merged at each run (auto) or whenever the composition changes
//   chunk: the atoms of a GPU in chunks of N (default 1048576; off: all at once), the per-atom
//          buffers sized by the chunk (memory); a GPU with at most N atoms runs one chunk
template <class DeviceType> void PairMIRAPKokkos<DeviceType>::settings(int narg, char **arg)
{
  const char *usage = "pair_style mirap/kk [experts auto|dynamic] [chunk N|off]";
  exp_dynamic = 0;
  chunk_atoms = 1048576;
  for (int i = 0; i < narg; i += 2) {
    if (i + 1 >= narg) error->all(FLERR, usage);
    if (strcmp(arg[i], "experts") == 0 && strcmp(arg[i + 1], "auto") == 0) exp_dynamic = 0;
    else if (strcmp(arg[i], "experts") == 0 && strcmp(arg[i + 1], "dynamic") == 0) exp_dynamic = 1;
    else if (strcmp(arg[i], "chunk") == 0 && strcmp(arg[i + 1], "off") == 0) chunk_atoms = 0;
    else if (strcmp(arg[i], "chunk") == 0) {
      chunk_atoms = utils::inumeric(FLERR, arg[i + 1], false, lmp);
      if (chunk_atoms < 1) error->all(FLERR, "pair_style mirap/kk: chunk N needs N >= 1 (or chunk off)");
    } else
      error->all(FLERR, usage);
  }
}

/* ----------------------------------------------------------------------
   pair_coeff * * model.txt El_1 .. El_ntypes   (NULL for unmapped types; the
   model file may be compressed: model.txt.xz, .gz, ...)
------------------------------------------------------------------------- */

template <class DeviceType> void PairMIRAPKokkos<DeviceType>::coeff(int narg, char **arg)
{
  if (!allocated) allocate();
  const int ntypes = atom->ntypes;
  if (narg != 3 + ntypes)
    error->all(FLERR, "pair_coeff * * <mirap model file> <one element per atom type>");
  if (strcmp(arg[0], "*") != 0 || strcmp(arg[1], "*") != 0)
    error->all(FLERR, "pair_coeff for mirap/kk must be * *");
  // a compressed model file (.xz, .gz, ...) through the decompressor of LAMMPS
  const std::string file = arg[2];
  FILE *pipe = nullptr;
  if (platform::has_compress_extension(file)) {
    if (!platform::file_is_readable(file)) error->all(FLERR, "cannot open MIRAP model file {}", file);
    pipe = platform::compressed_read(file);
    if (!pipe)
      error->all(FLERR,
                 "cannot read the compressed MIRAP model file {}: LAMMPS needs gzip support "
                 "(cmake -D WITH_GZIP=on) and the decompressor of the file (e.g. xz) on the PATH",
                 file);
  }
  try {
    if (pipe)
      MIRAPKK::read_mirap(pipe, model);
    else
      MIRAPKK::read_mirap(file, model);
  } catch (std::exception &e) {
    if (pipe) platform::pclose(pipe);
    error->all(FLERR, e.what());
  }
  if (pipe) platform::pclose(pipe);

  // the model is cut down to the elements the atom types map to (in order
  // of first use), so a many-element model runs as a small one
  std::vector<int> map_h(ntypes + 1, -1), keep;
  for (int t = 1; t <= ntypes; t++) {
    const std::string el = arg[2 + t];
    if (el == "NULL") continue;
    int found = -1;
    for (int k = 0; k < model.T; k++)
      if (model.types[k] == el) found = k;
    if (found < 0) error->all(FLERR, "element {} is not in the MIRAP model", el);
    const auto it = std::find(keep.begin(), keep.end(), found);
    map_h[t] = (int) (it - keep.begin());
    if (it == keep.end()) keep.push_back(found);
  }
  if (keep.empty()) error->all(FLERR, "pair_coeff for mirap/kk maps no atom type to an element");
  const int t_model = model.T;
  MIRAPKK::select_types(model, keep);
  if (comm->me == 0 && model.T < t_model)
    utils::logmesg(lmp, "mirap/kk: {} of the model's {} elements in use: {}\n", model.T, t_model,
                   utils::join_words(model.types, " "));
  for (int i = 1; i <= ntypes; i++)
    for (int j = i; j <= ntypes; j++) setflag[i][j] = (map_h[i] >= 0 && map_h[j] >= 0) ? 1 : 0;

  Kokkos::View<int *, DeviceType> dm("mirap:type_map", ntypes + 1);
  auto hm = Kokkos::create_mirror_view(dm);
  for (int t = 0; t <= ntypes; t++) hm(t) = map_h[t];
  Kokkos::deep_copy(dm, hm);
  d_type_map = dm;

  exp_amount.clear();
  exp_merges = 0;
  if (comm->me == 0 && model.n_exp)
    utils::logmesg(lmp, "mirap/kk: {} composition experts, merged for the composition of the simulated "
                   "atoms ({})\n", model.n_exp, exp_dynamic ? "checked every step" : "at each run");
  upload_model();
}

// a device copy (MIRAP_FLOAT) of host numbers
template <class DeviceType>
static Kokkos::View<MIRAP_FLOAT *, DeviceType> mirap_fview(const std::vector<double> &v, const std::string &name)
{
  Kokkos::View<MIRAP_FLOAT *, DeviceType> d(name, v.size() ? v.size() : 1);
  auto h = Kokkos::create_mirror_view(d);
  for (size_t k = 0; k < v.size(); k++) h(k) = (MIRAP_FLOAT) v[k];
  Kokkos::deep_copy(d, h);
  return d;
}

template <class DeviceType> void PairMIRAPKokkos<DeviceType>::upload_fitting()
{
  const auto &m = model;
  auto fview = [](const std::vector<double> &v, const std::string &name) {
    return mirap_fview<DeviceType>(v, name);
  };
  d_fit_w0 = fview(m.fit_w[0], "mirap:w0");
  d_fit_w1 = fview(m.fit_w[1], "mirap:w1");
  d_fit_w2 = fview(m.fit_w[2], "mirap:w2");
  d_fit_w3 = fview(m.fit_w[3], "mirap:w3");
  d_fit_b0 = fview(m.fit_b[0], "mirap:b0");
  d_fit_b1 = fview(m.fit_b[1], "mirap:b1");
  d_fit_b2 = fview(m.fit_b[2], "mirap:b2");
  d_fit_b3 = fview(m.fit_b[3], "mirap:b3");
  gemm3x_reset();
}

// GEMM weights uploaded: the 3xTF32 GEMMs' split copies are dropped
template <class DeviceType> void PairMIRAPKokkos<DeviceType>::gemm3x_reset()
{
#ifdef MIRAP_G3X
  mirap_gemm3x::reset((mirap_gemm3x::Cache *) g3x);
#endif
}

namespace {
// the element counts of the owned atoms (an array reduction: one counter per element)
template <class DeviceType, class TypeView, class MapView> struct MIRAPTypeCount {
  using value_type = double[];
  using size_type = int;
  int value_count;
  TypeView type;
  MapView map;
  KOKKOS_INLINE_FUNCTION void operator()(const int i, double *c) const
  {
    const int t = map(type(i));
    if (t >= 0) c[t] += 1.0;
  }
  KOKKOS_INLINE_FUNCTION void init(double *c) const
  {
    for (int t = 0; t < value_count; t++) c[t] = 0.0;
  }
  KOKKOS_INLINE_FUNCTION void join(double *a, const double *b) const
  {
    for (int t = 0; t < value_count; t++) a[t] += b[t];
  }
};
}  // namespace

template <class DeviceType> void PairMIRAPKokkos<DeviceType>::merge_for_composition()
{
  const int T = model.T;
  MIRAPTypeCount<DeviceType, decltype(type), decltype(d_type_map)> cf{T, type, d_type_map};
  Kokkos::View<double *, Kokkos::HostSpace> h("mirap:counts", T);
  Kokkos::parallel_reduce(Kokkos::RangePolicy<typename DeviceType::execution_space>(0, nlocal), cf, h);
  Kokkos::fence();
  std::vector<double> loc(T), glob(T);
  for (int t = 0; t < T; t++) loc[t] = h(t);
  MPI_Allreduce(loc.data(), glob.data(), T, MPI_DOUBLE, MPI_SUM, world);
  exp_pending = 0;
  if (glob == exp_amount) return;
  exp_amount = glob;
  std::vector<double> alpha;
  try {
    alpha = MIRAPKK::merge_experts(model, glob);
  } catch (std::exception &e) {
    error->all(FLERR, e.what());
  }
  upload_fitting();
  // (dynamic: the first ten merges are logged)
  if (comm->me == 0 && ++exp_merges <= 10) {
    std::string c, a;
    for (int t = 0; t < T; t++) c += fmt::format(" {}:{:.0f}", model.types[t], glob[t]);
    for (double x : alpha) a += fmt::format(" {:.4f}", x);
    utils::logmesg(lmp, "mirap/kk: experts merged for{} (alpha{})\n", c, a);
  }
}

template <class DeviceType> void PairMIRAPKokkos<DeviceType>::upload_model()
{
  const auto &m = model;
  T = m.T; KR = m.KR; L = m.L; WA = m.WA; D = m.D;
  S_ang = m.S_ang; S_raw = S_ang + 2 + T * KR; Z_size = m.Z_size;
  n_mp = (int) m.mp.size();
  Dfit = m.D_fit > 0 ? m.D_fit : m.D;
  n_inter = m.n_inter; n_scalar = m.n_scalar; f_s0 = m.f_s0; f_sa = m.f_sa;
  n_layers = m.n_layers;
  for (int n = 0; n < 4; n++) H[n] = m.H[n];
  for (int l = 0; l <= MIRAPKK::MAX_L; l++) {
    W[l] = m.W[l]; ang_off[l] = m.ang_off[l];
    zx_off[l] = m.zx_off[l]; zp_off[l] = m.zp_off[l]; K[l] = m.K[l];
    probe_identity[l] = m.probe_identity[l]; mix_off[l] = m.mix_off[l];
    probe_off[l] = m.probe_off[l];
  }
  rc_r_max = m.rc_r;
  rc_a_max = m.rc_a;
  n_quad = (int) m.quad_f.size();
  n_cub = (int) m.cub_f.size();
  n_inter_terms = (int) m.inter_k.size();
  n_sq = (int) m.sq_f.size();

  // limits of the per-thread buffers (mirap.envelope.limits checks them before training)
  int maxH = 0;
  for (int n = 0; n < n_layers; n++) maxH = maxH > H[n] ? maxH : H[n];
  std::string over;
  auto cap = [&](const char *what, int value, int limit) {
    if (value > limit)
      over += (over.empty() ? "" : ", ") + std::string(what) + " " + std::to_string(value) + " > " + std::to_string(limit);
  };
  cap("basis size", KR, MAX_K);
  cap("scalar channels W_0", W[0], MAX_W0);
  cap("angular channels W_1", WA, MAX_WA);
  cap("raw angular moments", S_ang, MAX_SANG);
  cap("Z buffer", Z_size, MAX_Z);
  cap("descriptor size", D, MAX_D);
  cap("coupled components", n_inter, MAX_INTER);
  cap("harmonics (l_max + 1)^2", (L + 1) * (L + 1), MAX_Y);
  if (!over.empty()) error->all(FLERR, "MIRAP model exceeds the limits of pair_style mirap/kk: {}", over);

  auto fview = [](const std::vector<double> &v, const std::string &name) {
    return mirap_fview<DeviceType>(v, name);
  };
  auto iview = [](const std::vector<int> &v, const std::string &name) {
    Kokkos::View<int *, DeviceType> d(name, v.size() ? v.size() : 1);
    auto h = Kokkos::create_mirror_view(d);
    for (size_t k = 0; k < v.size(); k++) h(k) = v[k];
    Kokkos::deep_copy(d, h);
    return d;
  };
  d_coef_rad = fview(m.coef_rad, "mirap:coef_rad");
  d_coef_ang = fview(m.coef_ang, "mirap:coef_ang");
  d_rc_r_pair = fview(m.rc_r_pair, "mirap:rc_r");
  d_rc_a_pair = fview(m.rc_a_pair, "mirap:rc_a");
  {
    std::vector<double> ir(m.rc_r_pair.size()), ia(m.rc_a_pair.size());
    for (size_t k = 0; k < ir.size(); k++) ir[k] = 1.0 / m.rc_r_pair[k];
    for (size_t k = 0; k < ia.size(); k++) ia[k] = 1.0 / m.rc_a_pair[k];
    d_irc_r_pair = fview(ir, "mirap:irc_r");
    d_irc_a_pair = fview(ia, "mirap:irc_a");
  }
  has_zbl = m.has_zbl;
  d_zbl = fview(m.zbl, "mirap:zbl");
  has_takeover = m.has_takeover;
  d_takeover = fview(m.takeover, "mirap:takeover");
  d_mix = fview(m.mix, "mirap:mix");
  d_probe = fview(m.probe, "mirap:probe");
  d_quad_f = iview(m.quad_f, "mirap:quad_f");
  d_quad_u = iview(m.quad_u, "mirap:quad_u");
  d_quad_v = iview(m.quad_v, "mirap:quad_v");
  d_quad_c = fview(m.quad_c, "mirap:quad_c");
  d_cub_f = iview(m.cub_f, "mirap:cub_f");
  d_cub_u = iview(m.cub_u, "mirap:cub_u");
  d_cub_v = iview(m.cub_v, "mirap:cub_v");
  d_cub_w = iview(m.cub_w, "mirap:cub_w");
  d_cub_c = fview(m.cub_c, "mirap:cub_c");
  d_inter_k = iview(m.inter_k, "mirap:inter_k");
  d_inter_u = iview(m.inter_u, "mirap:inter_u");
  d_inter_v = iview(m.inter_v, "mirap:inter_v");
  d_inter_c = fview(m.inter_c, "mirap:inter_c");
  d_sq_f = iview(m.sq_f, "mirap:sq_f");
  d_sq_k = iview(m.sq_k, "mirap:sq_k");
  d_q_mean = fview(m.q_mean, "mirap:q_mean");
  d_q_inv_std = fview(m.q_inv_std, "mirap:q_inv_std");
  d_w_out = fview(m.w_out, "mirap:w_out");
  d_e_ref = fview(m.e_ref, "mirap:e_ref");
  has_linear = m.has_linear;
  lin_bwd = has_linear;
  if (has_linear) d_linear = fview(m.linear, "mirap:linear");
  upload_fitting();

  // (any number of elements: the fast kernels take the elements in blocks of MIRAPKK_gen::TB)
  fast = (L <= 4 && KR <= 12) ? 1 : 0;
  // the shared fitting net (every layer's weights shared, per-element first
  // bias; silu) runs as GEMMs on GPUs; on the host only when a layer is
  // too wide for the per-atom kernels, or with message layers
  {
    fit_gemm = vlen > 1 || maxH > MAX_H || n_mp > 0;
#if MIRAP_VENDOR_BLAS == 1
    const bool cublas = std::is_same<typename DeviceType::execution_space, Kokkos::Cuda>::value;
    const char *blas_name = "cuBLAS";
#elif MIRAP_VENDOR_BLAS == 2
    const bool cublas = std::is_same<typename DeviceType::execution_space, Kokkos::HIP>::value;
    const char *blas_name = "rocBLAS";
#else
    const bool cublas = false;
    const char *blas_name = "";
#endif
    if (fit_gemm && comm->me == 0)
      utils::logmesg(lmp, "mirap/kk: shared fitting net as GEMMs ({})\n", cublas ? blas_name : "portable kernel");
  }
  // the generated readout of this build that matches the model's architecture (the checksum
  // covers the feature program and the dimensions; slot 3, the build's own, before the tiers)
  gen = 0;
  int gen_d = 0;
  std::string gen_name;
  {
    const unsigned long long cs = MIRAPKK::program_checksum(m);
    auto match = [&](int n, unsigned long long c, int d, const char *name, int nconst, int nmix, int nprobe) {
      if (gen || cs != c) return;
      if (nconst > 0 && ((int) m.mix.size() != nmix || (int) m.probe.size() != nprobe)) return;
      gen = n;
      gen_d = d;
      gen_name = name;
      if (nconst > 0) {
        // [mix | probe | scale | shift], the layout of kokkos/tools/gen_atom.py
        int o = 0;
        for (double v : m.mix) kc.v[o++] = (MIRAP_FLOAT) v;
        for (double v : m.probe) kc.v[o++] = (MIRAP_FLOAT) v;
        for (int f0 = 0; f0 < D; f0++) kc.v[o + f0] = (MIRAP_FLOAT) m.q_inv_std[f0];
        for (int f0 = 0; f0 < D; f0++) kc.v[o + D + f0] = (MIRAP_FLOAT) (-m.q_mean[f0] * m.q_inv_std[f0]);
      }
    };
#define MIRAP_GEN_MATCH(N, ...) \
    match(N, MIRAP_GEN##N##_CHECKSUM, MIRAP_GEN##N##_D, MIRAP_GEN##N##_NAME, __VA_ARGS__)
#ifdef MIRAP_GEN3_NCONST
    MIRAP_GEN_MATCH(3, MIRAP_GEN3_NCONST, MIRAP_GEN3_NMIX, MIRAP_GEN3_NPROBE);
#elif defined(MIRAP_GEN3)
    MIRAP_GEN_MATCH(3, 0, 0, 0);
#endif
#ifdef MIRAP_GEN1_NCONST
    MIRAP_GEN_MATCH(1, MIRAP_GEN1_NCONST, MIRAP_GEN1_NMIX, MIRAP_GEN1_NPROBE);
#elif defined(MIRAP_GEN1)
    MIRAP_GEN_MATCH(1, 0, 0, 0);
#endif
#ifdef MIRAP_GEN2_NCONST
    MIRAP_GEN_MATCH(2, MIRAP_GEN2_NCONST, MIRAP_GEN2_NMIX, MIRAP_GEN2_NPROBE);
#elif defined(MIRAP_GEN2)
    MIRAP_GEN_MATCH(2, 0, 0, 0);
#endif
#ifdef MIRAP_GEN4_NCONST
    MIRAP_GEN_MATCH(4, MIRAP_GEN4_NCONST, MIRAP_GEN4_NMIX, MIRAP_GEN4_NPROBE);
#elif defined(MIRAP_GEN4)
    MIRAP_GEN_MATCH(4, 0, 0, 0);
#endif
#ifdef MIRAP_GEN5_NCONST
    MIRAP_GEN_MATCH(5, MIRAP_GEN5_NCONST, MIRAP_GEN5_NMIX, MIRAP_GEN5_NPROBE);
#elif defined(MIRAP_GEN5)
    MIRAP_GEN_MATCH(5, 0, 0, 0);
#endif
#undef MIRAP_GEN_MATCH
  }
  const char *ng = std::getenv("MIRAP_KK_NOGEN");
  const bool nogen = gen && ((ng && ng[0] == '1') || !gen_built);
  if (comm->me == 0) {
    if (gen)
      utils::logmesg(lmp, "mirap/kk: generated readout {} (slot {}) matches the model: {}\n", gen_name, gen,
                     !gen_built ? "off (compiled for the GPU only)" : nogen ? "off (MIRAP_KK_NOGEN=1)" : "in use");
    else
      utils::logmesg(lmp, "mirap/kk: no generated readout of this build matches the model\n");
  }
  if (nogen) gen = 0;
  if (!gen) gen_d = 0;
  gen_defaults(gen_d);
  if (gen && gen_w && comm->me == 0)
    utils::logmesg(lmp, "mirap/kk: warp-partitioned readout (8 warps per 32 atoms): {}{}\n",
                   gen_w & 1 ? "forward " : "", gen_w & 2 ? "backward" : "");
  setup_dr2();
  // the fast kernels compiled for the generated model's dimensions (the
  // checksum covers them)
  // (MIRAP_KK_GENDIMS bit mask: 1 descriptor, 2 radial forces, 4 angular
  // forces of TagMIRAPAngFlat, the fallback of TagMIRAPAngPairs)
  gen_dims = 0;
  int angp_cst = 0;
  with_tier([&](auto t) {
    constexpr int N = decltype(t)::value;
    // (+ the radial forces on GPUs: TagMIRAPForceRadG)
    if constexpr (N > 0) {
      if (fast) gen_dims = vlen > 1 ? 3 : 1;
      angp_cst = MIRAPKK_angp::AngP<N>::CST;
    }
  });
  gen_ok = gen_dims;
  const char *gd = std::getenv("MIRAP_KK_GENDIMS");
  if (gen_dims && gd && gd[0]) gen_dims = std::atoi(gd) & 7;
  if (gen_dims && comm->me == 0)
    utils::logmesg(lmp, "mirap/kk: fast kernels compiled for the model's dimensions: in use (mask {})\n",
                   gen_dims);
  // (on by default where the generated dimensions apply)
  // (and while the coefficient blocks of all element pairs fit the team scratch)
  if (ang_pairs && (!gen_ok || T * T * angp_cst > MAX_STAGE)) ang_pairs = 0;
  if (ang_pairs && comm->me == 0)
    utils::logmesg(lmp, "mirap/kk: angular forces over pair-balanced teams ({} pairs per team)\n", angp_P);
  // the angular pairs' radial forces with their angular ones
  radf = ang_pairs && T <= MIRAPKK_gen::TB;
  upload_mp();
  // MIRAP_KK_FITROWS: the FP32 fitting net in blocks of this many atoms, its buffers one
  // block high (a multiple of 8; 0: all atoms at once). Default: all for local models,
  // 262144 for models with message layers (whose net input D + sum D_t is wide)
  {
    const char *fr = std::getenv("MIRAP_KK_FITROWS");
    fit_rows = fr && fr[0] ? std::atoi(fr) : (n_mp > 0 ? 262144 : 0);
    fit_rows = fit_rows > 0 ? (fit_rows + 7) / 8 * 8 : 0;
    // the chunks of pair_style ... chunk N (default 1048576); models with two or more message
    // layers run all atoms at once (one message layer: compute_stream_mp)
    const char *ml = std::getenv("MIRAP_KK_MEMLOG");
    memlog = ml && std::atoi(ml) > 0 ? std::atoi(ml) : 0;
    stream_chunk = chunk_atoms > 0 && n_mp <= 1 ? (chunk_atoms + 7) / 8 * 8 : 0;
    if (comm->me == 0) {
      if (stream_chunk)
        utils::logmesg(lmp, "mirap/kk: a GPU's atoms in chunks of {} when it has more (pair_style mirap/kk "
                       "chunk N|off)\n", stream_chunk);
      else if (chunk_atoms > 0)
        utils::logmesg(lmp, "mirap/kk: all atoms at once (chunks need at most one message layer)\n");
    }
  }
}

template <class DeviceType> void PairMIRAPKokkos<DeviceType>::init_style()
{
  if (force->newton_pair == 0) error->all(FLERR, "pair_style mirap/kk requires newton on");
  if (strcmp(update->unit_style, "metal") != 0) error->all(FLERR, "pair_style mirap/kk requires units metal");
  neighflag = lmp->kokkos->neighflag;
  auto request = neighbor->add_request(this, NeighConst::REQ_FULL);
  request->set_kokkos_host(std::is_same_v<DeviceType, LMPHostType> &&
                           !std::is_same_v<DeviceType, LMPDeviceType>);
  request->set_kokkos_device(std::is_same_v<DeviceType, LMPDeviceType>);
  if (neighflag == FULL)
    error->all(FLERR, "pair_style mirap/kk: use the default 'package kokkos neigh half'");
  exp_pending = 1;                // (composition experts: merged at the first step of the run)
}

template <class DeviceType> double PairMIRAPKokkos<DeviceType>::init_one(int, int)
{
  double rc = rc_r_max > rc_a_max ? rc_r_max : rc_a_max;
  for (const auto &ms : model.mp) rc = ms.rc > rc ? ms.rc : rc;
  return rc;
}

template <class DeviceType> void PairMIRAPKokkos<DeviceType>::grow_atoms(int inum, int maxneigh)
{
  if (inum <= cap_atoms && maxneigh <= cap_neigh) return;
  // a multiple of 8: the leading dimension of the GEMM matrices (tensor cores). Models
  // with message layers (wide per-atom buffers) start without the 20 % headroom (one
  // rank keeps its atoms) and grow by 1.2x when a later step has more
  const double head = ((n_mp > 0 && cap_atoms == 0) || stream_on) ? 1.0 : 1.2;
  cap_atoms = inum > cap_atoms ? ((int) (head * inum) + 8) / 8 * 8 : cap_atoms;
  cap_neigh = maxneigh > cap_neigh ? maxneigh : cap_neigh;
  d_nr = t_int_1d("mirap:nr", cap_atoms);
  d_na = t_int_1d("mirap:na", cap_atoms);
  cap_r = cap_a = 0;                   // (re)sized by build_lists
  d_raw = t_float_2d_left("mirap:raw", cap_atoms, S_raw);
  d_abar = t_float_2d_left("mirap:abar", cap_atoms, S_raw);
  d_q = t_float_2d_left("mirap:q", cap_atoms, Dfit);      // [q^ | m^(1) | ..]: the net's input
  d_qbar = t_float_2d_left("mirap:qbar", cap_atoms, Dfit);
  d_ei = t_float_1d("mirap:ei", cap_atoms);
  d_aoff = t_int_1d("mirap:aoff", cap_atoms + 1);
  d_rmask = t_int_2d_left(Kokkos::view_alloc(std::string("mirap:rmask"), Kokkos::WithoutInitializing), cap_atoms,
                            (cap_neigh + 31) / 32);
}

// compact lists. Capacities: the full-list width on the first
// call, then 1.2x the largest count (shrunk once, grown on overflow).
template <class DeviceType> void PairMIRAPKokkos<DeviceType>::build_lists(int inum)
{
  auto alloc = [&](int cr, int ca) {
    cap_r = cr;
    cap_a = ca;
    d_nbr_r = t_int_2d_left(Kokkos::view_alloc(std::string("mirap:nbr_r"), Kokkos::WithoutInitializing), cap_atoms, cap_r);
    d_nbr_a = t_int_2d_left(Kokkos::view_alloc(std::string("mirap:nbr_a"), Kokkos::WithoutInitializing), cap_atoms, cap_a);
  };
  if (cap_r == 0 || cap_a == 0) alloc(cap_neigh, cap_neigh);
  for (int pass = 0; pass < 3; pass++) {
    Kokkos::parallel_for(Kokkos::RangePolicy<DeviceType, TagMIRAPBuildLists>(0, inum), *this);
    int mr = 0, ma = 0;
    auto nr = d_nr, na = d_na;
    Kokkos::parallel_reduce(
        Kokkos::RangePolicy<DeviceType>(0, inum),
        KOKKOS_LAMBDA(const int ii, int &m) { m = nr(ii) > m ? nr(ii) : m; }, Kokkos::Max<int>(mr));
    Kokkos::parallel_reduce(
        Kokkos::RangePolicy<DeviceType>(0, inum),
        KOKKOS_LAMBDA(const int ii, int &m) { m = na(ii) > m ? na(ii) : m; }, Kokkos::Max<int>(ma));
    const int wr = (int) (1.2 * mr) + 1 < cap_neigh ? (int) (1.2 * mr) + 1 : cap_neigh;
    const int wa = (int) (1.2 * ma) + 1 < cap_neigh ? (int) (1.2 * ma) + 1 : cap_neigh;
    const bool fits = mr <= cap_r && ma <= cap_a;
    const bool wasteful = 2 * cap_r > 3 * wr || 2 * cap_a > 3 * wa;
    if (fits && !(wasteful && pass == 0)) return;
    alloc(fits ? wr : (wr > cap_r ? wr : cap_r), fits ? wa : (wa > cap_a ? wa : cap_a));
  }
}

// fast-path descriptor: radial sums from the full list, the angular compact list
// written on the way (capacity: 1.2x the largest count; on overflow the
// list grows and the kernel runs again; oversize lists shrink next step)
template <class DeviceType> void PairMIRAPKokkos<DeviceType>::descriptor_fast(int inum)
{
  auto alloc = [&](int ca) {
    cap_a = ca;
    d_nbr_a = t_int_2d_left(Kokkos::view_alloc(std::string("mirap:nbr_a"), Kokkos::WithoutInitializing), cap_atoms, cap_a);
  };
  if (cap_a == 0) alloc(cap_neigh);
  else if (want_cap_a > 0 && 2 * cap_a > 3 * want_cap_a && (!stream_on || stream_first)) alloc(want_cap_a);
  for (int pass = 0; pass < 2; pass++) {
    if (stage_coef && T * T * KR * WA <= MAX_STAGE) {
      if (gen_dims & 1) {
        // (the launch bounds desc_lb takes on the build's backend: 3 / 4 on NVIDIA GPUs, 2 on AMD's)
        auto lb = [&](auto cbc, auto nc, auto tk) {
          constexpr int CB = decltype(cbc)::value, N = decltype(nc)::value;
          constexpr bool TK = decltype(tk)::value;
          if constexpr (on_hip) launch_desc_team<CB, N, 2, TK>(inum);
          else if constexpr (on_host) launch_desc_team<CB, N, 3, TK>(inum);
          else if (desc_lb == 4) launch_desc_team<CB, N, 4, TK>(inum);
          else launch_desc_team<CB, N, 3, TK>(inum);
        };
        with_tier([&](auto t) {
          constexpr int N = decltype(t)::value;
          if constexpr (N > 0)
            with_tk([&](auto tk) {
              if (desc_deg) lb(std::integral_constant<int, 0>{}, t, tk);
              else lb(std::integral_constant<int, 4>{}, t, tk);
            });
        });
      } else with_tk([&](auto tk) { launch_desc_team<4, 0, 3, decltype(tk)::value>(inum); });
    } else {
      Kokkos::parallel_for(Kokkos::RangePolicy<DeviceType, TagMIRAPDescFast>(0, inum), *this);
    }
    int ma = 0;
    long long sa = 0;
    auto na = d_na;
    Kokkos::parallel_reduce(
        Kokkos::RangePolicy<DeviceType>(0, inum),
        KOKKOS_LAMBDA(const int ii, int &m) { m = na(ii) > m ? na(ii) : m; }, Kokkos::Max<int>(ma));
    if (ang_pairs) {
      // first pair of every atom (exclusive scan) and the atom holding each
      // team's first pair; counts past the capacity (a pass that overflows,
      // redone below) count as 0
      const int P = angp_P, n = inum, cap = cap_a;
      const long long nts = (long long) n * cap / P + 2;
      if ((long long) d_tstart.extent(0) < nts)
        d_tstart = t_int_1d(Kokkos::view_alloc(std::string("mirap:tstart"), Kokkos::WithoutInitializing), nts);
      auto ao = d_aoff;
      auto ts = d_tstart;
      int tot = 0;
      Kokkos::parallel_scan(
          Kokkos::RangePolicy<DeviceType>(0, inum),
          KOKKOS_LAMBDA(const int ii, int &part, const bool final) {
            const int c = na(ii) <= cap ? na(ii) : 0;
            if (final) {
              ao(ii) = part;
              for (int t = (part + P - 1) / P; t * P < part + c; t++) ts(t) = ii;
              if (ii == n - 1) ao(n) = part + c;
            }
            part += c;
          },
          tot);
      sa = tot;
      angp_teams0 = (tot + P - 1) / P;
      angp_teams = (tot + angp_P - 1) / angp_P;
      // atoms per scratch chunk: every team's atoms in one chunk while no atom
      // has fewer than half the mean count of pairs
      const int half = (int) (0.5 * tot / (inum > 0 ? inum : 1));
      angp_nac = angp_P / (half > 1 ? half : 1) + 2;
      if (angp_nac > 32) angp_nac = 32;
      if (angp_nac_env > 0) angp_nac = angp_nac_env;
    } else {
      Kokkos::parallel_reduce(
          Kokkos::RangePolicy<DeviceType>(0, inum),
          KOKKOS_LAMBDA(const int ii, long long &t) { t += na(ii); }, sa);
    }
    const double mean = inum > 0 ? (double) sa / inum : 1.0;
    flat_atoms = (int) (flat_threads / (mean > 1.0 ? mean : 1.0));
    if (flat_atoms < 1) flat_atoms = 1;
    if (flat_atoms > 32) flat_atoms = 32;
    want_cap_a = (int) (1.2 * ma) + 1 < cap_neigh ? (int) (1.2 * ma) + 1 : cap_neigh;
    if (stream_on) {   // the next step's shrink is decided on the widest chunk
      if (stream_first && pass == 0) stream_wmax = 0;
      stream_wmax = want_cap_a > stream_wmax ? want_cap_a : stream_wmax;
    }
    if (ma <= cap_a) {
      return;
    }
    alloc(want_cap_a);
  }
}

// the stride of one (t_i, t_j) block of the staged descriptor's coefficient
// table: at least n = KR WA floats and 4 (mod 32), so that the blocks start 4
// banks apart (the 32 banks of 4 B): the lanes of a wave read the blocks of
// their own type pairs, which at a stride of KR WA (S: 72 floats, 8 banks)
// share banks every few blocks (bank conflicts)
KOKKOS_INLINE_FUNCTION constexpr int mirap_coef_stride(const int n)
{
  return n + ((4 - n) % 32 + 32) % 32;
}

template <class DeviceType>
template <int CB, int TIER, int LB, bool TK>
void PairMIRAPKokkos<DeviceType>::launch_desc_team(int inum)
{
  // LB: blocks per SM (waves per SIMD on AMD GPUs): the register cap
  Kokkos::TeamPolicy<DeviceType, TagMIRAPDescFastT<CB, TIER, TK>, Kokkos::LaunchBounds<128, LB>> pol(
      (inum + team_threads - 1) / team_threads, team_threads, 1);
  pol.set_scratch_size(0, Kokkos::PerTeam(sizeof(MIRAP_FLOAT) * T * T * mirap_coef_stride(KR * WA) + sizeof(mirap_v4)));
  Kokkos::parallel_for(pol, *this);
}

// the readout: the net, then its linear term's energy (d_ei: read only on energy steps; the
// term's gradient is added in the readouts' backward, MIRAP_QBAR)
template <class DeviceType> void PairMIRAPKokkos<DeviceType>::launch_fitting(int inum)
{
  launch_net(inum);
  if (has_linear && eflag_either)
    Kokkos::parallel_for(Kokkos::RangePolicy<DeviceType, TagMIRAPLinear>(0, inum), *this);
}

// the fitting net: a register-resident kernel for one hidden layer of a
// supported width, the generic kernel otherwise
template <class DeviceType> void PairMIRAPKokkos<DeviceType>::launch_net(int inum)
{
  if (fit_gemm) {
    fitting_gemm(inum);
    return;
  }
  if (n_layers == 1) {
    switch (H[0]) {
      case 8: launch_fit1<8>(inum); return;
      case 16: launch_fit1<16>(inum); return;
      case 24: launch_fit1<24>(inum); return;
      case 32: launch_fit1<32>(inum); return;
      case 40: launch_fit1<40>(inum); return;
      case 48: launch_fit1<48>(inum); return;
      case 64: launch_fit1<64>(inum); return;
      case 80: launch_fit1<80>(inum); return;
      case 96: launch_fit1<96>(inum); return;
      case 128: launch_fit1<128>(inum); return;
      default: break;
    }
  }
  Kokkos::parallel_for(Kokkos::RangePolicy<DeviceType, TagMIRAPFitting>(0, inum), *this);
}

/* ---------------------------------------------------------------------- */

// MIRAP_KK_MEMLOG=<n>: at the n-th compute call, the device memory of the views of this pair
// style and of the LAMMPS arrays it reads (bytes per owned atom), and the device's free memory
template <class DeviceType> void PairMIRAPKokkos<DeviceType>::mem_report(int inum_all)
{
  if (comm->me != 0) return;
  double tot = 0;
  auto line = [&](const char *name, double bytes) {
    tot += bytes;
    utils::logmesg(lmp, "mirap/kk mem {:<14s} {:12.1f} MB {:9.2f} B/atom\n", name, bytes / 1e6,
                   bytes / (inum_all > 0 ? inum_all : 1));
  };
  auto sz = [](const auto &v) { return (double) v.span() * sizeof(typename std::decay_t<decltype(v)>::value_type); };
  utils::logmesg(lmp, "mirap/kk mem report: {} atoms, {} with ghosts, stream {} (chunk {}), cap_atoms {} cap_a {} cap_neigh {}\n",
                 inum_all, nall, stream_on, stream_chunk, cap_atoms, cap_a, cap_neigh);
  line("nbr_a", sz(d_nbr_a));
  line("nr+na+aoff+ei", sz(d_nr) + sz(d_na) + sz(d_aoff) + sz(d_ei));
  line("q+qbar", sz(d_q) + sz(d_qbar));
  line("fit act/adj", sz(d_fa0) + sz(d_fa1) + sz(d_fa2) + sz(d_fa3) + sz(d_fb) + sz(d_fd0) + sz(d_fd1) + sz(d_fd2) + sz(d_fd3));
  line("tstart", sz(d_tstart));
  line("pos(packed)", sz(d_pos));
  line("ff (FBUF)", sz(d_ff));
  if (n_mp > 0) {
    double hh = sz(d_mp_hbar), pa = sz(d_mp_bar) + sz(d_mp_a) + sz(d_mp_g);
    for (const auto &d : mp_layers) {
      hh += sz(d.h);
      pa += sz(d.raw) + sz(d.z1);
    }
    line("mp h,dE/dh", hh);
    line("mp raw,z1,bar,a,g", pa);
  }
  line("nbr_r,raw,abar", sz(d_nbr_r) + sz(d_raw) + sz(d_abar));
  utils::logmesg(lmp, "mirap/kk mem   pair-style total {:.1f} MB = {:.2f} B/atom\n", tot / 1e6, tot / (inum_all > 0 ? inum_all : 1));
  // LAMMPS arrays on the device
  double lt = 0;
  auto ll = [&](const char *name, double bytes) {
    lt += bytes;
    utils::logmesg(lmp, "mirap/kk mem {:<14s} {:12.1f} MB {:9.2f} B/atom\n", name, bytes / 1e6,
                   bytes / (inum_all > 0 ? inum_all : 1));
  };
  ll("neighbors", sz(d_neighbors) + sz(d_numneigh) + sz(d_ilist));
  ll("x,f,v,type,tag", sz(atomKK->k_x.view<DeviceType>()) + sz(atomKK->k_f.view<DeviceType>()) +
         sz(atomKK->k_v.view<DeviceType>()) + sz(atomKK->k_type.view<DeviceType>()) +
         sz(atomKK->k_tag.view<DeviceType>()));
  utils::logmesg(lmp, "mirap/kk mem   LAMMPS arrays listed {:.1f} MB = {:.2f} B/atom\n", lt / 1e6, lt / (inum_all > 0 ? inum_all : 1));
#ifdef KOKKOS_ENABLE_CUDA
  size_t fr = 0, tt = 0;
  cudaMemGetInfo(&fr, &tt);
  utils::logmesg(lmp, "mirap/kk mem   device used {:.1f} MB of {:.1f} MB\n", (tt - fr) / 1e6, tt / 1e6);
#endif
}

// the descriptor and the layer-1 readout of the atoms of the list: q^ in d_q
template <class DeviceType> void PairMIRAPKokkos<DeviceType>::path3_forward(int inum)
{
  if (fast) {
    descriptor_fast(inum);   // (staged team version chosen inside)
  } else {
    build_lists(inum);
    Kokkos::parallel_for(Kokkos::RangePolicy<DeviceType, TagMIRAPDescriptor>(0, inum), *this);
  }
  if (gen && !gen_dr2(inum))
    gen_readout_slot(inum, false);
  else if (dr2_on)
    launch_dr2(inum, false);
  else
    Kokkos::parallel_for(Kokkos::RangePolicy<DeviceType, TagMIRAPAtomForward>(0, inum), *this);
}

// the layer-1 readout adjoint (from d_qbar) to the forces
template <class DeviceType> void PairMIRAPKokkos<DeviceType>::path3_backward(int inum)
{
  if (gen && !gen_dr2(inum))
    gen_readout_slot(inum, true);
  else if (dr2_on)
    launch_dr2(inum, true);
  else
    Kokkos::parallel_for(Kokkos::RangePolicy<DeviceType, TagMIRAPAtomBackward>(0, inum), *this);
  if (fast) {
    // radial forces only (the angular ones follow)
    if (gen_dims & 2)
      with_tier([&](auto t) {
        constexpr int N = decltype(t)::value;
        if constexpr (N > 0)
          with_tk([&](auto tk) {
            constexpr bool TK = decltype(tk)::value;
            if constexpr (on_hip) launch_gen<TagMIRAPForceRadG<N, TK>, 2>(inum, rad_lb);
            else launch_gen<TagMIRAPForceRadG<N, TK>>(inum, rad_lb);
          });
      });
    else Kokkos::parallel_for(Kokkos::RangePolicy<DeviceType, TagMIRAPForceRad>(0, inum), *this);
    const size_t per_team = sizeof(MIRAP_FLOAT) * (T * T * KR * WA <= MAX_STAGE ? T * T * KR * WA : 0);
    const size_t per_atom = sizeof(MIRAP_FLOAT) * (S_ang + 4);
    if (ang_pairs) {
      if (angp_teams > 0)
        with_tier([&](auto t) {
          constexpr int N = decltype(t)::value;
          if constexpr (N > 0) {
            using AP = MIRAPKK_angp::AngP<N>;
            const size_t scr = sizeof(MIRAP_FLOAT) * (T * T * AP::CST + angp_nac * AP::SW) +
                sizeof(int) * (angp_nac + 1) + 4 * sizeof(mirap_v4);
            with_tk([&](auto tk) {
              launch_angp<N, decltype(tk)::value>(typename DeviceType::execution_space(), scr);
            });
          }
        });
    } else {
      const int nt = (inum + flat_atoms - 1) / flat_atoms;
      const size_t scr = per_team + flat_atoms * per_atom + sizeof(int) * (flat_atoms + 1);
      auto flat = [&](auto t) {
        with_tk([&](auto tk) {
          Kokkos::TeamPolicy<DeviceType, TagMIRAPAngFlat<decltype(t)::value, decltype(tk)::value>> pol(
              nt, flat_threads, 1);
          pol.set_scratch_size(0, Kokkos::PerTeam(scr));
          Kokkos::parallel_for(pol, *this);
        });
      };
      if (gen_dims & 4) with_tier(flat);
      else flat(std::integral_constant<int, 0>{});
    }
  } else
    Kokkos::parallel_for(Kokkos::RangePolicy<DeviceType, TagMIRAPForce>(0, inum), *this);
}

// ZBL forces and the energy of the atoms of the list
template <class DeviceType> void PairMIRAPKokkos<DeviceType>::zbl_energy(int inum)
{
  if (has_zbl && fast) Kokkos::parallel_for(Kokkos::RangePolicy<DeviceType, TagMIRAPZbl<true>>(0, inum), *this);
  else if (has_zbl) Kokkos::parallel_for(Kokkos::RangePolicy<DeviceType, TagMIRAPZbl<false>>(0, inum), *this);

  auto ei = d_ei;
  if (eflag_global) {
    double e = 0.0;
    Kokkos::parallel_reduce(
        Kokkos::RangePolicy<DeviceType>(0, inum),
        KOKKOS_LAMBDA(const int ii, double &s) { s += ei(ii); }, e);
    eng_vdwl += e;
  }
  if (eflag_atom) {
    auto ea = d_eatom;
    auto il = d_ilist;
    Kokkos::parallel_for(
        Kokkos::RangePolicy<DeviceType>(0, inum),
        KOKKOS_LAMBDA(const int ii) { ea(il(ii)) = ei(ii); });
    k_eatom.template modify<DeviceType>();
    mirapkk::sync_to_host(k_eatom);
  }
}

// per-atom virial: d_cv zeroed for the owned and ghost atoms of the step
template <class DeviceType> void PairMIRAPKokkos<DeviceType>::peratom_virial_begin()
{
  if ((int) d_cv.extent(0) < nall)
    d_cv = Kokkos::View<double *[9], Kokkos::LayoutRight, DeviceType>(
        Kokkos::view_alloc(std::string("mirap:cv"), Kokkos::WithoutInitializing), (int) (1.2 * nall) + 1);
  Kokkos::deep_copy(Kokkos::subview(d_cv, std::make_pair(0, nall), Kokkos::ALL), 0.0);
}

// ... and to LAMMPS' host arrays (ghost rows included: the computes add them to their owners):
// cvatom all nine components, vatom the symmetric part
template <class DeviceType> void PairMIRAPKokkos<DeviceType>::peratom_virial_end()
{
  const auto cv = Kokkos::subview(d_cv, std::make_pair(0, nall), Kokkos::ALL);
  const auto h = Kokkos::create_mirror_view(cv);
  Kokkos::deep_copy(h, cv);
  if (cvflag_atom && cvatom_rows < atom->nmax) {
    memory->destroy(cvatom);
    cvatom_rows = atom->nmax;
    memory->create(cvatom, cvatom_rows, 9, "pair:cvatom");
  }
  if (vflag_atom && vatom_rows < atom->nmax) {
    memory->destroy(vatom);
    vatom_rows = atom->nmax;
    memory->create(vatom, vatom_rows, 6, "pair:vatom");
  }
  for (int i = 0; i < nall; i++) {
    if (cvflag_atom)
      for (int c = 0; c < 9; c++) cvatom[i][c] = h(i, c);
    if (vflag_atom) {
      vatom[i][0] = h(i, 0);
      vatom[i][1] = h(i, 1);
      vatom[i][2] = h(i, 2);
      vatom[i][3] = 0.5 * (h(i, 3) + h(i, 6));
      vatom[i][4] = 0.5 * (h(i, 4) + h(i, 7));
      vatom[i][5] = 0.5 * (h(i, 5) + h(i, 8));
    }
  }
}

template <class DeviceType> void PairMIRAPKokkos<DeviceType>::compute(int eflag_in, int vflag_in)
{
  eflag = eflag_in;
  vflag = vflag_in;
  ev_init(eflag, vflag, 0);
  vatom_on = (vflag_atom || cvflag_atom) ? 1 : 0;
  if (vatom_on && n_mp > 1)
    error->all(FLERR, "pair_style mirap/kk: the per-atom virial (compute stress/atom, centroid/stress/atom, "
                      "heat/flux) of models with more than one message layer is not supported");
  if (eflag_atom) {
    memoryKK->destroy_kokkos(k_eatom, eatom);
    memoryKK->create_kokkos(k_eatom, eatom, maxeatom, "pair:eatom");
    d_eatom = k_eatom.template view<DeviceType>();
  }

  atomKK->sync(execution_space, X_MASK | F_MASK | TYPE_MASK);
  x = atomKK->k_x.view<DeviceType>();
  f = atomKK->k_f.view<DeviceType>();
  type = atomKK->k_type.view<DeviceType>();
  nlocal = atom->nlocal;
  nall = atom->nlocal + atom->nghost;
  if (model.n_exp && (exp_pending || exp_dynamic)) merge_for_composition();
  if (vatom_on) peratom_virial_begin();

  NeighListKokkos<DeviceType> *k_list = static_cast<NeighListKokkos<DeviceType> *>(list);
  d_ilist = k_list->d_ilist;
  d_numneigh = k_list->d_numneigh;
  d_neighbors = k_list->d_neighbors;
  const int inum_all = list->inum;
  // pair_style ... chunk N: the atoms in chunks of stream_chunk (their per-atom buffers sized by the
  // chunk); one chunk, i.e. the unchanged path, when the system is not larger than a chunk
  const bool stream = stream_chunk > 0 && n_mp <= 1 && inum_all > stream_chunk;
  const int cchunk = stream ? stream_chunk : inum_all;
  stream_on = stream ? 1 : 0;
  grow_atoms(stream ? cchunk : inum_all, d_neighbors.extent(1));

  copymode = 1;
  if (fast) {
    if ((int) d_pos.extent(0) < nall)
      d_pos = Kokkos::View<MIRAPPos<KK_REAL> *, DeviceType>(
          Kokkos::view_alloc(std::string("mirap:pos"), Kokkos::WithoutInitializing), (int) (1.2 * nall) + 1);
    Kokkos::parallel_for(Kokkos::RangePolicy<DeviceType, TagMIRAPPackPos>(0, nall), *this);
  }
  if (fbuf) {
    if ((int) d_ff.extent(0) < nall)
      d_ff = Kokkos::View<MIRAP_FLOAT **, Kokkos::LayoutRight, DeviceType>(
          Kokkos::view_alloc(std::string("mirap:ff"), Kokkos::WithoutInitializing), (int) (1.2 * nall) + 1, 3);
    auto ff = d_ff;
    Kokkos::parallel_for(
        Kokkos::RangePolicy<DeviceType>(0, nall), KOKKOS_LAMBDA(const int j) { ff(j, 0) = ff(j, 1) = ff(j, 2) = 0; });
  }
  // the atoms' chunks: the kernels see the chunk as the whole list (d_ilist is its slice,
  // the per-atom buffers are indexed within it)
  const auto d_ilist_full = d_ilist;
  if (stream && n_mp > 0) {
    compute_stream_mp(inum_all, cchunk);
  } else
  for (int i0 = 0;; i0 += cchunk) {
    const int inum = stream ? (cchunk < inum_all - i0 ? cchunk : inum_all - i0) : inum_all;
    inum_step = inum;
    stream_first = i0 == 0;
    if (stream) d_ilist = Kokkos::subview(d_ilist_full, std::make_pair(i0, i0 + inum));
    path3_forward(inum);
    // message layers: h, halo, moments, readout -> the net's input columns D..
    if (n_mp > 0) mp_forward(inum);
    launch_fitting(inum);
    // message layers backwards (last first): pair forces, dE/dh to the owners, the
    // feature nets' adjoints added to dE/dq^ (and dE/dm^ of earlier layers)
    if (n_mp > 0) mp_backward(inum);
    path3_backward(inum);

    zbl_energy(inum);
    if (i0 + cchunk >= inum_all) break;
  }
  d_ilist = d_ilist_full;
  if (vatom_on && n_mp > 0) mp_virial(inum_all, cchunk);
  if (fbuf) {
    auto ff = d_ff;
    auto fo = f;
    Kokkos::parallel_for(
        Kokkos::RangePolicy<DeviceType>(0, nall), KOKKOS_LAMBDA(const int j) {
          fo(j, 0) += ff(j, 0);
          fo(j, 1) += ff(j, 1);
          fo(j, 2) += ff(j, 2);
        });
  }
  if (stream) want_cap_a = stream_wmax;
  if (memlog && ++memlog_step == memlog) mem_report(inum_all);
  atomKK->modified(execution_space, F_MASK);
  if (vatom_on) peratom_virial_end();
  if (vflag_fdotr) pair_virial_fdotr_compute(this);
  copymode = 0;
  // the neighbour list's views released: a reference held between steps would keep the old list
  // alive while LAMMPS allocates a grown one (twice its memory at that moment)
  d_ilist = decltype(d_ilist)();
  d_numneigh = decltype(d_numneigh)();
  d_neighbors = decltype(d_neighbors)();
}

/* ----------------------------------------------------------------------
   helpers
------------------------------------------------------------------------- */

// f_k = (T_k(y) + 1) / 2, y = 2 (r/rc - 1)^2 - 1; df = d f_k / d r
template <class DeviceType>
KOKKOS_INLINE_FUNCTION void PairMIRAPKokkos<DeviceType>::radial_basis(MIRAP_FLOAT r, MIRAP_FLOAT rc,
                                                                     int nk, MIRAP_FLOAT *fk,
                                                                     MIRAP_FLOAT *dfk) const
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

template <class DeviceType>
KOKKOS_INLINE_FUNCTION void PairMIRAPKokkos<DeviceType>::envelope(MIRAP_FLOAT r, MIRAP_FLOAT rc,
                                                                 MIRAP_FLOAT &chi,
                                                                 MIRAP_FLOAT &dchi) const
{
  if (r >= rc) { chi = 0; dchi = 0; return; }
  const MIRAP_FLOAT x = r / rc;
  const MIRAP_FLOAT a = MIRAP_FLOAT(PI) * x;
  chi = MIRAP_FLOAT(0.5) * Kokkos::cos(a) + MIRAP_FLOAT(0.5);
  dchi = -MIRAP_FLOAT(0.5 * PI) * Kokkos::sin(a) / rc;
}

// r / rc from the rounded 1 / rc with one Newton correction (FMA): the correctly rounded
// quotient in nearly all cases, without the systematic bias of r * (1 / rc) (1 / 6 in FP32
// is 3e-8 too large: every pair's r / rc would be biased the same way)
KOKKOS_FORCEINLINE_FUNCTION MIRAP_FLOAT mirap_quot(const MIRAP_FLOAT r, const MIRAP_FLOAT rc, const MIRAP_FLOAT irc)
{
  const MIRAP_FLOAT x0 = r * irc;
  return Kokkos::fma(Kokkos::fma(-x0, rc, r), irc, x0);
}

// sin(pi x), cos(pi x): one call with exact argument reduction on GPUs
KOKKOS_FORCEINLINE_FUNCTION void mirap_sincospi(const MIRAP_FLOAT x, MIRAP_FLOAT &s, MIRAP_FLOAT &c)
{
#if defined(__CUDA_ARCH__) && defined(MIRAP_DOUBLE)
  sincospi(x, &s, &c);
#elif defined(__CUDA_ARCH__)
  sincospif(x, &s, &c);
#else
  s = Kokkos::sin(MIRAP_FLOAT(PI) * x);
  c = Kokkos::cos(MIRAP_FLOAT(PI) * x);
#endif
}

template <class DeviceType>
KOKKOS_INLINE_FUNCTION void PairMIRAPKokkos<DeviceType>::envelope_i(MIRAP_FLOAT r, MIRAP_FLOAT rc,
                                                                   MIRAP_FLOAT irc, MIRAP_FLOAT &chi,
                                                                   MIRAP_FLOAT &dchi) const
{
  if (r >= rc) { chi = 0; dchi = 0; return; }
  const MIRAP_FLOAT x = mirap_quot(r, rc, irc);
  MIRAP_FLOAT s, cs;
  mirap_sincospi(x, s, cs);
  chi = MIRAP_FLOAT(0.5) * cs + MIRAP_FLOAT(0.5);
  dchi = -MIRAP_FLOAT(0.5 * PI) * s * irc;
}

// Schmidt-normalised real harmonics of the unit vector u, degrees 0..L, as
// mirap.harmonics (r2 = 1). dY (optional) holds the gradients of the
// polynomials in u; only their tangential part is used (the caller projects).
template <class DeviceType>
KOKKOS_INLINE_FUNCTION void PairMIRAPKokkos<DeviceType>::harmonics(MIRAP_FLOAT ux, MIRAP_FLOAT uy,
                                                                  MIRAP_FLOAT uz, MIRAP_FLOAT *Y,
                                                                  MIRAP_FLOAT *dY) const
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
      // norm = sqrt((m == 0 ? 1 : 2) (l-m)! / (l+m)!)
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

/* ----------------------------------------------------------------------
   compact radial / angular lists (neighbour indices), pair cutoffs
------------------------------------------------------------------------- */

template <class DeviceType>
KOKKOS_INLINE_FUNCTION void PairMIRAPKokkos<DeviceType>::operator()(TagMIRAPBuildLists,
                                                                   const int &ii) const
{
  const int i = d_ilist(ii);
  const int ti = d_type_map(type(i));
  const KK_REAL xi = x(i, 0), yi = x(i, 1), zi = x(i, 2);
  const int jnum = d_numneigh(i);
  int nr = 0, na = 0;
  for (int jj = 0; jj < jnum; jj++) {
    const int j = d_neighbors(i, jj) & NEIGHMASK;
    const int tj = d_type_map(type(j));
    if (tj < 0 || ti < 0) continue;
    const KK_REAL dx = x(j, 0) - xi, dy = x(j, 1) - yi, dz = x(j, 2) - zi;
    const KK_REAL rsq = dx * dx + dy * dy + dz * dz;
    const KK_REAL rcr = d_rc_r_pair(ti * T + tj), rca = d_rc_a_pair(ti * T + tj);
    if (rsq < rcr * rcr) {
      if (nr < cap_r) d_nbr_r(ii, nr) = j;
      nr++;
    }
    if (rsq < rca * rca) {
      if (na < cap_a) d_nbr_a(ii, na) = j;
      na++;
    }
  }
  d_nr(ii) = nr;
  d_na(ii) = na;
}

/* ----------------------------------------------------------------------
   descriptor: raw sums per atom -> d_raw(ii, :) = [X | d0 | dA | G]: the
   angular moments and the normalisers at fixed offsets, the radial type sums
   of the T elements behind them (S_raw = S_ang + 2 + T K_R; any number of
   elements)
------------------------------------------------------------------------- */

template <class DeviceType>
KOKKOS_INLINE_FUNCTION void PairMIRAPKokkos<DeviceType>::operator()(TagMIRAPDescriptor,
                                                                   const int &ii) const
{
  const int i = d_ilist(ii);
  const int ti = d_type_map(type(i));
  const KK_REAL xi = x(i, 0), yi = x(i, 1), zi = x(i, 2);
  MIRAP_FLOAT X[MAX_SANG], fk[MAX_K], dfk[MAX_K], amp[MAX_WA], Y[MAX_Y];
  const int gs = S_ang + 2;
  for (int k = 0; k < T * KR; k++) d_raw(ii, gs + k) = 0;
  for (int k = 0; k < S_ang; k++) X[k] = 0;
  MIRAP_FLOAT d0 = 0, da = 0;

  const int nr = d_nr(ii);
  for (int jj = 0; jj < nr; jj++) {
    const int j = d_nbr_r(ii, jj);
    const int tj = d_type_map(type(j));
    const MIRAP_FLOAT dx = x(j, 0) - xi, dy = x(j, 1) - yi, dz = x(j, 2) - zi;
    const MIRAP_FLOAT r = Kokkos::sqrt(dx * dx + dy * dy + dz * dz);
    const MIRAP_FLOAT rc = d_rc_r_pair(ti * T + tj);
    MIRAP_FLOAT chi, dchi, dq;
    const MIRAP_FLOAT re = takeover(r, ti * T + tj, dq);
    envelope(re, rc, chi, dchi);
    radial_basis(re, rc, KR, fk, dfk);
    for (int k = 0; k < KR; k++) d_raw(ii, gs + tj * KR + k) += chi * fk[k];
    d0 += chi * chi;
  }

  const int na = d_na(ii);
  for (int jj = 0; jj < na; jj++) {
    const int j = d_nbr_a(ii, jj);
    const int tj = d_type_map(type(j));
    const MIRAP_FLOAT dx = x(j, 0) - xi, dy = x(j, 1) - yi, dz = x(j, 2) - zi;
    const MIRAP_FLOAT r = Kokkos::sqrt(dx * dx + dy * dy + dz * dz);
    const MIRAP_FLOAT rc = d_rc_a_pair(ti * T + tj);
    MIRAP_FLOAT chi, dchi, dq;
    const MIRAP_FLOAT re = takeover(r, ti * T + tj, dq);
    envelope(re, rc, chi, dchi);
    radial_basis(re, rc, KR, fk, dfk);
    const int base = (ti * T + tj) * KR * WA;
    for (int c = 0; c < WA; c++) {
      MIRAP_FLOAT s = 0;
      for (int k = 0; k < KR; k++) s += fk[k] * d_coef_ang(base + k * WA + c);
      amp[c] = chi * s;
    }
    const MIRAP_FLOAT ir = MIRAP_FLOAT(1) / r;
    harmonics(dx * ir, dy * ir, dz * ir, Y, nullptr);
    for (int l = 1; l <= L; l++) {
      const int wl = W[l], xo = ang_off[l];
      for (int mm = 0; mm < 2 * l + 1; mm++) {
        const MIRAP_FLOAT y = Y[l * l + mm];
        for (int c = 0; c < wl; c++) X[xo + mm * wl + c] += y * amp[c];
      }
    }
    da += chi * chi;
  }

  d_raw(ii, S_ang) = d0;
  for (int k = 0; k < S_ang; k++) d_raw(ii, k) = X[k];
  d_raw(ii, S_ang + 1) = da;
}

/* ----------------------------------------------------------------------
   atom state from the raw sums: A0 (normalised scalars), X (normalised
   angular moments), s0, sA, Z (mixed moments + probes), I (coupled
   equivariant components)
------------------------------------------------------------------------- */

template <class DeviceType>
KOKKOS_INLINE_FUNCTION void PairMIRAPKokkos<DeviceType>::atom_state(const int ii, const int ti,
                                                                   MIRAP_FLOAT *A0, MIRAP_FLOAT *X,
                                                                   MIRAP_FLOAT &s0, MIRAP_FLOAT &sa,
                                                                   MIRAP_FLOAT *Z,
                                                                   MIRAP_FLOAT *I) const
{
  const int W0 = W[0];
  for (int c = 0; c < W0; c++) A0[c] = 0;
  for (int b = 0; b < T; b++) {
    const int base = (ti * T + b) * KR * W0;
    for (int k = 0; k < KR; k++) {
      const MIRAP_FLOAT g = d_raw(ii, S_ang + 2 + b * KR + k);
      if (g == MIRAP_FLOAT(0)) continue;
      for (int c = 0; c < W0; c++) A0[c] += g * d_coef_rad(base + k * W0 + c);
    }
  }
  for (int k = 0; k < S_ang; k++) X[k] = d_raw(ii, k);
  s0 = Kokkos::sqrt(d_raw(ii, S_ang) + MIRAP_FLOAT(0.25));
  sa = Kokkos::sqrt(d_raw(ii, S_ang + 1) + MIRAP_FLOAT(0.25));
  {
    const MIRAP_FLOAT i0 = MIRAP_FLOAT(1) / s0, ia = MIRAP_FLOAT(1) / sa;
    for (int c = 0; c < W0; c++) A0[c] *= i0;
    for (int k = 0; k < S_ang; k++) X[k] *= ia;
  }
  // mixed moments X~ = X + X M, then probes P = X~ V
  for (int l = 1; l <= L; l++) {
    const int wl = W[l], xo = ang_off[l], zo = zx_off[l], mo = mix_off[l];
    for (int mm = 0; mm < 2 * l + 1; mm++)
      for (int c2 = 0; c2 < wl; c2++) {
        MIRAP_FLOAT s = X[xo + mm * wl + c2];
        for (int c = 0; c < wl; c++) s += X[xo + mm * wl + c] * d_mix(mo + c * wl + c2);
        Z[zo + mm * wl + c2] = s;
      }
    if (!probe_identity[l]) {
      const int kl = K[l], po = zp_off[l], vo = probe_off[l];
      for (int mm = 0; mm < 2 * l + 1; mm++)
        for (int k = 0; k < kl; k++) {
          MIRAP_FLOAT s = 0;
          for (int c = 0; c < wl; c++) s += Z[zo + mm * wl + c] * d_probe(vo + c * kl + k);
          Z[po + mm * kl + k] = s;
        }
    }
  }
  for (int k = 0; k < n_inter; k++) I[k] = 0;
  for (int t = 0; t < n_inter_terms; t++)
    I[d_inter_k(t)] += d_inter_c(t) * Z[d_inter_u(t)] * Z[d_inter_v(t)];
}

template <class DeviceType>
KOKKOS_INLINE_FUNCTION void PairMIRAPKokkos<DeviceType>::operator()(TagMIRAPAtomForward,
                                                                   const int &ii) const
{
  const int ti = d_type_map(type(d_ilist(ii)));
  MIRAP_FLOAT A0[MAX_W0], X[MAX_SANG], Z[MAX_Z], I[MAX_INTER], out[MAX_D];
  MIRAP_FLOAT s0, sa;
  atom_state(ii, ti, A0, X, s0, sa, Z, I);
  for (int f0 = 0; f0 < D; f0++) out[f0] = 0;
  for (int c = 0; c < n_scalar; c++) out[c] = A0[c];
  for (int t = 0; t < n_quad; t++)
    out[d_quad_f(t)] += d_quad_c(t) * Z[d_quad_u(t)] * Z[d_quad_v(t)];
  for (int t = 0; t < n_cub; t++)
    out[d_cub_f(t)] += d_cub_c(t) * Z[d_cub_u(t)] * Z[d_cub_v(t)] * Z[d_cub_w(t)];
  for (int t = 0; t < n_sq; t++) {
    const MIRAP_FLOAT v = I[d_sq_k(t)];
    out[d_sq_f(t)] += v * v;
  }
  if (f_s0 >= 0) { out[f_s0] = s0; out[f_sa] = sa; }
  for (int f0 = 0; f0 < D; f0++) d_q(ii, f0) = (out[f0] - d_q_mean(f0)) * d_q_inv_std(f0);
}

/* ----------------------------------------------------------------------
   fitting net: E_i and dE/dq
------------------------------------------------------------------------- */

template <class DeviceType>
KOKKOS_INLINE_FUNCTION void PairMIRAPKokkos<DeviceType>::operator()(TagMIRAPFitting,
                                                                   const int &ii) const
{
  const int ti = d_type_map(type(d_ilist(ii)));
  MIRAP_FLOAT q[MAX_D], a[4][MAX_H], zp[4][MAX_H], g[MAX_H], gin[MAX_D];
  for (int f0 = 0; f0 < D; f0++) q[f0] = d_q(ii, f0);
  // forward: z_n = a_{n-1} W_n + b_n, a_n = act(z_n)
  for (int n = 0; n < n_layers; n++) {
    const int in = n ? H[n - 1] : D, out = H[n];
    const auto &Wv = n == 0 ? d_fit_w0 : n == 1 ? d_fit_w1 : n == 2 ? d_fit_w2 : d_fit_w3;
    const auto &Bv = n == 0 ? d_fit_b0 : n == 1 ? d_fit_b1 : n == 2 ? d_fit_b2 : d_fit_b3;
    const int bo = n == 0 ? ti * out : 0;           // the first bias is per element
    const MIRAP_FLOAT *src = n ? a[n - 1] : q;
    for (int o = 0; o < out; o++) zp[n][o] = Bv(bo + o);
    for (int k = 0; k < in; k++) {
      const MIRAP_FLOAT s = src[k];
      for (int o = 0; o < out; o++) zp[n][o] += s * Wv(k * out + o);
    }
    for (int o = 0; o < out; o++) {
      const MIRAP_FLOAT z = zp[n][o];
      a[n][o] = z / (MIRAP_FLOAT(1) + Kokkos::exp(-z));
    }
  }
  const int HL = H[n_layers - 1];
  MIRAP_FLOAT e = d_e_ref(ti);
  for (int o = 0; o < HL; o++) e += a[n_layers - 1][o] * d_w_out(ti * HL + o);
  d_ei(ii) = e;
  // backward: g = dE/da_n -> dE/dz_n -> dE/da_{n-1}
  for (int o = 0; o < HL; o++) g[o] = d_w_out(ti * HL + o);
  for (int n = n_layers - 1; n >= 0; n--) {
    const int in = n ? H[n - 1] : D, out = H[n];
    const auto &Wv = n == 0 ? d_fit_w0 : n == 1 ? d_fit_w1 : n == 2 ? d_fit_w2 : d_fit_w3;
    for (int o = 0; o < out; o++) {
      const MIRAP_FLOAT z = zp[n][o];
      const MIRAP_FLOAT sg = MIRAP_FLOAT(1) / (MIRAP_FLOAT(1) + Kokkos::exp(-z));
      g[o] *= sg * (MIRAP_FLOAT(1) + z * (MIRAP_FLOAT(1) - sg));
    }
    for (int k = 0; k < in; k++) {
      MIRAP_FLOAT s = 0;
      for (int o = 0; o < out; o++) s += Wv(k * out + o) * g[o];
      gin[k] = s;
    }
    if (n == 0) {
      for (int f0 = 0; f0 < D; f0++) d_qbar(ii, f0) = gin[f0];
    } else {
      for (int k = 0; k < in; k++) g[k] = gin[k];
    }
  }
}

// the linear term's energy: E_i += v_t . x_i (x_i: the net's input, d_q); its gradient
// dE/dx_i += v_t is added where the readouts read d_qbar (MIRAP_QBAR)
template <class DeviceType>
KOKKOS_INLINE_FUNCTION void PairMIRAPKokkos<DeviceType>::operator()(TagMIRAPLinear,
                                                                   const int &ii) const
{
  const int o = d_type_map(type(d_ilist(ii))) * Dfit;
  MIRAP_FLOAT e = 0;
  for (int f = 0; f < Dfit; f++) e += d_linear(o + f) * d_q(ii, f);
  d_ei(ii) += e;
}

/* ----------------------------------------------------------------------
   the readout backwards: dE/dq -> adjoints of the raw sums
------------------------------------------------------------------------- */

template <class DeviceType>
KOKKOS_INLINE_FUNCTION void PairMIRAPKokkos<DeviceType>::operator()(TagMIRAPAtomBackward,
                                                                   const int &ii) const
{
  const int ti = d_type_map(type(d_ilist(ii)));
  MIRAP_FLOAT A0[MAX_W0], X[MAX_SANG], Z[MAX_Z], I[MAX_INTER];
  MIRAP_FLOAT ob[MAX_D], Zb[MAX_Z], Ib[MAX_INTER], Xb[MAX_SANG];
  MIRAP_FLOAT s0, sa;
  atom_state(ii, ti, A0, X, s0, sa, Z, I);
  for (int f0 = 0; f0 < D; f0++) ob[f0] = MIRAP_QBAR(f0) * d_q_inv_std(f0);
  for (int k = 0; k < Z_size; k++) Zb[k] = 0;
  for (int k = 0; k < n_inter; k++) Ib[k] = 0;
  for (int t = 0; t < n_quad; t++) {
    const MIRAP_FLOAT w = d_quad_c(t) * ob[d_quad_f(t)];
    const int u = d_quad_u(t), v = d_quad_v(t);
    const MIRAP_FLOAT zu = Z[u], zv = Z[v];
    Zb[u] += w * zv;
    Zb[v] += w * zu;
  }
  for (int t = 0; t < n_cub; t++) {
    const MIRAP_FLOAT w = d_cub_c(t) * ob[d_cub_f(t)];
    const int u = d_cub_u(t), v = d_cub_v(t), s = d_cub_w(t);
    const MIRAP_FLOAT zu = Z[u], zv = Z[v], zs = Z[s];
    Zb[u] += w * zv * zs;
    Zb[v] += w * zu * zs;
    Zb[s] += w * zu * zv;
  }
  for (int t = 0; t < n_sq; t++) {
    const int k = d_sq_k(t);
    Ib[k] += MIRAP_FLOAT(2) * ob[d_sq_f(t)] * I[k];
  }
  for (int t = 0; t < n_inter_terms; t++) {
    const MIRAP_FLOAT w = d_inter_c(t) * Ib[d_inter_k(t)];
    const int u = d_inter_u(t), v = d_inter_v(t);
    const MIRAP_FLOAT zu = Z[u], zv = Z[v];
    Zb[u] += w * zv;
    Zb[v] += w * zu;
  }
  // probes and mix backwards -> adjoint of the normalised moments X
  for (int l = 1; l <= L; l++) {
    const int wl = W[l], xo = ang_off[l], zo = zx_off[l], mo = mix_off[l];
    if (!probe_identity[l]) {
      const int kl = K[l], po = zp_off[l], vo = probe_off[l];
      for (int mm = 0; mm < 2 * l + 1; mm++)
        for (int c = 0; c < wl; c++) {
          MIRAP_FLOAT s = 0;
          for (int k = 0; k < kl; k++) s += Zb[po + mm * kl + k] * d_probe(vo + c * kl + k);
          Zb[zo + mm * wl + c] += s;
        }
    }
    for (int mm = 0; mm < 2 * l + 1; mm++)
      for (int c = 0; c < wl; c++) {
        MIRAP_FLOAT s = Zb[zo + mm * wl + c];
        for (int c2 = 0; c2 < wl; c2++) s += d_mix(mo + c * wl + c2) * Zb[zo + mm * wl + c2];
        Xb[xo + mm * wl + c] = s;
      }
  }
  // normalisation backwards
  const int W0 = W[0];
  MIRAP_FLOAT A0b[MAX_W0];
  for (int c = 0; c < W0; c++) A0b[c] = ob[c];
  MIRAP_FLOAT d0b, dab;
  {
    MIRAP_FLOAT s0b = f_s0 >= 0 ? ob[f_s0] : MIRAP_FLOAT(0);
    MIRAP_FLOAT sab = f_sa >= 0 ? ob[f_sa] : MIRAP_FLOAT(0);
    MIRAP_FLOAT t0 = 0, ta = 0;
    for (int c = 0; c < W0; c++) t0 += A0b[c] * A0[c];
    for (int k = 0; k < S_ang; k++) ta += Xb[k] * X[k];
    s0b -= t0 / s0;
    sab -= ta / sa;
    const MIRAP_FLOAT i0 = MIRAP_FLOAT(1) / s0, ia = MIRAP_FLOAT(1) / sa;
    for (int c = 0; c < W0; c++) A0b[c] *= i0;
    for (int k = 0; k < S_ang; k++) Xb[k] *= ia;
    d0b = s0b * MIRAP_FLOAT(0.5) * i0;
    dab = sab * MIRAP_FLOAT(0.5) * ia;
  }
  // the adjoints in the raw layout [X | d0 | dA | G]; the radial type sums
  // Gb[b][k] = sum_c A0b[c] C[ti][b][k][c]
  int o = 0;
  for (int k = 0; k < S_ang; k++) d_abar(ii, o++) = Xb[k];
  d_abar(ii, o++) = d0b;
  d_abar(ii, o++) = dab;
  for (int b = 0; b < T; b++) {
    const int base = (ti * T + b) * KR * W0;
    for (int k = 0; k < KR; k++) {
      MIRAP_FLOAT s = 0;
      for (int c = 0; c < W0; c++) s += A0b[c] * d_coef_rad(base + k * W0 + c);
      d_abar(ii, o++) = s;
    }
  }
}

/* ----------------------------------------------------------------------
   forces: g_ij = dE_i/dr_ij, F_i += g_ij, F_j -= g_ij
------------------------------------------------------------------------- */

template <class DeviceType>
KOKKOS_INLINE_FUNCTION void PairMIRAPKokkos<DeviceType>::operator()(TagMIRAPForce,
                                                                   const int &ii) const
{
  const int i = d_ilist(ii);
  const int ti = d_type_map(type(i));
  const KK_REAL xi = x(i, 0), yi = x(i, 1), zi = x(i, 2);
  MIRAP_FLOAT fk[MAX_K], dfk[MAX_K];
  MIRAP_FLOAT fix = 0, fiy = 0, fiz = 0;
  const MIRAP_FLOAT d0b = d_abar(ii, S_ang), dab = d_abar(ii, S_ang + 1);
  const int gs = S_ang + 2;

  const int nr = d_nr(ii);
  for (int jj = 0; jj < nr; jj++) {
    const int j = d_nbr_r(ii, jj);
    const int tj = d_type_map(type(j));
    const MIRAP_FLOAT dx = x(j, 0) - xi, dy = x(j, 1) - yi, dz = x(j, 2) - zi;
    const MIRAP_FLOAT r = Kokkos::sqrt(dx * dx + dy * dy + dz * dz);
    const MIRAP_FLOAT rc = d_rc_r_pair(ti * T + tj);
    MIRAP_FLOAT chi, dchi, dq;
    const MIRAP_FLOAT re = takeover(r, ti * T + tj, dq);
    envelope(re, rc, chi, dchi);
    radial_basis(re, rc, KR, fk, dfk);
    MIRAP_FLOAT de = MIRAP_FLOAT(2) * d0b * chi * dchi;
    for (int k = 0; k < KR; k++) de += d_abar(ii, gs + tj * KR + k) * (dchi * fk[k] + chi * dfk[k]);
    const MIRAP_FLOAT s = de * dq / r;
    const MIRAP_FLOAT gx = s * dx, gy = s * dy, gz = s * dz;
    fix += gx; fiy += gy; fiz += gz;
    fadd(j, 0, -gx);
    fadd(j, 1, -gy);
    fadd(j, 2, -gz);
    vpair(j, dx, dy, dz, gx, gy, gz);
  }

  MIRAP_FLOAT amp[MAX_WA], damp[MAX_WA], Y[MAX_Y], dY[3 * MAX_Y];
  const int na = d_na(ii);
  for (int jj = 0; jj < na; jj++) {
    const int j = d_nbr_a(ii, jj);
    const int tj = d_type_map(type(j));
    const MIRAP_FLOAT dx = x(j, 0) - xi, dy = x(j, 1) - yi, dz = x(j, 2) - zi;
    const MIRAP_FLOAT r = Kokkos::sqrt(dx * dx + dy * dy + dz * dz);
    const MIRAP_FLOAT ir = MIRAP_FLOAT(1) / r;
    const MIRAP_FLOAT ux = dx * ir, uy = dy * ir, uz = dz * ir;
    const MIRAP_FLOAT rc = d_rc_a_pair(ti * T + tj);
    MIRAP_FLOAT chi, dchi, dq;
    const MIRAP_FLOAT re = takeover(r, ti * T + tj, dq);
    envelope(re, rc, chi, dchi);
    radial_basis(re, rc, KR, fk, dfk);
    const int base = (ti * T + tj) * KR * WA;
    for (int c = 0; c < WA; c++) {
      MIRAP_FLOAT s = 0, ds = 0;
      for (int k = 0; k < KR; k++) {
        const MIRAP_FLOAT cc = d_coef_ang(base + k * WA + c);
        s += fk[k] * cc;
        ds += dfk[k] * cc;
      }
      amp[c] = chi * s;
      damp[c] = dchi * s + chi * ds;
    }
    harmonics(ux, uy, uz, Y, dY);
    MIRAP_FLOAT gux = 0, guy = 0, guz = 0;         // sum_lm B_lm grad_u Y_lm
    MIRAP_FLOAT grad = 0;                           // radial part
    for (int l = 1; l <= L; l++) {
      const int wl = W[l], xo = ang_off[l];
      for (int mm = 0; mm < 2 * l + 1; mm++) {
        MIRAP_FLOAT B = 0, Sd = 0;
        for (int c = 0; c < wl; c++) {
          const MIRAP_FLOAT xb = d_abar(ii, xo + mm * wl + c);
          B += xb * amp[c];
          Sd += xb * damp[c];
        }
        const int iy = l * l + mm;
        gux += B * dY[3 * iy];
        guy += B * dY[3 * iy + 1];
        guz += B * dY[3 * iy + 2];
        grad += Sd * Y[iy];
      }
    }
    // tangential projection of grad_u, divided by r; then the radial part
    const MIRAP_FLOAT ud = gux * ux + guy * uy + guz * uz;
    grad = (grad + dab * MIRAP_FLOAT(2) * chi * dchi) * dq;
    const MIRAP_FLOAT gx = (gux - ud * ux) * ir + grad * ux;
    const MIRAP_FLOAT gy = (guy - ud * uy) * ir + grad * uy;
    const MIRAP_FLOAT gz = (guz - ud * uz) * ir + grad * uz;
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

// one hidden layer with H neurons (compile time: the activations stay in
// registers), thread per atom; weight reads are shared by the threads of a
// warp
template <class DeviceType>
template <int HN>
KOKKOS_INLINE_FUNCTION void PairMIRAPKokkos<DeviceType>::operator()(TagMIRAPFit1<HN>,
                                                                   const int &ii) const
{
  fit1_atom<HN>(ii, d_type_map(type(d_ilist(ii))));
}

template <class DeviceType>
template <int HN>
KOKKOS_INLINE_FUNCTION void PairMIRAPKokkos<DeviceType>::fit1_atom(const int ii, const int ti) const
{
  const int bo = ti * HN;
  MIRAP_FLOAT z[HN];
#pragma unroll
  for (int o = 0; o < HN; o++) z[o] = d_fit_b0(bo + o);
  const MIRAP_FLOAT *W1 = d_fit_w0.data();
  auto row_fwd = [&](const MIRAP_FLOAT qf, const int row) {
#if !defined(MIRAP_DOUBLE)
    if (HN % 4 == 0) {      // rows are 16-byte aligned: 4 weights per load
      const mirap_f4 *w4 = reinterpret_cast<const mirap_f4 *>(W1 + row);
#pragma unroll
      for (int o = 0; o < HN / 4; o++) {
        const mirap_f4 w = w4[o];
        z[4 * o] += qf * w.x;
        z[4 * o + 1] += qf * w.y;
        z[4 * o + 2] += qf * w.z;
        z[4 * o + 3] += qf * w.w;
      }
      return;
    }
#endif
#pragma unroll
    for (int o = 0; o < HN; o++) z[o] += qf * W1[row + o];
  };
  // the features in blocks of QB loads in flight (the loop is bound by the
  // latency of these loads otherwise)
  constexpr int QB = 8;
  int f0 = 0;
  for (; f0 + QB <= D; f0 += QB) {
    MIRAP_FLOAT qf[QB];
#pragma unroll
    for (int j = 0; j < QB; j++) qf[j] = d_q(ii, f0 + j);
#pragma unroll
    for (int j = 0; j < QB; j++) row_fwd(qf[j], (f0 + j) * HN);
  }
  for (; f0 < D; f0++) row_fwd(d_q(ii, f0), f0 * HN);
  MIRAP_FLOAT e = d_e_ref(ti);
#pragma unroll
  for (int o = 0; o < HN; o++) {
    const MIRAP_FLOAT zz = z[o];
    const MIRAP_FLOAT sg = MIRAP_FLOAT(1) / (MIRAP_FLOAT(1) + Kokkos::exp(-zz));
    const MIRAP_FLOAT a = zz * sg;
    const MIRAP_FLOAT da = sg * (MIRAP_FLOAT(1) + zz * (MIRAP_FLOAT(1) - sg));
    const MIRAP_FLOAT w = d_w_out(ti * HN + o);
    e += a * w;
    z[o] = w * da;
  }
  d_ei(ii) = e;
#pragma unroll 4
  for (int f1 = 0; f1 < D; f1++) {
    const int f0 = f1;
    const int row = f0 * HN;
    MIRAP_FLOAT g = 0;
#if !defined(MIRAP_DOUBLE)
    if (HN % 4 == 0) {
      const mirap_f4 *w4 = reinterpret_cast<const mirap_f4 *>(W1 + row);
#pragma unroll
      for (int o = 0; o < HN / 4; o++) {
        const mirap_f4 w = w4[o];
        g += w.x * z[4 * o] + w.y * z[4 * o + 1] + w.z * z[4 * o + 2] + w.w * z[4 * o + 3];
      }
      d_qbar(ii, f0) = g;
      continue;
    }
#endif
#pragma unroll
    for (int o = 0; o < HN; o++) g += W1[row + o] * z[o];
    d_qbar(ii, f0) = g;
  }
}

// TagMIRAPAngPairs on the execution space instance ex
template <class DeviceType>
template <int TIER, bool TK, class EXEC>
void PairMIRAPKokkos<DeviceType>::launch_angp(const EXEC &ex, size_t scr)
{
  if constexpr (!on_host) {    // register cap: three 256-thread teams per SM
    Kokkos::TeamPolicy<DeviceType, TagMIRAPAngPairs<TIER, TK>, Kokkos::LaunchBounds<256, 3>> pol(ex, angp_teams, angp_P, 1);
    pol.set_scratch_size(0, Kokkos::PerTeam(scr));
    Kokkos::parallel_for(pol, *this);
  } else {
    Kokkos::TeamPolicy<DeviceType, TagMIRAPAngPairs<TIER, TK>> pol(ex, angp_teams, angp_P, 1);
    pol.set_scratch_size(0, Kokkos::PerTeam(scr));
    Kokkos::parallel_for(pol, *this);
  }
}

template <class DeviceType>
template <int HN>
void PairMIRAPKokkos<DeviceType>::launch_fit1(int inum)
{
  Kokkos::parallel_for(Kokkos::RangePolicy<DeviceType, TagMIRAPFit1<HN>>(0, inum), *this);
}

/* ======================================================================
   the architecture-independent readout (mirap_dr2_kk.h): the layer-1 readout
   of any model within its envelope, for models without a matching generated
   readout. MIRAP_KK_DR2=0: the generic per-atom kernels instead; 2: also
   where the generated readout matches (tests, timings)
====================================================================== */

template <class DeviceType> void PairMIRAPKokkos<DeviceType>::setup_dr2()
{
  using namespace MIRAPKK_dr2;
  delete dr2;
  dr2 = nullptr;
  dr2_on = 0;
  const char *e = std::getenv("MIRAP_KK_DR2");
  const int mode = e && e[0] ? std::atoi(e) : 1;
  if (mode == 0 || (gen && mode < 2 && dr2_below <= 0)) return;
  auto *r = new Readout<DeviceType>();
  constexpr int A = Readout<DeviceType>::A;
  std::string why;
  const char *zg = std::getenv("MIRAP_KK_DR2_ZBG");          // 1: the Z adjoints in global scratch (tests)
  const bool ok = fit<DeviceType>(model, T, KR, false, zg && zg[0] == '1', r->S, why);
  if (!ok) {
    delete r;
    if (comm->me == 0)
      utils::logmesg(lmp, "mirap/kk: architecture-independent readout not usable ({}): generic kernels\n", why);
    return;
  }
  // the staged coefficients and the (scale, shift) of every feature
  const std::vector<double> c = coef_layout(r->S, model);
  Kokkos::View<MIRAP_FLOAT *, DeviceType> dc("mirap:dr2_coef", c.empty() ? 1 : c.size());
  Kokkos::View<MIRAP_FLOAT *, DeviceType> ds("mirap:dr2_ss", 2 * D);
  auto hc = Kokkos::create_mirror_view(dc);
  auto hs = Kokkos::create_mirror_view(ds);
  for (size_t k = 0; k < c.size(); k++) hc(k) = (MIRAP_FLOAT) c[k];
  for (int f0 = 0; f0 < D; f0++) {
    hs(2 * f0) = (MIRAP_FLOAT) model.q_inv_std[f0];
    hs(2 * f0 + 1) = (MIRAP_FLOAT) (-model.q_mean[f0] * model.q_inv_std[f0]);
  }
  Kokkos::deep_copy(dc, hc);
  Kokkos::deep_copy(ds, hs);
  r->coef = dc;
  r->ss = ds;
  dr2 = r;
  dr2_on = mode >= 2 ? mode : 1;
  if (comm->me == 0)
    utils::logmesg(lmp, "mirap/kk: architecture-independent readout: in use{} ({} blocks, {} backward phases, "
                   "{} kB team scratch{})\n",
                   gen && mode < 2 ? fmt::format(" below {} atoms per GPU", dr2_below) : std::string(),
                   r->S.nblk, r->S.nphase,
                   sizeof(MIRAP_FLOAT) * scratch_elems(r->S, true, A) / 1024,
                   std::string(r->S.zb_global ? ", the Z adjoints in global scratch" : "") +
                   (r->S.cs_global ? ", the coefficients in global memory" : ""));
}

template <class DeviceType> void PairMIRAPKokkos<DeviceType>::launch_dr2(int inum, bool bwd)
{
  using namespace MIRAPKK_dr2;
  if (inum <= 0) return;
  Readout<DeviceType> &r = *dr2;
  r.raw = d_raw;
  r.q = d_q;
  r.qbar = d_qbar;
  r.abar = d_abar;
  r.coef_rad = d_coef_rad;
  r.ilist = d_ilist;
  r.type = type;
  r.type_map = d_type_map;
  r.lin = lin_bwd ? d_linear : t_float_1d_ra();
  r.lin_ld = Dfit;
  r.lin_off = 0;
  r.n = inum;
  launch(r, bwd);
  if (dr2_on == 3) {
    // (tests) the generic kernel's result next to dr2's: the largest difference per column, the worst
    // columns printed; the generic result is kept
    t_float_2d_left out = bwd ? d_abar : d_q;
    t_float_2d_left keep("mirap:dr2_check", out.extent(0), out.extent(1));
    Kokkos::deep_copy(keep, out);
    if (bwd) Kokkos::parallel_for(Kokkos::RangePolicy<DeviceType, TagMIRAPAtomBackward>(0, inum), *this);
    else Kokkos::parallel_for(Kokkos::RangePolicy<DeviceType, TagMIRAPAtomForward>(0, inum), *this);
    const int ncol = bwd ? S_raw : D;
    auto h_new = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), keep);
    auto h_ref = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), out);
    double worst = 0;
    int nbad = 0;
    for (int c = 0; c < ncol; c++) {
      double dmax = 0, scale = 1e-12;
      int at = 0;
      for (int i = 0; i < inum; i++) {
        const double d = std::fabs((double) h_new(i, c) - (double) h_ref(i, c));
        scale = std::max(scale, std::fabs((double) h_ref(i, c)));
        if (d > dmax) { dmax = d; at = i; }
      }
      worst = std::max(worst, dmax / scale);
      if (dmax > 1e-4 * scale && nbad++ < 8)
        utils::logmesg(lmp, "mirap/kk dr2 check {}: column {} atom {}: dr2 {} generic {} (scale {})\n",
                       bwd ? "backward" : "forward", c, at, (double) h_new(at, c), (double) h_ref(at, c), scale);
    }
    utils::logmesg(lmp, "mirap/kk dr2 check {}: {} columns, {} differ, largest relative difference {:.2e}\n",
                   bwd ? "backward" : "forward", ncol, nbad, worst);
  }
}

// the generated readout of slot gen (pair_mirap_kokkos_gen<N>.cpp)
template <class DeviceType> void PairMIRAPKokkos<DeviceType>::gen_readout_slot(int inum, bool bwd)
{
  if constexpr (!gen_built) {
    (void) inum; (void) bwd;
  } else {
    switch (gen) {
#ifdef MIRAP_GEN1
      case 1:
        if (bwd) gen_readout(std::integral_constant<int, 1>{}, std::true_type{}, inum);
        else gen_readout(std::integral_constant<int, 1>{}, std::false_type{}, inum);
        return;
#endif
#ifdef MIRAP_GEN2
      case 2:
        if (bwd) gen_readout(std::integral_constant<int, 2>{}, std::true_type{}, inum);
        else gen_readout(std::integral_constant<int, 2>{}, std::false_type{}, inum);
        return;
#endif
#ifdef MIRAP_GEN3
      case 3:
        if (bwd) gen_readout(std::integral_constant<int, 3>{}, std::true_type{}, inum);
        else gen_readout(std::integral_constant<int, 3>{}, std::false_type{}, inum);
        return;
#endif
#ifdef MIRAP_GEN4
      case 4:
        if (bwd) gen_readout(std::integral_constant<int, 4>{}, std::true_type{}, inum);
        else gen_readout(std::integral_constant<int, 4>{}, std::false_type{}, inum);
        return;
#endif
#ifdef MIRAP_GEN5
      case 5:
        if (bwd) gen_readout(std::integral_constant<int, 5>{}, std::true_type{}, inum);
        else gen_readout(std::integral_constant<int, 5>{}, std::false_type{}, inum);
        return;
#endif
      default: return;
    }
  }
}

// the angular force of one pair (fi: the centre atom's force, in scratch)
template <class DeviceType>
template <int TIER, bool TK>
KOKKOS_INLINE_FUNCTION void PairMIRAPKokkos<DeviceType>::ang_pair(
    const int ii, const int i, const int ti, const int jj, const KK_REAL xi, const KK_REAL yi,
    const KK_REAL zi, const MIRAP_FLOAT dab, const MIRAP_FLOAT *xb, const MIRAP_FLOAT *cang,
    MIRAP_FLOAT *fi) const
{
  // G: the dimensions of the generated readout of slot TIER at compile time (exact loop bounds,
  // guards folded away); otherwise the fast-path bounds with runtime guards
  using GD = MIRAPKK_gen::Dims<TIER>;
  constexpr bool G = TIER > 0;
  constexpr int KRF = GD::KR;
  constexpr int LF = GD::L, NY = (LF + 1) * (LF + 1);
  const int nT = T, nKR = G ? GD::KR : KR;
  const int nL = G ? GD::L : L, nWA = G ? GD::WA : WA, nS = G ? MIRAPKK_gen::S_ang<TIER> : S_ang;
  (void) i;
  (void) KRF;
  (void) nS;
  const int j = d_nbr_a(ii, jj);
  const MIRAPPos<KK_REAL> pj = d_pos(j);
  const int tj = pj.t;
  const MIRAP_FLOAT dx = pj.x - xi, dy = pj.y - yi, dz = pj.z - zi;
  const MIRAP_FLOAT r = Kokkos::sqrt(dx * dx + dy * dy + dz * dz);
  const MIRAP_FLOAT ir = MIRAP_FLOAT(1) / r;
  const MIRAP_FLOAT ux = dx * ir, uy = dy * ir, uz = dz * ir;
  const MIRAP_FLOAT rc = d_rc_a_pair(ti * nT + tj);
  MIRAP_FLOAT chi, dchi, dq, fk[KRF], dfk[KRF];
  const MIRAP_FLOAT re = takeover_t<TK>(r, ti * nT + tj, dq);
  envelope(re, rc, chi, dchi);
  radial_basis_t<KRF>(re, rc, fk, dfk);
  MIRAP_FLOAT Y[NY], dY[3 * NY];
  harmonics_t<LF, true>(ux, uy, uz, Y, dY);
  MIRAP_FLOAT B[NY];
#pragma unroll
  for (int lm = 0; lm < NY; lm++) B[lm] = 0;
  MIRAP_FLOAT sg = 0;
  const int base = (ti * nT + tj) * nKR * nWA;
#pragma unroll 1
  for (int e = 0; e < nWA; e++) {        // rolled: unrolling needs too many registers
    MIRAP_FLOAT a = 0, a2 = 0;
#pragma unroll
    for (int k = 0; k < KRF; k++)
      if (k < nKR) {
        const MIRAP_FLOAT cc = cang[base + k * nWA + e];
        a += fk[k] * cc;
        a2 += dfk[k] * cc;
      }
    const MIRAP_FLOAT amp = chi * a, damp = dchi * a + chi * a2;
#pragma unroll
    for (int l = 1; l <= LF; l++)
      if (l <= nL && e < (G ? GD::w(l) : W[l])) {
        const int wl = G ? GD::w(l) : W[l];
        const int xo = (G ? MIRAPKK_gen::ang_off<TIER>(l) : ang_off[l]) + e;
#pragma unroll
        for (int mm = 0; mm < 2 * l + 1; mm++) {
          const MIRAP_FLOAT x_b = xb[xo + mm * wl];
          B[l * l + mm] += x_b * amp;
          sg += x_b * damp * Y[l * l + mm];
        }
      }
  }
  MIRAP_FLOAT gux = 0, guy = 0, guz = 0;
#pragma unroll
  for (int lm = 1; lm < NY; lm++) {
    gux += B[lm] * dY[3 * lm];
    guy += B[lm] * dY[3 * lm + 1];
    guz += B[lm] * dY[3 * lm + 2];
  }
  const MIRAP_FLOAT ud = gux * ux + guy * uy + guz * uz;
  const MIRAP_FLOAT grad = (sg + dab * MIRAP_FLOAT(2) * chi * dchi) * dq;
  const MIRAP_FLOAT gx = (gux - ud * ux) * ir + grad * ux;
  const MIRAP_FLOAT gy = (guy - ud * uy) * ir + grad * uy;
  const MIRAP_FLOAT gz = (guz - ud * uz) * ir + grad * uz;
  Kokkos::atomic_add(&fi[0], gx);
  Kokkos::atomic_add(&fi[1], gy);
  Kokkos::atomic_add(&fi[2], gz);
  fadd(j, 0, -gx);
  fadd(j, 1, -gy);
  fadd(j, 2, -gz);
  vpair(j, dx, dy, dz, gx, gy, gz);
}

// the angular pairs of flat_atoms consecutive atoms, flattened over the team
template <class DeviceType>
template <int TIER, bool TK>
KOKKOS_INLINE_FUNCTION void PairMIRAPKokkos<DeviceType>::operator()(TagMIRAPAngFlat<TIER, TK>,
                                                                   const team_member &team) const
{
  const int A = flat_atoms, nc = T * T * KR * WA, sw = S_ang + 4;
  // the coefficient table in team scratch when it is small (few elements), else read in place
  const int ns = nc <= MAX_STAGE ? nc : 0;
  MIRAP_FLOAT *buf = (MIRAP_FLOAT *) team.team_scratch(0).get_shmem(
      sizeof(MIRAP_FLOAT) * (ns + A * sw) + sizeof(int) * (A + 1));
  const MIRAP_FLOAT *cang = ns ? buf : d_coef_ang.data();
  MIRAP_FLOAT *xball = buf + ns;
  int *off = (int *) (xball + A * sw);
  const int ii0 = team.league_rank() * A;
  const int na_team = ii0 + A <= inum_step ? A : inum_step - ii0;
  Kokkos::parallel_for(Kokkos::TeamThreadRange(team, ns), [&](const int k) { buf[k] = d_coef_ang(k); });
  Kokkos::parallel_for(Kokkos::TeamThreadRange(team, na_team * S_ang), [&](const int e) {
    const int a = e % na_team, k = e / na_team;
    xball[a * sw + k] = d_abar(ii0 + a, k);
  });
  Kokkos::parallel_for(Kokkos::TeamThreadRange(team, na_team), [&](const int a) {
    MIRAP_FLOAT *fi = xball + a * sw + S_ang;
    fi[0] = fi[1] = fi[2] = 0;
    fi[3] = d_abar(ii0 + a, S_ang + 1);                 // dA adjoint
  });
  Kokkos::single(Kokkos::PerTeam(team), [&]() {
    off[0] = 0;
    for (int a = 0; a < na_team; a++) off[a + 1] = off[a] + d_na(ii0 + a);
  });
  team.team_barrier();
  const int np = off[na_team];
  Kokkos::parallel_for(Kokkos::TeamThreadRange(team, np), [&](const int p) {
    int a = 0;
    while (off[a + 1] <= p) a++;
    const int ii = ii0 + a;
    const int i = d_ilist(ii);
    const MIRAPPos<KK_REAL> pi = d_pos(i);
    MIRAP_FLOAT *xb = xball + a * sw;
    ang_pair<TIER, TK>(ii, i, pi.t, p - off[a], pi.x, pi.y, pi.z, xb[S_ang + 3], xb, cang, xb + S_ang);
  });
  team.team_barrier();
  Kokkos::parallel_for(Kokkos::TeamThreadRange(team, na_team * 3), [&](const int e) {
    const int a = e / 3, d = e - 3 * a;
    fadd(d_ilist(ii0 + a), d, xball[a * sw + S_ang + d]);
  });
}

namespace {
// B = sum_e x_e A_e and C = sum_e x_e A'_e over the NQ channel quads of one
// adjoint row (scratch offset OFF, 128-bit loads)
template <int OFF, int NQ>
KOKKOS_FORCEINLINE_FUNCTION void mirap_row(const MIRAP_FLOAT *xb, const LAMMPS_NS::mirap_v4 *a4,
                                           const LAMMPS_NS::mirap_v4 *d4, MIRAP_FLOAT &B, MIRAP_FLOAT &C)
{
  const LAMMPS_NS::mirap_v4 *xr = (const LAMMPS_NS::mirap_v4 *) (xb + OFF);
  B = 0;
  C = 0;
#pragma unroll
  for (int q = 0; q < NQ; q++) {      // one fused multiply-add per term
    const LAMMPS_NS::mirap_v4 x = xr[q];
    B += x.x * a4[q].x;
    B += x.y * a4[q].y;
    B += x.z * a4[q].z;
    B += x.w * a4[q].w;
    C += x.x * d4[q].x;
    C += x.y * d4[q].y;
    C += x.z * d4[q].z;
    C += x.w * d4[q].w;
  }
}

// sums (x, y, z) over each run of warp lanes with the same key (runs are
// contiguous); the first lane of a run gets the run's sum and true. Every
// lane of the warp must call it. CUDA only (elsewhere: false, no sums).
KOKKOS_FORCEINLINE_FUNCTION bool mirap_warp_runs3(const int lane, const int key, MIRAP_FLOAT &x, MIRAP_FLOAT &y,
                                                  MIRAP_FLOAT &z)
{
#if defined(__CUDA_ARCH__)
  constexpr unsigned all = 0xffffffffu;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int k2 = __shfl_down_sync(all, key, o);
    const MIRAP_FLOAT x2 = __shfl_down_sync(all, x, o), y2 = __shfl_down_sync(all, y, o);
    const MIRAP_FLOAT z2 = __shfl_down_sync(all, z, o);
    if (lane + o < 32 && k2 == key) {
      x += x2;
      y += y2;
      z += z2;
    }
  }
  const int kp = __shfl_up_sync(all, key, 1);
  return lane == 0 || kp != key;
#else
  (void) lane; (void) key; (void) x; (void) y; (void) z;
  return false;
#endif
}
}    // namespace

// the angular force g of one pair (F_i += g, F_j -= g; the F_j atomics
// here), the generated model's dimensions (see TagMIRAPAngPairs). xb: the
// centre atom's adjoint rows [l][m][e] padded to channel quads, then F_i
// (3) and the dA adjoint; cang: the coefficient blocks [t_i][t_j][k][e]. The
// same sums as ang_pair, reordered: the amplitudes of all channels first (A_e,
// A'_e), then the harmonics in the order of their recurrence (m, l compile-time
// constants), each (l, m) row contracted at once:
// B_lm = sum_e abar_lm,e A_e, C_lm = sum_e abar_lm,e A'_e, and
// dE/du = sum_lm B_lm dY_lm, dE/dr = sum_lm Y_lm C_lm.
template <class DeviceType>
template <int TIER, bool TK>
KOKKOS_INLINE_FUNCTION void PairMIRAPKokkos<DeviceType>::ang_pair_fused(
    const int ii, const int ti, const int jj, const KK_REAL xi, const KK_REAL yi, const KK_REAL zi,
    const MIRAP_FLOAT *xb, const MIRAP_FLOAT *cang, MIRAP_FLOAT &gx, MIRAP_FLOAT &gy, MIRAP_FLOAT &gz) const
{
  using namespace MIRAPKK_angp;
  using AP = AngP<TIER>;
  constexpr int KR_ = MIRAPKK_gen::Dims<TIER>::KR, L_ = MIRAPKK_gen::Dims<TIER>::L, WQ = AP::WQ, CST = AP::CST;
  constexpr int SP = AP::SP;
  const int T_ = T;
  const int j = d_nbr_a(ii, jj);
  const MIRAPPos<KK_REAL> pj = d_pos(j);
  const int tj = pj.t;
  const MIRAP_FLOAT dx = pj.x - xi, dy = pj.y - yi, dz = pj.z - zi;
  const MIRAP_FLOAT r = Kokkos::sqrt(dx * dx + dy * dy + dz * dz);
  const MIRAP_FLOAT ir = MIRAP_FLOAT(1) / r;
  const MIRAP_FLOAT ux = dx * ir, uy = dy * ir, uz = dz * ir;
  const MIRAP_FLOAT rc = d_rc_a_pair(ti * T_ + tj), irc = d_irc_a_pair(ti * T_ + tj);
  MIRAP_FLOAT chi, dchi, dq;
  const MIRAP_FLOAT re = takeover_t<TK>(r, ti * T_ + tj, dq);
  envelope_i(re, rc, irc, chi, dchi);
  mirap_v4 a4[WQ], d4[WQ];
#pragma unroll
  for (int q = 0; q < WQ; q++) a4[q] = d4[q] = mirap_v4{0, 0, 0, 0};
  {
    // Chebyshev basis (radial_basis_t) consumed as it is made
    const mirap_v4 *cb = (const mirap_v4 *) (cang + (ti * T_ + tj) * CST);
    const MIRAP_FLOAT t = mirap_quot(re, rc, irc) - MIRAP_FLOAT(1);
    const MIRAP_FLOAT y = MIRAP_FLOAT(2) * t * t - MIRAP_FLOAT(1);
    const MIRAP_FLOAT dyr = MIRAP_FLOAT(4) * t * irc;
    MIRAP_FLOAT tm = 1, tc = y, dm = 0, dc = 1;
#pragma unroll
    for (int k = 0; k < KR_; k++) {
      MIRAP_FLOAT fk, dfk;
      if (k == 0) {
        fk = 1;
        dfk = 0;
      } else if (k == 1) {
        fk = MIRAP_FLOAT(0.5) * (y + MIRAP_FLOAT(1));
        dfk = MIRAP_FLOAT(0.5) * dyr;
      } else {
        const MIRAP_FLOAT tn = MIRAP_FLOAT(2) * y * tc - tm;
        const MIRAP_FLOAT dn = MIRAP_FLOAT(2) * tc + MIRAP_FLOAT(2) * y * dc - dm;
        fk = MIRAP_FLOAT(0.5) * (tn + MIRAP_FLOAT(1));
        dfk = MIRAP_FLOAT(0.5) * dn * dyr;
        tm = tc; tc = tn; dm = dc; dc = dn;
      }
#pragma unroll
      for (int q = 0; q < WQ; q++) {
        const mirap_v4 c = cb[k * WQ + q];
        if (k == 0) {             // f_0 = 1, f'_0 = 0
          a4[q] = c;
          continue;
        }
        a4[q].x += fk * c.x; a4[q].y += fk * c.y; a4[q].z += fk * c.z; a4[q].w += fk * c.w;
        d4[q].x += dfk * c.x; d4[q].y += dfk * c.y; d4[q].z += dfk * c.z; d4[q].w += dfk * c.w;
      }
    }
  }
#pragma unroll
  for (int q = 0; q < WQ; q++) {      // A' = chi' a + chi a', A = chi a
    d4[q].x = dchi * a4[q].x + chi * d4[q].x; a4[q].x *= chi;
    d4[q].y = dchi * a4[q].y + chi * d4[q].y; a4[q].y *= chi;
    d4[q].z = dchi * a4[q].z + chi * d4[q].z; a4[q].z *= chi;
    d4[q].w = dchi * a4[q].w + chi * d4[q].w; a4[q].w *= chi;
  }
  // harmonics_t's recurrences (m outer, l inner), every (l, m) consumed at once
  MIRAP_FLOAT sg = 0, gux = 0, guy = 0, guz = 0;
  MIRAP_FLOAT cm = 1, sm = 0, cx = 0, cy = 0, sx = 0, sy = 0;
  static_for<L_ + 1>([&](auto mc) {
    constexpr int m = decltype(mc)::value;
    if constexpr (m == 1) {
      cm = ux; sm = uy; cx = 1; cy = 0; sx = 0; sy = 1;
    } else if constexpr (m > 1) {
      const MIRAP_FLOAT cmn = ux * cm - uy * sm, smn = ux * sm + uy * cm;
      const MIRAP_FLOAT cxn = cm + ux * cx - uy * sx, cyn = ux * cy - sm - uy * sy;
      const MIRAP_FLOAT sxn = sm + ux * sx + uy * cx, syn = ux * sy + cm + uy * cy;
      cm = cmn; sm = smn; cx = cxn; cy = cyn; sx = sxn; sy = syn;
    }
    MIRAP_FLOAT qp = MIRAP_FLOAT(dfact(m)), dqp = 0, qp2 = 0, dqp2 = 0;
    static_for<L_ + 1 - m>([&](auto lc) {
      constexpr int l = m + decltype(lc)::value;
      MIRAP_FLOAT q, dq;
      if constexpr (l == m) {
        q = qp;
        dq = dqp;
      } else if constexpr (l == m + 1) {
        q = MIRAP_FLOAT(2 * m + 1) * uz * qp;
        dq = MIRAP_FLOAT(2 * m + 1) * (qp + uz * dqp);
      } else {
        q = (MIRAP_FLOAT(2 * l - 1) * uz * qp - MIRAP_FLOAT(l + m - 1) * qp2) * MIRAP_FLOAT(1.0 / (l - m));
        dq = (MIRAP_FLOAT(2 * l - 1) * (qp + uz * dqp) - MIRAP_FLOAT(l + m - 1) * dqp2) * MIRAP_FLOAT(1.0 / (l - m));
      }
      if constexpr (l > m) {
        qp2 = qp; dqp2 = dqp; qp = q; dqp = dq;
      }
      if constexpr (l >= 1) {
        constexpr MIRAP_FLOAT nrm = MIRAP_FLOAT(hnrm(l, m));
        const MIRAP_FLOAT nq = nrm * q, ndq = nrm * dq;
        MIRAP_FLOAT B, C;
        mirap_row<AP::xo(l) + (l + m) * AP::wp(l), AP::wp(l) / 4>(xb, a4, d4, B, C);   // cos(m phi): row l + m
        sg += nq * cm * C;
        gux += B * nq * cx;
        guy += B * nq * cy;
        guz += B * ndq * cm;
        if constexpr (m > 0) {
          mirap_row<AP::xo(l) + (l - m) * AP::wp(l), AP::wp(l) / 4>(xb, a4, d4, B, C); // sin(m phi): row l - m
          sg += nq * sm * C;
          gux += B * nq * sx;
          guy += B * nq * sy;
          guz += B * ndq * sm;
        }
      }
    });
  });
  const MIRAP_FLOAT ud = gux * ux + guy * uy + guz * uz;
  MIRAP_FLOAT grad = sg + xb[SP + 3] * MIRAP_FLOAT(2) * chi * dchi;
  if (radf) {
    // the pair's radial force (as force_rad), its adjoints staged from xb[RB]
    const MIRAP_FLOAT rcr = d_rc_r_pair(ti * T_ + tj);
    if (r < rcr) {
      const MIRAP_FLOAT ircr = d_irc_r_pair(ti * T_ + tj);
      MIRAP_FLOAT cr, dcr, fk[KR_], dfk[KR_];
      envelope_i(re, rcr, ircr, cr, dcr);
      radial_basis_ti<KR_>(re, rcr, ircr, fk, dfk);
      const MIRAP_FLOAT *gb = xb + AP::RB + tj * KR_;
      MIRAP_FLOAT de = MIRAP_FLOAT(2) * xb[AP::RB + MIRAPKK_gen::TB * KR_] * cr * dcr;
#pragma unroll
      for (int k = 0; k < KR_; k++) de += gb[k] * (dcr * fk[k] + cr * dfk[k]);
      grad += de;
    }
  }
  grad *= dq;
  gx = (gux - ud * ux) * ir + grad * ux;
  gy = (guy - ud * uy) * ir + grad * uy;
  gz = (guz - ud * uz) * ir + grad * uz;
  fadd(j, 0, -gx);
  fadd(j, 1, -gy);
  fadd(j, 2, -gz);
  vpair(j, dx, dy, dz, gx, gy, gz);
}

// angular forces with every team taking angp_P consecutive pairs of the
// flattened pair list (d_aoff), whatever atoms they belong to: no idle
// threads. The team's atoms (d_tstart(t) .. d_tstart(t + 1)) are staged in
// chunks of angp_nac (one chunk unless atoms have few pairs). F_i: on CUDA
// summed over the lanes of each atom's run in a warp (shuffles), then one
// scratch atomic per run (scratch float atomics are compare-and-swap loops
// there, serialised over the up to 32 lanes of one atom); added to f once per
// team (atoms at team borders get two adds).
template <class DeviceType>
template <int TIER, bool TK>
KOKKOS_INLINE_FUNCTION void PairMIRAPKokkos<DeviceType>::operator()(TagMIRAPAngPairs<TIER, TK>,
                                                                   const team_member &team) const
{
  using namespace MIRAPKK_angp;
  using GD = MIRAPKK_gen::Dims<TIER>;
  using AP = AngP<TIER>;
  constexpr int KR_ = GD::KR, WA_ = GD::WA, L_ = GD::L, WQ = AP::WQ, CST = AP::CST, SP = AP::SP, SW = AP::SW;
  const int NCT = T * T * CST;          // (ang_pairs only while it fits: MAX_STAGE)
  const int NAC = angp_nac, P = team.team_size();
  MIRAP_FLOAT *cang = (MIRAP_FLOAT *) team.team_scratch(0).get_shmem_aligned(
      sizeof(MIRAP_FLOAT) * (NCT + NAC * SW) + sizeof(int) * (NAC + 1), sizeof(mirap_v4));
  MIRAP_FLOAT *xa = cang + NCT;
  int *off = (int *) (xa + NAC * SW);
  const int t = team.league_rank(), tk = P / angp_P;     // d_tstart entries per team
  const int ptot = d_aoff(inum_step);
  const int p0 = t * P, p1 = p0 + P < ptot ? p0 + P : ptot;
  const int a0 = d_tstart(t * tk), a1 = (t + 1) * tk < angp_teams0 ? d_tstart((t + 1) * tk) : inum_step - 1;
  Kokkos::parallel_for(Kokkos::TeamThreadRange(team, NCT), [&](const int q) {
    const int b = q / CST, rr = q - b * CST, k = rr / (4 * WQ), e = rr - k * (4 * WQ);
    cang[q] = (k < KR_ && e < WA_) ? d_coef_ang((b * KR_ + k) * WA_ + e) : MIRAP_FLOAT(0);
  });
  for (int c0 = a0; c0 <= a1; c0 += NAC) {
    const int nA = a1 - c0 + 1 < NAC ? a1 - c0 + 1 : NAC;
    if (c0 > a0) team.team_barrier();     // the previous chunk is flushed
    // the atoms' adjoint rows, padded (rows decoded with compile-time offsets)
    Kokkos::parallel_for(Kokkos::TeamThreadRange(team, nA * SW), [&](const int q) {
      const int a = q / SW, rr = q - a * SW, ii = c0 + a;
      int src = -1;
      static_for<L_>([&](auto lc) {
        constexpr int l = decltype(lc)::value + 1, X0 = AP::xo(l), X1 = AP::xo(l + 1), WP = AP::wp(l);
        constexpr int WL = GD::w(l), AO = MIRAPKK_gen::ang_off<TIER>(l);
        if (rr >= X0 && rr < X1) {
          const int mm = (rr - X0) / WP, c = rr - X0 - mm * WP;
          if (c < WL) src = AO + mm * WL + c;
        }
      });
      if (rr == SP + 3) src = MIRAPKK_gen::S_ang<TIER> + 1;
      if (radf && rr >= AP::RB) {            // radial adjoints: type sums [b][k], then sum chi^2's
        const int qr = rr - AP::RB, nb = T * KR_;
        if (qr < nb) src = MIRAPKK_gen::S_ang<TIER> + 2 + qr;
        else if (qr == MIRAPKK_gen::TB * KR_) src = MIRAPKK_gen::S_ang<TIER>;
      }
      xa[q] = src >= 0 ? d_abar(ii, src) : MIRAP_FLOAT(0);
    });
    Kokkos::parallel_for(Kokkos::TeamThreadRange(team, nA + 1), [&](const int a) { off[a] = d_aoff(c0 + a); });
    team.team_barrier();
    const int lo = off[0] > p0 ? off[0] : p0, hi = off[nA] < p1 ? off[nA] : p1;
    Kokkos::parallel_for(Kokkos::TeamThreadRange(team, P), [&](const int p) {
      const int g = p0 + p;
      int a = -1;
      MIRAP_FLOAT gx = 0, gy = 0, gz = 0;
      if (g >= lo && g < hi) {
        a = 0;
        while (off[a + 1] <= g) a++;
        const int ii = c0 + a;
        const MIRAPPos<KK_REAL> pi = d_pos(d_ilist(ii));
        ang_pair_fused<TIER, TK>(ii, pi.t, g - off[a], pi.x, pi.y, pi.z, xa + a * SW, cang, gx, gy, gz);
      }
#if defined(__CUDA_ARCH__)
      // (every lane of the warp is here: one pair per thread, P = team size)
      const bool head = mirap_warp_runs3(team.team_rank() & 31, a, gx, gy, gz);
#else
      const bool head = true;
#endif
      if (head && a >= 0) {
        MIRAP_FLOAT *fi = xa + a * SW + SP;
        Kokkos::atomic_add(&fi[0], gx);
        Kokkos::atomic_add(&fi[1], gy);
        Kokkos::atomic_add(&fi[2], gz);
      }
    });
    team.team_barrier();
    Kokkos::parallel_for(Kokkos::TeamThreadRange(team, nA * 3), [&](const int e) {
      const int a = e / 3, d = e - 3 * a;
      const MIRAP_FLOAT v = xa[a * SW + SP + d];
      if (v != MIRAP_FLOAT(0)) fadd(d_ilist(c0 + a), d, v);
    });
  }
}

template <class DeviceType>
KOKKOS_INLINE_FUNCTION void PairMIRAPKokkos<DeviceType>::operator()(TagMIRAPPackPos,
                                                                   const int &j) const
{
  d_pos(j) = MIRAPPos<KK_REAL>{x(j, 0), x(j, 1), x(j, 2), d_type_map(type(j)), j};
}

/* ======================================================================
   fast paths: thread per atom, compile-time sizes (l_max <= 4,
   K <= 12), everything per pair and per atom in registers
====================================================================== */

// f_k (k < KM) and df_k/dr, unrolled to KM
template <class DeviceType>
template <int KM>
KOKKOS_INLINE_FUNCTION void PairMIRAPKokkos<DeviceType>::radial_basis_t(MIRAP_FLOAT r, MIRAP_FLOAT rc,
                                                                       MIRAP_FLOAT *fk,
                                                                       MIRAP_FLOAT *dfk) const
{
  const MIRAP_FLOAT t = r / rc - MIRAP_FLOAT(1);
  const MIRAP_FLOAT y = MIRAP_FLOAT(2) * t * t - MIRAP_FLOAT(1);
  const MIRAP_FLOAT dy = MIRAP_FLOAT(4) * t / rc;
  MIRAP_FLOAT tm = 1, tc = y, dm = 0, dc = 1;
  fk[0] = 1;
  dfk[0] = 0;
  fk[1] = MIRAP_FLOAT(0.5) * (y + MIRAP_FLOAT(1));
  dfk[1] = MIRAP_FLOAT(0.5) * dy;
#pragma unroll
  for (int k = 2; k < KM; k++) {
    const MIRAP_FLOAT tn = MIRAP_FLOAT(2) * y * tc - tm;
    const MIRAP_FLOAT dn = MIRAP_FLOAT(2) * tc + MIRAP_FLOAT(2) * y * dc - dm;
    fk[k] = MIRAP_FLOAT(0.5) * (tn + MIRAP_FLOAT(1));
    dfk[k] = MIRAP_FLOAT(0.5) * dn * dy;
    tm = tc; tc = tn; dm = dc; dc = dn;
  }
}

// the same with the cutoff's inverse given
template <class DeviceType>
template <int KM>
KOKKOS_INLINE_FUNCTION void PairMIRAPKokkos<DeviceType>::radial_basis_ti(MIRAP_FLOAT r, MIRAP_FLOAT rc,
                                                                        MIRAP_FLOAT irc, MIRAP_FLOAT *fk,
                                                                        MIRAP_FLOAT *dfk) const
{
  const MIRAP_FLOAT t = mirap_quot(r, rc, irc) - MIRAP_FLOAT(1);
  const MIRAP_FLOAT y = MIRAP_FLOAT(2) * t * t - MIRAP_FLOAT(1);
  const MIRAP_FLOAT dy = MIRAP_FLOAT(4) * t * irc;
  MIRAP_FLOAT tm = 1, tc = y, dm = 0, dc = 1;
  fk[0] = 1;
  dfk[0] = 0;
  fk[1] = MIRAP_FLOAT(0.5) * (y + MIRAP_FLOAT(1));
  dfk[1] = MIRAP_FLOAT(0.5) * dy;
#pragma unroll
  for (int k = 2; k < KM; k++) {
    const MIRAP_FLOAT tn = MIRAP_FLOAT(2) * y * tc - tm;
    const MIRAP_FLOAT dn = MIRAP_FLOAT(2) * tc + MIRAP_FLOAT(2) * y * dc - dm;
    fk[k] = MIRAP_FLOAT(0.5) * (tn + MIRAP_FLOAT(1));
    dfk[k] = MIRAP_FLOAT(0.5) * dn * dy;
    tm = tc; tc = tn; dm = dc; dc = dn;
  }
}

template <class DeviceType>
template <int LM, bool DERIV>
KOKKOS_INLINE_FUNCTION void PairMIRAPKokkos<DeviceType>::harmonics_t(MIRAP_FLOAT ux, MIRAP_FLOAT uy,
                                                                    MIRAP_FLOAT uz, MIRAP_FLOAT *Y,
                                                                    MIRAP_FLOAT *dY) const
{
  MIRAP_FLOAT cm[LM + 1], sm[LM + 1], cx[LM + 1], cy[LM + 1], sx[LM + 1], sy[LM + 1];
  cm[0] = 1; sm[0] = 0; cx[0] = cy[0] = sx[0] = sy[0] = 0;
#pragma unroll
  for (int m = 0; m < LM; m++) {
    if (m == 0) {           // (the products with cm[0] = 1, sm[0] = 0 and zero derivatives)
      cm[1] = ux;
      sm[1] = uy;
      if (DERIV) { cx[1] = 1; cy[1] = 0; sx[1] = 0; sy[1] = 1; }
      continue;
    }
    cm[m + 1] = ux * cm[m] - uy * sm[m];
    sm[m + 1] = ux * sm[m] + uy * cm[m];
    if (DERIV) {
      cx[m + 1] = cm[m] + ux * cx[m] - uy * sx[m];
      cy[m + 1] = ux * cy[m] - sm[m] - uy * sy[m];
      sx[m + 1] = sm[m] + ux * sx[m] + uy * cx[m];
      sy[m + 1] = ux * sy[m] + cm[m] + uy * cy[m];
    }
  }
#pragma unroll
  for (int m = 0; m <= LM; m++) {
    MIRAP_FLOAT dfact = 1;
#pragma unroll
    for (int k = 1; k < 2 * m; k += 2) dfact *= MIRAP_FLOAT(k);
    MIRAP_FLOAT qp = dfact, dqp = 0, qp2 = 0, dqp2 = 0;
#pragma unroll
    for (int l = m; l <= LM; l++) {
      MIRAP_FLOAT q, dq;
      if (l == m) { q = qp; dq = dqp; }
      else if (l == m + 1) { q = MIRAP_FLOAT(2 * m + 1) * uz * qp; dq = MIRAP_FLOAT(2 * m + 1) * (qp + uz * dqp); }
      else {
        q = (MIRAP_FLOAT(2 * l - 1) * uz * qp - MIRAP_FLOAT(l + m - 1) * qp2) * MIRAP_FLOAT(1.0 / (l - m));
        dq = (MIRAP_FLOAT(2 * l - 1) * (qp + uz * dqp) - MIRAP_FLOAT(l + m - 1) * dqp2) * MIRAP_FLOAT(1.0 / (l - m));
      }
      if (l > m) { qp2 = qp; dqp2 = dqp; qp = q; dqp = dq; }
      double ratio = 1;
#pragma unroll
      for (int k = l - m + 1; k <= l + m; k++) ratio /= double(k);
      const MIRAP_FLOAT nrm = MIRAP_FLOAT(Kokkos::sqrt((m == 0 ? 1.0 : 2.0) * ratio));
      const int ic = l * l + l + m;
      Y[ic] = nrm * q * cm[m];
      if (DERIV) {
        dY[3 * ic] = nrm * q * cx[m];
        dY[3 * ic + 1] = nrm * q * cy[m];
        dY[3 * ic + 2] = nrm * dq * cm[m];
      }
      if (m > 0) {
        const int is = l * l + l - m;
        Y[is] = nrm * q * sm[m];
        if (DERIV) {
          dY[3 * is] = nrm * q * sx[m];
          dY[3 * is + 1] = nrm * q * sy[m];
          dY[3 * is + 2] = nrm * dq * sm[m];
        }
      }
    }
  }
}

template <class DeviceType>
KOKKOS_INLINE_FUNCTION void PairMIRAPKokkos<DeviceType>::operator()(TagMIRAPDescFast,
                                                                   const int &ii) const
{
  if (has_takeover) desc_fast<4, 0, true>(ii, d_coef_ang.data(), KR * WA);
  else desc_fast<4, 0, false>(ii, d_coef_ang.data(), KR * WA);
}

template <class DeviceType>
template <int CB, int TIER, bool TK>
KOKKOS_INLINE_FUNCTION void PairMIRAPKokkos<DeviceType>::operator()(TagMIRAPDescFastT<CB, TIER, TK>,
                                                                   const team_member &team) const
{
  const int nb = KR * WA, cs = mirap_coef_stride(nb), nc = T * T * nb;
  MIRAP_FLOAT *cang =
      (MIRAP_FLOAT *) team.team_scratch(0).get_shmem_aligned(sizeof(MIRAP_FLOAT) * T * T * cs, sizeof(mirap_v4));
  Kokkos::parallel_for(Kokkos::TeamThreadRange(team, nc), [&](const int k) {
    const int b = k / nb;
    cang[b * cs + k - b * nb] = d_coef_ang(k);
  });
  team.team_barrier();
  const int ii = team.league_rank() * team.team_size() + team.team_rank();
  if (ii < inum_step) desc_fast<CB, TIER, TK>(ii, cang, cs);
}

template <class DeviceType>
template <int CB, int TIER, bool TK>
KOKKOS_INLINE_FUNCTION void PairMIRAPKokkos<DeviceType>::desc_fast(const int ii,
                                                                  const MIRAP_FLOAT *cang,
                                                                  const int cs) const
{
  // G: the dimensions of the generated readout of slot TIER at compile time (exact loop bounds,
  // guards folded away); otherwise the fast-path bounds with runtime guards
  using GD = MIRAPKK_gen::Dims<TIER>;
  constexpr bool G = TIER > 0;
  constexpr int TB = MIRAPKK_gen::TB, KRF = GD::KR;
  constexpr int LF = GD::L, NY = (LF + 1) * (LF + 1);
  const int nT = T, nKR = G ? GD::KR : KR;
  const int nL = G ? GD::L : L, nWA = G ? GD::WA : WA, nS = G ? MIRAPKK_gen::S_ang<TIER> : S_ang;
  const int i = d_ilist(ii);
  const int ti = d_type_map(type(i));
  const KK_REAL xi = x(i, 0), yi = x(i, 1), zi = x(i, 2);
  {
    MIRAP_FLOAT d0 = 0;
    const int jnum = d_numneigh(i);
    int na = 0;
    // the radial sums straight from the full list, the elements in blocks of TB (the
    // block's type sums in registers; one pass per block, one in all for up to TB
    // elements); the angular pairs are written to the compact list in the first pass
    for (int b0 = 0; b0 < nT; b0 += TB) {
      MIRAP_FLOAT g[TB][KRF];
#pragma unroll
      for (int b = 0; b < TB; b++)
#pragma unroll
        for (int k = 0; k < KRF; k++) g[b][k] = 0;
      // the next neighbour's index and record loaded one iteration ahead (latency)
      int jn = jnum > 0 ? d_neighbors(i, 0) & NEIGHMASK : 0;
      MIRAPPos<KK_REAL> pn = d_pos(jn);
      int jn2 = jnum > 1 ? d_neighbors(i, 1) & NEIGHMASK : 0;
      // (first pass: the bit mask of the pairs within the radial cutoff, for force_rad)
      unsigned mw = 0;
      for (int jj = 0; jj < jnum; jj++) {
        const int j = jn;
        const MIRAPPos<KK_REAL> pj = pn;
        if (jj + 1 < jnum) {
          jn = jn2;
          pn = d_pos(jn);
        }
        if (jj + 2 < jnum) jn2 = d_neighbors(i, jj + 2) & NEIGHMASK;
        if (b0 == 0 && jj > 0 && (jj & 31) == 0) {
          d_rmask(ii, (jj >> 5) - 1) = (int) mw;
          mw = 0;
        }
        const int tj = pj.t;
        if (tj < 0) continue;
        const MIRAP_FLOAT dx = pj.x - xi, dy = pj.y - yi, dz = pj.z - zi;
        const MIRAP_FLOAT rsq = dx * dx + dy * dy + dz * dz;
        if (b0 == 0) {
          const MIRAP_FLOAT rca = d_rc_a_pair(ti * nT + tj);
          if (rsq < rca * rca) {
            if (na < cap_a) d_nbr_a(ii, na) = j;
            na++;
          }
          const MIRAP_FLOAT rcr = d_rc_r_pair(ti * nT + tj);
          if (rsq < rcr * rcr && !(radf && rsq < rca * rca)) mw |= 1u << (jj & 31);
        }
        const int tb = tj - b0;
        if (tb < 0 || tb >= TB) continue;     // an element of another block
        const MIRAP_FLOAT rc = d_rc_r_pair(ti * nT + tj);
        if (rsq >= rc * rc) continue;
        const MIRAP_FLOAT r = Kokkos::sqrt(rsq), irc = d_irc_r_pair(ti * nT + tj);
        MIRAP_FLOAT chi, dchi, dq, fk[KRF], dfk[KRF];
        const MIRAP_FLOAT re = takeover_t<TK>(r, ti * nT + tj, dq);
        envelope_i(re, rc, irc, chi, dchi);
        radial_basis_ti<KRF>(re, rc, irc, fk, dfk);
#pragma unroll
        for (int b = 0; b < TB; b++)
          if (tb == b) {
#pragma unroll
            for (int k = 0; k < KRF; k++) g[b][k] += chi * fk[k];
          }
        d0 += chi * chi;
      }
      if (b0 == 0 && jnum > 0) d_rmask(ii, (jnum - 1) >> 5) = (int) mw;
#pragma unroll
      for (int b = 0; b < TB; b++)
#pragma unroll
        for (int k = 0; k < KRF; k++)
          if (b0 + b < nT && k < nKR) d_raw(ii, nS + 2 + (b0 + b) * nKR + k) = g[b][k];
    }
    d_raw(ii, nS) = d0;
    d_na(ii) = na;
  }
  if constexpr (CB == 0) {
    // degree groups (desc_deg; the generated dimensions): one or two
    // passes over the pairs, each with all channels of its degrees
    int na = d_na(ii);
    if (na > cap_a) na = 0;
    constexpr int LS = MIRAPKK_angp::AngP<TIER>::deg_split();
    desc_ang_deg<TIER, 1, LS, TK>(ii, ti, xi, yi, zi, na, cang, cs);
    if constexpr (LS < GD::L) desc_ang_deg<TIER, LS + 1, GD::L, TK>(ii, ti, xi, yi, zi, na, cang, cs);
  } else {
  MIRAP_FLOAT da = 0;
  int na = d_na(ii);
  if (na > cap_a) na = 0;          // overflow: the host grows the list and runs again
#pragma unroll
  for (int cb = 0; cb < nWA; cb += CB) {
    MIRAP_FLOAT acc[CB][NY];
#pragma unroll
    for (int c = 0; c < CB; c++)
#pragma unroll
      for (int lm = 0; lm < NY; lm++) acc[c][lm] = 0;
    MIRAPPos<KK_REAL> pn = d_pos(na > 0 ? d_nbr_a(ii, 0) : 0);
    int jn2 = na > 1 ? d_nbr_a(ii, 1) : 0;
    for (int jj = 0; jj < na; jj++) {
      const MIRAPPos<KK_REAL> pj = pn;
      if (jj + 1 < na) pn = d_pos(jn2);
      if (jj + 2 < na) jn2 = d_nbr_a(ii, jj + 2);
      const int tj = pj.t;
      const MIRAP_FLOAT dx = pj.x - xi, dy = pj.y - yi, dz = pj.z - zi;
      const MIRAP_FLOAT r = Kokkos::sqrt(dx * dx + dy * dy + dz * dz);
      const MIRAP_FLOAT ir = MIRAP_FLOAT(1) / r;
      const MIRAP_FLOAT rc = d_rc_a_pair(ti * nT + tj), irc = d_irc_a_pair(ti * nT + tj);
      MIRAP_FLOAT chi, dchi, dq, fk[KRF], dfk[KRF];
      const MIRAP_FLOAT re = takeover_t<TK>(r, ti * nT + tj, dq);
      envelope_i(re, rc, irc, chi, dchi);
      radial_basis_ti<KRF>(re, rc, irc, fk, dfk);
      MIRAP_FLOAT Y[NY];
      harmonics_t<LF, false>(dx * ir, dy * ir, dz * ir, Y, nullptr);
      const int base = (ti * nT + tj) * cs + cb;
      MIRAP_FLOAT amp[CB];
      if constexpr (G && CB == 4 && GD::WA % 4 == 0) {
        // the block's 4 channels as one 128-bit scratch load per k (16-byte aligned rows)
        mirap_v4 s = *(const mirap_v4 *) (cang + base);      // f_0 = 1
#pragma unroll
        for (int k = 1; k < KRF; k++) {
          const mirap_v4 c4 = *(const mirap_v4 *) (cang + base + k * nWA);
          s.x += fk[k] * c4.x; s.y += fk[k] * c4.y; s.z += fk[k] * c4.z; s.w += fk[k] * c4.w;
        }
        amp[0] = chi * s.x; amp[1] = chi * s.y; amp[2] = chi * s.z; amp[3] = chi * s.w;
      } else {
#pragma unroll
        for (int c = 0; c < CB; c++) {
          MIRAP_FLOAT a = 0;
          if (cb + c < nWA) {
#pragma unroll
            for (int k = 0; k < KRF; k++)
              if (k < nKR) a += fk[k] * cang[base + k * nWA + c];
          }
          amp[c] = chi * a;
        }
      }
#pragma unroll
      for (int c = 0; c < CB; c++)
#pragma unroll
        for (int lm = 1; lm < NY; lm++) acc[c][lm] += Y[lm] * amp[c];
      if (cb == 0) da += chi * chi;
    }
#pragma unroll
    for (int l = 1; l <= LF; l++)
      if (l <= nL) {
        const int wl = G ? GD::w(l) : W[l];
        const int xo = G ? MIRAPKK_gen::ang_off<TIER>(l) : ang_off[l];
#pragma unroll
        for (int mm = 0; mm < 2 * l + 1; mm++)
#pragma unroll
          for (int c = 0; c < CB; c++)
            if (cb + c < wl) d_raw(ii, xo + mm * wl + cb + c) = acc[c][l * l + mm];
      }
  }
  d_raw(ii, nS + 1) = da;
  }
}

// the angular moments of degrees LA..LZ (all their channels) in one pass over
// the pairs (the generated model's dimensions): per pair the amplitudes of the
// group's channels (128-bit scratch loads), the harmonics recurrence with
// compile-time (l, m), every moment an FFMA into a register accumulator.
// The group of degree 1 also sums dA.
template <class DeviceType>
template <int TIER, int LA, int LZ, bool TK>
KOKKOS_INLINE_FUNCTION void PairMIRAPKokkos<DeviceType>::desc_ang_deg(const int ii, const int ti,
                                                                     const KK_REAL xi, const KK_REAL yi,
                                                                     const KK_REAL zi, const int na,
                                                                     const MIRAP_FLOAT *cang,
                                                                     const int cs) const
{
  using namespace MIRAPKK_angp;
  using GD = MIRAPKK_gen::Dims<TIER>;
  constexpr int KR_ = GD::KR, WA_ = GD::WA;
  constexpr int O0 = MIRAPKK_gen::ang_off<TIER>(LA), N = MIRAPKK_gen::ang_off<TIER>(LZ + 1) - O0;
  constexpr int NQ = (AngP<TIER>::wmax(LA, LZ) + 3) / 4;
  const int T_ = T;
  MIRAP_FLOAT acc[N];
#pragma unroll
  for (int k = 0; k < N; k++) acc[k] = 0;
  MIRAP_FLOAT da = 0;
  MIRAPPos<KK_REAL> pn = d_pos(na > 0 ? d_nbr_a(ii, 0) : 0);
  int jn2 = na > 1 ? d_nbr_a(ii, 1) : 0;
  for (int jj = 0; jj < na; jj++) {
    const MIRAPPos<KK_REAL> pj = pn;
    if (jj + 1 < na) pn = d_pos(jn2);
    if (jj + 2 < na) jn2 = d_nbr_a(ii, jj + 2);
    const int tj = pj.t;
    const MIRAP_FLOAT dx = pj.x - xi, dy = pj.y - yi, dz = pj.z - zi;
    const MIRAP_FLOAT r = Kokkos::sqrt(dx * dx + dy * dy + dz * dz);
    const MIRAP_FLOAT ir = MIRAP_FLOAT(1) / r;
    const MIRAP_FLOAT ux = dx * ir, uy = dy * ir, uz = dz * ir;
    const MIRAP_FLOAT rc = d_rc_a_pair(ti * T_ + tj), irc = d_irc_a_pair(ti * T_ + tj);
    MIRAP_FLOAT chi, dchi, dq;
    const MIRAP_FLOAT re = takeover_t<TK>(r, ti * T_ + tj, dq);
    envelope_i(re, rc, irc, chi, dchi);
    if (LA == 1) da += chi * chi;
    MIRAP_FLOAT amp[4 * NQ];
    {
      mirap_v4 a4[NQ];
#pragma unroll
      for (int q = 0; q < NQ; q++) a4[q] = mirap_v4{0, 0, 0, 0};
      const int base = (ti * T_ + tj) * cs;
      const MIRAP_FLOAT t = mirap_quot(re, rc, irc) - MIRAP_FLOAT(1);
      const MIRAP_FLOAT y = MIRAP_FLOAT(2) * t * t - MIRAP_FLOAT(1);
      MIRAP_FLOAT tm = 1, tc = y;
#pragma unroll
      for (int k = 0; k < KR_; k++) {
        MIRAP_FLOAT fk;
        if (k == 0) fk = 1;
        else if (k == 1) fk = MIRAP_FLOAT(0.5) * (y + MIRAP_FLOAT(1));
        else {
          const MIRAP_FLOAT tn = MIRAP_FLOAT(2) * y * tc - tm;
          fk = MIRAP_FLOAT(0.5) * (tn + MIRAP_FLOAT(1));
          tm = tc; tc = tn;
        }
#pragma unroll
        for (int q = 0; q < NQ; q++) {
          mirap_v4 c;
          if constexpr (WA_ % 4 == 0) c = *(const mirap_v4 *) (cang + base + k * WA_ + 4 * q);
          else {
            const int e = 4 * q;
            c = mirap_v4{e < WA_ ? cang[base + k * WA_ + e] : MIRAP_FLOAT(0),
                         e + 1 < WA_ ? cang[base + k * WA_ + e + 1] : MIRAP_FLOAT(0),
                         e + 2 < WA_ ? cang[base + k * WA_ + e + 2] : MIRAP_FLOAT(0),
                         e + 3 < WA_ ? cang[base + k * WA_ + e + 3] : MIRAP_FLOAT(0)};
          }
          if (k == 0) a4[q] = c;      // f_0 = 1
          else { a4[q].x += fk * c.x; a4[q].y += fk * c.y; a4[q].z += fk * c.z; a4[q].w += fk * c.w; }
        }
      }
#pragma unroll
      for (int q = 0; q < NQ; q++) {
        amp[4 * q] = chi * a4[q].x;
        amp[4 * q + 1] = chi * a4[q].y;
        amp[4 * q + 2] = chi * a4[q].z;
        amp[4 * q + 3] = chi * a4[q].w;
      }
    }
    // harmonics_t's recurrences; rows of degrees LA..LZ accumulated
    MIRAP_FLOAT cm = 1, sm = 0;
    static_for<LZ + 1>([&](auto mc) {
      constexpr int m = decltype(mc)::value;
      if constexpr (m == 1) {
        cm = ux; sm = uy;
      } else if constexpr (m > 1) {
        const MIRAP_FLOAT cmn = ux * cm - uy * sm, smn = ux * sm + uy * cm;
        cm = cmn; sm = smn;
      }
      MIRAP_FLOAT qp = MIRAP_FLOAT(dfact(m)), qp2 = 0;
      static_for<LZ + 1 - m>([&](auto lc) {
        constexpr int l = m + decltype(lc)::value;
        MIRAP_FLOAT q;
        if constexpr (l == m) q = qp;
        else if constexpr (l == m + 1) q = MIRAP_FLOAT(2 * m + 1) * uz * qp;
        else q = (MIRAP_FLOAT(2 * l - 1) * uz * qp - MIRAP_FLOAT(l + m - 1) * qp2) * MIRAP_FLOAT(1.0 / (l - m));
        if constexpr (l > m) {
          qp2 = qp; qp = q;
        }
        if constexpr (l >= LA) {
          constexpr MIRAP_FLOAT nrm = MIRAP_FLOAT(hnrm(l, m));
          constexpr int WL = GD::w(l), R0 = MIRAPKK_gen::ang_off<TIER>(l) - O0;
          const MIRAP_FLOAT yc = nrm * q * cm;             // row m' = l + m
#pragma unroll
          for (int c = 0; c < WL; c++) acc[R0 + (l + m) * WL + c] += yc * amp[c];
          if constexpr (m > 0) {
            const MIRAP_FLOAT ys = nrm * q * sm;           // row m' = l - m
#pragma unroll
            for (int c = 0; c < WL; c++) acc[R0 + (l - m) * WL + c] += ys * amp[c];
          }
        }
      });
    });
  }
#pragma unroll
  for (int k = 0; k < N; k++) d_raw(ii, O0 + k) = acc[k];
  if (LA == 1) d_raw(ii, MIRAPKK_gen::S_ang<TIER> + 1) = da;
}

template <class DeviceType>
KOKKOS_INLINE_FUNCTION void PairMIRAPKokkos<DeviceType>::operator()(TagMIRAPForceRad, const int &ii) const
{
  if (has_takeover) force_rad<0, true>(ii);
  else force_rad<0, false>(ii);
}

template <class DeviceType>
template <int TIER, bool TK>
KOKKOS_INLINE_FUNCTION void PairMIRAPKokkos<DeviceType>::operator()(TagMIRAPForceRadG<TIER, TK>, const int &ii) const
{
  force_rad<TIER, TK>(ii);
}

template <class DeviceType>
template <int TIER, bool TK>
KOKKOS_INLINE_FUNCTION void PairMIRAPKokkos<DeviceType>::force_rad(const int ii) const
{
  // G: the dimensions of the generated readout of slot TIER at compile time (exact loop bounds,
  // guards folded away); otherwise the fast-path bounds with runtime guards
  using GD = MIRAPKK_gen::Dims<TIER>;
  constexpr bool G = TIER > 0;
  constexpr int TB = MIRAPKK_gen::TB, KRF = GD::KR;
  const int nT = T, nKR = G ? GD::KR : KR;
  const int nS = G ? MIRAPKK_gen::S_ang<TIER> : S_ang;
  const int i = d_ilist(ii);
  const int ti = d_type_map(type(i));
  const KK_REAL xi = x(i, 0), yi = x(i, 1), zi = x(i, 2);
  const MIRAP_FLOAT d0b = d_abar(ii, nS);
  MIRAP_FLOAT fix = 0, fiy = 0, fiz = 0;
  const int jnum = d_numneigh(i);
  // the elements in blocks of TB (as desc_fast): the block's type-sum adjoints in
  // registers, one pass over the full list per block
  for (int b0 = 0; b0 < nT; b0 += TB) {
    MIRAP_FLOAT gb[TB][KRF];
#pragma unroll
    for (int b = 0; b < TB; b++)
#pragma unroll
      for (int k = 0; k < KRF; k++)
        gb[b][k] = (b0 + b < nT && k < nKR) ? d_abar(ii, nS + 2 + (b0 + b) * nKR + k) : MIRAP_FLOAT(0);
    // the pairs within the cutoff (the set bits of desc_fast's mask: no idle iterations; with radf
    // only those beyond the angular cutoff); the next pair's index loaded two ahead, its record one
    const int nw = (jnum + 31) >> 5;
    int w = -1;
    unsigned m = 0;
    auto next = [&]() -> int {
      while (m == 0) {
        if (++w >= nw) return -1;
        m = (unsigned) d_rmask(ii, w);
      }
      const int b = mirap_ctz(m);
      m &= m - 1;
      return 32 * w + b;
    };
    int ja = next(), jb = next();
    int jn = ja >= 0 ? d_neighbors(i, ja) & NEIGHMASK : 0;
    MIRAPPos<KK_REAL> pn = d_pos(jn);
    int jn2 = jb >= 0 ? d_neighbors(i, jb) & NEIGHMASK : 0;
    while (ja >= 0) {
      const int j = jn;
      const MIRAPPos<KK_REAL> pj = pn;
      ja = jb;
      if (ja >= 0) {
        jn = jn2;
        pn = d_pos(jn);
      }
      jb = next();
      if (jb >= 0) jn2 = d_neighbors(i, jb) & NEIGHMASK;
      const int tj = pj.t;
      const int tb = tj - b0;
      if (tj < 0 || tb < 0 || tb >= TB) continue;
      const MIRAP_FLOAT dx = pj.x - xi, dy = pj.y - yi, dz = pj.z - zi;
      const MIRAP_FLOAT rsq = dx * dx + dy * dy + dz * dz;
      const MIRAP_FLOAT rc = d_rc_r_pair(ti * nT + tj);
      const MIRAP_FLOAT r = Kokkos::sqrt(rsq), irc = d_irc_r_pair(ti * nT + tj);
      MIRAP_FLOAT chi, dchi, dq, fk[KRF], dfk[KRF];
      const MIRAP_FLOAT re = takeover_t<TK>(r, ti * nT + tj, dq);
      envelope_i(re, rc, irc, chi, dchi);
      radial_basis_ti<KRF>(re, rc, irc, fk, dfk);
      MIRAP_FLOAT de = MIRAP_FLOAT(2) * d0b * chi * dchi;
#pragma unroll
      for (int b = 0; b < TB; b++)
        if (tb == b) {
#pragma unroll
          for (int k = 0; k < KRF; k++) de += gb[b][k] * (dchi * fk[k] + chi * dfk[k]);
        }
      const MIRAP_FLOAT sc = de * dq / r;
      const MIRAP_FLOAT gx = sc * dx, gy = sc * dy, gz = sc * dz;
      fix += gx; fiy += gy; fiz += gz;
      fadd(j, 0, -gx);
      fadd(j, 1, -gy);
      fadd(j, 2, -gz);
      vpair(j, dx, dy, dz, gx, gy, gz);
    }
  }
  fadd(i, 0, fix);
  fadd(i, 1, fiy);
  fadd(i, 2, fiz);
}

/* ----------------------------------------------------------------------
   shared fitting net as GEMMs: for each layer Z = X W (X = q, then the
   previous activations), A = act(Z + b) (silu); E = A_L w_out +
   e_ref; the adjoints G_L = w_out act'_L, G_n = (G_(n+1) W^T) act'_n, and
   qbar = G_0 W_0^T. Matrices are column-major with the atom index fastest
   (the LayoutLeft views); W_n is stored [in][out].
------------------------------------------------------------------------- */

namespace {
// C(i, o) = sum_q A(i, q) op(B)(q, o), column-major (the portable fallback of gemm)
struct MirapGemm {
  const MIRAP_FLOAT *A, *B;
  MIRAP_FLOAT *C;
  int lda, ldb, ldc, k;
  bool tb, acc;                    // acc: C += A op(B)
  KOKKOS_INLINE_FUNCTION void operator()(const int i, const int o) const
  {
    MIRAP_FLOAT s = 0;
    for (int q = 0; q < k; q++)
      s += A[i + (size_t) q * lda] * (tb ? B[o + (size_t) q * ldb] : B[q + (size_t) o * ldb]);
    if (acc) s += C[i + (size_t) o * ldc];
    C[i + (size_t) o * ldc] = s;
  }
};
}    // namespace

template <class DeviceType> void *PairMIRAPKokkos<DeviceType>::blas_handle()
{
#if MIRAP_VENDOR_BLAS == 1
  if constexpr (std::is_same<typename DeviceType::execution_space, Kokkos::Cuda>::value) {
    if (!blas) {
      cublasHandle_t h;
      if (cublasCreate(&h) != CUBLAS_STATUS_SUCCESS) error->one(FLERR, "mirap/kk: cublasCreate failed");
      cublasSetStream(h, Kokkos::Cuda().cuda_stream());
      blas = h;
    }
  }
#elif MIRAP_VENDOR_BLAS == 2
  if constexpr (std::is_same<typename DeviceType::execution_space, Kokkos::HIP>::value) {
    if (!blas) {
      rocblas_handle h;
      if (rocblas_create_handle(&h) != rocblas_status_success)
        error->one(FLERR, "mirap/kk: rocblas_create_handle failed");
      rocblas_set_stream(h, Kokkos::HIP().hip_stream());
      blas = h;
    }
  }
#endif
  return blas;
}

template <class DeviceType>
void PairMIRAPKokkos<DeviceType>::gemm(bool tb, int m, int n, int k, const MIRAP_FLOAT *A, int lda,
                                       const MIRAP_FLOAT *B, int ldb, MIRAP_FLOAT *C, int ldc, int beta)
{
#if MIRAP_VENDOR_BLAS == 1
  if constexpr (std::is_same<typename DeviceType::execution_space, Kokkos::Cuda>::value) {
    const MIRAP_FLOAT one = 1, zero = 0;
    const cublasOperation_t ob = tb ? CUBLAS_OP_T : CUBLAS_OP_N;
#ifdef MIRAP_DOUBLE
    const cublasStatus_t st = cublasDgemm((cublasHandle_t) blas_handle(), CUBLAS_OP_N, ob, m, n, k, &one, A, lda, B,
                                          ldb, beta ? &one : &zero, C, ldc);
#else
#ifdef MIRAP_G3X
    if (gemm3x == 1) {
      gemm3x = mirap_gemm3x::supported() ? 2 : 0;
      if (comm->me == 0)
        utils::logmesg(lmp, "mirap/kk: FP32 GEMMs {}\n",
                       gemm3x ? "as 3xTF32 on the tensor cores" : "with cuBLAS (3xTF32: Ampere, Ada, Hopper)");
    }
    if (gemm3x == 2) {
      if (!g3x) g3x = mirap_gemm3x::create();
      if (mirap_gemm3x::gemm((mirap_gemm3x::Cache *) g3x, tb, m, n, k, A, lda, B, ldb, C, ldc, beta != 0,
                             Kokkos::Cuda().cuda_stream()))
        return;
    }
#endif
    cublasStatus_t st;
    MirapGemmTuner::Plan *pl = nullptr;
    // (from the third force call: clocks up; C += A op(B) as cublasSgemm)
    if (beta)
      st = cublasSgemm((cublasHandle_t) blas_handle(), CUBLAS_OP_N, ob, m, n, k, &one, A, lda, B, ldb, &one, C, ldc);
    else if (gemm_tune && gemm_calls > 2 * n_layers) {
      if (!gemm_tuner) gemm_tuner = new MirapGemmTuner();
      bool fresh = false;
      cublasHandle_t hb = (cublasHandle_t) blas_handle();
      pl = ((MirapGemmTuner *) gemm_tuner)->plan(hb, Kokkos::Cuda().cuda_stream(), tb, m, n, k, A, lda, B, ldb, C, ldc,
                                                 fresh);
      if (pl && fresh && comm->me == 0)
        utils::logmesg(lmp, "mirap/kk: GEMM {} x {} x {} ({}): {}, {:.3f} ms (cublasSgemm {:.3f} ms)\n", m, n, k,
                       tb ? "A B^T" : "A B", pl->what, pl->ms, pl->ms0);
    }
    if (beta) {
    } else if (pl) {
      st = ((MirapGemmTuner *) gemm_tuner)->run((cublasHandle_t) blas_handle(), Kokkos::Cuda().cuda_stream(), *pl, tb,
                                                  m, n, k, A, lda, B, ldb, C, ldc);
      if (st != CUBLAS_STATUS_SUCCESS && pl->kind == 1) {    // (an algorithm not valid for this m)
        pl->kind = 0;
        pl->what = "cublasSgemm";
        st = cublasSgemm((cublasHandle_t) blas_handle(), CUBLAS_OP_N, ob, m, n, k, &one, A, lda, B, ldb, &zero, C, ldc);
      }
    } else
      st = cublasSgemm((cublasHandle_t) blas_handle(), CUBLAS_OP_N, ob, m, n, k, &one, A, lda, B, ldb, &zero, C, ldc);
#endif
    if (st != CUBLAS_STATUS_SUCCESS) error->one(FLERR, "mirap/kk: cuBLAS GEMM failed");
    return;
  }
#elif MIRAP_VENDOR_BLAS == 2
  if constexpr (std::is_same<typename DeviceType::execution_space, Kokkos::HIP>::value) {
    const MIRAP_FLOAT one = 1, zero = 0;
    const rocblas_operation ob = tb ? rocblas_operation_transpose : rocblas_operation_none;
#ifdef MIRAP_DOUBLE
    const rocblas_status st = rocblas_dgemm((rocblas_handle) blas_handle(), rocblas_operation_none, ob, m, n, k,
                                            &one, A, lda, B, ldb, beta ? &one : &zero, C, ldc);
#else
    const rocblas_status st = rocblas_sgemm((rocblas_handle) blas_handle(), rocblas_operation_none, ob, m, n, k,
                                            &one, A, lda, B, ldb, beta ? &one : &zero, C, ldc);
#endif
    if (st != rocblas_status_success) error->one(FLERR, "mirap/kk: rocBLAS GEMM failed");
    return;
  }
#endif
  Kokkos::parallel_for(Kokkos::MDRangePolicy<DeviceType, Kokkos::Rank<2>>({0, 0}, {m, n}),
                       MirapGemm{A, B, C, lda, ldb, ldc, k, tb, beta != 0});
}

template <class DeviceType> void PairMIRAPKokkos<DeviceType>::fitting_gemm(int inum)
{
  int hmax = 0;
  for (int n = 0; n < n_layers; n++) hmax = H[n] > hmax ? H[n] : hmax;
  t_float_2d_left *fa[4] = {&d_fa0, &d_fa1, &d_fa2, &d_fa3};
  t_float_2d_left *fd[4] = {&d_fd0, &d_fd1, &d_fd2, &d_fd3};
  // MIRAP_KK_FITROWS: the FP32 net in blocks of rows (atoms), its buffers one block
  // high (memory); default: all rows at once (one block)
  const int rows = (fit_rows > 0 && inum > fit_rows) ? fit_rows : inum;
  const int bcap = rows < inum ? (rows + 7) / 8 * 8 : cap_atoms;
  auto fit = [&](t_float_2d_left &v, int h) {
    if ((int) v.extent(0) != bcap || (int) v.extent(1) != h)
      v = t_float_2d_left(Kokkos::view_alloc(std::string("mirap:fit"), Kokkos::WithoutInitializing), bcap, h);
  };
  for (int n = 0; n < n_layers; n++) {
    fit(*fa[n], H[n]);
    if (n < n_layers - 1) fit(*fd[n], H[n]);   // silu'
  }
  fit(d_fb, hmax);
  const MIRAP_FLOAT *W[4] = {d_fit_w0.data(), d_fit_w1.data(), d_fit_w2.data(), d_fit_w3.data()};
  fit_rz_on = fit_rz;
  if (gemm_calls <= 2 * n_layers) gemm_calls += n_layers;
  // the specialised FP32 silu passes: widths in blocks of 8 neurons
  bool fs = fit_s && fit_rz_on;
  for (int n = 0; n < n_layers; n++) fs = fs && H[n] % 8 == 0;
  for (int r0 = 0; r0 < inum; r0 += rows) {
  // block of atoms r0 .. r0 + nb - 1: rows 0 .. nb - 1 of the buffers (fit_r0 = r0)
  const int nb = inum - r0 < rows ? inum - r0 : rows;
  const MIRAP_FLOAT *X = d_q.data() + r0;
  int ldx = (int) d_q.stride(1), in = Dfit;
  fit_r0 = r0;
  fit_inum = nb;
  const int npair = (nb + 1) / 2;
  for (int n = 0; n < n_layers; n++) {
    // fit_rz (silu): a hidden layer's GEMM output z goes to fd[n] and stays there;
    // TagMIRAPFitAct writes a to fa[n] only, TagMIRAPFitBack recomputes silu'(z + b)
    auto &out = fit_rz_on && n < n_layers - 1 ? *fd[n] : *fa[n];
    gemm(true, nb, H[n], in, X, ldx, W[n], H[n], out.data(), (int) out.stride(1));
    fl = n;
    if (fs && n == n_layers - 1)
      Kokkos::parallel_for(Kokkos::RangePolicy<DeviceType, TagMIRAPFitActS<true>>(0, npair), *this);
    else if (fs)
      Kokkos::parallel_for(Kokkos::RangePolicy<DeviceType, TagMIRAPFitActS<false>>(0, npair), *this);
    else
      Kokkos::parallel_for(Kokkos::RangePolicy<DeviceType, TagMIRAPFitAct>(0, nb), *this);
    X = fa[n]->data();
    ldx = (int) fa[n]->stride(1);
    in = H[n];
  }
  for (int n = n_layers - 1; n >= 1; n--) {
    gemm(false, nb, H[n - 1], H[n], fa[n]->data(), (int) fa[n]->stride(1), W[n], H[n], d_fb.data(),
         (int) d_fb.stride(1));
    fl = n - 1;
    if (fs) Kokkos::parallel_for(Kokkos::RangePolicy<DeviceType, TagMIRAPFitBackS>(0, npair), *this);
    else Kokkos::parallel_for(Kokkos::RangePolicy<DeviceType, TagMIRAPFitBack>(0, nb), *this);
  }
  gemm(false, nb, Dfit, H[0], fa[0]->data(), (int) fa[0]->stride(1), W[0], H[0], d_qbar.data() + r0,
       (int) d_qbar.stride(1));
  }
  fit_r0 = 0;
}

// bias + activation of layer fl; the last layer also gives the energy and the
// output adjoint w_out a'. fa[fl] keeps the activation a (the next GEMM's input;
// silu' goes to fd[fl]).
template <class DeviceType>
KOKKOS_INLINE_FUNCTION void PairMIRAPKokkos<DeviceType>::operator()(TagMIRAPFitAct, const int &ii) const
{
  const int out = H[fl];
  const bool last = fl == n_layers - 1;
  const auto &Bv = fl == 0 ? d_fit_b0 : fl == 1 ? d_fit_b1 : fl == 2 ? d_fit_b2 : d_fit_b3;
  const int ti = d_type_map(type(d_ilist(fit_r0 + ii)));
  const int bo = fl == 0 ? ti * out : 0;
  const auto &Z = fl == 0 ? d_fa0 : fl == 1 ? d_fa1 : fl == 2 ? d_fa2 : d_fa3;
  const auto &Zd = fl == 0 ? d_fd0 : fl == 1 ? d_fd1 : fl == 2 ? d_fd2 : d_fd3;
  MIRAP_FLOAT e = last ? d_e_ref(ti) : MIRAP_FLOAT(0);
  const bool rz = fit_rz_on && !last;     // z in Zd (fit_rz)
  // blocks of NB neurons, all loads before the stores: the column loads of a
  // block are in flight together (the stores may alias them for the compiler)
  constexpr int NB = 8;
  for (int o0 = 0; o0 < out; o0 += NB) {
    MIRAP_FLOAT zb[NB];
#pragma unroll
    for (int q = 0; q < NB; q++) {
      const int o = o0 + q < out ? o0 + q : out - 1;
      zb[q] = (rz ? Zd(ii, o) : Z(ii, o)) + Bv(bo + o);
    }
#pragma unroll
    for (int q = 0; q < NB; q++) {
      const int o = o0 + q;
      if (o >= out) break;
      const MIRAP_FLOAT z = zb[q];
      const MIRAP_FLOAT sg = MIRAP_FLOAT(1) / (MIRAP_FLOAT(1) + Kokkos::exp(-z));
      const MIRAP_FLOAT a = z * sg;
      const MIRAP_FLOAT da = sg * (MIRAP_FLOAT(1) + z * (MIRAP_FLOAT(1) - sg));
      if (last) {
        const MIRAP_FLOAT w = d_w_out(ti * out + o);
        e += a * w;
        Z(ii, o) = w * da;
      } else {
        Z(ii, o) = a;
        if (!rz) Zd(ii, o) = da;
      }
    }
  }
  if (last) d_ei(fit_r0 + ii) = e;
}

namespace {
// two values of consecutive atoms (one 64-bit access in the column-major FP32 buffers)
struct alignas(2 * sizeof(MIRAP_FLOAT)) mirap_p2 {
  MIRAP_FLOAT a, b;
};
// 8 consecutive values from a 16-byte aligned address (two 128-bit loads)
KOKKOS_FORCEINLINE_FUNCTION void mirap_ld8(const MIRAP_FLOAT *p, MIRAP_FLOAT *v)
{
  const LAMMPS_NS::mirap_v4 a = ((const LAMMPS_NS::mirap_v4 *) p)[0], b = ((const LAMMPS_NS::mirap_v4 *) p)[1];
  v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w;
  v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
}
// the logistic function 1 / (1 + e^-z) (IEEE exp and division)
KOKKOS_FORCEINLINE_FUNCTION MIRAP_FLOAT mirap_sigm(const MIRAP_FLOAT z)
{
  return MIRAP_FLOAT(1) / (MIRAP_FLOAT(1) + Kokkos::exp(-z));
}
}    // namespace

// silu, FP32 buffers in the fit_rz layout, atoms 2k and 2k + 1 per thread. A hidden
// layer: z (GEMM output) in fd[fl], a = silu(z + b) to fa[fl]; the last layer: z in fa[fl],
// replaced by w_out silu'(z + b), and the energy. The column stride (cap_atoms) is even, so
// the two atoms are one aligned 64-bit access; with an odd count the second atom of the
// last thread is row inum (inside the capacity, not read by the GEMMs)
template <class DeviceType>
template <bool LAST>
KOKKOS_INLINE_FUNCTION void PairMIRAPKokkos<DeviceType>::operator()(TagMIRAPFitActS<LAST>, const int &k) const
{
  const int i0 = 2 * k, out = H[fl];
  const bool two = i0 + 1 < fit_inum;
  const auto &Z = fl == 0 ? d_fa0 : fl == 1 ? d_fa1 : fl == 2 ? d_fa2 : d_fa3;
  const auto &Zd = fl == 0 ? d_fd0 : fl == 1 ? d_fd1 : fl == 2 ? d_fd2 : d_fd3;
  const auto &Bv = fl == 0 ? d_fit_b0 : fl == 1 ? d_fit_b1 : fl == 2 ? d_fit_b2 : d_fit_b3;
  const int t0 = d_type_map(type(d_ilist(fit_r0 + i0))), t1 = two ? d_type_map(type(d_ilist(fit_r0 + i0 + 1))) : t0;
  const size_t ld = Z.stride(1) / 2;
  const mirap_p2 *zin = (const mirap_p2 *) (LAST ? Z.data() : Zd.data()) + k;
  mirap_p2 *aout = (mirap_p2 *) Z.data() + k;
  const MIRAP_FLOAT *b0 = Bv.data() + (fl == 0 ? t0 * out : 0);
  const MIRAP_FLOAT *b1 = Bv.data() + (fl == 0 ? t1 * out : 0);
  const MIRAP_FLOAT *w0 = d_w_out.data() + t0 * out, *w1 = d_w_out.data() + t1 * out;
  MIRAP_FLOAT e0 = LAST ? d_e_ref(t0) : MIRAP_FLOAT(0), e1 = LAST ? d_e_ref(t1) : MIRAP_FLOAT(0);
  constexpr int NB = 8;
  for (int o0 = 0; o0 < out; o0 += NB) {
    MIRAP_FLOAT z0[NB], z1[NB], bb0[NB], bb1[NB];
    mirap_ld8(b0 + o0, bb0);
    mirap_ld8(b1 + o0, bb1);
#pragma unroll
    for (int q = 0; q < NB; q++) {
      const mirap_p2 v = zin[(size_t) (o0 + q) * ld];
      z0[q] = v.a + bb0[q];
      z1[q] = v.b + bb1[q];
    }
#pragma unroll
    for (int q = 0; q < NB; q++) {
      const int o = o0 + q;
      const MIRAP_FLOAT s0 = mirap_sigm(z0[q]), s1 = mirap_sigm(z1[q]);
      if constexpr (LAST) {
        const MIRAP_FLOAT wa = w0[o], wb = w1[o];
        e0 += z0[q] * s0 * wa;
        e1 += z1[q] * s1 * wb;
        aout[(size_t) o * ld] = mirap_p2{wa * (s0 * (MIRAP_FLOAT(1) + z0[q] * (MIRAP_FLOAT(1) - s0))),
                                         wb * (s1 * (MIRAP_FLOAT(1) + z1[q] * (MIRAP_FLOAT(1) - s1)))};
      } else {
        aout[(size_t) o * ld] = mirap_p2{z0[q] * s0, z1[q] * s1};
      }
    }
  }
  if constexpr (LAST) {
    d_ei(fit_r0 + i0) = e0;
    if (two) d_ei(fit_r0 + i0 + 1) = e1;
  }
}

// the adjoint through a hidden silu layer: g = (G W^T) silu'(z + b), z from fd[fl]
template <class DeviceType>
KOKKOS_INLINE_FUNCTION void PairMIRAPKokkos<DeviceType>::operator()(TagMIRAPFitBackS, const int &k) const
{
  const int i0 = 2 * k, out = H[fl];
  const bool two = i0 + 1 < fit_inum;
  const auto &A = fl == 0 ? d_fa0 : fl == 1 ? d_fa1 : fl == 2 ? d_fa2 : d_fa3;
  const auto &Ad = fl == 0 ? d_fd0 : fl == 1 ? d_fd1 : fl == 2 ? d_fd2 : d_fd3;
  const auto &Bv = fl == 0 ? d_fit_b0 : fl == 1 ? d_fit_b1 : fl == 2 ? d_fit_b2 : d_fit_b3;
  int bo0 = 0, bo1 = 0;
  if (fl == 0) {
    bo0 = d_type_map(type(d_ilist(fit_r0 + i0))) * out;
    bo1 = two ? d_type_map(type(d_ilist(fit_r0 + i0 + 1))) * out : bo0;
  }
  const MIRAP_FLOAT *b0 = Bv.data() + bo0, *b1 = Bv.data() + bo1;
  const size_t ld = A.stride(1) / 2, lb = d_fb.stride(1) / 2, lz = Ad.stride(1) / 2;
  const mirap_p2 *g = (const mirap_p2 *) d_fb.data() + k, *zp = (const mirap_p2 *) Ad.data() + k;
  mirap_p2 *ap = (mirap_p2 *) A.data() + k;
  constexpr int NB = 8;
  for (int o0 = 0; o0 < out; o0 += NB) {
    mirap_p2 gv[NB], zv[NB];
    MIRAP_FLOAT bb0[NB], bb1[NB];
    mirap_ld8(b0 + o0, bb0);
    mirap_ld8(b1 + o0, bb1);
#pragma unroll
    for (int q = 0; q < NB; q++) {
      gv[q] = g[(size_t) (o0 + q) * lb];
      zv[q] = zp[(size_t) (o0 + q) * lz];
    }
#pragma unroll
    for (int q = 0; q < NB; q++) {
      const int o = o0 + q;
      const MIRAP_FLOAT z0 = zv[q].a + bb0[q], z1 = zv[q].b + bb1[q];
      const MIRAP_FLOAT s0 = mirap_sigm(z0), s1 = mirap_sigm(z1);
      ap[(size_t) o * ld] = mirap_p2{gv[q].a * (s0 * (MIRAP_FLOAT(1) + z0 * (MIRAP_FLOAT(1) - s0))),
                                     gv[q].b * (s1 * (MIRAP_FLOAT(1) + z1 * (MIRAP_FLOAT(1) - s1)))};
    }
  }
}

// adjoint through layer fl's activation: G = (G_next W^T) a'
template <class DeviceType>
KOKKOS_INLINE_FUNCTION void PairMIRAPKokkos<DeviceType>::operator()(TagMIRAPFitBack, const int &ii) const
{
  constexpr int NB = 8;       // loads of a block of neurons before its stores (see FitAct)
  const int out = H[fl];
  const auto &A = fl == 0 ? d_fa0 : fl == 1 ? d_fa1 : fl == 2 ? d_fa2 : d_fa3;
  const auto &Ad = fl == 0 ? d_fd0 : fl == 1 ? d_fd1 : fl == 2 ? d_fd2 : d_fd3;
  if (fit_rz_on) {
    // silu'(z + b) from the stored GEMM output z (fit_rz)
    const auto &Bv = fl == 0 ? d_fit_b0 : fl == 1 ? d_fit_b1 : fl == 2 ? d_fit_b2 : d_fit_b3;
    const int bo = fl == 0 ? d_type_map(type(d_ilist(fit_r0 + ii))) * out : 0;
    for (int o0 = 0; o0 < out; o0 += NB) {
      MIRAP_FLOAT g[NB], z[NB];
#pragma unroll
      for (int q = 0; q < NB; q++) {
        const int o = o0 + q < out ? o0 + q : out - 1;
        g[q] = d_fb(ii, o);
        z[q] = Ad(ii, o) + Bv(bo + o);
      }
#pragma unroll
      for (int q = 0; q < NB; q++)
        if (o0 + q < out) {
          const MIRAP_FLOAT sg = MIRAP_FLOAT(1) / (MIRAP_FLOAT(1) + Kokkos::exp(-z[q]));
          A(ii, o0 + q) = g[q] * (sg * (MIRAP_FLOAT(1) + z[q] * (MIRAP_FLOAT(1) - sg)));
        }
    }
    return;
  }
  for (int o0 = 0; o0 < out; o0 += NB) {
    MIRAP_FLOAT g[NB], d[NB];
#pragma unroll
    for (int q = 0; q < NB; q++) {
      const int o = o0 + q < out ? o0 + q : out - 1;
      g[q] = d_fb(ii, o);
      d[q] = Ad(ii, o);
    }
#pragma unroll
    for (int q = 0; q < NB; q++)
      if (o0 + q < out) {
        A(ii, o0 + q) = g[q] * d[q];
      }
  }
}

/* ----------------------------------------------------------------------
   ZBL, as the model: on the angular pairs (r < rc_A of the pair) within the
   pair's outer switching radius, E_i += E_zbl(r_ij) / 2 per direction,
   F_i += g_ij, F_j -= g_ij. The pairs: the compact angular list of the
   descriptor (the full list's order); P: the packed positions of the fast path
------------------------------------------------------------------------- */

template <class DeviceType>
template <bool P>
KOKKOS_INLINE_FUNCTION void PairMIRAPKokkos<DeviceType>::operator()(TagMIRAPZbl<P>, const int &ii) const
{
  const int i = d_ilist(ii);
  int ti;
  KK_REAL xi, yi, zi;
  if constexpr (P) {
    const MIRAPPos<KK_REAL> pi = d_pos(i);
    ti = pi.t; xi = pi.x; yi = pi.y; zi = pi.z;
  } else {
    ti = d_type_map(type(i)); xi = x(i, 0); yi = x(i, 1); zi = x(i, 2);
  }
  MIRAP_FLOAT e = 0, fix = 0, fiy = 0, fiz = 0;
  const int na = d_na(ii);
  for (int jj = 0; jj < na; jj++) {
    const int j = d_nbr_a(ii, jj);
    int tj;
    MIRAP_FLOAT dx, dy, dz;
    if constexpr (P) {
      const MIRAPPos<KK_REAL> pj = d_pos(j);
      tj = pj.t; dx = pj.x - xi; dy = pj.y - yi; dz = pj.z - zi;
    } else {
      tj = d_type_map(type(j)); dx = x(j, 0) - xi; dy = x(j, 1) - yi; dz = x(j, 2) - zi;
    }
    const int p = ti * T + tj, o = 12 * p;
    const MIRAP_FLOAT r2 = dx * dx + dy * dy + dz * dz;
    const MIRAP_FLOAT rco = d_zbl(o + 3), rca = d_rc_a_pair(p);
    const MIRAP_FLOAT rmax = rco < rca ? rco : rca;
    if (r2 >= rmax * rmax) continue;
    const MIRAP_FLOAT r = Kokkos::sqrt(r2), ir = MIRAP_FLOAT(1) / r;
    const MIRAP_FLOAT zz = d_zbl(o), ainv = d_zbl(o + 1), rci = d_zbl(o + 2);
    const MIRAP_FLOAT xr = r * ainv;
    MIRAP_FLOAT phi = 0, dphi = 0;
    for (int k = 0; k < 4; k++) {
      const MIRAP_FLOAT b = d_zbl(o + 5 + 2 * k);
      const MIRAP_FLOAT ex = d_zbl(o + 4 + 2 * k) * Kokkos::exp(-b * xr);
      phi += ex;
      dphi -= b * ex;
    }
    dphi *= ainv;
    const MIRAP_FLOAT iw = MIRAP_FLOAT(1) / (rco - rci);
    MIRAP_FLOAT u = (r - rci) * iw;
    u = u < 0 ? MIRAP_FLOAT(0) : (u > 1 ? MIRAP_FLOAT(1) : u);
    const MIRAP_FLOAT fc = MIRAP_FLOAT(0.5) * Kokkos::cos(MIRAP_FLOAT(PI) * u) + MIRAP_FLOAT(0.5);
    const MIRAP_FLOAT dfc = MIRAP_FLOAT(-0.5 * PI) * Kokkos::sin(MIRAP_FLOAT(PI) * u) * iw;
    e +=MIRAP_FLOAT(0.5) * zz * phi * fc * ir;
    // dE_pair/dr, half of it per direction
    const MIRAP_FLOAT s = MIRAP_FLOAT(0.5) * zz * (dphi * fc + phi * dfc - phi * fc * ir) * ir * ir;
    const MIRAP_FLOAT gx = s * dx, gy = s * dy, gz = s * dz;
    fix += gx; fiy += gy; fiz += gz;
    fadd(j, 0, -gx);
    fadd(j, 1, -gy);
    fadd(j, 2, -gz);
    vpair(j, dx, dy, dz, gx, gy, gz);
  }
  d_ei(ii) += e;
  fadd(i, 0, fix);
  fadd(i, 1, fiy);
  fadd(i, 2, fiz);
}

namespace LAMMPS_NS {
template class PairMIRAPKokkos<LMPDeviceType>;
#ifdef LMP_KOKKOS_GPU
template class PairMIRAPKokkos<LMPHostType>;
#endif
}  // namespace LAMMPS_NS
