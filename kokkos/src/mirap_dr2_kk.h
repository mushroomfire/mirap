/* ----------------------------------------------------------------------
   Copyright 2025 Yongchao Wu
   This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
   If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

   The architecture-independent layer-1 readout of pair_style mirap/kk (the
   "dense readout"): one compiled pair of kernels for every MIRAP readout
   within the envelope (l_max <= 4, widths and probe ranks <= 32, the blocks
   of mirap.readout in their closed-form order). The model enters at run
   time as its shape (Shape: degrees, widths, probe ranks, the feature blocks)
   and the work lists of the warps; the per-degree Gaunt contractions
   (mirap_gaunt.h) depend on the degrees only.

   A team is 32 atoms (lane = atom) and P warps (on the host: one atom, the
   warps' work one after the other). Z (mixed moments and probes) lives in
   team scratch, [row][lane], channel-major: the 2l+1 orders of channel c of
   degree l are rows zx[l] + c (2l+1) + m (probes zp[l] + k (2l+1) + m), so a
   vector is a base address plus compile-time offsets. The mix and probe
   coefficients are staged once per team, rows padded to 4 (one broadcast
   4-wide load per 4 multiply-adds).
     forward:  X -> Z in place (mix), probes, features (tiles of a block)
     backward: as the forward up to the probes; then phases: the dE/dq of a
               run of features (slices of blocks) staged in scratch, every
               adjoint unit (l, channel) the run touches owned by one warp,
               which accumulates its share in registers and adds it to the
               adjoint rows (no atomics); then the probe and mix adjoints, the
               raw-moment and normaliser adjoints.
   The q^ = (q - mean) / std scaling of the features is applied on the store
   and on the load of dE/dq^ (a (scale, shift) pair per feature).
------------------------------------------------------------------------- */

#ifndef LMP_MIRAP_DR2_KK_H
#define LMP_MIRAP_DR2_KK_H

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <string>
#include <vector>

#include "mirap_model_kk.h"

namespace MIRAPKK_dr2 {

constexpr int P = 8;             // warps per team
constexpr int MAXBLK = 32, MAXPH = 48, MAXPC = 160, MAXTASK = 1024, WMAX = 32, LMAX = 4;
constexpr int SCH = 16;          // scalar channels per backward slice

enum { ROWS, PROWS, FEAT };
enum { T_SCALAR, T_NORM, T_GRAM, T_DIAG, T_TRI, T_DTRI, T_CPL };
enum { B_SCALAR, B_NORM, B_GRAM, B_DIAG, B_TRIPLE, B_DTRIPLE, B_CPL, I_SCALAR };   // (MirapBlock order)

struct alignas(16) Task {
  int x, y, z, w;
};
struct Blk {
  int kind, l1, l2, l3, type, f0, n;
};
struct Piece {
  int blk, lo, hi;
};
struct Phase {
  int f0, f1, pc0, pc1, off[P + 1];
};

// the readout's shape and the warps' work lists
struct Shape {
  int L = 0, KR = 0, W0 = 0, D = 0, T = 0;
  int W[5] = {0}, K[5] = {0}, ident[5] = {0}, zx[5] = {0}, zp[5] = {0};
  int sang = 0, Z = 0, fs0 = -1, fsa = -1, fsc = 0;
  // a message layer's readout (mp 1): the scalars are raw moments (columns 0 .. W0-1), the angular moments
  // start at column xcol = W0, one normaliser (column ncol) for both, no norm block. Layer 1: xcol 0,
  // ncol sang + 1 (the angular normaliser; the scalars' is column sang)
  int mp = 0, xcol = 0, ncol = 0;
  int nblk = 0;
  Blk blk[MAXBLK];
  // staged coefficients: forward M[l] rows c (W4), V[l] rows c (K4); backward also M^T[l] rows c2, V^T[l] rows k
  int W4[5] = {0}, K4[5] = {0}, cm[5] = {0}, cv[5] = {0}, cmt[5] = {0}, cvt[5] = {0}, ncoef_fwd = 0, ncoef = 0;
  int off[3][P + 1] = {{0}};
  int obmax = 0, nphase = 0, wide = 0;   // dE/dq staging rows, backward phases, the widest block slice
  int zb_global = 0;      // the backward's Z adjoints in the team's level-1 (global) scratch: short level-0 scratch
  int cs_global = 0;      // the mix and probe coefficients read from global memory, not staged (shorter still)
  Phase ph[MAXPH];
  Piece pc[MAXPC];
  int ntask = 0;
  Task task[MAXTASK];
};

}  // namespace MIRAPKK_dr2

#include "mirap_gaunt.h"

namespace MIRAPKK_dr2 {

/* ======================================================================
   host: the shape of a model's readout
====================================================================== */

namespace detail {
inline int tri(int n) { return n * (n + 1) / 2; }
inline int tet(int n) { return n * (n + 1) * (n + 2) / 6; }
inline int triu(int a, int b, int K) { return a * K - a * (a - 1) / 2 + (b - a); }
inline int sorted_id(int a, int b, int c)
{
  for (int t = 0; t < N_SORTED; t++)
    if (SORTED[t][0] == a && SORTED[t][1] == b && SORTED[t][2] == c) return t;
  return -1;
}
inline int ordered_id(int a, int b, int c)
{
  for (int t = 0; t < N_ORDERED; t++)
    if (ORDERED[t][0] == a && ORDERED[t][1] == b && ORDERED[t][2] == c) return t;
  return -1;
}
inline int gaunt_nnz(int a, int b, int c)
{
  int n = 0;
  for (int e = 0; e < N_GAUNT; e++) n += GAUNT[e].l1 == a && GAUNT[e].l2 == b && GAUNT[e].l3 == c;
  return n;
}
// the block's Gaunt coefficients are the compiled ones
inline bool same_gaunt(const MIRAPKK::MirapBlock &b)
{
  if ((int) b.nz_g.size() != gaunt_nnz(b.l1, b.l2, b.l3)) return false;
  for (size_t r = 0; r < b.nz_g.size(); r++) {
    bool found = false;
    for (int e = 0; e < N_GAUNT && !found; e++) {
      const GauntEntry &g = GAUNT[e];
      found = g.l1 == b.l1 && g.l2 == b.l2 && g.l3 == b.l3 && g.i == b.nz_i[r] && g.j == b.nz_j[r] &&
          g.k == b.nz_k[r] && std::fabs(g.g - b.nz_g[r]) <= 1e-6 * (1 + std::fabs(g.g));
    }
    if (!found) return false;
  }
  return true;
}
// entries of a triple block with probe a in the first slot, in order
inline int tri_count(const int *t, const int *K, int a)
{
  int n = 0;
  for (int b = (t[0] == t[1] ? a : 0); b < K[1]; b++) n += K[2] - (t[1] == t[2] ? b : 0);
  return n;
}
// greedy longest-first onto the least loaded warp; returns the warps' items in order and their offsets
template <class ITEM>
void lpt(std::vector<std::pair<std::vector<ITEM>, double>> &items, std::vector<ITEM> &flat, int *off, double *maxload)
{
  std::stable_sort(items.begin(), items.end(), [](const auto &x, const auto &y) { return x.second > y.second; });
  std::vector<double> load(P, 0.0);
  std::vector<std::vector<ITEM>> wt(P);
  for (auto &it : items) {
    const int w = (int) (std::min_element(load.begin(), load.end()) - load.begin());
    wt[w].insert(wt[w].end(), it.first.begin(), it.first.end());
    load[w] += it.second;
  }
  off[0] = (int) flat.size();
  for (int w = 0; w < P; w++) {
    flat.insert(flat.end(), wt[w].begin(), wt[w].end());
    off[w + 1] = (int) flat.size();
  }
  if (maxload) *maxload = *std::max_element(load.begin(), load.end());
}
}  // namespace detail

// The shape and the work lists of the layer-1 readout of m for T element types
// (the scalar features' type rows), or of a message layer's readout (mp);
// obmax_cap: the most dE/dq rows the backward may stage (scratch). false,
// with the reason, outside the envelope.
inline bool build(const MIRAPKK::MirapProgram &m, int T, int KR, int obmax_cap, Shape &S, std::string &why,
                  bool mp = false)
{
  using namespace detail;
  using MB = MIRAPKK::MirapBlock;
  S = Shape();
  if (m.L < 1 || m.L > LMAX) return why = "l_max " + std::to_string(m.L) + " (1 to 4)", false;
  S.mp = mp;
  S.L = m.L;
  S.KR = KR;
  S.W0 = m.W[0];
  S.D = m.D;
  S.T = T;
  for (int l = 1; l <= m.L; l++) {
    if (m.W[l] > WMAX || m.K[l] > WMAX) return why = "widths and probe ranks of degrees >= 1 up to 32", false;
    S.W[l] = m.W[l];
    S.K[l] = m.K[l];
    S.ident[l] = m.probe_identity[l];
  }
  // Z rows (channel-major): the mixed moments, then the probes of the degrees with a probe matrix
  int z = 0;
  for (int l = 1; l <= m.L; l++) {
    S.zx[l] = z;
    z += (2 * l + 1) * m.W[l];
  }
  S.sang = z;
  if (S.sang != m.S_ang) return why = "angular moments", false;
  for (int l = 1; l <= m.L; l++)
    if (m.ang_off[l] != S.zx[l]) return why = "the angular moment layout", false;
  S.xcol = mp ? m.W[0] : 0;
  S.ncol = mp ? m.W[0] + S.sang : S.sang + 1;
  for (int l = 1; l <= m.L; l++) {
    if (S.ident[l]) S.zp[l] = S.zx[l];
    else {
      S.zp[l] = z;
      z += (2 * l + 1) * m.K[l];
    }
  }
  S.Z = z;
  S.fs0 = m.f_s0;
  S.fsa = m.f_sa;
  if ((int) m.blocks.size() > MAXBLK) return why = "more than 32 feature blocks", false;
  S.nblk = (int) m.blocks.size();
  for (int b = 0; b < S.nblk; b++) {
    const MB &mb = m.blocks[b];
    Blk &k = S.blk[b];
    k.kind = mb.kind;
    k.l1 = mb.l1;
    k.l2 = mb.l2;
    k.l3 = mb.l3;
    k.f0 = mb.f0;
    k.n = mb.n;
    k.type = 0;
    if (!mb.regular) return why = "a feature block not in the closed-form order", false;
    if (mp && mb.kind == MB::NORM) return why = "a norm block in a message readout", false;
    if (mb.kind == MB::SCALAR) {
      if (b != 0 || mb.f0 != 0 || mb.n != m.W[0]) return why = "the scalar block", false;
      S.fsc = 0;
    } else if (mb.kind == MB::TRIPLE || mb.kind == MB::DIAG_TRIPLE) {
      k.type = sorted_id(mb.l1, mb.l2, mb.l3);
      if (k.type < 0) return why = "a triple of unsorted or uncoupled degrees", false;
      if (!same_gaunt(mb)) return why = "Gaunt coefficients of a triple block", false;
    } else if (mb.kind == MB::COUPLING) {
      k.type = ordered_id(mb.l1, mb.l2, mb.l3);
      if (k.type < 0) return why = "a coupling of uncoupled degrees", false;
      if (!same_gaunt(mb)) return why = "Gaunt coefficients of a coupling block", false;
    }
  }
  auto d = [](int l) { return 2 * l + 1; };
  auto nnz = [](const Blk &k) { return gaunt_nnz(k.l1, k.l2, k.l3); };
  std::vector<Task> tasks;
  auto task = [](int x, int y, int z_, int w) { Task t; t.x = x; t.y = y; t.z = z_; t.w = w; return t; };
  // ---- forward: mix rows, probe rows, feature tiles
  {
    std::vector<std::pair<std::vector<Task>, double>> rows, prows, feat;
    for (int l = 1; l <= m.L; l++)
      for (int mm = 0; mm < d(l); mm++) {
        rows.push_back({{task(l, mm, 0, 0)}, double(m.W[l] * m.W[l] + 2 * m.W[l])});
        if (!S.ident[l]) prows.push_back({{task(l, mm, 0, 0)}, double(m.W[l] * m.K[l] + m.K[l])});
      }
    for (int b = 0; b < S.nblk; b++) {
      const Blk &k = S.blk[b];
      const int t3[3] = {k.l1, k.l2, k.l3}, K3[3] = {S.K[k.l1], S.K[k.l2], S.K[k.l3]};
      switch (k.kind) {
        case B_SCALAR:
          for (int c0 = 0; c0 < k.n; c0 += 8)
            feat.push_back({{task(T_SCALAR, c0, std::min(c0 + 8, k.n), 0)}, mp ? 16.0 : double(T * KR * 12)});
          break;
        case B_NORM: feat.push_back({{task(T_NORM, 0, 0, 0)}, 4.0}); break;
        case B_GRAM: {
          const int ti = k.l1 <= 2 ? 4 : 2;
          for (int ci = 0; ci < k.n; ci += ti)
            for (int cj = ci - ci % 4; cj < k.n; cj += 4)
              feat.push_back({{task(T_GRAM, b, ci, cj)}, double(ti * 4 * d(k.l1) + 4 * d(k.l1))});
        } break;
        case B_DIAG:
          for (int c0 = 0; c0 < k.n; c0 += 8)
            feat.push_back({{task(T_DIAG, b, c0, std::min(c0 + 8, k.n))}, double(16 * d(k.l1))});
          break;
        case B_TRIPLE:
        case B_CPL:
          for (int a = 0; a < K3[0]; a++) {
            std::vector<int> bs;
            for (int bb = (k.l1 == k.l2 ? a : 0); bb < K3[1]; bb++) bs.push_back(bb);
            for (size_t i = 0; i < bs.size(); i += 4) {
              const int b0 = bs[i], b1 = bs[std::min(i + 4, bs.size()) - 1] + 1;
              double cost;
              if (k.kind == B_TRIPLE) {
                int nc = 0;
                for (int bb = b0; bb < b1; bb++) nc += K3[2] - (k.l2 == k.l3 ? bb : 0);
                cost = (b1 - b0) * (nnz(k) + d(k.l2)) + nc * (2 * d(k.l3) + 4) + d(k.l1);
              } else
                cost = (b1 - b0) * (nnz(k) + d(k.l2) + 2 * d(k.l3)) + d(k.l1);
              feat.push_back({{task(k.kind == B_TRIPLE ? T_TRI : T_CPL, b, a, b0 | (b1 << 16))}, cost});
            }
          }
          (void) t3;
          break;
        case B_DTRIPLE:
          for (int c0 = 0; c0 < k.n; c0 += 4) {
            const int c1 = std::min(c0 + 4, k.n);
            feat.push_back({{task(T_DTRI, b, c0, c1)}, double((c1 - c0) * (nnz(k) + 3 * (d(k.l1) + d(k.l2) + d(k.l3))))});
          }
          break;
      }
    }
    lpt(rows, tasks, S.off[ROWS], nullptr);
    lpt(prows, tasks, S.off[PROWS], nullptr);
    lpt(feat, tasks, S.off[FEAT], nullptr);
  }
  // ---- backward phases: consecutive slices of the blocks (outer index: Gram row, probe a, channel) whose
  // dE/dq fit the staging rows; per phase one item per (piece, adjoint unit), every item of a unit on the
  // unit's warp
  struct Slice { int blk, lo, hi, cnt; };
  std::vector<Slice> sl;
  for (int b = 0; b < S.nblk; b++) {
    const Blk &k = S.blk[b];
    const int t3[3] = {k.l1, k.l2, k.l3}, K3[3] = {S.K[k.l1], S.K[k.l2], S.K[k.l3]};
    switch (k.kind) {
      case B_SCALAR:          // channels in slices of SCH (a wide scalar block over several phases)
        for (int c = 0; c < k.n; c += SCH) sl.push_back({b, c, std::min(c + SCH, k.n), std::min(c + SCH, k.n) - c});
        break;
      case B_NORM: sl.push_back({b, 0, 1, 2}); break;
      case B_GRAM: for (int r = 0; r < k.n; r++) sl.push_back({b, r, r + 1, k.n - r}); break;
      case B_DIAG:
      case B_DTRIPLE: for (int c = 0; c < k.n; c++) sl.push_back({b, c, c + 1, 1}); break;
      case B_TRIPLE: for (int a = 0; a < K3[0]; a++) sl.push_back({b, a, a + 1, tri_count(t3, K3, a)}); break;
      case B_CPL:
        for (int a = 0; a < K3[0]; a++) sl.push_back({b, a, a + 1, K3[1] - (k.l1 == k.l2 ? a : 0)});
        break;
    }
  }
  int obmax = 0;
  for (auto &s : sl) obmax = std::max(obmax, s.cnt);
  S.wide = obmax;
  if (obmax > obmax_cap) return why = "a block slice wider than the dE/dq staging rows", false;
  obmax = std::max(obmax, std::min(obmax_cap, 128));
  S.obmax = obmax;
  struct PhaseH { int f0, f1; std::vector<Piece> pcs; };
  std::vector<PhaseH> phs;
  int fat = 0;
  for (auto &s : sl) {
    if (phs.empty() || phs.back().f1 - phs.back().f0 + s.cnt > obmax) phs.push_back({fat, fat, {}});
    auto &pcs = phs.back().pcs;
    if (!pcs.empty() && pcs.back().blk == s.blk && pcs.back().hi == s.lo) pcs.back().hi = s.hi;
    else pcs.push_back({s.blk, s.lo, s.hi});
    phs.back().f1 += s.cnt;
    fat += s.cnt;
  }
  if (fat != S.D) return why = "the feature count of the blocks", false;
  if ((int) phs.size() > MAXPH) return why = "more than 48 backward phases", false;
  S.nphase = (int) phs.size();
  int npc = 0;
  for (int p = 0; p < S.nphase; p++) {
    Phase &ph = S.ph[p];
    ph.f0 = phs[p].f0;
    ph.f1 = phs[p].f1;
    ph.pc0 = npc;
    // units touched: key (l, e, probe) -> (cost, items)
    std::vector<std::pair<std::vector<int>, std::pair<double, std::vector<Task>>>> units;
    auto add = [&](int l, int e, int probe, double cost, int kind, int piece) {
      for (auto &u : units)
        if (u.first[0] == l && u.first[1] == e && u.first[2] == probe) {
          u.second.first += cost;
          if (u.second.second.empty() || u.second.second.back().y != piece)
            u.second.second.push_back(task(kind, piece, e, l | (probe << 4)));
          return;
        }
      units.push_back({{l, e, probe}, {cost, {task(kind, piece, e, l | (probe << 4))}}});
    };
    int q_scalar = -1;    // the phase's piece of scalar channels (consecutive slices merge into one)
    for (int q = 0; q < (int) phs[p].pcs.size(); q++) {
      if (npc >= MAXPC) return why = "more than 160 backward pieces", false;
      const Piece pcq = phs[p].pcs[q];
      S.pc[npc++] = pcq;
      const Blk &k = S.blk[pcq.blk];
      const int t3[3] = {k.l1, k.l2, k.l3}, K3[3] = {S.K[k.l1], S.K[k.l2], S.K[k.l3]};
      switch (k.kind) {
        case B_SCALAR: q_scalar = q; break;
        case B_GRAM:
          for (int c = pcq.lo; c < k.n; c++) add(k.l1, c, 0, (pcq.hi - pcq.lo) * (2.0 * d(k.l1) + 3), B_GRAM, q);
          break;
        case B_DIAG: for (int c = pcq.lo; c < pcq.hi; c++) add(k.l1, c, 0, 2.0 * d(k.l1), B_DIAG, q); break;
        case B_DTRIPLE:
          for (int c = pcq.lo; c < pcq.hi; c++)
            for (int s = 0; s < 3; s++) {
              bool dup = false;
              for (int s2 = 0; s2 < s; s2++) dup = dup || t3[s2] == t3[s];
              if (!dup) add(t3[s], c, 0, nnz(k) + 3.0 * d(t3[s]), B_DTRIPLE, q);
            }
          break;
        case B_TRIPLE:
        case B_CPL:
          for (int a = pcq.lo; a < pcq.hi; a++)
            for (int bb = (k.l1 == k.l2 ? a : 0); bb < K3[1]; bb++) {
              const int c0 = k.kind == B_TRIPLE ? (k.l2 == k.l3 ? bb : 0) : 0;
              const int c1 = k.kind == B_TRIPLE ? K3[2] : 1;
              for (int c = c0; c < c1; c++) {
                const int e3[3] = {a, bb, c};
                for (int s = 0; s < (k.kind == B_TRIPLE ? 3 : 2); s++) {
                  const int l = t3[s];
                  add(l, e3[s], S.ident[l] ? 0 : 1, k.kind == B_TRIPLE ? 2.0 * d(k.l3) + 6 : nnz(k) + 8.0,
                      k.kind, q);
                }
              }
            }
          break;
      }
    }
    ph.pc1 = npc;
    std::vector<std::pair<std::vector<Task>, double>> items;
    for (auto &u : units) items.push_back({u.second.second, u.second.first + 2 * d(u.first[0])});
    if (q_scalar >= 0) {  // the type-sum rows (a message layer: the piece's channels) in at most 32 items
      const Piece &ps = phs[p].pcs[q_scalar];
      const int rb = mp ? ps.lo : 0, re = mp ? ps.hi : T * KR, nr = re - rb, ch = std::max(3, (nr + 31) / 32);
      for (int r0 = rb; r0 < re; r0 += ch)
        items.push_back({{task(I_SCALAR, r0, std::min(r0 + ch, re), q_scalar)},
                         (mp ? 4.0 : 4.0 * (ps.hi - ps.lo)) * (std::min(r0 + ch, re) - r0)});
    }
    lpt(items, tasks, ph.off, nullptr);
  }
  if ((int) tasks.size() > MAXTASK) return why = "more than 1024 work items", false;
  S.ntask = (int) tasks.size();
  for (int t = 0; t < S.ntask; t++) S.task[t] = tasks[t];
  // the staged coefficients
  int s = 0;
  for (int l = 1; l <= S.L; l++) {
    S.W4[l] = (S.W[l] + 3) & ~3;
    S.K4[l] = (S.K[l] + 3) & ~3;
    S.cm[l] = s;
    s += S.W[l] * S.W4[l];
  }
  for (int l = 1; l <= S.L; l++) {
    S.cv[l] = s;
    if (!S.ident[l]) s += S.W[l] * S.K4[l];
  }
  S.ncoef_fwd = s;
  for (int l = 1; l <= S.L; l++) {
    S.cmt[l] = s;
    s += S.W[l] * S.W4[l];
  }
  for (int l = 1; l <= S.L; l++) {
    S.cvt[l] = s;
    if (!S.ident[l]) s += S.K[l] * S.W4[l];
  }
  S.ncoef = s;
  return true;
}

// the mix and probe coefficients of m in the staged layout of S
inline std::vector<double> coef_layout(const Shape &S, const MIRAPKK::MirapProgram &m)
{
  std::vector<double> c(S.ncoef, 0.0);
  for (int l = 1; l <= S.L; l++) {
    const int W = S.W[l], W4 = S.W4[l], K = S.K[l], K4 = S.K4[l];
    const double *mx = m.mix.data() + m.mix_off[l];
    for (int r = 0; r < W; r++)
      for (int q = 0; q < W; q++) {
        c[S.cm[l] + r * W4 + q] = mx[r * W + q];
        c[S.cmt[l] + r * W4 + q] = mx[q * W + r];
      }
    if (S.ident[l]) continue;
    const double *pr = m.probe.data() + m.probe_off[l];
    for (int r = 0; r < W; r++)
      for (int k = 0; k < K; k++) {
        c[S.cv[l] + r * K4 + k] = pr[r * K + k];
        c[S.cvt[l] + k * W4 + r] = pr[r * K + k];
      }
  }
  return c;
}

// team scratch (elements of the floating-point type) for A atoms per team (host and device)
KOKKOS_INLINE_FUNCTION size_t scratch_elems(const Shape &S, bool bwd, int A)
{
  const size_t nc = S.cs_global ? 0 : (size_t) (bwd ? S.ncoef : S.ncoef_fwd);
  return bwd ? nc + (size_t) A * ((S.zb_global ? 1 : 2) * S.Z + 2 + S.obmax) : nc + (size_t) A * S.Z;
}
// the backward's level-1 scratch (the Z adjoints when zb_global)
KOKKOS_INLINE_FUNCTION size_t scratch1_elems(const Shape &S, int A) { return S.zb_global ? (size_t) A * S.Z : 0; }

/* ======================================================================
   device
====================================================================== */

KOKKOS_INLINE_FUNCTION int tri(int n) { return n * (n + 1) / 2; }
KOKKOS_INLINE_FUNCTION int tet(int n) { return n * (n + 1) * (n + 2) / 6; }
KOKKOS_INLINE_FUNCTION int triu(int a, int b, int K) { return a * K - a * (a - 1) / 2 + (b - a); }

// a triple block: the index of entry (a, b, c_first(b)); the entries (a, b, c >= c_first) follow one by one,
// and r0(a, b + 1) = r0(a, b) + step(b)
template <int A, int B, int C> KOKKOS_INLINE_FUNCTION int tri_r0(int K1, int K2, int K3, int a, int b)
{
  if (A == B && B == C) return tet(K1) - tet(K1 - a) + (b - a) * K1 - (b * (b - 1) / 2 - a * (a - 1) / 2);
  if (A == B) return triu(a, b, K1) * K3;
  if (B == C) return a * tri(K2) + triu(b, b, K2);
  return (a * K2 + b) * K3;
}
template <int B, int C> KOKKOS_INLINE_FUNCTION int tri_step(int K2, int K3, int b) { return B == C ? K2 - b : K3; }
template <int B, int C> KOKKOS_INLINE_FUNCTION int cfirst(int b) { return B == C ? b : 0; }
// sqrt of the orbit size of (a, b, c)
template <int A, int B, int C> KOKKOS_INLINE_FUNCTION MIRAP_FLOAT tri_sc(int a, int b, int c)
{
  if (A == B && B == C)
    return (a < b && b < c) ? MIRAP_FLOAT(2.4494897427831781)
                            : ((a == b && b == c) ? MIRAP_FLOAT(1) : MIRAP_FLOAT(1.7320508075688772));
  if (A == B) return a == b ? MIRAP_FLOAT(1) : MIRAP_FLOAT(1.4142135623730951);
  if (B == C) return b == c ? MIRAP_FLOAT(1) : MIRAP_FLOAT(1.4142135623730951);
  return MIRAP_FLOAT(1);
}

struct alignas(4 * sizeof(MIRAP_FLOAT)) v4 {
  MIRAP_FLOAT x, y, z, w;
};

// a column (this lane's atom) of rows in team scratch: row r at p[r * A]
template <int A> struct Col {
  MIRAP_FLOAT *p;
  KOKKOS_INLINE_FUNCTION MIRAP_FLOAT &operator()(int r) const { return p[r * A]; }
};

template <int L, int A> KOKKOS_INLINE_FUNCTION void vec(const MIRAP_FLOAT *p, MIRAP_FLOAT *x)
{
#pragma unroll
  for (int m = 0; m < 2 * L + 1; m++) x[m] = p[m * A];
}

// out[j] = (RES ? in[j] : 0) + (ACC ? out[j] : 0) + sum_{c < nin} in[c] B[c ld + j], j < nout <= 4 NC; in / out:
// channel c of an order row of degree L (stride 2L+1 rows; in == out allowed), B staged, rows of ld elements
template <int L, int A, int NC, bool RES, bool ACC>
KOKKOS_INLINE_FUNCTION void rowmat_n(const MIRAP_FLOAT *in, int nin, MIRAP_FLOAT *out, int nout, const MIRAP_FLOAT *B,
                                     int ld)
{
  constexpr int st = (2 * L + 1) * A;
  MIRAP_FLOAT a[4 * NC];
#pragma unroll
  for (int j = 0; j < 4 * NC; j++) a[j] = 0;
#pragma unroll 2
  for (int c = 0; c < nin; c++) {
    const MIRAP_FLOAT x = in[c * st];
    const v4 *br = reinterpret_cast<const v4 *>(B + c * ld);
#pragma unroll
    for (int j = 0; j < NC; j++) {
      const v4 b = br[j];
      a[4 * j] += x * b.x;
      a[4 * j + 1] += x * b.y;
      a[4 * j + 2] += x * b.z;
      a[4 * j + 3] += x * b.w;
    }
  }
#pragma unroll
  for (int j = 0; j < 4 * NC; j++)
    if (j < 4 * NC - 4 || j < nout) {
      MIRAP_FLOAT v = a[j];
      if (RES) v += in[j * st];
      if (ACC) v += out[j * st];
      out[j * st] = v;
    }
}
template <int L, int A, bool RES, bool ACC>
KOKKOS_INLINE_FUNCTION void rowmat_l(const MIRAP_FLOAT *in, int nin, MIRAP_FLOAT *out, int nout, const MIRAP_FLOAT *B,
                                     int ld)
{
  switch ((nout + 3) >> 2) {
    case 1: rowmat_n<L, A, 1, RES, ACC>(in, nin, out, nout, B, ld); break;
    case 2: rowmat_n<L, A, 2, RES, ACC>(in, nin, out, nout, B, ld); break;
    case 3: rowmat_n<L, A, 3, RES, ACC>(in, nin, out, nout, B, ld); break;
    case 4: rowmat_n<L, A, 4, RES, ACC>(in, nin, out, nout, B, ld); break;
    case 5: rowmat_n<L, A, 5, RES, ACC>(in, nin, out, nout, B, ld); break;
    case 6: rowmat_n<L, A, 6, RES, ACC>(in, nin, out, nout, B, ld); break;
    case 7: rowmat_n<L, A, 7, RES, ACC>(in, nin, out, nout, B, ld); break;
    case 8: rowmat_n<L, A, 8, RES, ACC>(in, nin, out, nout, B, ld); break;
  }
}
template <int A, bool RES, bool ACC>
KOKKOS_INLINE_FUNCTION void rowmat(int l, const MIRAP_FLOAT *in, int nin, MIRAP_FLOAT *out, int nout,
                                   const MIRAP_FLOAT *B, int ld)
{
  switch (l) {
    case 1: rowmat_l<1, A, RES, ACC>(in, nin, out, nout, B, ld); break;
    case 2: rowmat_l<2, A, RES, ACC>(in, nin, out, nout, B, ld); break;
    case 3: rowmat_l<3, A, RES, ACC>(in, nin, out, nout, B, ld); break;
    case 4: rowmat_l<4, A, RES, ACC>(in, nin, out, nout, B, ld); break;
  }
}

/* ----------------------------------------------------------------------
   the kernels: Readout<DeviceType> holds the shape and the views; the
   pair style fills them and launches TagFwd / TagBwd teams
------------------------------------------------------------------------- */

struct TagFwd {};
struct TagBwd {};

template <class DeviceType> struct Readout {
  typedef Kokkos::View<const MIRAP_FLOAT *, DeviceType, Kokkos::MemoryTraits<Kokkos::RandomAccess>> fv;
  typedef Kokkos::View<const int *, DeviceType, Kokkos::MemoryTraits<Kokkos::RandomAccess>> iv;
  typedef Kokkos::View<MIRAP_FLOAT **, Kokkos::LayoutLeft, DeviceType> f2;
  typedef typename Kokkos::TeamPolicy<DeviceType>::member_type team_member;
  static constexpr bool gpu =
      !Kokkos::SpaceAccessibility<Kokkos::HostSpace, typename DeviceType::memory_space>::accessible;
  static constexpr int A = gpu ? 32 : 1;      // atoms per team (lanes)

  Shape S;
  f2 raw, q, qbar, abar;                        // [ii][k], LayoutLeft
  fv coef_rad, coef, ss;                        // radial coefficients; staged layout; (scale, shift) per feature
  iv ilist, type, type_map;
  fv lin;                                       // the readout's linear term v (T x lin_ld; empty: none)
  int lin_ld = 0, lin_off = 0;                  // its row length, the first column of these features
  int n = 0;                                    // atoms of the step

  /* -------------------------------------------------------------- shared */

  // the team's atoms: lane, list index, writes allowed
  struct Lane {
    int lane, warp, ii;
    bool own;
  };
  KOKKOS_INLINE_FUNCTION Lane lane_of(const team_member &team) const
  {
    Lane r;
    const int tr = team.team_rank();
    r.lane = tr % A;
    r.warp = tr / A;
    const int iraw = team.league_rank() * A + r.lane;
    r.ii = iraw < n ? iraw : n - 1;
    r.own = iraw < n;
    return r;
  }
  KOKKOS_INLINE_FUNCTION MIRAP_FLOAT raw_at(int ii, int k) const { return raw(ii, k); }

  // staged coefficients, X (normalised, raw order (m, c)) into Z (channel-major), the mix in place, the probes
  template <int L>
  KOKKOS_INLINE_FUNCTION void load_degree(MIRAP_FLOAT *zs, int ii, int w0, int w1, MIRAP_FLOAT ia) const
  {
    constexpr int dl = 2 * L + 1;
    const int W = S.W[L], zx = S.zx[L];
    for (int w = w0; w < w1; w++)
      for (int e = w; e < dl * W; e += P) {
        const int c = e / dl, mm = e - c * dl;
        zs[(zx + e) * A] = raw(ii, S.xcol + zx + mm * W + c) * ia;
      }
  }
  // the coefficients: staged in team scratch at sc, or (cs_global) read from global memory
  KOKKOS_INLINE_FUNCTION const MIRAP_FLOAT *coefs(MIRAP_FLOAT *sc) const { return S.cs_global ? coef.data() : sc; }
  KOKKOS_INLINE_FUNCTION void front(const team_member &team, MIRAP_FLOAT *sc, const MIRAP_FLOAT *cs, MIRAP_FLOAT *zs,
                                    int ii, int w0, int w1, MIRAP_FLOAT ia, bool bwd) const
  {
    const int nc = S.cs_global ? 0 : bwd ? S.ncoef : S.ncoef_fwd;
    for (int e = team.team_rank(); e < nc; e += team.team_size()) sc[e] = coef(e);
    load_degree<1>(zs, ii, w0, w1, ia);
    if (S.L >= 2) load_degree<2>(zs, ii, w0, w1, ia);
    if (S.L >= 3) load_degree<3>(zs, ii, w0, w1, ia);
    if (S.L >= 4) load_degree<4>(zs, ii, w0, w1, ia);
    team.team_barrier();
    for (int w = w0; w < w1; w++)
      for (int t = S.off[ROWS][w]; t < S.off[ROWS][w + 1]; t++) {
        const Task tk = S.task[t];
        const int l = tk.x, W = S.W[l];
        MIRAP_FLOAT *row = zs + (S.zx[l] + tk.y) * A;
        rowmat<A, true, false>(l, row, W, row, W, cs + S.cm[l], S.W4[l]);
      }
    team.team_barrier();
    for (int w = w0; w < w1; w++)
      for (int t = S.off[PROWS][w]; t < S.off[PROWS][w + 1]; t++) {
        const Task tk = S.task[t];
        const int l = tk.x;
        rowmat<A, false, false>(l, zs + (S.zx[l] + tk.y) * A, S.W[l], zs + (S.zp[l] + tk.y) * A, S.K[l],
                                cs + S.cv[l], S.K4[l]);
      }
    team.team_barrier();
  }

  /* ------------------------------------------------------------- forward */

  KOKKOS_INLINE_FUNCTION void store(int ii, bool own, int f, MIRAP_FLOAT v) const
  {
    if (own) q(ii, f) = v * ss(2 * f) + ss(2 * f + 1);
  }

  template <int l, int TI>
  KOKKOS_INLINE_FUNCTION void gram_tile(const MIRAP_FLOAT *zs, int ii, bool own, const Blk &bk, int ci, int cj) const
  {
    constexpr int dl = 2 * l + 1;
    const int W = S.W[l];
    const MIRAP_FLOAT *pu = zs + (S.zx[l] + ci * dl) * A, *pv = zs + (S.zx[l] + cj * dl) * A;
    MIRAP_FLOAT u[TI][dl], v[4][dl];
#pragma unroll
    for (int i = 0; i < TI; i++)
#pragma unroll
      for (int m = 0; m < dl; m++) u[i][m] = ci + i < W ? pu[(i * dl + m) * A] : MIRAP_FLOAT(0);
#pragma unroll
    for (int j = 0; j < 4; j++)
#pragma unroll
      for (int m = 0; m < dl; m++) v[j][m] = cj + j < W ? pv[(j * dl + m) * A] : MIRAP_FLOAT(0);
#pragma unroll
    for (int i = 0; i < TI; i++) {
      const int c = ci + i, f = bk.f0 + triu(c, cj, W);
#pragma unroll
      for (int j = 0; j < 4; j++) {
        const int c2 = cj + j;
        if (c < W && c2 < W && c <= c2) {
          MIRAP_FLOAT s = 0;
#pragma unroll
          for (int m = 0; m < dl; m++) s += u[i][m] * v[j][m];
          store(ii, own, f + j, c == c2 ? s : s * MIRAP_FLOAT(1.4142135623730951));
        }
      }
    }
  }

  template <int T1, int T2, int T3>
  KOKKOS_INLINE_FUNCTION void tri_fwd(const MIRAP_FLOAT *zs, int ii, bool own, const Blk &bk, int a, int b0,
                                      int b1) const
  {
    constexpr int d1 = 2 * T1 + 1, d2 = 2 * T2 + 1, d3 = 2 * T3 + 1;
    const int K1 = S.K[T1], K2 = S.K[T2], K3 = S.K[T3];
    MIRAP_FLOAT x1[d1];
    vec<T1, A>(zs + (S.zp[T1] + a * d1) * A, x1);
    const MIRAP_FLOAT *p2 = zs + (S.zp[T2] + b0 * d2) * A, *p3 = zs + S.zp[T3] * A;
    int f = bk.f0 + tri_r0<T1, T2, T3>(K1, K2, K3, a, b0);
    for (int b = b0; b < b1; b++, p2 += d2 * A) {
      MIRAP_FLOAT x2[d2], qv[d3];
      vec<T2, A>(p2, x2);
      G<T1, T2, T3>::tq(x1, x2, qv);
      const int cf = cfirst<T2, T3>(b);
      const MIRAP_FLOAT *p = p3 + cf * d3 * A;
      for (int c = cf; c < K3; c++, p += d3 * A) {
        MIRAP_FLOAT s = 0;
#pragma unroll
        for (int k = 0; k < d3; k++) s += qv[k] * p[k * A];
        store(ii, own, f + c - cf, s * tri_sc<T1, T2, T3>(a, b, c));
      }
      f += tri_step<T2, T3>(K2, K3, b);
    }
  }

  template <int T1, int T2, int T3>
  KOKKOS_INLINE_FUNCTION void dtri_fwd(const MIRAP_FLOAT *zs, int ii, bool own, const Blk &bk, int c0, int c1) const
  {
    constexpr int d1 = 2 * T1 + 1, d2 = 2 * T2 + 1, d3 = 2 * T3 + 1;
    for (int c = c0; c < c1; c++) {
      MIRAP_FLOAT x1[d1], x2[d2], x3[d3], qv[d3];
      vec<T1, A>(zs + (S.zx[T1] + c * d1) * A, x1);
      vec<T2, A>(zs + (S.zx[T2] + c * d2) * A, x2);
      vec<T3, A>(zs + (S.zx[T3] + c * d3) * A, x3);
      G<T1, T2, T3>::tq(x1, x2, qv);
      MIRAP_FLOAT s = 0;
#pragma unroll
      for (int k = 0; k < d3; k++) s += qv[k] * x3[k];
      store(ii, own, bk.f0 + c, s);
    }
  }

  template <int T1, int T2, int T3>
  KOKKOS_INLINE_FUNCTION void cpl_fwd(const MIRAP_FLOAT *zs, int ii, bool own, const Blk &bk, int a, int b0,
                                      int b1) const
  {
    constexpr int d1 = 2 * T1 + 1, d2 = 2 * T2 + 1, d3 = 2 * T3 + 1;
    const int K1 = S.K[T1], K2 = S.K[T2];
    MIRAP_FLOAT x1[d1];
    vec<T1, A>(zs + (S.zp[T1] + a * d1) * A, x1);
    const MIRAP_FLOAT *p2 = zs + (S.zp[T2] + b0 * d2) * A;
    const int f = bk.f0 + (T1 == T2 ? triu(a, b0, K1) : a * K2 + b0) - b0;
    for (int b = b0; b < b1; b++, p2 += d2 * A) {
      MIRAP_FLOAT x2[d2], v[d3];
      vec<T2, A>(p2, x2);
      G<T1, T2, T3>::tq(x1, x2, v);
      MIRAP_FLOAT s = 0;
#pragma unroll
      for (int k = 0; k < d3; k++) s += v[k] * v[k];
      store(ii, own, f + b, s);
    }
  }

  KOKKOS_INLINE_FUNCTION void operator()(TagFwd, const team_member &team) const
  {
    const Lane ln = lane_of(team);
    const int ii = ln.ii;
    const bool own = ln.own;
    MIRAP_FLOAT *sc = (MIRAP_FLOAT *) team.team_scratch(0).get_shmem(sizeof(MIRAP_FLOAT) * scratch_elems(S, false, A));
    const MIRAP_FLOAT *cs = coefs(sc);
    MIRAP_FLOAT *zs = sc + (S.cs_global ? 0 : S.ncoef_fwd) + ln.lane;
    const int w0 = gpu ? ln.warp : 0, w1 = gpu ? ln.warp + 1 : P;
    const MIRAP_FLOAT sa = Kokkos::sqrt(raw(ii, S.ncol) + MIRAP_FLOAT(0.25));
    const MIRAP_FLOAT s0 = S.mp ? sa : Kokkos::sqrt(raw(ii, S.sang) + MIRAP_FLOAT(0.25));
    const MIRAP_FLOAT i0 = MIRAP_FLOAT(1) / s0, ia = MIRAP_FLOAT(1) / sa;
    front(team, sc, cs, zs, ii, w0, w1, ia, false);
    for (int w = w0; w < w1; w++)
      for (int t = S.off[FEAT][w]; t < S.off[FEAT][w + 1]; t++) {
        const Task tk = S.task[t];
        switch (tk.x) {
          case T_SCALAR: {                        // channels c0 .. c1 (< c0 + 8): a sum over the type rows r
            const int c0 = tk.y, c1 = tk.z, nr = S.T * S.KR, W0 = S.W0;
            if (S.mp) {                           // a message layer: the normalised raw moments
              for (int c = c0; c < c1; c++) store(ii, own, c, raw(ii, c) * i0);
              break;
            }
            const int cb = type_map(type(ilist(ii))) * nr * W0 + c0;
            MIRAP_FLOAT acc[8];
#pragma unroll
            for (int j = 0; j < 8; j++) acc[j] = 0;
            for (int r = 0; r < nr; r++) {
              const MIRAP_FLOAT g = raw(ii, S.sang + 2 + r);
#pragma unroll
              for (int j = 0; j < 8; j++)
                if (c0 + j < c1) acc[j] += g * coef_rad(cb + r * W0 + j);
            }
#pragma unroll
            for (int j = 0; j < 8; j++)
              if (c0 + j < c1) store(ii, own, c0 + j, acc[j] * i0);
          } break;
          case T_NORM:
            store(ii, own, S.fs0, s0);
            store(ii, own, S.fsa, sa);
            break;
          case T_GRAM: {
            const Blk &bk = S.blk[tk.y];
            switch (bk.l1) {
              case 1: gram_tile<1, 4>(zs, ii, own, bk, tk.z, tk.w); break;
              case 2: gram_tile<2, 4>(zs, ii, own, bk, tk.z, tk.w); break;
              case 3: gram_tile<3, 2>(zs, ii, own, bk, tk.z, tk.w); break;
              case 4: gram_tile<4, 2>(zs, ii, own, bk, tk.z, tk.w); break;
            }
          } break;
          case T_DIAG: {
            const Blk &bk = S.blk[tk.y];
            const int l = bk.l1, dl = 2 * l + 1;
            const MIRAP_FLOAT *p = zs + (S.zx[l] + tk.z * dl) * A;
            for (int c = tk.z; c < tk.w; c++, p += dl * A) {
              MIRAP_FLOAT s = 0;
              for (int m = 0; m < dl; m++) s += p[m * A] * p[m * A];
              store(ii, own, bk.f0 + c, s);
            }
          } break;
          case T_TRI: {
            const Blk &bk = S.blk[tk.y];
            const int b0 = tk.w & 0xffff, b1 = tk.w >> 16;
            switch (bk.type) {
#define MIRAP_DR2_CASE(id, T1, T2, T3) \
  case id: tri_fwd<T1, T2, T3>(zs, ii, own, bk, tk.z, b0, b1); break;
              MIRAP_DR2_SORTED(MIRAP_DR2_CASE)
#undef MIRAP_DR2_CASE
            }
          } break;
          case T_DTRI: {
            const Blk &bk = S.blk[tk.y];
            switch (bk.type) {
#define MIRAP_DR2_CASE(id, T1, T2, T3) \
  case id: dtri_fwd<T1, T2, T3>(zs, ii, own, bk, tk.z, tk.w); break;
              MIRAP_DR2_SORTED(MIRAP_DR2_CASE)
#undef MIRAP_DR2_CASE
            }
          } break;
          case T_CPL: {
            const Blk &bk = S.blk[tk.y];
            const int b0 = tk.w & 0xffff, b1 = tk.w >> 16;
            switch (bk.type) {
#define MIRAP_DR2_CASE(id, T1, T2, T3) \
  case id: cpl_fwd<T1, T2, T3>(zs, ii, own, bk, tk.z, b0, b1); break;
              MIRAP_DR2_ORDERED(MIRAP_DR2_CASE)
#undef MIRAP_DR2_CASE
            }
          } break;
        }
      }
  }

  /* ------------------------------------------------------------ backward */

  // a triple piece (a in [lo, hi)): the adjoint of unit e of degree L in every slot of degree L; ob: the block's
  // dE/dq (row r = feature r of the block)
  template <int L, int T1, int T2, int T3>
  KOKKOS_INLINE_FUNCTION void tri_own(const MIRAP_FLOAT *zs, const MIRAP_FLOAT *ob, int lo, int hi, int e,
                                      MIRAP_FLOAT *acc) const
  {
    constexpr int d1 = 2 * T1 + 1, d2 = 2 * T2 + 1, d3 = 2 * T3 + 1;
    const int K1 = S.K[T1], K2 = S.K[T2], K3 = S.K[T3];
    const MIRAP_FLOAT *P1 = zs + S.zp[T1] * A, *P2 = zs + S.zp[T2] * A, *P3 = zs + S.zp[T3] * A;
    if constexpr (T1 == L) {              // x1 = unit a = e: x1b += T1(x2_b, sum_c w x3_c)
      const int a = e;
      if (a >= lo && a < hi) {
        const int b0 = T1 == T2 ? a : 0;
        int r0 = tri_r0<T1, T2, T3>(K1, K2, K3, a, b0);
        const MIRAP_FLOAT *p2 = P2 + b0 * d2 * A;
        for (int b = b0; b < K2; b++, p2 += d2 * A) {
          MIRAP_FLOAT x2[d2], qb[d3];
          vec<T2, A>(p2, x2);
#pragma unroll
          for (int k = 0; k < d3; k++) qb[k] = 0;
          const int cf = cfirst<T2, T3>(b);
          const MIRAP_FLOAT *p3 = P3 + cf * d3 * A, *o = ob + (r0 - cf) * A;
          for (int c = cf; c < K3; c++, p3 += d3 * A) {
            const MIRAP_FLOAT w = o[c * A] * tri_sc<T1, T2, T3>(a, b, c);
#pragma unroll
            for (int k = 0; k < d3; k++) qb[k] += w * p3[k * A];
          }
          G<T1, T2, T3>::t1(x2, qb, acc);
          r0 += tri_step<T2, T3>(K2, K3, b);
        }
      }
    }
    if constexpr (T2 == L) {              // x2 = unit b = e: x2b += T2(x1_a, sum_c w x3_c)
      const int b = e, cf = cfirst<T2, T3>(b);
      const int ae = hi < (T1 == T2 ? b + 1 : K1) ? hi : (T1 == T2 ? b + 1 : K1);
      const MIRAP_FLOAT *p1 = P1 + lo * d1 * A;
      for (int a = lo; a < ae; a++, p1 += d1 * A) {
        MIRAP_FLOAT x1[d1], qb[d3];
        vec<T1, A>(p1, x1);
#pragma unroll
        for (int k = 0; k < d3; k++) qb[k] = 0;
        const int r0 = tri_r0<T1, T2, T3>(K1, K2, K3, a, b);
        const MIRAP_FLOAT *p3 = P3 + cf * d3 * A, *o = ob + (r0 - cf) * A;
        for (int c = cf; c < K3; c++, p3 += d3 * A) {
          const MIRAP_FLOAT w = o[c * A] * tri_sc<T1, T2, T3>(a, b, c);
#pragma unroll
          for (int k = 0; k < d3; k++) qb[k] += w * p3[k * A];
        }
        G<T1, T2, T3>::t2(x1, qb, acc);
      }
    }
    if constexpr (T3 == L) {              // x3 = unit c = e: x3b += w q(x1_a, x2_b)
      const int c = e;
      const MIRAP_FLOAT *p1 = P1 + lo * d1 * A;
      for (int a = lo; a < hi; a++, p1 += d1 * A) {
        MIRAP_FLOAT x1[d1];
        vec<T1, A>(p1, x1);
        const int b0 = T1 == T2 ? a : 0, be = T2 == T3 ? c + 1 : K2;
        int r0 = tri_r0<T1, T2, T3>(K1, K2, K3, a, b0);
        const MIRAP_FLOAT *p2 = P2 + b0 * d2 * A;
        for (int b = b0; b < be; b++, p2 += d2 * A) {
          MIRAP_FLOAT x2[d2], qv[d3];
          vec<T2, A>(p2, x2);
          G<T1, T2, T3>::tq(x1, x2, qv);
          const MIRAP_FLOAT w = ob[(r0 + c - cfirst<T2, T3>(b)) * A] * tri_sc<T1, T2, T3>(a, b, c);
#pragma unroll
          for (int k = 0; k < d3; k++) acc[k] += w * qv[k];
          r0 += tri_step<T2, T3>(K2, K3, b);
        }
      }
    }
  }

  template <int L, int T1, int T2, int T3>
  KOKKOS_INLINE_FUNCTION void cpl_own(const MIRAP_FLOAT *zs, const MIRAP_FLOAT *ob, int lo, int hi, int e,
                                      MIRAP_FLOAT *acc) const
  {
    constexpr int d1 = 2 * T1 + 1, d2 = 2 * T2 + 1, d3 = 2 * T3 + 1;
    const int K1 = S.K[T1], K2 = S.K[T2];
    const MIRAP_FLOAT *P1 = zs + S.zp[T1] * A, *P2 = zs + S.zp[T2] * A;
    if constexpr (T1 == L) {
      const int a = e;
      if (a >= lo && a < hi) {
        MIRAP_FLOAT x1[d1];
        vec<T1, A>(P1 + a * d1 * A, x1);
        const int b0 = T1 == T2 ? a : 0;
        const MIRAP_FLOAT *o = ob + ((T1 == T2 ? triu(a, b0, K1) : a * K2 + b0) - b0) * A;
        const MIRAP_FLOAT *p2 = P2 + b0 * d2 * A;
        for (int b = b0; b < K2; b++, p2 += d2 * A) {
          MIRAP_FLOAT x2[d2], v[d3];
          vec<T2, A>(p2, x2);
          G<T1, T2, T3>::tq(x1, x2, v);
          const MIRAP_FLOAT w = MIRAP_FLOAT(2) * o[b * A];
#pragma unroll
          for (int k = 0; k < d3; k++) v[k] *= w;
          G<T1, T2, T3>::t1(x2, v, acc);
        }
      }
    }
    if constexpr (T2 == L) {
      const int b = e;
      MIRAP_FLOAT x2[d2];
      vec<T2, A>(P2 + b * d2 * A, x2);
      const int ae = hi < (T1 == T2 ? b + 1 : K1) ? hi : (T1 == T2 ? b + 1 : K1);
      const MIRAP_FLOAT *p1 = P1 + lo * d1 * A;
      for (int a = lo; a < ae; a++, p1 += d1 * A) {
        MIRAP_FLOAT x1[d1], v[d3];
        vec<T1, A>(p1, x1);
        G<T1, T2, T3>::tq(x1, x2, v);
        const MIRAP_FLOAT w = MIRAP_FLOAT(2) * ob[(T1 == T2 ? triu(a, b, K1) : a * K2 + b) * A];
#pragma unroll
        for (int k = 0; k < d3; k++) v[k] *= w;
        G<T1, T2, T3>::t2(x1, v, acc);
      }
    }
  }

  template <int L, int T1, int T2, int T3>
  KOKKOS_INLINE_FUNCTION void dtri_own(const MIRAP_FLOAT *zs, const MIRAP_FLOAT *ob, int c, MIRAP_FLOAT *acc) const
  {
    constexpr int d1 = 2 * T1 + 1, d2 = 2 * T2 + 1, d3 = 2 * T3 + 1;
    MIRAP_FLOAT x1[d1], x2[d2], x3[d3];
    vec<T1, A>(zs + (S.zx[T1] + c * d1) * A, x1);
    vec<T2, A>(zs + (S.zx[T2] + c * d2) * A, x2);
    vec<T3, A>(zs + (S.zx[T3] + c * d3) * A, x3);
    const MIRAP_FLOAT w = ob[c * A];
    if constexpr (T1 == L || T2 == L) {
      MIRAP_FLOAT qb[d3];
#pragma unroll
      for (int k = 0; k < d3; k++) qb[k] = w * x3[k];
      if constexpr (T1 == L) G<T1, T2, T3>::t1(x2, qb, acc);
      if constexpr (T2 == L) G<T1, T2, T3>::t2(x1, qb, acc);
    }
    if constexpr (T3 == L) {
      MIRAP_FLOAT qv[d3];
      G<T1, T2, T3>::tq(x1, x2, qv);
#pragma unroll
      for (int k = 0; k < d3; k++) acc[k] += w * qv[k];
    }
  }

  // one item: the contribution of a piece (block slice) to adjoint unit e of degree L, added to its rows; mixed
  // (probe == false: Gram, diagonal, same-channel triples, the triples / couplings of an identity-probe degree)
  // or probe (triples / couplings)
  template <int L>
  KOKKOS_INLINE_FUNCTION void item(const MIRAP_FLOAT *zs, MIRAP_FLOAT *zb, const MIRAP_FLOAT *obs, const Phase &ph,
                                   int kind, const Piece &pc, int e, bool probe) const
  {
    constexpr int dl = 2 * L + 1;
    MIRAP_FLOAT acc[dl];
#pragma unroll
    for (int m = 0; m < dl; m++) acc[m] = 0;
    const Blk &bk = S.blk[pc.blk];
    const MIRAP_FLOAT *ob = obs + (bk.f0 - ph.f0) * A;   // ob[r * A]: feature r of the block (r inside the phase)
    const MIRAP_FLOAT *X = zs + S.zx[L] * A;
    switch (kind) {
      case B_GRAM: {
        const int W = S.W[L];
        if (e >= pc.lo && e < pc.hi) {          // row e of the triangle: features (e, c2 >= e)
          const MIRAP_FLOAT *o = ob + (triu(e, e, W) - e) * A, *p = X + e * dl * A;
          for (int c2 = e; c2 < W; c2++, p += dl * A) {
            const MIRAP_FLOAT w = o[c2 * A] * (c2 == e ? MIRAP_FLOAT(2) : MIRAP_FLOAT(1.4142135623730951));
#pragma unroll
            for (int m = 0; m < dl; m++) acc[m] += w * p[m * A];
          }
        }
        int r_ = triu(pc.lo, e, W);             // rows r < e: feature (r, e)
        const MIRAP_FLOAT *p = X + pc.lo * dl * A;
        const int re = pc.hi < e ? pc.hi : e;
        for (int r = pc.lo; r < re; r++, p += dl * A) {
          const MIRAP_FLOAT w = ob[r_ * A] * MIRAP_FLOAT(1.4142135623730951);
#pragma unroll
          for (int m = 0; m < dl; m++) acc[m] += w * p[m * A];
          r_ += W - r - 1;
        }
      } break;
      case B_DIAG: {
        const MIRAP_FLOAT w = MIRAP_FLOAT(2) * ob[e * A];
        const MIRAP_FLOAT *p = X + e * dl * A;
#pragma unroll
        for (int m = 0; m < dl; m++) acc[m] += w * p[m * A];
      } break;
      case B_DTRIPLE:
        switch (bk.type) {
#define MIRAP_DR2_CASE(id, T1, T2, T3) \
  case id: if constexpr (T1 == L || T2 == L || T3 == L) dtri_own<L, T1, T2, T3>(zs, ob, e, acc); break;
          MIRAP_DR2_SORTED(MIRAP_DR2_CASE)
#undef MIRAP_DR2_CASE
        }
        break;
      case B_TRIPLE:
        switch (bk.type) {
#define MIRAP_DR2_CASE(id, T1, T2, T3) \
  case id: if constexpr (T1 == L || T2 == L || T3 == L) tri_own<L, T1, T2, T3>(zs, ob, pc.lo, pc.hi, e, acc); break;
          MIRAP_DR2_SORTED(MIRAP_DR2_CASE)
#undef MIRAP_DR2_CASE
        }
        break;
      case B_CPL:
        switch (bk.type) {
#define MIRAP_DR2_CASE(id, T1, T2, T3) \
  case id: if constexpr (T1 == L || T2 == L) cpl_own<L, T1, T2, T3>(zs, ob, pc.lo, pc.hi, e, acc); break;
          MIRAP_DR2_ORDERED(MIRAP_DR2_CASE)
#undef MIRAP_DR2_CASE
        }
        break;
    }
    MIRAP_FLOAT *o = zb + ((probe ? S.zp[L] : S.zx[L]) + e * dl) * A;
#pragma unroll
    for (int m = 0; m < dl; m++) o[m * A] += acc[m];
  }

  template <int L>
  KOKKOS_INLINE_FUNCTION void mback(MIRAP_FLOAT *zb, const MIRAP_FLOAT *cs, int ii, bool own, int m, MIRAP_FLOAT ia,
                                    MIRAP_FLOAT &ta) const
  {
    constexpr int dl = 2 * L + 1;
    const int W = S.W[L], zx = S.zx[L];
    MIRAP_FLOAT *row = zb + (zx + m) * A;
    rowmat_l<L, A, true, false>(row, W, row, W, cs + S.cmt[L], S.W4[L]);
    for (int c = 0; c < W; c++) {
      const MIRAP_FLOAT v = row[c * dl * A];
      const int k = S.xcol + zx + m * W + c;
      if (own) abar(ii, k) = v * ia;
      ta += v * raw(ii, k);
    }
  }

  KOKKOS_INLINE_FUNCTION void operator()(TagBwd, const team_member &team) const
  {
    const Lane ln = lane_of(team);
    const int ii = ln.ii;
    const bool own = ln.own;
    MIRAP_FLOAT *sc = (MIRAP_FLOAT *) team.team_scratch(0).get_shmem(sizeof(MIRAP_FLOAT) * scratch_elems(S, true, A));
    const MIRAP_FLOAT *cs = coefs(sc);
    MIRAP_FLOAT *zs = sc + (S.cs_global ? 0 : S.ncoef) + ln.lane;
    MIRAP_FLOAT *zb = S.zb_global
        ? (MIRAP_FLOAT *) team.team_scratch(1).get_shmem(sizeof(MIRAP_FLOAT) * scratch1_elems(S, A)) + ln.lane
        : zs + A * S.Z;
    MIRAP_FLOAT *red = S.zb_global ? zs + A * S.Z : zb + A * S.Z;   // [2][A]: the normaliser sums (mixed moments, scalars)
    MIRAP_FLOAT *obs = red + 2 * A;             // [obmax][A]: dE/dq of the current phase
    const int w0 = gpu ? ln.warp : 0, w1 = gpu ? ln.warp + 1 : P;
    const MIRAP_FLOAT sa = Kokkos::sqrt(raw(ii, S.ncol) + MIRAP_FLOAT(0.25));
    const MIRAP_FLOAT s0 = S.mp ? sa : Kokkos::sqrt(raw(ii, S.sang) + MIRAP_FLOAT(0.25));
    const MIRAP_FLOAT i0 = MIRAP_FLOAT(1) / s0, ia = MIRAP_FLOAT(1) / sa;
    for (int w = w0; w < w1; w++)
      for (int k = w; k < S.Z; k += P) zb[k * A] = 0;
    // dE/dq^_c: the net's adjoint plus the linear term's v_c
    const MIRAP_FLOAT *lv = lin.extent(0) ? lin.data() + type_map(type(ilist(ii))) * lin_ld + lin_off : nullptr;
    auto qb = [&](const int c) { return lv ? qbar(ii, c) + lv[c] : qbar(ii, c); };
    if (w0 == 0) red[0] = red[A] = 0;
    front(team, sc, cs, zs, ii, w0, w1, ia, true);
    MIRAP_FLOAT t0 = 0;
    for (int p = 0; p < S.nphase; p++) {
      const Phase &ph = S.ph[p];
      for (int w = w0; w < w1; w++)
        for (int r = w; r < ph.f1 - ph.f0; r += P) obs[r * A] = qb(ph.f0 + r) * ss(2 * (ph.f0 + r));
      team.team_barrier();
      for (int w = w0; w < w1; w++)
        for (int t = ph.off[w]; t < ph.off[w + 1]; t++) {
          const Task tk = S.task[t];
          if (tk.x == I_SCALAR) {                 // type-sum rows r of the piece's scalar channels
            const MIRAP_FLOAT *ob = obs + (S.fsc - ph.f0) * A;      // channel c at ob[c * A]
            const Piece &pc = S.pc[ph.pc0 + tk.w];
            const int W0 = S.W0;
            if (S.mp) {                           // a message layer: channels r of the raw moments
              for (int r = tk.y; r < tk.z; r++) {
                const MIRAP_FLOAT v = ob[r * A];
                if (own) abar(ii, r) = v * i0;
                t0 += v * raw(ii, r);
              }
              continue;
            }
            // (a scalar block over several phases: the first sets the row adjoints, the later ones add)
            int cb = (type_map(type(ilist(ii))) * S.T * S.KR + tk.y) * W0;
            for (int r = tk.y; r < tk.z; r++, cb += W0) {
              MIRAP_FLOAT v = 0;
              for (int c = pc.lo; c < pc.hi; c++) v += ob[c * A] * coef_rad(cb + c);
              if (own) abar(ii, S.sang + 2 + r) = v * i0 + (pc.lo ? abar(ii, S.sang + 2 + r) : MIRAP_FLOAT(0));
              t0 += v * raw(ii, S.sang + 2 + r);
            }
            continue;
          }
          const Piece &pc = S.pc[ph.pc0 + tk.y];
          const bool probe = (tk.w >> 4) != 0;
          switch (tk.w & 15) {
            case 1: item<1>(zs, zb, obs, ph, tk.x, pc, tk.z, probe); break;
            case 2: item<2>(zs, zb, obs, ph, tk.x, pc, tk.z, probe); break;
            case 3: item<3>(zs, zb, obs, ph, tk.x, pc, tk.z, probe); break;
            case 4: item<4>(zs, zb, obs, ph, tk.x, pc, tk.z, probe); break;
          }
        }
      team.team_barrier();
    }
    if (t0 != MIRAP_FLOAT(0)) Kokkos::atomic_add(&red[A], t0);
    for (int w = w0; w < w1; w++)
      for (int t = S.off[PROWS][w]; t < S.off[PROWS][w + 1]; t++) {
        const Task tk = S.task[t];
        const int l = tk.x;
        rowmat<A, false, true>(l, zb + (S.zp[l] + tk.y) * A, S.K[l], zb + (S.zx[l] + tk.y) * A, S.W[l],
                               cs + S.cvt[l], S.W4[l]);
      }
    team.team_barrier();
    MIRAP_FLOAT ta = 0;
    for (int w = w0; w < w1; w++)
      for (int t = S.off[ROWS][w]; t < S.off[ROWS][w + 1]; t++) {
        const Task tk = S.task[t];
        switch (tk.x) {
          case 1: mback<1>(zb, cs, ii, own, tk.y, ia, ta); break;
          case 2: mback<2>(zb, cs, ii, own, tk.y, ia, ta); break;
          case 3: mback<3>(zb, cs, ii, own, tk.y, ia, ta); break;
          case 4: mback<4>(zb, cs, ii, own, tk.y, ia, ta); break;
        }
      }
    Kokkos::atomic_add(&red[0], ta);
    team.team_barrier();
    if (w0 == 0 && own && S.mp)                 // one normaliser: d/d(sum chi^2) of A / sqrt(sum chi^2 + 1/4)
      abar(ii, S.ncol) = -(red[0] + red[A]) * MIRAP_FLOAT(0.5) * ia * ia * ia;
    else if (w0 == 0 && own) {
      const MIRAP_FLOAT sab = S.fsa >= 0 ? qb(S.fsa) * ss(2 * S.fsa) : MIRAP_FLOAT(0);
      const MIRAP_FLOAT s0b = S.fs0 >= 0 ? qb(S.fs0) * ss(2 * S.fs0) : MIRAP_FLOAT(0);
      abar(ii, S.sang + 1) = (sab - red[0] * ia * ia) * MIRAP_FLOAT(0.5) * ia;
      abar(ii, S.sang) = (s0b - red[A] * i0 * i0) * MIRAP_FLOAT(0.5) * i0;
    }
  }
};

// whether b teams with scr bytes of team scratch each fit one SM (CU) of DeviceType (its shared memory: the
// largest team scratch plus the 1 KiB a block reserves)
template <class DeviceType> bool teams_fit(int b, size_t scr)
{
  const size_t sm = Kokkos::TeamPolicy<DeviceType>::scratch_size_max(0) + 1024;
  return (size_t) b * (scr + 1024) <= sm;
}

// the shape of m's readout (build) with as many dE/dq staging rows as the team scratch of DeviceType holds
// (at most 4096); when level 0 is too short, the Z adjoints in the team's level-1 (global) scratch,
// and if still too short the coefficients read from global memory; zbg / MIRAP_KK_DR2_CSG=1 force
// those (tests). Two teams per SM where they fit, else one
template <class DeviceType>
bool fit(const MIRAPKK::MirapProgram &m, int T, int KR, bool mp, bool zbg, Shape &S, std::string &why)
{
  constexpr int A = Readout<DeviceType>::A;
  const size_t smax = Kokkos::TeamPolicy<DeviceType>::scratch_size_max(0);
  // MIRAP_KK_DR2_OBMAX (tests): fewer staging rows, more backward phases (as on a GPU with little scratch)
  const char *oe = std::getenv("MIRAP_KK_DR2_OBMAX");
  const long ocap = oe && oe[0] ? std::max(1, std::atoi(oe)) : 4096;
  const char *ce = std::getenv("MIRAP_KK_DR2_CSG");
  const bool csg = ce && ce[0] == '1';
  if (!build(m, T, KR, 4096, S, why, mp)) return false;
  for (int b = A > 1 ? 2 : 1; b >= 1; b--) {
    const size_t capb = b == 1 ? smax : (smax + 1024) / b - 1024, cap = capb / sizeof(MIRAP_FLOAT);
    for (int mode = csg ? 2 : zbg ? 1 : 0; mode < 3; mode++) {      // 0 all in team scratch, 1 Z adjoints, 2 + coefs
      S.zb_global = mode >= 1;
      S.cs_global = mode == 2;
      const size_t fixed = scratch_elems(S, true, A) - (size_t) A * S.obmax;
      const long rows = cap > fixed ? (long) ((cap - fixed) / A) : 0;
      std::string w2 = "team scratch";
      Shape S2;
      if (rows > 0 && build(m, T, KR, (int) std::min<long>(rows, ocap), S2, w2, mp)) {
        S2.zb_global = S.zb_global;
        S2.cs_global = S.cs_global;
        if (scratch_elems(S2, true, A) <= cap && scratch_elems(S2, false, A) <= cap) {
          S = S2;
          return true;
        }
        w2 = "team scratch";
      }
      why = w2;
    }
  }
  if (why == "team scratch") {            // the least the backward needs: all but Z and the widest slice global
    S.zb_global = S.cs_global = 1;
    S.obmax = S.wide;
    why += ": the backward needs " + std::to_string(sizeof(MIRAP_FLOAT) * scratch_elems(S, true, A) / 1024) +
        " KiB, the device has " + std::to_string(smax / 1024);
  }
  return false;
}

// the forward (bwd false) or backward teams of r's atoms (mirap_dr2_kk.cpp: the kernels in their own
// translation unit). lb: blocks per SM the backward is compiled for (2 or 3; 0: by the readout's size)
template <class DeviceType> void launch(const Readout<DeviceType> &r, bool bwd, int lb = 0);

}  // namespace MIRAPKK_dr2

#endif
