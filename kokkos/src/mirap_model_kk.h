/* ----------------------------------------------------------------------
   Copyright 2025 Yongchao Wu
   This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
   If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

   MIRAP model file (written by mirap.export) parsed on the host.

   The readout is flattened into polynomial term lists over one per-atom
   buffer Z = [ mixed moments X~_l (l = 1..L) | probes P_l (l = 1..L) ]:

     quad   : out[f] += c * Z[u] * Z[v]                (Gram, diagonal Gram)
     cubic  : out[f] += c * Z[u] * Z[v] * Z[w]         (bispectrum, same-channel)
     inter  : I[k]   += c * Z[u] * Z[v]                (coupled equivariants)
     sqsum  : out[f] += I[k]^2                         (their norms)

   plus the W_0 scalar features (the normalised l = 0 moments) and the two
   coordination normalisers. Every term list is sorted by its output index.

   Message-passing layers (MIRAP-MP): each layer has its own
   radial table, feature net, readout program (the same term lists over its
   moments) and feature scaling; see MirapMessage.
------------------------------------------------------------------------- */

#ifndef LMP_MIRAP_MODEL_KK_H
#define LMP_MIRAP_MODEL_KK_H

#include <cstdio>
#include <string>
#include <vector>

namespace MIRAPKK {

constexpr int MAX_L = 6;

// one feature block of a readout as the model file lists it, for the
// architecture-independent kernels (MIRAPKK_dr2): its kind, degrees, first
// feature and size, its Gaunt coefficients, and whether its entries follow the
// closed-form order of mirap.readout (the upper triangle of a Gram, the
// independent entries of a symmetric probe grid, ...)
struct MirapBlock {
  enum { SCALAR, NORM, GRAM, DIAG, TRIPLE, DIAG_TRIPLE, COUPLING };
  int kind = SCALAR;
  int l1 = 0, l2 = 0, l3 = 0;            // degrees (Gram, diagonal: l1)
  int f0 = 0;                            // first feature
  int n = 0;                             // scalar / Gram / diagonal: channels; same-channel triple: C;
                                         // triple, coupling: entries; norm: 2
  bool regular = true;                   // entries (and scales) in the closed-form order
  std::vector<int> nz_i, nz_j, nz_k;     // Gaunt nonzeros (coupling: k = the output order m)
  std::vector<double> nz_g;
};

// a readout: the degree widths and the flattened feature program over Z
struct MirapProgram {
  int L = 0;
  int W[MAX_L + 1] = {0};                // widths per degree

  // per-atom buffer layout
  int S_ang = 0;                         // sum_l (2l+1) W_l  (raw angular moments)
  int ang_off[MAX_L + 1] = {0};          // offset of degree l in the raw angular block ([m][c])
  int zx_off[MAX_L + 1] = {0};           // mixed moments of degree l in Z ([m][c])
  int zp_off[MAX_L + 1] = {0};           // probes of degree l in Z ([m][k])
  int K[MAX_L + 1] = {0};                // probe ranks
  int probe_identity[MAX_L + 1] = {0};
  int Z_size = 0;
  std::vector<double> mix;               // packed M_l [c][c'], offsets mix_off
  int mix_off[MAX_L + 1] = {0};
  std::vector<double> probe;             // packed V_l [c][k], offsets probe_off
  int probe_off[MAX_L + 1] = {0};

  // feature program
  int D = 0;
  int n_scalar = 0;                      // features 0..W0-1 are the scalars
  int f_s0 = -1, f_sa = -1;              // normaliser features (or -1)
  std::vector<int> quad_f, quad_u, quad_v;
  std::vector<double> quad_c;
  std::vector<int> cub_f, cub_u, cub_v, cub_w;
  std::vector<double> cub_c;
  int n_inter = 0;
  std::vector<int> inter_k, inter_u, inter_v;
  std::vector<double> inter_c;
  std::vector<int> sq_f, sq_k;
  std::vector<MirapBlock> blocks;        // the blocks as listed (MIRAPKK_dr2)
};

// one message-passing layer (MIRAP-MP, mirap/mp.py):
//   h_j = F(x_j, t_j): silu(x W1 + b1_t) W2 (hidden > 0) or x W1 + b1_t;
//         x = the first d_in columns of the fitting net's input [q^, m^(1), ..]
//   A_i[c, lm] = s_i^-1 sum_{j: r_ij < rc} Phi^{t_i t_j}_c(r_ij) Y_lm(r^_ij) h_j[c],
//         Phi_c = chi sum_k C_kc f_k (A[c, 00] without the harmonic),
//         s_i = sqrt(sum_j chi^2 + 1/4)
//   m^_i = (Readout(A_i) - m_mean) * m_inv_std  -> columns qoff.. of the net's input
// Raw moment layout per atom: [A_0 (W_0) | degrees l >= 1 at W_0 + ang_off[l], [m][c]]
struct MirapMessage {
  MirapProgram ro;                       // widths, readout program (L = message l_max)
  double rc = 0.0;                       // message cutoff
  int KM = 0;                            // basis size
  int Wr = 0;                            // radial channels (max W_l)
  int S = 0;                             // raw moments: W_0 + ro.S_ang
  std::vector<double> coef;              // [a][b][k][c]  T*T*KM*Wr
  int hidden = 0, k = 0, d_in = 0;       // feature net: hidden width (0: linear), channels, inputs
  std::vector<double> w1, b1, w2;        // [in][out] d_in*n1, per element T*n1, [H][k]
  std::vector<double> m_mean, m_inv_std; // ro.D
  int qoff = 0;                          // first column of m^ in the net's input
};

struct MirapHost : MirapProgram {
  int T = 0;                             // element types
  std::vector<std::string> types;
  bool per_type_cutoff = false;
  double rc_r = 0.0, rc_a = 0.0;         // largest cutoffs
  std::vector<double> rc_r_pair, rc_a_pair;   // (T*T) pair cutoffs (mean of species values)
  int KR = 0;                            // Chebyshev basis size (radial and angular)
  int WA = 0;                            // angular amplitude channels (W_1; degree l uses c < W_l)
  std::vector<double> coef_rad;          // [a][b][k][c]  T*T*KR*W0
  std::vector<double> coef_ang;          // [a][b][k][c]  T*T*KR*WA

  std::vector<double> q_mean, q_inv_std;

  // message-passing layers (none for a local model)
  std::vector<MirapMessage> mp;
  int D_fit = 0;                         // fitting net input: D + sum of the layers' D

  // fitting net: layer weights [in][out] shared by all elements; the first
  // layer's bias (the folded element embedding) and the output per element
  int n_layers = 0;
  int H[4] = {0};
  std::vector<double> fit_w[4];          // layer n: in*out (layer 0: D_fit*H_1)
  std::vector<double> fit_b[4];          // layer 0: T*out (per element); n > 0: out
  std::vector<double> w_out;             // T*H_last
  std::vector<double> e_ref;             // T
  // the linear term of the readout (optional): E_i += v_t . x_i on the net's input
  int has_linear = 0;
  std::vector<double> linear;            // T*D_fit

  // composition experts (optional): K weight sets of the layers exp_layer[n] != 0, merged for a
  // composition into fit_w / fit_b by merge_experts (W = sum_k alpha_k W_k, b likewise), with
  // alpha = softmax(silu(cbar g_w1 + g_b1) g_w2 + g_b2), cbar = sum_t c_t g_emb[t]
  int n_exp = 0;
  int exp_layer[4] = {0};
  std::vector<double> exp_w[4], exp_b[4];   // K blocks of fit_w[n] / fit_b[n]
  int gate_E = 0, gate_H = 0;
  std::vector<double> g_emb, g_w1, g_b1, g_w2, g_b2;   // T*E, E*H, H, H*K, K

  // ZBL (optional), per pair [a][b]: K_C Z_a Z_b, 1/screening length,
  // r_inner, r_outer, a_1 b_1 .. a_4 b_4; applied to the angular pairs
  int has_zbl = 0;
  std::vector<double> zbl;               // T*T*12

  // ZBL takeover (optional), per pair [a][b]: r_in, r_out of the window below which
  // the pair's radial functions (radial, angular, message edges) see r_eff instead of
  // r: r_out - w q(t), q = t - t^3 + t^4/2, t = min((r_out - r) / w, 1), w = (r_out -
  // r_in) / 2 (mirap/takeover.py; PairMIRAPKokkos::takeover); ZBL unchanged
  int has_takeover = 0;
  std::vector<double> takeover;          // T*T*2
};

// Parse the file; throws std::runtime_error with a message on failure.
void read_mirap(const std::string &path, MirapHost &m);
// The same from an open C stream, e.g. the pipe of a decompressor; the caller
// closes it.
void read_mirap(std::FILE *fp, MirapHost &m);

// Keep only the elements keep[0..n) (model indices, in their new order):
// the pair tables, pair cutoffs and per-element fitting parameters are
// sliced. The feature program does not depend on the elements, so a model
// of many elements (MIRAP-OMAT24: 89) runs as the few-element model of the
// elements a simulation maps.
void select_types(MirapHost &m, const std::vector<int> &keep);

// a model with composition experts: fit_w / fit_b of its expert layers merged
// for the element amounts (one per element of the model, any scale; the
// fractions are taken), as mirap.mole.merge; returns alpha (empty: no experts)
std::vector<double> merge_experts(MirapHost &m, const std::vector<double> &amount);

// FNV-1a checksum of the flattened feature program (the architecture) and
// the bits of its term weights; kokkos/tools/gen_atom.py computes the same
// number for its generated kernels
unsigned long long program_checksum(const MirapHost &m);

// the same for the readout of message layer t (0-based) of the model
// (kokkos/tools/gen_atom.py: mirap_gen_mp<G>)
unsigned long long message_checksum(const MirapHost &m, int t);

}  // namespace MIRAPKK

#endif
