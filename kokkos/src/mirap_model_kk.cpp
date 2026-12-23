/* ----------------------------------------------------------------------
   Copyright 2025 Yongchao Wu
   This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
   If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

   MIRAP model file parser (host). See mirap_model_kk.h.
------------------------------------------------------------------------- */

#include "mirap_model_kk.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace MIRAPKK {

namespace {

// the bytes of a C stream (the pipe of a decompressor) for a std::istream
class FileBuf : public std::streambuf {
 public:
  explicit FileBuf(std::FILE *fp) : fp_(fp) {}

 protected:
  int_type underflow() override
  {
    const size_t n = std::fread(buf_, 1, sizeof buf_, fp_);
    if (n == 0) return traits_type::eof();
    setg(buf_, buf_, buf_ + n);
    return traits_type::to_int_type(*gptr());
  }

 private:
  std::FILE *fp_;
  char buf_[1 << 16];
};

struct Tokens {
  // streamed one word ahead: a many-element model (MIRAP-OMAT24: 64 MB, 3.4 M
  // numbers) is never held as strings
  std::istream &in;
  std::string cur;
  bool have = false;
  explicit Tokens(std::istream &s) : in(s) { have = static_cast<bool>(in >> cur); }
  const std::string &peek() const
  {
    if (!have) throw std::runtime_error("MIRAP model file ends early");
    return cur;
  }
  std::string word()
  {
    std::string w = peek();
    have = static_cast<bool>(in >> cur);
    return w;
  }
  int integer() { return std::stoi(word()); }
  double real() { return std::stod(word()); }
  void reals(std::vector<double> &v, size_t n)
  {
    v.resize(n);
    for (size_t k = 0; k < n; k++) v[k] = real();
  }
  void expect(const char *w)
  {
    const std::string got = word();
    if (got != w)
      throw std::runtime_error(std::string("MIRAP model file: expected '") + w + "', got '" + got + "'");
  }
};

// the independent entries of a symmetric index grid (axis sizes K, axes of
// equal degree symmetric) in the order of mirap.readout._sym_entries, and the
// square root of each entry's orbit size
void sym_entries(const int *deg, const int *K, int naxes, std::vector<std::vector<int>> &ent,
                 std::vector<double> &scale)
{
  ent.clear();
  scale.clear();
  std::vector<int> e(naxes, 0);
  for (;;) {
    bool ok = true;
    double mult = 1;
    for (int a = 0; a < naxes && ok; a++) {
      int cnt = 0;                       // the group of axes of degree deg[a], counted once at its first axis
      bool first = true;
      for (int b = 0; b < a; b++) first = first && deg[b] != deg[a];
      for (int b = a + 1; b < naxes; b++)
        if (deg[b] == deg[a] && e[b] < e[a]) ok = false;
      if (!first || !ok) continue;
      std::vector<int> vals;
      for (int b = a; b < naxes; b++)
        if (deg[b] == deg[a]) vals.push_back(e[b]);
      cnt = (int) vals.size();
      double m_ = 1;
      for (int q = 2; q <= cnt; q++) m_ *= q;
      for (size_t x = 0; x < vals.size(); x++) {
        bool seen = false;
        for (size_t y = 0; y < x; y++) seen = seen || vals[y] == vals[x];
        if (seen) continue;
        int c = 0;
        for (int v : vals) c += v == vals[x];
        for (int q = 2; q <= c; q++) m_ /= q;
      }
      mult *= m_;
    }
    if (ok) {
      ent.push_back(e);
      scale.push_back(std::sqrt(mult));
    }
    int a = naxes - 1;                   // next index tuple (the last axis fastest)
    while (a >= 0 && ++e[a] == K[a]) e[a--] = 0;
    if (a < 0) break;
  }
}

// the mix, probe and feature blocks of a readout whose widths W[0..L] are
// set; fills the buffer layout and the term lists (allow_norm: the two
// coordination-normaliser features, layer 1 only)
void parse_readout(Tokens &tk, MirapProgram &m, bool allow_norm)
{
  // raw angular moments and the Z buffer
  m.S_ang = 0;
  for (int l = 1; l <= m.L; l++) {
    m.ang_off[l] = m.S_ang;
    m.S_ang += (2 * l + 1) * m.W[l];
  }
  int z = 0;
  for (int l = 1; l <= m.L; l++) {
    m.zx_off[l] = z;
    z += (2 * l + 1) * m.W[l];
  }
  m.mix.clear();
  for (int l = 1; l <= m.L; l++) {
    tk.expect("mix");
    if (tk.integer() != l || tk.integer() != m.W[l])
      throw std::runtime_error("MIRAP model file: mix block out of order");
    m.mix_off[l] = (int) m.mix.size();
    std::vector<double> v;
    tk.reals(v, (size_t) m.W[l] * m.W[l]);
    m.mix.insert(m.mix.end(), v.begin(), v.end());
  }
  m.probe.clear();
  for (int l = 1; l <= m.L; l++) {
    tk.expect("probe");
    if (tk.integer() != l || tk.integer() != m.W[l])
      throw std::runtime_error("MIRAP model file: probe block out of order");
    m.K[l] = tk.integer();
    m.probe_off[l] = (int) m.probe.size();
    if (m.K[l] == m.W[l]) {
      m.probe_identity[l] = 1;
      m.zp_off[l] = m.zx_off[l];
    } else {
      m.probe_identity[l] = 0;
      m.zp_off[l] = z;
      z += (2 * l + 1) * m.K[l];
      std::vector<double> v;
      tk.reals(v, (size_t) m.W[l] * m.K[l]);
      m.probe.insert(m.probe.end(), v.begin(), v.end());
    }
  }
  m.Z_size = z;
  auto zx = [&](int l, int mm, int c) { return m.zx_off[l] + mm * m.W[l] + c; };
  auto zp = [&](int l, int mm, int k) { return m.zp_off[l] + mm * m.K[l] + k; };

  // feature program
  tk.expect("features");
  const int nblocks = tk.integer();
  m.blocks.clear();
  int f = 0;
  m.n_inter = 0;
  for (int b = 0; b < nblocks; b++) {
    const std::string kind = tk.word();
    MirapBlock blk;
    blk.f0 = f;
    if (kind == "scalar") {
      if (f != 0) throw std::runtime_error("MIRAP model file: scalar block must come first");
      m.n_scalar = tk.integer();
      f += m.n_scalar;
      blk.kind = MirapBlock::SCALAR;
      blk.n = m.n_scalar;
    } else if (kind == "gram") {
      const int l = tk.integer(), n = tk.integer();
      blk.kind = MirapBlock::GRAM;
      blk.l1 = l;
      blk.n = m.W[l];
      blk.regular = n == m.W[l] * (m.W[l] + 1) / 2;
      int r1 = 0, r2 = 0;                // the expected entry (upper triangle, row by row)
      for (int r = 0; r < n; r++, f++) {
        const int c1 = tk.integer(), c2 = tk.integer();
        const double s = tk.real();
        blk.regular = blk.regular && c1 == r1 && c2 == r2 &&
            std::fabs(s - (c1 == c2 ? 1.0 : std::sqrt(2.0))) < 1e-6;
        if (++r2 == m.W[l]) r2 = ++r1;
        for (int mm = 0; mm < 2 * l + 1; mm++) {
          m.quad_f.push_back(f);
          m.quad_u.push_back(zx(l, mm, c1));
          m.quad_v.push_back(zx(l, mm, c2));
          m.quad_c.push_back(s);
        }
      }
    } else if (kind == "triple") {
      const int l1 = tk.integer(), l2 = tk.integer(), l3 = tk.integer();
      const int nnz = tk.integer(), F = tk.integer();
      std::vector<int> ii(nnz), jj(nnz), kk(nnz);
      std::vector<double> gg(nnz);
      for (int r = 0; r < nnz; r++) {
        ii[r] = tk.integer(); jj[r] = tk.integer(); kk[r] = tk.integer(); gg[r] = tk.real();
      }
      blk.kind = MirapBlock::TRIPLE;
      blk.l1 = l1; blk.l2 = l2; blk.l3 = l3;
      blk.n = F;
      blk.nz_i = ii; blk.nz_j = jj; blk.nz_k = kk; blk.nz_g = gg;
      const int deg[3] = {l1, l2, l3}, Kt[3] = {m.K[l1], m.K[l2], m.K[l3]};
      std::vector<std::vector<int>> want;
      std::vector<double> wsc;
      sym_entries(deg, Kt, 3, want, wsc);
      blk.regular = (int) want.size() == F;
      for (int e = 0; e < F; e++, f++) {
        const int a = tk.integer(), bb = tk.integer(), c = tk.integer();
        const double s = tk.real();
        blk.regular = blk.regular && want[e][0] == a && want[e][1] == bb && want[e][2] == c &&
            std::fabs(wsc[e] - s) < 1e-6;
        for (int r = 0; r < nnz; r++) {
          m.cub_f.push_back(f);
          m.cub_u.push_back(zp(l1, ii[r], a));
          m.cub_v.push_back(zp(l2, jj[r], bb));
          m.cub_w.push_back(zp(l3, kk[r], c));
          m.cub_c.push_back(s * gg[r]);
        }
      }
    } else if (kind == "coupling") {
      const int l1 = tk.integer(), l2 = tk.integer(), LL = tk.integer();
      const int F = tk.integer();
      std::vector<int> aa(F), bb(F);
      for (int e = 0; e < F; e++) { aa[e] = tk.integer(); bb[e] = tk.integer(); }
      blk.kind = MirapBlock::COUPLING;
      blk.l1 = l1; blk.l2 = l2; blk.l3 = LL;
      blk.n = F;
      {
        const int deg[2] = {l1, l2}, Kt[2] = {m.K[l1], m.K[l2]};
        std::vector<std::vector<int>> want;
        std::vector<double> wsc;
        sym_entries(deg, Kt, 2, want, wsc);
        blk.regular = (int) want.size() == F;
        for (int e = 0; e < F && blk.regular; e++) blk.regular = want[e][0] == aa[e] && want[e][1] == bb[e];
      }
      std::vector<std::vector<int>> mi(2 * LL + 1), mj(2 * LL + 1);
      std::vector<std::vector<double>> mg(2 * LL + 1);
      for (int mm = 0; mm < 2 * LL + 1; mm++) {
        const int n = tk.integer();
        for (int r = 0; r < n; r++) {
          mi[mm].push_back(tk.integer());
          mj[mm].push_back(tk.integer());
          mg[mm].push_back(tk.real());
          blk.nz_i.push_back(mi[mm].back());
          blk.nz_j.push_back(mj[mm].back());
          blk.nz_k.push_back(mm);
          blk.nz_g.push_back(mg[mm].back());
        }
      }
      for (int e = 0; e < F; e++, f++) {
        for (int mm = 0; mm < 2 * LL + 1; mm++) {
          const int k = m.n_inter++;
          for (size_t r = 0; r < mi[mm].size(); r++) {
            m.inter_k.push_back(k);
            m.inter_u.push_back(zp(l1, mi[mm][r], aa[e]));
            m.inter_v.push_back(zp(l2, mj[mm][r], bb[e]));
            m.inter_c.push_back(mg[mm][r]);
          }
          m.sq_f.push_back(f);
          m.sq_k.push_back(k);
        }
      }
    } else if (kind == "diag") {
      const int l = tk.integer(), w = tk.integer();
      blk.kind = MirapBlock::DIAG;
      blk.l1 = l;
      blk.n = w;
      blk.regular = w == m.W[l];
      for (int c = 0; c < w; c++, f++)
        for (int mm = 0; mm < 2 * l + 1; mm++) {
          m.quad_f.push_back(f);
          m.quad_u.push_back(zx(l, mm, c));
          m.quad_v.push_back(zx(l, mm, c));
          m.quad_c.push_back(1.0);
        }
    } else if (kind == "diag_triple") {
      const int l1 = tk.integer(), l2 = tk.integer(), l3 = tk.integer();
      const int C = tk.integer(), nnz = tk.integer();
      std::vector<int> ii(nnz), jj(nnz), kk(nnz);
      std::vector<double> gg(nnz);
      for (int r = 0; r < nnz; r++) {
        ii[r] = tk.integer(); jj[r] = tk.integer(); kk[r] = tk.integer(); gg[r] = tk.real();
      }
      blk.kind = MirapBlock::DIAG_TRIPLE;
      blk.l1 = l1; blk.l2 = l2; blk.l3 = l3;
      blk.n = C;
      blk.nz_i = ii; blk.nz_j = jj; blk.nz_k = kk; blk.nz_g = gg;
      blk.regular = C == std::min(m.W[l1], std::min(m.W[l2], m.W[l3]));
      for (int c = 0; c < C; c++, f++)
        for (int r = 0; r < nnz; r++) {
          m.cub_f.push_back(f);
          m.cub_u.push_back(zx(l1, ii[r], c));
          m.cub_v.push_back(zx(l2, jj[r], c));
          m.cub_w.push_back(zx(l3, kk[r], c));
          m.cub_c.push_back(gg[r]);
        }
    } else if (kind == "norm" && allow_norm) {
      m.f_s0 = f++;
      m.f_sa = f++;
      blk.kind = MirapBlock::NORM;
      blk.n = 2;
    } else {
      throw std::runtime_error("MIRAP model file: unknown feature block " + kind);
    }
    m.blocks.push_back(blk);
  }
  tk.expect("descriptor");
  m.D = tk.integer();
  if (m.D != f) throw std::runtime_error("MIRAP model file: descriptor size does not match its blocks");
}

// one "message t" block (see MirapMessage and mirap/export.py)
void parse_message(Tokens &tk, MirapMessage &ms, int t, int T)
{
  tk.expect("message");
  if (tk.integer() != t) throw std::runtime_error("MIRAP model file: message layers out of order");
  tk.expect("cutoff");
  ms.rc = tk.real();
  tk.expect("basis");
  ms.KM = tk.integer();
  tk.expect("widths");
  const int nw = tk.integer();
  MirapProgram &ro = ms.ro;
  ro.L = nw - 1;
  if (ro.L < 0 || ro.L > MAX_L) throw std::runtime_error("MIRAP model file: unsupported message l_max");
  ms.Wr = 0;
  for (int l = 0; l <= ro.L; l++) {
    ro.W[l] = tk.integer();
    ms.Wr = ro.W[l] > ms.Wr ? ro.W[l] : ms.Wr;
  }
  tk.expect("coef");
  tk.reals(ms.coef, (size_t) T * T * ms.KM * ms.Wr);
  tk.expect("feature_net");
  ms.hidden = tk.integer();
  ms.k = tk.integer();
  ms.d_in = tk.integer();
  if (ms.hidden < 0 || ms.k < ms.Wr) throw std::runtime_error("MIRAP model file: message feature net sizes");
  const int n1 = ms.hidden > 0 ? ms.hidden : ms.k;
  tk.expect("w1");
  tk.reals(ms.w1, (size_t) ms.d_in * n1);
  tk.expect("b1");
  tk.reals(ms.b1, (size_t) T * n1);
  ms.w2.clear();
  if (ms.hidden > 0) {
    tk.expect("w2");
    tk.reals(ms.w2, (size_t) ms.hidden * ms.k);
  }
  parse_readout(tk, ro, false);
  if (ro.n_scalar != ro.W[0]) throw std::runtime_error("MIRAP model file: message readout needs W_0 scalars");
  ms.S = ro.W[0] + ro.S_ang;
  tk.expect("m_mean");
  tk.reals(ms.m_mean, ro.D);
  tk.expect("m_inv_std");
  tk.reals(ms.m_inv_std, ro.D);
}

void parse_mirap(Tokens &tk, MirapHost &m)
{
  tk.expect("mirap");
  const int version = tk.integer();
  if (version == 5 || version == 6)
    throw std::runtime_error("MIRAP model file: pair_style mirap/kk does not read 'mirap " + std::to_string(version) +
                             (version == 5 ? "', a model with magnetic moments (use MDAPY's calculator MIRAP)"
                                           : "', a MIRAP-X model (use MDAPY's calculator MIRAP, or in LAMMPS "
                                             "pair_style mliap unified or mirap/torch)"));
  if (version != 4)
    throw std::runtime_error("MIRAP model file: unsupported header 'mirap " + std::to_string(version) +
                             "': only 'mirap 4' is read (re-export the model with this version of mirap)");
  tk.expect("types");
  m.T = tk.integer();
  m.types.clear();
  for (int t = 0; t < m.T; t++) m.types.push_back(tk.word());
  const int T = m.T;

  const std::string kw = tk.word();
  m.rc_r_pair.assign(T * T, 0.0);
  m.rc_a_pair.assign(T * T, 0.0);
  if (kw == "cutoff") {
    m.per_type_cutoff = false;
    m.rc_r = tk.real();
    m.rc_a = tk.real();
    for (int p = 0; p < T * T; p++) { m.rc_r_pair[p] = m.rc_r; m.rc_a_pair[p] = m.rc_a; }
  } else if (kw == "cutoff_per_type") {
    m.per_type_cutoff = true;
    tk.integer();
    std::vector<double> v;
    tk.reals(v, 2 * T);
    m.rc_r = m.rc_a = 0.0;
    for (int a = 0; a < T; a++)
      for (int b = 0; b < T; b++) {
        m.rc_r_pair[a * T + b] = 0.5 * (v[2 * a] + v[2 * b]);
        m.rc_a_pair[a * T + b] = 0.5 * (v[2 * a + 1] + v[2 * b + 1]);
      }
    for (int p = 0; p < T * T; p++) {
      if (m.rc_r_pair[p] > m.rc_r) m.rc_r = m.rc_r_pair[p];
      if (m.rc_a_pair[p] > m.rc_a) m.rc_a = m.rc_a_pair[p];
    }
  } else {
    throw std::runtime_error("MIRAP model file: expected a cutoff line, got '" + kw + "'");
  }

  tk.expect("basis");
  m.KR = tk.integer();
  tk.expect("widths");
  const int nw = tk.integer();
  m.L = nw - 1;
  if (m.L < 1 || m.L > MAX_L) throw std::runtime_error("MIRAP model file: unsupported l_max");
  for (int l = 0; l <= m.L; l++) m.W[l] = tk.integer();
  m.WA = m.W[1];
  tk.expect("coef_rad");
  tk.reals(m.coef_rad, (size_t) T * T * m.KR * m.W[0]);
  tk.expect("coef_ang");
  tk.reals(m.coef_ang, (size_t) T * T * m.KR * m.WA);
  parse_readout(tk, m, true);
  tk.expect("q_mean");
  tk.reals(m.q_mean, m.D);
  tk.expect("q_inv_std");
  tk.reals(m.q_inv_std, m.D);

  // message layers: layer t reads the first d_in columns of the
  // net's input [q^, m^(1), ..], and adds its D columns
  m.mp.clear();
  m.D_fit = m.D;
  if (tk.peek() == "message_layers") {
    tk.word();
    const int n = tk.integer();
    if (n < 0 || n > 8) throw std::runtime_error("MIRAP model file: 0..8 message layers");
    m.mp.resize(n);
    for (int t = 0; t < n; t++) {
      parse_message(tk, m.mp[t], t + 1, T);
      if (m.mp[t].d_in != m.D_fit)
        throw std::runtime_error("MIRAP model file: message layer " + std::to_string(t + 1) + " reads " +
                                 std::to_string(m.mp[t].d_in) + " inputs, the layers before it give " +
                                 std::to_string(m.D_fit));
      m.mp[t].qoff = m.D_fit;
      m.D_fit += m.mp[t].ro.D;
    }
  }

  // composition experts: the layers with K weight sets
  m.n_exp = 0;
  for (int n = 0; n < 4; n++) {
    m.exp_layer[n] = 0;
    m.exp_w[n].clear();
    m.exp_b[n].clear();
  }
  if (tk.peek() == "experts") {
    tk.word();
    m.n_exp = tk.integer();
    const int ne = tk.integer();
    if (m.n_exp < 2 || ne < 1 || ne > 4) throw std::runtime_error("MIRAP model file: bad experts line");
    for (int i = 0; i < ne; i++) {
      const int l = tk.integer();
      if (l < 0 || l > 3) throw std::runtime_error("MIRAP model file: bad expert layer");
      m.exp_layer[l] = 1;
    }
  }
  tk.expect("fitting");
  m.n_layers = tk.integer();
  if (m.n_layers < 1 || m.n_layers > 4) throw std::runtime_error("MIRAP model file: 1..4 hidden layers");
  for (int n = 0; n < m.n_layers; n++) m.H[n] = tk.integer();
  for (int n = m.n_layers; n < 4; n++)
    if (m.exp_layer[n]) throw std::runtime_error("MIRAP model file: an expert layer beyond the net");
  const int HL = m.H[m.n_layers - 1];
  for (int n = 0; n < m.n_layers; n++) {
    // layer 0: W_1 (D_fit*H_1) and the per-element bias (T*H_1); an expert layer: K such blocks
    const size_t sw = (size_t) (n ? m.H[n - 1] : m.D_fit) * m.H[n], sb = (size_t) (n ? 1 : T) * m.H[n];
    if (!m.exp_layer[n]) {
      tk.reals(m.fit_w[n], sw);
      tk.reals(m.fit_b[n], sb);
      continue;
    }
    std::vector<double> w, b;
    for (int k = 0; k < m.n_exp; k++) {
      tk.reals(w, sw);
      tk.reals(b, sb);
      m.exp_w[n].insert(m.exp_w[n].end(), w.begin(), w.end());
      m.exp_b[n].insert(m.exp_b[n].end(), b.begin(), b.end());
    }
  }
  tk.reals(m.w_out, (size_t) T * HL);
  tk.reals(m.e_ref, (size_t) T);
  m.has_linear = 0;
  m.linear.clear();
  if (tk.peek() == "linear") {
    tk.word();
    m.has_linear = 1;
    tk.reals(m.linear, (size_t) T * m.D_fit);
  }
  if (m.n_exp) {
    tk.expect("gate");
    m.gate_E = tk.integer();
    m.gate_H = tk.integer();
    if (m.gate_E < 1 || m.gate_H < 1) throw std::runtime_error("MIRAP model file: bad gate sizes");
    tk.reals(m.g_emb, (size_t) T * m.gate_E);
    tk.reals(m.g_w1, (size_t) m.gate_E * m.gate_H);
    tk.reals(m.g_b1, (size_t) m.gate_H);
    tk.reals(m.g_w2, (size_t) m.gate_H * m.n_exp);
    tk.reals(m.g_b2, (size_t) m.n_exp);
    // until the pair style knows the composition: the experts' mean (finite weights)
    std::vector<double> even(T, 1.0);
    merge_experts(m, even);
  }
  m.has_zbl = 0;
  m.zbl.clear();
  if (tk.peek() == "zbl") {
    tk.word();
    m.has_zbl = 1;
    tk.reals(m.zbl, (size_t) T * T * 12);
  }
  m.has_takeover = 0;
  m.takeover.clear();
  if (tk.peek() == "takeover") {
    tk.word();
    m.has_takeover = 1;
    tk.reals(m.takeover, (size_t) T * T * 2);
    for (size_t p = 0; p < (size_t) T * T; p++)
      if (!(m.takeover[2 * p] >= 0 && m.takeover[2 * p] < m.takeover[2 * p + 1]))
        throw std::runtime_error("MIRAP model file: takeover needs 0 <= r_in < r_out for every pair");
  }
  tk.expect("end");
}

}  // namespace

void read_mirap(const std::string &path, MirapHost &m)
{
  std::ifstream in(path);
  if (!in) throw std::runtime_error("cannot open MIRAP model file " + path);
  Tokens tk(in);
  parse_mirap(tk, m);
}

void read_mirap(std::FILE *fp, MirapHost &m)
{
  FileBuf buf(fp);
  std::istream in(&buf);
  Tokens tk(in);
  parse_mirap(tk, m);
}

void select_types(MirapHost &m, const std::vector<int> &keep)
{
  const int T = m.T, n = (int) keep.size();
  if (n == 0) throw std::runtime_error("MIRAP model: no element selected");
  for (int k : keep)
    if (k < 0 || k >= T) throw std::runtime_error("MIRAP model: element index out of range");
  auto pairs = [&](const std::vector<double> &src, size_t block) {
    std::vector<double> out((size_t) n * n * block);
    for (int a = 0; a < n; a++)
      for (int b = 0; b < n; b++)
        std::copy_n(src.begin() + ((size_t) keep[a] * T + keep[b]) * block, block,
                    out.begin() + ((size_t) a * n + b) * block);
    return out;
  };
  auto elems = [&](const std::vector<double> &src, size_t block) {
    std::vector<double> out((size_t) n * block);
    for (int a = 0; a < n; a++)
      std::copy_n(src.begin() + (size_t) keep[a] * block, block, out.begin() + (size_t) a * block);
    return out;
  };
  m.coef_rad = pairs(m.coef_rad, (size_t) m.KR * m.W[0]);
  m.coef_ang = pairs(m.coef_ang, (size_t) m.KR * m.WA);
  m.rc_r_pair = pairs(m.rc_r_pair, 1);
  m.rc_a_pair = pairs(m.rc_a_pair, 1);
  if (m.has_zbl) m.zbl = pairs(m.zbl, 12);
  if (m.has_takeover) m.takeover = pairs(m.takeover, 2);
  if (m.per_type_cutoff) {
    m.rc_r = *std::max_element(m.rc_r_pair.begin(), m.rc_r_pair.end());
    m.rc_a = *std::max_element(m.rc_a_pair.begin(), m.rc_a_pair.end());
  }
  m.fit_b[0] = elems(m.fit_b[0], m.H[0]);
  m.w_out = elems(m.w_out, m.H[m.n_layers - 1]);
  m.e_ref = elems(m.e_ref, 1);
  if (m.has_linear) m.linear = elems(m.linear, m.D_fit);
  if (m.n_exp) {
    m.g_emb = elems(m.g_emb, m.gate_E);
    if (m.exp_layer[0]) {                  // the per-element bias of each expert's layer 0
      const size_t blk = (size_t) T * m.H[0];
      std::vector<double> out;
      for (int k = 0; k < m.n_exp; k++) {
        const std::vector<double> bk(m.exp_b[0].begin() + k * blk, m.exp_b[0].begin() + (k + 1) * blk);
        const std::vector<double> sk = elems(bk, m.H[0]);
        out.insert(out.end(), sk.begin(), sk.end());
      }
      m.exp_b[0] = out;
    }
  }
  for (auto &ms : m.mp) {
    ms.coef = pairs(ms.coef, (size_t) ms.KM * ms.Wr);
    ms.b1 = elems(ms.b1, ms.hidden > 0 ? ms.hidden : ms.k);
  }
  std::vector<std::string> names;
  for (int k : keep) names.push_back(m.types[k]);
  m.types = names;
  m.T = n;
}

std::vector<double> merge_experts(MirapHost &m, const std::vector<double> &amount)
{
  const int T = m.T, K = m.n_exp, E = m.gate_E, H = m.gate_H;
  if (!K) return {};
  if ((int) amount.size() != T) throw std::runtime_error("merge_experts: one amount per element");
  double tot = 0;
  for (double a : amount) tot += a;
  if (!(tot > 0)) throw std::runtime_error("merge_experts: no atoms of the model's elements");
  // cbar = sum_t c_t e_t, z = silu(cbar w1 + b1), alpha = softmax(z w2 + b2)
  std::vector<double> cbar(E, 0.0), z(H), a(K);
  for (int t = 0; t < T; t++)
    for (int e = 0; e < E; e++) cbar[e] += amount[t] / tot * m.g_emb[(size_t) t * E + e];
  for (int h = 0; h < H; h++) {
    double s = m.g_b1[h];
    for (int e = 0; e < E; e++) s += cbar[e] * m.g_w1[(size_t) e * H + h];
    z[h] = s / (1.0 + std::exp(-s));
  }
  double amax = -1e300;
  for (int k = 0; k < K; k++) {
    double s = m.g_b2[k];
    for (int h = 0; h < H; h++) s += z[h] * m.g_w2[(size_t) h * K + k];
    a[k] = s;
    amax = s > amax ? s : amax;
  }
  double asum = 0;
  for (int k = 0; k < K; k++) asum += (a[k] = std::exp(a[k] - amax));
  for (int k = 0; k < K; k++) a[k] /= asum;
  for (int n = 0; n < m.n_layers; n++) {
    if (!m.exp_layer[n]) continue;
    const size_t sw = m.exp_w[n].size() / K, sb = m.exp_b[n].size() / K;
    m.fit_w[n].assign(sw, 0.0);
    m.fit_b[n].assign(sb, 0.0);
    for (int k = 0; k < K; k++) {
      for (size_t i = 0; i < sw; i++) m.fit_w[n][i] += a[k] * m.exp_w[n][k * sw + i];
      for (size_t i = 0; i < sb; i++) m.fit_b[n][i] += a[k] * m.exp_b[n][k * sb + i];
    }
  }
  return a;
}

namespace {
// each weight into the checksum, rounded to float32, as one 32-bit word: the rounding keeps the
// last-bit differences of the coefficients between platforms (the Gaunt coefficients come from a
// quadrature) out of the checksum
template <class Add> void add_weights(Add &add, const std::vector<double> &w)
{
  for (const double v : w) {
    const float f = (float) v;
    unsigned int u;
    std::memcpy(&u, &f, sizeof u);
    add((long long) u);
  }
}
}  // namespace

unsigned long long program_checksum(const MirapHost &m)
{
  unsigned long long h = 1469598103934665603ULL;
  auto add = [&h](long long v) {
    const unsigned int u = (unsigned int) (v & 0xFFFFFFFFLL);
    for (int sh = 0; sh < 32; sh += 8) {
      h ^= (u >> sh) & 0xFFu;
      h *= 1099511628211ULL;
    }
  };
  // (not the number of elements: one generated readout serves any number of them)
  add(m.KR); add(m.L);
  for (int l = 0; l <= m.L; l++) add(m.W[l]);
  for (int l = 1; l <= m.L; l++) add(m.K[l]);
  for (int l = 1; l <= m.L; l++) add(m.probe_identity[l]);
  add(m.n_scalar); add(m.f_s0); add(m.f_sa);
  add(m.D); add(m.n_inter); add(m.Z_size);
  add((long long) m.quad_f.size()); add((long long) m.cub_f.size());
  add((long long) m.inter_k.size()); add((long long) m.sq_f.size());
  for (size_t t = 0; t < m.quad_f.size(); t++) { add(m.quad_f[t]); add(m.quad_u[t]); add(m.quad_v[t]); }
  for (size_t t = 0; t < m.cub_f.size(); t++) {
    add(m.cub_f[t]); add(m.cub_u[t]); add(m.cub_v[t]); add(m.cub_w[t]);
  }
  for (size_t t = 0; t < m.inter_k.size(); t++) { add(m.inter_k[t]); add(m.inter_u[t]); add(m.inter_v[t]); }
  for (size_t t = 0; t < m.sq_f.size(); t++) { add(m.sq_f[t]); add(m.sq_k[t]); }
  // the term weights, literals in the generated code
  add_weights(add, m.quad_c);
  add_weights(add, m.cub_c);
  add_weights(add, m.inter_c);
  return h;
}

unsigned long long message_checksum(const MirapHost &m, int t)
{
  const MirapMessage &ms = m.mp.at(t);
  const MirapProgram &p = ms.ro;
  unsigned long long h = 1469598103934665603ULL;
  auto add = [&h](long long v) {
    const unsigned int u = (unsigned int) (v & 0xFFFFFFFFLL);
    for (int sh = 0; sh < 32; sh += 8) {
      h ^= (u >> sh) & 0xFFu;
      h *= 1099511628211ULL;
    }
  };
  // a "message" tag and the sizes (not the layer's place in the net's input:
  // layers of one architecture share a generated readout)
  add(0x6d657373); add(ms.KM); add(p.L);
  for (int l = 0; l <= p.L; l++) add(p.W[l]);
  for (int l = 1; l <= p.L; l++) add(p.K[l]);
  for (int l = 1; l <= p.L; l++) add(p.probe_identity[l]);
  add(p.n_scalar); add(p.D); add(p.n_inter); add(p.Z_size);
  add((long long) p.quad_f.size()); add((long long) p.cub_f.size());
  add((long long) p.inter_k.size()); add((long long) p.sq_f.size());
  for (size_t i = 0; i < p.quad_f.size(); i++) { add(p.quad_f[i]); add(p.quad_u[i]); add(p.quad_v[i]); }
  for (size_t i = 0; i < p.cub_f.size(); i++) { add(p.cub_f[i]); add(p.cub_u[i]); add(p.cub_v[i]); add(p.cub_w[i]); }
  for (size_t i = 0; i < p.inter_k.size(); i++) { add(p.inter_k[i]); add(p.inter_u[i]); add(p.inter_v[i]); }
  for (size_t i = 0; i < p.sq_f.size(); i++) { add(p.sq_f[i]); add(p.sq_k[i]); }
  add_weights(add, p.quad_c);
  add_weights(add, p.cub_c);
  add_weights(add, p.inter_c);
  return h;
}

}  // namespace MIRAPKK
