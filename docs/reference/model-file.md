# Model file format

`mirap export` writes the model as a whitespace-separated text
file. Each block starts with a keyword and its sizes, followed by its
numbers. The LAMMPS pair style (`kokkos/src/mirap_model_kk.cpp`) and the
Python reader (`mirap.export.read_mirap`) parse the same format, and
`mirap.export.energy_from_file` evaluates it.

```text
mirap 4
types T name_1 .. name_T
cutoff rc_R rc_A                      (or: cutoff_per_type T rR_1 rA_1 ..)
basis K                               radial and angular Chebyshev size
widths L+1 W_0 .. W_L
coef_rad  T*T*K*W_0 numbers           [a][b][k][c]
coef_ang  T*T*K*W_1 numbers           [a][b][k][c]; degree l uses the channels c < W_l
mix l W  + W*W numbers                (l = 1..L; X~ = X + X M, M[c][c'])
probe l W K  + W*K numbers            (K == W: identity, no numbers)
features n_blocks
  scalar W_0
  gram l n              + n rows: c1 c2 scale
  triple l1 l2 l3 nnz F + nnz rows: i j k g  + F rows: a b c scale
  coupling l1 l2 L F    + F rows: a b  + for m = 0..2L: nnz_m + rows i j g
  diag l W
  diag_triple l1 l2 l3 C nnz + nnz rows: i j k g
  norm                  (2 features: s_0, s_A)
descriptor D
q_mean D numbers
q_inv_std D numbers
message_layers n                      (MIRAP-MP models only)
  message t                           (t = 1..n)
    cutoff r_M
    basis K
    widths L+1 W_0 .. W_L
    coef T*T*K*W_r numbers            [a][b][k][c], W_r = max W_l
    feature_net H k d_in              hidden width (0: linear), channels of h, inputs
    w1 d_in*n_1 numbers               [in][out], n_1 = H (k when linear)
    b1 T*n_1 numbers                  per element
    w2 H*k numbers                    (H > 0 only)
    mix / probe / features            as above (no norm block)
    descriptor D_t
    m_mean D_t numbers
    m_inv_std D_t numbers
experts K n l_1 .. l_n                (optional) the hidden layers l (0-based) with K
                                      composition experts
fitting n_layers H_1 .. H_n           SiLU, one net for all elements
  W_1 (D_fit*H_1, [in][out]), b_1 per element (T*H_1), further layers W b,
  w_out per element (T*H_n), e_ref (T);   D_fit = D + D_1 + .. + D_n
  (an expert layer: K blocks W b in turn)
linear T*D_fit numbers                (optional) the readout's linear term, per element [t][d]
gate E H_g + T*E + E*H_g + H_g + H_g*K + K numbers
                                      (with experts) element embedding, w1 b1 w2 b2
zbl T*T*12 numbers                    (optional) per pair [a][b]: K_C Z_a Z_b,
                                      1/screening length, r_inner, r_outer,
                                      a_1 b_1 .. a_4 b_4; on the angular pairs
end
```

Conventions:

- **Pair tables** `[a][b][k][c]`: centre element $a$, neighbour element
  $b$, basis function $k$, channel $c$. The radial amplitude of the pair is
  $\chi(r)\sum_k C^{ab}_{kc} f_k(r)$
  ([Theory](../theory.md#film-radial-functions)).
- **Feature blocks** list the invariants in descriptor order, with the index
  tables of the nonzero Gaunt coefficients. The parser flattens them into
  term lists over one per-atom buffer (the mixed moments and the probes).
  An FNV-1a checksum of that program identifies the architecture for the
  [generated readout](kernel.md#one-build-for-every-model).
- **Fitting weights** are stored `[in][out]`, and applied as
  `h_out = SiLU(h_in W + b)`. The envelope is the cosine one,
  $\chi(r) = \tfrac12(\cos(\pi r / r_c) + 1)$, the angular amplitudes are shared
  by the degrees, and the moments are divided by $\sqrt{\sum_j \chi^2 + 1/4}$ of
  their list (the coordination); there are no keywords for them.
- **Linear term** (`readout_linear`): $U_i \mathrel{+}= \hat{\mathbf x}_i \cdot \mathbf v_{t_i}$
  on the net's input $\hat{\mathbf x}_i$ (without the element embedding).
- **Composition experts**: the pair style merges the expert layers,
  $W = \sum_k \alpha_k W_k$ and $b = \sum_k \alpha_k b_k$, with
  $\alpha = \mathrm{softmax}(\mathrm{silu}(\bar{\mathbf c}\, w_1 + b_1)\, w_2 + b_2)$
  and $\bar{\mathbf c} = \sum_t c_t \mathbf e_t$ over the element fractions
  $c_t$ of the simulated atoms ([Molecular dynamics](../md/lammps.md#composition-experts)).
- **ZBL** is optional and applies to the angular pairs within
  $\min(r_\text{outer}, r_\text{A})$.
- **Message layers** (MIRAP-MP, `mirap/mp.py`). Layer $t$ computes per-atom
  features from the first `d_in` columns of the fitting net's input
  $[\hat{\mathbf q}, \hat{\mathbf m}^{(1)}, \dots]$:
  $\mathbf h = \mathrm{silu}(\mathbf x W_1 + \mathbf b_{1,t}) W_2$ (or
  $\mathbf x W_1 + \mathbf b_{1,t}$ when `H` is 0). Its moments are
  $A_i[c, lm] = s_i^{-1} \sum_{j:\,r_{ij} < r_M} \Phi_c(r_{ij})\, Y_{lm}(\hat r_{ij})\, h_j[c]$
  ($A[c, 00]$ without the harmonic; degree $l$ uses the channels
  $c < W_l$; $s_i = \sqrt{\sum_j \chi^2 + 1/4}$), with
  $\Phi_c = \chi \sum_k C_{kc} f_k$ the same for every pair of elements (the
  `coef` table repeats the same $C$ for each pair). The readout of the moments uses the same
  feature blocks, and $\hat{\mathbf m} = (\mathbf m - \mu)\,/\sigma$ fills
  the next $D_t$ columns of the net's input. The kernel's generated readout
  identifies a layer's program by its own checksum; layers of one
  architecture share it.

The header `mirap 4` is the format version, the same for local models and for
models with message layers (announced by `message_layers`).

## Models with magnetic moments

A model with [`spin`](../guide/input-parameters.md#magnetic-moments-spin) has the
header `mirap 5` and these further keywords. The Python reader and MDAPY take
every header; the LAMMPS pair style reads `mirap 4` only and refuses the file.

```text
mirap 5                               instead of `mirap 4`: moments are an input
..
coef_ang ..
spin S+1 W^s_0 .. W^s_S               channels of the spin moments of degree 0..S
spin_quadrupole W_q                   channels of Q (0: none)
spin_geometry G                       degree l >= 1 is contracted with G_l = min(G, W_l)
                                      channels of the geometric moments
spin_cutoff r_s                       (Å) a pair's spin radial functions end at
                                      r^s_c = min(r_s, r_c), r_c the cutoff of its list
coef_spin_rad T*T*K*(W^s_0+W_q)       [a][b][k][c]; radial list: degree 0, then Q
coef_spin_ang T*T*K*W^s_1             [a][b][k][c]; angular list, degree l uses c < W^s_l
                                      (S >= 1 only)
spin_range T numbers                  (optional) the largest |m| of every element in the
                                      training data (Bohr magneton); 0: it never had a
                                      moment there. Without the line: not known
mix ..
features n_blocks                     the last block (after norm):
  spin F                              the F features below, in this order
```

The input is the moment $\mathbf m_i$ of every atom (μB), the output besides the
forces $-\partial E/\partial\mathbf m_i$ (eV/μB). The spin features are given term by
term in the docstring of `mirap/export.py`.

## MIRAP-X

A model with [`xnet`](../guide/input-parameters.md#mirap-x-xnet) has the header
`mirap 6`. Its equivariant layers follow `q_inv_std`:

```text
mirap 6                               instead of `mirap 4`
..
q_inv_std ..
equivariant C L M n K H h F           channels, degree, orders m <= M, layers, basis size,
                                      width of the edge embedding, heads, hidden width of
                                      the feed-forward net
cutoff r_X                            the layers see the angular pairs with r < r_X
init C*D + T*C numbers                W, b per element
paths n                               products of degrees l1, l2 -> l3
  l1 l2 l3 nnz                        + nnz rows: a b k g
layer k                               (k = 1..n) the numbers of the layer, in the order of
                                      the docstring of `mirap/export.py`
out (L+1)*C numbers                   scales of the last norm
experts ..                            or fitting: D_fit = D + C
```

The matrices of these layers are stored `[out][in]`, unlike those of the fitting
net, and all numbers of the file have 17 significant digits. The docstring of
`mirap/export.py` lists the blocks of a layer and its equations;
`mirap.export.energy_from_file` evaluates them. There are no message layers and
no magnetic moments in such a file.
