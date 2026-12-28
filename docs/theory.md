# Model equations

This page defines the MIRAP model and its training as the code computes
them (`mirap/radial.py`, `model.py`, `readout.py`, `coupling.py`,
`mole.py`, `mp.py`, `train.py`, `optim.py`). The configuration keys that
set each quantity are given in `code` font
([Input parameters](guide/input-parameters.md)).

## Overview

The potential energy of a structure is

$$
U = \sum_i U_i + U_\text{ZBL},
$$

where $U_i$ is the energy of atom $i$ and $U_\text{ZBL}$ an optional
short-range repulsion. For atom $i$ of element $t_i$:

1. one pass over its neighbours accumulates radial–angular **moments**;
2. the moments are contracted into a vector $\mathbf q_i$ of invariants
   (the **descriptor**) and standardised to $\hat{\mathbf q}_i$;
3. optional **message layers** add features $\hat{\mathbf m}^{(1)}_i,
   \dots$ computed from the neighbours' representations;
4. one **fitting network**, shared by all elements, maps the features and
   an element embedding to $U_i$.

Pair vectors are $\mathbf r_{ij} = \mathbf r_j - \mathbf r_i$, with length
$r_{ij}$ and direction $\hat{\mathbf r}_{ij}$. Every structure is treated
as periodic.

## Cutoffs and radial basis

Two neighbour lists are used: a radial list within $r_\text{R}$
(`cutoff_radial`) for the scalar moments and an angular list within
$r_\text{A}$ (`cutoff_angular`) for the directional ones. With
per-element cutoffs (`cutoff_radial_per_type`, `cutoff_angular_per_type`)
the pair $(a, b)$ uses the mean of the two elements' values,
$r_\text{c}^{ab} = \tfrac12 (r_\text{c}^a + r_\text{c}^b)$.

For a pair at distance $r$ and cutoff $r_\text{c}$, the envelope and the
Chebyshev basis are

$$
\chi(r) = \begin{cases} \tfrac12\big[1 + \cos(\pi r / r_\text{c})\big] & r < r_\text{c} \\ 0 & r \ge r_\text{c} \end{cases},
\qquad
f_k(r) = \tfrac12\big[T_k(y) + 1\big],\quad y = 2\,(r / r_\text{c} - 1)^2 - 1,
$$

for $k = 0, \dots, K-1$ (`n_basis`), with $T_k$ the Chebyshev
polynomials of the first kind.

## Film radial functions

There are two independent sets of radial functions: a scalar set with $W_0$
channels on the radial list, and an angular set with $W_1$ channels on the
angular list. Each set has shared channel functions and $R$ shared modes
(`film_modes`),

$$
\Phi_c(r) = \chi(r) \sum_{k} W_{kc}\, f_k(r),
\qquad
\varphi_\mu(r) = \chi(r) \sum_{k} V_{k\mu}\, f_k(r),
\qquad \mu = 1, \dots, R,
$$

modulated by the element $b$ of the neighbour:

$$
\Phi^{b}_c(r) = \big(1 + \gamma^{b}_c\big)\,\Phi_c(r)
               + \beta^{b}_c\,\chi(r)
               + \sum_{\mu=1}^{R} U^{b}_{c\mu}\, \varphi_\mu(r) .
$$

$\gamma$, $\beta$ and $U$ are tables with one row per neighbour element;
the centre element reaches the energy through the fitting network's element
embedding. The form is linear in the basis, so after
training each function is a plain Chebyshev expansion $\chi \sum_k
C^{b}_{kc} f_k$ with $C^{b}_{kc} = (1 + \gamma^{b}_c) W_{kc} + \sum_\mu
U^{b}_{c\mu} V_{k\mu} + \delta_{k0}\, \beta^{b}_c$ ($f_0 = 1$); the model
file stores it per element pair $(a, b)$, the same for every centre $a$
([Export](reference/export.md#what-the-export-folds)).

## Moments

With `widths` $= [W_0, W_1, \dots, W_L]$ ($L = l_\text{max}$, $W_l \le
W_1$ for $l \ge 1$), the moments of atom $i$ are

$$
A^i_{0c} = \sum_{j:\, r_{ij} < r_\text{R}} \Phi^{t_j}_{c}(r_{ij}),
\qquad c = 1, \dots, W_0,
$$

$$
A^i_{lmc} = \sum_{j:\, r_{ij} < r_\text{A}} \Psi^{t_j}_{c}(r_{ij})\;
            Y_{lm}(\hat{\mathbf r}_{ij}),
\qquad l = 1, \dots, L,\quad c = 1, \dots, W_l ,
$$

where $\Phi$ is the scalar set and $\Psi$ the angular set: degree $l$ uses
the first $W_l$ channels of the angular set. $Y_{lm}$ are real spherical
harmonics in the Schmidt semi-normalisation,
$\sum_m Y_{lm}(\mathbf u) Y_{lm}(\mathbf v) = P_l(\mathbf u \cdot \mathbf v)$,
so every degree block has the same scale.

**Coordination normalisation.** The moments are divided by a
smooth neighbour count of their list,

$$
s^i_0 = \Big(\sum_{j:\, r_{ij} < r_\text{R}} \chi(r_{ij})^2 + \tfrac14\Big)^{1/2},
\qquad
s^i_\text{A} = \Big(\sum_{j:\, r_{ij} < r_\text{A}} \chi(r_{ij})^2 + \tfrac14\Big)^{1/2},
$$

$A_{0} \to A_{0} / s_0$ and $A_{l} \to A_{l} / s_\text{A}$ for $l \ge 1$,
and $s_0$, $s_\text{A}$ are appended to the descriptor as two more
features.

**Implementation.** For up to 16 elements the code sums the radial basis
per neighbour element first and applies the channel map $\Phi^{b}$ per
atom, which is the same function at less cost; for more elements it
applies the map per pair.

## Invariant readout

Write the moments of degree $l$ as a $(2l+1) \times W_l$ matrix $X_l$.
Two learned linear maps act on each degree $l \ge 1$:

- the **channel mix**: $\tilde X_l = X_l + X_l M_l$, with $M_l$
  a $W_l \times W_l$ matrix initialised to zero;
- the **probes** (`probe_ranks`): $P_l = \tilde X_l V_l$ with $K_l$
  columns. When $K_l = W_l$ the probe is the identity, $P_l = \tilde X_l$.

The contractions use the real Gaunt tensors

$$
\mathcal G^{l_1 l_2 l_3}_{m_1 m_2 m_3} \propto
\int Y_{l_1 m_1} Y_{l_2 m_2} Y_{l_3 m_3}\, d\Omega ,
$$

normalised to unit Frobenius norm, $\sum_{m_1m_2m_3}
(\mathcal G^{l_1l_2l_3}_{m_1m_2m_3})^2 = 1$, with the sign fixed so that
the first nonzero entry is positive. They vanish unless $(l_1, l_2, l_3)$
satisfies the triangle rule and $l_1 + l_2 + l_3$ is even, so every
feature is invariant under rotations and reflections.

The descriptor $\mathbf q_i$ is the concatenation of the following blocks,
in this order. $\nu$ is the correlation order (the number of moment
factors).

| block | $\nu$ | features | count | key |
|---|---|---|---|---|
| scalars | 1 | $A_{0c}$ | $W_0$ | always |
| channel Gram | 2 | $G^l_{cc'} = \lambda_{cc'} \sum_m \tilde X_{lmc} \tilde X_{lmc'}$, $c \le c'$ | $W_l(W_l+1)/2$ | `gram_degrees` |
| bispectrum | 3 | $B_{abc} = \mu_{abc} \sum_{m_1m_2m_3} \mathcal G^{l_1l_2l_3}_{m_1m_2m_3} P_{l_1m_1a} P_{l_2m_2b} P_{l_3m_3c}$ | independent $(a, b, c)$ | `triples` |
| coupled norm | 4 | $\sum_{M} \Big(\sum_{m_1m_2} \mathcal G^{l_1l_2L}_{m_1m_2M} P_{l_1m_1a} P_{l_2m_2b}\Big)^2$ | independent $(a, b)$ | `couplings` |
| Gram diagonal | 2 | $\sum_m \tilde X_{lmc}^2$ | $W_l$ | `diag_degrees` |
| same-channel triple | 3 | $\sum_{m_1m_2m_3} \mathcal G^{l_1l_2l_3}_{m_1m_2m_3} \tilde X_{l_1m_1c} \tilde X_{l_2m_2c} \tilde X_{l_3m_3c}$, $c \le \min(W_{l_1}, W_{l_2}, W_{l_3})$ | $\min_l W_l$ | `diag_triples` |
| normalisers | – | $s_0$, $s_\text{A}$ | 2 | always |

- **Symmetric entries.** When a triple or a coupling repeats a degree,
  the contraction is symmetric in the corresponding probe indices. Only the
  entries with sorted indices within each group of equal degrees are kept.
    - In the Gram block, $\lambda_{cc'} = \sqrt 2$ for $c \ne c'$ and 1
      on the diagonal.
    - In the bispectrum, $\mu_{abc}$ is the square root of the number of
      index tuples the kept entry stands for.
    - With these factors both blocks are isometric to the full symmetric
      tensor.
    - The coupled norms are norms of an equivariant product, not entries of
      a tensor. The kept pairs $a \le b$ are not rescaled.
- **Defaults.**
    - `probe_ranks`: $K_l = W_l$ (no probe).
    - `gram_degrees`: every $l \ge 1$ that is not in `diag_degrees`.
    - `triples`: every coupled triple $1 \le l_1 \le l_2 \le l_3 \le L$.
    - `couplings`: $(2, 1, 1)$ when $L \ge 2$.
    - `diag_degrees` and `diag_triples`: none.

The length of the descriptor is

$$
D = W_0 + \sum_{l \in \text{gram}} \tfrac12 W_l (W_l+1) + n_\text{triples}
  + n_\text{couplings} + \sum_{l \in \text{diag}} W_l
  + \sum_{\text{diag triples}} \min_l W_l + 2 .
$$

**Standardisation.** Before the network every feature is centred and
scaled by its range on the calibration frames:

$$
\hat q_\nu = \frac{q_\nu - \mu_\nu}{\rho_\nu},\qquad
\mu_\nu = \langle q_\nu \rangle,\qquad
\rho_\nu = \max q_\nu - \min q_\nu .
$$

A feature whose range is below $10^{-8}$ of the largest range gets
$\rho_\nu = 1$. The scaling is computed once, before training, from
every training frame, taken in a random order drawn with `seed` + 1.

## Fitting network

One multilayer perceptron for all elements, fed the standardised features
and a learned element embedding $\mathbf e_t$ (`type_embedding_dim`), with
a per-element output vector $\mathbf w_t$ and energy reference
$\varepsilon_t$:

$$
\mathbf x_0 = \big[\hat{\mathbf q}_i,\ \mathbf e_{t_i}\big],\qquad
\mathbf x_n = \operatorname{SiLU}\big(\mathbf x_{n-1} W_n + \mathbf b_n\big),
\quad n = 1, \dots, N,\qquad
U_i = \mathbf x_N \cdot \mathbf w_{t_i} + \hat{\mathbf q}_i \cdot \mathbf v_{t_i}
+ \varepsilon_{t_i},
$$

with $\operatorname{SiLU}(x) = x / (1 + e^{-x})$ and $N$ hidden layers of
the widths `neurons`. The per-element linear term $\mathbf v_t$
(`readout_linear`, on by default) carries the part of the energy that is
linear in the features, so the network models only the rest.
$\mathbf w_t$ and $\mathbf v_t$ start at zero, so training starts
from the reference energies alone. The $\varepsilon_t$ are not trained by
the optimiser; they are set in closed form
([below](#energy-references)). In a model with message layers,
$\hat{\mathbf q}_i$ is replaced by $[\hat{\mathbf q}_i, \hat{\mathbf
m}^{(1)}_i, \dots, \hat{\mathbf m}^{(T)}_i]$.

## Composition experts (MoLE)

With `mole_experts` $K \ge 2$, every hidden layer holds $K$ weight sets
(a mixture of linear experts), mixed by weights that depend on the
composition of the structure:

$$
\mathbf x_n = \operatorname{SiLU}\Big(\sum_{k=1}^{K} \alpha_k
\big(\mathbf x_{n-1} W_{n,k} + \mathbf b_{n,k}\big)\Big),
\qquad
\boldsymbol\alpha = \operatorname{softmax}\big(g(\bar{\mathbf c})\big),
\qquad
\bar{\mathbf c} = \sum_t c_t\, \tilde{\mathbf e}_t .
$$

- $c_t$ is the fraction of element $t$ in the structure, and
  $\tilde{\mathbf e}_t$ a separate learned embedding of dimension 16.
- The gate is $g(\mathbf z) = \operatorname{SiLU}(\mathbf z A_1 +
  \mathbf a_1) A_2 + \mathbf a_2$, with a hidden width of 32.
- The composition does not depend on the positions, so forces and virials
  are those of the mixed network.

For a fixed composition the mixture is a single network,

$$
W_n = \sum_k \alpha_k W_{n,k},\qquad \mathbf b_n = \sum_k \alpha_k \mathbf b_{n,k},
$$

which is how the LAMMPS pair style and the ASE MD calculator run a MoLE
model. The merged model reproduces the expert model
exactly for structures of that composition and only for them. The Python
evaluators (`MIRAPCalculator`, `mirap.predict`, training) use each
structure's own composition.

## Message layers

A model with `mp` adds $T$ message layers after the local descriptor.
Layer $t$ reads the current representation of every atom,

$$
\mathbf x^{(1)}_j = \hat{\mathbf q}_j,\qquad
\mathbf x^{(t)}_j = \big[\hat{\mathbf q}_j,\ \hat{\mathbf m}^{(1)}_j, \dots, \hat{\mathbf m}^{(t-1)}_j\big],
$$

and computes $k$ features per atom (`channels`):

$$
\mathbf h_j = \operatorname{SiLU}\big(\mathbf x_j W_1 + \mathbf b_{t_j}\big)\, W_2
\quad (\texttt{hidden} > 0),
\qquad
\mathbf h_j = \mathbf x_j W_1 + \mathbf b_{t_j}\quad (\texttt{hidden} = 0),
$$

with a per-element bias $\mathbf b_t$.

The message moments of atom $i$ weight each neighbour's features with a
radial function and a harmonic:

$$
A^{(t)}_{i,lmc} = \frac{1}{s^\text{M}_i} \sum_{j:\, r_{ij} < r_\text{M}}
\Phi^\text{M}_c(r_{ij})\; Y_{lm}(\hat{\mathbf r}_{ij})\; h_{j,c},
\qquad l = 0, \dots, L_\text{M},\quad c = 1, \dots, W^\text{M}_l ,
$$

where:

- $r_\text{M}$ is the message cutoff (`cutoff`; default the smallest
  angular cutoff);
- $s^\text{M}_i = (\sum_j \chi(r_{ij})^2 + \tfrac14)^{1/2}$ over the same
  pairs;
- $Y_{00} = 1$;
- $\Phi^\text{M}$ has its own basis of `n_basis` functions at $r_\text{M}$,
  the same for every pair of elements: $\Phi^\text{M}_c = \chi \sum_k W_{kc} f_k$.

The layer's features are the readout of these moments, with its own mix,
probes and contractions (as above, without the normalisers), or the
scalar moments alone when $L_\text{M} = 0$:

$$
\mathbf m^{(t)}_i = \operatorname{Readout}^{(t)}\big(A^{(t)}_i\big),
\qquad
\hat{\mathbf m}^{(t)}_i = \big(\mathbf m^{(t)}_i - \boldsymbol\mu^{(t)}\big) / \boldsymbol\rho^{(t)} .
$$

The scaling $(\boldsymbol\mu, \boldsymbol\rho)$ of each layer is
calibrated in order, with the layers before it already scaled, on the
first calibration frames (in the random order of the scaling) that hold
300,000 atoms.

- The fitting network reads $[\hat{\mathbf q}_i, \hat{\mathbf m}^{(1)}_i,
  \dots, \hat{\mathbf m}^{(T)}_i, \mathbf e_{t_i}]$.
- An atom's energy depends on atoms up to $T + 1$ cutoffs away.
- In MD each layer needs only one cutoff of ghost atoms. Their features
  $\mathbf h$ are communicated forward, and the gradients $\partial U /
  \partial \mathbf h$ are communicated back.

## ZBL repulsion

`zbl`, `zbl_typewise_factor` and `zbl_pairs` add the screened nuclear
repulsion of Ziegler, Biersack and Littmark, on the pairs
of the angular list:

$$
U_\text{ZBL} = \frac12 \sum_i \sum_{j \ne i}
\frac{Z_a Z_b\, e^2}{4\pi\varepsilon_0\, r_{ij}}\;
\phi\big(r_{ij} / a_{ab}\big)\, f_\text{s}(r_{ij}),
\qquad
a_{ab} = \frac{0.46848\ \text{Å}}{Z_a^{0.23} + Z_b^{0.23}},
$$

where $a, b$ are the elements of $i$ and $j$ and $e^2 / 4\pi\varepsilon_0
= 14.399645$ eV·Å.

- $\phi$ is always the universal screening function,
  $\phi(x) = \sum_{k=1}^{4} a_k e^{-b_k x}$, with
  $(a_k, b_k)$ = (0.18175, 3.1998), (0.50986, 0.94229), (0.28022, 0.4029)
  and (0.02817, 0.20162). The code writes $1/a_{ab}$ as
  $2.134563\, (Z_a^{0.23} + Z_b^{0.23})$.
- The switch $f_\text{s}(r) = \tfrac12 [1 + \cos(\pi \tau)]$, with
  $\tau = (r - r_\text{in}) / (r_\text{out} - r_\text{in})$ clamped to
  $[0, 1]$, goes from 1 at $r_\text{in}$ to 0 at $r_\text{out}$.

The window $(r_\text{in}, r_\text{out})$ of each element pair is:

| form | key | $r_\text{in}$ | $r_\text{out}$ |
|---|---|---|---|
| universal | `zbl` | `zbl` / 2 | `zbl` |
| typewise | `zbl` and `zbl_typewise_factor` $f$ | 0 | $\min\big(f\,(R_a + R_b),\ \texttt{zbl}\big)$ |
| per pair | `zbl_pairs` | given | given |

- $R$ are tabulated covalent radii.
- The windows in `zbl_pairs` replace those of the first two forms for the
  listed pairs.
- `zbl_pairs` alone gives ZBL on the listed pairs only.
- Every $r_\text{out}$ must lie within the pair's angular cutoff.

$U_\text{ZBL}$ has no parameters. It is part of the energy in training
as in MD, so the network learns the difference to it.

## Forces, virial and stress

The energy depends on positions only through the pair vectors. With the
pair gradients $\mathbf g_{ij} = \partial U / \partial \mathbf r_{ij}$
(automatic differentiation in Python, hand-written adjoints in the LAMMPS
kernel), summed over both pair lists,

$$
\mathbf F_i = \sum_j \big(\mathbf g_{ij} - \mathbf g_{ji}\big),
\qquad
\mathsf W = -\sum_{i}\sum_{j} \mathbf r_{ij} \otimes \mathbf g_{ij},
\qquad
\boldsymbol\sigma = -\,\mathsf W / V .
$$

The virial $\mathsf W$ is positive under compression; the stress
$\boldsymbol\sigma$ is positive under tension (ASE's sign).

## Loss

A training batch $B$ holds frames $s$ with $N_s$ atoms and a frame weight
$w_s$ (`weight=` in XYZ files, default 1). With hats for predictions, the
loss is

$$
\mathcal L =
\frac{\lambda_E}{n_E} \sum_{s \in B} w_s \frac{\big|\hat E_s - E_s\big|}{N_s}
+ \frac{\lambda_F}{n_F} \sum_{i \in B} w_{s(i)} \big\lVert \hat{\mathbf F}_i - \mathbf F_i \big\rVert
+ \frac{\lambda_V}{n_V} \sum_{s \in B} \frac{w_s}{6} \sum_{\alpha\beta} \frac{\big|\hat{\mathsf W}_{s,\alpha\beta} - \mathsf W_{s,\alpha\beta}\big|}{N_s},
$$

where:

- the last sum runs over the six components $xx, yy, zz, xy, yz, zx$;
- $\lambda_E, \lambda_F, \lambda_V$ are `lambda_e`, `lambda_f`,
  `lambda_v`;
- the sums run over the labels present: a frame without an energy,
  forces or a virial contributes no such term;
- $n_E$, $n_F$, $n_V$ count the labelled frames, atoms and frames of the
  whole batch, over all GPUs in a multi-GPU run.

The force term is the mean Euclidean norm of the per-atom force error, not
the mean over components.

With `energy_loss = "squared"` the energy term is instead

$$
\frac{\lambda_E}{n_E} \sum_{s \in B} w_s \frac{\big(\hat E_s - E_s\big)^2}{2 \bar e\, N_s^2},
$$

with $\bar e$ the running energy MAE per atom (an exponential average over
the last ~100 steps of each GPU's batches). The gradient for a frame is
$\lambda_E w_s (\hat E_s - E_s)/(N_s \bar e)$: the MAE's for a frame at the
typical error, $k$ times it for a frame $k$ times worse, so rare frames with
large errors are weighted more; $\lambda_E$ keeps its meaning.
`force_loss = "squared"` does the same for the forces: the term
$\frac{\lambda_F}{n_F} \sum_{i} w_{s(i)} \lVert \hat{\mathbf F}_i - \mathbf F_i \rVert^2 / (2 \bar f)$
with $\bar f$ the running mean per-atom force-error norm. The virial keeps
its MAE term. With `stage2_start` $= x > 0$, $\lambda_E$ is multiplied by
`stage2_energy_factor` from the fraction $x$ of the training steps on (the
cosine schedule continuing): a force-led first stage, then an energy-led
second one.

**Metrics.** The trainer and `mirap.predict` report unweighted errors:

- **E:** $|\Delta E_s| / N_s$ per frame (meV/atom);
- **F:** every force component (meV/Å);
- **S:** the six independent components of $\boldsymbol\sigma$ per frame (GPa).

**Final model.** There is no checkpoint selection: the model after the last
epoch, with its energy references refit (below), is the result.

## Optimiser and schedule

**Hybrid Muon** (`mirap/optim.py`).

- **Muon** updates the weight matrices: every parameter with at least
  two dimensions whose last two are larger than 1. The per-pair tables
  $\gamma, \beta, U$, the element embeddings, the MoLE gate and the biases
  are excluded. For a matrix $\Theta$ with gradient $G$:

$$
B \leftarrow 0.95\, B + G,\qquad
O = \operatorname{NS}_5\big(G + 0.95\, B\big),\qquad
\Theta \leftarrow \Theta\,(1 - \eta\lambda_\text{wd})
  - 0.2\,\eta \sqrt{\max(m, n)}\; O .
$$

  - $\operatorname{NS}_5$ is five steps of the quintic Newton–Schulz
    iteration, with coefficients (3.4445, −4.7750, 2.0315), applied to
    its argument divided by its Frobenius norm. It approximates the
    orthogonal factor $U V^\mathsf T$ of the argument's singular value
    decomposition.
  - The factor $0.2\sqrt{\max(m, n)}$ gives the update the RMS of an
    AdamW step, so both parts share one learning rate $\eta$.
  - $\lambda_\text{wd}$ is `weight_decay`.
  - Stacked matrices, such as the $K$ experts of a layer, are
    orthogonalised slice by slice.
- **AdamW** with amsgrad and no weight decay updates the other
  parameters.
- The global gradient norm is clipped at 10 before each step.

**Schedule.** With $S_\text{w}$ = `warmup_epochs` × steps per epoch and
$S$ = `epochs` × steps per epoch, step $s$ uses

$$
\eta(s) = \begin{cases}
\eta_0\,\big(0.1 + 0.9\, s / S_\text{w}\big) & s < S_\text{w} \\[4pt]
\eta_\text{min} + \tfrac12 (\eta_0 - \eta_\text{min})\big(1 + \cos(\pi x)\big),
\quad x = \dfrac{s - S_\text{w}}{S - S_\text{w}} & s \ge S_\text{w}
\end{cases}
$$

with $\eta_0$ = `lr` and $\eta_\text{min}$ = `lr_min`.

## Energy references

The per-element references $\varepsilon_t$ shift every energy by a
composition-dependent constant and change no force or stress. They are
set in closed form. Let $\mathbf n_s$ be the vector of element counts of
frame $s$, and $r_s = \hat E_s - E_s$ the residual of the current model.

1. **At the start** (a new model): ridge least squares on the
   compositions, $\boldsymbol\varepsilon = \arg\min \sum_s (\mathbf n_s
   \cdot \boldsymbol\varepsilon - E_s)^2 + \lambda \lVert
   \boldsymbol\varepsilon\rVert^2$.
2. **After each epoch:** $\boldsymbol\varepsilon \leftarrow
   \boldsymbol\varepsilon - \boldsymbol\delta$, with the least squares on
   the residuals collected during the epoch (no extra pass),
   $\boldsymbol\delta = \arg\min \sum_s w_s
   \big((r_s - \mathbf n_s \cdot \boldsymbol\delta)/N_s\big)^2$.
3. **At the end of the run:** an L1 fit with the model of the last epoch, on
   every training frame (a compiled energy-only pass; with several GPUs each
   rank takes a share),
   $\boldsymbol\delta = \arg\min \sum_s \big|(r_s - \mathbf n_s \cdot
   \boldsymbol\delta)/N_s\big|$. It is solved by iteratively reweighted
   least squares: 30 iterations from the least-squares solution, with
   weights $1/\max(|\text{residual}|, 10^{-4})$. L1 is the estimator that
   matches the MAE loss. The file `mirap_final.pt` holds this refit model.
4. **When fine-tuning** (`init_energy_ref: "refit"`): the same L1 fit of
   the loaded model on the new data, before the first step, so a change
   of DFT settings moves the references and not the network.

The ridge terms are $\lambda = 10^{-6}\, \mathrm{tr}(A^\mathsf
TA)/T$ at the start and $10^{-8}\, \mathrm{tr}(A^\mathsf TA)/T$ in the
later fits, with $A$ the matrix of the fit and $T$ the number of
elements.
