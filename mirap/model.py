# Copyright 2025 Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""
MIRAP reference model: energy, forces and virial by autograd.

Data flow for one batch (flat directed pair lists):

    radial list  (rc_R) ─► Φ_c(r) ─────────────► A_0c        (scalars, l = 0)
    angular list (rc_A) ─► Φ_c(r) · Y_lm(r̂) ──► A_lmc       (l = 1..l_max)
    [coordination normalisation]  A /= sqrt(Σ χ² + 1/4)
    Readout (atom-local invariants) ─► q ─► standardise ─► shared MLP ─► E_i

Radial functions (FiLM): one shared Φ_c(r) = χ Σ_k W_ck f_k plus
R shared modes q_μ(r) = χ Σ_k V_μk f_k, modulated by the element b of the
neighbour (the fitting net knows the centre's element):
Φ^b_c = (1 + γ^b_c) Φ_c + β^b_c χ + Σ_μ U^b_{cμ} q_μ.

The fitting net is one MLP for all elements, fed [q, e_t] with a learned
element embedding e_t, with a per-element output vector and energy reference
(its cost does not grow with the number of elements).

The angular set is one set of ``W_1`` channels whose leading ``W_l`` serve
degree l.

Forces and virial are autograd gradients w.r.t. the pair vectors, assembled
with ``accumulate_forces_virial``; ZBL is a branch-free pair table with an
analytic gradient. :class:`MIRAPModel.forward` is the pure
per-atom energy (no ZBL) so that it can be traced with ``make_fx``.

Optional mechanism (off by default):

- ``mole_experts``: composition-conditioned mixture of linear experts in the
  shared fitting net. ``forward`` then reads the (N, T) composition of each
  atom's frame (:func:`frame_composition`); :func:`mirap.mole.merge` folds
  the experts into a plain model for a fixed composition.
"""

import dataclasses
import math
from typing import Dict, List, Optional, Tuple, Union

import torch
from torch import nn

from . import takeover
from .charge import ChargeConfig, ChargeInput, ChargeModel
from .common import ops
from .common.constants import COVALENT_RADIUS, ELEMENTS, K_C_SP
from .common.data import cutoff_pair_table
from .harmonics import real_harmonics
from .mp import MP_CALIB_ATOMS, ColumnStats, MessagePassing, layer_configs
from .presets import expand as expand_preset
from .radial import chebyshev, envelope
from .readout import Readout
from .spin import SpinConfig, SpinMoments
from .xnet import XConfig, XNet

# the MoLE gate: composition embedding and hidden width
MOLE_EMBEDDING_DIM, MOLE_HIDDEN = 16, 32
# up to this many elements the scalar moments accumulate the radial basis per
# neighbour element and contract it per atom (O(K) work per pair instead of
# O(K W_0), the same function), which is faster and uses less memory; not for
# many elements
TYPE_SUM_MAX_TYPES = 16
@dataclasses.dataclass
class MIRAPConfig:
    type_names: List[str]
    cutoff_radial: float                      # Å, required
    cutoff_angular: float                     # Å, required
    # the architecture of a released tier (mirap.presets: "S", "M", "L",
    # "XL", "X"); the keys given override it. Expanded by from_dict
    preset: Optional[str] = None
    cutoff_radial_per_type: Optional[List[float]] = None
    cutoff_angular_per_type: Optional[List[float]] = None
    # moments
    widths: List[int] = dataclasses.field(default_factory=lambda: [24, 8, 6, 4, 2])
    n_basis: int = 9
    film_modes: int = 4
    # readout (None = Readout defaults)
    probe_ranks: Optional[List[int]] = None
    gram_degrees: Optional[List[int]] = None
    diag_degrees: List[int] = dataclasses.field(default_factory=list)
    triples: Optional[List[List[int]]] = None
    diag_triples: List[List[int]] = dataclasses.field(default_factory=list)
    couplings: Optional[List[List[int]]] = None
    # fitting net
    neurons: List[int] = dataclasses.field(default_factory=lambda: [64])     # SiLU
    type_embedding_dim: int = 32              # element embedding e_t of the net
    # a per-element linear term of the fitting input added to the net's atomic
    # energy, E_i = net(x_i) + w_t · x_i (improves extrapolation outside the
    # training data)
    readout_linear: bool = True
    # ZBL (the universal screening function): ``zbl`` =
    # the universal outer radius (inner = zbl / 2) or, with
    # ``zbl_typewise_factor``, the cap of the per-pair outer radii from
    # covalent radii (inner = 0); ``zbl_pairs`` sets (r_inner, r_outer) of
    # element pairs over that, e.g. {"H-H": [0.5, 1.0]} (alone: ZBL on the
    # listed pairs only)
    zbl: Optional[float] = None
    zbl_typewise_factor: Optional[float] = None
    zbl_pairs: Optional[Dict[str, List[float]]] = None
    # ZBL takeover (mirap.takeover): every pair input of the
    # network sees a distance that stops shrinking below r_out of its element
    # pair (at r_out - (r_out - r_in) / 4), so that only ZBL changes with r
    # there. ``zbl_takeover`` = [x_in,
    # x_out] in units of R_a + R_b for every pair, or "auto" (the
    # trainer derives the windows from the training data); ``zbl_takeover_pairs``
    # sets [r_in, r_out] (Å) of element pairs over it; ``zbl_takeover_cap``: the
    # cap of the data edges of "auto" (None: 1.0 up to 20 elements, else 0.6).
    # Needs zbl
    zbl_takeover: Optional[Union[List[float], str]] = None
    zbl_takeover_pairs: Optional[Dict[str, List[float]]] = None
    zbl_takeover_cap: Optional[float] = None
    # message-passing layers (mirap.mp.MPConfig keys, or shared keys and a
    # "layers" list); None = one local layer
    mp: Optional[Dict] = None
    # MIRAP-X (mirap/xnet.py): equivariant
    # message passing on the angular list; its per-atom features join q̂ as
    # the fitting net's input. A dict of XConfig keys; None = off. Not
    # combined with mp
    xnet: Optional[Dict] = None
    # composition-conditioned mixture of linear experts (MoLE) in the shared
    # fitting net : K expert weight sets per hidden
    # layer, mixed by α = softmax(g(c̄)) of the frame's composition; merged
    # into a plain net for a fixed composition (mirap.mole.merge). 0 = off
    # (an input may write false)
    mole_experts: int = 0
    # magnetic moments as an input (mirap/spin.py): a dict of SpinConfig keys
    # ({} or true: its defaults); None = off. Every frame then needs its
    # ``magmoms``. Not combined with xnet
    spin: Optional[Union[Dict, bool]] = None
    # the total charge of the cell as an input (mirap/charge.py): a dict of
    # ChargeConfig keys, e.g. {"dielectric": 5.7}; None = off. Not combined
    # with xnet
    charge: Optional[Dict] = None

    @property
    def num_types(self) -> int:
        return len(self.type_names)

    @property
    def l_max(self) -> int:
        return len(self.widths) - 1

    @classmethod
    def from_dict(cls, d: Dict) -> "MIRAPConfig":
        names = {f.name for f in dataclasses.fields(cls)}
        unknown = set(d) - names
        if unknown:
            raise ValueError(f"unknown MIRAP config keys: {sorted(unknown)}")
        d = expand_preset(d)
        if d.get("mole_experts") is True:
            raise ValueError("mole_experts: false (off) or the number of experts (at least 2)")
        if d.get("mole_experts") is False:
            d = {**d, "mole_experts": 0}                  # false: no experts, as zbl = false
        if d.get("spin") is True:
            d = {**d, "spin": {}}
        # TOML has no null: false unsets a key that is unset by default
        unset = {f.name for f in dataclasses.fields(cls) if f.default is None}
        return cls(**{k: (None if v is False and k in unset else v) for k, v in d.items()})

    def validate(self):
        if self.l_max < 1:
            raise ValueError("widths needs at least degrees 0 and 1")
        if any(w > self.widths[1] for w in self.widths[2:]):
            raise ValueError("the angular radial is shared by all degrees: W_l <= W_1")
        per_r = self.cutoff_radial_per_type
        per_a = self.cutoff_angular_per_type
        if (per_r is None) != (per_a is None):
            raise ValueError("give both per-type cutoff lists or neither")
        if per_r is not None and (len(per_r) != self.num_types
                                  or len(per_a) != self.num_types):
            raise ValueError("per-type cutoff lists need one value per type")
        if per_r is not None and (max(per_r) > self.cutoff_radial
                                  or max(per_a) > self.cutoff_angular):
            raise ValueError("per-type cutoffs above cutoff_radial / cutoff_angular "
                             "(the largest cutoffs, the neighbour search radii)")
        if min(per_r or [self.cutoff_radial]) <= 0 or min(per_a or [self.cutoff_angular]) <= 0:
            raise ValueError("cutoffs must be positive")
        if self.mp is not None:
            layer_configs(self.mp)
        if self.zbl_typewise_factor is not None and self.zbl is None:
            raise ValueError("zbl_typewise_factor needs zbl (the cap of the outer radii)")
        if self.zbl is not None and self.zbl <= 0:
            raise ValueError("zbl must be positive")
        if self.zbl_pairs is not None:
            zbl_pair_windows(self.zbl_pairs, self.type_names)
        takeover.check(self.zbl_takeover, self.zbl_takeover_pairs, self.type_names, self.zbl,
                       self.zbl_takeover_cap)
        if self.xnet is not None:
            rc_a = max(self.cutoff_angular_per_type) if self.cutoff_angular_per_type \
                else self.cutoff_angular
            XConfig.from_dict(self.xnet).validate(rc_a)
            if self.mp is not None:
                raise ValueError("xnet is not combined with mp")
        if self.spin is not None:
            SpinConfig.from_dict(self.spin).validate(self.widths)
            if self.xnet is not None:
                raise ValueError("spin is not combined with xnet")
        if self.charge is not None:
            if not isinstance(self.charge, dict):
                raise ValueError("charge: a table, e.g. {dielectric = 5.7}")
            ChargeConfig.from_dict(self.charge).validate()
            if self.xnet is not None:
                raise ValueError("charge is not combined with xnet")
        if self.mole_experts and self.mole_experts < 2:
            raise ValueError("mole_experts: 0 (off) or at least 2")

    @property
    def expert_layers(self) -> List[int]:
        """Hidden layers with MoLE experts."""
        if not self.mole_experts:
            return []
        return list(range(len(self.neurons)))


def _readout_keys(ro: Readout) -> Dict:
    """The readout keys of a config, as the readout resolved them."""
    return {"probe_ranks": ro.ranks[1:], "gram_degrees": list(ro.gram_degrees),
            "diag_degrees": list(ro.diag_degrees),
            "triples": [list(t) for t in ro.triples],
            "diag_triples": [list(t) for t in ro.diag_triples],
            "couplings": [list(c) for c in ro.couplings]}


def _resolved_config(cfg: "MIRAPConfig", readout: Readout,
                     layers: List[MessagePassing], xnet=None) -> "MIRAPConfig":
    """``cfg`` with every default filled in: the readout's keys, per
    message layer every :class:`mirap.mp.MPConfig` key (widths and cutoff
    resolved), and every :class:`mirap.xnet.XConfig` key (cutoff resolved)."""
    mp = None
    if layers:
        ds = []
        for layer in layers:
            d = dataclasses.asdict(layer.mc)
            d.update(widths=list(layer.widths), cutoff=layer.rc)
            if layer.readout is not None:
                d.update(_readout_keys(layer.readout))
            ds.append(d)
        mp = ds[0] if len(ds) == 1 else {"layers": ds}
    x = None
    if xnet is not None:
        x = dataclasses.asdict(XConfig.from_dict(cfg.xnet))
        x["cutoff"] = xnet.rc
    spin = None if cfg.spin is None else dataclasses.asdict(SpinConfig.from_dict(cfg.spin))
    charge = None if cfg.charge is None else dataclasses.asdict(ChargeConfig.from_dict(cfg.charge))
    return dataclasses.replace(cfg, mp=mp, xnet=x, spin=spin, charge=charge, **_readout_keys(readout))


def resolve_config(cfg: "MIRAPConfig") -> "MIRAPConfig":
    """The configuration a model built from ``cfg`` stores (the global
    random state is left untouched)."""
    with torch.random.fork_rng(devices=[]):
        return MIRAPModel(cfg).cfg


def frame_composition(types: torch.Tensor, struct_idx: torch.Tensor, n_frames: int,
                      num_types: int, dtype) -> torch.Tensor:
    """(N, T) element fractions of the frame of every atom (the MoLE
    condition): ``c[i, t]`` = share of element t in the frame of atom i."""
    oh = nn.functional.one_hot(types, num_types).to(dtype)
    counts = torch.zeros(n_frames, num_types, dtype=dtype,
                         device=types.device).index_add(0, struct_idx, oh)
    frac = counts / counts.sum(1, keepdim=True).clamp(min=1.0)
    return frac.index_select(0, struct_idx)


class MIRAPModel(nn.Module):
    def __init__(self, cfg: MIRAPConfig, dtype=torch.float32):
        super().__init__()
        cfg.validate()
        self.cfg = cfg
        T, K = cfg.num_types, cfg.n_basis
        self.n_basis = K
        self.radial_type_sum = T <= TYPE_SUM_MAX_TYPES
        self.num_types = T
        self.widths = list(cfg.widths)

        # ---- cutoffs: floats, or (T, T) pair tables for per-species values
        self.rc_radial = float(cfg.cutoff_radial)
        self.rc_angular = float(cfg.cutoff_angular)
        self.per_type_cutoff = cfg.cutoff_radial_per_type is not None
        if self.per_type_cutoff:
            self.rc_radial = max(cfg.cutoff_radial_per_type)
            self.rc_angular = max(cfg.cutoff_angular_per_type)
            self.register_buffer("rc_radial_pair", torch.tensor(
                cutoff_pair_table(cfg.cutoff_radial_per_type), dtype=dtype),
                persistent=False)
            self.register_buffer("rc_angular_pair", torch.tensor(
                cutoff_pair_table(cfg.cutoff_angular_per_type), dtype=dtype),
                persistent=False)

        # ---- ZBL takeover: (T, T) r_in, r_out of the pair-input switch
        tk = takeover.tables(cfg.type_names, cfg.zbl_takeover, cfg.zbl_takeover_pairs)
        self.has_takeover = tk is not None
        if self.has_takeover:
            self.register_buffer("takeover_rin_pair", tk[0].to(dtype), persistent=False)
            self.register_buffer("takeover_rout_pair", tk[1].to(dtype), persistent=False)

        # ---- radial parameters (FiLM)
        self.width_ang = self.widths[1]
        R = cfg.film_modes
        # the FiLM modulation (γ, β, U) has one row per neighbour element
        # (the fitting net knows the centre element)
        self.n_rows = T

        def radial_parameters(tag, w):
            sig = 1.0 / math.sqrt(K)
            self.register_parameter(f"w_{tag}", nn.Parameter(
                sig * torch.randn(K, w, dtype=dtype)))
            self.register_parameter(f"v_{tag}", nn.Parameter(
                sig * torch.randn(K, R, dtype=dtype)))
            self.register_parameter(f"gamma_{tag}", nn.Parameter(
                torch.zeros(self.n_rows, w, dtype=dtype)))
            self.register_parameter(f"beta_{tag}", nn.Parameter(
                torch.zeros(self.n_rows, w, dtype=dtype)))
            self.register_parameter(f"u_{tag}", nn.Parameter(
                0.1 * torch.randn(self.n_rows, w, R, dtype=dtype)))
        radial_parameters("rad", self.widths[0])
        radial_parameters("ang", self.width_ang)

        # ---- readout and descriptor calibration
        def tup(xs):
            return (None if xs is None else [tuple(x) for x in xs])
        self.readout = Readout(
            self.widths, cfg.probe_ranks, cfg.gram_degrees, tup(cfg.triples),
            tup(cfg.couplings), cfg.diag_degrees, tup(cfg.diag_triples),
            dtype=dtype)
        self.dim_geometry = self.readout.dim() + 2          # + the two normalisers
        # ---- the magnetic moments' features follow those of the geometry
        self.spin = None
        if cfg.spin is not None:
            self.spin = SpinMoments(SpinConfig.from_dict(cfg.spin), self.widths, dtype)
        self.dim = self.dim_geometry + (self.spin.dim() if self.spin is not None else 0)
        self.register_buffer("q_mean", torch.zeros(self.dim, dtype=dtype))
        self.register_buffer("q_inv_std", torch.ones(self.dim, dtype=dtype))
        # ---- message-passing layers (mirap/mp.py): each layer's features
        # join the representation, which feeds the next layer and the net.
        # The first layer is named "mp", later ones "mp_layers.0", ...
        self.mp, self.mp_layers = None, None
        d_fit = self.dim
        if cfg.mp is not None:
            mcs = layer_configs(cfg.mp)
            layers = []
            for mc in mcs:
                layers.append(MessagePassing(cfg, d_fit, dtype, mc))
                d_fit += layers[-1].dim
            self.mp = layers[0]
            if len(layers) > 1:
                self.mp_layers = nn.ModuleList(layers[1:])
        # ---- MIRAP-X (mirap/xnet.py): its features join q̂ for the fitting net
        self.xnet = None
        if cfg.xnet is not None:
            xc = XConfig.from_dict(cfg.xnet)
            rc_a = max(cfg.cutoff_angular_per_type) if cfg.cutoff_angular_per_type \
                else cfg.cutoff_angular
            self.xnet = XNet(T, self.dim, xc, xc.cutoff or rc_a, dtype, takeover=tk)
            d_fit += self.xnet.out_dim

        # ---- fitting net: shared by all elements, fed [q, e_t]
        self.type_emb = nn.Parameter(torch.randn(T, cfg.type_embedding_dim,
                                                 dtype=dtype))
        sizes = [d_fit + cfg.type_embedding_dim] + list(cfg.neurons)
        self.w_hidden = nn.ParameterList()
        self.b_hidden = nn.ParameterList()
        experts = cfg.expert_layers
        for i, (a, b) in enumerate(zip(sizes[:-1], sizes[1:])):
            w = torch.randn(a, b, dtype=dtype) / math.sqrt(a)
            bias = torch.zeros(b, dtype=dtype)
            if i in experts:
                # MoLE: K copies of the same draw (the plain net's), (K, a, b)
                # and (K, b); the gate below breaks the symmetry in training
                w = w.unsqueeze(0).repeat(cfg.mole_experts, 1, 1)
                bias = bias.unsqueeze(0).repeat(cfg.mole_experts, 1)
            self.w_hidden.append(nn.Parameter(w))
            self.b_hidden.append(nn.Parameter(bias))
        # zero output layer: training starts from the reference energies, with
        # no random per-atom energies (and hence no large random forces)
        self.w_out = nn.Parameter(torch.zeros(T, sizes[-1], dtype=dtype))
        # the linear term w_t · x_i of the readout, zero at the start as w_out
        if cfg.readout_linear:
            self.lin_w = nn.Parameter(torch.zeros(T, d_fit, dtype=dtype))
        # per-element reference energies: set in closed form by the trainer
        # (least squares on the energy residual), not by the optimiser
        self.e_ref = nn.Parameter(torch.zeros(T, dtype=dtype),
                                  requires_grad=False)

        # ---- ZBL tables
        self.has_zbl = cfg.zbl is not None or bool(cfg.zbl_pairs)
        if self.has_zbl:
            for name, t in _zbl_tables(cfg).items():
                self.register_buffer(name, t.to(dtype), persistent=False)

        # the checkpoints store the resolved configuration (every default
        # filled in), so a later change of a default leaves saved models alone
        self.cfg = _resolved_config(cfg, self.readout, self.mp_stack, self.xnet)

        # MoLE gate, drawn last so that every other parameter has the draw
        # of the model without it
        if cfg.mole_experts:
            # α = softmax(g(c̄)), c̄ = Σ_t c_t e_t, g = linear ∘ silu ∘ linear.
            # The output layer is random: with identical experts the output
            # does not depend on α, but α must vary with the composition for
            # the experts to receive different gradients
            E, H, K = MOLE_EMBEDDING_DIM, MOLE_HIDDEN, cfg.mole_experts
            self.mole_emb = nn.Parameter(torch.randn(T, E, dtype=dtype))
            self.mole_w1 = nn.Parameter(torch.randn(E, H, dtype=dtype) / math.sqrt(E))
            self.mole_b1 = nn.Parameter(torch.zeros(H, dtype=dtype))
            self.mole_w2 = nn.Parameter(torch.randn(H, K, dtype=dtype) / math.sqrt(H))
            self.mole_b2 = nn.Parameter(torch.zeros(K, dtype=dtype))
        # the spin moments' radial functions, after every other draw
        if self.spin is not None:
            K = cfg.n_basis
            radial_parameters("spr", self.spin.radial_channels)
            if self.spin.l_max:
                radial_parameters("spa", self.spin.angular_channels)
        # the charge part, after every other draw
        self.charge = None
        if cfg.charge is not None:
            self.charge = ChargeModel(ChargeConfig.from_dict(cfg.charge), T, self.dim, d_fit, dtype)

    # ------------------------------------------------------------------
    @property
    def dtype(self):
        return self.e_ref.dtype

    @property
    def mp_stack(self) -> List[MessagePassing]:
        """The message-passing layers in order (empty for the local model)."""
        if self.mp is None:
            return []
        return [self.mp] + (list(self.mp_layers) if self.mp_layers is not None else [])

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def _rc(self, which, types, pi, pj):
        if not self.per_type_cutoff:
            return self.rc_radial if which == "rad" else self.rc_angular
        tab = self.rc_radial_pair if which == "rad" else self.rc_angular_pair
        return ops.pair_cutoff(tab, types, pi, pj)

    def _clamp(self, r, types, pi, pj):
        """(P,) the distance the radial functions see: r, frozen below the ZBL takeover windows."""
        if not self.has_takeover:
            return r
        return takeover.clamp(r, types, pi, pj, self.takeover_rin_pair, self.takeover_rout_pair)

    def _pair_gather(self, table, pt, onehot):
        """Rows ``table[pt]`` of a (T, ...) per-neighbour-element parameter.

        With ``onehot`` (a (P, T) one-hot matrix) the gather is a GEMM: its
        backward is ``onehotᵀ @ grad`` instead of millions of same-address
        atomic adds into a tiny table. Values are identical — one nonzero per
        row.

        Without it the rows are gathered with ``index_select``, not by
        indexing: the same values, but eager autograd then sums the gradient
        with ``index_add`` (hardware atomics) instead of the sort-based
        ``index_put`` of advanced indexing, which serialises on the few rows
        that take most pairs."""
        rest = table.shape[1:]
        flat = table.reshape(table.shape[0], -1)
        if onehot is not None:
            return (onehot @ flat).view(-1, *rest)
        return flat.index_select(0, pt).view(-1, *rest)

    def _use_onehot(self, device) -> bool:
        # one-hot GEMM gathers up to 32 types (atomics are slow on some GPUs)
        return self.num_types <= 32

    def pair_table(self, tab):
        """A film table as (T, T, ...) [centre, neighbour]: the neighbour
        rows repeated over the centre."""
        return tab.unsqueeze(0).expand(self.num_types, *tab.shape)

    def _radial(self, tag, r, rc, chi, pt):
        """(P, W) channel amplitudes Φ^b_c(r) (envelope included)."""
        f = chebyshev(r, rc, self.n_basis) * chi.unsqueeze(-1)
        oh = None
        if self._use_onehot(r.device):
            oh = nn.functional.one_hot(pt, self.n_rows).to(r.dtype)
        g = f @ getattr(self, f"w_{tag}")                       # (P, W)
        q = f @ getattr(self, f"v_{tag}")                       # (P, R)
        W = g.shape[1]
        mod = self._pair_gather(torch.cat(
            [getattr(self, f"gamma_{tag}"), getattr(self, f"beta_{tag}"),
             getattr(self, f"u_{tag}").flatten(1)], dim=1), pt, oh)
        # (the first dimension given: with film_modes = 0 the mode block is empty)
        gam, bet, u = mod[:, :W], mod[:, W:2 * W], mod[:, 2 * W:].view(mod.shape[0], W, q.shape[1])
        return ((1.0 + gam) * g + bet * chi.unsqueeze(-1)
                + (u * q.unsqueeze(1)).sum(-1))

    # ------------------------------------------------------------------
    # Edge stage: the only work on the neighbour lists. Every per-atom sum
    # the model needs is ``Σ_pairs term`` scattered by a key; nothing else
    # touches pairs. The hybrid force path (``tests/hybrid.py``) reuses these
    # terms for its backward edge scan.

    def pair_terms(self, rij_rad, rij_ang, pi_rad, pj_rad, pi_ang, pj_ang,
                   types, spins=None):
        """Per-pair contributions and their scatter keys.

        Returns ``terms`` (name -> (P, ...) tensor) and ``keys`` (name ->
        (index (P,), number of slots)). Sums:

        - ``rad_g`` (N·T, K): Σ_{j of type b} χ f_k(r_ij) — type-sum basis
          (``radial_type_sum``: up to TYPE_SUM_MAX_TYPES elements); ``rad_x`` (N·T): Σ χ;
        - ``rad_a`` (N, W_0): scalar moments directly (no type sum);
        - ``ang``  (N, S_A): Σ_j Φ_c(r) Y_lm(r̂), degree blocks (2l+1, W_l);
        - ``d0``, ``da`` (N,): Σ χ² over the radial and the angular list
          (coordination normalisers);
        - ``spin_r``, ``spin_a`` (N, …): the spin moments (mirap/spin.py),
          with ``spins`` (N, 3), the magnetic moments of the atoms.
        """
        cfg = self.cfg
        N, T = types.shape[0], self.num_types
        W = self.widths
        terms, keys = {}, {}

        r = self._clamp(torch.linalg.vector_norm(rij_rad, dim=-1), types, pi_rad, pj_rad)
        rc = self._rc("rad", types, pi_rad, pj_rad)
        chi = envelope(r, rc)
        if self.radial_type_sum:
            key = pi_rad * T + types[pj_rad]
            terms["rad_g"] = chebyshev(r, rc, self.n_basis) * chi.unsqueeze(-1)
            keys["rad_g"] = (key, N * T)
            terms["rad_x"] = chi
            keys["rad_x"] = (key, N * T)
        else:
            terms["rad_a"] = self._radial("rad", r, rc, chi, types[pj_rad])
            keys["rad_a"] = (pi_rad, N)

        ra_true = torch.linalg.vector_norm(rij_ang, dim=-1)
        ra = self._clamp(ra_true, types, pi_ang, pj_ang)
        rca = self._rc("ang", types, pi_ang, pj_ang)
        chia = envelope(ra, rca)
        amp = self._radial("ang", ra, rca, chia, types[pj_ang])  # (P, W_1)
        y = real_harmonics(rij_ang / ra_true.unsqueeze(-1), cfg.l_max)
        parts = []
        for l in range(1, cfg.l_max + 1):
            g = amp[:, :W[l]]
            yl = y[:, l * l:(l + 1) * (l + 1)]
            parts.append((yl.unsqueeze(-1) * g.unsqueeze(1)).flatten(1))
        terms["ang"] = torch.cat(parts, dim=-1)
        keys["ang"] = (pi_ang, N)

        # the coordination normalisers
        terms["d0"] = chi * chi
        keys["d0"] = (pi_rad, N)
        terms["da"] = chia * chia
        keys["da"] = (pi_ang, N)
        if self.spin is not None:
            if spins is None:
                raise ValueError("a model with spin needs the magnetic moments of the atoms (magmoms)")
            if self.spin.sc.cutoff is not None:
                rc, rca = self.spin.within(rc), self.spin.within(rca)
                chi, chia = envelope(r, rc), envelope(ra, rca)
            # (index_select: eager autograd sums the gradient with index_add)
            sp = self.spin.pair_terms(
                self._radial("spr", r, rc, chi, types[pj_rad]), spins.index_select(0, pj_rad),
                self._radial("spa", ra, rca, chia, types[pj_ang]) if self.spin.l_max else None, y,
                spins.index_select(0, pj_ang))
            terms.update(sp)
            keys["spin_r"] = (pi_rad, N)
            if self.spin.l_max:
                keys["spin_a"] = (pi_ang, N)
        return terms, keys

    @staticmethod
    def scatter_terms(terms, keys):
        out = {}
        for name, t in terms.items():
            idx, n = keys[name]
            z = torch.zeros((n,) + tuple(t.shape[1:]), dtype=t.dtype,
                            device=t.device)
            out[name] = z.index_add(0, idx, t)
        return out

    # ------------------------------------------------------------------
    # Atom stage: everything from the per-atom sums to the descriptor.

    def _scalar_moments(self, sums, types):
        """(N, W_0) scalar moments; with the type sum, the (centre,
        neighbour)-type channel contraction happens here, per atom."""
        if "rad_a" in sums:
            return sums["rad_a"]
        N, T, K = types.shape[0], self.num_types, self.n_basis
        G = sums["rad_g"].view(N, T, K)
        oh = nn.functional.one_hot(types, T).to(G.dtype)          # (N, T)
        X = sums["rad_x"].view(N, T)
        gam, bet, u = (self.pair_table(getattr(self, f"{p}_rad")) for p in ("gamma", "beta", "u"))
        g = G @ self.w_rad                                        # (N, T, W0)
        q = G @ self.v_rad                                        # (N, T, R)
        return (torch.einsum("na,nbw,abw->nw", oh, g, 1.0 + gam)
                + torch.einsum("na,nb,abw->nw", oh, X, bet)
                + torch.einsum("na,nbr,abwr->nw", oh, q, u))

    def descriptor_from_sums(self, sums, types, spins=None):
        """(N, D) raw descriptor from the per-atom sums of ``pair_terms``."""
        cfg = self.cfg
        N = types.shape[0]
        W = self.widths
        a0 = self._scalar_moments(sums, types)
        acc = sums["ang"]
        s0 = torch.sqrt(sums["d0"] + 0.25)
        sa = torch.sqrt(sums["da"] + 0.25)
        a0 = a0 / s0.unsqueeze(-1)
        acc = acc / sa.unsqueeze(-1)
        extra = [s0.unsqueeze(-1), sa.unsqueeze(-1)]
        blocks, off = [a0.unsqueeze(1)], 0
        for l in range(1, cfg.l_max + 1):
            size = (2 * l + 1) * W[l]
            blocks.append(acc[:, off:off + size].view(N, 2 * l + 1, W[l]))
            off += size
        if self.spin is not None:
            extra.append(self.spin.features(
                spins, sums["spin_r"] / s0.unsqueeze(-1),
                sums["spin_a"] / sa.unsqueeze(-1) if self.spin.l_max else None, blocks))
        return torch.cat([self.readout(blocks)] + extra, dim=-1)

    def descriptor(self, rij_rad, rij_ang, pi_rad, pj_rad, pi_ang, pj_ang,
                   types, spins=None):
        """(N, D) raw (unstandardised) descriptor."""
        terms, keys = self.pair_terms(rij_rad, rij_ang, pi_rad, pj_rad,
                                      pi_ang, pj_ang, types, spins)
        return self.descriptor_from_sums(self.scatter_terms(terms, keys), types, spins)

    def energy_from_sums(self, sums, types, comp=None, spins=None):
        """Per-atom energy (no ZBL) from the per-atom sums."""
        if self.mp is not None or self.xnet is not None:
            raise NotImplementedError("the per-atom-sum path has no message-passing layer")
        q = (self.descriptor_from_sums(sums, types, spins) - self.q_mean) * self.q_inv_std
        return self.fitting(q, types, comp)

    @property
    def uses_composition(self) -> bool:
        """The energy depends on the frame composition (MoLE)."""
        return self.cfg.mole_experts > 0

    def mole_weights(self, comp: torch.Tensor) -> torch.Tensor:
        """Expert weights α (n, K) for compositions ``comp`` (n, T) (rows of
        element fractions)."""
        e = comp @ self.mole_emb
        g = nn.functional.silu(e @ self.mole_w1 + self.mole_b1) @ self.mole_w2 + self.mole_b2
        return torch.softmax(g, dim=-1)

    def fitting(self, q, types, comp=None):
        """Per-atom energy from the standardised descriptor. ``comp`` (N, T):
        the composition of each atom's frame (MoLE only; None = all atoms
        form one frame)."""
        # per-element rows as one-hot GEMMs, not gathers: the backward of a
        # gather adds every atom of an element into the same table row, a
        # scatter with one hot address per element
        oh = nn.functional.one_hot(types, self.num_types).to(q.dtype)
        h = torch.cat([q, oh @ self.type_emb], dim=-1)
        alpha = None
        if self.cfg.mole_experts:
            if comp is None:
                comp = oh.mean(0, keepdim=True).expand(oh.shape[0], -1)
            alpha = self.mole_weights(comp)                         # (N, K)
        for i, (w, b) in enumerate(zip(self.w_hidden, self.b_hidden)):
            if w.dim() == 3:
                # experts: Σ_k α_k (h W_k + b_k) as one GEMM of the α-scaled
                # inputs [α_1 h, …, α_K h] with the stacked W_k
                x = (alpha.unsqueeze(-1) * h.unsqueeze(1)).flatten(1)
                h = nn.functional.silu(x @ w.flatten(0, 1) + alpha @ b)
            else:
                h = nn.functional.silu(h @ w + b)
        e = (h * (oh @ self.w_out)).sum(-1)
        if self.cfg.readout_linear:
            e = e + (q * (oh @ self.lin_w)).sum(-1)
        return e + oh @ self.e_ref

    def forward(self, rij_rad, rij_ang, pi_rad, pj_rad, pi_ang, pj_ang, types,
                comp=None, x_pairs=None, exchange=None, spins=None, charge: Optional[ChargeInput] = None):
        """Per-atom energies without the additive ZBL (pure; traceable).
        ``comp``: the (N, T) composition of every atom's frame, read by MoLE
        models only (:func:`frame_composition`; None = the atoms form one
        frame). ``x_pairs``: the angular pairs within the MIRAP-X cutoff
        (:meth:`x_pair_index`); None = all of them (the others contribute
        exactly zero: the envelope and its derivative vanish there).
        ``exchange``: the atoms are the owned atoms of a domain followed by
        ghost copies, the pairs those of the owned atoms; ``exchange(x)``
        returns the (N, F) per-atom features ``x`` with the ghost rows
        replaced by their owners' (LAMMPS, mirap/lammps_mliap.py). The
        message layers read the ghosts' features through it; the energies of
        the owned atoms are exact, those of the ghost rows are not used.
        ``spins``: the (N, 3) magnetic moments (Bohr magneton) of a model with
        ``spin``. ``charge``: the total charges, positions and cells of a model
        with ``charge`` (their energy is part of the per-atom energies)."""
        geom = (rij_rad, rij_ang, pi_rad, pj_rad, pi_ang, pj_ang)
        if self.charge is not None:
            return self._charged(geom, types, comp, exchange, spins, charge)
        if self.mp is None and self.xnet is None:
            q = self.descriptor(*geom, types, spins)
            return self.fitting((q - self.q_mean) * self.q_inv_std, types, comp)
        sums = self.scatter_terms(*self.pair_terms(*geom, types, spins))
        q = (self.descriptor_from_sums(sums, types, spins) - self.q_mean) * self.q_inv_std
        if exchange is not None:
            q = exchange(q)
        if self.xnet is not None:
            xg = (rij_ang, pi_ang, pj_ang)
            if x_pairs is not None:
                xg = tuple(t.index_select(0, x_pairs) for t in xg)
            x = torch.cat([q, self.xnet(q, types, *xg, exchange=exchange)], dim=-1)
            return self.fitting(x, types, comp)
        feats = self.message_features(q, types, geom, exchange=exchange)
        return self.fitting(torch.cat(feats, dim=-1), types, comp)

    def _charged(self, geom, types, comp, exchange, spins, charge: Optional[ChargeInput]):
        """The per-atom energies of a model with ``charge``."""
        if charge is None:
            raise ValueError("a model with charge needs the total charge, the positions and the cell of every frame")
        if exchange is not None:
            raise NotImplementedError("a model with charge has no domain decomposition")
        q = (self.descriptor(*geom, types, spins) - self.q_mean) * self.q_inv_std
        if self.charge.embeds:
            q = self.charge.embed(q, charge)
        x = torch.cat(self.message_features(q, types, geom), dim=-1)
        return self.charge(self.fitting(x, types, comp), x, types, charge)

    @property
    def x_subset(self) -> bool:
        """MIRAP-X has a shorter cutoff than the angular list: passing it only
        the pairs within (:meth:`x_pair_index`) saves their work."""
        return self.xnet is not None and self.xnet.rc < self.rc_angular

    def x_pair_index(self, rij_ang):
        """Indices of the angular pairs within the MIRAP-X cutoff (eager: the
        count depends on the data)."""
        r = torch.linalg.vector_norm(rij_ang, dim=-1)
        return torch.nonzero(r < self.xnet.rc).squeeze(1)

    def message_features(self, q, types, geom, n_layers: Optional[int] = None, exchange=None):
        """[q̂, m̂^(1), …, m̂^(n)] after the first ``n_layers`` message layers
        (default all; mirap/mp.py). Layer t computes its features h from the
        concatenation of the ones before it. ``exchange``: see :meth:`forward`
        (the features of a layer that a later layer reads)."""
        feats = [q]
        layers = self.mp_stack[:n_layers]
        for t, layer in enumerate(layers):
            m = layer(torch.cat(feats, dim=-1) if len(feats) > 1 else q, types, *geom)[0]
            if exchange is not None and t + 1 < len(layers):
                m = exchange(m)
            feats.append(m)
        return feats

    def zbl_pair(self, types, pi_ang, pj_ang, rij_ang, need_grad: bool = True):
        return ops.compute_zbl_pair(
            types, pi_ang, pj_ang, rij_ang, self.zbl_zizj_pair,
            self.zbl_a_inv_pair, self.zbl_rc_inner_pair, self.zbl_rc_outer_pair,
            need_grad=need_grad)

    @torch.no_grad()
    def calibrate(self, batches):
        """Fix the descriptor scaling from data; called once before
        training, over the whole training set: centre on
        the mean, divide by max - min — robust to heavy-tailed columns and
        outlier frames, so training inputs stay O(1)."""
        s1 = qmin = qmax = None
        n = 0
        kept, n_kept = [], 0        # a few batches for the message-layer scaling
        for b in batches:
            if self.mp is not None and n_kept < MP_CALIB_ATOMS:
                kept.append(b)
                n_kept += b["atom_types"].shape[0]
            q = self.descriptor(*geometry_args(b), b.get("magmoms")).double()
            if s1 is None:
                s1 = q.sum(0)
                qmin, qmax = q.min(0).values, q.max(0).values
            else:
                s1 = s1 + q.sum(0)
                qmin = torch.minimum(qmin, q.min(0).values)
                qmax = torch.maximum(qmax, q.max(0).values)
            n += q.shape[0]
        mean = s1 / n
        scale = qmax - qmin
        scale = torch.where(scale > 1e-8 * scale.max().clamp(min=1e-30), scale,
                            torch.ones_like(scale))
        self.q_mean.copy_(mean.to(self.q_mean.dtype))
        self.q_inv_std.copy_((1.0 / scale).to(self.q_inv_std.dtype))
        if self.mp is not None:
            self._calibrate_messages(kept)

    @torch.no_grad()
    def _calibrate_messages(self, batches):
        """Initial scaling of every layer's m (with the initial weights) on a
        few batches, in order: layer t is calibrated with the scalings of
        the layers before it set. The layer-1 scaling must already be set."""
        for t, layer in enumerate(self.mp_stack):
            stats = ColumnStats()
            for b in batches:
                geom, types = geometry_args(b)[:6], b["atom_types"]
                spins = b.get("magmoms")
                sums = self.scatter_terms(*self.pair_terms(*geom, types, spins))
                q = (self.descriptor_from_sums(sums, types, spins) - self.q_mean) * self.q_inv_std
                feats = self.message_features(q, types, geom, n_layers=t)
                x = torch.cat(feats, dim=-1) if len(feats) > 1 else q
                stats.add(layer.raw(x, types, *geom)[0])
            layer.set_scaling(stats)


def geometry_args(batch) -> Tuple:
    return (batch["rij_rad"], batch["rij_ang"], batch["pair_i_rad"],
            batch["pair_j_rad"], batch["pair_i_ang"], batch["pair_j_ang"],
            batch["atom_types"])


def energy_forces_virial(model: MIRAPModel, energy_fn, rij_rad, rij_ang,
                         pi_rad, pj_rad, pi_ang, pj_ang, types,
                         create_graph: bool, spins=None):
    """Per-atom energy, forces and per-atom virial by autograd, and with
    ``spins`` (N, 3) the magnetic forces -dE/dm (N, 3).

    ``energy_fn(rr, ra)`` (``energy_fn(rr, ra, spins)``) returns per-atom
    energies without ZBL (the model's forward, or a functional call of it
    during tracing).
    """
    rr = rij_rad.detach().requires_grad_(True)
    ra = rij_ang.detach().requires_grad_(True)
    wrt = [rr, ra]
    if spins is not None:
        wrt.append(spins.detach().requires_grad_(True))
    ei = energy_fn(*wrt)
    grads = torch.autograd.grad(ei.sum(), wrt, create_graph=create_graph, allow_unused=True)
    out = _with_zbl(model, ei, rr, grads[0], ra, grads[1], rij_ang, pi_rad, pj_rad, pi_ang, pj_ang,
                    types)
    return out if spins is None else out + (-grads[2],)


def charged_energy_forces_virial(model: MIRAPModel, geom, charge: ChargeInput, create_graph: bool, comp=None,
                                 spins=None):
    """As :func:`energy_forces_virial` for a model with ``charge``, whose
    energy depends on the positions and cells beside the pair vectors.
    ``geom``: the arguments of :func:`geometry_args`. The virial of the
    Coulomb energy is spread evenly over the atoms of its frame."""
    rij_rad, rij_ang, pi_rad, pj_rad, pi_ang, pj_ang, types = geom
    rr = rij_rad.detach().requires_grad_(True)
    ra = rij_ang.detach().requires_grad_(True)
    x = charge.positions.detach().requires_grad_(True)
    cells = charge.cells.detach()
    strain = torch.zeros_like(cells).requires_grad_(True)
    counts = torch.tensor(charge.counts, device=x.device)
    frame = torch.repeat_interleave(torch.arange(len(charge.counts), device=x.device), counts)
    strained = charge._replace(positions=x + torch.einsum("na,nab->nb", x, strain[frame]),
                               cells=cells + cells @ strain)
    wrt = [rr, ra, x, strain]
    if spins is not None:
        spins = spins.detach().requires_grad_(True)
        wrt.append(spins)
    ei = model(rr, ra, pi_rad, pj_rad, pi_ang, pj_ang, types, comp=comp, spins=spins, charge=strained)
    grads = torch.autograd.grad(ei.sum(), wrt, create_graph=create_graph, allow_unused=True)
    ei, forces, virial = _with_zbl(model, ei, rr, grads[0], ra, grads[1], rij_ang, pi_rad, pj_rad, pi_ang,
                                   pj_ang, types)
    if grads[2] is not None:
        forces = forces - grads[2]
        virial = virial - (grads[3].flatten(1) / counts.unsqueeze(1))[frame]
    return (ei, forces, virial) + (() if spins is None else (-grads[4],))


def _with_zbl(model, ei, rr, gr, ra, ga, rij_ang, pi_rad, pj_rad, pi_ang, pj_ang, types):
    """(energies, forces, per-atom virial) from the energies without ZBL and their pair gradients."""
    gr = torch.zeros_like(rr) if gr is None else gr
    ga = torch.zeros_like(ra) if ga is None else ga
    if model.has_zbl:
        e_zbl, g_zbl = model.zbl_pair(types, pi_ang, pj_ang, rij_ang)
        ei = ei.index_add(0, pi_ang, e_zbl)
        ga = ga + g_zbl
    n = types.shape[0]
    forces, virial = ops.accumulate_forces_virial(
        n, pi_rad, pj_rad, rr, gr, pi_ang, pj_ang, ra, ga, rr.dtype, rr.device)
    return ei, forces, virial


def centroid_virials(model: MIRAPModel, rij_rad, rij_ang, pi_rad, pj_rad, pi_ang, pj_ang,
                     types, comp=None, spins=None):
    """Per-atom energies, forces and the (N, 9) per-atom virials in the
    centroid form of the site energies, W_k = sum_i (x_i - x_k) (x) dU_i/dx_k
    (row-major, [a][b] = sum r_a F_b), for a model with at most one message
    layer (eager).

    The pair gradients give W directly where U_i depends on the pairs of atom
    i only (:func:`energy_forces_virial`). A message layer adds the features
    h_j of the neighbours j of i (mirap/mp.py), which depend on the pairs
    (j, k) of the descriptor of j. With x_i - x_k = (x_i - x_j) + (x_j - x_k),
    the second part is the pair form with the total gradient of h_j, which the
    pair gradients hold; the first adds, per Cartesian direction a,

        g_j^a = sum_i (x_i - x_j)^a dU_i/dh_j,
        W_k^a += G^a_jk,  W_j^a -= G^a_jk,  G^a_jk = d(g_j^a . h_j)/dr_jk,

    three more gradients of h."""
    if model.xnet is not None or len(model.mp_stack) > 1:
        raise NotImplementedError("the per-atom virial of MIRAP-X and of models with more than "
                                  "one message layer is not supported")
    rr = rij_rad.detach().requires_grad_(True)
    ra = rij_ang.detach().requires_grad_(True)
    layer = model.mp_stack[0] if model.mp_stack else None
    tap = {}
    if layer is not None:
        layer.tap = tap
    try:
        ei = model(rr, ra, pi_rad, pj_rad, pi_ang, pj_ang, types, comp=comp, spins=spins)
    finally:
        if layer is not None:
            layer.tap = None
    wrt = [rr, ra] + ([tap["h_pairs"]] if layer is not None else [])
    grads = torch.autograd.grad(ei.sum(), wrt, retain_graph=layer is not None, allow_unused=True)
    ei, forces, virial = _with_zbl(model, ei.detach(), rr, grads[0], ra, grads[1], rij_ang,
                                   pi_rad, pj_rad, pi_ang, pj_ang, types)
    if layer is not None:
        message_virial(virial.view(-1, 3, 3), tap, grads[2], rr, ra, pi_rad, pj_rad, pi_ang, pj_ang)
    return ei, forces, virial


def message_virial(w, tap: Dict, dh, rr, ra, pi_rad, pj_rad, pi_ang, pj_ang):
    """Adds the part through the features h of one message layer to the
    (N, 3, 3) per-atom virials ``w`` (:func:`centroid_virials`). ``tap``: the
    layer's h (N, k) with its graph to the pair vectors ``rr``, ``ra``, its
    pairs (rij, pi, pj) and the features h_pairs of their neighbours (the
    gathered h_j of each pair); ``dh``: dE/dh_pairs."""
    g = torch.zeros(w.shape[0], 3, dh.shape[1], dtype=dh.dtype, device=dh.device).index_add(
        0, tap["pj"], -tap["rij"].detach().unsqueeze(-1) * dh.unsqueeze(1))   # (N, 3, k)
    for a in range(3):
        ga = torch.autograd.grad(tap["h"], [rr, ra], g[:, a], retain_graph=a < 2, allow_unused=True)
        for gp, pi, pj in zip(ga, (pi_rad, pi_ang), (pj_rad, pj_ang)):
            if gp is not None:
                w[:, a].index_add_(0, pj, gp).index_add_(0, pi, -gp)


def _zbl_charges(cfg: MIRAPConfig) -> Tuple[torch.Tensor, torch.Tensor]:
    """(T, T) float64 ZBL pair constants: K_C Z_a Z_b and the inverse
    screening length (Z_a^0.23 + Z_b^0.23) · 2.134563 (a =
    0.46848 Å / (Z_a^0.23 + Z_b^0.23))."""
    zf = torch.tensor([ELEMENTS.index(n) + 1 for n in cfg.type_names], dtype=torch.float64)
    zi, zj = zf.view(-1, 1), zf.view(1, -1)
    return K_C_SP * zi * zj, (zi ** 0.23 + zj ** 0.23) * 2.134563


def zbl_pair_windows(pairs: Dict[str, List[float]],
                     type_names: List[str]) -> Dict[Tuple[int, int], Tuple[float, float]]:
    """``zbl_pairs`` ({"A-B": [r_inner, r_outer]}) as {(a, b): (r_inner,
    r_outer)} over element indices, a <= b; checks the keys and windows."""
    out = {}
    for key, win in pairs.items():
        names = key.split("-")
        if len(names) != 2 or any(n not in type_names for n in names):
            raise ValueError(f"zbl_pairs key {key!r}: two elements of type_names "
                             "joined by '-', e.g. \"H-O\"")
        a, b = sorted(type_names.index(n) for n in names)
        if (a, b) in out:
            raise ValueError(f"zbl_pairs: the pair {key!r} is given twice")
        if len(win) != 2 or not 0.0 <= float(win[0]) < float(win[1]):
            raise ValueError(f"zbl_pairs {key!r}: [r_inner, r_outer] with "
                             f"0 <= r_inner < r_outer, got {win}")
        out[(a, b)] = (float(win[0]), float(win[1]))
    return out


def _zbl_tables(cfg: MIRAPConfig) -> Dict[str, torch.Tensor]:
    """(T, T) ZBL tables in the layout of ``ops.compute_zbl_pair``, with the
    universal screening function: the ``zbl`` / ``zbl_typewise_factor``
    window for every pair, then the ``zbl_pairs`` windows over it. Pairs
    without ZBL get K_C Z_a Z_b = 0 (and the window (0, 1), so the switching
    function stays finite). Every outer radius must lie within the pair's
    angular cutoff: ZBL runs on the angular pairs."""
    z = [ELEMENTS.index(n) + 1 for n in cfg.type_names]
    T = len(z)
    zizj, a_inv = _zbl_charges(cfg)
    if cfg.zbl is None:
        rc_i = torch.zeros(T, T, dtype=torch.float64)
        rc_o = torch.ones(T, T, dtype=torch.float64)
        on = torch.zeros(T, T, dtype=torch.bool)
    elif cfg.zbl_typewise_factor is not None:
        rt = torch.tensor([2.0 * cfg.zbl_typewise_factor * COVALENT_RADIUS[x - 1]
                           for x in z], dtype=torch.float64)
        rc_o = torch.clamp(0.5 * (rt.view(-1, 1) + rt.view(1, -1)), max=cfg.zbl)
        rc_i = torch.zeros_like(rc_o)
        on = torch.ones(T, T, dtype=torch.bool)
    else:
        rc_o = torch.full((T, T), float(cfg.zbl), dtype=torch.float64)
        rc_i = torch.full((T, T), float(cfg.zbl) / 2.0, dtype=torch.float64)
        on = torch.ones(T, T, dtype=torch.bool)
    for (a, b), (ri, ro) in zbl_pair_windows(cfg.zbl_pairs or {}, cfg.type_names).items():
        for x, y in ((a, b), (b, a)):
            rc_i[x, y], rc_o[x, y], on[x, y] = ri, ro, True
    rc_a = (torch.from_numpy(cutoff_pair_table(cfg.cutoff_angular_per_type))
            if cfg.cutoff_angular_per_type is not None
            else torch.full((T, T), float(cfg.cutoff_angular), dtype=torch.float64))
    bad = on & (rc_o > rc_a + 1e-12)
    if bad.any():
        a, b = (int(v) for v in bad.nonzero()[0])
        raise ValueError(f"ZBL outer radius {float(rc_o[a, b])} of {cfg.type_names[a]}-"
                         f"{cfg.type_names[b]} exceeds its angular cutoff "
                         f"{float(rc_a[a, b])} (ZBL runs on the angular pairs)")
    zizj = torch.where(on, zizj, torch.zeros_like(zizj))
    return {"zbl_zizj_pair": zizj, "zbl_a_inv_pair": a_inv, "zbl_rc_inner_pair": rc_i,
            "zbl_rc_outer_pair": rc_o}
