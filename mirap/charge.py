# Copyright 2025 Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""
The total charge of the cell as an input (``charge`` in the model section):
insulators and semiconductors with charged point defects. E(positions, Q) for
a periodic cell of total charge Q (in e) with a uniform neutralising
background; per-atom charges are an output.

``method = "integer"``. Every atom predicts from its features the energy I_i of
giving an electron away and the energy B_i of taking one up (eV). A charge
state s of the cell puts a charge s_i of -1, 0 or +1 on every atom, with
Σ_i s_i = Q. Its energy is

    E(s) = Σ_{s_i=+1} I_i + Σ_{s_i=-1} B_i + 1/2 Σ_ij [s_i s_j J_ij + w_ij(s_i, s_j)]
    J_ij = Ewald sum of Gaussian charges / dielectric constant

(J_ii: the interaction of the charge with its periodic images and the
background, without the constant energy of the Gaussian itself, which belongs
to I_i and B_i). w is the learned part of the interaction of two charges
closer than ``pair_cutoff``, one function of the features of both atoms and of
their distance for each of the pairs ++, -- and +-. The cell has the free
energy of the charge states at the electronic temperature kT = ``smearing``,

    E = Σ_i E_i(features) + Q Σ_i κ_i / Ω - kT ln Σ_s exp(-E(s) / kT).

κ_i, from the features, is the contribution of an atom to the zero of the
potential, to which the energy of a charged cell refers (Ω: the volume).

Only whole electrons move, at any distance; an electron that several equal
sites can take is shared between them without repelling itself; where the
ground state changes from one s to another the energy and the forces are
smooth over a few kT. The states are found by :func:`integer_states`, all
those within ``WINDOW`` kT of the lowest; the sum over them is an explicit
function of I, B and J, so the forces, the virial and their derivatives need
no solution of a self-consistency problem. A cell whose lowest state has no
charges has the energy of the model without charge.

With ``states = "defects"`` the sum over the states of a cell with many defects
is that of mirap/charge_defects.py.

``method = "equilibrated"``: the charges minimise
Σ_i (χ_i q_i + η_i q_i² / 2) + 1/2 Σ_ij q_i q_j J_ij with Σ_i q_i = Q (J_ii with
the energy of the Gaussian), χ_i and η_i > 0 from the features; κ as above.

``method = "embedding"``: Q v_1 + Q² v_2, two learned vectors, is added to
the descriptor of every atom; no charges and no Coulomb energy.
"""

import dataclasses
import math
import warnings
from typing import Dict, List, NamedTuple, Optional, Tuple

import numpy as np
import torch
from torch import nn

from .charge_defects import defect_free_energy
from .common.constants import K_C_SP

METHODS = ("integer", "equilibrated", "embedding")
WINDOW = 25.0                  # kT: charge states this far above the lowest one are left out
MAX_SITES = 256                # atoms of the lowest I (and of the lowest B) that can hold a charge
MAX_STATES = 4096              # charge states kept, the lowest
MAX_PAIRS = 32                 # electrons transferred between atoms beyond the |Q| of the cell
SEEDS = 32                     # states that further transfers start from, at least
MAX_TRIALS = 4_000_000         # states formed at once from these (more seeds while they are fewer)
EWALD_TOL = 1e-10
IMAGE_BLOCK = 4_000_000        # pair images whose distances are computed at once
PAIR_CHANNELS = 8              # of the interaction of near charges: products of features
PAIR_BASIS = 4                 # and functions of the distance


@dataclasses.dataclass
class ChargeConfig:
    # "integer" (whole electrons on donor and acceptor levels), "equilibrated"
    # (charge equilibration) or "embedding" (the total charge as a feature)
    method: str = "integer"
    # the static dielectric constant of the material; required by the methods
    # with a Coulomb energy
    dielectric: Optional[float] = None
    # Gaussian width of the atomic charges (Å); two charges interact as points
    # beyond about 4 widths
    width: float = 1.0
    # kT of the charge states (eV): the ground state changes over a few kT, and
    # a charge shared by g equal atoms has the energy -kT ln g
    smearing: float = 0.05
    # the sum over the charge states: "all" (every state of the cell, up to about
    # five defects) or "defects" (exact within each defect and for two near ones,
    # otherwise the positions of electrons in different defects uncorrelated;
    # up to about 30 defects)
    states: str = "all"
    # hidden layers (SiLU) of the net that gives the levels I_i, B_i (or χ_i, η_i)
    neurons: List[int] = dataclasses.field(default_factory=lambda: [64])
    # the smallest I + B at the start of the training (eV): so far above the
    # neutral state that no electron moves before the levels are learned
    # (the largest host_gap of the data, if that is more)
    gap: float = 4.0
    # range of the learned interaction of two charges (Å; 0: none)
    pair_cutoff: float = 4.5
    # a frame without the key ``charge``: false, an error; true, neutral
    neutral_default: bool = False

    @classmethod
    def from_dict(cls, d: Dict) -> "ChargeConfig":
        unknown = set(d) - {f.name for f in dataclasses.fields(cls)}
        if unknown:
            raise ValueError(f"unknown charge keys: {sorted(unknown)}")
        return cls(**d)

    def validate(self):
        if self.method not in METHODS:
            raise ValueError(f"charge: method {self.method!r}, one of {METHODS}")
        if self.method != "embedding" and not (self.dielectric is not None and self.dielectric >= 1.0):
            raise ValueError("charge: dielectric, the dielectric constant of the material (at least 1), is needed")
        if not self.width > 0 or not self.smearing > 0 or not self.gap > 0:
            raise ValueError("charge: width (Å), smearing (eV) and gap (eV) are positive")
        if self.states not in ("all", "defects"):
            raise ValueError(f"charge: states {self.states!r}, \"all\" or \"defects\"")
        if not self.pair_cutoff >= 0:
            raise ValueError("charge: pair_cutoff (Å), 0 for none")
        if not self.neurons or min(self.neurons) < 1:
            raise ValueError("charge: neurons, the widths of the hidden layers")


class ChargeInput(NamedTuple):
    """What a model with charge reads beside the pair lists: ``total`` (B,)
    charges of the frames, ``positions`` (N, 3), ``cells`` (B, 3, 3) with the
    lattice vectors as rows, and ``counts``, the atoms per frame (the atoms of
    a frame are consecutive)."""
    total: torch.Tensor
    positions: torch.Tensor
    cells: torch.Tensor
    counts: List[int]


# ---------------------------------------------------------------------------
# Coulomb interaction

def _grid(n: List[int], device) -> torch.Tensor:
    """All integer triples with |k_a| <= n_a."""
    return torch.cartesian_prod(*(torch.arange(-m, m + 1, device=device) for m in n))


@torch.no_grad()
def _near_images(x: torch.Tensor, y: torch.Tensor, cell: torch.Tensor, rc: float, i: torch.Tensor,
                 j: torch.Tensor, itself: torch.Tensor):
    """(i, j, shift) of every image closer than ``rc`` of the pairs ``i`` (of
    ``x``), ``j`` (of ``y``): r = x_i - y_j + shift @ cell. ``itself``: the
    pairs of an atom with itself, whose zero distance is left out."""
    inv = torch.linalg.inv(cell)
    images = _grid(torch.ceil(rc * torch.linalg.vector_norm(inv, dim=0) + 0.5).long().tolist(), x.device).to(x.dtype)
    out = []
    step = max(1, IMAGE_BLOCK // images.shape[0])
    for k in range(0, max(i.shape[0], 1), step):                                        # (once without any pair)
        a, b = i[k:k + step], j[k:k + step]
        frac = (x[a] - y[b]) @ inv
        nearest = torch.round(frac)
        d = ((frac - nearest) @ cell).unsqueeze(1) + images @ cell                    # (pairs, images, 3)
        near = d.square().sum(-1) < rc * rc
        near[itself[k:k + step], images.shape[0] // 2] = False
        p, im = near.nonzero(as_tuple=True)
        out.append((a[p], b[p], images[im] - nearest[p]))
    return tuple(torch.cat(t) for t in zip(*out))


def coulomb_matrix(x: torch.Tensor, cell: torch.Tensor, width: float, dielectric: float = 1.0,
                   columns: Optional[torch.Tensor] = None) -> torch.Tensor:
    """(n, n) J_ij (eV/e²) of Gaussian charges of standard deviation ``width``
    at ``x`` in the periodic ``cell`` with a neutralising background and
    conducting surroundings: 1/2 Σ q_i q_j J_ij is the energy of the cell. J_ii
    holds the images and the background only; the energy of the Gaussian
    itself, k / (2 √π width), is left out. Differentiable in ``x`` and
    ``cell``. ``columns``: only these j."""
    dev, dt = x.device, x.dtype
    n = x.shape[0]
    vol = torch.linalg.det(cell).abs()
    inv = torch.linalg.inv(cell)
    k = K_C_SP / dielectric
    # the sum is split at Gaussians of width eta: their potential in reciprocal
    # space, the difference to those of ``width`` between near images
    eta = max(width, float(vol.detach()) ** (1.0 / 3.0) / 8.0)
    reach = math.sqrt(-math.log(EWALD_TOL))

    # reciprocal part: one of every G, -G
    gmax = reach / eta
    with torch.no_grad():
        lengths = torch.linalg.vector_norm(cell, dim=1)
        m = _grid([int(gmax * float(a) / (2.0 * math.pi)) for a in lengths], dev)
        m = m[m.shape[0] // 2 + 1:].to(dt)
        m = m[(m @ (2.0 * math.pi * inv.T)).square().sum(1) <= gmax * gmax]
    g = m @ (2.0 * math.pi * inv.T)
    g2 = g.square().sum(1)
    w = 8.0 * math.pi * k / vol * torch.exp(-eta * eta * g2) / g2
    phase = x @ g.T
    c, s = torch.cos(phase), torch.sin(phase)
    atom = torch.arange(n, device=dev)
    at = atom if columns is None else columns
    itself = (atom.unsqueeze(1) == at).to(dt)
    out = (c * w) @ c[at].T + (s * w) @ s[at].T - 4.0 * math.pi * k * (eta * eta - width * width) / vol
    if eta == width:
        return out - k / (math.sqrt(math.pi) * width) * itself

    # near images: of the pairs i <= j of a square matrix, of all pairs of a rectangular one
    if columns is None:
        i, j = torch.triu_indices(n, n, device=dev)
    else:
        i, j = (t.reshape(-1) for t in torch.meshgrid(atom, torch.arange(at.shape[0], device=dev), indexing="ij"))
    i, j, shift = _near_images(x, x[at], cell, 2.0 * eta * reach, i, j, i == at[j])
    r = torch.linalg.vector_norm(x[i] - x[at[j]] + shift @ cell, dim=1)
    v = k * (torch.erf(r / (2.0 * width)) - torch.erf(r / (2.0 * eta))) / r
    real = torch.zeros(out.numel(), dtype=dt, device=dev).index_add(0, i * at.shape[0] + j, v).view(out.shape)
    if columns is None:
        real = real + real.T - torch.diag(torch.diagonal(real))
    return out + real - k / (math.sqrt(math.pi) * eta) * itself


# ---------------------------------------------------------------------------
# Charge states

def _cap(name: str, value: int, what: str, cuts: Optional[List[str]]):
    """Notes in ``cuts`` that a limit was reached; without a list, a warning."""
    text = (f"charge: {name} = {value} (mirap/charge.py) leaves charge states out that may count: {what}. The "
            "free energy may be too high, by up to kT ln(all / kept states) if the lowest state is found")
    if cuts is None:
        warnings.warn(text)
    else:
        cuts.append(text)


class Coupling:
    """The interaction of the charges of atoms (n, n), the same but for the
    sign for all charges: the interface that :func:`integer_states` reads."""

    def __init__(self, j: torch.Tensor):
        self.j = j

    def sites(self, at: torch.Tensor):
        """(m, m) matrices of the atoms ``at``: of two holes, of two
        electrons, of a hole (row) with an electron (column)."""
        j = self.j[at][:, at]
        return j, j, -j

    def columns(self, at: torch.Tensor):
        """(n, m) interactions of a hole on any atom with holes and with
        electrons on ``at``, and of an electron with holes and with electrons."""
        j = self.j[:, at]
        return j, -j, -j, j


def _lowest(idx: torch.Tensor, e: torch.Tensor, keep: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """The ``keep`` lowest of the states ``idx`` (rows of carriers, any
    order) with energies ``e``, each once."""
    ok = torch.isfinite(e)
    idx, e = idx[ok], e[ok]
    if idx.shape[0] == 0:
        return idx, e
    if idx.shape[1] > 1:
        idx, inv = torch.unique(idx.sort(1).values, dim=0, return_inverse=True)
        e = torch.full((idx.shape[0],), math.inf, dtype=e.dtype, device=e.device).scatter_reduce(
            0, inv, e, "amin")
    e, order = e.topk(min(keep, e.shape[0]), largest=False)
    return idx[order], e


class _Search:
    """States as sets of carriers: carrier c < M is a hole on atom c, carrier
    M + c an electron on atom c. ``u``: energy of a carrier alone; ``w``:
    interaction of two, infinite for the same carrier and the same atom.
    ``window``: the energy range of the states that count."""

    def __init__(self, i: torch.Tensor, b: torch.Tensor, pp: torch.Tensor, mm: torch.Tensor, pm: torch.Tensor,
                 window: float):
        m = i.shape[0]
        self.m, self.window = m, window
        self.cut = False                                      # a list of states was cut within the window
        self.u = torch.cat([i + 0.5 * pp.diagonal(), b + 0.5 * mm.diagonal()])
        w = torch.cat([torch.cat([pp, pm], 1), torch.cat([pm.T, mm], 1)])
        # symmetric to the last bit: a closed series of moves must not gain energy, or the search does not end
        w = 0.5 * (w + w.T)
        same = torch.arange(m, device=i.device).repeat(2)
        self.w = torch.where(same.unsqueeze(0) == same.unsqueeze(1), math.inf, w)

    def field(self, idx: torch.Tensor) -> torch.Tensor:
        """(states, 2M) the energy of one more carrier."""
        return self.u + self.w[idx].sum(1)

    def add(self, idx, e, kind: slice, keep: int = MAX_STATES):
        """Every state with one more carrier of ``kind``."""
        new = (e.unsqueeze(1) + self.field(idx)[:, kind]).flatten()
        n = kind.stop - kind.start
        val, pos = new.topk(min(keep * (idx.shape[1] + 1), new.shape[0]), largest=False)
        row = torch.div(pos, n, rounding_mode="floor")
        return _lowest(torch.cat([idx[row], (kind.start + pos % n).unsqueeze(1)], 1), val, keep)

    def add_pair(self, idx, e, keep: int = MAX_STATES):
        """The lowest states with one more hole and one more electron."""
        m = self.m
        f = self.field(idx)
        new = (e.view(-1, 1, 1) + f[:, :m].unsqueeze(2) + f[:, m:].unsqueeze(1) + self.w[:m, m:]).flatten()
        val, pos = new.topk(min(keep, new.shape[0]), largest=False)
        row = torch.div(pos, m * m, rounding_mode="floor")
        hole, electron = torch.div(pos % (m * m), m, rounding_mode="floor"), m + pos % m
        return _lowest(torch.cat([idx[row], hole.unsqueeze(1), electron.unsqueeze(1)], 1), val, keep)

    def kept(self, idx, e):
        """``idx``, ``e`` as they are; notes whether the list was cut."""
        self.cut |= e.shape[0] == MAX_STATES and bool(e[-1] < e[0] + self.window)
        return idx, e

    def hops(self, idx, e):
        """``idx`` with the states one carrier's move away from the lowest of
        them, repeated until the lowest energy stays."""
        k = idx.shape[1]
        if k < 2:
            return self.kept(idx, e)
        while True:
            best = e[0]
            top = idx[e < best + self.window][:SEEDS * k]
            te = e[:top.shape[0]]
            found = [(idx, e)]
            for c in range(k):
                rest = torch.cat([top[:, :c], top[:, c + 1:]], 1)
                # the energy without carrier c: its field at itself is infinite
                alone = self.u[top[:, c]] + self.w[rest, top[:, c:c + 1]].sum(1)
                for kind in (slice(0, self.m), slice(self.m, 2 * self.m)):
                    sel = (top[:, c] >= kind.start) & (top[:, c] < kind.stop)
                    if sel.any():
                        found.append(self.add(rest[sel], (te - alone)[sel], kind))
            idx, e = _lowest(torch.cat([x[0] for x in found]), torch.cat([x[1] for x in found]), MAX_STATES)
            if not e[0] < best - 1e-9 * max(1.0, abs(float(best))):
                break
        return self.kept(idx, e)


def _search_states(s: _Search, total: int) -> Tuple[List[Tuple[torch.Tensor, torch.Tensor]], float]:
    """Lists of states (rows of carriers, energies), one for every number of
    carriers, and the lowest energy."""
    dev = s.u.device
    idx = torch.zeros((1, 0), dtype=torch.long, device=dev)
    e = torch.zeros(1, dtype=torch.float64, device=dev)
    kind = slice(0, s.m) if total > 0 else slice(s.m, 2 * s.m)
    for _ in range(abs(total)):
        idx, e = s.kept(*s.add(idx, e, kind))
    found = [s.hops(idx, e)]
    lowest = float(found[0][1][0])
    seeds = max(SEEDS, MAX_TRIALS // (s.m * s.m))
    for pairs in range(MAX_PAIRS + 1):
        idx, e = found[-1]
        near = e <= e[0] + s.window
        near[:SEEDS] = True
        few = int(near.sum()) > seeds
        idx, e = s.add_pair(idx[near][:seeds], e[near][:seeds])
        if e.shape[0] == 0 or float(e[0]) > lowest + s.window:
            break
        if pairs == MAX_PAIRS:
            raise RuntimeError(f"charge: the lowest state of a cell with charge {total} may have more than MAX_PAIRS = "
                               f"{MAX_PAIRS} (mirap/charge.py) electrons moved between its atoms")
        s.cut |= few
        found.append(s.hops(idx, e))
        lowest = min(lowest, float(found[-1][1][0]))
    return found, lowest


@torch.no_grad()
def integer_states(i: torch.Tensor, b: torch.Tensor, coupling, total: int, kt: float,
                   cuts: Optional[List[str]] = None) -> torch.Tensor:
    """(states, n) charges -1, 0, +1 of the atoms, all states of total charge
    ``total`` within ``WINDOW`` kT of the lowest one (at most ``MAX_STATES``).
    ``i``, ``b`` (n,): the energies of a positive and of a negative atom;
    ``coupling``: their interaction, the matrix of :func:`coulomb_matrix` or an
    object with the methods of :class:`Coupling`.

    The |total| carriers are placed one after the other, each on every atom,
    and the lowest states are kept; pairs of a hole and an electron are added
    to these as long as they lead to states within the window; the carriers of
    the lowest states are then moved one at a time until no move lowers the
    energy. Up to two carriers this is exhaustive, beyond a search.

    With more than ``MAX_SITES`` atoms the carriers are placed on the atoms of
    the lowest I and B; the choice is repeated with the potential of the
    charges of the lowest state added to the levels until the energy of that
    state stays.

    ``cuts``: a list that receives a message for every limit that left states
    out; None: a warning instead."""
    n = i.shape[0]
    if abs(total) > n:
        raise ValueError(f"a total charge of {total} on {n} atoms")
    if torch.is_tensor(coupling):
        coupling = Coupling(coupling)
    dt, i, b = i.dtype, i.double(), b.double()
    window = WINDOW * kt
    sites = torch.arange(n, device=i.device)
    hole, electron, carriers, best, left_out = i, b, sites[:0], math.inf, False
    while True:
        if n > MAX_SITES:
            half = MAX_SITES // 2
            sites = torch.unique(torch.cat([hole.topk(half, largest=False).indices,
                                            electron.topk(half, largest=False).indices, carriers]))
        s = _Search(i[sites], b[sites], *(w.double() for w in coupling.sites(sites)), window)
        found, lowest = _search_states(s, total)
        if n <= MAX_SITES or not lowest < best - 1e-9 * max(1.0, abs(lowest)):
            break
        best = lowest
        # the levels in the potential of the lowest state, as it is or without one of its carriers, whichever is lowest
        idx = min(found, key=lambda x: float(x[1][0]))[0][0]
        plus = idx < s.m
        carriers = sites[idx % s.m]
        hh, he, eh, ee = (w.double() for w in coupling.columns(carriers))
        rows = torch.arange(carriers.shape[0], device=i.device)
        for w in (hh, he, eh, ee):                                                    # not with the same atom
            w[carriers, rows] = 0.0
        on_hole, on_electron = torch.where(plus, hh, he), torch.where(plus, eh, ee)
        own = torch.where(plus, s.u[idx] + on_hole[carriers].sum(1), s.u[idx] + on_electron[carriers].sum(1))
        fh, fe = on_hole.sum(1, keepdim=True), on_electron.sum(1, keepdim=True)
        hole = i + torch.cat([fh, fh - on_hole], 1).amin(1)
        electron = b + torch.cat([fe, fe - on_electron], 1).amin(1)
        # one carrier moved to an atom that is not among the sites
        out = torch.ones(n, dtype=torch.bool, device=i.device)
        out[sites] = False
        moved = torch.where(plus, i.unsqueeze(1) + fh - on_hole, b.unsqueeze(1) + fe - on_electron) - own
        left_out = bool((moved[out] < window).any())
    if left_out:
        _cap("MAX_SITES", MAX_SITES, f"those with charges on others of the {n} atoms", cuts)
    e = torch.cat([x[1] for x in found])
    keep = e <= lowest + window
    states = torch.zeros((e.shape[0], n), dtype=dt, device=i.device)
    row = 0
    for idx, ek in found:
        c = idx % s.m
        q = torch.where(idx < s.m, 1.0, -1.0).to(dt)
        rows = torch.arange(row, row + idx.shape[0], device=i.device).unsqueeze(1).expand_as(idx)
        states[rows, sites[c]] = q
        row += idx.shape[0]
    if s.cut or int(keep.sum()) > MAX_STATES:
        _cap("MAX_STATES", MAX_STATES, "too many defects or atoms with equal levels", cuts)
    e, states = e[keep], states[keep]
    return states[e.argsort()[:MAX_STATES]]


def charge_energies(counts: np.ndarray, q: np.ndarray, energy: np.ndarray) -> np.ndarray:
    """(2,) the mean energies of a positive and of a negative charge in frames
    with the element ``counts`` (F, T), the positive and negative charges ``q``
    (F, 2) and the energies (F,): least squares on the differences between
    frames of the same composition, so that the energy of a defect is not
    taken for that of its charge. A sign without such differences is fitted
    beside the energies of the elements; one without charged frames has the
    negative of the other (a shift of the zero of the potential)."""
    if len(energy) == 0 or not q.any():
        return np.zeros(2)
    _, group = np.unique(counts, axis=0, return_inverse=True)
    group = group.reshape(-1)
    size = np.bincount(group)

    def within(v):
        return v - (np.bincount(group, v) / size)[group]
    dq = np.column_stack([within(q[:, 0]), within(q[:, 1])])
    known = (dq * dq).sum(0) > 1e-8
    columns = np.column_stack([counts, q])
    out = np.linalg.lstsq(columns, energy, rcond=1e-8)[0][-2:]
    if known.any():
        out[known] = np.linalg.lstsq(dq[:, known], within(energy), rcond=1e-8)[0]
    present = q.any(0)
    if not present.all():
        out[~present] = -out[present]
    return out


# ---------------------------------------------------------------------------
# The model's part

class _ModelCoupling:
    """The interaction of the charges of one frame, J and the learned part w,
    with the methods of :class:`Coupling`; differentiable."""

    def __init__(self, model: "ChargeModel", h: torch.Tensor, x: torch.Tensor, cell: torch.Tensor):
        cc = model.cc
        self.x, self.cell, self.cc, self.c = x, cell, cc, None
        if cc.pair_cutoff > 0:
            self.c = model.pair_c
            a = torch.tanh(h @ model.pair_w).view(h.shape[0], 2, PAIR_CHANNELS - 1)
            self.a = nn.functional.pad(a, (1, 0), value=1.0)                       # (atoms, hole / electron, channels)

    def _near(self, rows: torch.Tensor, cols: torch.Tensor, kinds) -> List[torch.Tensor]:
        """w of every row with every column (images included) for the
        ``kinds`` (function, sign of the row, sign of the column)."""
        x, rc = self.x, self.cc.pair_cutoff
        n, m = rows.shape[0], cols.shape[0]
        i, j = (t.reshape(-1) for t in torch.meshgrid(torch.arange(n, device=x.device),
                                                      torch.arange(m, device=x.device), indexing="ij"))
        i, j, shift = _near_images(x[rows], x[cols], self.cell, rc, i, j, rows[i] == cols[j])
        t = torch.linalg.vector_norm(x[rows[i]] - x[cols[j]] + shift @ self.cell, dim=1) / rc
        # Chebyshev polynomials of 2t - 1 under an envelope with two continuous derivatives at the cutoff
        y = 2.0 * t - 1.0
        basis = [torch.ones_like(y), y]
        for _ in range(PAIR_BASIS - 2):
            basis.append(2.0 * y * basis[-1] - basis[-2])
        f = torch.stack(basis, 1) * ((1.0 - t * t) ** 3).unsqueeze(1)
        out = []
        for k, si, sj in kinds:
            w = ((f @ self.c[k]) * self.a[rows[i], si] * self.a[cols[j], sj]).sum(1)
            out.append(torch.zeros(n * m, dtype=w.dtype, device=w.device).index_add(0, i * m + j, w).view(n, m))
        return out

    def sites(self, at: torch.Tensor):
        j = coulomb_matrix(self.x[at], self.cell, self.cc.width, self.cc.dielectric)
        if self.c is None:
            return j, j, -j
        pp, mm, pm = self._near(at, at, ((0, 0, 0), (1, 1, 1), (2, 0, 1)))
        return j + pp, j + mm, pm - j

    def columns(self, at: torch.Tensor):
        j = coulomb_matrix(self.x, self.cell, self.cc.width, self.cc.dielectric, at)
        if self.c is None:
            return j.clone(), -j, -j, j
        rows = torch.arange(self.x.shape[0], device=self.x.device)
        pp, pm, mp, mm = self._near(rows, at, ((0, 0, 0), (2, 0, 1), (2, 1, 0), (1, 1, 1)))
        return j + pp, pm - j, mp - j, j + mm


def host_deficit(levels: torch.Tensor, host: torch.Tensor, frame: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """(sum, atoms): how far (eV) the ``levels`` (N, 2) of the atoms of frames
    without defects lie inside the band gap. ``host`` (B, 2): the band gap and
    the valence band maximum of the frames (eV; NaN: not given), ``frame``
    (N,): the frame of every atom. No hole costs less than -vbm and no
    electron less than vbm + gap; without vbm, both together not less than
    the gap."""
    gap, vbm = host[frame].unbind(1)
    known, edges = ~torch.isnan(gap), ~torch.isnan(vbm)
    gap, vbm = torch.nan_to_num(gap), torch.nan_to_num(vbm)
    i, b = levels.unbind(1)
    single = (-vbm - i).clamp(min=0.0) + (vbm + gap - b).clamp(min=0.0)
    both = (gap - i - b).clamp(min=0.0)
    return (torch.where(edges, single, both) * known).sum(), known.to(levels.dtype).sum()


class ChargeModel(nn.Module):
    """The energy of the charges on top of the per-atom energies, and what the
    model needs of the total charge (see the module docstring). ``charges``
    holds the (N,) mean atomic charges of the last call (None for
    ``"embedding"``), ``edges`` its levels (N, 2) I_i and B_i with the shift
    of the potential of their frame (``"integer"``; :func:`host_deficit`).
    With ``cuts`` set to a list, that list receives the messages of the limits
    that left charge states out in a call, instead of warnings."""

    def __init__(self, cc: ChargeConfig, num_types: int, dim: int, dim_fit: int, dtype=torch.float32):
        """``dim``: the size of the descriptor; ``dim_fit``: that of the
        fitting net's input without the element embedding."""
        super().__init__()
        cc.validate()
        self.cc = cc
        self.charges: Optional[torch.Tensor] = None
        self.edges: Optional[torch.Tensor] = None
        self.cuts: Optional[List[str]] = None
        # the energies of a positive and of a negative charge common to all
        # atoms (eV; "equilibrated": χ and 0), set from the data by the trainer
        self.register_buffer("offset", torch.tensor([0.5 * cc.gap] * 2, dtype=dtype))
        if cc.method == "embedding":
            self.w_total = nn.Parameter(0.1 * torch.randn(2, dim, dtype=dtype))
            return
        sizes = [dim_fit] + list(cc.neurons)
        self.type_emb = nn.Parameter(torch.randn(num_types, cc.neurons[0], dtype=dtype))
        self.w = nn.ParameterList(nn.Parameter(torch.randn(a, b, dtype=dtype) / math.sqrt(a))
                                  for a, b in zip(sizes[:-1], sizes[1:]))
        self.b = nn.ParameterList(nn.Parameter(torch.zeros(b, dtype=dtype)) for b in sizes[1:])
        # zero: every atom starts with the same levels
        self.w_out = nn.Parameter(torch.zeros(sizes[-1], 2, dtype=dtype))
        # κ_i in units of e²/(4πε0) width²; zero
        self.kappa = nn.Parameter(torch.zeros(sizes[-1], dtype=dtype))
        if cc.method == "integer" and cc.pair_cutoff > 0:
            # the interaction of near charges: features of a hole and of an electron, and the coefficients of
            # the pairs ++, --, +- (zero: none at the start)
            self.pair_w = nn.Parameter(torch.randn(sizes[-1], 2 * (PAIR_CHANNELS - 1), dtype=dtype)
                                       / math.sqrt(sizes[-1]))
            self.pair_c = nn.Parameter(torch.zeros(3, PAIR_BASIS, PAIR_CHANNELS, dtype=dtype))

    @property
    def embeds(self) -> bool:
        return self.cc.method == "embedding"

    @torch.no_grad()
    def set_offset(self, positive: float, negative: float, host_gap: float = 0.0):
        """The common levels from the mean energies of one positive and of one
        negative charge in the training data and the band gap of the crystal
        without defects (0: not given)."""
        cc = self.cc
        if cc.method == "equilibrated":
            values = (0.5 * (positive - negative), 0.0)
        elif cc.method == "integer":
            lift = 0.5 * max(max(cc.gap, host_gap) - positive - negative, 0.0)
            values = (positive + lift, negative + lift)
        else:
            values = (positive, negative)
        self.offset.copy_(torch.tensor(values, dtype=self.offset.dtype))

    def embed(self, q: torch.Tensor, inp: ChargeInput) -> torch.Tensor:
        """The descriptor with the total charge of the frame added ("embedding")."""
        t = inp.total.to(q.dtype)
        counts = torch.tensor(inp.counts, device=q.device)
        return q + torch.repeat_interleave(torch.stack([t, t * t], 1) @ self.w_total, counts, dim=0)

    def hidden(self, x: torch.Tensor, types: torch.Tensor) -> torch.Tensor:
        """The last hidden layer, from which the levels, κ and w are read."""
        h = x
        for k, (w, b) in enumerate(zip(self.w, self.b)):
            h = h @ w + b
            if k == 0:
                h = h + self.type_emb[types]
            h = nn.functional.silu(h)
        return h

    def forward(self, ei: torch.Tensor, x: torch.Tensor, types: torch.Tensor, inp: ChargeInput) -> torch.Tensor:
        """``ei`` (N,) with the energy of the charges added; every frame's sum
        is its energy, the share of the single atoms a convention (levels and
        potential energy with the atom, the rest over the frame)."""
        if self.embeds:
            t = inp.total.to(ei.dtype)
            counts = torch.tensor(inp.counts, device=ei.device)
            e = t.clamp(min=0.0) * self.offset[0] + (-t).clamp(min=0.0) * self.offset[1]
            self.charges = None
            return ei + torch.repeat_interleave(e / counts, counts)
        h = self.hidden(x, types)
        lv = h @ self.w_out + self.offset              # I_i and B_i, or χ_i and the free variable of η_i
        counts = torch.tensor(inp.counts, device=ei.device)
        frame = torch.repeat_interleave(torch.arange(len(inp.counts), device=ei.device), counts)
        # the zero of the potential, Σ κ / Ω
        kappa = K_C_SP * self.cc.width ** 2 * (h @ self.kappa) / torch.linalg.det(inp.cells).abs()[frame]
        zero = torch.zeros_like(inp.total).index_add(0, frame, kappa)[frame]
        integer = self.cc.method == "integer"
        self.edges = torch.stack([lv[:, 0] + zero, lv[:, 1] - zero], 1) if integer else None
        parts, charges, a = [], [], 0
        for f, n in enumerate(inp.counts):
            at = slice(a, a + n)
            if integer:
                e, q = self._integer(lv[at], h[at], inp.positions[at], inp.cells[f], float(inp.total[f]))
            else:
                e, q = self._equilibrated(lv[at], inp.positions[at], inp.cells[f], float(inp.total[f]))
            parts.append(e)
            charges.append(q.detach())
            a += n
        self.charges = torch.cat(charges)
        ei = ei + torch.cat(parts) + inp.total[frame] * kappa
        # every parameter is part of the graph whatever the charges: the ranks of a parallel run fix the list of
        # the gradients they sum at the first step
        return ei + 0.0 * sum(p.sum() for p in self.parameters())

    def _integer(self, lv, h, x, cell, total: float):
        """(per-atom shares of the free energy, mean charges) of one frame."""
        cc, n = self.cc, lv.shape[0]
        if total != round(total):
            raise ValueError(f"charge: a total charge of {total} (method \"integer\": a whole number)")
        i, b, cuts = lv[:, 0], lv[:, 1], self.cuts
        if cc.states == "defects":
            free, on, q = defect_free_energy(i, b, _ModelCoupling(self, h, x, cell), x, cell, int(total), cc.smearing,
                                             WINDOW * cc.smearing, MAX_SITES, cuts=cuts)
            return (free / n).expand(n), torch.zeros_like(i).index_add(0, on, q)
        with torch.no_grad():
            states = integer_states(i, b, _ModelCoupling(self, h, x, cell), int(total), cc.smearing,
                                    cuts)
            on = (states != 0).any(0).nonzero().squeeze(1)
            s = states[:, on].to(lv.dtype)
        if on.numel() == 0:
            return torch.zeros_like(i), torch.zeros_like(i)
        up, down = s.clamp(min=0.0), (-s).clamp(min=0.0)
        pp, mm, pm = _ModelCoupling(self, h, x, cell).sites(on)
        site = (up * (i[on] + 0.5 * (up @ pp + down @ pm.T))                          # (states, sites)
                + down * (b[on] + 0.5 * (down @ mm + up @ pm)))
        es = site.sum(1)
        free = -cc.smearing * torch.logsumexp(-es / cc.smearing, 0)
        p = torch.softmax(-es / cc.smearing, 0)
        mean = p @ site
        e = torch.zeros_like(i).index_add(0, on, mean) + (free - mean.sum()) / n
        return e, torch.zeros_like(i).index_add(0, on, p @ s)

    def _equilibrated(self, lv, x, cell, total: float):
        cc, n = self.cc, lv.shape[0]
        chi, eta = lv[:, 0], nn.functional.softplus(lv[:, 1] + 5.0)
        self_energy = K_C_SP / cc.dielectric / (math.sqrt(math.pi) * cc.width)
        a = coulomb_matrix(x, cell, cc.width, cc.dielectric) + torch.diag(eta + self_energy)
        one = torch.ones(n, 1, dtype=a.dtype, device=a.device)
        kkt = torch.cat([torch.cat([a, one], 1), torch.cat([one.T, torch.zeros_like(one[:1])], 1)])
        rhs = torch.cat([-chi, torch.full_like(chi[:1], total)])
        q = torch.linalg.solve(kkt, rhs)[:n]
        return q * (chi + 0.5 * (a @ q)), q
