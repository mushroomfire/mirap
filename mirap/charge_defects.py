# Copyright 2025 Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""
The free energy of the charge states of a cell with many defects
(``states = "defects"`` in the charge section; mirap/charge.py for the model).

A state is written as x in {0, 1}^2m, the holes and the electrons on m atoms,
with the energy E(x) = u·x + 1/2 x·W x. The atoms that can hold a charge within
``WINDOW`` kT of the lowest state (:func:`active_sites`) are grouped into
defects by distance (:func:`group_sites`). All states of one defect are summed
exactly; of different defects,

1. a configuration n gives every defect a its charge n_a, Σ_a n_a = Q. In the
   first-order model a defect of charge n_a has the mean occupations
   x0_a(n_a) of the isolated defect, and
   E1(n) = Σ_a F_a(n_a) + Σ_{a<b} x0_a·W x0_b;
2. the ``MAX_CONFIGURATIONS`` lowest configurations of E1 are found by branch
   and bound (:class:`_Bound`), a complete search;
3. each gets the free energy F(n) of the Gibbs-Bogoliubov functional at the
   distributions p_a of the defects in the field W x0 of the others,
   F(n) = Σ_a [<E_a> + kT <ln p_a>] + Σ_{a<b} x_a·W x_b, x_a = <x>_{p_a},
   an upper bound of the free energy of n, exact for a single defect. For two
   defects closer than ``PAIR_RANGE`` the difference between the exact sum
   over the states of the two and this functional is added, to the mean
   charges as well (:func:`_pair_corrections`);
4. F = -kT ln Σ_n exp(-F(n) / kT) [1 - exp(-(E1_c - E1(n)) / kT)], E1_c the
   energy of the first configuration left out, so that a configuration enters
   and leaves the list with the weight zero.

The result is an explicit function of u and W.
"""

import math
import warnings
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

MAX_CONFIGURATIONS = 4096      # of the charges of the defects
MAX_NODES = 100_000_000        # of the branch and bound
MAX_DEFECT_STATES = 4096       # of one defect with one charge
GROUP_DISTANCE = 3.2           # Å: active atoms closer than this belong to one defect
PAIR_RANGE = (8.0, 10.0)       # Å: distance of two defects at which their exact sum counts fully and not at all
BLOCK = 1 << 15                # nodes expanded at once
RELAX_STEPS = 100
MIX = 0.03


def move_costs(u: np.ndarray, w: np.ndarray, q: np.ndarray):
    """up, down (m,): the energy of raising and of lowering the charge of an
    atom by one in the state ``q``."""
    m = len(q)
    atom = np.arange(m)
    x = np.concatenate([q == 1, q == -1]).astype(float)
    f = u + w @ x
    own = w[atom, atom], w[atom + m, atom + m]
    hole, electron = f[:m] - own[0] * x[:m], f[m:] - own[1] * x[m:]
    up = np.where(q == 0, hole, np.where(q == -1, -electron, np.inf))
    down = np.where(q == 0, electron, np.where(q == 1, -hole, np.inf))
    return up, down


def lowest_state(u: np.ndarray, w: np.ndarray, total: int, start: Optional[np.ndarray] = None):
    """(charges (m,), up, down) of a state that no transfer of one electron
    lowers. ``u`` (2m,), ``w`` (2m, 2m): the energies of a hole and of an
    electron alone and their interactions. up, down: :func:`move_costs`."""
    q = np.zeros(len(u) // 2, dtype=int) if start is None else start.copy()
    while q.sum() != total:
        up, down = move_costs(u, w, q)
        if q.sum() < total:
            q[np.argmin(up)] += 1
        else:
            q[np.argmin(down)] -= 1
    while True:
        up, down = move_costs(u, w, q)
        d = transfer(up, down, q, w)
        a, b = np.unravel_index(np.argmin(d), d.shape)
        if not d[a, b] < -1e-9:
            return q, up, down
        q[a] += 1
        q[b] -= 1


def transfer(up, down, q, w):
    """(m, m) the energy of moving an electron from atom a to atom b."""
    m = len(q)
    atom = np.arange(m)
    # raising a charge adds a hole or takes an electron away, lowering it the reverse
    ca, sa = np.where(q == 0, atom, atom + m), np.where(q == 0, 1.0, -1.0)
    cb, sb = np.where(q == 0, atom + m, atom), np.where(q == 0, 1.0, -1.0)
    with np.errstate(invalid="ignore"):
        d = up[:, None] + down[None, :] + sa[:, None] * sb[None, :] * w[np.ix_(ca, cb)]
    d[atom, atom] = np.inf
    return d


def double_transfers(u, w, q, d, on, window):
    """``on`` (m,) with the atoms that change their charge in two transfers
    which together cost less than ``window`` though each alone costs more, as
    when the electrons of two near defects change their places together. For
    every atom the cheapest transfer with it is followed by the cheapest one
    without it. ``d``: the single transfers from ``q``."""
    m = len(q)
    atom = np.arange(m)
    s = np.abs(w)
    s[np.tile(atom, 2)[:, None] == np.tile(atom, 2)[None]] = 0.0
    limit = window + 2.0 * s.max()                              # (two moves attract each other by no more, but for rare cases)
    give, take = d.min(1), d.min(0)
    on = on.copy()
    for k in np.nonzero(~on & (np.minimum(give, take) < limit))[0]:
        a, b = (k, int(np.argmin(d[k]))) if give[k] <= take[k] else (int(np.argmin(d[:, k])), k)
        new = q.copy()
        new[a] += 1
        new[b] -= 1
        e = transfer(*move_costs(u, w, new), new, w)
        e[k] = e[:, k] = np.inf
        i, j = np.unravel_index(np.argmin(e), e.shape)
        if d[a, b] + e[i, j] < window:
            on[[a, b, i, j]] = True
    return on


def carrier_matrix(coupling, sites: torch.Tensor) -> torch.Tensor:
    """(2m, 2m) interactions of the holes and electrons on ``sites``; a hole
    and an electron of one atom keep a finite entry, which no state uses."""
    pp, mm, pm = coupling.sites(sites)
    return torch.cat([torch.cat([pp, pm], 1), torch.cat([pm.T, mm], 1)])


@torch.no_grad()
def active_sites(i: torch.Tensor, b: torch.Tensor, coupling, total: int, window: float, max_sites: int):
    """(sites, charges of the lowest state found, cut): the atoms that are
    charged in that state or change their charge in a transfer of one electron,
    or in two such transfers together (:func:`double_transfers`), that cost
    less than ``window``. The transfers are searched among the
    ``max_sites`` atoms of the lowest levels in the potential of the charges;
    ``cut``: others may count."""
    n = i.shape[0]
    everything = torch.arange(n, device=i.device)
    iu, bu = i.double(), b.double()
    hole, electron = iu, bu
    charged = everything[:0]
    q_all = np.zeros(n, dtype=int)
    best, cut = math.inf, False
    while True:
        if n <= max_sites:
            sites = everything
        else:
            half = max_sites // 2
            sites = torch.unique(torch.cat([hole.topk(half, largest=False).indices,
                                            electron.topk(half, largest=False).indices, charged]))
        w = carrier_matrix(coupling, sites).double().cpu().numpy()
        w = 0.5 * (w + w.T)                                    # (to the last bit, or a series of transfers may not end)
        u = torch.cat([iu[sites], bu[sites]]).cpu().numpy() + 0.5 * np.diag(w)
        at = sites.cpu().numpy()
        start = q_all[at] if best < math.inf else None
        q, up, down = lowest_state(u, w, total, start)
        x = np.concatenate([q == 1, q == -1]).astype(float)
        e = x @ (u - 0.5 * np.diag(w)) + 0.5 * x @ w @ x
        d = transfer(up, down, q, w)
        q_all[:] = 0
        q_all[at] = q
        if n <= max_sites or not e < best - 1e-9 * max(1.0, abs(e)):
            break
        best = e
        charged = torch.from_numpy(np.nonzero(q_all)[0]).to(i.device)
        s = torch.from_numpy(q_all).to(i.device)[charged]
        hh, he, eh, ee = (t.double() for t in coupling.columns(charged))
        plus = s > 0
        on_hole, on_electron = torch.where(plus, hh, he), torch.where(plus, eh, ee)
        rows = torch.arange(charged.shape[0], device=i.device)
        on_hole[charged, rows] = 0.0
        on_electron[charged, rows] = 0.0
        hole, electron = iu + on_hole.sum(1), bu + on_electron.sum(1)
        out = torch.ones(n, dtype=torch.bool, device=i.device)
        out[sites] = False
        cut = bool((hole[out] + float(down.min()) < window).any() or (electron[out] + float(up.min()) < window).any())
    near = d < window
    on = double_transfers(u, w, q, d, near.any(1) | near.any(0) | (q != 0), window)
    return sites[torch.from_numpy(np.nonzero(on)[0]).to(i.device)], q[on], cut


def group_sites(x: np.ndarray, cell: np.ndarray, distance: float = GROUP_DISTANCE) -> List[np.ndarray]:
    """The atoms at ``x`` in groups connected by distances below ``distance``."""
    m = len(x)
    frac = (x[:, None] - x[None]) @ np.linalg.inv(cell)
    r = np.linalg.norm((frac - np.round(frac)) @ cell, axis=-1)
    left, out = set(range(m)), []
    while left:
        todo = [min(left)]
        left.discard(todo[0])
        for a in todo:
            new = [b for b in np.nonzero(r[a] < distance)[0].tolist() if b in left]
            left.difference_update(new)
            todo += new
        out.append(np.array(sorted(todo)))
    return out


def defect_states(u: torch.Tensor, w: torch.Tensor, window: float, cuts: List[str],
                  only: Optional[int] = None) -> Dict[int, torch.Tensor]:
    """{charge: (states, 2k)}, the states of a defect of k atoms: all of them,
    or for many atoms the lowest found within ``window``, with charges from -4
    to 4. ``only``: those of this charge."""
    k = u.shape[0] // 2
    if k <= 7:
        s = np.stack(np.meshgrid(*[[0, 1, -1]] * k, indexing="ij"), -1).reshape(-1, k)
        x = np.concatenate([s == 1, s == -1], 1).astype(float)
        charge = s.sum(1)
        return {int(c): torch.as_tensor(x[charge == c], dtype=u.dtype, device=u.device)
                for c in (np.unique(charge) if only is None else [only])}
    from .charge import _Search, _search_states
    i, b = u[:k] - 0.5 * w.diagonal()[:k], u[k:] - 0.5 * w.diagonal()[k:]
    out = {}
    for c in range(-4, 5) if only is None else [only]:
        search = _Search(i.double(), b.double(), w[:k, :k].double(), w[k:, k:].double(), w[:k, k:].double(), window)
        found, lowest = _search_states(search, c)
        rows = []
        for idx, e in found:
            idx = idx[e < lowest + window]
            x = torch.zeros(idx.shape[0], 2 * k, dtype=u.dtype, device=u.device)
            rows.append(x.scatter_(1, idx, 1.0))
        out[c] = torch.cat(rows)
        if search.cut or out[c].shape[0] > MAX_DEFECT_STATES:
            cuts.append(f"charge: the states of one defect of {k} atoms and charge {c} are not complete")
    return out


# ---------------------------------------------------------------------------
# The lowest configurations

class _Bound:
    """The configurations of the first-order model with the lowest energies.

    ``charges``: for every defect a the array of its charges, ``g`` their
    energies, ``v`` (L, L) the interactions of the L pairs (defect, charge),
    zero within a defect. A configuration is a vector z with one 1 for every
    defect. A matrix B within the defects changes the energy by z·diag(B)/2
    only. With B = s (q q' + ``MIX``), q the charges, and the smallest s that
    makes A = v + B positive semidefinite, for any y

        E1 = Σ_a u_a - y·Ay / 2 + |R (z - y)|² / 2,   u = g - diag(B) / 2 + A y,

    with A = R'R, R triangular. The defects are fixed one after the other: the
    rows of R that belong to fixed defects are known, the others add at least
    0, and the smallest Σ u of the free defects with the charge that is left
    is tabulated. That bound is rigorous, so the list is complete."""

    def __init__(self, charges: List[np.ndarray], g: List[np.ndarray], v: np.ndarray, total: int):
        self.total = total
        size = [len(c) for c in charges]
        begin = np.cumsum([0] + size)
        inside = np.zeros_like(v)
        for q, k in zip(charges, begin):
            at = slice(k, k + len(q))
            inside[at, at] = np.outer(q, q) + MIX * np.diag(np.abs(v[at]).max(1) > 1e-9)
        root = np.linalg.inv(np.linalg.cholesky(inside + 1e-6 * np.eye(len(v))))
        inside *= max(0.0, -np.linalg.eigvalsh(root @ v @ root.T)[0])
        a = v + inside + 1e-9 * np.eye(len(v))
        # fixed first: the defect whose rows of R are largest
        left, order, m = list(range(len(size))), [], a + 1e-9 * np.eye(len(v))
        while left:
            at = np.concatenate([np.arange(begin[d], begin[d + 1]) for d in left])
            inverse = np.diag(np.linalg.inv(m[np.ix_(at, at)]))
            o = np.cumsum([0] + [size[d] for d in left])
            k = int(np.argmin([inverse[o[j]:o[j + 1]].min() for j in range(len(left))]))
            order.append(left.pop(k))
        self.order = order[::-1]                                 # the last one is fixed first
        at = np.concatenate([np.arange(begin[d], begin[d + 1]) for d in self.order])
        self.size = [size[d] for d in self.order]
        self.begin = np.cumsum([0] + self.size)
        self.charges = [charges[d] for d in self.order]
        self.g = np.concatenate([g[d] for d in self.order])
        self.a, self.v = a[np.ix_(at, at)], v[np.ix_(at, at)]
        self.shift = np.diag(self.a).copy()
        # (made positive definite by a multiple of 1, whose energy is the same for all configurations)
        low = np.linalg.eigvalsh(self.a)[0]
        lift = max(0.0, 1e-9 - low)
        self.a += lift * np.eye(len(v))
        self.shift += lift
        self.r = np.linalg.cholesky(self.a).T
        self.span = 1 + sum(int(np.abs(c).max()) for c in charges) + abs(total)
        self._relax()

    def _table(self, u):
        """t[k][c + span]: the smallest Σ u of the defects before k with the charge c together."""
        n = 2 * self.span + 1
        t = [np.full(n, np.inf)]
        t[0][self.span] = 0.0
        for k, c in enumerate(self.charges):
            new = np.full(n, np.inf)
            for e, dq in zip(u[self.begin[k]:self.begin[k + 1]], c):
                lo, hi = max(0, dq), n + min(0, dq)
                new[lo:hi] = np.minimum(new[lo:hi], t[-1][lo - dq:hi - dq] + e)
            t.append(new)
        return t

    def _relax(self):
        """The vector y of the highest bound of all configurations, by averaged steps to the minimum of Σ u."""
        y, best = np.zeros(len(self.g)), -np.inf
        for step in range(RELAX_STEPS):
            ay = self.a @ y
            u = self.g - 0.5 * self.shift + ay
            t = self._table(u)
            bound = t[-1][self.total + self.span] - 0.5 * y @ ay
            if bound > best:
                best, self.y, self.u, self.t = bound, y.copy(), u, t
                self.const = -0.5 * y @ ay
            z, c = np.zeros_like(y), self.total
            for k in range(len(self.size) - 1, -1, -1):
                e = [u[self.begin[k] + s] + t[k][c - dq + self.span] for s, dq in enumerate(self.charges[k])]
                s = int(np.argmin(e))
                z[self.begin[k] + s] = 1.0
                c -= int(self.charges[k][s])
            y += (z - y) * 2.0 / (step + 2.0)
        self.start = self._descend(z)

    def _descend(self, z):
        """The energy of a configuration that no transfer of one charge lowers."""
        pick = np.array([int(np.argmax(z[a:b])) for a, b in zip(self.begin[:-1], self.begin[1:])])
        first, defects = self.begin[:-1], np.arange(len(pick))
        charge = np.concatenate(self.charges)
        owner = np.repeat(defects, self.size)
        while True:
            now = first + pick
            f = self.g + self.v[:, now].sum(1)
            d = f - f[now][owner]                                  # each defect to each of its charges, alone
            dq = charge - charge[now][owner]
            pair = d[:, None] + d[None] + self.v - self.v[:, now[owner]] - self.v[now[owner]] + self.v[np.ix_(now[owner],
                                                                                                             now[owner])]
            pair[(dq[:, None] + dq[None] != 0) | (owner[:, None] == owner[None])] = np.inf
            a, b = np.unravel_index(np.argmin(pair), pair.shape)
            if not pair[a, b] < -1e-9:
                return self.g[now].sum() + 0.5 * self.v[np.ix_(now, now)].sum()
            pick[owner[a]], pick[owner[b]] = a - first[owner[a]], b - first[owner[b]]

    def lowest(self, keep: int, window: float) -> Tuple[np.ndarray, np.ndarray, int]:
        """(index of the charge of every defect, energies, nodes) of the
        ``keep`` lowest configurations, at most ``window`` above the lowest."""
        cut = self.start + window + 1e-9
        d = len(self.size)
        # (free defects, picks of the fixed ones, R's rows from the fixed ones, energy, charge left)
        stack = [(d, np.zeros((1, 0), dtype=np.int8), np.zeros((1, len(self.g))), np.full(1, self.const),
                  np.full(1, self.total))]
        picks, energies, found, nodes = [], [], 0, 0
        ry = self.r @ self.y
        while stack:
            k, p, f, e, c = stack.pop()
            ok = e + self.t[k][c + self.span] <= cut               # (the cut may have fallen since)
            p, f, e, c = p[ok], f[ok], e[ok], c[ok]
            if k == 0:
                picks.append(p)
                energies.append(e)
                found += len(e)
                if found > 2 * keep:
                    p, e = np.concatenate(picks), np.concatenate(energies)
                    o = np.argsort(e)[:keep]
                    picks, energies, found = [p[o]], [e[o]], keep
                    cut = min(cut, e[o[-1]])
                continue
            a, b = self.begin[k - 1], self.begin[k]
            parts = []
            for s, dq in enumerate(self.charges[k - 1]):
                rows = f[:, a:b] + self.r[a:b, a + s] - ry[a:b]
                en = e + self.u[a + s] + 0.5 * (rows * rows).sum(1)
                left = c - dq
                inside = np.abs(left) <= self.span
                low = np.where(inside, self.t[k - 1][np.clip(left + self.span, 0, 2 * self.span)], np.inf)
                ok = np.nonzero(en + low <= cut)[0]
                parts.append((np.column_stack([np.full(len(ok), s, dtype=np.int8), p[ok]]),
                              f[ok, :a] + self.r[:a, a + s], en[ok], left[ok], (en + low)[ok]))
                nodes += len(e)
            p, f, e, c, bound = (np.concatenate([x[j] for x in parts]) for j in range(5))
            o = np.argsort(-bound)                                 # the lowest block is expanded first
            for j in range(0, len(o), BLOCK):
                q = o[j:j + BLOCK]
                stack.append((k - 1, p[q], f[q], e[q], c[q]))
            if nodes > MAX_NODES:
                raise RuntimeError(f"charge: the charge configurations of {d} defects need more than MAX_NODES = "
                                   f"{MAX_NODES} (mirap/charge_defects.py) steps of the search")
        p, e = np.concatenate(picks), np.concatenate(energies)
        o = np.argsort(e)
        o = o[e[o] <= e[o[0]] + window][:keep]
        back = np.empty(d, dtype=int)
        back[self.order] = np.arange(d)
        return p[o][:, back].astype(int), e[o], nodes


# ---------------------------------------------------------------------------
# The free energy

def defect_free_energy(i: torch.Tensor, b: torch.Tensor, coupling, x: torch.Tensor, cell: torch.Tensor, total: int,
                       kt: float, window: float, max_sites: int, steps: int = 1,
                       cuts: Optional[List[str]] = None, info: Optional[Dict] = None, pairs: bool = True):
    """(free energy, sites, mean charges of the sites) of the charge states of
    one frame of total charge ``total``. ``i``, ``b`` (n,) and ``coupling`` as
    for :func:`mirap.charge.integer_states`; ``x``, ``cell``: for the distances;
    ``steps``: how often the field of the other defects is renewed; ``cuts``:
    as there, None: a warning for every limit that left states out; ``pairs``:
    with the exact sums of near pairs of defects."""
    if cuts is None:
        cuts = []
        out = defect_free_energy(i, b, coupling, x, cell, total, kt, window, max_sites, steps, cuts, info,
                                 pairs)
        for text in cuts:
            warnings.warn(text)
        return out
    with torch.no_grad():
        sites, charge, cut = active_sites(i, b, coupling, total, window, max_sites)
        if cut:
            cuts.append(f"charge: MAX_SITES = {max_sites} (mirap/charge.py): others of the {i.shape[0]} atoms may hold charges")
    if sites.numel() == 0:
        return i.new_zeros(()), sites, i.new_zeros(0)
    m = sites.shape[0]
    w = carrier_matrix(coupling, sites)
    u = torch.cat([i[sites], b[sites]]) + 0.5 * w.diagonal()
    groups = group_sites(x[sites].detach().double().cpu().numpy(), cell.detach().double().cpu().numpy())
    inter = w.clone()
    # every defect with every charge: states, energies, free energy and occupations of the isolated defect
    columns, states, own, free, mean, charges = [], [], [], [], [], []
    for at in groups:
        at = torch.from_numpy(at).to(i.device)
        c = torch.cat([at, at + m])
        inside = w[c][:, c]
        inter = inter.index_put((c.unsqueeze(1), c.unsqueeze(0)), torch.zeros_like(inside))
        half = 0.5 * (inside - torch.diag(inside.diagonal()))
        table = defect_states(u[c].detach(), inside.detach(), window, cuts, total if len(groups) == 1 else None)
        columns.append(c)
        q = sorted(table)
        s = [table[k] for k in q]
        e = [t @ u[c] + ((t @ half) * t).sum(1) for t in s]
        f = [-kt * torch.logsumexp(-t / kt, 0) for t in e]
        states.append(s)
        own.append(e)
        free.append(torch.stack(f))
        mean.append(torch.stack([torch.softmax(-t / kt, 0) @ z for t, z in zip(e, s)]))
        charges.append(np.array(q))
    # x0 of every pair (defect, charge) on all carriers
    x0 = torch.cat([u.new_zeros(z.shape[0], 2 * m).index_copy(1, c, z) for z, c in zip(mean, columns)])
    g = torch.cat(free)
    v = x0 @ inter @ x0.T
    first = np.cumsum([0] + [len(q) for q in charges])
    with torch.no_grad():
        gn, vn = g.double().cpu().numpy(), v.double().cpu().numpy()
        vn = 0.5 * (vn + vn.T)
        useful = _useful_charges(groups, charge, charges, first, gn, vn, total, window)
        index = [np.arange(first[a], first[a + 1])[useful[a]] for a in range(len(groups))]
        at = np.concatenate(index)
        bound = _Bound([q[k] for q, k in zip(charges, useful)], [gn[k] for k in index], vn[np.ix_(at, at)], total)
        pick, _, nodes = bound.lowest(MAX_CONFIGURATIONS + 1, window)
        pick = np.stack([k[p] for k, p in zip(index, pick.T)], 1)          # rows of g and v
    if info is not None:
        info.update(sites=m, defects=len(groups), configurations=len(pick), nodes=nodes)
    more = len(pick) > MAX_CONFIGURATIONS
    pt = torch.from_numpy(pick).to(i.device)
    # E1 of the configurations and of the first one left out
    occ = x0[pt].sum(1)                                                     # (configurations, 2m)
    e1 = g[pt].sum(1) + 0.5 * ((occ @ inter) * occ).sum(1)
    limit = e1[-1] if more else e1[0] + window
    if more:
        pt, occ, e1 = pt[:-1], occ[:-1], e1[:-1]
    for _ in range(steps):
        field = occ @ inter
        f = torch.zeros_like(e1)
        new = torch.zeros_like(occ)
        for a, c in enumerate(columns):
            phi = field[:, c]
            fa, xa = torch.zeros_like(e1), torch.zeros_like(phi)
            for k in torch.unique(pt[:, a]).tolist():
                rows = (pt[:, a] == k).nonzero().squeeze(1)
                z = states[a][k - first[a]]
                e = own[a][k - first[a]] + phi[rows] @ z.T
                fa = fa.index_add(0, rows, -kt * torch.logsumexp(-e / kt, 1))
                xa = xa.index_add(0, rows, torch.softmax(-e / kt, 1) @ z)
            f = f + fa - (phi * xa).sum(1)
            new = new.index_copy(1, c, xa)
        occ = new
        fn = f + 0.5 * ((occ @ inter) * occ).sum(1)
    moved = []
    if steps == 0:
        fn = e1
    elif pairs and len(groups) > 1:
        delta, moved = _pair_corrections(x[sites], cell, groups, columns, states, own, mean, first, inter, pt, kt)
        for a, c, d in delta:
            fn = fn + d[pt[:, a] - int(first[a]), pt[:, c] - int(first[c])]
    weight = torch.log(-torch.expm1(-(limit - e1).clamp(min=1e-9) / kt))
    logs = -fn / kt + weight
    out = -kt * torch.logsumexp(logs, 0)
    p = torch.softmax(logs, 0)
    if more:
        # configurations beyond the list, as many as in it at the energy of its end, would count for 1 % of the sum
        end = -fn.detach()[-1] / kt + math.log(MAX_CONFIGURATIONS)
        if float(end - torch.logsumexp(logs.detach(), 0)) > math.log(0.01):
            cuts.append(f"charge: MAX_CONFIGURATIONS = {MAX_CONFIGURATIONS} (mirap/charge_defects.py) charge "
                        f"configurations of {len(groups)} defects do not hold all that count")
    q = (p @ occ).detach()
    for a, c, ka, kb, xa, xb in moved:
        share = p.detach()[(pt[:, a] == int(first[a]) + ka) & (pt[:, c] == int(first[c]) + kb)].sum()
        q = q.index_add(0, columns[a], share * xa).index_add(0, columns[c], share * xb)
    return out, sites, q[:m] - q[m:]


def _field_step(e, s, phi, kt):
    """(free energy of a defect in the field ``phi`` less phi·<x>, <x>)."""
    p = -(e + s @ phi) / kt
    x = torch.softmax(p, 0) @ s
    return -kt * torch.logsumexp(p, 0) - phi @ x, x


def _pair_corrections(x, cell, groups, columns, states, own, mean, first, inter, pt, kt):
    """([(a, b, (charges of a, charges of b))], [(a, b, charge of a, charge of
    b, occupations of a, of b)]): for the pairs of defects within
    ``PAIR_RANGE``, S(R) times the free energy and the occupations of the two
    alone, exact less those of the field step. R: the distance of the centres
    of the occupations of the isolated defects. Defects of one state each have
    none."""
    lo, hi = PAIR_RANGE
    inv = torch.linalg.inv(cell)
    centre = []
    for at, c, q in zip(groups, columns, mean):
        r = x[torch.from_numpy(at).to(x.device)]
        r = r - torch.round((r - r[0]).detach() @ inv.detach()) @ cell
        weight = q[:, :len(at)] + q[:, len(at):]
        total = weight.sum(1, keepdim=True)
        centre.append((weight @ r / total.clamp(min=1e-12), total.detach()[:, 0] > 1e-6))
    out, moved = [], []
    for a in range(len(groups)):
        for b in range(a + 1, len(groups)):
            if max(len(z) for z in states[a]) == 1 or max(len(z) for z in states[b]) == 1:
                continue
            used = torch.unique(pt[:, [a, b]] - torch.tensor([first[a], first[b]], device=pt.device), dim=0).tolist()
            w = inter[columns[a]][:, columns[b]]
            rows = []
            for ka, kb in used:
                if not (centre[a][1][ka] and centre[b][1][kb]):
                    continue
                d = centre[a][0][ka] - centre[b][0][kb]
                d = d - torch.round(d.detach() @ inv.detach()) @ cell
                r = torch.linalg.vector_norm(d)
                sa, sb, ea, eb = states[a][ka], states[b][kb], own[a][ka], own[b][kb]
                if float(r.detach()) >= hi or len(sa) * len(sb) == 1:
                    continue
                both = -(ea.unsqueeze(1) + eb + sa @ w @ sb.T) / kt
                exact = -kt * torch.logsumexp(both.flatten(), 0)
                fa, xa = _field_step(ea, sa, w @ mean[b][kb], kt)
                fb, xb = _field_step(eb, sb, mean[a][ka] @ w, kt)
                t = ((r - lo) / (hi - lo)).clamp(0.0, 1.0)
                switch = 1.0 - t * t * t * (10.0 - 15.0 * t + 6.0 * t * t)
                rows.append((ka, kb, switch * (exact - fa - fb - xa @ w @ xb)))
                with torch.no_grad():
                    pab = torch.softmax(both.flatten(), 0).view(both.shape)
                    moved.append((a, b, ka, kb, switch * (pab.sum(1) @ sa - xa), switch * (pab.sum(0) @ sb - xb)))
            if rows:
                m, n = len(states[a]), len(states[b])
                at = torch.tensor([ka * n + kb for ka, kb, _ in rows], device=x.device)
                out.append((a, b, x.new_zeros(m * n).index_add(0, at, torch.stack([v for _, _, v in rows])).view(m, n)))
    return out, moved


def _useful_charges(groups, charge, charges, first, g, v, total, window) -> List[np.ndarray]:
    """For every defect the charges (indices) that a configuration within
    ``window`` of the lowest can have: from the configuration of the lowest
    state, a defect that changes its charge by k must exchange k electrons
    with others, each at no less than the cheapest exchange found."""
    now = np.array([first[a] + int(np.nonzero(q == charge[at].sum())[0][0])
                    for a, (at, q) in enumerate(zip(groups, charges))])
    f = g + v[:, now].sum(1)
    d = [f[first[a]:first[a + 1]] - f[now[a]] for a in range(len(groups))]
    dq = [q - q[now[a] - first[a]] for a, q in enumerate(charges)]
    # the lowest cost per electron given and taken by any defect; two charges attract each other by less than `pull`
    pull = float(np.abs(v).max()) + 1e-9
    give = min([float((e[k > 0] / k[k > 0]).min()) for e, k in zip(d, dq) if (k > 0).any()], default=np.inf)
    take = min([float((e[k < 0] / -k[k < 0]).min()) for e, k in zip(d, dq) if (k < 0).any()], default=np.inf)
    out = []
    for e, k in zip(d, dq):
        with np.errstate(invalid="ignore"):
            cost = e + np.where(k > 0, k * (take - pull), np.where(k < 0, -k * (give - pull), 0.0))
        out.append(np.nonzero((cost < 2.0 * window + pull) | (k == 0))[0])
    return out
