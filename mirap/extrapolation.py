# Copyright 2025 Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

r"""
Extrapolation grade of atomic environments (MaxVol active set), to find the
structures of an MD trajectory that are new to the training set::

    from mirap.extrapolation import build_active_set, select_structures
    build_active_set("mirap_final.pt", "train.xyz", "active_set.pt")      # once per model
    res = select_structures("mirap_final.pt", "active_set.pt", "md.xyz",
                            output_xyz="to_dft.xyz", max_frames=200)

    mirap extrapolation build  MODEL.pt TRAIN [--out active_set.pt]
    mirap extrapolation grade  MODEL.pt SET DATA [--out grades.npz] [--per-atom]
    mirap extrapolation select MODEL.pt SET DATA --out to_dft.xyz [--max-frames N]

An atom of element ``t`` is represented by the gradient of its energy with
respect to the parameters of that element alone,

    b = dE_i / d(w_out(t), lin_w(t)) = [h, x]        (K = H + F numbers per atom),

the last hidden layer and the input of the fitting net (mirap/descriptor.py):
the part of the model that is linear in its parameters, as for moment tensor
potentials and the atomic cluster expansion. The hidden layers are shared by
the elements and left out. For every element the training set gives a matrix
of such rows, and its active set is the set of rows spanning the largest
volume (MaxVol). A new environment is written in the basis of the active
rows, ``b = c A``, and its grade is ``gamma = max_j |c_j|``: <= 1 inside the
region the training set spans, > 1 outside (replacing active row j by b would
multiply the volume by |c_j|).

The rows are numerically far from full rank, so ``gamma`` is defined in the
leading subspace of each element: the eigenvectors of ``B^T B`` whose singular
value is above ``rcond`` times the largest, the rows whitened in it. What this
drops is ``gamma_res``: the norm of the part of b outside the subspace over the
largest such norm in the training set. A frame's grade is the largest
max(gamma, gamma_res) of its atoms.

Theory: Podryabinkin & Shapeev, Comput. Mater. Sci.
140, 171 (2017); Lysogorskiy et al., Phys. Rev. Materials 7, 043801 (2023);
MaxVol: Goreinov et al., in Matrix Methods: Theory, Algorithms and Applications
(2010).
"""

import argparse
import hashlib
import json
import os
import time
from typing import Dict, List, Optional

import numpy as np
import torch

from .descriptor import features

_FORMAT = "mirap-active-set"
_F64 = torch.float64
_CACHE_BYTES = 8 * 1024 ** 3    # rows kept in host memory between the passes of a build
_NEAR = 0.65                    # rows above this x tol take part in the swaps of a pass


def _load(model_file: str, device: str, dtype: str):
    from .train import load_model, resolve_device
    dev = resolve_device(device)
    if dev.type == "mps":
        raise ValueError("the active set is computed in float64, which MPS does not support; use device='cpu'")
    return load_model(model_file, device=dev, dtype={"float32": torch.float32, "float64": _F64}[dtype])


def _fingerprint(model) -> str:
    """SHA-1 of the model's weights, the same in float32 and float64."""
    h = hashlib.sha1()
    for k, t in sorted(model.state_dict().items()):
        if t.is_floating_point():
            h.update(t.detach().to("cpu", torch.float32).numpy().tobytes())
    return h.hexdigest()


class _Rows:
    """Atom types, rows b (float64) and (frame, atom) origin of the frames
    ``lists`` of ``store``, batch by batch. With ``cache`` the batches stay in
    host memory for the next pass while they fit in ``_CACHE_BYTES``."""

    def __init__(self, model, store, lists: List, cache: bool = False):
        self.model, self.store, self.lists = model, store, lists
        self.device = model.q_mean.device
        self.kept, self.used = [] if cache else None, 0

    def _compute(self):
        from .train import iterate_lists
        m = self.model
        for frames, b in zip(self.lists, iterate_lists(self.store, self.lists)):
            x, h = features(m, b)
            rows = torch.cat([h, x], dim=1) if m.cfg.readout_linear else h
            sidx = b["struct_idx"]
            nat = b["natoms"].long()
            first = torch.cumsum(nat, 0) - nat
            frame = torch.as_tensor(frames, dtype=torch.long, device=sidx.device)[sidx]
            yield b["atom_types"], rows, torch.stack([frame, torch.arange(sidx.shape[0], device=sidx.device)
                                                      - first[sidx]], 1)

    def __iter__(self):
        if self.kept is not None and len(self.kept) == len(self.lists):
            for t, r, s in self.kept:
                yield t.to(self.device), r.to(self.device, _F64), s.to(self.device)
            return
        kept = [] if self.kept is not None else None
        for t, r, s in self._compute():
            if kept is not None:
                self.used += r.numel() * r.element_size()
                if self.used > _CACHE_BYTES:
                    kept = None
                else:
                    kept.append((t.cpu(), r.cpu(), s.cpu()))
            yield t, r.to(_F64), s
        if kept is not None:
            self.kept = kept
        elif self.kept is not None:
            self.kept, self.used = [], 0


class _Element:
    """Subspace, whitening and MaxVol active rows of one element (float64).

    ``V`` (K, r) orthonormal basis of the leading subspace, ``scale`` (r,)
    per-direction whitening (1 / rms of the training rows), ``X`` (r, r) the
    whitened active rows, ``Ainv`` = X^-1, ``src`` (r, 2) their (frame, atom)
    origin, ``res_max`` the largest out-of-subspace norm of a training row."""

    KEYS = ("V", "scale", "X", "src", "res_max", "n_rows", "swaps")

    def __init__(self, name: str):
        self.name = name
        self.V = self.scale = self.X = self.Ainv = self.src = None
        self.res_max, self.n_rows, self.swaps, self._since_inv = 0.0, 0, 0, 0

    @property
    def r(self) -> int:
        return 0 if self.V is None else self.V.shape[1]

    def project(self, b):
        """Whitened coordinates (n, r) and out-of-subspace norm (n,) of rows ``b``;
        the norm is 0 when the subspace is the whole space (|b|^2 - |y|^2 would
        leave only round-off)."""
        y = b @ self.V
        if self.V.shape[1] == self.V.shape[0]:
            return y * self.scale, b.new_zeros(b.shape[0])
        r2 =torch.linalg.vector_norm(b, dim=1) ** 2 - torch.linalg.vector_norm(y, dim=1) ** 2
        return y * self.scale, torch.sqrt(torch.clamp(r2, min=0.0))

    def coefficients(self, x):
        return x @ self.Ainv

    def reinvert(self):
        self.Ainv = torch.linalg.inv(self.X)
        self._since_inv = 0

    def init_from_rows(self, x, src):
        """First active rows: LU with partial pivoting picks r well-spread rows
        of ``x`` (n >= r). Directions these rows cannot span leave the
        subspace. Returns the kept column mask."""
        keep = torch.ones(x.shape[1], dtype=torch.bool, device=x.device)
        while True:
            LU, piv, _ = torch.linalg.lu_factor_ex(x[:, keep].cpu())     # (zero pivots are dropped below)
            diag = torch.diagonal(LU).abs()
            bad = (diag <= 1e-9 * diag.max()).to(x.device)
            if bool(bad.all()):
                raise ValueError(f"element {self.name}: the descriptor rows of the training data span no direction")
            if not bool(bad.any()):
                break
            keep[torch.nonzero(keep).squeeze(1)[bad]] = False
        self.V, self.scale = self.V[:, keep].contiguous(), self.scale[keep]
        perm = np.arange(x.shape[0])
        for k, p in enumerate(piv.numpy() - 1):
            perm[k], perm[p] = perm[p], perm[k]
        sel = torch.from_numpy(perm[:self.r]).to(x.device)
        self.X, self.src = x[sel][:, keep].contiguous(), src[sel].clone()
        self.reinvert()
        return keep

    def maxvol(self, x, src, tol: float, C=None, reinvert_every: int = 256) -> int:
        """Greedy MaxVol swaps of rows ``x`` (n, r) into the active set until no
        coefficient exceeds ``tol``; the row leaving the active set takes the
        slot of the row that entered, so it can come back. ``x``, ``src`` and
        ``C`` (precomputed coefficients) are updated in place. Returns the
        number of swaps."""
        C = self.coefficients(x) if C is None else C
        r = C.shape[1]
        swaps = 0
        while True:
            i, j = divmod(int(torch.argmax(C.abs())), r)
            piv = float(C[i, j])
            if abs(piv) <= tol:
                break
            v = C[i].clone()
            v[j] -= 1.0
            C.addr_(C[:, j].clone(), v, alpha=-1.0 / piv)
            self.Ainv.addr_(self.Ainv[:, j].clone(), v, alpha=-1.0 / piv)
            C[i] = v * (-1.0 / piv)
            C[i, j] += 1.0
            xi, si = x[i].clone(), src[i].clone()
            x[i], src[i] = self.X[j], self.src[j]
            self.X[j], self.src[j] = xi, si
            swaps += 1
            self._since_inv += 1
            if self._since_inv >= reinvert_every:
                self.reinvert()
                C.copy_(self.coefficients(x))
        if swaps:
            self.reinvert()
            C.copy_(self.coefficients(x))
        self.swaps += swaps
        return swaps

    def maxvol_screened(self, x, src, tol: float, max_rounds: int = 50) -> int:
        """MaxVol over the rows whose grade exceeds ``tol`` (a swap then costs
        those rows x r), grades recomputed until no row of ``x`` exceeds it."""
        total = 0
        for _ in range(max_rounds):
            C = self.coefficients(x)
            hot = torch.nonzero(C.abs().amax(1) > tol).squeeze(1)
            if hot.numel() == 0:
                break
            xh, sh = x[hot], src[hot]
            total += self.maxvol(xh, sh, tol, C=C[hot])
            x[hot], src[hot] = xh, sh
        return total

    def state(self) -> Dict:
        return {k: v.cpu() if torch.is_tensor(v) else v for k, v in ((k, getattr(self, k)) for k in self.KEYS)}

    def set_state(self, s: Dict, device):
        for k in self.KEYS:
            setattr(self, k, s[k].to(device) if torch.is_tensor(s[k]) else s[k])
        self.reinvert()


class ActiveSet:
    """MaxVol active sets of every element of a model: :func:`build_active_set`
    makes one, :meth:`load` reloads it; it belongs to that model."""

    def __init__(self, model, rcond: float = 1e-4, tol: float = 1.01):
        self.model, self.rcond, self.tol = model, float(rcond), float(tol)
        self.device = model.q_mean.device
        self.fingerprint = _fingerprint(model)
        self.elements = [_Element(n) for n in model.cfg.type_names]
        self.meta = {}

    def save(self, path: str):
        torch.save({"format": _FORMAT, "fingerprint": self.fingerprint, "rcond": self.rcond, "tol": self.tol,
                    "meta": self.meta, "elements": {e.name: e.state() for e in self.elements if e.r}}, path)

    @classmethod
    def load(cls, path: str, model) -> "ActiveSet":
        d = torch.load(path, map_location="cpu", weights_only=False)
        if d.get("format") != _FORMAT:
            raise ValueError(f"{path} is not a MIRAP active set")
        self = cls(model, d["rcond"], d["tol"])
        if d["fingerprint"] != self.fingerprint:
            raise ValueError(f"{path} was built with a different model")
        self.meta = d["meta"]
        for e in self.elements:
            if e.name in d["elements"]:
                e.set_state(d["elements"][e.name], self.device)
        return self

    @torch.no_grad()
    def gamma(self, types, b):
        """Per-atom ``(gamma, gamma_res)`` of rows ``b`` with ``types``; atoms of
        an element without an active set get inf."""
        g = torch.full((types.shape[0],), float("inf"), dtype=_F64, device=types.device)
        gr = g.clone()
        for t in torch.unique(types).tolist():
            e = self.elements[t]
            if e.r:
                idx = torch.nonzero(types == t).squeeze(1)
                x, res = e.project(b[idx])
                g[idx], gr[idx] = e.coefficients(x).abs().amax(1), res / e.res_max
        return g, gr


# ---------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------

def _seed(e: _Element, G, n_rows: int, b_s, src_s, rcond: float, init_rows: int, tol: float):
    """Subspace of ``e`` from its Gram matrix ``G``, first active rows from the
    row sample: LU pivoting, then MaxVol over the whole sample."""
    lam, vec = torch.linalg.eigh(G)
    lam, vec = lam.flip(0).clamp(min=0.0), vec.flip(1)
    r = min(int((torch.sqrt(lam / lam[0]) > rcond).sum()), b_s.shape[0])
    e.n_rows = n_rows
    e.V = vec[:, :r].contiguous()
    e.scale = 1.0 / torch.sqrt(lam[:r] / n_rows)
    x, res = e.project(b_s)
    # the floor: residuals of round-off size must not grade as extrapolation (with r = K they are 0)
    e.res_max = max(float(res.max()), 1e-6 * float(torch.sqrt(lam[0] / n_rows)))
    n_init = min(x.shape[0], max(init_rows * r, r))
    keep = e.init_from_rows(x[:n_init], src_s[:n_init])
    e.maxvol_screened(x[:, keep].contiguous(), src_s.clone(), tol)


def _pass(aset: ActiveSet, rows: _Rows, collect_cap: Optional[int] = None):
    """One pass over the rows. Without ``collect_cap``: MaxVol swaps of the rows
    near or above ``tol``. With it: no swap, collect per element those rows, at
    most ``collect_cap`` with the largest grades. Returns (rows, number of rows
    above ``tol``, largest grade of every element); tracks ``res_max``."""
    tol = aset.tol
    hot = {}
    n_above, g_max = 0, {}
    with torch.no_grad():
        for types, b, src in rows:
            for t in torch.unique(types).tolist():
                e = aset.elements[t]
                idx = torch.nonzero(types == t).squeeze(1)
                x, res = e.project(b[idx])
                e.res_max = max(e.res_max, float(res.max()))
                g = e.coefficients(x).abs().amax(1)
                n_above += int((g > tol).sum())
                g_max[t] = max(g_max.get(t, 0.0), float(g.max()))
                cand = torch.nonzero(g > _NEAR * tol).squeeze(1)
                if cand.numel() == 0:
                    continue
                if collect_cap is None:
                    e.maxvol_screened(x[cand], src[idx][cand], tol)
                    continue
                new = (g[cand], x[cand], src[idx][cand])
                if t in hot:
                    new = tuple(torch.cat([u, w]) for u, w in zip(hot[t], new))
                if new[0].shape[0] > collect_cap:
                    top = torch.topk(new[0], collect_cap).indices
                    new = tuple(u[top] for u in new)
                hot[t] = new
    return hot, n_above, g_max


def build_active_set(model_file: str, data: str, output_file: Optional[str] = "active_set.pt", rcond: float = 1e-4,
                     tol: float = 1.01, init_rows: int = 4, max_passes: int = 10, batch_atoms: int = 20000,
                     device: str = "auto", dtype: str = "float32", energy_key: str = "energy", seed: int = 0,
                     output_report: Optional[str] = None, log=print) -> ActiveSet:
    """Build the active set of ``model_file`` from its training set ``data`` (an
    XYZ file or an array directory): the Gram matrices and a random row sample
    of every element, the subspaces and first active rows, MaxVol swaps over all
    frames, then check passes until every training atom has ``gamma <= tol``
    (the log and ``meta`` report it). Saves it to ``output_file``, its ``meta`` as
    JSON to ``output_report``, and returns it."""
    from .predict import open_frames
    t_total = time.time()
    model = _load(model_file, device, dtype)
    aset = ActiveSet(model, rcond, tol)
    dev = aset.device
    store, lists = open_frames(data, model.cfg, dev, model.q_mean.dtype, batch_atoms, energy_key)
    rows = _Rows(model, store, lists, cache=True)
    n_frames = sum(len(k) for k in lists)

    G, count, sample = {}, {}, {}
    gen = torch.Generator(device=dev).manual_seed(seed)
    K, cap = None, None
    with torch.no_grad():
        for types, b, src in rows:
            if K is None:
                K, cap = b.shape[1], max(4096, 2 * b.shape[1])
            for t in torch.unique(types).tolist():
                idx = torch.nonzero(types == t).squeeze(1)
                bt = b[idx]
                G[t] = G.get(t, 0.0) + bt.T @ bt
                count[t] = count.get(t, 0) + idx.shape[0]
                new = (torch.rand(idx.shape[0], generator=gen, device=dev), bt, src[idx])
                if t in sample:
                    new = tuple(torch.cat([u, w]) for u, w in zip(sample[t], new))
                if new[0].shape[0] > cap:
                    top = torch.topk(new[0], cap).indices
                    new = tuple(u[top] for u in new)
                sample[t] = new
        H = model.w_hidden[-1].shape[-1]
        log(f"  active set: {n_frames} frames, {sum(count.values())} atoms, {len(count)} elements, "
            f"K = {H} + {K - H} = {K}, rcond {rcond:g}, tol {tol:g}, {dtype}")
        for t in sorted(count):
            e = aset.elements[t]
            _seed(e, G.pop(t), count[t], sample[t][1], sample[t][2], rcond, init_rows, tol)
            log(f"    {e.name:3s} rows {count[t]:9d}  rank {e.r:5d} / {K}")
    t0 = time.time()
    _pass(aset, rows)
    log(f"  MaxVol over all frames: {time.time() - t0:.1f} s")

    converged, g_train, peak = False, float("nan"), {}
    cap_hot = max(4096, 4 * max(e.r for e in aset.elements))
    for p in range(max_passes):
        hot, n_above, peak = _pass(aset, rows, collect_cap=cap_hot)
        g_train = max(peak.values())
        if n_above == 0:
            log(f"  check {p + 1}: every training atom has gamma <= {tol:g} (largest {g_train:.4f})")
            converged = True
            break
        swaps = sum(aset.elements[t].maxvol_screened(h[1], h[2], tol) for t, h in hot.items())
        log(f"  check {p + 1}: {n_above} atoms above {tol:g} (largest {g_train:.4f}) -> {swaps} swaps")
    if not converged:
        _, n_above, peak = _pass(aset, rows, collect_cap=1)
        g_train = max(peak.values())
        converged = n_above == 0
        log(f"  final check: {n_above} training atoms above {tol:g}, largest gamma {g_train:.4f}")
    aset.meta = {"data": os.path.abspath(data), "n_frames": n_frames, "model": os.path.abspath(model_file),
                 "converged": converged, "train_gamma_max": g_train, "tol": aset.tol, "dtype": dtype, "features": K,
                 "elements": {aset.elements[t].name: {"atoms": count[t], "rank": aset.elements[t].r,
                                                      "train_gamma_max": peak[t]} for t in sorted(count)}}
    if output_file is not None:
        aset.save(output_file)
    if output_report is not None:
        with open(output_report, "w", encoding="utf-8") as f:
            json.dump(aset.meta, f, indent=1)
            f.write("\n")
    log(f"  total {time.time() - t_total:.1f} s" + (f" -> {output_file}" if output_file else ""))
    return aset


# ---------------------------------------------------------------------------
# Grades of structures
# ---------------------------------------------------------------------------

def _grades(aset: ActiveSet, rows: _Rows, n_frames: int, per_atom: bool = False) -> Dict[str, np.ndarray]:
    out = {"gamma": np.zeros(n_frames), "gamma_res": np.zeros(n_frames), "grade": np.zeros(n_frames),
           "atom": np.zeros(n_frames, dtype=np.int64), "natoms": np.zeros(n_frames, dtype=np.int64)}
    atoms = []
    for types, b, src in rows:
        g, gr = aset.gamma(types, b)
        g, gr, fr, at = g.cpu().numpy(), gr.cpu().numpy(), src[:, 0].cpu().numpy(), src[:, 1].cpu().numpy()
        c = np.maximum(g, gr)
        starts = np.flatnonzero(np.r_[True, fr[1:] != fr[:-1]])
        for a, z in zip(starts, np.r_[starts[1:], len(fr)]):
            k, f = a + int(np.argmax(c[a:z])), fr[a]
            out["gamma"][f], out["gamma_res"][f], out["grade"][f] = g[a:z].max(), gr[a:z].max(), c[k]
            out["atom"][f], out["natoms"][f] = at[k], z - a
        if per_atom:
            atoms.append((g, gr))
    if per_atom:
        out["gamma_atoms"], out["gamma_res_atoms"] = (np.concatenate(v) for v in zip(*atoms))
    return out


def _open(model_file: str, active_set: str, data: str, batch_atoms: int, device: str, dtype: str, energy_key: str):
    from .predict import open_frames
    model = _load(model_file, device, dtype)
    aset = ActiveSet.load(active_set, model)
    store, lists = open_frames(data, model.cfg, aset.device, model.q_mean.dtype, batch_atoms, energy_key)
    return aset, store, lists


def compute_gamma(model_file: str, active_set: str, data: str, output_file: Optional[str] = None,
                  per_atom: bool = False, batch_atoms: int = 20000, device: str = "auto", dtype: str = "float32",
                  energy_key: str = "energy", log=print) -> Dict[str, np.ndarray]:
    """Grades of every frame of ``data``: per frame the largest over its atoms of
    ``gamma``, ``gamma_res`` and ``grade`` (the larger of the two), ``atom`` (the
    atom with the largest grade) and ``natoms``; with ``per_atom`` also
    ``gamma_atoms`` and ``gamma_res_atoms``. Saved as .npz with ``output_file``."""
    aset, store, lists = _open(model_file, active_set, data, batch_atoms, device, dtype, energy_key)
    t0 = time.time()
    out = _grades(aset, _Rows(aset.model, store, lists), sum(len(k) for k in lists), per_atom)
    if output_file is not None:
        np.savez(output_file, **out)
    log(f"  grades: {len(out['grade'])} frames in {time.time() - t0:.1f} s; grade > {aset.tol:g}: "
        f"{int((out['grade'] > aset.tol).sum())} frames, median {np.median(out['grade']):.3g}, "
        f"max {out['grade'].max():.3g}")
    return out


# ---------------------------------------------------------------------------
# Selection
# ---------------------------------------------------------------------------

def _new_directions(e: _Element, b, U, rmax: float):
    """Orthonormal directions (K, m) of the rows' residuals outside the subspace
    and outside ``U`` (those taken before), or None."""
    R = b - (b @ e.V) @ e.V.T
    if U is not None:
        R = R - (R @ U) @ U.T
    _, sv, Vh = torch.linalg.svd(R, full_matrices=False)
    W = Vh[sv > 1e-3 * rmax].T
    if W.shape[1] == 0:
        return None
    W = W - e.V @ (e.V.T @ W)                   # once more, against round-off
    if U is not None:
        W = W - U @ (U.T @ W)
    return torch.linalg.qr(W)[0]


def _xyz_offsets(path: str) -> np.ndarray:
    """Byte offset of every frame of an XYZ file, and the end of the file."""
    off = []
    with open(path, "rb") as f:
        while True:
            pos = f.tell()
            line = f.readline()
            if not line:
                break
            if line.strip():
                off.append(pos)
                for _ in range(int(line) + 1):
                    f.readline()
    return np.array(off + [os.path.getsize(path)], dtype=np.int64)


def _write_frames(xyz: str, index, output: str):
    """Copy frames ``index`` of ``xyz`` byte for byte, in that order."""
    off = _xyz_offsets(xyz)
    with open(xyz, "rb") as src, open(output, "wb") as dst:
        for i in index:
            src.seek(int(off[i]))
            dst.write(src.read(int(off[i + 1] - off[i])))


def _batches(frames, natoms, batch_atoms: int) -> List[List[int]]:
    """``frames`` in the given order, about ``batch_atoms`` atoms per batch."""
    lists, cur, acc = [], [], 0
    for f in frames:
        if cur and acc + natoms[f] > batch_atoms:
            lists.append(cur)
            cur, acc = [], 0
        cur.append(int(f))
        acc += int(natoms[f])
    return lists + [cur] if cur else lists


@torch.no_grad()
def select_structures(model_file: str, active_set: str, data: str, output_xyz: Optional[str] = None,
                      max_frames: Optional[int] = None, grade_min: Optional[float] = None,
                      grade_max: Optional[float] = None, output_active_set: Optional[str] = None,
                      batch_atoms: int = 20000, device: str = "auto", dtype: str = "float32",
                      energy_key: str = "energy", output_grades: Optional[str] = None,
                      log=print) -> Dict[str, np.ndarray]:
    """Greedy D-optimal choice of the frames of ``data`` that extend the training
    set. Frames whose grade lies in (``grade_min``, ``grade_max``] are candidates
    (``grade_min``: the ``tol`` of the active set). They are visited from the
    highest grade down; a frame is taken when its grade, recomputed after the
    frames taken before it were added (their atoms enter the active set by MaxVol
    swaps, their out-of-subspace directions extend the subspace), still exceeds
    ``grade_min``, so near-duplicates of a taken frame are skipped. A frame with
    an element without an active set has grade inf. Stops after ``max_frames``.

    Writes the chosen frames verbatim to ``output_xyz`` (``data`` an XYZ file) and,
    if given, the active set extended by them to ``output_active_set``. Returns
    ``index`` (the chosen frames, in order of choice), ``grade_at_choice`` and
    ``grade`` (of all frames, against the original active set); saved as .npz with
    ``output_grades``."""
    t0 = time.time()
    if output_xyz is not None and os.path.isdir(data):
        raise ValueError("output_xyz copies frames of an XYZ file; data is an array directory")
    aset, store, lists = _open(model_file, active_set, data, batch_atoms, device, dtype, energy_key)
    tol = aset.tol
    grade_min = tol if grade_min is None else float(grade_min)
    res = _grades(aset, _Rows(aset.model, store, lists), sum(len(k) for k in lists))
    grade, natoms = res["grade"], res["natoms"]
    ok = grade > grade_min
    if grade_max is not None:
        ok &= grade <= grade_max
    cand = np.flatnonzero(ok)
    cand = cand[np.argsort(-grade[cand], kind="stable")]
    log(f"  select: {len(cand)} candidate frames of {len(grade)} ({int(natoms[cand].sum())} atoms)")
    extra, chosen, grade_at = {}, [], []
    for types, b, src in _Rows(aset.model, store, _batches(cand, natoms, batch_atoms)):
        if max_frames is not None and len(chosen) >= max_frames:
            break
        fr = src[:, 0]
        starts = [0] + (torch.nonzero(fr[1:] != fr[:-1]).squeeze(1) + 1).tolist()
        for a, z in zip(starts, starts[1:] + [fr.shape[0]]):
            if max_frames is not None and len(chosen) >= max_frames:
                break
            g_frame, parts = 0.0, []
            for t in torch.unique(types[a:z]).tolist():
                e = aset.elements[t]
                if e.r == 0:
                    g_frame = float("inf")
                    continue
                idx = torch.nonzero(types[a:z] == t).squeeze(1) + a
                bt = b[idx]
                x, r = e.project(bt)
                r2 = r * r
                if t in extra:
                    r2 = torch.clamp(r2 - ((bt @ extra[t]) ** 2).sum(1), min=0.0)
                C = e.coefficients(x)
                g_frame = max(g_frame, float(C.abs().max()), float(torch.sqrt(r2.max())) / e.res_max)
                parts.append((t, e, bt, x, r2, C, src[idx]))
            if g_frame <= grade_min:
                continue
            for t, e, bt, x, r2, C, s in parts:
                out = r2 > e.res_max ** 2
                if bool(out.any()):
                    W = _new_directions(e, bt[out], extra.get(t), e.res_max)
                    if W is not None:
                        extra[t] = W if t not in extra else torch.cat([extra[t], W], 1)
                e.maxvol(x, s.clone(), tol, C=C)
            chosen.append(int(fr[a]))
            grade_at.append(g_frame)
    chosen = np.array(chosen, dtype=np.int64)
    if len(chosen) and output_active_set is not None:
        # the swaps above took one frame at a time: later ones can lift earlier rows above tol again
        for types, b, src in _Rows(aset.model, store, _batches(chosen, natoms, batch_atoms)):
            for t in torch.unique(types).tolist():
                e = aset.elements[t]
                if e.r:
                    idx = torch.nonzero(types == t).squeeze(1)
                    e.maxvol_screened(e.project(b[idx])[0], src[idx], tol)
    log(f"  select: {len(chosen)} frames chosen in {time.time() - t0:.1f} s")
    if output_xyz is not None:
        _write_frames(data, chosen, output_xyz)
    if output_active_set is not None:
        aset.save(output_active_set)
    out = {"index": chosen, "grade_at_choice": np.array(grade_at), "grade": grade}
    if output_grades is not None:
        np.savez(output_grades, **out)
    return out


def main(argv: Optional[list] = None) -> int:
    p = argparse.ArgumentParser(prog="mirap extrapolation", description=__doc__.strip().split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("build", "grade", "select"):
        s = sub.add_parser(name)
        s.add_argument("model", help="checkpoint (.pt)")
        if name != "build":
            s.add_argument("active_set")
        s.add_argument("data", help="extended-XYZ frames (labels not needed) or an array directory")
        s.add_argument("--batch-atoms", type=int, default=20000)
        s.add_argument("--device", default="auto")
        s.add_argument("--dtype", default="float32", choices=("float32", "float64"))
        s.add_argument("--energy-key", default="energy")
    b, g, c = sub.choices["build"], sub.choices["grade"], sub.choices["select"]
    b.add_argument("--out", default="active_set.pt")
    b.add_argument("--rcond", type=float, default=1e-4)
    b.add_argument("--tol", type=float, default=1.01)
    b.add_argument("--out-report", default=None, help="rank, largest grade and convergence, per element (.json)")
    g.add_argument("--out", default=None, help="grades (.npz)")
    g.add_argument("--per-atom", action="store_true")
    c.add_argument("--out", required=True, help="the chosen frames (.xyz)")
    c.add_argument("--max-frames", type=int, default=None)
    c.add_argument("--grade-min", type=float, default=None)
    c.add_argument("--grade-max", type=float, default=None)
    c.add_argument("--out-grades", default=None, help="the chosen frames' numbers and all grades (.npz)")
    c.add_argument("--out-active-set", default=None, help="save the active set extended by the chosen frames")
    a = p.parse_args(argv)
    kw = dict(batch_atoms=a.batch_atoms, device=a.device, dtype=a.dtype, energy_key=a.energy_key)
    if a.cmd == "build":
        build_active_set(a.model, a.data, a.out, a.rcond, a.tol, output_report=a.out_report, **kw)
    elif a.cmd == "grade":
        compute_gamma(a.model, a.active_set, a.data, a.out, a.per_atom, **kw)
    else:
        select_structures(a.model, a.active_set, a.data, a.out, a.max_frames, a.grade_min, a.grade_max,
                          a.out_active_set, output_grades=a.out_grades, **kw)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
