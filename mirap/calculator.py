# Copyright 2025 Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""
ASE calculators for a trained MIRAP checkpoint::

    from mirap.calculator import MIRAPCalculator
    atoms.calc = MIRAPCalculator("mirap_final.pt", device="cuda")
    atoms.get_potential_energy(), atoms.get_forces(), atoms.get_stress()

``MIRAPMDCalculator`` computes the same quantities for molecular dynamics
(one structure, many small steps): device Verlet lists, MoLE experts merged
for the structure's composition and, on CUDA, the model call replayed from a
CUDA graph.

Every structure is treated as periodic (as in training): give molecules and
clusters a vacuum box. Energies in eV, forces in eV/Å, stress in eV/Å³ (ASE
sign: tensile positive).
"""

import warnings
from typing import Dict, Optional

import numpy as np
import torch
from ase.calculators.calculator import Calculator, all_changes
from ase.data import atomic_numbers as _ATOMIC_NUMBERS

from .common.data import cutoff_pair_table
from .common.precision import full_fp32
from .common.runtime import ensure_triton_runtime
from .descriptor import LEVELS, features
from .model import MIRAPModel, energy_forces_virial, frame_composition
from .train import EFV, build_store, load_model


def _species_index(type_names):
    """Atomic number -> model type index (-1 for elements the model lacks)."""
    lut = np.full(128, -1, dtype=np.int64)
    for i, name in enumerate(type_names):
        lut[_ATOMIC_NUMBERS[name]] = i
    return lut


def search_pairs(pos, cell, nat, rc: float, max_triples: int = 1 << 24):
    """Brute-force periodic pair search of a batch of structures.

    ``pos`` (Na, 3) positions (any image), ``cell`` (B, 3, 3) with lattice
    vectors as rows, ``nat`` (B,) atom counts (device long). All (i, j,
    image) candidates are enumerated without padding, in chunks of at most
    ``max_triples``; the pair order within a structure is that of the numpy
    builder (i, j, then image with the last lattice direction fastest).

    Returns ``(pi, pj, shift, wrap, nrep)``: pair atom indices (global),
    the integer image shift of each pair (float), the integer wrap offset
    of every atom (the wrapped positions are ``pos - wrap @ cell``, and
    ``rij = pw[j] + shift @ cell - pw[i]``), and the image range per
    structure and lattice direction.
    """
    dev, dt = pos.device, pos.dtype
    B = cell.shape[0]
    off = torch.cumsum(nat, 0) - nat
    sidx = torch.repeat_interleave(torch.arange(B, device=dev), nat, output_size=pos.shape[0])
    inv = torch.linalg.inv(cell)
    frac = torch.einsum("nj,nji->ni", pos, inv[sidx])
    wrap = torch.floor(frac)
    posw = torch.einsum("nj,nji->ni", frac - wrap, cell[sidx])
    nrep = torch.ceil(rc * torch.linalg.norm(inv, dim=1)).to(torch.long)   # (B, 3)
    ext = 2 * nrep + 1
    cnt = nat * nat * ext.prod(1)
    first = torch.cumsum(cnt, 0) - cnt                  # each structure's first candidate
    total = int(cnt.sum())
    pis, pjs, shs = [], [], []
    # chunks of the global candidate index: a large structure is split as well (memory)
    for g0 in range(0, total, max_triples):
        kk = torch.arange(g0, min(g0 + max_triples, total), device=dev)
        b = torch.searchsorted(first, kk, right=True) - 1
        k = kk - first[b]
        eb = ext[b]
        nb = nat[b]
        si = k % eb.prod(1)
        ij = torch.div(k, eb.prod(1), rounding_mode="floor")
        j = ij % nb
        i = torch.div(ij, nb, rounding_mode="floor")
        s2 = si % eb[:, 2]
        t = torch.div(si, eb[:, 2], rounding_mode="floor")
        s1 = t % eb[:, 1]
        s0 = torch.div(t, eb[:, 1], rounding_mode="floor")
        rb = nrep[b]
        sh = torch.stack([s0 - rb[:, 0], s1 - rb[:, 1], s2 - rb[:, 2]], 1)
        gi = off[b] + i
        gj = off[b] + j
        cb = cell[b]
        shf = sh.to(dt)
        sc = (shf[:, 0:1] * cb[:, 0] + shf[:, 1:2] * cb[:, 1] + shf[:, 2:3] * cb[:, 2])
        d = (posw[gj] + sc) - posw[gi]
        d2 = (d * d).sum(1)
        ok = (d2 < rc * rc) & (d2 > 1e-20) & ~((i == j) & (sh == 0).all(1))
        sel = ok.nonzero().squeeze(1)
        pis.append(gi[sel]); pjs.append(gj[sel]); shs.append(shf[sel])
    if not pis:
        z = torch.zeros(0, dtype=torch.long, device=dev)
        return z, z.clone(), torch.zeros(0, 3, dtype=dt, device=dev), wrap, nrep
    return torch.cat(pis), torch.cat(pjs), torch.cat(shs), wrap, nrep


def magnetic_moments(atoms) -> np.ndarray:
    """(N, 3) initial magnetic moments of ASE atoms, collinear ones along z."""
    m = np.asarray(atoms.get_initial_magnetic_moments(), dtype=np.float64)
    return m if m.ndim == 2 else np.stack([0.0 * m, 0.0 * m, m], axis=1)


class MIRAPCalculator(Calculator):
    """MIRAP as an ASE calculator: energy, per-atom energies, forces, stress
    and per-atom stresses.

    The per-atom virial is the centroid form of the site energies,
    W_j = sum_i (x_j - x_i) (x) F_j^(i), with F_j^(i) the force on atom j from
    the energy of atom i (the form LAMMPS' ``compute centroid/stress/atom``
    reads; the one the heat flux of a many-body potential needs):
    :meth:`get_virials`. ``stresses`` (ASE's per-atom stresses, Voigt order)
    are -W_i / V, symmetrised; they add up to ``stress``. Models with one
    message layer compute them only when asked for (three more gradients of
    the message features); MIRAP-X and models with more layers have none.

    A model with spin takes the magnetic moments (Bohr magneton) from
    ``atoms.set_initial_magnetic_moments`` ((N, 3), or (N,) along z; zero if
    not set) as given, without relaxing them; ``results["mforces"]`` are the
    magnetic forces -dE/dm (N, 3) in eV per Bohr magneton.

    A model with charge takes the total charge of the cell (e) from
    ``charge``, or if that is None from ``atoms.info["charge"]`` (neither:
    an error, unless the model has ``neutral_default``; a change of
    ``atoms.info`` alone needs ``calc.reset()``);
    ``results["charges"]`` are the atomic charges (N,), and
    ``results["charge_states_cut"]`` tells whether a limit on the number of
    charge states left some out that may count (then the energy may be too
    high and jump; the first such call of a calculator warns). It has no per-atom
    stresses, and the energy of the charges is assigned to the atoms by
    convention.
    """
    implemented_properties = ["energy", "free_energy", "energies", "forces", "stress", "stresses", "charges"]

    def __init__(self, checkpoint: str, device: str = "cpu", dtype=torch.float64,
                 charge: Optional[float] = None, **kwargs):
        super().__init__(**kwargs)
        self.charge = charge
        self.device = torch.device(device)
        self.dtype = dtype
        self.model = load_model(checkpoint, self.device, dtype)
        self.efv = EFV(self.model)
        self.virials = None
        self._warned = False

    @full_fp32()
    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        if "stresses" in properties:
            self._check_virials()
        super().calculate(atoms, properties, system_changes)
        a = self.atoms
        cell = np.asarray(a.get_cell(), dtype=np.float64)
        if abs(np.linalg.det(cell)) < 1e-12:
            raise ValueError("MIRAPCalculator needs a cell (every structure is periodic)")
        frame = {"natoms": len(a), "species": a.get_chemical_symbols(),
                 "positions": np.asarray(a.get_positions(), dtype=np.float64), "cell": cell}
        if self.model.spin is not None:
            frame["magmoms"] = magnetic_moments(a)
        charged = self.model.charge is not None
        if charged:
            frame["charge"] = a.info.get("charge") if self.charge is None else self.charge
            self.model.charge.cuts = []
        store = build_store([frame], self.model.cfg, self.device, self.dtype)
        mp = bool(self.model.mp_stack)
        local = not mp and self.model.xnet is None and not charged
        centroid = local or "stresses" in properties
        with torch.enable_grad():
            batch = store.collate([0])
            ei, f, v, *mf = (self.efv.centroid(batch) if mp and centroid
                             else self.efv(batch, create_graph=False))
            if self.model.spin is not None and not mf:
                mf = [self.efv(batch, create_graph=False)[3]]
        e = ei.detach().double().cpu().numpy()
        wi = v.detach().double().cpu().numpy().reshape(-1, 3, 3)
        vol = abs(np.linalg.det(cell))
        s = -wi.sum(0) / vol
        self.virials = wi if centroid else None
        self.results = {
            "energy": float(e.sum()), "free_energy": float(e.sum()), "energies": e,
            "forces": f.detach().double().cpu().numpy(),
            "stress": np.array([s[0, 0], s[1, 1], s[2, 2], s[1, 2], s[0, 2], s[0, 1]]),
        }
        if charged and self.model.charge.charges is not None:
            self.results["charges"] = self.model.charge.charges.double().cpu().numpy()
            cuts = self.model.charge.cuts
            self.results["charge_states_cut"] = bool(cuts)
            if cuts and not self._warned:
                self._warned = True
                # (a registry of its own: shown once by every calculator, not once per process)
                warnings.warn_explicit(cuts[0], UserWarning, __file__, 0, registry={})
        if mf:
            self.results["mforces"] = mf[0].detach().double().cpu().numpy()
        if centroid:
            si = -0.5 * (wi + wi.transpose(0, 2, 1)) / vol
            self.results["stresses"] = np.stack(
                [si[:, 0, 0], si[:, 1, 1], si[:, 2, 2], si[:, 1, 2], si[:, 0, 2], si[:, 0, 1]], axis=1)

    def _check_virials(self):
        if self.model.charge is not None:
            raise NotImplementedError("MIRAPCalculator: the per-atom virial of a model with charge is not supported")
        if self.model.xnet is not None or len(self.model.mp_stack) > 1:
            raise NotImplementedError("MIRAPCalculator: the per-atom virial of MIRAP-X and of models "
                                      "with more than one message layer is not supported")

    def get_virials(self, atoms=None) -> np.ndarray:
        """(N, 3, 3) per-atom virials W_i in eV, [a][b] = sum r_a F_b (the
        centroid form, see the class docstring; their sum is the virial,
        -stress x volume)."""
        self._check_virials()
        self.get_property("stresses", atoms)
        return self.virials.copy()

    def get_descriptors(self, atoms, level: str = "fit") -> np.ndarray:
        """(N, D) descriptors of ``atoms``: ``"fit"`` or ``"last"``, see mirap/descriptor.py."""
        if level not in LEVELS:
            raise ValueError(f"level {level!r}: one of {LEVELS}")
        cell = np.asarray(atoms.get_cell(), dtype=np.float64)
        if abs(np.linalg.det(cell)) < 1e-12:
            raise ValueError("MIRAPCalculator needs a cell (every structure is periodic)")
        frame = {"natoms": len(atoms), "species": atoms.get_chemical_symbols(),
                 "positions": np.asarray(atoms.get_positions(), dtype=np.float64), "cell": cell}
        if self.model.spin is not None:
            frame["magmoms"] = magnetic_moments(atoms)
        batch = build_store([frame], self.model.cfg, self.device, self.dtype).collate([0])
        return features(self.model, batch)[LEVELS.index(level)].double().cpu().numpy()


class MIRAPMDCalculator(Calculator):
    """MIRAP for molecular dynamics: one structure, many small steps.

    The energies, forces and stress are those of :class:`MIRAPCalculator`
    (the same model; float rounding aside), at a fraction of the cost per
    call:

    - **Verlet lists on the device.** All pairs within ``rc + skin``
      (:func:`search_pairs`), kept as (i, j, Cartesian image
      shift) and rebuilt only when an atom has moved more than ``skin / 2``
      since the build, or the cell or the atoms changed. The pairs between
      the cutoff and ``rc + skin`` go to the model as they are: every MIRAP
      envelope is clamped at its cutoff, so they add exact zeros to the
      energy and its gradient.
    - **MoLE experts merged** (:func:`mirap.mole.merge`) for the structure's
      composition, which MD keeps constant (as the LAMMPS export does);
      ``merge_experts=False`` evaluates the experts instead.
    - **CUDA graphs** (``cuda_graph``, default on CUDA): pair vectors ->
      energies, forces and virial is captured once per structure and then
      replayed. The lists live in buffers of fixed capacity whose unused
      slots are dummy pairs (atom 0 with itself, at a distance beyond every
      cutoff), so a rebuild only refills them; a list that outgrows its
      buffer gets a larger one and the graph is captured again.
    - ``compile=True``: the force graph of training (``mirap.train.EFV``:
      make_fx trace, Inductor, dynamic shapes), compiled at the first call
      and, with ``cuda_graph``, captured like the eager one. Fewer, fused
      kernels; the compile time falls into the first call. One trace serves
      every structure and merged expert set (the parameters are graph
      inputs). ``compile="auto"`` compiles only once a structure has had
      ``compile_after`` calls, i.e. for MD but not for short sweeps; a
      compiled graph that fails falls back to the eager one. CUDA only:
      Inductor's CPU code for the force graph gives wrong forces (torch
      2.11; the energies agree), so ``compile=True`` is refused on other
      devices and ``"auto"`` stays eager there.

    Positions and image shifts stay in float64; the model runs in ``dtype``.
    ``stats`` counts the calls, list builds and graph captures.
    """

    implemented_properties = ["energy", "free_energy", "energies", "forces", "stress"]

    def __init__(self, checkpoint, device: str = "cpu", dtype=torch.float32,
                 skin: float = 1.0, cuda_graph: Optional[bool] = None,
                 merge_experts: bool = True, capacity_factor: float = 1.25,
                 compile=False, compile_after: int = 1000, **kwargs):
        super().__init__(**kwargs)
        self.device = torch.device(device)
        self.dtype = dtype
        self.skin = float(skin)
        if cuda_graph is None:
            cuda_graph = self.device.type == "cuda"
        if cuda_graph and self.device.type != "cuda":
            raise ValueError("cuda_graph needs a CUDA device")
        self.cuda_graph = bool(cuda_graph)
        self.merge_experts = merge_experts
        self.capacity_factor = float(capacity_factor)
        if compile not in (True, False, "auto"):
            raise ValueError(f"compile must be True, False or 'auto', got {compile!r}")
        if compile is True and self.device.type != "cuda":
            raise ValueError("compile needs a CUDA device (Inductor's CPU code gives wrong "
                             "forces for the force graph)")
        self.compile = compile if self.device.type == "cuda" else False
        if not ensure_triton_runtime(self.device):     # no C compiler: eager (warned once)
            self.compile = False
        self.compile_after = int(compile_after)
        self._efvs: Dict = {}
        self._calls_here = 0
        if isinstance(checkpoint, MIRAPModel):
            base = checkpoint.to(self.device)
        else:
            base = load_model(checkpoint, self.device, torch.float64)
        if base.spin is not None:
            raise NotImplementedError("MIRAPMDCalculator has no magnetic moments yet (a model with spin): "
                                      "use MIRAPCalculator")
        if base.charge is not None:
            raise NotImplementedError("MIRAPMDCalculator has no charge states (a model with charge): "
                                      "use MIRAPCalculator")
        self.base = base.eval()
        cfg = base.cfg
        self.lut = _species_index(list(cfg.type_names))
        self.rcs = {"rad": float(base.rc_radial), "ang": float(base.rc_angular)}
        self.rc = max(self.rcs.values())
        self.tabs: Dict[str, torch.Tensor] = {}
        if cfg.cutoff_radial_per_type is not None:
            for k, v in (("rad", cfg.cutoff_radial_per_type), ("ang", cfg.cutoff_angular_per_type)):
                self.tabs[k] = torch.tensor(cutoff_pair_table(v), dtype=torch.float64,
                                            device=self.device)
        self._models: Dict = {}
        self._numbers = None
        self._lists = None
        self._graph = None
        self.stats = dict(calls=0, builds=0, captures=0)

    # ------------------------------------------------------------------
    def _cast(self, model: MIRAPModel) -> MIRAPModel:
        """``model`` in the run precision, inference only."""
        with torch.random.fork_rng(devices=[]):
            out = MIRAPModel(model.cfg, dtype=self.dtype)
        out = out.to(self.device)
        out.load_state_dict(model.state_dict())
        if out.xnet is not None and self.device.type == "cuda":
            out.xnet.fused(True, hessian=False)          # forces and virials only
        out.eval()
        for p in out.parameters():
            p.requires_grad_(False)
        return out

    def _model_for(self, symbols) -> MIRAPModel:
        if not (self.base.uses_composition and self.merge_experts):
            key = None
        else:
            u, c = np.unique(np.asarray(symbols), return_counts=True)
            g = np.gcd.reduce(c)
            key = tuple(zip(u.tolist(), (c // g).tolist()))
        if key not in self._models:
            while len(self._models) >= 4:          # e.g. a sweep over the elements
                self._models.pop(next(iter(self._models)))
            if key is None:
                self._models[key] = self._cast(self.base)
            else:
                from .mole import merge
                self._models[key] = self._cast(merge(self.base, dict(key)))
        return self._models[key]

    def _setup(self, atoms):
        """New atoms (count, elements or order): model, types, no lists."""
        numbers = np.asarray(atoms.numbers)
        types = self.lut[numbers]
        if (types < 0).any():
            bad = sorted(set(atoms[np.nonzero(types < 0)[0]].get_chemical_symbols()))
            raise ValueError(f"elements {bad} are not in the model")
        self.model = self._model_for(atoms.get_chemical_symbols())
        self.efv = None
        self._calls_here = 0
        if self.compile is True or (self.compile == "auto" and self._efvs):
            self._attach_efv()
        self.types = torch.from_numpy(types).to(self.device)
        self.comp = ()
        if self.model.uses_composition:
            self.comp = (frame_composition(self.types, torch.zeros_like(self.types), 1,
                                           self.model.num_types, self.dtype),)
        self._numbers = numbers.copy()
        self._lists = None
        self._graph = None

    def _attach_efv(self):
        """The training path's traced, Inductor-compiled force graph for
        ``self.model``. One trace for all structures: the parameters are
        inputs of the traced graph, and every model of this calculator (the
        base model cast, or its experts merged for some composition) has the
        same architecture."""
        arch = self.model.uses_composition
        if arch not in self._efvs:
            self._efvs[arch] = EFV(self.model, "inductor")
        self.efv = self._efvs[arch]
        self.efv.model = self.model
        self._graph = None                       # recapture with the compiled graph

    def _build(self, pos: np.ndarray, cell: np.ndarray):
        """Verlet lists of the radial and angular cutoffs (+ skin): (i, j,
        S) with r_ij = r_j - r_i + S for the unwrapped positions."""
        f64, dev = torch.float64, self.device
        P = torch.from_numpy(pos).to(dev, f64)
        C = torch.from_numpy(cell).to(dev, f64)
        nat = torch.tensor([P.shape[0]], device=dev)
        pi, pj, sh, wrap, _ = search_pairs(P, C.unsqueeze(0), nat, self.rc + self.skin)
        S = (sh - wrap[pj] + wrap[pi]) @ C
        d = torch.linalg.vector_norm(P[pj] - P[pi] + S, dim=1)
        lists = {}
        for k, rc in self.rcs.items():
            if k in self.tabs:
                rc = self.tabs[k][self.types[pi], self.types[pj]]
            keep = (d < rc + self.skin).nonzero().squeeze(1)
            lists[k] = (pi[keep], pj[keep], S[keep])
            if k == "ang":
                d_ang = d[keep]
        self._lists = lists
        # MIRAP-X with a shorter cutoff: the angular pairs within it (+ skin),
        # a Verlet list too, so the model call has no data-dependent selection
        self._xidx = None
        if self.model.x_subset:
            self._xidx = (d_ang < self.model.xnet.rc + self.skin).nonzero().squeeze(1)
        self._pos0 = pos.copy()
        self._cell0 = cell.copy()
        self.stats["builds"] += 1

    def _efv(self, P, lr, la, xi):
        """[E_i (N), F (3N), W (9)] in float64 from positions ``P``, the
        lists ``lr`` / ``la`` (i, j, S) and the MIRAP-X pairs ``xi`` (indices
        into ``la``, or None)."""
        m = self.model
        pi_r, pj_r, S_r = lr
        pi_a, pj_a, S_a = la
        rr = (P[pj_r] - P[pi_r] + S_r).to(self.dtype)
        ra = (P[pj_a] - P[pi_a] + S_a).to(self.dtype)
        if self.efv is not None:
            batch = dict(rij_rad=rr, rij_ang=ra, pair_i_rad=pi_r, pair_j_rad=pj_r,
                         pair_i_ang=pi_a, pair_j_ang=pj_a, atom_types=self.types)
            if self.comp:
                batch["atom_comp"] = self.comp[0]
            if xi is not None:
                batch["x_pairs"] = xi
            ei, f, w = self.efv(batch, create_graph=True)
        else:
            rest = (pi_r, pj_r, pi_a, pj_a, self.types) + self.comp
            ei, f, w = energy_forces_virial(m, lambda a, b: m(a, b, *rest, x_pairs=xi), rr, ra,
                                            pi_r, pj_r, pi_a, pj_a, self.types,
                                            create_graph=False)
        f64 = torch.float64
        return torch.cat([ei.detach().to(f64), f.detach().to(f64).reshape(-1),
                          w.detach().to(f64).sum(0)])

    # -- CUDA graph ------------------------------------------------------
    def _fill(self):
        """Copy the lists into the graph's buffers, dummy pairs after them."""
        far = self.rc + self.skin + 1.0
        for k, (pi, pj, S) in self._lists.items():
            bi, bj, bS = self._buf[k]
            n = pi.shape[0]
            bi[:n].copy_(pi); bi[n:].zero_()
            bj[:n].copy_(pj); bj[n:].zero_()
            bS[:n].copy_(S); bS[n:].zero_(); bS[n:, 0] = far
        if self._xidx is not None:
            n = self._xidx.shape[0]
            # unused slots: the last angular slot, always a dummy pair (its
            # capacity exceeds the list)
            self._bx[:n].copy_(self._xidx); self._bx[n:] = self._buf["ang"][0].shape[0] - 1

    @staticmethod
    def _capacity(n: int, factor: float) -> int:
        return max(64, -(-int(n * factor) // 64) * 64)

    def _outgrown(self) -> bool:
        return (any(v[0].shape[0] >= self._buf[k][0].shape[0] for k, v in self._lists.items())
                or (self._xidx is not None and self._xidx.shape[0] > self._bx.shape[0]))

    def _capture(self):
        dev, f64 = self.device, torch.float64
        self._graph = self._gout = None
        self._buf = {}
        for k, (pi, _, _) in self._lists.items():
            cap = self._capacity(pi.shape[0] + 1, self.capacity_factor)
            self._buf[k] = (torch.zeros(cap, dtype=torch.long, device=dev),
                            torch.zeros(cap, dtype=torch.long, device=dev),
                            torch.zeros(cap, 3, dtype=f64, device=dev))
        self._bx = None
        if self._xidx is not None:
            self._bx = torch.zeros(self._capacity(self._xidx.shape[0], self.capacity_factor),
                                   dtype=torch.long, device=dev)
        self._fill()
        N = len(self._numbers)
        self._gpos = torch.from_numpy(self._pos0).to(dev, f64)
        side = torch.cuda.Stream(dev)
        side.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(side):
            for _ in range(2):
                self._efv(self._gpos, self._buf["rad"], self._buf["ang"], self._bx)
        torch.cuda.current_stream(dev).wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = self._efv(self._gpos, self._buf["rad"], self._buf["ang"], self._bx)
        self._graph, self._gout = graph, out
        self._hpos = torch.empty(N, 3, dtype=f64, pin_memory=True)
        self._hout = torch.empty(out.shape[0], dtype=f64, pin_memory=True)
        self.stats["captures"] += 1

    def _replay(self, pos: np.ndarray) -> np.ndarray:
        self._hpos.numpy()[...] = pos
        self._gpos.copy_(self._hpos, non_blocking=True)
        self._graph.replay()
        self._hout.copy_(self._gout, non_blocking=True)
        torch.cuda.current_stream(self.device).synchronize()
        return self._hout.numpy().copy()

    def _fall_back(self, err: Exception):
        """Drop the compiled graph first (e.g. no C compiler for Triton), then
        the CUDA graph; the eager path always works."""
        if self.efv is not None:
            warnings.warn(f"compiled force graph failed, using the eager one: {err}")
            self.compile, self.efv = False, None
            self._efvs.clear()
        elif self.cuda_graph:
            warnings.warn(f"CUDA graph capture failed, running eagerly: {err}")
            self.cuda_graph = False
        else:
            raise err
        self._graph = None
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def _evaluate(self, pos: np.ndarray, rebuilt: bool) -> np.ndarray:
        if (self.compile == "auto" and self.efv is None
                and self._calls_here >= self.compile_after):
            self._attach_efv()
        try:
            if self.cuda_graph:
                if self._graph is None or self._outgrown():
                    self._capture()
                elif rebuilt:
                    self._fill()
                return self._replay(pos)
            P = torch.from_numpy(pos).to(self.device, torch.float64)
            return self._efv(P, self._lists["rad"], self._lists["ang"], self._xidx).cpu().numpy()
        except Exception as e:                  # retried on a simpler path
            if not (self.cuda_graph or self.efv is not None):
                raise
            self._fall_back(e)
            return self._evaluate(pos, True)

    # ------------------------------------------------------------------
    @full_fp32()
    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        a = self.atoms
        cell = np.asarray(a.get_cell(), dtype=np.float64)
        vol = abs(np.linalg.det(cell))
        if vol < 1e-12:
            raise ValueError("MIRAPMDCalculator needs a cell (every structure is periodic)")
        pos = np.ascontiguousarray(a.get_positions(), dtype=np.float64)
        if self._numbers is None or not np.array_equal(a.numbers, self._numbers):
            self._setup(a)
        rebuild = self._lists is None or not np.array_equal(cell, self._cell0)
        if not rebuild:
            dp = pos - self._pos0
            rebuild = float(np.einsum("ij,ij->i", dp, dp).max()) > 0.25 * self.skin ** 2
        if rebuild:
            self._build(pos, cell)
        with torch.enable_grad():                # forces by autograd, also under no_grad
            out = self._evaluate(pos, rebuild)
        self.stats["calls"] += 1
        self._calls_here += 1
        N = len(a)
        e = out[:N]
        f = out[N:4 * N].reshape(N, 3)
        s = -out[4 * N:4 * N + 9].reshape(3, 3) / vol
        self.results = {
            "energy": float(e.sum()), "free_energy": float(e.sum()), "energies": e,
            "forces": f, "stress": np.array([s[0, 0], s[1, 1], s[2, 2], s[1, 2], s[0, 2], s[0, 1]]),
        }
