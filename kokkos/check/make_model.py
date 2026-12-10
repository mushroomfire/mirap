# Copyright 2025 Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Build MIRAP CrCoNi models for the kernel tests (and timing runs).

The weights are random (speed does not depend on them) but the descriptor
scaling is calibrated on CrCoNi frames, and the output layer is randomised so
that forces are not trivially zero. Cutoffs 6 / 4 A unless a preset sets its own.

usage: make_model.py OUT_DIR [NAME ...]    (default: all presets)
writes OUT_DIR/<name>.txt (kernel file) and OUT_DIR/<name>.pt (checkpoint)
"""
import os
import sys

import torch

from mirap.common.data import read_xyz
from mirap.export import export_mirap
from mirap.model import MIRAPConfig, MIRAPModel
from mirap.presets import expand
from mirap.train import build_store, fit_energy_reference, save_checkpoint

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "..", "tests", "data", "CrCoNi_train.xyz")
C1 = dict(type_names=["Cr", "Co", "Ni"], cutoff_radial=6.0, cutoff_angular=4.0,
          n_basis=9, widths=[24, 12, 8, 6, 4], probe_ranks=[4, 2, 1, 1],
          gram_degrees=[1, 2], diag_degrees=[3, 4], couplings=[[2, 1, 1]],
          diag_triples=[[2, 2, 2], [1, 1, 2], [1, 2, 3], [2, 3, 3], [1, 3, 4]],
          film_modes=4, neurons=[40])
# the coupled degree triples up to l = 4 (l1 + l2 + l3 even, triangle inequality): in any order, sorted
GAUNT_ORDERED = [[a, b, c] for a in range(1, 5) for b in range(1, 5) for c in range(1, 5)
                 if abs(a - b) <= c <= a + b and (a + b + c) % 2 == 0]
GAUNT_SORTED = [t for t in GAUNT_ORDERED if t[0] <= t[1] <= t[2]]
MANY = ["H", "Li", "C", "O", "Al", "Si", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn", "Zr",
        "Nb", "Mo", "Pd", "Ag", "Ta", "W", "Pt", "Au"]
PRESETS = {
    # the base model and feature coverage
    "c1_h40": C1,
    "t_percut": {**C1, "cutoff_radial_per_type": [5.6, 6.0, 5.8],
                      "cutoff_angular_per_type": [3.8, 4.0, 3.9]},
    "t_shared_silu": {**C1, "neurons": [24, 16],
                      "type_embedding_dim": 4},
    # hidden widths not multiples of 8: the general silu passes of the GEMM net on GPUs
    "t_silu_odd": {**C1, "neurons": [20, 12]},
    # no linear term in the readout
    "t_nolin": {**C1, "readout_linear": False},
    "t_couplings": {**C1, "probe_ranks": [3, 2, 2, 1], "couplings": [[2, 1, 1], [2, 2, 2], [3, 2, 1]],
                    "triples": [[1, 1, 2], [2, 2, 2], [1, 2, 3]]},
    # every coupled degree triple up to l = 4, the Gaunt contractions of the architecture-independent readout
    # (mirap_gaunt.h), in three models of at most 32 feature blocks: the couplings (ordered triples) with
    # l1 = 1, 2 and the triples (sorted); the couplings with l1 = 3, 4; the diagonal triples (sorted)
    "t_gaunt_a": {**C1, "probe_ranks": [1, 1, 1, 1], "diag_triples": [],
                  "couplings": [c for c in GAUNT_ORDERED if c[0] <= 2], "triples": GAUNT_SORTED},
    "t_gaunt_b": {**C1, "probe_ranks": [1, 1, 1, 1], "diag_triples": [],
                  "couplings": [c for c in GAUNT_ORDERED if c[0] >= 3]},
    "t_gaunt_c": {**C1, "probe_ranks": [1, 1, 1, 1], "diag_triples": GAUNT_SORTED},
    # identity probes (K == W): everywhere (no probe blocks), and for some l
    # (terms then mix probe and moment blocks: the scattered backward)
    "t_identity": {**C1, "widths": [24, 6, 4, 4, 2], "probe_ranks": [6, 4, 4, 2]},
    "t_probe_mixed": {**C1, "probe_ranks": [4, 8, 1, 4]},
    # beyond the fast paths (l_max <= 4, n_basis <= 12): the generic kernels, at the pair style's limits
    # (l_max 6, basis size 16)
    "t_generic": {**C1, "n_basis": 16, "widths": [24, 12, 8, 6, 4, 4, 2], "probe_ranks": [4, 2, 1, 1, 1, 1],
                  "diag_degrees": [3, 4, 5, 6]},
    # many-element models (the pair style keeps the elements a simulation
    # maps); Cr, Co, Ni sit inside the list, not at its start
    "t_many": {**C1, "type_names": MANY, "neurons": [32, 16],
               "type_embedding_dim": 8},
    "t_many_percut": {**C1, "type_names": MANY[:14],
                      "cutoff_radial_per_type": [5.6 + 0.03 * k for k in range(14)],
                      "cutoff_angular_per_type": [3.7 + 0.02 * k for k in range(14)]},
    # ZBL: universal, typewise, per-pair windows over the universal one or alone
    "t_zbl": {**C1, "zbl": 2.0},
    "t_zbl_typewise": {**C1, "zbl": 2.4, "zbl_typewise_factor": 0.7,
                       "cutoff_radial_per_type": [5.6, 6.0, 5.8], "cutoff_angular_per_type": [3.8, 4.0, 3.9]},
    "t_zbl_pairs": {**C1, "zbl": 2.0, "zbl_pairs": {"Co-Cr": [1.0, 2.3], "Ni-Ni": [0.6, 1.5]}},
    "t_zbl_pairs_only": {**C1, "zbl_pairs": {"Cr-Ni": [0.9, 2.1]}},
    "t_many_zbl": {**C1, "type_names": MANY, "neurons": [32, 16],
                   "type_embedding_dim": 8, "zbl": 2.4, "zbl_typewise_factor": 0.7},
    # composition experts: the .pt holds the MoLE model, the .txt keeps its experts,
    # <name>_merged.txt is the plain model merged for the composition of the CrCoNi frames
    "t_mole": {**C1, "widths": [32, 16, 12, 8, 6], "probe_ranks": [4, 2, 2, 1],
               "cutoff_angular": 5.0, "neurons": [48, 32, 32], "type_embedding_dim": 8,
               "mole_experts": 4},
    # message-passing models
    # scalar messages on the angular list (message cutoff = rc_A)
    "t_mp_scalar": {**C1, "mp": {"channels": 8, "l_max": 0, "n_basis": 6, "hidden": 8}},
    # l_max 2 on the radial list (cutoff 5 > rc_A), silu net
    "t_mp_l2": {**C1, "neurons": [24, 16], "type_embedding_dim": 4,
                "mp": {"channels": 12, "l_max": 2, "cutoff": 5.0, "probe_ranks": [3, 2]}},
    # linear features, l_max 3 with identity
    # probes for l = 3; per-type cutoffs, ZBL, message cutoff below every rc_A
    "t_mp_lin_percut_zbl": {**C1, "cutoff_radial_per_type": [5.6, 6.0, 5.8],
                            "cutoff_angular_per_type": [3.8, 4.0, 3.9], "zbl": 2.4,
                            "zbl_typewise_factor": 0.7,
                            "mp": {"channels": 6, "l_max": 3, "widths": [6, 4, 3, 2], "hidden": 0,
                                   "cutoff": 3.5, "probe_ranks": [2, 2, 2]}},
    # two layers of different widths (the second linear, on its own cutoff)
    "t_mp_two": {**C1,
                 "mp": {"layers": [
                     {"channels": 10, "l_max": 2, "probe_ranks": [3, 2]},
                     {"channels": 6, "l_max": 1, "hidden": 0, "cutoff": 3.6}]}},
    # many elements (the pair style keeps Cr Co Ni; every layer's pair table and
    # per-element feature bias sliced)
    "t_mp_many": {**C1, "type_names": MANY, "neurons": [32, 16], "type_embedding_dim": 8,
                  "mp": {"layers": [{"channels": 8, "l_max": 2}, {"channels": 8, "l_max": 2}]}},
    # beyond the GPU pair kernels (l_max <= 4): l_max 5, basis size 16
    "t_mp_l5": {**C1, "mp": {"channels": 8, "l_max": 5, "n_basis": 16, "probe_ranks": [3, 2, 1, 1, 1]}},
    # composition experts on an MP model
    "t_mp_mole": {**C1, "neurons": [48, 32], "type_embedding_dim": 8, "mole_experts": 3,
                  "mp": {"channels": 8, "l_max": 2, "probe_ranks": [3, 2]}},
}
# the released architectures (mirap/presets.py, cutoffs of the OMat24 tiers) on CrCoNi, without the
# composition experts: they change the fitting net only, the readout's program is the same (the
# generated readouts of these files serve the trained models)
for _name, _ra in (("S", 5.0), ("M", 5.0), ("L", 5.0), ("XL", 6.0)):
    _d = expand({"preset": _name, "type_names": C1["type_names"], "cutoff_radial": 6.0, "cutoff_angular": _ra})
    PRESETS["rel_" + _name.replace("-", "")] = {k: v for k, v in _d.items() if k not in ("preset", "mole_experts")}
    # with the ZBL takeover over the nearest neighbours of the frames (x = r / (R_a + R_b) ~ 0.85-0.95, r_eff
    # rises from x = 0.9 and follows r from 1.0): every pair path of the tier's kernels (and XL's message
    # tables on a GPU) sees r_eff
    PRESETS["rel_" + _name + "_tk"] = {**PRESETS["rel_" + _name], "zbl_takeover": [0.8, 1.0],
                                       "zbl_takeover_pairs": {"Co-Ni": [2.2, 2.6]}}
# XL with wide windows (x 0.6-1.2: r_eff rises from x = 0.9 and follows r from 1.2)
PRESETS["rel_XL_tkw"] = {**PRESETS["rel_XL"], "zbl_takeover": [0.6, 1.2]}
# the ZBL takeover on the small test models (local; message layers on the angular and the radial list)
PRESETS["t_takeover"] = {**C1, "zbl": 2.4, "zbl_typewise_factor": 0.7, "zbl_takeover": [0.8, 1.0],
                         "zbl_takeover_pairs": {"Co-Ni": [2.2, 2.6]}}
PRESETS["t_mp_takeover"] = {**PRESETS["t_mp_l2"], "zbl": 2.4, "zbl_takeover": [0.8, 1.0]}
PRESETS["t_mp_takeover_ang"] = {**PRESETS["t_mp_scalar"], "zbl": 2.4, "zbl_typewise_factor": 0.7,
                                "zbl_takeover": [0.8, 1.0]}


def build(cfg_dict, seed=0):
    torch.manual_seed(seed)
    cfg = MIRAPConfig(**cfg_dict)
    frames = read_xyz(DATA)
    store = build_store(frames, cfg, torch.device("cpu"), torch.float64)
    model = MIRAPModel(cfg, dtype=torch.float64)
    with torch.no_grad():
        model.w_out.normal_(0.0, 0.1)
        if cfg.readout_linear:
            model.lin_w.normal_(0.0, 0.05)
        for p in model.readout.mix:
            if p.numel():
                p.normal_(0.0, 0.1)
        for name in ("gamma_rad", "beta_rad", "gamma_ang", "beta_ang", "u_rad", "u_ang"):
            getattr(model, name).normal_(0.0, 0.2)
        model.type_emb.normal_(0.0, 1.0)
        for layer in model.mp_stack:          # message layers: film modulation, mixes, element bias
            for name, p in layer.named_parameters():
                if p.numel() and (name.startswith(("gamma_mp", "beta_mp")) or "readout.mix" in name):
                    p.normal_(0.0, 0.2)
            layer.type_emb_h.normal_(0.0, 0.5)
        if cfg.mole_experts:                  # distinct experts, a non-trivial gate
            for w, b in zip(model.w_hidden, model.b_hidden):
                if w.dim() == 3:
                    w.add_(torch.randn_like(w) * (0.3 / w.shape[1] ** 0.5))
                    b.normal_(0.0, 0.1)
            model.mole_b2.normal_(0.0, 1.0)
    fit_energy_reference(model, store)
    model.calibrate([store.collate(list(range(store.n)))])
    return model


def main():
    out = sys.argv[1]
    names = sys.argv[2:] or list(PRESETS)
    os.makedirs(out, exist_ok=True)
    for name in names:
        model = build(PRESETS[name])
        note = ""
        if model.cfg.mole_experts:
            # (from the float32 weights the checkpoint keeps) the file with the experts, merged
            # by the pair style for each structure, and <name>_merged.txt: merged in float64 for
            # the composition of all CrCoNi frames
            from mirap.mole import expert_weights, merge
            m64 = model.float().double()
            comp = [s for f in read_xyz(DATA) for s in f["species"]]
            export_mirap(m64, os.path.join(out, f"{name}.txt"))
            export_mirap(merge(m64, comp), os.path.join(out, f"{name}_merged.txt"))
            note = "  MoLE: experts kept; _merged.txt for the CrCoNi frames, alpha " + " ".join(
                f"{float(a):.3f}" for a in expert_weights(m64, comp))
        else:
            export_mirap(model, os.path.join(out, f"{name}.txt"))
        save_checkpoint(os.path.join(out, f"{name}.pt"), model.float(), {"preset": name})
        print(name, "D =", model.dim, "params =", model.num_parameters(), note)


if __name__ == "__main__":
    main()
