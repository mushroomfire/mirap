# Copyright 2025 Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""ZBL takeover (``zbl_takeover``, ``zbl_takeover_pairs``; mirap.takeover): below r_out of an element pair the
distance the network sees stops shrinking (at r_out - w/2 from r_out - w down, w = (r_out - r_in) / 2), and only
ZBL changes with r there. For the local model, a message-passing model and MIRAP-X: bitwise no effect when every
pair lies beyond r_out; the energy of a dimer below the window is the network's at r_out - w/2 plus ZBL; forces
are the energy gradient across the window; the shape of r_eff; ZBL untouched; the window tables, the checks of
the keys, the checkpoint, the model file and the windows from a histogram."""

import math
from pathlib import Path

import numpy as np
import pytest
import torch

from mirap import takeover
from mirap.common.constants import COVALENT_RADIUS, ELEMENTS
from mirap.common.data import read_xyz
from mirap.model import MIRAPConfig, MIRAPModel
from mirap.train import EFV, build_store, load_model, save_checkpoint

F64 = torch.float64
TYPES = ["Cr", "Co", "Ni"]
RAD = {n: COVALENT_RADIUS[ELEMENTS.index(n)] for n in TYPES}
VARIANTS = {
    "local": dict(),
    "mp": dict(mp=dict(channels=8, l_max=2, cutoff=5.0, probe_ranks=[3, 2])),
    "x": dict(xnet=dict(channels=8, l_max=2, layers=2, radial_hidden=16, type_dim=4, heads=2)),
}
ZBL = dict(zbl=2.5, zbl_typewise_factor=0.7)


def _cfg(**kw):
    return MIRAPConfig(**{**dict(type_names=TYPES, cutoff_radial=5.0, cutoff_angular=4.0, widths=[8, 4, 3],
                                 n_basis=6, neurons=[16], type_embedding_dim=4), **kw})


def _model(seed=0, live=True, **kw):
    """A model with a live output (random output weights, linear term and reference energies)."""
    torch.manual_seed(seed)
    m = MIRAPModel(_cfg(**kw), dtype=F64)
    if live:
        with torch.no_grad():
            m.w_out.normal_(0.0, 0.3)
            m.lin_w.normal_(0.0, 0.05)
            m.e_ref.copy_(torch.tensor([-3.1, -2.7, -2.2], dtype=F64))
    return m


def _calc(model, tmp_path):
    """Energy and forces of a few atoms in a 30 Å box through the ASE calculator (float64)."""
    from ase import Atoms
    from mirap.calculator import MIRAPCalculator
    save_checkpoint(str(tmp_path / "m.pt"), model, {})
    calc = MIRAPCalculator(str(tmp_path / "m.pt"), dtype=F64)
    u = np.array([1.0, 0.3, -0.2]) / math.sqrt(1.13)

    def ef(symbols, r=None, positions=None):
        pos = positions if positions is not None else [[0, 0, 0], list(r * u)]
        at = Atoms(symbols, positions=np.array(pos) + 15.0, cell=[30, 30, 30], pbc=True)
        at.calc = calc
        return at.get_potential_energy(), at.get_forces()
    return ef, u


@pytest.fixture(scope="module")
def frames():
    return read_xyz(str(Path(__file__).parent / "data" / "CrCoNi_train.xyz"))[:3]


@pytest.mark.parametrize("name", list(VARIANTS))
def test_no_effect_beyond_r_out(name, frames):
    """Windows below every pair of the frames: energies (ZBL with them) are bitwise those without the takeover,
    forces and virials up to rounding (the radial and the directional gradient of a pair now meet in another
    order)."""
    base = _model(**ZBL, **VARIANTS[name])
    m = MIRAPModel(_cfg(**ZBL, **VARIANTS[name], zbl_takeover=[0.01, 0.02]), dtype=F64)
    m.load_state_dict(base.state_dict())
    batch = build_store(frames, base.cfg, torch.device("cpu"), F64).collate([0, 1, 2])
    assert float(torch.linalg.vector_norm(batch["rij_ang"], dim=-1).min()) > 0.1
    e0, f0, v0 = EFV(base)(batch, create_graph=False)          # (with ZBL)
    e1, f1, v1 = EFV(m)(batch, create_graph=False)
    assert torch.equal(e0, e1)
    torch.testing.assert_close(f1, f0, rtol=1e-13, atol=1e-13)
    torch.testing.assert_close(v1, v0, rtol=1e-13, atol=1e-13)


def _zbl_dimer(model, a, b, r):
    """The ZBL energy (eV, with ZBL's own switch) of an a-b dimer at r."""
    rij = torch.tensor([[r, 0.0, 0.0], [-r, 0.0, 0.0]], dtype=F64)
    types = torch.tensor([TYPES.index(a), TYPES.index(b)])
    return float(model.zbl_pair(types, torch.tensor([0, 1]), torch.tensor([1, 0]), rij, need_grad=False)[0].sum())


@pytest.mark.parametrize("name", list(VARIANTS))
def test_dimer_below_the_window_is_frozen_plus_zbl(name, tmp_path):
    """Below r_out - w a dimer's energy is the network's at r_out - w/2 (that of the same weights without the
    takeover) plus ZBL; above r_out the network follows r."""
    m = _model(**ZBL, **VARIANTS[name], zbl_takeover=[0.5, 0.6])
    base = _model(**ZBL, **VARIANTS[name])
    (tmp_path / "base").mkdir()
    ef, _ = _calc(m, tmp_path)
    ef0, _ = _calc(base, tmp_path / "base")
    for a, b in (("Cr", "Co"), ("Ni", "Ni")):
        s = RAD[a] + RAD[b]
        r_sat = 0.575 * s                                           # r_out - w/2, w = 0.05 s
        e_sat = ef0(a + b, r_sat)[0] - _zbl_dimer(base, a, b, r_sat)
        for r in (0.15 * s, 0.35 * s, 0.5 * s, 0.55 * s):
            e, _ = ef(a + b, r)
            assert e == pytest.approx(e_sat + _zbl_dimer(m, a, b, r), rel=1e-10, abs=1e-9), (a, b, r)
        r = 0.65 * s
        assert ef(a + b, r)[0] == ef0(a + b, r)[0]


@pytest.mark.parametrize("name", list(VARIANTS))
@pytest.mark.parametrize("x", [0.45, 0.53, 0.552, 0.565, 0.58, 0.598, 0.65])
def test_forces_are_the_energy_gradient(name, x, tmp_path):
    """A trimer whose Cr-Co pair crosses the window (r_eff saturates from 0.55 down, follows r from 0.6 on);
    the third atom keeps angles that change with the pair's direction."""
    m = _model(**ZBL, **VARIANTS[name], zbl_takeover=[0.5, 0.6])
    ef, u = _calc(m, tmp_path)
    r = x * (RAD["Cr"] + RAD["Co"])

    def pos(rr):
        return [[0, 0, 0], list(rr * u), [0.4, 2.1, 0.7]]
    e, f = ef("CrCoNi", positions=pos(r))
    h = 1e-5
    d = (ef("CrCoNi", positions=pos(r + h))[0] - ef("CrCoNi", positions=pos(r - h))[0]) / (2 * h)
    assert float(np.dot(f[1], u)) == pytest.approx(-d, rel=1e-6, abs=1e-7)
    np.testing.assert_allclose(f.sum(0), 0.0, atol=1e-9)


def test_zbl_window_tables():
    m = _model(**ZBL, zbl_takeover=[0.5, 0.6], zbl_takeover_pairs={"Ni-Cr": [1.2, 1.5]})
    for a in TYPES:
        for b in TYPES:
            i, j = TYPES.index(a), TYPES.index(b)
            s = RAD[a] + RAD[b]
            r_in, r_out = (1.2, 1.5) if {a, b} == {"Cr", "Ni"} else (0.5 * s, 0.6 * s)
            assert m.takeover_rin_pair[i, j].item() == pytest.approx(r_in)
            assert m.takeover_rout_pair[i, j].item() == pytest.approx(r_out)
            # ZBL's own window (the takeover leaves ZBL alone)
            assert m.zbl_rc_inner_pair[i, j].item() == 0.0
            assert m.zbl_rc_outer_pair[i, j].item() == pytest.approx(min(0.7 * s, 2.5))
    # Cr-Ni [1.2, 1.5]: w = 0.15, r_eff = 1.425 up to 1.35, 1.5 - 0.15 q(1/2) at 1.425, r from 1.5 on
    r = torch.tensor([1.1, 1.2, 1.35, 1.425, 1.5, 1.7], dtype=F64)
    re = takeover.clamp(r, torch.tensor([0, 2]), torch.zeros(6, dtype=torch.long), torch.ones(6, dtype=torch.long),
                        m.takeover_rin_pair, m.takeover_rout_pair)
    assert re.tolist() == pytest.approx([1.425, 1.425, 1.425, 1.5 - 0.15 * 0.40625, 1.5, 1.7], abs=1e-14)


def test_clamp_shape():
    """r_eff = r from r_out on (bitwise), C² there (slope 1, curvature 0 from below), constant from r_out - w
    down with slope and curvature 0, monotone between."""
    lo, hi = torch.tensor([[1.0]], dtype=F64), torch.tensor([[1.4]], dtype=F64)
    w = 0.2

    def re(x):
        x = torch.as_tensor(x, dtype=F64).reshape(-1)
        z = torch.zeros(x.shape[0], dtype=torch.long)
        return takeover.clamp(x, torch.tensor([0]), z, z, lo, hi)
    r = torch.linspace(0.5, 2.0, 1501, dtype=F64)
    v = re(r)
    assert torch.equal(v[r >= 1.4], r[r >= 1.4])
    torch.testing.assert_close(v[r <= 1.2], torch.full_like(v[r <= 1.2], 1.3), rtol=0, atol=1e-15)
    assert torch.all(torch.diff(v) >= 0)
    h = 1e-5                                    # (the third derivative jumps: d2 ~ 6 h / w² there)
    for x, slope in ((1.4 - 1e-9, 1.0), (1.2, 0.0)):
        d1 = float(re(x + h) - re(x - h)) / (2 * h)
        d2 = float(re(x + h) - 2 * re(x) + re(x - h)) / (h * h)
        assert d1 == pytest.approx(slope, abs=1e-6) and abs(d2) < 1e-3, (x, d1, d2)
    assert float(re(1.3)) == pytest.approx(1.4 - w * (0.5 - 0.125 + 0.03125))


def test_zbl_untouched_by_the_takeover():
    """ZBL (energy and gradient) is that of the model without the takeover at every distance."""
    m, base = _model(zbl_takeover=[0.5, 0.6], **ZBL), _model(**ZBL)
    r = torch.linspace(0.2, 3.0, 57, dtype=F64)
    rij = torch.stack([r, torch.zeros_like(r), torch.zeros_like(r)], -1)
    for ta, tb in ((0, 1), (2, 2)):
        types = torch.tensor([ta, tb])
        pi, pj = torch.zeros(len(r), dtype=torch.long), torch.ones(len(r), dtype=torch.long)
        e, g = m.zbl_pair(types, pi, pj, rij)
        e0, g0 = base.zbl_pair(types, pi, pj, rij)
        assert torch.equal(e, e0) and torch.equal(g, g0)


def test_checkpoint_keeps_the_windows(tmp_path):
    m = _model(**ZBL, **VARIANTS["mp"], zbl_takeover=[0.5, 0.6], zbl_takeover_pairs={"Co-Co": [1.1, 1.3]})
    save_checkpoint(str(tmp_path / "m.pt"), m, {})
    m2 = load_model(str(tmp_path / "m.pt"), dtype=F64)
    assert m2.cfg.zbl_takeover == [0.5, 0.6] and m2.cfg.zbl_takeover_pairs == {"Co-Co": [1.1, 1.3]}
    for name in ("takeover_rin_pair", "takeover_rout_pair", "zbl_rc_inner_pair", "zbl_rc_outer_pair"):
        assert torch.equal(getattr(m, name), getattr(m2, name))
    assert torch.equal(m.mp.takeover_rout_pair, m2.mp.takeover_rout_pair)


@pytest.mark.parametrize("kw, match", [
    (dict(zbl_takeover=[0.5, 0.6]), "needs zbl"),
    (dict(**ZBL, zbl_takeover_pairs={"Cr-Ni": [1.0, 1.2]}), "needs zbl_takeover"),
    (dict(**ZBL, zbl_takeover=[0.6, 0.5]), "x_in < x_out"),
    (dict(**ZBL, zbl_takeover=[0.5]), "x_in < x_out"),
    (dict(**ZBL, zbl_takeover=[0.5, 0.6], zbl_takeover_pairs={"Cr-Fe": [1.0, 1.2]}), "two elements"),
    (dict(**ZBL, zbl_takeover=[0.5, 0.6], zbl_takeover_pairs={"Cr-Ni": [1.2, 1.2]}), "r_in < r_out"),
    (dict(**ZBL, zbl_takeover=[0.5, 0.6], zbl_takeover_pairs={"Cr-Ni": [1, 2], "Ni-Cr": [1, 2]}), "twice"),
])
def test_bad_keys_are_refused(kw, match):
    with pytest.raises(ValueError, match=match):
        _model(**kw)


def test_lammps_file_holds_the_windows(tmp_path):
    """The model file carries the windows ([a][b]: r_in, r_out) and ZBL's own window; an element subset keeps its
    pairs' windows (tests/test_export*.py compare the file's energies with the model's)."""
    from mirap.export import export_mirap, read_mirap, select_elements
    m = _model(**ZBL, zbl_takeover=[0.5, 0.6], zbl_takeover_pairs={"Ni-Cr": [1.2, 1.5]})
    export_mirap(m, str(tmp_path / "m.txt"))
    f = read_mirap(str(tmp_path / "m.txt"))
    w = np.stack([m.takeover_rin_pair.numpy(), m.takeover_rout_pair.numpy()], -1)
    np.testing.assert_allclose(f["takeover"], w, rtol=1e-15)          # (the windows fit in the file's 11 digits)
    assert (f["zbl"][:, :, 2] == 0).all()                            # ZBL's own window: r_in 0 (typewise)
    sub = select_elements(f, ["Ni", "Cr"])
    assert sub["takeover"][0, 1].tolist() == [1.2, 1.5] and sub["takeover"][1, 1, 0] == w[0, 0, 0]
    export_mirap(_model(**ZBL), str(tmp_path / "plain.txt"))
    assert "takeover" not in open(tmp_path / "plain.txt").read()


def _reference_histogram(path):
    """The pair-distance histogram of the frames of an xyz file with ASE's neighbour list (each pair once, within
    the radial cutoff 5 Å)."""
    from ase.io import read
    from ase.neighborlist import neighbor_list
    T, hist = TYPES, {}
    for at in read(path, index=":"):
        i, j, d = neighbor_list("ijd", at, 5.0)
        s = at.get_chemical_symbols()
        for a, b, r in zip(i, j, d):
            if a > b:
                continue
            ea, eb = sorted((s[a], s[b]), key=T.index)
            x = r / (RAD[ea] + RAD[eb])
            if x < takeover.X_MAX:
                hist.setdefault(f"{ea}-{eb}", [0] * takeover.N_BINS)[int(x * 100)] += 1
    return hist


def test_auto_windows_from_the_training_data(tmp_path):
    """zbl_takeover = "auto": the trainer derives the windows from the training frames before it builds the
    model (the same as the offline tool), keeps a listed pair's window, and the checkpoint and input_full.toml
    hold the windows; the cap of 3 elements is 1.0."""
    from mirap.train import TrainConfig, load_model, train
    data = str(Path(__file__).parent / "data" / "CrCoNi_train.xyz")
    cfg = _cfg(**ZBL, zbl_takeover="auto", zbl_takeover_pairs={"Co-Ni": [1.0, 1.1]})
    tc = TrainConfig(train_xyz=data, valid_xyz=data, out_dir=str(tmp_path), epochs=1, batch_size=4,
                     device="cpu", dtype="float64")
    train(cfg, tc, log=lambda *a: None)
    m = load_model(str(tmp_path / "mirap_final.pt"), dtype=F64)
    want = takeover.windows(_reference_histogram(data), TYPES, takeover.DEFAULT, 1.0, 0.1, rc=5.0)
    want.pop("Co-Ni", None)
    want["Co-Ni"] = [1.0, 1.1]
    assert m.cfg.zbl_takeover == [0.5, 0.6] and m.cfg.zbl_takeover_cap == 1.0
    assert len(want) > 1 and m.cfg.zbl_takeover_pairs == want
    full = open(tmp_path / "input_full.toml").read()
    assert "zbl_takeover = [0.5, 0.6]" in full and 'zbl_takeover = "auto"' not in full
    i, j = TYPES.index("Co"), TYPES.index("Ni")
    assert m.takeover_rout_pair[i, j].item() == 1.1


@pytest.mark.parametrize("pairs", [None, {"Ni-Co": [1.0, 1.1]}])
def test_a_run_with_auto_windows_resumes_with_the_same_input(tmp_path, pairs):
    """The input still says "auto" and the checkpoint holds the windows: the run goes on with them, to the model of
    the run without a stop. Settings that this checkpoint cannot come from are refused, and so is "auto" with
    init_from."""
    from mirap.train import TrainConfig, train
    data = str(Path(__file__).parent / "data" / "CrCoNi_train.xyz")
    cfg = _cfg(**ZBL, zbl_takeover="auto", zbl_takeover_pairs=pairs)
    keys = dict(train_xyz=data, valid_xyz=data, epochs=2, batch_size=4, device="cpu", dtype="float64")
    train(cfg, TrainConfig(**keys, out_dir=str(tmp_path / "whole")), log=lambda *a: None)
    lines, cut = [], dict(keys, out_dir=str(tmp_path / "cut"), resume=True)
    train(cfg, TrainConfig(**cut, max_hours=1e-9), log=lambda *a: None)
    train(cfg, TrainConfig(**cut), log=lambda *a: lines.append(" ".join(map(str, a))))
    assert any(m.startswith("resume ") and "after epoch 1 of 2" in m for m in lines)
    whole, resumed = (load_model(str(tmp_path / d / "mirap_final.pt"), dtype=F64) for d in ("whole", "cut"))
    assert resumed.cfg == whole.cfg and resumed.cfg.zbl_takeover == [0.5, 0.6]
    for (name, a), (_, b) in zip(whole.state_dict().items(), resumed.state_dict().items()):
        assert torch.equal(a, b), name
    for other in (dict(zbl_takeover="auto", zbl_takeover_cap=0.7), dict(zbl_takeover=[0.4, 0.6]), dict(),
                  dict(zbl_takeover="auto", zbl_takeover_pairs={"Co-Ni": [0.9, 1.1]})):
        with pytest.raises(ValueError, match="resume .*differs.*zbl_takeover"):
            train(_cfg(**ZBL, **other), TrainConfig(**cut), log=lambda *a: None)
    init = dict(keys, out_dir=str(tmp_path / "new"), init_from=str(tmp_path / "whole" / "mirap_final.pt"))
    with pytest.raises(ValueError, match="init_from .*differs.*zbl_takeover"):
        train(cfg, TrainConfig(**init), log=lambda *a: None)


def test_off_in_the_presets_and_auto_without_data():
    """The presets leave the takeover off, the input turns it on, and a stored window stays; a model built from
    "auto" without data has the default window on every pair and keeps "auto" in its configuration."""
    from mirap.presets import PRESETS, expand
    base = {"type_names": TYPES, "cutoff_radial": 5.0, "cutoff_angular": 4.0}
    for name in ("S", "M", "L", "XL", "X"):
        assert "zbl_takeover" not in PRESETS[name]
        assert MIRAPConfig.from_dict({"preset": name, **base}).zbl_takeover is None
    assert "zbl_typewise_factor" not in expand({"preset": "M", "zbl": False})
    assert MIRAPConfig.from_dict({"preset": "S", **base, "zbl_takeover": False}).zbl_takeover is None
    assert MIRAPConfig.from_dict({"preset": "S", **base, "zbl_takeover": "auto"}).zbl_takeover == "auto"
    # a checkpoint stores the resolved windows, whatever the preset's default
    pairs = {"Co-Ni": [1.4, 1.7]}
    c = MIRAPConfig.from_dict({"preset": "S", **base, "zbl_takeover": [0.5, 0.6], "zbl_takeover_pairs": pairs})
    assert c.zbl_takeover == [0.5, 0.6] and c.zbl_takeover_pairs == pairs
    m = _model(**ZBL, zbl_takeover="auto")
    s = RAD["Cr"] + RAD["Ni"]
    assert m.cfg.zbl_takeover == "auto"
    assert m.takeover_rin_pair[0, 2].item() == pytest.approx(0.5 * s)
    assert m.takeover_rout_pair[0, 2].item() == pytest.approx(0.6 * s)
    with pytest.raises(ValueError, match="auto"):
        _model(**ZBL, zbl_takeover="data")
    with pytest.raises(ValueError, match="zbl_takeover_cap"):
        _model(**ZBL, zbl_takeover_cap=0.6)
    assert takeover.auto_cap(TYPES, None) == 1.0 and takeover.auto_cap(["H"] * 21, None) == 0.6


def test_windows_from_a_histogram():
    def hist(edge_bin, n=50):
        h = [0] * 100
        h[edge_bin] = n
        h[90] = 1000
        return h
    data = {"Cr-Co": hist(45), "Co-Co": hist(70), "Cr-Ni": hist(30, n=5), "Ni-Ni": hist(10), "Cr-Fe": hist(40)}
    w = takeover.windows(data, TYPES, default=(0.5, 0.6), x_cap=0.6, x_width=0.1)
    s = {k: RAD[k.split("-")[0]] + RAD[k.split("-")[1]] for k in data if "Fe" not in k}
    # Cr-Co: edge 0.45; Co-Co: capped at 0.6 = the default (not listed); Cr-Ni: 5 pairs below 0.3 (fewer than 10)
    # move the edge to 0.9, capped; Ni-Ni: edge 0.1 raised to the floor 0.2 + 0.1; Cr-Fe: Fe is not a type
    assert set(w) == {"Cr-Co", "Ni-Ni"}
    assert w["Cr-Co"] == pytest.approx([0.35 * s["Cr-Co"], 0.45 * s["Cr-Co"]], abs=1e-4)
    assert w["Ni-Ni"] == pytest.approx([0.2 * s["Ni-Ni"], 0.3 * s["Ni-Ni"]], abs=1e-4)
    w = takeover.windows(data, TYPES, default=(0.5, 0.6), x_cap=1.0, x_width=0.1)
    assert w["Co-Co"] == pytest.approx([0.6 * s["Co-Co"], 0.7 * s["Co-Co"]], abs=1e-4)


def test_windows_of_pairs_without_bonding_data():
    """With the radial cutoff and a histogram beyond x = 1: a pair whose data begin at x >= 1 is frozen at its data
    edge (at most the cutoff), a pair with too few pairs and a pair the histogram does not hold at the cutoff (the
    network does not see them); pairs with data at bonding distances as before."""
    def hist(edge_bin, n=50):
        h = [0] * takeover.N_BINS
        h[edge_bin] = n
        return h
    data = {"Cr-Co": hist(45), "Co-Co": hist(130), "Cr-Ni": hist(300, n=5), "Ni-Ni": hist(170), "Cr-Cr": hist(80)}
    s = {f"{a}-{b}": RAD[a] + RAD[b] for a in TYPES for b in TYPES}
    w = takeover.windows(data, TYPES, default=(0.5, 0.6), x_cap=0.6, x_width=0.1, rc=4.0)
    assert w["Cr-Co"] == pytest.approx([0.35 * s["Cr-Co"], 0.45 * s["Cr-Co"]], abs=1e-4)   # bonding data
    assert "Cr-Cr" not in w                                                                 # capped: the default
    assert w["Co-Co"] == pytest.approx([1.2 * s["Co-Co"], 1.3 * s["Co-Co"]], abs=1e-4)     # contacts only
    assert w["Ni-Ni"] == pytest.approx([4.0 - 0.1 * s["Ni-Ni"], 4.0], abs=1e-4)            # 1.7 s beyond rc
    assert w["Cr-Ni"] == pytest.approx([4.0 - 0.1 * s["Cr-Ni"], 4.0], abs=1e-4)            # 5 pairs: no data
    assert w["Co-Ni"] == pytest.approx([4.0 - 0.1 * s["Co-Ni"], 4.0], abs=1e-4)            # not in the data
    # without the cutoff, or with a histogram over x < 1 only: as before (the default for these pairs)
    assert set(takeover.windows(data, TYPES, (0.5, 0.6), 0.6, 0.1)) == {"Cr-Co"}
    short = {k: v[:100] for k, v in data.items()}
    assert set(takeover.windows(short, TYPES, (0.5, 0.6), 0.6, 0.1, rc=4.0)) == {"Cr-Co"}
    # a model takes such windows: the Ni-Ni r_out is 4.0
    m = _model(**ZBL, zbl_takeover=[0.5, 0.6], zbl_takeover_pairs=w)
    assert m.takeover_rout_pair[2, 2].item() == pytest.approx(4.0)
