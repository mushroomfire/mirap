# Copyright 2025 Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""The run report (mirap/report.py: provenance, system and model lines, units),
the parity plots (mirap/plot.py) and the extrapolation grade (mirap/extrapolation.py:
the MaxVol internals, the build and selection options, invalid files and arguments)."""

import os
import subprocess
import types

import numpy as np
import pytest
import torch

from mirap import extrapolation as mext
from mirap import report
from mirap.common.data import read_xyz
from mirap.model import MIRAPConfig, MIRAPModel
from mirap.train import save_checkpoint
from test_extrapolation import BASE, DATA, calibrated, rotated, write_xyz

F64 = torch.float64
quiet = dict(dtype="float64", log=lambda s: None)


# ---------------------------------------------------------------------------
# report
# ---------------------------------------------------------------------------

def fake_git(monkeypatch, head="3ce04f5\n", status="", code=0):
    def run(cmd, **kw):
        out = head if "rev-parse" in cmd else status
        return subprocess.CompletedProcess(cmd, code, stdout=out, stderr="")
    monkeypatch.setattr(report.subprocess, "run", run)


def test_git_commit_marks_local_changes(monkeypatch):
    fake_git(monkeypatch)
    assert report.git_commit() == "3ce04f5"
    fake_git(monkeypatch, status=" M mirap/model.py\n")
    assert report.git_commit() == "3ce04f5+"


def test_git_commit_falls_back_to_the_commit_file(monkeypatch, tmp_path):
    """Without a git checkout the COMMIT file next to the package is read (blank: none)."""
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    monkeypatch.setattr(report, "__file__", str(pkg / "report.py"))
    fake_git(monkeypatch, code=128)
    assert report.git_commit() is None
    (tmp_path / "COMMIT").write_text("  abc1234\n")
    assert report.git_commit() == "abc1234"
    (tmp_path / "COMMIT").write_text("\n")
    assert report.git_commit() is None

    def no_git(*a, **kw):
        raise FileNotFoundError("git")
    monkeypatch.setattr(report.subprocess, "run", no_git)
    (tmp_path / "COMMIT").write_text("def5678")
    assert report.git_commit() == "def5678"


def test_run_meta_and_banner_carry_version_and_commit(monkeypatch):
    fake_git(monkeypatch)
    meta = report.run_meta()
    assert set(meta) == {"mirap", "commit", "torch", "date"}
    assert meta["commit"] == "3ce04f5" and meta["torch"] == torch.__version__
    assert meta["mirap"] == report.version()
    text = "\n".join(report.banner_lines())
    assert f"version {report.version()} (3ce04f5)" in text
    fake_git(monkeypatch, code=1)
    monkeypatch.setattr(report, "__file__", "/nonexistent/pkg/report.py")
    assert f"version {report.version()}\n" in "\n".join(report.banner_lines()) + "\n"


def test_rel_keeps_paths_below_the_working_directory_relative(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    assert report.rel(str(tmp_path / "run" / "x.pt")) == os.path.join("run", "x.pt")
    outside = str(tmp_path.parent / "other.pt")
    assert report.rel(outside) == outside

    def other_drive(path):
        raise ValueError("path is on mount 'C:', start on mount 'D:'")
    monkeypatch.setattr(report.os.path, "relpath", other_drive)
    assert report.rel("/a/b") == "/a/b"


def test_number_and_time_formats():
    assert report.n(1234567.0) == "1,234,567" and report.n(12) == "12"
    assert report.hms(3725.4) == "1:02:05" and report.hms(59.6) == "0:01:00"
    assert report.duration(12.34) == "12.3 s" and report.duration(125) == "0:02:05"
    m = {"E_mae": 1.234, "F_mae": 20.26, "S_mae": 0.0125}
    assert report.metrics_line(m) == "MAE E 1.23 meV/atom · F 20.3 meV/Å · S 0.0125 GPa"


def test_system_line_cpu_and_compiled():
    cpu = torch.device("cpu")
    assert report.system_line(cpu, torch.float32, 7, 1, True, "eager").endswith(
        "1 × cpu · float32 · eager · seed 7")
    line = report.system_line(cpu, torch.float64, 3, 2, False, "inductor")
    assert "2 × cpu · float64 · compiled (inductor) · seed 3" in line and "TF32" not in line


def test_system_line_cuda_reports_device_and_tf32(monkeypatch):
    props = types.SimpleNamespace(name="Fake GPU", total_memory=16 * 2 ** 30, major=9)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda d: props)
    monkeypatch.setattr(torch.version, "hip", None)
    cuda = torch.device("cuda")
    on = report.system_line(cuda, torch.float32, 1, 4, True, "eager")
    off = report.system_line(cuda, torch.float32, 1, 4, False, "eager")
    assert "4 × Fake GPU (16 GiB) · float32 (TF32 matmul)" in on
    assert "float32 (no TF32)" in off
    assert "TF32" not in report.system_line(cuda, torch.float64, 1, 1, True, "eager")
    props.major = 7                                         # a V100: no TF32 in hardware
    assert "float32 (no TF32)" in report.system_line(cuda, torch.float32, 1, 1, True, "eager")


def test_memory_gib_is_none_off_cuda_and_peak_on_cuda(monkeypatch):
    assert report.memory_gib(torch.device("cpu")) is None
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda d: 3 * 2 ** 30)
    assert report.memory_gib(torch.device("cuda")) == 3.0


def zbl_cfg(**kw):
    base = dict(zbl=None, zbl_pairs=None, zbl_typewise_factor=None, zbl_takeover=None,
                zbl_takeover_pairs=None)
    return types.SimpleNamespace(**{**base, **kw})


@pytest.mark.parametrize("kw,expect", [
    ({}, None),
    (dict(zbl=2.0), "ZBL r_in 1 Å, r_out 2 Å"),
    (dict(zbl=2.5, zbl_typewise_factor=0.8), "ZBL typewise, r_out = min(0.8 (R_a + R_b), 2.5 Å), r_in = 0"),
    (dict(zbl_pairs={"Cr-Co": [1.0, 2.0]}), "ZBL listed pairs only · 1 pair windows"),
    (dict(zbl=2.0, zbl_takeover="auto"), "ZBL r_in 1 Å, r_out 2 Å · takeover auto"),
    (dict(zbl=2.0, zbl_takeover=[0.5, 0.7]), "ZBL r_in 1 Å, r_out 2 Å · takeover below 0.5–0.7 (R_a + R_b)"),
    (dict(zbl=2.0, zbl_takeover=[0.5, 0.7], zbl_takeover_pairs={"Cr-Co": [1.0, 1.5]}),
     "ZBL r_in 1 Å, r_out 2 Å · takeover below 0.5–0.7 (R_a + R_b), 1 pairs from the data"),
])
def test_zbl_description(kw, expect):
    assert report._zbl(zbl_cfg(**kw)) == expect


def test_model_lines_describe_the_local_model_with_per_element_cutoffs_and_zbl():
    cfg = MIRAPConfig(**{**BASE, "cutoff_radial_per_type": [5.0, 4.6, 4.8],
                         "cutoff_angular_per_type": [4.0, 3.6, 3.8], "zbl": 2.0, "mole_experts": 3,
                         "neurons": [16, 12]})
    model = MIRAPModel(cfg, dtype=F64)
    lines = report.model_lines(model, n_muon=1000, n_adam=234, frozen=2)
    assert lines[0].startswith("model   3 elements · local layer rc per element 4.6–5 / 3.6–4 Å · widths [8, 4, 3]")
    assert lines[0].endswith(f"D {model.dim}")
    assert lines[1] == "        fitting net [16, 12] · MoLE 3 experts"
    assert lines[-2] == "        ZBL r_in 1 Å, r_out 2 Å"
    assert lines[-1] == "        1,234 parameters (Muon 1,000 · AdamW 234) · 2 tensors frozen"
    assert len(lines) == 4


def test_model_lines_describe_message_layers_and_the_x_network():
    mp = MIRAPModel(MIRAPConfig(**BASE, mp=dict(channels=8, l_max=1, widths=[8, 4], probe_ranks=[2], hidden=8,
                                                 n_basis=6)), dtype=F64)
    lines = report.model_lines(mp, 10, 5, 0)
    assert lines[0].startswith("model   3 elements · local layer rc 5 / 4 Å")
    assert lines[2].startswith("        1 message layer: 8 channels, l_max 1, ") and lines[2].endswith(" Å")
    assert "frozen" not in lines[-1]
    xm = MIRAPModel(MIRAPConfig(**BASE, xnet=dict(channels=8, l_max=1, layers=1, radial_hidden=8, type_dim=4,
                                                   heads=2, ffn_mult=2, cutoff=3.5)), dtype=F64)
    x = [l for l in report.model_lines(xm, 10, 5, 0) if "MIRAP-X" in l]
    assert x == ["        MIRAP-X 8 channels · l_max 1 · m_max " + x[0].split("m_max ")[1]]
    assert "1 layers · 2 heads · rc 3.5 Å" in x[0]
    one = MIRAPModel(MIRAPConfig(**{**BASE, "type_names": ["Cu"]}), dtype=F64)
    assert report.model_lines(one, 1, 1, 0)[0].startswith("model   1 element ·")


# ---------------------------------------------------------------------------
# plot
# ---------------------------------------------------------------------------

def write_prediction(path, n_frames=6, n_atoms=4, offset=0.01, lost=()):
    """A mirap.predict file whose predictions are the reference plus a constant
    offset (energy eV/atom, force eV/Å, stress GPa); ``lost`` frames lack the stress label."""
    rng = np.random.default_rng(0)
    e = rng.normal(size=(n_frames, 1))
    f = rng.normal(size=(n_frames * n_atoms, 3))
    s = rng.normal(size=(n_frames, 9))
    s_ref = s.copy()
    s_ref[list(lost)] = np.nan
    np.savez(path, energy=np.hstack([e, e + offset]), force=np.hstack([f, f + offset]),
             stress=np.hstack([s_ref, s + offset]), natoms=np.full(n_frames, n_atoms))
    return e, f


def test_plot_load_drops_frames_without_the_label(tmp_path):
    from mirap import plot as mplot
    write_prediction(tmp_path / "a.npz", lost=(1, 4))
    r, p = mplot.load(str(tmp_path / "a.npz"), "stress")
    assert r.shape == p.shape == (4 * 9,) and not np.isnan(r).any()
    np.testing.assert_allclose(p - r, 0.01)
    r, p = mplot.load(str(tmp_path / "a.npz"), "force")
    assert r.shape == (24 * 3,)


def test_parity_legend_reports_rmse_in_the_panel_units_and_names_the_sets(tmp_path):
    pytest.importorskip("matplotlib")
    import matplotlib
    matplotlib.use("Agg")
    from mirap import plot as mplot
    write_prediction(tmp_path / "train.npz", offset=0.01)
    write_prediction(tmp_path / "valid.npz", offset=0.03, lost=(0, 1, 2, 3, 4, 5))
    fig = mplot.parity([str(tmp_path / "train.npz"), str(tmp_path / "valid.npz")], label="Model", title="CrCoNi")
    texts = [[t.get_text() for t in ax.get_legend().get_texts()] for ax in fig.axes]
    assert texts[0] == ["train: RMSE 10 meV/atom", "valid: RMSE 30 meV/atom"]
    assert texts[1] == [r"train: RMSE 10 meV/$\mathrm{\AA}$", r"valid: RMSE 30 meV/$\mathrm{\AA}$"]
    assert texts[2] == ["train: RMSE 0.01 GPa"]          # the second set has no stress labels at all
    assert fig.axes[0].get_ylabel().startswith("Model energy") and fig.axes[0].get_xlabel().startswith("DFT")
    assert fig._suptitle.get_text() == "CrCoNi"
    lo, hi = fig.axes[1].get_xlim()
    assert lo < hi and fig.axes[1].get_ylim() == (lo, hi)


def test_parity_density_cli_writes_the_figure(tmp_path, capsys):
    pytest.importorskip("matplotlib")
    import matplotlib
    matplotlib.use("Agg")
    from mirap import plot as mplot
    write_prediction(tmp_path / "set.npz")
    out = tmp_path / "d.png"
    assert mplot.main([str(tmp_path / "set.npz"), "--density", "--out", str(out), "--title", "t"]) == 0
    assert out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n" and f"wrote {out}" in capsys.readouterr().out


def test_loss_out_cli_draws_the_learning_curves(tmp_path, monkeypatch, capsys):
    pytest.importorskip("matplotlib")
    import matplotlib
    matplotlib.use("Agg")
    from mirap import plot as mplot
    from mirap.train import loss_out_header, loss_out_row
    path = tmp_path / "loss.out"
    with open(path, "w") as f:
        f.write(loss_out_header())
        for epoch in (5, 10, 15):
            m = {"E_mae": 10.0 / epoch, "F_mae": 100.0 / epoch, "S_mae": 1.0 / epoch}
            f.write(loss_out_row(epoch, 1e-3, 5.0 / epoch, m, m, 1.0))
    fig = mplot.curves(str(path), title="run")
    assert [ax.get_ylabel() for ax in fig.axes][:2] == ["loss", "E MAE (meV/atom)"]
    assert [len(ax.lines) for ax in fig.axes] == [1, 2, 2, 2]
    np.testing.assert_allclose(fig.axes[2].lines[1].get_ydata(), [20, 10, 100 / 15], rtol=1e-4)
    monkeypatch.chdir(tmp_path)
    assert mplot.main([str(path)]) == 0                   # the default name of a loss.out's figure
    assert (tmp_path / "loss.png").exists() and "wrote loss.png" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        mplot.main([str(path), str(path)])


# ---------------------------------------------------------------------------
# extrapolation
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def train_frames():
    return read_xyz(DATA)


@pytest.fixture(scope="module")
def files(tmp_path_factory, train_frames):
    d = tmp_path_factory.mktemp("extra")
    model = str(d / "model.pt")
    save_checkpoint(model, calibrated(train_frames, mole_experts=2, neurons=[16, 12]))
    aset = str(d / "active_set.pt")
    mext.build_active_set(model, DATA, aset, **quiet)
    return model, aset


def pressed(frames, factors):
    return [{**f, "positions": f["positions"] * s, "cell": f["cell"] * s} for f, s in zip(frames, factors)]


def test_grades_separate_training_from_distorted_structures(tmp_path, files, train_frames):
    model, aset = files
    pool = str(tmp_path / "pool.xyz")
    write_xyz(pool, train_frames[:3] + pressed(train_frames[:3], (0.8, 0.85, 0.9)))
    g = mext.compute_gamma(model, aset, pool, output_file=str(tmp_path / "g.npz"), **quiet)
    assert (g["grade"][:3] <= 1.0 + 1e-6).all()
    assert (g["grade"][3:] > 1.5).all()
    saved = np.load(tmp_path / "g.npz")
    for k in g:
        np.testing.assert_array_equal(saved[k], g[k])
    assert (g["natoms"] == [f["natoms"] for f in train_frames[:3] * 2]).all()


def test_active_set_file_checks(tmp_path, files):
    model, _ = files
    junk = str(tmp_path / "junk.pt")
    torch.save({"format": "something-else"}, junk)
    with pytest.raises(ValueError, match="junk.pt is not a MIRAP active set"):
        mext.compute_gamma(model, junk, DATA, **quiet)


def test_mps_is_refused_for_the_float64_active_set(monkeypatch, files):
    import mirap.train as mtrain
    monkeypatch.setattr(mtrain, "resolve_device", lambda d: torch.device("mps"))
    with pytest.raises(ValueError, match="float64, which MPS does not support"):
        mext.build_active_set(files[0], DATA, None, device="mps", **quiet)


def test_unconverged_build_reports_the_final_check_and_roundtrips(tmp_path, files, capsys):
    """With no check passes the build still ends with one check of every training
    atom; the result is recorded in the active set."""
    model, _ = files
    lines = []
    out = str(tmp_path / "a.pt")
    a = mext.build_active_set(model, DATA, out, max_passes=0, dtype="float64", log=lines.append)
    assert any(l.startswith("  final check:") for l in lines) and not any("  check 1" in l for l in lines)
    assert a.meta["converged"] == (a.meta["train_gamma_max"] <= a.tol)
    assert a.meta["dtype"] == "float64" and a.meta["n_frames"] == 24
    again = mext.ActiveSet.load(out, a.model)
    for e, e2 in zip(a.elements, again.elements):
        assert e.r == e2.r and torch.equal(e.X, e2.X)


def test_host_cache_limit_does_not_change_the_active_set(monkeypatch, tmp_path, files):
    """Rows are recomputed in every pass when they exceed the host cache: same grades."""
    model, aset = files
    ref = mext.compute_gamma(model, aset, DATA, **quiet)
    monkeypatch.setattr(mext, "_CACHE_BYTES", 1)
    small = str(tmp_path / "small.pt")
    mext.build_active_set(model, DATA, small, **quiet)
    g = mext.compute_gamma(model, small, DATA, **quiet)
    assert g["gamma"].max() <= 1.01 + 1e-9
    np.testing.assert_allclose(g["gamma"], ref["gamma"], atol=0.05)


def test_maxvol_with_frequent_reinversion_matches_the_default():
    """Re-inverting the active matrix every other swap leaves the result the
    same to rounding, and Ainv stays the inverse."""
    torch.manual_seed(2)
    n, r = 200, 10
    x = torch.randn(n, r, dtype=F64) @ torch.diag(torch.logspace(0, -1.5, r, dtype=F64))
    src = torch.stack([torch.arange(n), torch.zeros(n, dtype=torch.long)], 1)
    res = []
    for every in (256, 2):
        e = mext._Element("X")
        e.V, e.scale = torch.eye(r, dtype=F64), torch.ones(r, dtype=F64)
        e.init_from_rows(x.clone(), src)
        swaps = e.maxvol(x.clone(), src.clone(), 1.01, reinvert_every=every)
        assert swaps > 2
        torch.testing.assert_close(e.Ainv, torch.linalg.inv(e.X), rtol=1e-8, atol=1e-8)
        res.append(abs(float(torch.linalg.det(e.X))))
    assert res[1] == pytest.approx(res[0], rel=1e-6)


def test_init_from_rows_drops_directions_the_rows_cannot_span():
    torch.manual_seed(3)
    r = 6
    x = torch.randn(40, r, dtype=F64)
    x[:, 4] = 1e-14 * x[:, 4]                                  # a direction the rows hardly reach
    src = torch.stack([torch.arange(40), torch.zeros(40, dtype=torch.long)], 1)
    e = mext._Element("X")
    e.V, e.scale = torch.eye(r, dtype=F64), torch.ones(r, dtype=F64)
    keep = e.init_from_rows(x.clone(), src)
    assert keep.tolist() == [True, True, True, True, False, True]
    assert e.V.shape == (r, 5) and e.r == 5


def test_new_directions_are_orthonormal_and_outside_the_subspace_and_earlier_directions():
    torch.manual_seed(4)
    e = mext._Element("X")
    e.V = torch.linalg.qr(torch.randn(8, 3, dtype=F64))[0]
    inside = torch.randn(10, 3, dtype=F64) @ e.V.T
    assert mext._new_directions(e, inside, None, 1.0) is None            # nothing outside the subspace
    out = torch.randn(10, 8, dtype=F64)
    W = mext._new_directions(e, out, None, 1e-6)
    assert W.shape[0] == 8 and W.shape[1] == 5                          # the 8 - 3 remaining directions
    torch.testing.assert_close(W.T @ W, torch.eye(W.shape[1], dtype=F64), atol=1e-10, rtol=0)
    assert float((e.V.T @ W).abs().max()) < 1e-10
    W2 = mext._new_directions(e, out, W[:, :2], 1e-6)
    assert W2.shape[1] == 3 and float((W[:, :2].T @ W2).abs().max()) < 1e-10
    assert mext._new_directions(e, out, W, 1e-6) is None                # everything already taken


def test_batches_split_by_atom_count_in_the_given_order():
    natoms = np.array([4, 4, 4, 4, 10])
    assert mext._batches([4, 0, 2, 1, 3], natoms, 9) == [[4], [0, 2], [1, 3]]
    assert mext._batches([0, 1, 2], natoms, 100) == [[0, 1, 2]]
    assert mext._batches([], natoms, 9) == []


def test_select_is_independent_of_batch_size_and_honours_max_frames(tmp_path, files, train_frames):
    model, aset = files
    new = pressed(train_frames[:4], (0.8, 0.85, 0.9, 0.75))
    pool = str(tmp_path / "pool.xyz")
    write_xyz(pool, new + train_frames[4:6])
    one = mext.select_structures(model, aset, pool, **quiet)
    split = mext.select_structures(model, aset, pool, batch_atoms=1, **quiet)
    np.testing.assert_array_equal(split["index"], one["index"])
    np.testing.assert_allclose(split["grade_at_choice"], one["grade_at_choice"], rtol=1e-6)
    assert set(one["index"]) == {0, 1, 2, 3}
    # later frames grade lower once the earlier ones are in the active set
    assert (one["grade_at_choice"][1:] < one["grade"][one["index"][1:]]).all()
    assert (one["grade"][4:] <= 1.01 + 1e-9).all()
    first = mext.select_structures(model, aset, pool, max_frames=1, batch_atoms=1, **quiet)
    assert list(first["index"]) == [one["index"][0]]
    # the first frame taken is the one with the highest grade
    assert one["index"][0] == int(np.argmax(one["grade"]))


def test_select_refuses_xyz_output_for_array_directories(tmp_path, files):
    model, aset = files
    with pytest.raises(ValueError, match="array directory"):
        mext.select_structures(model, aset, str(tmp_path), output_xyz=str(tmp_path / "o.xyz"), **quiet)


def test_select_grade_window_limits_the_candidates(tmp_path, files, train_frames):
    model, aset = files
    pool = str(tmp_path / "pool.xyz")
    write_xyz(pool, pressed(train_frames[:3], (0.8, 0.85, 0.9)))
    g = mext.compute_gamma(model, aset, pool, **quiet)["grade"]
    top = float(g.max())
    cut = mext.select_structures(model, aset, pool, grade_max=top * 0.999, **quiet)
    assert int(np.argmax(g)) not in cut["index"]
    low = mext.select_structures(model, aset, pool, grade_min=top * 0.999, **quiet)
    assert list(low["index"]) == [int(np.argmax(g))]


def test_cli_grade_output_equals_the_python_api(tmp_path, files, train_frames):
    model, aset = files
    pool = str(tmp_path / "pool.xyz")
    write_xyz(pool, [rotated(train_frames[0])] + pressed(train_frames[1:2], (0.8,)))
    out = str(tmp_path / "g.npz")
    # on the CPU: a GPU sums the descriptors in another order from call to call
    assert mext.main(["grade", model, aset, pool, "--out", out, "--per-atom", "--device", "cpu"]) == 0
    got = np.load(out)
    ref = mext.compute_gamma(model, aset, pool, per_atom=True, device="cpu", log=lambda s: None)
    for k in ("gamma", "gamma_res", "grade", "natoms", "gamma_atoms"):
        np.testing.assert_allclose(got[k], ref[k], rtol=1e-4, atol=1e-5)
    assert got["grade"][1] > got["grade"][0]


def test_cli_select_writes_the_frames_the_api_chooses(tmp_path, files, train_frames):
    model, aset = files
    pool = str(tmp_path / "pool.xyz")
    write_xyz(pool, pressed(train_frames[:2], (0.8, 0.85)) + train_frames[2:3])
    out = str(tmp_path / "o.xyz")
    assert mext.main(["select", model, aset, pool, "--out", out, "--max-frames", "1"]) == 0
    ref = mext.select_structures(model, aset, pool, max_frames=1, log=lambda s: None)
    lines = open(pool).read().splitlines()
    n = train_frames[0]["natoms"] + 2
    k = int(ref["index"][0])
    assert open(out).read().splitlines() == lines[k * n:(k + 1) * n]


def test_cli_requires_a_command(files, capsys):
    with pytest.raises(SystemExit) as e:
        mext.main([])
    assert e.value.code == 2
