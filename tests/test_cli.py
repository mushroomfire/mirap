# Copyright 2025 Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""The ``mirap`` command (its listing of the tools and the dispatch to them)
and the command lines ``mirap predict | split | takeover | export_pt2 |
lammps_mliap``: what they write or print against the Python API, array
directories as input, the error messages of bad input, and the pieces of
the exporters that need no LAMMPS, GPU or compiler."""

import json
import sys
import tomllib
import types

import numpy as np
import pytest
import torch

from mirap import export_pt2, lammps_mliap, predict, split, takeover
from mirap.arraydata import write_xyz_frames
from mirap.common.data import read_xyz
from mirap.model import MIRAPConfig, MIRAPModel
from mirap.train import EFV, load_model, save_checkpoint
from test_lammps_mliap import Domain
from test_predict import CFG, DATA, TYPES, write_frames

F64 = torch.float64
CPU = torch.device("cpu")


def _model(**kw):
    torch.manual_seed(0)
    m = MIRAPModel(MIRAPConfig(**{**CFG, **kw}), dtype=F64)
    with torch.no_grad():
        m.w_out.normal_(0.0, 0.3)
        m.e_ref.copy_(torch.tensor([-3.1, -2.7, -2.2], dtype=F64))
    return m


@pytest.fixture(scope="module")
def model_file(tmp_path_factory):
    path = str(tmp_path_factory.mktemp("cli") / "m.pt")
    save_checkpoint(path, _model(), {})
    return path


@pytest.fixture(scope="module")
def mole_file(tmp_path_factory):
    path = str(tmp_path_factory.mktemp("cli_mole") / "mole.pt")
    save_checkpoint(path, _model(mole_experts=2), {})
    return path


# -- mirap predict ----------------------------------------------------------

@pytest.fixture(scope="module")
def xyz(tmp_path_factory):
    path = tmp_path_factory.mktemp("frames") / "f.xyz"
    write_frames(path, 4)
    return path


def test_predict_command_line_writes_what_the_api_returns(model_file, xyz, tmp_path, capsys):
    argv = [model_file, str(xyz), "--out", str(tmp_path), "--name", "val", "--dtype", "float64",
            "--device", "cpu", "--batch-atoms", "250"]
    assert predict.main(argv) == 0
    z = np.load(tmp_path / "val.npz")
    api = predict.predict(model_file, str(xyz), str(tmp_path / "api"), "val", "float64", 250, "cpu",
                          log=lambda *_: None)
    z2 = np.load(tmp_path / "api" / "val.npz")
    for k in predict.KEYS:
        np.testing.assert_array_equal(z[k], z2[k])
    meta = json.loads(str(z["meta"]))
    assert meta["set"] == "val" and meta["dtype"] == "float64" and meta["errors"] == api
    out = capsys.readouterr().out
    assert out.startswith("val: 4 frames") and "val.npz" in out


def test_predict_reads_the_energy_from_the_given_key(model_file, xyz, tmp_path):
    renamed = tmp_path / "renamed.xyz"
    renamed.write_text(xyz.read_text().replace(" energy=", " E_dft="))
    with pytest.raises(ValueError, match="no frame has the energy key 'energy'"):
        predict.main([model_file, str(renamed), "--out", str(tmp_path / "a"), "--dtype", "float64",
                      "--device", "cpu"])
    assert not (tmp_path / "a").exists()
    assert predict.main([model_file, str(renamed), "--out", str(tmp_path / "b"), "--energy-key", "E_dft",
                         "--dtype", "float64", "--device", "cpu"]) == 0
    a = np.load(tmp_path / "b" / "test.npz")
    predict.main([model_file, str(xyz), "--out", str(tmp_path / "c"), "--dtype", "float64", "--device", "cpu"])
    b = np.load(tmp_path / "c" / "test.npz")
    np.testing.assert_array_equal(a["energy"], b["energy"])


def test_predict_on_an_array_directory_equals_the_xyz(model_file, xyz, tmp_path):
    write_xyz_frames(read_xyz(str(xyz)), str(tmp_path / "arr"), TYPES, {})
    kw = dict(dtype="float64", batch_atoms=250, device="cpu", log=lambda *_: None)
    predict.predict(model_file, str(tmp_path / "arr"), str(tmp_path / "o"), "arr", **kw)
    predict.predict(model_file, str(xyz), str(tmp_path / "o"), "xyz", **kw)
    a, b = np.load(tmp_path / "o" / "arr.npz"), np.load(tmp_path / "o" / "xyz.npz")
    for k in ("energy", "force", "stress"):
        np.testing.assert_allclose(a[k], b[k], rtol=1e-5, atol=1e-5, equal_nan=True)
    assert list(a["natoms"]) == list(b["natoms"])


def test_frames_are_batched_in_order_by_atom_count(model_file, xyz):
    model = load_model(model_file, dtype=F64)
    n = [len(f["species"]) for f in read_xyz(str(xyz))]
    _, lists = predict.open_frames(str(xyz), model.cfg, CPU, F64, batch_atoms=2 * max(n))
    assert [i for b in lists for i in b] == list(range(len(n)))
    assert all(len(b) == 1 or sum(n[i] for i in b) <= 2 * max(n) for b in lists) and len(lists) > 1
    _, one = predict.open_frames(str(xyz), model.cfg, CPU, F64, batch_atoms=10 ** 6)
    assert one == [list(range(len(n)))]
    _, tiny = predict.open_frames(str(xyz), model.cfg, CPU, F64, batch_atoms=1)
    assert tiny == [[i] for i in range(len(n))]


def test_no_batches_give_empty_arrays_and_undefined_errors(model_file, xyz):
    model = load_model(model_file, dtype=F64)
    store, _ = predict.open_frames(str(xyz), model.cfg, CPU, F64)
    arrays = predict.predict_lists(EFV(model, "eager"), store, [])
    assert [arrays[k].shape for k in predict.KEYS] == [(0, 2), (0, 6), (0, 12), (0,)]
    err = predict.errors(arrays)
    assert all(err[k]["n"] == 0 and np.isnan(err[k]["mae"]) for k in err)


# -- mirap split ------------------------------------------------------------

def test_split_command_line_copies_the_frames_it_selects(tmp_path, capsys):
    assert split.main([DATA, "--valid-ratio", "0.25", "--seed", "2", "--out", str(tmp_path / "s")]) == 0
    info = json.load(open(tmp_path / "s" / "split.json"))
    assert capsys.readouterr().out.strip() == (
        f"{tmp_path / 's'}: {info['n_train']} training and {info['n_valid']} validation frames")
    frames = read_xyz(DATA)
    tr, va, _ = split.xyz_split(frames, 0.25, 2)
    assert info["valid_strategy"] == "stratified" and info["seed"] == 2 and info["valid_ratio"] == 0.25
    for name, idx in (("train", tr), ("valid", va)):
        got = read_xyz(str(tmp_path / "s" / f"{name}.xyz"))
        assert [g["energy"] for g in got] == [frames[i]["energy"] for i in idx]


def test_frame_blocks_tolerate_blank_lines_between_frames(tmp_path):
    text = open(DATA).read()
    blocks = split.xyz_blocks(DATA)
    assert "".join(blocks) == text and len(blocks) == len(read_xyz(DATA))
    spaced = tmp_path / "spaced.xyz"
    spaced.write_text("\n" + "\n\n".join(blocks) + "\n\n")
    assert split.xyz_blocks(str(spaced)) == blocks


def test_split_refuses_unknown_strategies_and_ratios(tmp_path):
    frames = read_xyz(DATA)
    with pytest.raises(ValueError, match=r"valid_strategy 'k-fold': one of \('stratified', 'random'\)"):
        split.xyz_split(frames, 0.2, 0, "k-fold")
    for ratio in (0.0, 1.0, -0.1):
        with pytest.raises(ValueError, match="valid_ratio must be in"):
            split.array_split(20, ratio, 0)
    tr, va = split.array_split(3, 0.01, 0)          # at least one validation frame
    assert len(va) == 1 and len(tr) == 2


@pytest.mark.filterwarnings("ignore:'mirap.split' found in sys.modules")
def test_split_module_runs_as_a_script(tmp_path, monkeypatch):
    import runpy
    monkeypatch.setattr(sys, "argv", ["split", DATA, "--valid-ratio", "0.2", "--out", str(tmp_path / "s")])
    with pytest.raises(SystemExit) as e:
        runpy.run_module("mirap.split", run_name="__main__")
    assert e.value.code == 0 and (tmp_path / "s" / "valid.xyz").exists()


# -- mirap takeover ---------------------------------------------------------

def _hist(edge_bin, n=50):
    h = [0] * 100
    h[edge_bin] = n
    h[90] = 1000
    return h


def test_takeover_command_line_prints_the_toml_of_the_windows(tmp_path, capsys):
    data = {"Cr-Co": _hist(45), "Co-Co": _hist(70), "Ni-Ni": _hist(10)}
    path = tmp_path / "hist.json"
    path.write_text(json.dumps({"path": "train.xyz", "pairs": data}))
    takeover.main([str(path), "0.5", "0.6", "0.6"])
    out = capsys.readouterr().out.splitlines()
    want = takeover.windows(data, ["Cr", "Co", "Ni"], (0.5, 0.6), 0.6, 0.1)
    assert out[0] == f"# ZBL takeover from train.xyz: {len(want)} element pairs off the default [0.5, 0.6]"
    toml = tomllib.loads("\n".join(out[1:]))
    assert toml["zbl_takeover"] == [0.5, 0.6]
    got = toml["zbl_takeover_pairs"]
    assert set(got) == set(want) == {"Cr-Co", "Ni-Ni"}
    assert all(got[k] == pytest.approx(v) for k, v in want.items())


def test_takeover_command_line_takes_width_edge_and_cutoff(tmp_path, capsys):
    data = {"Cr-Co": _hist(45, n=30), "Co-Co": _hist(70)}
    data["Co-Co"] += [0] * 100
    path = tmp_path / "hist.json"
    path.write_text(json.dumps({"pairs": data}))
    takeover.main([str(path), "0.5", "0.6", "1.0", "0.2", "40", "4.0"])
    out = capsys.readouterr().out.splitlines()
    want = takeover.windows(data, ["Cr", "Co"], (0.5, 0.6), 1.0, 0.2, 40, rc=4.0)
    assert out[0].startswith(f"# ZBL takeover from {path}:")
    got = tomllib.loads("\n".join(out[1:]))["zbl_takeover_pairs"]
    assert set(got) == set(want) and all(got[k] == pytest.approx(v) for k, v in want.items())
    assert want and want != takeover.windows(data, ["Cr", "Co"], (0.5, 0.6), 1.0, 0.1)


def test_takeover_cap_and_the_resolved_configuration():
    assert takeover.auto_cap(TYPES, 0.8) == 0.8 and takeover.auto_cap(TYPES, None) == 1.0
    assert takeover.auto_cap(["H"] * (takeover.CAP_TYPES + 1), None) == 0.6
    cfg = MIRAPConfig(**CFG)
    assert takeover.resolve(cfg, {"Cr-Co": _hist(45)}) is cfg          # no "auto": unchanged
    auto = MIRAPConfig(**{**CFG, "zbl_takeover": "auto"})
    got = takeover.resolve(auto, {"Cr-Co": _hist(45)})
    assert got.zbl_takeover == [0.5, 0.6] and got.zbl_takeover_cap == 1.0
    assert set(got.zbl_takeover_pairs) == {"Cr-Co"}


def test_histogram_of_no_batches_is_empty():
    assert takeover.histogram([], TYPES) == {}


# -- mirap export_pt2 ------------------------------------------------------

def test_export_needs_the_composition_of_a_model_with_experts(mole_file):
    model = load_model(mole_file, dtype=F64)
    with pytest.raises(ValueError, match="needs --composition"):
        export_pt2.prepare(model, None, F64, "cpu")
    merged = export_pt2.prepare(model, ["Cr", "Co", "Ni", "Ni"], torch.float32, "cpu")
    assert not merged.uses_composition
    assert all(not p.requires_grad and p.dtype == torch.float32 for p in merged.parameters())
    assert not merged.training


def test_export_command_line_options(model_file, monkeypatch, capsys):
    seen = {}

    def fake(model, path, composition, device, dtype, fused, recompute, mdapy):
        seen.update(path=path, composition=composition, device=device, dtype=dtype, fused=fused,
                    recompute=recompute, mdapy=mdapy, cfg=model.cfg)
        return path

    monkeypatch.setattr(export_pt2, "export", fake)
    export_pt2.main([model_file, "out.pt2"])
    assert (seen["path"], seen["composition"], seen["device"], seen["dtype"], seen["fused"],
            seen["recompute"], seen["mdapy"]) == ("out.pt2", None, "cuda", torch.float32, True, False, False)
    assert capsys.readouterr().out.strip() == "out.pt2: AOTInductor package of LAMMPS for cuda, float32"
    export_pt2.main([model_file, "out.pt2", "--mdapy"])
    assert seen["mdapy"]
    assert capsys.readouterr().out.strip() == "out.pt2: AOTInductor package of MDAPY's Torch for cuda, float32"
    export_pt2.main([model_file, "--composition", "Cr", "Co", "--device", "cpu", "--dtype", "float64",
                     "--no-fused", "out.pt2", "--recompute"])
    assert (seen["composition"], seen["device"], seen["dtype"], seen["fused"], seen["recompute"]) == (
        ["Cr", "Co"], "cpu", F64, False, True)
    assert seen["cfg"].type_names == TYPES
    assert capsys.readouterr().out.strip() == "out.pt2: AOTInductor package of LAMMPS for cpu, float64"


@pytest.mark.parametrize("argv", [[], ["m.pt"], ["a.pt", "b.pt", "c.pt"], ["--device", "cpu", "m.pt"]])
def test_export_command_line_usage(argv):
    with pytest.raises(SystemExit, match="usage: mirap export_pt2 MODEL.pt OUT.pt2"):
        export_pt2.main(argv)


# -- mirap lammps_mliap ----------------------------------------------------

def test_mliap_command_line_options(model_file, mole_file, tmp_path, capsys):
    out = str(tmp_path / "u.pt")
    lammps_mliap.main([model_file, out])
    mm = torch.load(out, weights_only=False)
    assert mm.dtype == torch.float32 and mm.compile and mm.fused and not mm.recompute
    assert mm.composition is None and mm.element_types == TYPES
    assert mm.rcutfac == 2.5 and mm.ndescriptors == mm.nparams == 1
    assert capsys.readouterr().out.strip() == f"{out}: ML-IAP unified model, elements Cr Co Ni, pair cutoff 5.0 A"
    lammps_mliap.main([mole_file, out, "--no-compile", "--no-fused", "--recompute", "--dtype", "float64",
                       "--composition", "Cr", "Co"])
    mm = torch.load(out, weights_only=False)
    assert mm.dtype == F64 and not mm.compile and not mm.fused and mm.recompute
    assert mm.composition == ["Cr", "Co"]
    lammps_mliap.main([mole_file, out, "--composition", "dynamic"])
    assert torch.load(out, weights_only=False).composition == "dynamic"


@pytest.mark.parametrize("argv", [[], ["m.pt"], ["a.pt", "b.pt", "c.pt"], ["m.pt", "--dtype", "float64"]])
def test_mliap_command_line_usage(argv):
    with pytest.raises(SystemExit, match="usage: mirap lammps_mliap MODEL.pt OUT.pt"):
        lammps_mliap.main(argv)


def test_ranks_come_from_the_launcher(monkeypatch):
    names = ("OMPI_COMM_WORLD_SIZE", "PMI_SIZE", "MV2_COMM_WORLD_SIZE")
    for k in names:
        monkeypatch.delenv(k, raising=False)
    assert lammps_mliap._ranks_from_env() == 1
    monkeypatch.setenv("PMI_SIZE", "not a number")
    assert lammps_mliap._ranks_from_env() == 1
    monkeypatch.setenv("MV2_COMM_WORLD_SIZE", "6")
    assert lammps_mliap._ranks_from_env() == 6
    monkeypatch.setenv("OMPI_COMM_WORLD_SIZE", "4")
    assert lammps_mliap._ranks_from_env() == 4


def test_composition_counts_over_the_mpi_ranks(model_file, monkeypatch):
    obj = lammps_mliap.MIRAPLammps(load_model(model_file, dtype=F64))
    types_local = torch.tensor([0, 0, 2, 1, 2, 2])
    assert obj._counts(types_local).tolist() == [2.0, 1.0, 3.0]
    # several ranks without mpi4py: the composition has to be given
    monkeypatch.setitem(sys.modules, "mpi4py", None)
    monkeypatch.setenv("OMPI_COMM_WORLD_SIZE", "2")
    with pytest.raises(RuntimeError, match="needs mpi4py"):
        obj._counts(types_local)
    # with mpi4py: the counts are summed over the ranks
    comm = types.SimpleNamespace(Get_size=lambda: 2, allreduce=lambda c: c + np.array([1.0, 1.0, 1.0]))
    monkeypatch.setitem(sys.modules, "mpi4py", types.SimpleNamespace(MPI=types.SimpleNamespace(COMM_WORLD=comm)))
    assert obj._counts(types_local).tolist() == [3.0, 2.0, 4.0]


def test_empty_domains_and_the_unused_hooks_do_nothing(model_file):
    obj = lammps_mliap.MIRAPLammps(load_model(model_file, dtype=F64), dtype=F64)
    for data in (types.SimpleNamespace(nlocal=0, npairs=10), types.SimpleNamespace(nlocal=3, npairs=0)):
        assert obj.compute_forces(data) is None
        assert obj.model is None                       # (not even set up)
    assert obj.compute_descriptors(None) is None and obj.compute_gradients(None) is None


def test_device_pair_forces_are_the_host_ones(model_file):
    """A data object with update_pair_forces_gpu (the Kokkos / GPU build of ML-IAP) gets the same dE/dr_ij."""
    frame = read_xyz(DATA)[0]
    frame = {**frame, "positions": frame["positions"][:16], "species": frame["species"][:16]}
    obj = lammps_mliap.MIRAPLammps(load_model(model_file, dtype=F64), dtype=F64)
    host = Domain(frame, TYPES, 2 * obj.rcutfac)
    obj.compute_forces(host)

    class Device(Domain):
        def update_pair_forces_gpu(self, g):
            self.gpu_calls = getattr(self, "gpu_calls", 0) + 1
            assert g.dtype == F64
            Domain.update_pair_forces(self, g.numpy())

        def update_pair_forces(self, fij):
            raise AssertionError("the host path is not used")

    dev = Device(frame, TYPES, 2 * obj.rcutfac)
    obj.compute_forces(dev)
    assert dev.gpu_calls == 1 and dev.energy == host.energy
    np.testing.assert_allclose(dev.forces(), host.forces(), atol=1e-12)
    assert np.abs(host.forces()).max() > 1e-3


# -- the mirap command ---------------------------------------------------------

def test_every_command_line_module_is_a_tool():
    import ast
    import pathlib

    import mirap
    from mirap import cli

    found = set()
    for path in pathlib.Path(mirap.__file__).parent.glob("*.py"):
        text = path.read_text()
        tree = ast.parse(text)
        if any(isinstance(n, ast.FunctionDef) and n.name == "main" for n in tree.body) and "__main__" in text:
            found.add(path.stem)
    assert found - {"cli"} == set(cli.TOOLS)


def test_the_package_installs_the_command():
    import pathlib

    root = pathlib.Path(__file__).resolve().parents[1]
    scripts = tomllib.loads((root / "pyproject.toml").read_text())["project"]["scripts"]
    assert scripts == {"mirap": "mirap.cli:main"}


def test_the_command_lists_the_tools(capsys):
    from mirap import __version__, cli

    assert cli.main([]) == 2
    out = capsys.readouterr().out
    assert out.startswith("usage: mirap TOOL") and all(f"\n  {name} " in out for name in cli.TOOLS)
    assert cli.main(["--help"]) == 0 and capsys.readouterr().out == out
    assert cli.main(["--version"]) == 0 and capsys.readouterr().out.strip() == __version__
    assert cli.main(["relax"]) == 2
    assert "unknown tool 'relax'" in capsys.readouterr().err


def test_the_command_runs_the_tool(xyz, tmp_path, monkeypatch, capsys):
    from mirap import cli

    with pytest.raises(SystemExit) as e:
        cli.main(["predict", "--help"])
    assert e.value.code == 0 and capsys.readouterr().out.startswith("usage: mirap predict")
    monkeypatch.setattr(sys, "argv", ["mirap"])         # (restored after the test: the tool sets it)
    a, b = tmp_path / "a", tmp_path / "b"
    assert cli.main(["split", str(xyz), "--valid-ratio", "0.5", "--out", str(a)]) == \
        split.main([str(xyz), "--valid-ratio", "0.5", "--out", str(b)])
    assert sys.argv[0] == "mirap split"

    def files(d):
        return {f.name: f.read_bytes() for f in d.iterdir()}

    assert files(a) and files(a) == files(b)
