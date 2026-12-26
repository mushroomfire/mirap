# Copyright 2025 Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""``mirap export --training``: the archive holds every parameter of the checkpoint."""

import json

import numpy as np
import pytest
import torch

from mirap import report
from mirap.export import export_training, main
from mirap.model import MIRAPConfig, MIRAPModel, geometry_args
from mirap.train import build_store, save_checkpoint
from test_model import DATA, TYPES, read_xyz

F32, F64 = torch.float32, torch.float64
BASE = dict(type_names=TYPES, cutoff_radial=4.5, cutoff_angular=4.0, widths=[8, 4, 3], n_basis=6,
            neurons=[16, 8], type_embedding_dim=4, film_modes=2, probe_ranks=[3, 2])
MP = dict(channels=8, l_max=3, widths=[8, 6, 4, 4], probe_ranks=[3, 2, 4])   # the last degree without probes
CASES = {"local": {}, "zbl": dict(zbl=2.2, zbl_typewise_factor=0.7, zbl_pairs={"Co-Ni": [1.5, 2.9]}),
         "experts": dict(mole_experts=3), "xl": dict(mole_experts=2, mp=MP),
         "takeover": dict(zbl=2.2, zbl_takeover=[0.8, 1.0], zbl_takeover_pairs={"Co-Ni": [2.0, 2.6]}, mp=MP),
         "auto": dict(zbl=2.2, zbl_takeover="auto")}


def _saved(path, dtype=F64, **kw):
    """A model with every number at random, saved as a checkpoint."""
    torch.manual_seed(3)
    model = MIRAPModel(MIRAPConfig.from_dict({**BASE, **kw}), dtype=dtype)
    with torch.no_grad():
        for p in model.parameters():
            p.normal_(0.0, 0.3)
        for name, b in model.named_buffers():
            if name.split(".")[-1] in ("q_mean", "q_inv_std", "m_mean", "m_inv_std"):
                b.uniform_(0.5, 1.5)
    save_checkpoint(path, model)
    return model


@pytest.mark.parametrize("dtype", [F32, F64])
@pytest.mark.parametrize("case", list(CASES))
def test_the_archive_gives_the_model_back(tmp_path, case, dtype):
    model = _saved(tmp_path / "m.pt", dtype, **CASES[case])
    export_training(str(tmp_path / "m.pt"), str(tmp_path / "m.npz"))
    assert sorted(p.name for p in tmp_path.iterdir()) == ["m.npz", "m.pt"]
    with np.load(tmp_path / "m.npz", allow_pickle=False) as file:
        arrays = dict(file)
    header = json.loads(str(arrays.pop("header")))
    assert (header["format"], header["version"], header["mirap"]) == ("mirap training", 1, report.version())
    state = model.state_dict()
    assert set(arrays) == {k for k, v in state.items() if v.numel()}
    for name, x in arrays.items():
        assert x.dtype == state[name].numpy().dtype and np.array_equal(x, state[name].numpy()), name
    windows = CASES[case].get("zbl_takeover")
    assert header["model"]["zbl_takeover"] == ([0.5, 0.6] if windows == "auto" else windows)
    # the model from the archive alone
    again = MIRAPModel(MIRAPConfig.from_dict(header["model"]), dtype=dtype)
    missing, extra = again.load_state_dict({k: torch.from_numpy(x) for k, x in arrays.items()}, strict=False)
    assert not extra and all(state[k].numel() == 0 for k in missing)
    store = build_store(read_xyz(DATA)[:1], model.cfg, torch.device("cpu"), dtype)
    batch = store.collate([0])
    comp = torch.tensor([[1.0, 2.0, 3.0]], dtype=dtype) / 6.0
    comp = comp.expand(len(batch["atom_types"]), -1) if model.cfg.mole_experts else None
    geom = geometry_args(batch)
    assert torch.equal(again(*geom, comp=comp), model(*geom, comp=comp))


@pytest.mark.parametrize("given, what", [
    (dict(xnet=dict(channels=8, l_max=2, layers=1, radial_hidden=16, type_dim=4, heads=2)), "MIRAP-X layers"),
    (dict(spin={}), "magnetic moments"),
    (dict(charge=dict(dielectric=5.0, neurons=[8])), "charge"),
    (dict(mp=dict(MP, layers=[{}, {}])), "several message layers"),
    (dict(spin={}, mp=dict(MP, layers=[{}, {}])), r"magnetic moments \(spin\) and several message layers")])
def test_models_that_mdapy_does_not_train_are_refused(tmp_path, given, what):
    _saved(tmp_path / "m.pt", **given)
    with pytest.raises(ValueError, match=f"does not train a model with {what}"):
        export_training(str(tmp_path / "m.pt"), str(tmp_path / "m.npz"))
    with pytest.raises(SystemExit, match=f"mirap export: .*{what}.*init_from"):
        main([str(tmp_path / "m.pt"), "--training", str(tmp_path / "m.npz")])
    assert [p.name for p in tmp_path.iterdir()] == ["m.pt"]


def test_the_command(tmp_path, capsys):
    pt, npz = str(tmp_path / "m.pt"), str(tmp_path / "m.npz")
    _saved(pt)
    assert main([pt, "--training", npz]) == 0
    assert f"wrote {npz}: the parameters of 3 elements" in capsys.readouterr().out
    first = (tmp_path / "m.npz").read_bytes()
    assert main([pt, "--training", npz]) == 0
    assert (tmp_path / "m.npz").read_bytes() == first          # the same model, the same file
    capsys.readouterr()
    for wrong in ([pt, "--training"], [pt, "--training", "m.txt"], [pt, "--training", npz, "--elements", "Cr"],
                  ["--training", npz]):
        assert main(wrong) == 2
        assert "--training MODEL.npz" in capsys.readouterr().out
