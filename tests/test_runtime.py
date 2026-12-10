# Copyright 2025 Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""GPUs where Triton cannot launch kernels (mirap/common/runtime.py).

The first tests fake Triton's driver and run anywhere; the last two reproduce
the real situation - an empty Triton cache and no C compiler - and need a
CUDA GPU: the MD calculator and a training run then stay uncompiled, give the
results of the reference, and say why once."""

import os
import shutil
import subprocess
import sys
import types

import pytest
import torch

import mirap.common.runtime as rt

NO_COMPILER = "Failed to find C compiler. Please specify via CC environment variable"
TESTS = os.path.dirname(os.path.abspath(__file__))


@pytest.fixture
def fresh(monkeypatch):
    """A clean per-process probe state for every test."""
    monkeypatch.setattr(rt, "_state", {"checked": False, "ok": True, "reason": "", "fallback": None,
                                       "told": False})


def _triton_without_compiler(monkeypatch):
    """A Triton whose driver cannot build its launcher."""
    class Active:
        def get_current_device(self):
            raise RuntimeError(NO_COMPILER + "\nTraceback lines that the message leaves out")
    driver = types.ModuleType("triton.runtime.driver")
    driver.driver = types.SimpleNamespace(active=Active())
    for name in ("triton", "triton.runtime"):
        if name not in sys.modules:
            monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "triton.runtime.driver", driver)


def _builtin_ops(monkeypatch):
    """torch._native's registry, recording the hand-backs."""
    calls = []
    registry = types.ModuleType("torch._native.registry")
    registry.deregister_op_overrides = lambda **kw: calls.append(kw)
    monkeypatch.setitem(sys.modules, "torch._native.registry", registry)
    return calls


def test_off_cuda_is_a_no_op(fresh):
    assert rt.ensure_triton_runtime(torch.device("cpu"))
    assert rt.ensure_triton_runtime("mps")
    assert not rt.triton_launches(torch.zeros(1))
    assert not rt._state["checked"]                     # Triton never probed


def test_failure_hands_the_builtin_ops_back_and_says_so_once(fresh, monkeypatch):
    _triton_without_compiler(monkeypatch)
    calls = _builtin_ops(monkeypatch)
    lines = []
    assert rt.ensure_triton_runtime(torch.device("cuda"), log=lines.append) is False
    assert calls == [{"disable_dsl_names": "triton"}]
    assert len(lines) == 1
    assert NO_COMPILER in lines[0] and "Traceback" not in lines[0] and "CC and CXX" in lines[0]
    assert "built-in ops run as regular CUDA kernels" in lines[0] and "torch.compile stays off" in lines[0]
    # MIRAP's kernels give way too, without a second message
    cuda_tensor = types.SimpleNamespace(is_cuda=True, device=torch.device("cuda"))
    assert rt.triton_launches(cuda_tensor) is False
    assert rt.ensure_triton_runtime("cuda", log=lines.append) is False
    assert len(lines) == 1 and len(calls) == 1          # once per process


def test_the_first_probe_hands_back_whoever_makes_it(fresh, monkeypatch):
    """A kernel's check may come first: the built-in ops are handed back then,
    and the message still comes once, with the first caller's log or as a
    warning."""
    _triton_without_compiler(monkeypatch)
    calls = _builtin_ops(monkeypatch)
    with pytest.warns(RuntimeWarning, match="Triton cannot launch GPU kernels"):
        assert rt.triton_launches(types.SimpleNamespace(is_cuda=True, device=torch.device("cuda"))) is False
    assert len(calls) == 1
    lines = []
    assert rt.ensure_triton_runtime("cuda", log=lines.append) is False
    assert lines == [] and len(calls) == 1


def test_older_pytorch_only_mentions_its_own_fallbacks(fresh, monkeypatch):
    """PyTorch < 2.12 has no torch._native: no built-in op goes through Triton,
    so there is nothing to hand back and nothing about it to say."""
    _triton_without_compiler(monkeypatch)
    monkeypatch.setitem(sys.modules, "torch._native.registry", None)     # import -> ImportError
    lines = []
    assert rt.ensure_triton_runtime("cuda", log=lines.append) is False
    assert len(lines) == 1 and "built-in" not in lines[0]
    assert "MIRAP's Triton kernels give way" in lines[0] and "torch.compile stays off" in lines[0]


def test_a_moved_registry_api_names_the_environment_switch(fresh, monkeypatch):
    _triton_without_compiler(monkeypatch)
    registry = types.ModuleType("torch._native.registry")

    def moved(**kw):
        raise TypeError("unexpected keyword argument")
    registry.deregister_op_overrides = moved
    monkeypatch.setitem(sys.modules, "torch._native.registry", registry)
    lines = []
    assert rt.ensure_triton_runtime("cuda", log=lines.append) is False
    assert "TORCH_DISABLE_NATIVE_JIT=1" in lines[0]


def test_without_triton_nothing_is_probed(fresh, monkeypatch):
    monkeypatch.setitem(sys.modules, "triton.runtime.driver", None)
    assert rt.ensure_triton_runtime("cuda") is True
    assert rt._state["ok"]


# ---------------------------------------------------------------------------
# the real situation: no compiler, an empty Triton cache, a CUDA GPU

def _no_compiler_env(tmp_path):
    """PATH cut down to the interpreter's directory, which hides even a system
    gcc in /usr/bin (Triton looks its C compiler up on PATH, but finds libcuda
    through the absolute /sbin/ldconfig), and empty Triton and Inductor caches."""
    env = dict(os.environ, TRITON_CACHE_DIR=str(tmp_path / "triton"),
               TORCHINDUCTOR_CACHE_DIR=str(tmp_path / "inductor"),
               PATH=os.path.dirname(sys.executable),
               PYTHONPATH=os.pathsep.join([TESTS, os.environ.get("PYTHONPATH", "")]))
    env.pop("CC", None)
    env.pop("CXX", None)
    if any(shutil.which(c, path=env["PATH"]) for c in ("cc", "gcc", "clang")):
        pytest.skip("a C compiler is still on the stripped PATH; nothing to test here")
    return env


def _result(script, env):
    r = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, timeout=900)
    line = [ln for ln in r.stdout.splitlines() if ln.startswith("RESULT")]
    assert line, r.stdout + r.stderr
    return line[0].split()[1:]


_MD = """
import warnings, numpy as np, torch
warnings.simplefilter("always")
import md_models
from mirap.calculator import MIRAPCalculator, MIRAPMDCalculator
with warnings.catch_warnings(record=True) as w:
    md = MIRAPMDCalculator({ckpt!r}, device="cuda", dtype=torch.float64, compile=True)
    ref = MIRAPCalculator({ckpt!r}, dtype=torch.float64)
    err = 0.0
    for a in md_models.structures()[3:5]:
        x, y = a.copy(), a.copy()
        x.calc, y.calc = md, ref
        err = max(err, float(np.abs(x.get_forces() - y.get_forces()).max()),
                  abs(x.get_potential_energy() - y.get_potential_energy()))
print("RESULT", md.compile, err, sum("Triton cannot launch" in str(m.message) for m in w))
"""


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
def test_md_runs_uncompiled_without_a_compiler(tmp_path):
    pytest.importorskip("ase")
    from mirap.model import MIRAPConfig, MIRAPModel
    from mirap.train import save_checkpoint
    torch.manual_seed(0)
    model = MIRAPModel(MIRAPConfig(type_names=["Cr", "Co", "Ni"], cutoff_radial=5.0, cutoff_angular=4.0,
                                   widths=[12, 5, 4, 3, 2], n_basis=8, zbl=2.0), dtype=torch.float64)
    with torch.no_grad():
        model.w_out.normal_(0.0, 0.3)
    ckpt = str(tmp_path / "plain.pt")
    save_checkpoint(ckpt, model, {})
    compiled, err, warned = _result(_MD.format(ckpt=ckpt), _no_compiler_env(tmp_path))
    assert compiled == "False" and float(err) < 1e-9 and int(warned) == 1


_TRAIN = """
import torch
from mirap.model import MIRAPConfig
from mirap.train import TrainConfig, train
cfg = MIRAPConfig(type_names=["Cr", "Co", "Ni"], cutoff_radial=4.0, cutoff_angular=3.0, widths=[8, 4, 3],
                  n_basis=6, neurons=[16])
tc = TrainConfig(epochs=1, batch_size=2, lr=3e-3, lr_min=1e-4, device="cuda", dtype="float32",
                 warmup_epochs=0.5, train_xyz={train!r}, valid_xyz={valid!r}, out_dir={out!r}, compile=True)
logs = []
model = train(cfg, tc, log=logs.append)
text = "\\n".join(map(str, logs))
print("RESULT", text.count("warning: Triton cannot launch GPU kernels"), "force graph traced" in text,
      bool(torch.isfinite(next(model.parameters())).all()))
"""


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
def test_training_stays_eager_without_a_compiler(tmp_path):
    from test_train_inputs import _write_xyz
    script = _TRAIN.format(train=_write_xyz(tmp_path / "train.xyz", 6, 0),
                           valid=_write_xyz(tmp_path / "valid.xyz", 2, 1), out=str(tmp_path / "run"))
    told, compiled, finite = _result(script, _no_compiler_env(tmp_path))
    assert told == "1" and compiled == "False" and finite == "True"
    with open(tmp_path / "run" / "train.log", encoding="utf-8") as fh:
        assert "warning: Triton cannot launch GPU kernels" in fh.read()
