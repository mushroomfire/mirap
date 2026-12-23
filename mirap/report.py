# Copyright 2025 Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""The trainer's screen output and run metadata, in one place: the banner
and the header block (system, data, model, schedule), the progress line,
the epoch table and the end-of-run summary.

Units everywhere: energy meV/atom, forces meV/Å, stress GPa.
"""

import datetime
import math
import os
import subprocess
import sys
from typing import Dict, Optional

import torch

EV_A3_TO_GPA = 160.21766208                 # 1 eV/Å³ in GPa
UNITS = {"E": "meV/atom", "F": "meV/Å", "S": "GPa", "M": "meV/μB"}
METRICS = ("E_mae", "F_mae", "S_mae", "E_rmse", "F_rmse", "S_rmse")


AUTHOR = "Yongchao Wu"
EMAIL = "934313174@qq.com"
BANNER = r"""
 __  __ ___ ____      _    ____
|  \/  |_ _|  _ \    / \  |  _ \
| |\/| || || |_) |  / _ \ | |_) |
| |  | || ||  _ <  / ___ \|  __/
|_|  |_|___|_| \_\/_/   \_\_|
"""[1:]


def version() -> str:
    from . import __version__
    return __version__


def git_commit() -> Optional[str]:
    """Short commit of the source tree (``+`` when it has local changes); for
    a copy without ``.git`` the content of a ``COMMIT`` file next to the
    package (written when the copy is made), else None."""
    here = os.path.dirname(os.path.abspath(__file__))
    try:
        c = subprocess.run(["git", "-C", here, "rev-parse", "--short", "HEAD"],
                           capture_output=True, text=True, timeout=10)
        if not c.returncode:
            d = subprocess.run(["git", "-C", here, "status", "--porcelain",
                                "--untracked-files=no"],
                               capture_output=True, text=True, timeout=10)
            return c.stdout.strip() + ("+" if d.stdout.strip() else "")
    except Exception:
        pass
    try:
        with open(os.path.join(os.path.dirname(here), "COMMIT")) as fh:
            return fh.read().strip() or None
    except OSError:
        return None


def run_meta() -> Dict:
    """Provenance stored in every checkpoint."""
    return {"mirap": version(), "commit": git_commit(), "torch": torch.__version__,
            "date": datetime.datetime.now().isoformat(timespec="seconds")}


def rel(path: str) -> str:
    """``path`` relative to the working directory when it lies below it."""
    try:
        r = os.path.relpath(path)
    except ValueError:
        return path
    return path if r.startswith("..") else r


def n(x) -> str:
    """An integer with thousands separators."""
    return f"{int(x):,}"


def hms(seconds: float) -> str:
    s = int(round(seconds))
    return f"{s // 3600}:{s // 60 % 60:02d}:{s % 60:02d}"


def duration(seconds: float) -> str:
    return f"{seconds:.1f} s" if seconds < 60 else hms(seconds)


def banner_lines() -> list:
    """The banner: the name, version and commit, author and date."""
    commit = git_commit()
    return (BANNER.splitlines()
            + ["", f"Moment-Invariant Radial–Angular Potential · version {version()}"
               + (f" ({commit})" if commit else ""),
               f"author: {AUTHOR}, email: {EMAIL}",
               datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"), ""])


def system_line(device, dtype, seed, world, tf32: bool, compile_mode: str) -> str:
    """Software, devices, arithmetic and compilation."""
    if device.type == "cuda":
        p = torch.cuda.get_device_properties(device)
        dev = f"{world} × {p.name} ({p.total_memory / 2 ** 30:.0f} GiB)"
    else:
        dev = f"{world} × {device.type}"
    prec = str(dtype).replace("torch.", "")
    if dtype == torch.float32 and device.type == "cuda":
        # NVIDIA GPUs before Ampere (compute capability 8) have no TF32: the matmuls stay float32
        tf32 = tf32 and (bool(torch.version.hip) or p.major >= 8)
        prec += " (TF32 matmul)" if tf32 else " (no TF32)"
    return (f"system  torch {torch.__version__} · {dev} · {prec} · "
            + (f"compiled ({compile_mode})" if compile_mode != "eager" else "eager")
            + f" · seed {seed}")


def _rc(cfg) -> str:
    if cfg.cutoff_radial_per_type:
        return (f"rc per element {min(cfg.cutoff_radial_per_type):g}–"
                f"{max(cfg.cutoff_radial_per_type):g} / {min(cfg.cutoff_angular_per_type):g}–"
                f"{max(cfg.cutoff_angular_per_type):g} Å")
    return f"rc {cfg.cutoff_radial:g} / {cfg.cutoff_angular:g} Å"


def _zbl(cfg) -> Optional[str]:
    if cfg.zbl is None and not cfg.zbl_pairs:
        return None
    if cfg.zbl is None:
        form = "listed pairs only"
    elif cfg.zbl_typewise_factor is not None:
        form = (f"typewise, r_out = min({cfg.zbl_typewise_factor:g} (R_a + R_b), "
                f"{cfg.zbl:g} Å), r_in = 0")
    else:
        form = f"r_in {cfg.zbl / 2:g} Å, r_out {cfg.zbl:g} Å"
    out = f"ZBL {form}" + (f" · {len(cfg.zbl_pairs)} pair windows" if cfg.zbl_pairs else "")
    tk = getattr(cfg, "zbl_takeover", None)
    if tk is not None:
        if isinstance(tk, str):
            out += f" · takeover {tk}"
        else:
            out += (f" · takeover below {tk[0]:g}–{tk[1]:g} (R_a + R_b)"
                    + (f", {len(cfg.zbl_takeover_pairs)} pairs from the data" if cfg.zbl_takeover_pairs else ""))
    return out


def model_lines(model, n_muon: int, n_adam: int, frozen: int) -> list:
    """The model, one line per component."""
    cfg = model.cfg
    out = [f"model   {cfg.num_types} element" + ("s" if cfg.num_types > 1 else "")
           + f" · local layer {_rc(cfg)} · widths {list(cfg.widths)} (l_max {cfg.l_max})"
           + f" · D {model.dim}"]
    out.append(f"        fitting net {list(cfg.neurons)}"
               + (f" · MoLE {cfg.mole_experts} experts" if cfg.mole_experts else ""))
    if model.spin is not None:
        sc = model.spin.sc
        out.append(f"        spin: magnetic moments as an input · channels {list(sc.widths)} (l 0–{model.spin.l_max})"
                   f" · quadrupole {sc.quadrupole}" + (f" · within {sc.cutoff:g} Å" if sc.cutoff else "")
                   + f" · {model.spin.dim()} of the D features")
    if model.charge is not None:
        cc = model.charge.cc
        out.append(f"        charge: the total charge as an input · {cc.method}" + (
            "" if model.charge.embeds else f" · levels {list(cc.neurons)} · dielectric constant {cc.dielectric:g}")
            + (f" · kT {cc.smearing:g} eV" if cc.method == "integer" else ""))
    if model.mp is not None:
        layers = model.mp_stack
        out.append(f"        {len(layers)} message layer" + ("s" if len(layers) > 1 else "")
                   + ": " + ", ".join(f"{l.mc.channels} channels, l_max {l.l_max}, "
                                      f"{l.rc:g} Å" for l in layers))
    if model.xnet is not None:
        xc = model.xnet.xc
        out.append(f"        MIRAP-X {xc.channels} channels · l_max {xc.l_max} · m_max "
                   f"{xc.orders} · {xc.layers} layers · {xc.heads} heads · rc "
                   f"{model.xnet.rc:g} Å" + (" · products" if xc.products else ""))
    z = _zbl(cfg)
    if z:
        out.append("        " + z)
    out.append(f"        {n(n_muon + n_adam)} parameters (Muon {n(n_muon)} · AdamW {n(n_adam)})"
               + (f" · {frozen} tensors frozen" if frozen else ""))
    return out


def memory_gib(device) -> Optional[float]:
    """Peak GPU memory of this process so far (GiB), None off CUDA."""
    if device.type != "cuda":
        return None
    return torch.cuda.max_memory_allocated(device) / 2 ** 30


class Progress:
    """The progress lines of the training steps (``log_every`` > 0): on a
    terminal one line refreshed in place, otherwise ordinary log lines."""

    def __init__(self, tty: bool, log):
        self.tty, self.log, self.width = tty, log, 0

    def show(self, text: str):
        if self.tty:
            sys.stdout.write("\r" + text.ljust(self.width))
            sys.stdout.flush()
            self.width = len(text)
        else:
            self.log("  " + text)

    def clear(self):
        """Wipe the terminal line (before a log line)."""
        if self.tty and self.width:
            sys.stdout.write("\r" + " " * self.width + "\r")
            sys.stdout.flush()
            self.width = 0


class EpochTable:
    """The epoch table, with the columns of loss.out: MAE of the training
    sample and of the validation set."""

    SETS = ("train", "valid")

    def __init__(self, log, sets=SETS, spin: bool = False):
        self.log = log
        self.sets = sets
        self.spin = spin                       # the magnetic forces' column

    def header(self):
        self.log("MAE: E meV/atom, F meV/Å, S GPa" + (", M (magnetic force) meV/μB" if self.spin else ""))
        self.log(f"{'epoch':>5} {'lr':>8} {'loss':>9}  "
                 + "".join(f"{s + '_E':>8} {s + '_F':>8} {s + '_S':>8} " + (f"{s + '_M':>8} " if self.spin else "")
                           + " " for s in self.sets)
                 + f"{'time':>8}")

    def row(self, epoch, lr, loss, metrics: Dict[str, Dict], seconds):
        cells = []
        for s in self.sets:
            m = metrics.get(s)
            if not m or math.isnan(m.get("F_mae", float("nan"))):
                cells.append(f"{'–':>8} {'–':>8} {'–':>8} " + (f"{'–':>8} " if self.spin else "") + " ")
            else:
                cells.append(f"{m['E_mae']:8.2f} {m['F_mae']:8.1f} {m['S_mae']:8.4f} "
                             + (f"{m['M_mae']:8.2f} " if self.spin else "") + " ")
        self.log(f"{epoch:5d} {lr:8.1e} {loss:9.4g}  " + "".join(cells) + f"{hms(seconds):>8}")


def metrics_line(m: Dict) -> str:
    return (f"MAE E {m['E_mae']:.2f} meV/atom · F {m['F_mae']:.1f} meV/Å · "
            f"S {m['S_mae']:.4f} GPa" + (f" · M {m['M_mae']:.2f} meV/μB" if "M_mae" in m else ""))
