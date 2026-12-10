# Copyright 2025 Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""
Parity plots of :mod:`mirap.predict` files (energy, forces, stress), or the
learning curves of a training run::

    mirap plot SET.npz [SET.npz ...] [--out parity.png] [--density]
        [--label MIRAP] [--title TEXT]
    mirap plot run/loss.out [--out loss.png] [--title TEXT]

e.g. ``mirap plot run/predict/train.npz run/predict/valid.npz``:
one panel per quantity, the sets overlaid (named after their files), the RMSE
of each in the legend. ``mirap plot run/loss.out``: the loss and the training
and validation MAEs over the epochs. Needs matplotlib.
"""

import argparse
import os
from typing import List, Optional, Sequence

import numpy as np

COLORS = ("#3B75AF", "#FE218B", "#F2A541", "#6A3D9A")
# key, axis label, scale of the RMSE, its unit
PANELS = (("energy", "energy (eV/atom)", 1e3, "meV/atom"),
          ("force", r"force (eV/$\mathrm{\AA}$)", 1e3, r"meV/$\mathrm{\AA}$"),
          ("stress", "stress (GPa)", 1.0, "GPa"))


def load(path: str, key: str):
    """(reference, predicted) components of ``key`` in a mirap.predict file,
    without the frames that lack the label."""
    with np.load(path) as z:
        a = z[key].astype(np.float64)
    h = a.shape[1] // 2
    r, p = a[:, :h], a[:, h:]
    keep = ~np.isnan(r).any(1)
    return r[keep].ravel(), p[keep].ravel()


def parity(paths: Sequence[str], density: bool = False, label: str = "MIRAP",
           title: Optional[str] = None):
    """The figure: one panel per quantity, every file in ``paths`` overlaid,
    with its RMSE in the legend."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.6), dpi=150)
    for ax, (key, axis_label, scale, unit) in zip(axes, PANELS):
        lo, hi = np.inf, -np.inf
        for k, path in enumerate(paths):
            r, p = load(path, key)
            if not len(r):
                continue
            name = os.path.splitext(os.path.basename(path))[0]
            rmse = float(np.sqrt(np.mean((p - r) ** 2))) * scale
            lab = f"{name}: RMSE {rmse:.3g} {unit}"
            if density:
                ax.hexbin(r, p, gridsize=120, mincnt=1, bins="log", cmap="RdPu")
                ax.plot([], [], " ", label=lab)
            else:
                ax.scatter(r, p, s=3, alpha=0.5, lw=0, color=COLORS[k % len(COLORS)],
                           label=lab, rasterized=True)
            lo, hi = min(lo, r.min(), p.min()), max(hi, r.max(), p.max())
        if np.isfinite(lo):
            pad = 0.03 * (hi - lo)
            ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], "k--", lw=0.8)
            ax.set_xlim(lo - pad, hi + pad)
            ax.set_ylim(lo - pad, hi + pad)
        ax.set_xlabel(f"DFT {axis_label}")
        ax.set_ylabel(f"{label} {axis_label}")
        ax.set_aspect("equal", adjustable="box")
        ax.legend(frameon=False, fontsize=7, loc="upper left", handlelength=0.8)
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    return fig


# column of loss.out, axis label (the train/valid pairs share a panel)
CURVES = (((2,), "loss"), ((3, 6), "E MAE (meV/atom)"),
          ((4, 7), r"F MAE (meV/$\mathrm{\AA}$)"), ((5, 8), "S MAE (GPa)"))


def is_loss_out(path: str) -> bool:
    """True for the ``loss.out`` of a training run."""
    try:
        with open(path, "rb") as f:
            return f.read(16).startswith(b"# mirap loss.out")
    except OSError:
        return False


def curves(path: str, title: Optional[str] = None):
    """The figure: the loss and the training and validation MAEs of E, F and
    S over the epochs of a ``loss.out`` (log axes where they span a decade)."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, MaxNLocator

    a = np.loadtxt(path, comments="#", ndmin=2)
    if not len(a):
        raise ValueError(f"{path}: no evaluated epoch yet")
    epoch = a[:, 0]
    style = "-o" if len(epoch) <= 30 else "-"
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.2), dpi=150)
    for ax, (cols, axis_label) in zip(axes, CURVES):
        for col, name, color in zip(cols, ("train", "valid"), COLORS):
            y = a[:, col]
            if np.isfinite(y).any():
                ax.plot(epoch, y, style, ms=2.5, lw=1.2, color=color,
                        label=name if len(cols) > 1 else None)
        y = a[:, list(cols)]
        y = y[np.isfinite(y)]
        lo, hi = (y.min(), y.max()) if len(y) else (0.0, 0.0)
        if lo > 0 and hi > 10 * lo:          # a log axis from one decade on, plain numbers
            ax.set_yscale("log")
            decades = np.log10(hi / lo)
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
            ax.yaxis.set_minor_formatter(FuncFormatter(
                lambda v, _: f"{v:g}" if decades <= 2 and f"{v:.0e}"[0] in "235" else ""))
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_xlabel("epoch")
        ax.set_ylabel(axis_label)
        if len(cols) > 1:
            ax.legend(frameon=False, fontsize=7)
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    return fig


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(prog="mirap plot",
                                description=__doc__.split("\n\n")[0].strip())
    p.add_argument("files", nargs="+",
                   help="mirap.predict files (.npz), or the loss.out of a training run")
    p.add_argument("--out", help="the image (default: parity.png; loss.png for a loss.out)")
    p.add_argument("--density", action="store_true", help="hexbin density instead of points")
    p.add_argument("--label", default="MIRAP", help="model name on the axes")
    p.add_argument("--title")
    a = p.parse_args(argv)
    if any(is_loss_out(f) for f in a.files):
        if len(a.files) != 1:
            p.error("a loss.out is plotted on its own")
        fig, out = curves(a.files[0], a.title), a.out or "loss.png"
    else:
        fig, out = parity(a.files, a.density, a.label, a.title), a.out or "parity.png"
    fig.savefig(out, bbox_inches="tight")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
