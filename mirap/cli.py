# Copyright 2025 Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""The ``mirap`` command: ``mirap TOOL ARGS`` runs the tool's command line,
the same as ``python -m mirap.TOOL ARGS``. ``mirap --help`` lists the tools,
``mirap TOOL --help`` (or no arguments) shows the tool's own usage."""

import importlib
import sys
from typing import List, Optional

from . import __version__

# tool -> one line for the listing (the tool modules are imported only when run: they load torch)
TOOLS = {
    "train": "train a model from an input file",
    "predict": "predictions and errors of a model on a set of frames",
    "plot": "parity plots of predict files",
    "split": "the train / validation split of a dataset",
    "export": "the model file of the MD kernel (pair_style mirap/kk)",
    "export_pt2": "an AOTInductor package for C++ (pair_style mirap/torch)",
    "lammps_mliap": "the object of pair_style mliap unified (LAMMPS ML-IAP)",
    "mdcheck": "check an MD engine against the model",
    "extrapolation": "extrapolation grades and structure selection for DFT",
    "descriptor": "per-atom descriptors of a model",
    "takeover": "ZBL takeover distances from a pair-distance histogram",
}


def usage() -> str:
    w = max(map(len, TOOLS))
    lines = [f"usage: mirap TOOL [ARGS ...]      (MIRAP {__version__})", "", "tools:"]
    lines += [f"  {name:<{w}}  {text}" for name, text in TOOLS.items()]
    lines += ["", "mirap TOOL --help shows the arguments of a tool."]
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help"):
        print(usage())
        return 0 if argv else 2
    if argv[0] in ("-V", "--version"):
        print(__version__)
        return 0
    name = argv[0]
    if name not in TOOLS:
        print(f"mirap: unknown tool {name!r}\n\n{usage()}", file=sys.stderr)
        return 2
    sys.argv = [f"mirap {name}", *argv[1:]]
    return importlib.import_module(f"mirap.{name}").main(argv[1:])


if __name__ == "__main__":
    sys.exit(main())
