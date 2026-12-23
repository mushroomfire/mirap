# Copyright 2025 Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Write ``input-reference.toml`` beside this script: every input key of the
trainer with its default and its description (from the tables of
``docs/guide/input-parameters.md``, else the comment next to the field in
the code). The file is itself a valid input: the required keys hold an
example, the optional ones are commented out.

usage: python examples/input_reference.py [OUT]
"""

import dataclasses
import inspect
import os
import re
import sys
import textwrap

from mirap.charge import ChargeConfig
from mirap.inputs import _line
from mirap.model import MIRAPConfig
from mirap.mp import MPConfig
from mirap.train import TrainConfig
from mirap.xnet import XConfig

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOCS = os.path.join(ROOT, "docs", "guide", "input-parameters.md")
OUT = os.path.join(ROOT, "examples", "input-reference.toml")

# values of the required keys, and examples of the keys without a default
EXAMPLE = {
    "model": {"preset": "M", "type_names": ["Cr", "Co", "Ni"], "cutoff_radial": 6.0,
              "cutoff_angular": 5.0,
              "cutoff_radial_per_type": [6.0, 5.6, 5.8], "cutoff_angular_per_type": [5.0, 4.6, 4.8],
              "probe_ranks": [2, 2, 1, 1], "gram_degrees": [1, 2], "triples": [[1, 1, 2]],
              "couplings": [[2, 1, 1]], "zbl": 2.5, "zbl_typewise_factor": 0.7,
              "zbl_pairs": {"Co-Cr": [1.0, 2.3]}, "zbl_takeover": "auto",
              "zbl_takeover_pairs": {"Co-Cr": [1.2, 1.5]}, "zbl_takeover_cap": 0.6,
              "spin": True},
    "model.charge": {"dielectric": 5.7},
    "model.mp": {"widths": [64, 32, 16, 16], "cutoff": 5.0, "probe_ranks": [8, 4, 2],
                 "gram_degrees": [1, 2], "diag_degrees": [3], "triples": [[1, 1, 2]],
                 "couplings": [[2, 1, 1]]},
    "model.xnet": {"m_max": 2, "cutoff": 5.0},
    "train": {"train_xyz": "train.xyz", "valid_ratio": 0.1, "train_arrays": "arrays/train",
              "valid_arrays": "arrays/val", "test_arrays": "arrays/test", "valid_xyz": "valid.xyz",
              "test_xyz": "test.xyz", "batch_atoms": 30000, "init_from": "mirap_final.pt",
              "out_dir": "run"},
}
# keys set in the runnable part of the file (the rest is commented out)
ACTIVE = {"model": {"preset", "type_names", "cutoff_radial", "cutoff_angular"},
          "train": {"train_xyz", "valid_ratio", "out_dir"}}
# the keys of every table in groups: what an input must set, what it often
# sets, what a preset sets, what is best left at its default, test switches
REQUIRED, COMMON, PRESET, ADVANCED, TESTS = (
    "required", "commonly set", "set by the preset (change only to depart from a released tier)",
    "advanced: best left at the default", "for tests only")
GROUPS = {
    "model": [
        (REQUIRED, ["type_names", "cutoff_radial", "cutoff_angular"]),
        (COMMON, ["preset", "mole_experts", "widths", "neurons", "zbl", "zbl_typewise_factor",
                  "zbl_pairs", "zbl_takeover", "zbl_takeover_pairs", "zbl_takeover_cap", "spin"]),
        (PRESET, ["probe_ranks", "gram_degrees", "diag_degrees", "triples", "diag_triples",
                  "couplings"]),
        (ADVANCED, ["n_basis", "film_modes", "type_embedding_dim", "readout_linear",
                    "cutoff_radial_per_type",
                    "cutoff_angular_per_type"])],
    "model.mp": [
        (COMMON, ["channels", "l_max", "cutoff"]),
        (PRESET, ["widths", "hidden", "probe_ranks", "gram_degrees", "diag_degrees", "triples",
                  "couplings", "diag_triples"]),
        (ADVANCED, ["n_basis"])],
    "model.charge": [
        (COMMON, ["method", "dielectric", "states", "neutral_default"]),
        (ADVANCED, ["width", "smearing", "neurons", "gap", "pair_cutoff"])],
    "model.xnet": [
        (COMMON, ["channels", "l_max", "layers", "cutoff"]),
        (PRESET, ["m_max", "n_basis", "radial_hidden", "type_dim", "heads", "ffn_mult",
                  "products"])],
    "train": [
        (REQUIRED, ["train_xyz", "train_arrays", "valid_xyz", "valid_arrays", "valid_ratio"]),
        (COMMON, ["out_dir", "epochs", "batch_size", "batch_atoms", "lr", "lr_min",
                  "warmup_epochs", "lambda_e", "lambda_f", "lambda_v", "lambda_m", "lambda_host", "energy_loss", "force_loss",
                  "stage2_start", "stage2_energy_factor", "seed", "test_xyz",
                  "test_arrays", "predict", "valid_max_frames", "train_max_frames", "device", "compile",
                  "log_every", "checkpoint_every", "resume", "max_hours", "init_from", "freeze"]),
        (ADVANCED, ["valid_strategy", "energy_key", "weight_decay", "tf32", "eval_every",
                    "arrays_in_memory", "arrays_shm", "ddp_batch", "accumulate",
                    "init_scaling", "init_energy_ref", "md_envelope", "fused"]),
        (TESTS, ["dtype", "compile_backend"])],
}


def clean(t):
    """A docs table cell as plain text."""
    t = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", t)
    t = re.sub(r"\\(?:text|texttt|operatorname|mathrm)\{([^}]*)\}", r"\1", t)
    t = re.sub(r"\\mathbf\s*", "", t)
    t = t.replace("`null`", "unset")
    for a, b in (("$", ""), ("\\le", "<="), ("\\ge", ">="), ("\\dots", "..."), ("\\sqrt", "sqrt"),
                 ("\\sum", "sum"), ("\\chi", "chi"), ("\\,", " "), ("\\tanh", "tanh"),
                 ("\\kappa", "kappa"), ("\\leftarrow", "<-"), ("\\partial ", "d"), ("\\partial", "d")):
        t = t.replace(a, b)
    return t.strip()


def docs_rows():
    """{section: {key: description}} of the tables of the input-parameter guide."""
    sec, out = None, {"model": {}, "model.charge": {}, "model.mp": {}, "model.xnet": {}, "train": {}}
    for line in open(DOCS):
        if line.startswith("## Model settings"):
            sec = "model"
        elif line.startswith("`[model.charge]`"):
            sec = "model.charge"
        elif line.startswith("### Message passing"):
            sec = "model.mp"
        elif line.startswith("### MIRAP-X"):
            sec = "model.xnet"
        elif line.startswith("## Training settings"):
            sec = "train"
        elif line.startswith("## ") and sec:
            sec = None
        m = re.match(r"\| `(\w+)` \| [^|]* \| (.*) \|\s*$", line)
        if sec and m and m.group(1) not in out[sec]:
            out[sec][m.group(1)] = clean(m.group(2))
    return out


def code_comments(cls):
    """{field: the comment above it or next to it} in the class source."""
    res, pending, last = {}, [], None
    for line in inspect.getsource(cls).splitlines():
        s = line.strip()
        if s.startswith("def "):
            break
        if s.startswith("#") and len(line) - len(line.lstrip()) > 8 and last:
            res[last] = (res[last] + " " + s.lstrip("# ")).strip()
            continue
        if s.startswith("#"):
            pending.append(s.lstrip("# "))
            continue
        m = re.match(r"(\w+)\s*:[^=#]+(=[^#]*)?(#\s*(.*))?$", s)
        if m and not s.startswith(("class ", "@")):
            res[m.group(1)] = " ".join(pending + ([m.group(4)] if m.group(4) else []))
            pending, last = [], m.group(1)
        elif s:
            pending = []
    return res


def default(f):
    if f.default is not dataclasses.MISSING:
        return f.default
    if f.default_factory is not dataclasses.MISSING:
        return f.default_factory()
    return dataclasses.MISSING


def section(name, cls, docs, commented_out=False, skip=()):
    """The keys of one table in their groups, each with its description."""
    com = code_comments(cls)
    fields = {f.name: f for f in dataclasses.fields(cls) if f.name not in skip}
    grouped = [k for _, keys in GROUPS[name] for k in keys]
    if sorted(grouped) != sorted(fields):
        raise ValueError(f"{name}: GROUPS lists {sorted(set(grouped) ^ set(fields))} wrongly")
    lines = []
    for title, keys in GROUPS[name]:
        lines += ["", "#" if commented_out else "", f"# ---- {title}"]
        for k in keys:
            lines += _entry(name, fields[k], docs, com, commented_out)
    return lines


def _entry(name, f, docs, com, commented_out):
    lines = ["#"] if commented_out else [""]
    text = docs.get(f.name) or com.get(f.name) or ""
    v = default(f)
    required = v is dataclasses.MISSING
    if required:
        text = "(required) " + text
    value = EXAMPLE.get(name, {}).get(f.name, v)
    active = not commented_out and (f.name in ACTIVE.get(name, ()) or required)
    if value is None or value is dataclasses.MISSING:
        lines += [f"# {w}" for w in textwrap.wrap(text + " Unset by default.", 98)]
        lines.append(f"# {f.name} =")
        return lines
    if not active and v is None:
        text += " Unset by default; e.g.:"
    lines += [f"# {w}" for w in textwrap.wrap(text, 98)]
    kv = _line(f.name, value)
    lines += kv.splitlines() if active else ["# " + x for x in kv.splitlines()]
    return lines


def main(argv=None):
    out = (argv or sys.argv[1:] or [OUT])[0]
    docs = docs_rows()
    body = [
        "# Every input key of mirap.train: its default and its meaning, in groups (required,",
        "# commonly set, set by the preset, advanced, tests only). Generated by",
        "# examples/input_reference.py from the code and docs/guide/input-parameters.md.",
        "# A key that is left out takes its default; with a preset, the keys it sets take",
        "# the preset's values (mirap/presets.py) unless the input gives them. This file",
        "# is a valid input (an M model): the keys set below are the required ones, the",
        "# preset and a validation split; uncomment a key to set it. A run writes",
        "# <out_dir>/input_full.toml, every key at the value it used.",
        "", "[model]"]
    body += section("model", MIRAPConfig, docs["model"], skip=("mp", "xnet", "charge"))
    body += ["", "# ---- the total charge of the cell as an input: uncomment the table. Not together with",
             "# [model.xnet].", "#", "# [model.charge]"]
    body += section("model.charge", ChargeConfig, docs["model.charge"], commented_out=True)
    body += ["", "# ---- message layers (the MP tiers): uncomment the table; leave it out for a",
             "# local model. Not together with [model.xnet].", "#", "# [model.mp]"]
    body += section("model.mp", MPConfig, docs["model.mp"], commented_out=True)
    body += ["", "# ---- MIRAP-X (equivariant message layers): uncomment the table. Not together",
             "# with [model.mp].", "#", "# [model.xnet]"]
    body += section("model.xnet", XConfig, docs["model.xnet"], commented_out=True)
    body += ["", "[train]"]
    body += section("train", TrainConfig, docs["train"], skip=("train_sets",))
    body += ["", "# ---- several array datasets at sampling weights, instead of train_arrays (one",
             "# table per set; valid_arrays is then required):",
             "# [[train.train_sets]]", '# path = "arrays/mptrj/train"', "# weight = 8",
             "# energy = true", "# forces = true", "# stress = true"]
    with open(out, "w") as fh:
        fh.write("\n".join(body) + "\n")
    print(out)


if __name__ == "__main__":
    main()
