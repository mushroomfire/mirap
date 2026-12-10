# Copyright 2025 Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Input files of the trainer: TOML, with a ``[model]`` and a ``[train]``
table (``#`` starts a comment; a key that is left out takes its default;
``examples/input-reference.toml`` lists every key).

:func:`read` loads one (``tomllib``); :func:`dumps` / :func:`write` write a
dictionary as TOML (nested dictionaries as tables, lists of dictionaries as
arrays of tables, ``None`` left out), for scripts that make inputs.
"""

import json
import re
import tomllib
from typing import Dict

_BARE = re.compile(r"[A-Za-z0-9_-]+")


def read(path: str) -> Dict:
    """An input file (TOML)."""
    if not str(path).endswith(".toml"):
        raise ValueError(f"{path}: the input is a TOML file (input.toml)")
    with open(path, "rb") as f:
        return tomllib.load(f)


def _key(k: str) -> str:
    return k if _BARE.fullmatch(k) else json.dumps(k)


def _value(v) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return repr(v)
    if isinstance(v, str):
        return json.dumps(v, ensure_ascii=False)
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(_value(x) for x in v) + "]"
    if isinstance(v, dict):
        return "{" + ", ".join(f"{_key(k)} = {_value(x)}" for k, x in v.items()
                               if x is not None) + "}"
    raise TypeError(f"no TOML form for {type(v).__name__}")


def _is_tables(v) -> bool:
    return isinstance(v, list) and len(v) > 0 and all(isinstance(x, dict) for x in v)


def _line(k: str, v, width: int = 100) -> str:
    """``k = v``; a long list of scalars wrapped over several lines."""
    one = f"{_key(k)} = {_value(v)}"
    if len(one) <= width or not isinstance(v, (list, tuple)) or any(
            isinstance(x, (list, tuple, dict)) for x in v):
        return one
    rows, cur = [], ""
    for x in (_value(x) + "," for x in v):
        if cur and len(cur) + len(x) + 1 > width - 2:
            rows.append("  " + cur)
            cur = ""
        cur = f"{cur} {x}" if cur else x
    rows.append("  " + cur)
    return f"{_key(k)} = [\n" + "\n".join(rows) + "\n]"


def dumps(d: Dict, prefix: str = "", unset: bool = False) -> str:
    """``d`` as TOML; with ``unset`` a key whose value is None is kept as a
    comment line ``# key = (unset)``."""
    lines = []
    for k, v in d.items():
        if v is None:
            if unset:
                lines.append(f"# {_key(k)} = (unset)")
        elif not isinstance(v, dict) and not _is_tables(v):
            lines.append(_line(k, v))
    for k, v in d.items():
        name = f"{prefix}.{_key(k)}" if prefix else _key(k)
        if isinstance(v, dict):
            body = dumps(v, name, unset)
            lines += ["", f"[{name}]"] + ([body] if body else [])
        elif _is_tables(v):
            for x in v:
                body = dumps(x, name, unset)
                lines += ["", f"[[{name}]]"] + ([body] if body else [])
    return "\n".join(lines).strip("\n") + ("\n" if not prefix else "")


def write(path: str, d: Dict, header: str = "", unset: bool = False):
    """Write ``d`` as a TOML file, with ``header`` as leading comment lines
    (``unset``: see :func:`dumps`)."""
    text = "".join(f"# {line}\n".replace("# \n", "#\n") for line in header.splitlines())
    with open(path, "w") as f:
        f.write(text + ("\n" if text else "") + dumps(d, unset=unset))
