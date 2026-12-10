# Copyright 2025 Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""The trainer's screen output (mirap/report.py)."""

from mirap.report import EpochTable, Progress, banner_lines


def test_progress_in_place_on_a_terminal_and_log_lines_otherwise(capsys):
    lines = []
    p = Progress(False, lines.append)
    p.show("epoch 1/2 · step 5/10")
    p.clear()
    assert lines == ["  epoch 1/2 · step 5/10"]
    t = Progress(True, lines.append)
    t.show("epoch 1/2 · step 5/10")
    t.show("epoch 1/2 · step 6/10")
    t.clear()
    out = capsys.readouterr().out
    assert out.count("\r") == 4 and "\n" not in out and len(lines) == 1


def test_banner_and_epoch_table():
    assert "author: Yongchao Wu, email: 934313174@qq.com" in banner_lines()
    lines = []
    table = EpochTable(lines.append)
    table.header()
    m = {"E_mae": 1.5, "F_mae": 20.25, "S_mae": 0.125}
    table.row(3, 1e-3, 2.5, {"train": m, "valid": {}}, 65.0)
    assert lines[0] == "MAE: E meV/atom, F meV/Å, S GPa"
    assert lines[1].split() == ["epoch", "lr", "loss", "train_E", "train_F", "train_S",
                                "valid_E", "valid_F", "valid_S", "time"]
    assert lines[2].split() == ["3", "1.0e-03", "2.5", "1.50", "20.2", "0.1250",
                                "–", "–", "–", "0:01:05"]
