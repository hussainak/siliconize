# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""What is built for a board is what the host and the Device `fpga` target simulate: same design hash.

`siliconize SOURCE --board B` compiles with the board's defaults and pipelines a single-cycle design to the board's
clock; `siliconize.host --port sim` and `device.open(..., target="fpga")` must build that same design
(siliconize/board_design.py), or the board's identity check refuses it.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from siliconize import device
from siliconize.cli import main as cli_main
from siliconize.host import main as host_main

ROOT = Path(__file__).resolve().parent.parent
QUO = "from siliconize import UInt\n\n\ndef quo(a: UInt[16], b: UInt[16]) -> UInt[16]:\n    return a // (b | 1)\n"


def _build(source: Path, out: Path) -> None:
    assert cli_main([str(source), "--board", "mojo_v3", "--lint", "-o", str(out)]) == 0


def test_pipelined_single_cycle_design_matches_on_the_simulated_board(tmp_path, capsys):
    src = tmp_path / "quo.py"
    src.write_text(QUO)
    _build(src, tmp_path / "b")
    assert "latency 5 cycle" in capsys.readouterr().out          # it really is pipelined to the 50 MHz
    layout = tmp_path / "b" / "quo_board.json"
    assert host_main([str(layout), "--port", "sim", "--source", str(src), "--limit", "30"]) == 0
    with device.open(src, target="fpga", port="sim", board="mojo_v3") as dev:       # (same identity check, through the Device API)
        assert dev.quo(100, 7) == 14


def test_multi_cycle_design_matches_on_the_simulated_board(tmp_path):
    src = ROOT / "examples" / "gcd.py"
    _build(src, tmp_path)
    assert host_main([str(tmp_path / "gcd_board.json"), "--port", "sim", "--source", str(src), "--limit", "30"]) == 0


# --- the delay model of a board ----------------------------------------------------------------------------


@pytest.mark.parametrize("board, model, label", [
    ("mojo_v3", "spartan6", "spartan6 model"),
    ("icebreaker", "ice40", "ice40 model, not calibrated"),
    ("ulx3s_12f", "ecp5", "ecp5 model, not calibrated"),
    ("arty_a7_35", "xilinx7", "xilinx7 model, not calibrated"),
    ("tangnano9k", "spartan6", "estimate (no calibrated model for gw1n; spartan6 delays)"),
])
def test_every_board_has_one_delay_model_and_says_which(board, model, label):
    from siliconize.board_design import board_defaults, delay_family, delay_model_label

    assert delay_family(board) == board_defaults(board)["family"] == model
    assert delay_model_label(board) == label


def test_no_board_family_falls_back_silently():
    """Every family in the catalog either has a delay model or is labelled as estimated with another's."""
    from siliconize import boards, timing
    from siliconize.board_design import delay_family, delay_model_label

    for name in boards.names():
        own = delay_family(name) in (boards.get(name).family, "xilinx7") and delay_family(name) in timing.FAMILIES
        assert own or boards.get(name).family in delay_model_label(name), name


@pytest.mark.parametrize("board, model", [("mojo_v3", "spartan6"), ("icebreaker", "ice40"), ("ulx3s_12f", "ecp5")])
def test_a_design_is_scheduled_with_the_delay_model_of_its_board(board, model, tmp_path):
    """The scheduler's header names the model it used: the board family's, as the pipeliner's does."""
    from siliconize.board_design import compile_board_design

    _, _, loop = compile_board_design(ROOT / "examples" / "gcd.py", "gcd", board)
    assert f"ns, {model})" in next(line for line in loop.splitlines() if "schedule: clock" in line)
    (tmp_path / "quo.py").write_text(QUO)
    _, _, pipe = compile_board_design(tmp_path / "quo.py", "quo", board)
    assert f" on {model} " in next(line for line in pipe.splitlines() if "Pipelined datapath" in line)
