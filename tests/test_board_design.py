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
    ("icebreaker", "ice40", "ice40 model"),
    ("ulx3s_12f", "ecp5", "ecp5 model"),
    ("arty_a7_35", "xilinx7", "xilinx7 model"),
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


@pytest.mark.parametrize("board, device, dsp", [
    ("mojo_v3", "xc6slx9", 16), ("icebreaker", "ice40up5k", 8), ("ulx3s_12f", "lfe5u-12f", 28),
    ("ulx3s_25f", "lfe5u-25f", 28), ("ulx3s_45f", "lfe5u-45f", 72), ("ulx3s_85f", "lfe5u-85f", 156),
    ("arty_a7_35", "xc7a35t", 90), ("basys3", "xc7a35t", 90), ("max1000", "10m08", 24)])
def test_board_part_selects_its_device_and_dsp_budget(board, device, dsp):
    """The part string (LFE5U-25F-6BG381C, xc7a35ticsg324-1L) names the DEVICES entry; the ECP5 counts are the
    MULT18X18D nextpnr reports for the die."""
    from siliconize.board_design import board_defaults
    from siliconize.scheduling import DEVICES

    assert board_defaults(board)["fit"] == device
    assert DEVICES[device]["dsp"] == dsp


def test_a_failed_fit_check_is_not_silent_when_crowding_is_skipped(monkeypatch):
    """Crowding needs Yosys' LUT count of the board design; when that check fails the design is left as scheduled, and
    the compile says so (a warning) instead of leaving an optimistic timing estimate unannounced."""
    from types import SimpleNamespace

    from siliconize import board_design

    graph = SimpleNamespace(warnings=[], notes=[], is_stream=False, is_cycle=False)
    monkeypatch.setattr(board_design, "is_multicycle", lambda g: True)
    monkeypatch.setattr(board_design, "_board_fit", lambda *a, **k: None)
    out = board_design.fit_crowding(graph, "compiler", "d.py", "ulx3s_25f", lambda f: pytest.fail("recompiled"))
    assert out == (graph, "compiler")
    assert len(graph.warnings) == 1 and "fit check failed" in graph.warnings[0]
    assert "crowding not applied" in graph.warnings[0] and "optimistic" in graph.warnings[0]
