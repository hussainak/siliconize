# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""SDR SDRAM: the controller's parameters from a board's memory description, and the files of the controller.

The Verilog (``siliconize/hdl/sdram_ctrl.v``, module ``siliconize_sdram``) is one portable Verilog-2001 file for every
16-bit SDR SDRAM; everything chip- and board-specific is a parameter computed here from :class:`~siliconize.boards.spec.Memory`
(the datasheet times in ns) and the board's clock: nothing is set per design.
"""

from __future__ import annotations

import math
from pathlib import Path

import dataclasses

from .spec import Board, Port

HDL = Path(__file__).resolve().parent.parent / "hdl"
CONTROLLER = HDL / "sdram_ctrl.v"
MODEL = HDL / "sdram_model.v"          # behavioural chip for testbenches
BURST = 8                              # words per command
REFRESH_MARGIN = 0.9                   # refresh at 90% of the interval: a command in flight delays the refresh


def cycles(ns: float, clock_hz: int) -> int:
    """Whole clock cycles that cover `ns` (at least 1)."""
    return max(1, math.ceil(ns * clock_hz / 1e9 - 1e-9))


def parameters(board: Board) -> dict[str, int]:
    """The parameters of ``siliconize_sdram`` for `board`: geometry, CAS latency, every datasheet time in clock cycles."""
    m = board.memory
    if m is None or not m.controller:
        raise ValueError(f"board {board.name} has no SDR SDRAM with a known pinout")
    hz = board.clock_hz
    if m.data_width != 16:
        raise ValueError("the controller drives 16-bit SDRAMs")
    params = {
        "BA_BITS": (m.banks - 1).bit_length(), "ROW_BITS": m.row_bits, "COL_BITS": m.col_bits, "CL": m.cas_latency(hz),
        "INIT_REFS": m.init_refreshes,
        "INIT_CYCLES": cycles(m.t_init, hz), "RP": cycles(m.t_rp, hz), "RCD": cycles(m.t_rcd, hz),
        "RAS": cycles(m.t_ras, hz), "RFC": cycles(m.t_rfc, hz), "WR": max(cycles(m.t_wr, hz) if m.t_wr else 1, m.t_wr_ck),
        "REFI": max(1, int(m.refresh_ms * 1e-3 / m.refresh_rows * hz * REFRESH_MARGIN)),
    }
    if params["INIT_CYCLES"] > 0xFFFF or params["REFI"] > 0xFFFF:
        raise ValueError(f"{board.name}: the clock is too fast for the controller's 16-bit timers")
    return params


def words(board: Board) -> int:
    """16-bit words in the memory."""
    return board.memory.size_bytes // 2


def instance(board: Board, name: str = "sdram", **ports: str) -> str:
    """An instantiation of the controller with the board's parameters; `ports` maps port names to expressions."""
    head = ",\n".join(f"        .{k}({v})" for k, v in parameters(board).items())
    body = ",\n".join(f"        .{k}({v})" for k, v in ports.items())
    return f"    siliconize_sdram #(\n{head}\n    ) {name} (\n{body}\n    );"


def memory_ports(board: Board) -> tuple[Port, ...]:
    """The board top's ports to its SDRAM chip, from the pins in the catalog (named like the controller's ports)."""
    m = board.memory
    if m is None or not m.controller:
        raise ValueError(f"board {board.name} has no SDR SDRAM with a known pinout")
    return tuple(Port(f"sdram_{sig}", "mem_io" if sig == "dq" else "mem_out", pins, iostandard=m.iostandard, bus=len(pins) > 1,
                      comment=f"{m.part}: {sig}") for sig, pins in m.pins.items())


def with_memory(board: Board) -> Board:
    """`board` with the ports of its memory chip (what the board top, the constraints and the testbenches see)."""
    return dataclasses.replace(board, ports=board.ports + memory_ports(board))


def model_parameters(board: Board) -> str:
    """Parameters of ``sdram_model`` (the behavioural chip, siliconize/hdl/sdram_model.v) for `board`'s memory: the
    geometry the controller was given and the datasheet times in ns, which the model checks the controller against."""
    p, m = parameters(board), board.memory
    period = 1e9 / board.clock_hz
    t_wr = max(m.t_wr, m.t_wr_ck * period)
    return (f".PERIOD_NS({period}), .MIN_INIT_REFS({m.init_refreshes}), .BA_BITS({p['BA_BITS']}), .ROW_BITS({p['ROW_BITS']}), "
            f".COL_BITS({p['COL_BITS']}), .T_RCD_NS({m.t_rcd}), .T_RP_NS({m.t_rp}), .T_RAS_NS({m.t_ras}), .T_RFC_NS({m.t_rfc}), "
            f".T_WR_NS({t_wr}), .REFRESH_NS({m.refresh_ms * 1e6 / m.refresh_rows})")


def testbench_chip(board: Board, name: str = "chip") -> tuple[str, str]:
    """(wire declarations, chip instance) for a testbench around a board top that has the memory ports."""
    decl = "".join(f"    wire {f'[{p.width - 1}:0] ' if p.is_bus else ''}{p.name};\n" for p in memory_ports(board))
    inst = (f"    sdram_model #({model_parameters(board)}) {name} (.clk(sdram_clk), .cke(sdram_cke), .cs_n(sdram_cs_n), "
            ".ras_n(sdram_ras_n), .cas_n(sdram_cas_n), .we_n(sdram_we_n), .ba(sdram_ba), .a(sdram_a), .dqm(sdram_dqm), "
            ".dq(sdram_dq));\n")
    return decl, inst


def image_weights(wm: dict) -> list[int]:
    """The weights (signed int8) of a design's ``weight_memory`` (its image file), without the pad."""
    data = Path(wm["image"]).read_bytes()[:wm["bytes"]]
    return [b - 256 if b > 127 else b for b in data]


def interleave(elements, wm: dict) -> list:
    """What the memory makes of a stream of input elements (tuples): the weights after every ``inputs`` elements.  The
    golden model of a streamed-weight design runs on this; the board takes the elements alone."""
    weights = [(w,) for w in image_weights(wm)]
    n0 = wm["inputs"]
    out = []
    for i in range(0, len(elements), n0):
        out += list(elements[i:i + n0])
        if len(elements[i:i + n0]) == n0:
            out += weights
    return out
