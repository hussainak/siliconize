# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""Protocol examples: UART and I2C written as stream functions.

Each is checked Python = IR model = Verilator RTL (random gaps and stalls, lint clean) = the Xilinx
XST netlist, on designed streams (valid frames, glitches, framing errors, idle) as well as the
random ones.  The loopbacks check the pairs against each other: bytes -> UART line -> bytes, and
(address, data) -> I2C waveform -> decoded bytes.
"""

import re
import random

import pytest

from siliconize.frontend import compile_file
from siliconize.stream import (emit_stream, emit_stream_testbench, example_streams, python_stream, stream_inputs,
                           stream_vectors)
from siliconize.tools import simulate

from .helpers import EXAMPLES, check_rtl, ise_unavailable, needs_sim, sim_cache  # noqa: F401  (autouse fixture)

UART, I2C = EXAMPLES / "uart.py", EXAMPLES / "i2c.py"
DESIGNS = [(UART, "uart_tx"), (UART, "uart_rx"), (I2C, "i2c_write"), (I2C, "i2c_decode")]


def _compile(src, top):
    g, c = compile_file(src, top)
    return g, getattr(c.module, g.name)


def _mods():
    from examples import i2c, uart

    return uart, i2c


def designed_streams(g):
    """The streams the example module provides (STREAM_EXAMPLES): real frames, glitches, framing errors."""
    uart, i2c = _mods()
    return example_streams(uart if g.name.startswith("uart") else i2c, g)


def _write(d, g, fn, streams):
    outs = [python_stream(fn, g, s) for s in streams]
    (d / "d.v").write_text(emit_stream(g, g.name)[0])
    fi, fo, ni, no = stream_vectors(g, streams, outs)
    (d / "i.hex").write_text(fi)
    (d / "o.hex").write_text(fo)
    (d / "tb.v").write_text(emit_stream_testbench(g, ni, no, "i.hex", "o.hex"))
    return outs


@pytest.mark.parametrize("case", DESIGNS, ids=[c[1] for c in DESIGNS])
def test_model_matches_python(case):
    g, fn = _compile(*case)
    assert g.is_stream
    for s in designed_streams(g) + stream_inputs(g, 300, seed=3):
        assert g.run_stream(s) == python_stream(fn, g, s)


def test_uart_loopback_python_and_ir():
    uart, _ = _mods()
    gtx, _ = _compile(UART, "uart_tx")
    grx, _ = _compile(UART, "uart_rx")
    data = [0, 255, 0x55, 0xAA, 0x80, 1] + [random.Random(2).randrange(256) for _ in range(40)]
    assert list(uart.uart_rx(uart.uart_tx(data))) == [(b, 0) for b in data]
    line = gtx.run_stream([(b,) for b in data])
    assert len(line) == len(data) * 10 * uart.OS
    assert grx.run_stream(line) == [(b, 0) for b in data]
    # a receiver also copes with idle time between frames
    gap = [s for b in data[:8] for s in list(uart.uart_tx([b])) + [1] * 7]
    assert list(uart.uart_rx(gap)) == [(b, 0) for b in data[:8]]
    # a stop bit of 0 is flagged, and the byte is still delivered
    bad = list(uart.uart_tx([0x42]))
    bad[9 * uart.OS + uart.OS // 2] = 0
    assert list(uart.uart_rx(bad)) == [(0x42, 1)]


def test_i2c_loopback_python_and_ir():
    uart, i2c = _mods()
    cmds = [(0x50, 0xA5), (0x00, 0x00), (0x7F, 0xFF), (0x3C, 0x81)]
    wave = list(i2c.i2c_write(cmds))
    assert list(i2c.i2c_decode(wave)) == [x for a, d in cmds for x in ((1, a << 1), (0, d))]
    gw, _ = _compile(I2C, "i2c_write")
    gd, _ = _compile(I2C, "i2c_decode")
    assert gd.run_stream(gw.run_stream(cmds)) == [x for a, d in cmds for x in ((1, a << 1), (0, d))]
    # SCL and SDA never change in the same sample; SDA changes while SCL is high only at START and STOP
    high = 0
    for (s0, d0), (s1, d1) in zip(wave, wave[1:]):
        assert s0 == s1 or d0 == d1
        high += s0 == s1 == 1 and d0 != d1
    assert high == 2 * len(cmds)


@needs_sim
@pytest.mark.parametrize("case", DESIGNS, ids=[c[1] for c in DESIGNS])
def test_rtl_simulation_and_lint(tmp_path, case):
    g, fn = _compile(*case)
    _write(tmp_path, g, fn, designed_streams(g) + stream_inputs(g, 200, seed=4))
    check_rtl(tmp_path, g.name)


@needs_sim
def test_loopback_rtl(tmp_path):
    """RTL of the transmitter, then RTL of the receiver fed with what the transmitter's RTL produced
    (the RTL of each is checked against Python above; this runs the two end to end)."""
    uart, _ = _mods()
    data = [random.Random(9).randrange(256) for _ in range(25)]
    gtx, ftx = _compile(UART, "uart_tx")
    grx, frx = _compile(UART, "uart_rx")
    d1, d2 = tmp_path / "tx", tmp_path / "rx"
    d1.mkdir()
    d2.mkdir()
    line = _write(d1, gtx, ftx, [[(b,) for b in data]])[0]
    assert simulate(d1, "d.v", "tb.v", gtx.name, "verilator").ok          # RTL tx produces exactly `line`
    rx_in = [(s,) if not isinstance(s, tuple) else s for s in line]
    outs = _write(d2, grx, frx, [rx_in])[0]
    assert outs == [(b, 0) for b in data]
    assert simulate(d2, "d.v", "tb.v", grx.name, "verilator").ok


@pytest.mark.skipif(ise_unavailable() is not None, reason=str(ise_unavailable()))
@pytest.mark.parametrize("case", DESIGNS, ids=[c[1] for c in DESIGNS])
def test_ise_netlist_matches_python(case, ise_dir):
    """XST's netlist of each protocol design matches the Python generator (UNISIM models)."""
    from siliconize.vendors import ise

    g, fn = _compile(*case)
    d = ise_dir
    streams = designed_streams(g) + stream_inputs(g, 100, seed=2)
    outs = [python_stream(fn, g, s) for s in streams]
    (d / f"{g.name}.v").write_text(emit_stream(g, g.name)[0])
    fi, fo, ni, no = stream_vectors(g, streams, outs)
    (d / "i.hex").write_text(fi)
    (d / "o.hex").write_text(fo)
    (d / f"tb_{g.name}.v").write_text(emit_stream_testbench(g, ni, no, "i.hex", "o.hex"))
    result = ise.netlist_check(d, f"{g.name}.v", g.name, f"tb_{g.name}.v")
    assert result.ok, result.summary


@needs_sim
@pytest.mark.parametrize("top", ["uart_tx", "i2c_write"])
def test_board_simulation_many_narrow_outputs(tmp_path, capsys, top):
    """Whole Mojo board design over the UART link, for streams with 40 / 77 one-byte outputs per
    input: the output FIFO fills and wraps (regression: the frame being sent must not be overwritten)."""
    from siliconize.cli import main

    src = UART if top.startswith("uart") else I2C
    assert main([str(src), "--top", top, "-o", str(tmp_path), "--board", "mojo_v3", "--sim", "--vectors", "200"]) == 0
    out = capsys.readouterr().out
    assert re.search(r"board simulation \((verilator|iverilog), UART at 500000 baud\): PASS", out), out[-1500:]


@needs_sim
@pytest.mark.parametrize("top, least", [("uart_rx", 60), ("i2c_decode", 30)])
def test_board_check_decodes_real_frames(tmp_path, capsys, top, least):
    """The stream decoders' board check gets the module's own streams (STREAM_EXAMPLES), so it decodes many
    frames (random line samples decode 20 / 4 outputs): in the golden streams the host runs on the board,
    in the RTL testbench and in the board-level simulation."""
    import json

    from siliconize.cli import main

    src = UART if top.startswith("uart") else I2C
    assert main([str(src), "--top", top, "-o", str(tmp_path), "--board", "mojo_v3", "--sim"]) == 0
    assert re.search(r"board simulation \((verilator|iverilog), UART at 500000 baud\): PASS", capsys.readouterr().out)
    layout = json.loads(next(tmp_path.glob("*_board.json")).read_text())
    golden = json.loads((tmp_path / layout["golden_streams"]).read_text())
    assert sum(len(o) for o in golden["outputs"]) >= least
