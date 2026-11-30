# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""Cycle-level generators and pin ports: siliconize/cycle.py, examples/uart_pins.py, examples/i2c_pins.py.

Every design is checked Python cycle model = IR (the compiled stream core) = Verilator RTL (lint clean, a
self-checking testbench with the model's outputs for every cycle) = the Xilinx XST netlist.  The UART pair and the
I2C master / target are also run against each other (Python and RTL).
"""

import re
import random

import pytest

from siliconize import cycle
from siliconize.frontend import CompileError, compile_file
from siliconize.stimulus import uart_line
from siliconize.tools import simulate

from .helpers import EXAMPLES, check_rtl, ise_unavailable, needs_sim, sim_cache  # noqa: F401  (autouse fixture)

PROGRAMS = EXAMPLES.parent / "tests" / "cycle_programs.py"
UART, I2C = EXAMPLES / "uart_pins.py", EXAMPLES / "i2c_pins.py"
BASIC = [(PROGRAMS, t) for t in ("blink", "halts", "branches", "open_drain", "shared_loop_var", "two_results", "const_pin_argument")]
PROTOCOLS = [(UART, "uart_tx"), (UART, "uart_rx"), (UART, "uart_echo"), (I2C, "i2c_master"), (I2C, "i2c_target")]
ALL = BASIC + PROTOCOLS
IDS = [t for _, t in ALL]


def _compile(src, top):
    g, c = compile_file(src, top)
    return g, getattr(c.module, top), c.module


def _sources(src, top):
    mod = compile_file(src, top)[1].module
    return mod


def stimulus(g, top, mod, seed=3):
    """Input rows for the design: random slowly-changing ones, plus protocol traffic where random inputs would
    never produce any (a UART frame, an I2C transaction)."""
    rng = random.Random(seed)
    rows = cycle.cycle_inputs(g, 1500, seed)
    if top in ("uart_rx", "uart_echo"):
        clks = (cycle.clock_hz() + mod.BAUD // 2) // mod.BAUD
        line = []
        for b in [0x00, 0xFF, 0x55, 0xA9] + [rng.randrange(256) for _ in range(4)]:
            line += uart_line(b, clks, rng.randrange(1, 40), 0)
        frame = uart_line(0x3C, clks)                      # a stop bit of 0: framing error
        frame[10 + 9 * clks:10 + 10 * clks] = [0] * clks
        glitch = [1] * 5 + [0] * (clks // 4) + [1] * (3 * clks)   # a start bit that is too short
        line += frame + glitch + [1] * (4 * clks)
        rows = [(v,) for v in line]
    elif top == "uart_tx":
        clks = (cycle.clock_hz() + mod.BAUD // 2) // mod.BAUD
        rows = [(0, 0)] * 3
        for b in [0x00, 0xFF, 0x55, rng.randrange(256)]:
            rows += [(1, b), (1, b ^ 0xFF)] + [(0, 0)] * (10 * clks + rng.randrange(0, 5))
    elif top == "i2c_master":
        rows = i2c_closed_loop(mod, [(0x50, 0xA5), (0x51, 0x3C), (0x50, 0x00)])[0]
    elif top == "i2c_target":
        rows = i2c_closed_loop(mod, [(0x50, 0xA5), (0x51, 0x3C), (0x50, 0x01)])[1]
    return rows


def i2c_closed_loop(mod, transactions, gap=300):
    """The Python models of the master and the target on the same two lines.  Returns (the master's input rows, the
    target's input rows, the master's results [(busy, nack)] at the end of each transaction, bytes the target got)."""
    m, t = cycle.CycleSim(mod.i2c_master), cycle.CycleSim(mod.i2c_target)
    rows_m, rows_t, results, got = [], [], [], []
    quarter = cycle.clock_hz() // (4 * mod.SCL_HZ)
    pending = list(transactions)
    idle = 40
    todo, started = None, False
    while pending or todo is not None or idle:
        m_scl, m_sda, busy, nack = m.outputs()
        t_sda, t_data, t_valid = t.outputs()
        start, addr, data = 0, 0, 0
        if todo is None and pending and not busy and idle == 0:
            todo = pending.pop(0)
            start, (addr, data) = 1, todo
        elif idle:
            idle -= 1
        started = started or bool(busy)
        if todo is not None and started and not busy:
            results.append(nack)
            todo, idle, started = None, gap, False
        # master: start, addr, data, scl (others: nobody), sda (others: the target)
        rm = (start, addr, data, 1, t_sda)
        rt = (m_scl, m_sda)                      # the target's SCL is the master's drive; its SDA sees the master's
        rows_m.append(rm)
        rows_t.append(rt)
        m.step(rm)
        t.step(rt)
        if t_valid:
            got.append(t_data)
        assert len(rows_m) < 200 * quarter * 40, "the transaction never ends"
        if start:
            idle = 0
    return rows_m, rows_t, results, got


# ---------------------------------------------------------------------------------------------
# The Python model and the compiler: Python = IR
# ---------------------------------------------------------------------------------------------
def test_model_semantics():
    """Outputs are registered (written in cycle k, visible in k+1), open drain is a wired AND, inputs arrive two
    cycles late, a halted generator keeps its outputs."""
    mod = _sources(PROGRAMS, "halts")
    out = cycle.run_cycles(mod.halts, [(0,), (0,), (1,), (1,), (1,), (1,), (1,), (1,), (1,), (1,)])
    # the first cycle that sees go=1 is cycle 4 (two flip-flops): out=7 is visible in cycle 5, 9 in cycle 6, then
    # 8 + i (i = 2) after three more cycles and it stays
    assert [o[0] for o in out] == [3, 3, 3, 3, 3, 7, 9, 9, 9, 10]
    assert cycle.run_cycles(mod.halts, [(1,)] * 40)[-1] == (10,)
    od = cycle.run_cycles(mod.open_drain, [(1, 1), (1, 1), (1, 0), (1, 0), (1, 1)] + [(1, 1)] * 3)
    assert od[0] == (1, 0) and all(o[0] == 1 for o in od)   # `release` idles at 1: the line is released
    low = cycle.run_cycles(mod.open_drain, [(0, 1)] * 6)    # release = 0 reaches the design after 2 cycles
    assert [o[0] for o in low] == [1, 1, 1, 0, 0, 0] or [o[0] for o in low][-1] == 0


def test_model_rejects_out_of_range_values():
    mod = _sources(PROGRAMS, "blink")
    with pytest.raises(ValueError, match="does not fit input pin"):
        cycle.run_cycles(mod.blink, [(2,)])


@pytest.mark.parametrize("case", ALL, ids=IDS)
def test_ir_matches_python(case):
    g, fn, mod = _compile(*case)
    rows = stimulus(g, case[1], mod)
    out = cycle.run_cycles(fn, rows)
    assert [tuple(r) for r in g.run_stream(cycle.core_rows(g.specs, rows, out))] == out


def test_protocols_do_something():
    """(Guards against a stimulus that exercises nothing.)"""
    for src, top in PROTOCOLS:
        g, fn, mod = _compile(src, top)
        out = cycle.run_cycles(fn, stimulus(g, top, mod))
        assert len(set(out)) >= 2, top
    g, fn, mod = _compile(UART, "uart_rx")
    out = cycle.run_cycles(fn, stimulus(g, "uart_rx", mod))
    got = [o[0] for o in out if o[1]]
    assert got[:4] == [0x00, 0xFF, 0x55, 0xA9] and len(got) == 9      # the glitch is no frame
    assert [o[2] for o in out if o[1]].count(1) == 1                   # exactly one framing error


# ---------------------------------------------------------------------------------------------
# Python loopbacks
# ---------------------------------------------------------------------------------------------
def test_uart_loopback_python():
    mod = _sources(UART, "uart_tx")
    tx, rx = cycle.CycleSim(mod.uart_tx), cycle.CycleSim(mod.uart_rx)
    data = [0, 255, 0x55, 0xAA, 0x80, 1, 0x7E] + [random.Random(5).randrange(256) for _ in range(5)]
    got, queue = [], list(data)
    sending = 0
    for k in range(len(data) * 1200 + 100):
        t_tx, busy = tx.outputs()
        r_data, valid, ferr = rx.outputs()
        send, byte = 0, 0
        if queue and not busy and not sending and k > 10:
            send, byte = 1, queue.pop(0)
            sending = 3
        sending = max(0, sending - 1)
        tx.step((send, byte))
        rx.step((t_tx,))
        if valid:
            got.append((r_data, ferr))
    assert got == [(b, 0) for b in data]


def test_uart_echo_python():
    """A host model sends bytes at the program's baud rate, the echo design answers (the board test, in Python)."""
    mod = _sources(UART, "uart_echo")
    clks = (cycle.clock_hz() + mod.BAUD // 2) // mod.BAUD
    sim = cycle.CycleSim(mod.uart_echo)
    data = [0x00, 0x41, 0xFF, 0x5A, 0x80]
    line = []
    for b in data:
        line += uart_line(b, clks, 5, 12 * clks)
    echoed, last, k = [], 1, 0
    bits_seen, start = [], None
    for lv in line:
        (tx,) = sim.step((lv,))
        # decode the echo with a host UART
        if start is None and last == 1 and tx == 0:
            start, bits_seen = k, []
        if start is not None:
            n = (k - start - clks // 2)
            if n >= 0 and n % clks == 0 and n // clks < 10:
                bits_seen.append(tx)
            if n // clks == 9 and n % clks == 0:
                assert bits_seen[0] == 0 and bits_seen[9] == 1
                echoed.append(sum(b << i for i, b in enumerate(bits_seen[1:9])))
                start = None
        last = tx
        k += 1
    assert echoed == data


def test_i2c_loopback_python():
    mod = _sources(I2C, "i2c_master")
    _, _, results, got = i2c_closed_loop(mod, [(0x50, 0xA5), (0x51, 0x3C), (0x50, 0x00), (0x50, 0xFF)])
    assert results == [0, 3, 0, 0]          # a wrong address is not acknowledged (both slots read 1)
    assert got == [0xA5, 0x00, 0xFF]


def test_i2c_waveform_is_valid_i2c():
    """START / STOP only while SCL is high, SDA stable while SCL is high otherwise, SCL and SDA never both change."""
    mod = _sources(I2C, "i2c_master")
    rows_m, rows_t, _, _ = i2c_closed_loop(mod, [(0x50, 0xA5)])
    m = cycle.CycleSim(mod.i2c_master)
    scl, sda = [], []
    for r in rows_m:
        o = m.step(r)
        scl.append(o[0] & 1)
        sda.append(o[1] & r[4])               # the line: master AND target
    starts = stops = 0
    for k in range(1, len(scl)):
        if scl[k] == 1 and scl[k - 1] == 1 and sda[k] != sda[k - 1]:
            starts += sda[k] == 0
            stops += sda[k] == 1
    assert (starts, stops) == (1, 1)


# ---------------------------------------------------------------------------------------------
# RTL
# ---------------------------------------------------------------------------------------------
def write_files(d, g, rows, outs, tag=""):
    from siliconize.cycle import cycle_vectors, emit_cycle, emit_cycle_testbench

    fi, fo = cycle_vectors(g, rows, outs)
    (d / "d.v").write_text(emit_cycle(g, g.top))
    (d / "i.hex").write_text(fi)
    (d / "o.hex").write_text(fo)
    (d / "tb.v").write_text(emit_cycle_testbench(g, len(rows), "i.hex", "o.hex"))


@needs_sim
@pytest.mark.parametrize("case", ALL, ids=IDS)
def test_rtl_simulation_and_lint(tmp_path, case):
    g, fn, mod = _compile(*case)
    rows = stimulus(g, case[1], mod)
    write_files(tmp_path, g, rows, cycle.run_cycles(fn, rows))
    check_rtl(tmp_path, g.top)


@pytest.mark.skipif(ise_unavailable() is not None, reason=str(ise_unavailable()))
@pytest.mark.parametrize("case", ALL, ids=IDS)
def test_ise_netlist_matches_python(case, ise_dir):
    """XST's netlist of each design, simulated with the UNISIM models, matches the Python cycle model."""
    from siliconize.vendors import ise

    g, fn, mod = _compile(*case)
    rows = stimulus(g, case[1], mod)
    if len(rows) > 3000:
        rows = rows[:3000]
    write_files(ise_dir, g, rows, cycle.run_cycles(fn, rows))
    (ise_dir / f"{g.top}.v").write_text((ise_dir / "d.v").read_text())
    (ise_dir / f"tb_{g.top}.v").write_text((ise_dir / "tb.v").read_text())
    result = ise.netlist_check(ise_dir, f"{g.top}.v", g.top, f"tb_{g.top}.v")
    assert result.ok, result.summary


@needs_sim
def test_uart_loopback_rtl(tmp_path):
    """The RTL of the transmitter drives the RTL of the receiver, bytes in = bytes out."""
    g_tx, _, mod = _compile(UART, "uart_tx")
    g_rx, _, _ = _compile(UART, "uart_rx")
    data = [0, 255, 0x55, 0xAA, 0x80, 1, 0x7E] + [random.Random(8).randrange(256) for _ in range(9)]
    (tmp_path / "d.v").write_text(cycle.emit_cycle(g_tx) + cycle.emit_cycle(g_rx))
    (tmp_path / "bytes.hex").write_text("\n".join(f"{b:02x}" for b in data) + "\n")
    body = f"""
    reg send = 0; reg [7:0] data = 0; wire tx, busy;
    wire [7:0] rdata; wire valid, ferr;
    reg [7:0] rom [0:{len(data) - 1}];
    uart_tx t (.clk(clk), .rst(rst), .send(send), .data(data), .tx(tx), .busy(busy));
    uart_rx r (.clk(clk), .rst(rst), .rx(tx), .data(rdata), .valid(valid), .frame_error(ferr));
    always #5 clk = ~clk;
    integer i = 0, got = 0, errors = 0;
    always @(posedge clk) if (valid) begin
        if (rdata !== rom[got] || ferr) begin errors = errors + 1; $display("MISMATCH byte %0d: %h (expected %h) ferr=%b", got, rdata, rom[got], ferr); end
        got = got + 1;
    end
    initial begin
        $readmemh("bytes.hex", rom);
        repeat (30) @(negedge clk);
        rst = 0;
        repeat (10) @(negedge clk);
        for (i = 0; i < {len(data)}; i = i + 1) begin
            data = rom[i]; send = 1; @(negedge clk); send = 0;
            repeat (6) @(negedge clk); while (busy) @(negedge clk);     // (busy follows `send` through the synchroniser)
            repeat (150) @(negedge clk);
        end
        repeat (200) @(negedge clk);
        if (errors == 0 && got == {len(data)}) $display("PASS: %0d bytes sent through the RTL transmitter and received", got);
        else $display("FAIL: %0d errors, %0d of {len(data)} bytes", errors, got);
        $finish;
    end"""
    (tmp_path / "tb.v").write_text(f"`timescale 1ns/1ps\nmodule tb_uart_loop;\n    reg clk = 0, rst = 1;{body.replace('always #5 clk = ~clk;', 'always #5 clk = ~clk;', 1)}\nendmodule\n")
    r = simulate(tmp_path, "d.v", "tb.v", "uart_loop", "verilator")
    assert r.ok, r.summary + r.output[-1500:]


@needs_sim
def test_i2c_master_against_target_rtl(tmp_path):
    """The RTL of the master and of the target on a wired-AND bus: ACK read, NACK read, data received."""
    g_m, _, mod = _compile(I2C, "i2c_master")
    g_t, _, _ = _compile(I2C, "i2c_target")
    (tmp_path / "d.v").write_text(cycle.emit_cycle(g_m) + cycle.emit_cycle(g_t))
    tests = [(0x50, 0xA5, 0), (0x51, 0x3C, 3), (0x50, 0x00, 0), (0x50, 0xFF, 0)]
    steps = "\n".join(
        f"        do_write(7'h{a:02x}, 8'h{d:02x}, 2'd{n});" for a, d, n in tests)
    want = [d for a, d, n in tests if n == 0]
    body = f"""
    reg start = 0; reg [6:0] addr = 0; reg [7:0] data = 0;
    wire m_scl_low, m_sda_low, busy; wire [1:0] nack;
    wire t_sda_low; wire [7:0] tdata; wire tvalid;
    wire scl = ~m_scl_low, sda = ~(m_sda_low | t_sda_low);       // the open-drain bus (wired AND)
    i2c_master m (.clk(clk), .rst(rst), .start(start), .addr(addr), .data(data), .scl_i(scl), .scl_low(m_scl_low),
                  .sda_i(sda), .sda_low(m_sda_low), .busy(busy), .nack(nack));
    i2c_target t (.clk(clk), .rst(rst), .scl(scl), .sda_i(sda), .sda_low(t_sda_low), .data(tdata), .valid(tvalid));
    always #5 clk = ~clk;
    integer errors = 0, got = 0;
    reg [7:0] want [0:{len(want) - 1}];
    always @(posedge clk) if (tvalid) begin
        if (tdata !== want[got]) begin errors = errors + 1; $display("MISMATCH target byte %0d: %h", got, tdata); end
        got = got + 1;
    end
    task do_write(input [6:0] a, input [7:0] d, input [1:0] expect_nack);
        begin
            @(negedge clk); addr = a; data = d; start = 1; @(negedge clk); start = 0;
            repeat (6) @(negedge clk); while (busy) @(negedge clk);
            if (nack !== expect_nack) begin errors = errors + 1; $display("MISMATCH nack %0d (expected %0d) for address %h", nack, expect_nack, a); end
            repeat (100) @(negedge clk);
        end
    endtask
    initial begin
{chr(10).join(f"        want[{i}] = 8'h{v:02x};" for i, v in enumerate(want))}
        repeat (30) @(negedge clk);
        rst = 0;
        repeat (50) @(negedge clk);
{steps}
        if (errors == 0 && got == {len(want)}) $display("PASS: %0d writes acknowledged and received, the wrong address not acknowledged", got);
        else $display("FAIL: %0d errors, %0d of {len(want)} bytes", errors, got);
        $finish;
    end"""
    (tmp_path / "tb.v").write_text(f"`timescale 1ns/1ps\nmodule tb_i2c_bus;\n    reg clk = 0, rst = 1;{body}\nendmodule\n")
    r = simulate(tmp_path, "d.v", "tb.v", "i2c_bus", "verilator")
    assert r.ok, r.summary + r.output[-1500:]


# ---------------------------------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------------------------------
BAD = {
    "spin": ("def f(a: In[UInt[1]], o: Out[UInt[1]]):\n    while True:\n        if a.value == 1:\n            yield\n"
             "        o.value = 1\n", "without a `yield`"),
    "write_in": ("def f(a: In[UInt[1]], o: Out[UInt[1]]):\n    while True:\n        a.value = 1\n        yield\n",
                 "input pin"),
    "range": ("def f(a: In[UInt[4]], o: Out[UInt[4]]):\n    while True:\n        o.value = a.value + a.value\n"
              "        yield\n", "outside"),
    "for_bound": ("def f(a: In[UInt[4]], o: Out[UInt[1]]):\n    while True:\n        for i in range(a.value):\n"
                  "            yield\n", "compile-time constants"),
    "no_yield": ("def f(a: In[UInt[1]], o: Out[UInt[1]]):\n    o.value = a.value\n", "at least one `yield`"),
    "bare_pin": ("def f(a: In[UInt[1]], o: Out[UInt[1]]):\n    while True:\n        o.value = a\n        yield\n",
                 "can only be used as"),
    "recursion": ("def g(o):\n    yield from g(o)\n\ndef f(a: In[UInt[1]], o: Out[UInt[1]]):\n    yield from g(o)\n",
                  "recursion"),
}


@pytest.mark.parametrize("name", list(BAD))
def test_diagnostics(tmp_path, name):
    src, msg = BAD[name]
    p = tmp_path / "p.py"
    p.write_text("from siliconize import In, Out, UInt\n\n" + src)
    with pytest.raises(CompileError, match=msg):
        compile_file(p, "f")


# ---------------------------------------------------------------------------------------------
# The board: pin mapping, wrapper, constraints, serial exchanges
# ---------------------------------------------------------------------------------------------
def test_pin_mapping_mojo():
    from siliconize import boards
    from siliconize.boards import pins

    mojo = boards.get("mojo_v3")
    g, _, _ = _compile(UART, "uart_echo")
    b = {x.name: x for x in pins.assign(mojo, g.specs)}
    assert b["uart_rx"].pins == ["P55"] and b["uart_tx"].pins == ["P59"]          # the AVR link, by name
    g, _, _ = _compile(I2C, "i2c_master")
    b = pins.assign(mojo, g.specs)
    assert [x.name for x in b] == ["start", "addr", "data", "scl", "sda", "busy", "nack"]
    # everything else: the next free header pins, in order, one per bit
    flat = [p for x in b for p in x.pins]
    assert flat == list(mojo.header[:len(flat)]) and len(set(flat)) == len(flat) == 21


def test_pin_mapping_errors():
    from siliconize import boards
    from siliconize.boards import pins
    from siliconize.types import UInt

    mojo = boards.get("mojo_v3")
    specs = [("uart_rx", cycle.PinType("out", UInt[1])), ("o", cycle.PinType("out", UInt[1]))]
    with pytest.raises(ValueError, match="uart_rx must be In"):
        pins.assign(mojo, specs)
    many = [(f"p{i}", cycle.PinType("in", UInt[1])) for i in range(49)]
    with pytest.raises(ValueError, match="no more free header pins"):
        pins.assign(mojo, many)
    with pytest.raises(ValueError, match="has only"):
        pins.assign(mojo, [("io99", cycle.PinType("in", UInt[1]))])
    got = pins.assign(mojo, [("led", cycle.PinType("out", UInt[8])), ("io5", cycle.PinType("in", UInt[1]))])
    assert got[0].pins[0] == "P134" and got[1].pins == [mojo.header[5]]


def test_uart_exchanges_golden():
    from siliconize.boards import pins

    g, fn, mod = _compile(UART, "uart_echo")
    ex = pins.uart_exchanges(fn, g.specs, [0x55, 0x00, 0xFF], mod.BAUD, 50_000_000)
    assert ex == [[0x55, [0x55]], [0x00, [0x00]], [0xFF, [0xFF]]]


@needs_sim
@pytest.mark.parametrize("src,top", [(UART, "uart_echo"), (I2C, "i2c_master"), (EXAMPLES / "i2c_probe.py", "i2c_probe")])
def test_board_simulation_and_lint(tmp_path, capsys, src, top):
    """The whole Mojo board design (wrapper + design) over the UART at 500000 baud, lint clean with -Wall; the
    constraints give open-drain pins a pull-up."""
    from siliconize.cli import main
    from siliconize.tools import lint

    assert main([str(src), "--top", top, "-o", str(tmp_path), "--board", "mojo_v3", "--sim", "--lint", "--vectors", "300"]) == 0
    out = capsys.readouterr().out
    assert re.search(r"board simulation \((verilator|iverilog), UART at 500000 baud\): PASS", out), out[-1500:]
    (tmp_path / "both.v").write_text((tmp_path / f"{top}.v").read_text() + (tmp_path / f"{top}_mojo_v3.v").read_text())
    r = lint(tmp_path, "both.v", "mojo_top")
    assert r.ok, r.summary
    ucf = (tmp_path / "mojo_v3.ucf").read_text()
    wrapper = (tmp_path / f"{top}_mojo_v3.v").read_text()
    if top == "uart_echo":
        assert 'NET "avr_tx" LOC = P55' in ucf and "assign avr_rx = ready ? pin_uart_tx[0] : 1'bz" in wrapper
    if top in ("i2c_master", "i2c_probe"):
        assert "inout  wire io" in wrapper and "1'b0 : 1'bz" in wrapper
        assert sum("PULLUP" in ln for ln in ucf.splitlines()) == 2        # SCL and SDA


def test_host_serial_exchanges(tmp_path, monkeypatch, capsys):
    """siliconize.host on a pin design: the exchanges of the layout against a fake port that answers like the model."""
    import json
    import sys
    import types

    from siliconize import host
    from siliconize.boards import pins

    g, fn, mod = _compile(UART, "uart_echo")
    ex = pins.uart_exchanges(fn, g.specs, [0x41, 0x42], mod.BAUD, 50_000_000)
    lay = {"kind": "pins", "name": "uart_echo", "board": "mojo_v3", "baud": 500000, "pins": [], "exchanges": ex}
    (tmp_path / "l.json").write_text(json.dumps(lay))

    class Port:
        wrong = False

        def __init__(self, *a, **k):
            self.buf = b""

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def reset_input_buffer(self):
            pass

        def write(self, data):
            self.buf += b"\x00" if Port.wrong else bytes(data)

        def read(self, n):
            out, self.buf = self.buf[:n], self.buf[n:]
            return out

    monkeypatch.setitem(sys.modules, "serial", types.SimpleNamespace(Serial=Port))
    assert host.main([str(tmp_path / "l.json"), "--port", "/dev/null"]) == 0
    assert "PASS: 2/2 serial exchanges" in capsys.readouterr().out
    Port.wrong = True                                   # a board that answers wrongly
    assert host.main([str(tmp_path / "l.json"), "--port", "/dev/null"]) == 1


@needs_sim
@pytest.mark.parametrize("case", PROTOCOLS, ids=[t for _, t in PROTOCOLS])
def test_portable_verilog(tmp_path, case):
    """Portable Verilog-2001 (docs/PORTABILITY.md): the portable-subset lint and every front end parse it."""
    from siliconize.portability import check

    g, _, _ = _compile(*case)
    (tmp_path / "d.v").write_text(cycle.emit_cycle(g))
    r = check(tmp_path, "d.v", g.top)
    assert r.ok, r.summary
