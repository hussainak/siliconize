# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""Concurrent processes connected by channels (siliconize/procs.py, examples/concurrent.py).

Every system is checked Python model = IR (every process's compiled core on what it saw in the Python model of
the whole system) = Verilator RTL (lint clean, every cycle compared) = the Xilinx XST netlist; the board-runnable
examples also on the whole Mojo board design in simulation.
"""

import re
import random
import sys

import pytest

from siliconize import cycle, procs
from siliconize.frontend import CompileError, compile_file

from .helpers import EXAMPLES, check_rtl, ise_unavailable, needs_sim, sim_cache  # noqa: F401  (autouse fixture)
from .test_cycle import uart_line, write_files

PROGRAMS = EXAMPLES.parent / "tests" / "cycle_programs.py"
CONC = EXAMPLES / "concurrent.py"
SYSTEMS = [(PROGRAMS, "fifo_raw"), (PROGRAMS, "mailbox"), (CONC, "concurrent_echo"), (CONC, "concurrent_probe")]
IDS = [t for _, t in SYSTEMS]
ECHO_BYTES = [0x00, 0xFF, 0x55, 0xA9, 0x3C]


def _compile(src, top):
    g, c = compile_file(src, top)
    return g, getattr(c.module, top), c.module


def bit_clks(mod):
    baud = sys.modules[mod.send_byte.__module__].BAUD
    return (cycle.clock_hz() + baud // 2) // baud


def uart_decode(levels, clks):
    """The bytes of the 8N1 frames on a line (sampled in the middle of every bit)."""
    got, k = [], 1
    while k < len(levels):
        if levels[k - 1] == 1 and levels[k] == 0:
            mid = k + clks // 2
            if mid + 9 * clks >= len(levels):
                break
            bits = [levels[mid + i * clks] for i in range(10)]
            assert bits[0] == 0 and bits[9] == 1, "a broken frame"
            got.append(sum(b << i for i, b in enumerate(bits[1:9])))
            k = mid + 9 * clks
        k += 1
    return got


def probe_closed_loop(mod, addrs, target_mod):
    """concurrent_probe with the I2C target of examples/i2c_pins.py on the bus and the bytes `addrs` sent back to
    back on the UART: (the system's input rows, the bytes it answered)."""
    clks = bit_clks(mod)
    line = []
    for a in addrs:
        line += uart_line(a, clks, 5, 0)
    sys_sim = cycle.CycleSim(mod.concurrent_probe)
    t = cycle.CycleSim(target_mod.i2c_target)
    rows, tx = [], []
    k = 0
    quiet = 0
    while k < len(line) or quiet < 150 * clks:          # (an I2C write takes about 105 bit times of the UART)
        uart_tx, scl, sda = sys_sim.outputs()
        t_sda = t.outputs()[0]
        row = (line[k] if k < len(line) else 1, 1, t_sda)
        rows.append(row)
        sys_sim.step(row)
        t.step((scl, sda))
        tx.append(uart_tx)
        quiet = quiet + 1 if tx[-1] == 1 and k >= len(line) else 0
        k += 1
        assert k < 200_000, "no end"
    return rows, uart_decode(tx, clks)


def stimulus(g, top, mod):
    if top == "concurrent_echo":
        line = []
        for b in ECHO_BYTES:                      # back to back: the receiver listens while the sender sends
            line += uart_line(b, bit_clks(mod), 0, 0)
        return [(v,) for v in [1] * 20 + line + [1] * 12 * bit_clks(mod)]
    if top == "concurrent_probe":
        return probe_closed_loop(mod, [0x50, 0x51], sys.modules[mod.i2c_write.__module__])[0]
    return cycle.cycle_inputs(g, 1500, 3)


# ---------------------------------------------------------------------------------------------
# The Python model
# ---------------------------------------------------------------------------------------------
def test_channel_timing():
    """Registered everywhere: go=1 reaches the producer after the synchroniser (cycle 2), its push is on the wire in
    cycle 3, stored at the end of cycle 3, seen by the consumer in cycle 4 and on its output in cycle 5; the FIFO
    of 3 is full after the third push and further pushes are dropped."""
    mod = compile_file(PROGRAMS, "fifo_raw")[1].module
    out = cycle.run_cycles(mod.fifo_raw, [(1, 0)] * 12)
    assert [o[1] for o in out] == [0] * 5 + [1, 1, 3, 3, 3, 3, 3]
    assert [o[0] for o in out][5:] == [1] * 7                       # the head stays the first word
    # take every word: the consumer pops in every cycle, the producer pushes in every cycle
    out = cycle.run_cycles(mod.fifo_raw, [(1, 1)] * 20)
    assert [o[1] for o in out][-5:] == [1] * 5                      # one word in, one out per cycle: never full


def test_order_does_not_matter():
    mod = compile_file(PROGRAMS, "fifo_raw")[1].module
    rows = [(random.Random(k).randrange(2), random.Random(k + 99).randrange(2)) for k in range(600)]
    assert cycle.run_cycles(mod.fifo_raw, rows) == cycle.run_cycles(mod.fifo_raw_reversed, rows)


def test_concurrent_echo_python():
    """Five bytes back to back come back: the receiver keeps listening while the transmitter sends."""
    g, fn, mod = _compile(CONC, "concurrent_echo")
    out = cycle.run_cycles(fn, stimulus(g, "concurrent_echo", mod))
    assert uart_decode([o[0] for o in out], bit_clks(mod)) == ECHO_BYTES


def test_concurrent_probe_python():
    """Against the target at 0x50: 0x50 is acknowledged twice (answer 0), 0x51 not at all (3); the second
    address arrives while the first transaction is still running."""
    mod = compile_file(CONC, "concurrent_probe")[1].module
    _, answers = probe_closed_loop(mod, [0x50, 0x51, 0x50], sys.modules[mod.i2c_write.__module__])
    assert answers == [0, 3, 0]


def test_mailbox_counts():
    g, fn, mod = _compile(PROGRAMS, "mailbox")
    out = cycle.run_cycles(fn, [(1,)] * 40 + [(0,)] * 200)
    assert out[-1][1] > 0 and len({o[0] for o in out}) > 3


@pytest.mark.parametrize("case", SYSTEMS, ids=IDS)
def test_ir_matches_python(case):
    g, fn, mod = _compile(*case)
    rows = stimulus(g, case[1], mod)
    results = procs.run_processes_ir(g, fn, rows)
    assert len(results) == len(g.processes) >= 2
    for p, (ir, py) in zip(g.processes, results):
        assert ir == py, p.name
        assert len(set(py)) > 1, p.name                   # (the stimulus exercises every process)


# ---------------------------------------------------------------------------------------------
# RTL, netlist, board
# ---------------------------------------------------------------------------------------------
@needs_sim
@pytest.mark.parametrize("case", SYSTEMS, ids=IDS)
def test_rtl_simulation_and_lint(tmp_path, case):
    g, fn, mod = _compile(*case)
    rows = stimulus(g, case[1], mod)
    write_files(tmp_path, g, rows, cycle.run_cycles(fn, rows))
    check_rtl(tmp_path, g.top)


@pytest.mark.parametrize("case", SYSTEMS[2:], ids=IDS[2:])
def test_portable_verilog(tmp_path, case):
    from siliconize.portability import check

    g, _, _ = _compile(*case)
    (tmp_path / "d.v").write_text(cycle.emit_cycle(g))
    r = check(tmp_path, "d.v", g.top)
    assert r.ok, r.summary


@pytest.mark.skipif(ise_unavailable() is not None, reason=str(ise_unavailable()))
@pytest.mark.parametrize("case", SYSTEMS, ids=IDS)
def test_ise_netlist_matches_python(case, ise_dir):
    """XST's netlist of the whole system, simulated with the UNISIM models, matches the Python model every cycle."""
    from siliconize.vendors import ise

    g, fn, mod = _compile(*case)
    rows = stimulus(g, case[1], mod)
    write_files(ise_dir, g, rows, cycle.run_cycles(fn, rows))
    (ise_dir / f"{g.top}.v").write_text((ise_dir / "d.v").read_text())
    (ise_dir / f"tb_{g.top}.v").write_text((ise_dir / "tb.v").read_text())
    result = ise.netlist_check(ise_dir, f"{g.top}.v", g.top, f"tb_{g.top}.v")
    assert result.ok, result.summary


@needs_sim
@pytest.mark.parametrize("top", ["concurrent_echo", "concurrent_probe"])
def test_board_simulation_and_lint(tmp_path, capsys, top):
    """The whole Mojo board design over the UART at 500000 baud against the Python model, lint clean with -Wall."""
    from siliconize.cli import main
    from siliconize.tools import lint

    assert main([str(CONC), "--top", top, "-o", str(tmp_path), "--board", "mojo_v3", "--sim", "--lint", "--vectors", "300"]) == 0
    out = capsys.readouterr().out
    assert re.search(r"board simulation \((verilator|iverilog), UART at 500000 baud\): PASS", out), out[-1500:]
    (tmp_path / "both.v").write_text((tmp_path / f"{top}.v").read_text() + (tmp_path / f"{top}_mojo_v3.v").read_text())
    r = lint(tmp_path, "both.v", "mojo_top")
    assert r.ok, r.summary


def test_board_exchanges_golden():
    from siliconize.boards import pins

    for top, want in (("concurrent_echo", lambda b: [b]), ("concurrent_probe", lambda b: [3])):
        g, fn, _ = _compile(CONC, top)
        ex = pins.uart_exchanges(fn, g.specs, [0x55, 0x00, 0xFF], 500_000, 50_000_000)
        assert ex == [[b, want(b)] for b in (0x55, 0x00, 0xFF)], top


# ---------------------------------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------------------------------
HEAD = """from siliconize import Channel, In, Out, UInt, get, put

def src(go: In[UInt[1]], data: Out[UInt[8]], push: Out[UInt[1]], full: In[UInt[1]]):
    while True:
        yield from put(data, push, full, 7)

def dst(head: In[UInt[8]], valid: In[UInt[1]], pop: Out[UInt[1]], o: Out[UInt[8]]):
    while True:
        o.value = yield from get(head, valid, pop)

"""
BAD = {
    "undriven_pin": ("def f(go: In[UInt[1]], o: Out[UInt[8]]):\n    ch = Channel(UInt[8])\n"
                     "    return [src(go, ch.data, ch.push, ch.full)]\n", "not given to any process"),
    "two_drivers": ("def f(go: In[UInt[1]], o: Out[UInt[8]]):\n    ch = Channel(UInt[8])\n"
                    "    return [src(go, ch.data, ch.push, ch.full), src(go, ch.data, ch.push, ch.full), "
                    "dst(ch.head, ch.valid, ch.pop, o)]\n", "driven by two processes"),
    "wrong_type": ("def f(go: In[UInt[1]], o: Out[UInt[8]]):\n    ch = Channel(UInt[4])\n"
                   "    return [src(go, ch.data, ch.push, ch.full), dst(ch.head, ch.valid, ch.pop, o)]\n", "needs Out"),
    "wrong_side": ("def f(go: In[UInt[1]], o: Out[UInt[8]]):\n    ch = Channel(UInt[8])\n"
                   "    return [src(go, ch.head, ch.push, ch.full), dst(ch.head, ch.valid, ch.pop, o)]\n", "ch0.head"),
    "pin_mismatch": ("def f(go: In[UInt[1], 1], o: Out[UInt[8]]):\n    ch = Channel(UInt[8])\n"
                     "    return [src(go, ch.data, ch.push, ch.full), dst(ch.head, ch.valid, ch.pop, o)]\n",
                     "must be the same"),
    "no_consumer": ("def f(go: In[UInt[1]], o: Out[UInt[8]]):\n    ch = Channel(UInt[8])\n    o2 = Channel(UInt[8])\n"
                    "    return [src(go, ch.data, ch.push, ch.full), dst(o2.head, o2.valid, o2.pop, o)]\n",
                    "not given to any process"),
    "not_a_process": ("def f(go: In[UInt[1]], o: Out[UInt[8]]):\n    return [3]\n", "call of a cycle-level generator"),
}


@pytest.mark.parametrize("name", list(BAD))
def test_diagnostics(tmp_path, name):
    src, msg = BAD[name]
    p = tmp_path / "p.py"
    p.write_text(HEAD + src)
    with pytest.raises(CompileError, match=msg):
        compile_file(p, "f")


def test_channel_arguments():
    from siliconize import Channel, UInt

    with pytest.raises(ValueError, match="at least 1"):
        Channel(UInt[8], 0)
    with pytest.raises(TypeError, match="hardware type"):
        Channel(8)
