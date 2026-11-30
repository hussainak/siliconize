# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""`--sim` of pin designs drives protocol traffic (siliconize/stimulus.py): UART frames on `uart_rx`, I2C targets on `scl` / `sda`."""

import re

import pytest

from siliconize import cycle, stimulus
from siliconize.cli import main
from siliconize.frontend import compile_file

from .helpers import EXAMPLES, needs_sim, sim_cache  # noqa: F401  (autouse fixture)

UART, I2C, PROBE, CONC = (EXAMPLES / n for n in ("uart_pins.py", "i2c_pins.py", "i2c_probe.py", "concurrent.py"))


def _stim(tmp_path, src, top):
    g, c = compile_file(src, top)
    fn = getattr(c.module, top)
    return g, fn, stimulus.stimulus(fn, g, 1000, 1, tmp_path, cycle.emit_cycle(g, g.top))


def test_find_constant_follows_imports():
    _, c = compile_file(PROBE, "i2c_probe")
    assert stimulus.find_constant(c.module.i2c_probe, "BAUD") == 500_000
    assert stimulus.find_constant(c.module.i2c_probe, "NO_SUCH_CONSTANT") is None


@pytest.mark.parametrize("src,top", [(UART, "uart_echo"), (UART, "uart_rx"), (CONC, "concurrent_echo")])
def test_uart_frames_reach_the_model(tmp_path, src, top):
    """The frames are valid: a receiver decodes the bytes sent (the echo sends every one back)."""
    g, fn, st = _stim(tmp_path, src, top)
    outs = cycle.run_cycles(fn, st.rows, g.clock_hz)
    names = [n for n, _ in cycle.output_pins(g.specs)]
    sent = [int(x, 16) for x in re.search(r"bytes ([0-9a-f ]+),", st.notes[0]).group(1).split()]
    assert len(sent) == stimulus.FRAMES
    if "uart_tx" in names:
        assert stimulus.decode_uart([o[names.index("uart_tx")] for o in outs], st.bit_clks) == sent
    else:                                              # uart_rx: the receiver's `data` output on every `valid`
        got = [o[names.index("data")] for o in outs if o[names.index("valid")]]
        assert got == sent


def test_other_designs_stay_random(tmp_path):
    g, _, st = _stim(tmp_path, UART, "uart_tx")
    assert st.rows == cycle.cycle_inputs(g, 1000, 1) and "random" in st.notes[0]


@needs_sim
@pytest.mark.parametrize("src,top", [(PROBE, "i2c_probe"), (CONC, "concurrent_probe")])
def test_probe_gets_acks_from_the_targets(tmp_path, capsys, src, top):
    """The CLI's `--sim`: the RTL passes against the Python model on rows recorded with the targets on the bus."""
    assert main([str(src), "--top", top, "-o", str(tmp_path), "--sim"]) == 0
    out = capsys.readouterr().out
    assert "PASS" in out
    acks = [int(m) for m in re.findall(r"saw \d+ START, \d+ STOP, (\d+) ACK", out)]
    assert len(acks) == 2 and sum(acks) > 0, out
    answers = re.search(r"answered with (\d+) UART byte\(s\): ([0-9a-f ]+)", out)
    assert answers and 0 in [int(b, 16) for b in answers.group(2).split()], out      # 0 = address and data acknowledged


@needs_sim
def test_uart_echo_cli_echoes(tmp_path, capsys):
    assert main([str(UART), "--top", "uart_echo", "-o", str(tmp_path), "--sim"]) == 0
    out = capsys.readouterr().out
    sent = re.search(r"bytes ([0-9a-f ]+),", out).group(1)
    assert f"answered with {stimulus.FRAMES} UART byte(s): {sent}" in out


@needs_sim
def test_i2c_master_cli_talks_to_the_targets(tmp_path, capsys):
    assert main([str(I2C), "--top", "i2c_master", "-o", str(tmp_path), "--sim"]) == 0
    out = capsys.readouterr().out
    assert "PASS" in out and sum(int(m) for m in re.findall(r"STOP, (\d+) ACK", out)) > 0, out
