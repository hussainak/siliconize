# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""M16.1: with a board and no `lanes`, the compiler picks the lane count of a loop design from the link (calls per
second it carries against the cycles per call at the board clock) and the device (the copies must fit); `lanes=` and
`--no-auto-lanes` mean what they say."""

from __future__ import annotations

import os
import subprocess
import sys

import pytest

from siliconize import run, steps

from .helpers import EXAMPLES, ROOT, needs_sim

BOARD = "mojo_v3"      # 50 MHz, 500 kbaud: 10 000 calls/s for a 2-byte frame (5 bytes with the tag and the CRC)

# Counts down: about 8 000 cycles per call on random inputs, so one lane finishes 6 000 calls/s, less than the link
# feeds (7 143 calls/s with 4-byte arguments): two lanes. (Two arguments: too many inputs for an exhaustive simulation.)
LOOP = '''\
import siliconize
from siliconize import UInt
{decorator}

def count_down(n: UInt[14], m: UInt[14]) -> UInt[15]:
    steps = m
    while n != 0:
        n -= 1
        steps += 1
    return steps
'''


@pytest.fixture
def loop(tmp_path):
    def make(decorator=""):
        p = tmp_path / f"loop{len(list(tmp_path.glob('loop*.py')))}.py"     # (a new name: a module is compiled once)
        p.write_text(LOOP.format(decorator=decorator))
        return p
    return make


def lanes(path, top="count_down", **kw):
    return getattr(steps.compile_design(path, top, board=BOARD, **kw).graph, "lanes", 1)


def cli(*args):
    return subprocess.run([sys.executable, "-m", "siliconize", *map(str, args)], capture_output=True, text=True,
                          timeout=900, env={**os.environ, "PYTHONPATH": str(ROOT)})


def test_a_loop_design_slower_than_the_link_gets_more_lanes(loop):
    c = steps.compile_design(loop(), "count_down", board=BOARD)
    assert c.graph.lanes == 2 and c.graph.lanes_auto
    assert any("lanes: 2 chosen automatically" in n for n in c.graph.notes)


def test_a_loop_design_the_link_cannot_outpace_keeps_one_lane():
    assert lanes(EXAMPLES / "gcd.py", "gcd") == 1             # about 22 cycles per call: 2 million calls/s against 10 000


def test_no_lanes_without_a_board_or_when_switched_off(loop):
    assert getattr(steps.compile_design(loop(), "count_down").graph, "lanes", 1) == 1
    assert lanes(loop(), auto_lanes=False) == 1


def test_only_the_flow_that_checks_the_fit_chooses_lanes(loop):
    """A compile with the board's defaults but without the fit check (the timing harness, tests) keeps one lane: lanes
    no one checked could overflow the device (M16.8 found 3 lanes of a design that does not fit once)."""
    from siliconize.board_design import board_defaults
    from siliconize.frontend import compile_file

    assert getattr(compile_file(loop(), "count_down", {}, option_defaults=board_defaults(BOARD))[0], "lanes", 1) == 1


def test_an_explicit_lane_count_wins(loop):
    assert lanes(loop("@siliconize.schedule(lanes=1)")) == 1
    assert lanes(loop("@siliconize.schedule(lanes=3)")) == 3
    assert lanes(loop(), lanes=1) == 1 and lanes(loop(), lanes=4) == 4


def test_the_count_goes_down_until_the_copies_fit_the_device(loop, monkeypatch):
    from siliconize import board_design, fit

    seen = []

    def too_big(out, design, wrapper, top, device, board=None):
        seen.append(1)
        return fit.Fit(device, 12000, 5720, 0, True)

    monkeypatch.setattr(fit, "check", too_big)
    assert board_design.compile_for_board(loop(), "count_down", BOARD)[0].lanes == 1 and len(seen) == 1
    monkeypatch.setattr(fit, "check", lambda *a: None)             # no Yosys: nothing proves that copies fit
    assert board_design.compile_for_board(loop(), "count_down", BOARD)[0].lanes == 1


@needs_sim
def test_the_automatic_lanes_equal_python_in_simulation(loop, tmp_path):
    r = cli(loop(), "--board", BOARD, "--sim", "--quick", "--vectors", "64", "-o", tmp_path / "out")
    assert r.returncode == 0, r.stdout + r.stderr
    assert "2 lanes" in r.stdout and "PASS: all" in r.stdout and "FAIL" not in r.stdout


def test_the_command_line_switch_gives_one_lane(loop, tmp_path):
    r = cli(loop(), "--board", BOARD, "--no-auto-lanes", "--lint", "-o", tmp_path / "off")
    assert r.returncode == 0, r.stderr
    assert "lanes" not in r.stdout


@pytest.mark.parametrize("env, flag, want", [(None, [], True), ("0", [], False), ("1", [], True),
                                             (None, ["--no-auto-lanes"], False)])
def test_run_reads_the_switch_and_the_environment(loop, monkeypatch, env, flag, want):
    seen = []

    class Stop(Exception):
        pass

    def session(*args):
        seen.append(args[4])
        raise Stop

    monkeypatch.setattr(run, "Session", session)
    monkeypatch.delenv("SILICONIZE_AUTO_LANES", raising=False)
    if env is not None:
        monkeypatch.setenv("SILICONIZE_AUTO_LANES", env)
    with pytest.raises(Stop):
        run.main(["--board", BOARD, *flag, str(loop())])
    assert seen == [want]
