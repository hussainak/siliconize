# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""Multi-cycle register updates in stream designs (M14.10).

A loop-carried float update (a running sum, a moving average) is a recurrence: the next element needs the register
the previous one is still computing, so it cannot be pipelined across elements.  When its estimated delay exceeds the
clock period the compiler cuts the update into pipeline stages for the clock (siliconize.pipeline) and the stream
accepts one element every `latency` cycles (initiation interval), with back-pressure through in_ready.  Checked
Python = float-level IR = integer IR = Verilator RTL (random input gaps and output stalls) and the Mojo V3 board-level
UART simulation, on the default board flow, with no timing warning (--strict).  Integer designs that fit the clock keep
their Verilog byte for byte (nothing multi-cycle is emitted)."""

import re

import pytest

from siliconize import steps
from siliconize.board_design import design_verilog
from siliconize.cli import main
from siliconize.frontend import compile_file
from siliconize.stream import multicycle, python_stream, stream_inputs, yield_latency
from .helpers import HERE, needs_sim, sim_cache  # noqa: F401  (autouse fixture)

PROGRAMS = HERE / "float_stream_programs.py"
BOARD = "mojo_v3"


def build(name):
    c = steps.compile_design(PROGRAMS, name, board=BOARD)
    text, _, clock = design_verilog(c.graph, c.compiler, PROGRAMS.name, None, BOARD)
    return c, text, clock


# the near / far path adder (M14.16): 7 / 19 / 6 cycles before
LATENCY = {"running_sum32": 3, "moving_average32": 11, "weighted_sum16": 3}


@pytest.mark.parametrize("name", list(LATENCY))
def test_recurrence_takes_k_cycles_per_element_and_meets_the_clock(name):
    c, text, clock = build(name)
    g = c.graph
    plan = g.update_plan
    assert clock == 50.0 and plan is not None and 1 < plan.latency <= LATENCY[name] and plan.meets
    assert "_next_comb" not in text and "busy" in text and not plan.warnings


@pytest.mark.parametrize("name", ["weighted_sum16", "weighted_sum_scaled16"])
def test_work_independent_of_the_registers_is_hoisted_into_a_front_pipeline(name):
    """The product of the element does not read the register: a front pipeline (one element per cycle) computes it
    and the initiation interval is the latency of the recurrence alone (10 cycles for weighted_sum16 before)."""
    c, text, _ = build(name)
    g = c.graph
    assert g.front_plan is not None and g.front_plan.latency > 1 and "u_front" in text
    assert g.update_plan.meets and g.front_plan.meets and g.update_plan.latency < 10
    assert yield_latency(g) == g.front_plan.latency + g.update_plan.latency


@pytest.mark.parametrize("name", ["running_sum32", "moving_average32"])
def test_a_recurrence_with_nothing_independent_to_hoist_has_no_front_pipeline(name):
    c, text, _ = build(name)
    assert c.graph.front_plan is None and "u_front" not in text


def test_a_stream_without_recurrence_pipelines_at_one_element_per_cycle():
    c, text, _ = build("scale_offset16")
    assert c.graph.update_plan is None and not c.graph.state
    assert yield_latency(c.graph) > 1                       # the float datapath is pipelined ...
    assert "upd_busy" not in text                           # ... with no initiation-interval gating


def test_multicycle_only_when_the_update_does_not_fit_the_clock():
    g, _ = compile_file(PROGRAMS, "running_sum32")
    assert not multicycle(g, None, "spartan6")                 # no clock: nothing to meet
    assert not multicycle(g, 10.0, "spartan6")                 # 100 ns period: ~80 ns of logic fits
    assert multicycle(g, 50.0, "spartan6")


@pytest.mark.parametrize("name", ["running_sum32", "moving_average32", "scale_offset16", "weighted_sum16", "weighted_sum_scaled16"])
def test_models_match_python(name):
    g, c = compile_file(PROGRAMS, name)
    fn = getattr(c.module, name)
    for s in stream_inputs(g, 100, 3):
        want = python_stream(fn, g, s)
        assert g.run_stream(s) == want and g.float_ir.run_stream(s) == want


@needs_sim
@pytest.mark.parametrize("name", ["running_sum32", "moving_average32", "scale_offset16", "weighted_sum16", "weighted_sum_scaled16"])
def test_default_board_flow_rtl_and_uart_simulation(tmp_path, name, capsys):
    """`siliconize --board mojo_v3 --sim --lint --strict`: no timing warning, RTL and board-level UART simulation pass."""
    assert main([str(PROGRAMS), "-o", str(tmp_path), "--board", BOARD, "--sim", "--lint", "--strict", "--vectors",
                 "200", "--top", name]) == 0
    out = capsys.readouterr()
    assert re.search(r"^simulation \((verilator|iverilog)\): PASS", out.out, re.M), out.out[-1500:]
    assert re.search(r"board simulation \((verilator|iverilog), UART at 500000 baud\): PASS", out.out), out.out[-1500:]
    assert "warning" not in out.err
    if name != "scale_offset16":
        assert "initiation interval" in out.out
