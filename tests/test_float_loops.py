# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""Floating point in while loops (FSM designs), Stream[Float] designs and cycle-level designs (M14.6).

Every design is checked Python = float-level IR = integer IR = Verilator RTL (lint clean); the stream designs also
through the board-level UART simulation.  Python (the function run on FloatValue arguments / streams) is the golden model.
"""

import pytest

from siliconize import steps
from siliconize.frontend import CompileError, compile_file
from siliconize.stream import (emit_stream, emit_stream_testbench, python_stream, stream_inputs, stream_vectors)
from siliconize.testbench import emit_testbench, generate_inputs, golden_outputs, vector_file
from siliconize.tools import simulate
from siliconize.verilog import emit_verilog
from .helpers import HERE, check_rtl, needs_sim, sim_cache, write_design  # noqa: F401  (autouse fixture)

PROGRAMS = HERE / "float_loop_programs.py"
LOOPS = ["newton_sqrt", "newton_recip", "accumulate_until", "halvings", "products", "list_loop", "list_carry"]
STREAMS = ["float_running_sum", "scale_offset", "ema"]


def write(tmp_path, text):
    path = tmp_path / "p.py"
    path.write_text("from siliconize import *\n" + text)
    return path


def result(r):
    return r if isinstance(r, tuple) else (r,)


# -- while loops ----------------------------------------------------------------------------------------------

@pytest.mark.parametrize("name", LOOPS)
def test_loop_models_match_python(name):
    """Python = the float-level FSM = the integer FSM, before and after scheduling for the 50 MHz board clock."""
    graph, compiler = compile_file(PROGRAMS, name)
    inputs, _ = generate_inputs(graph, 150, seed=5)
    want = golden_outputs(getattr(compiler.module, name), graph, inputs)
    sched, _ = compile_file(PROGRAMS, name, dict(clock=50))
    assert not any(n.op == "fop" for n in graph.live_nodes()) and graph.float_ir is not None
    for args, w in zip(inputs, want):
        assert result(graph.run(*args)[0]) == w, (name, args)
        assert result(graph.float_ir.run(*args)[0]) == w
        assert result(sched.run(*args)[0]) == w


@needs_sim
@pytest.mark.parametrize("name", LOOPS)
def test_loop_rtl_matches_python_on_the_default_board_flow(tmp_path, name):
    """The board's clock and device are the defaults (siliconize.steps): the loop body is cut into phases that fit
    the 50 MHz clock; the generated Verilog is lint clean and equals Python in simulation."""
    c = steps.compile_design(PROGRAMS, name, board="mojo_v3")
    graph = c.graph
    assert not graph.warnings
    inputs, _ = generate_inputs(graph, 150, seed=3)
    outputs = golden_outputs(getattr(c.compiler.module, name), graph, inputs)
    (tmp_path / "d.v").write_text(emit_verilog(graph))
    (tmp_path / "v.hex").write_text(vector_file(graph, inputs, outputs))
    (tmp_path / "tb.v").write_text(emit_testbench(graph, len(inputs), "v.hex"))
    check_rtl(tmp_path, name)


def test_a_loop_body_is_cut_into_phases_that_fit_the_clock():
    graph, _ = compile_file(PROGRAMS, "newton_sqrt", dict(clock=50))
    assert graph.blocks[1].D > 5      # one iteration takes many cycles ...
    assert not graph.warnings         # ... and no phase is reported as longer than the clock period


@needs_sim
def test_float_multiplications_share_units_like_integer_ones(tmp_path):
    """`multipliers=1`: the six float multiplications of the loop body (24x24 and 11x11-bit mantissa products)
    run on one multiplier unit; the dividers likewise.  A float adder is plain logic (no unit), as an integer adder."""
    free, _ = compile_file(PROGRAMS, "products", dict(clock=50))
    graph, compiler = compile_file(PROGRAMS, "products", dict(clock=50, multipliers=1))
    muls = [u for u in graph.units if u.kind == "mul"]
    assert len(muls) == 1 and len(muls[0].bindings) == graph.unshared["mul"] >= 3
    assert not [u for u in free.units if u.kind == "mul"]
    inputs, _ = generate_inputs(graph, 120, seed=2)
    for args, w in zip(inputs, golden_outputs(compiler.module.products, graph, inputs)):
        assert result(graph.run(*args)[0]) == w
    write_design(tmp_path, graph, compiler.module.products, inputs)
    check_rtl(tmp_path, "products")


def test_loop_carried_float_needs_a_typed_start(tmp_path):
    src = write(tmp_path, "def f(x: Float32) -> Float32:\n    acc = 0.0\n    n = 0\n    while n < 3:\n"
                          "        acc = acc + x\n        n += 1\n    return acc\n")
    with pytest.raises(CompileError, match="start from a typed value, e.g. Float32"):
        compile_file(src, "f")


def test_float_register_keeps_its_format(tmp_path):
    src = write(tmp_path, "def f(x: Float32, y: Float16) -> Float32:\n    acc = Float16(0.0)\n    n = 0\n"
                          "    while n < 3:\n        acc = acc + x\n        n += 1\n    return Float32(acc) + y\n")
    with pytest.raises(CompileError, match="convert explicitly"):
        compile_file(src, "f")


# -- streams --------------------------------------------------------------------------------------------------

def stream_files(d, name, clock=None):
    g, c = compile_file(PROGRAMS, name, dict(clock=clock) if clock else None)
    fn = getattr(c.module, g.name)
    streams = stream_inputs(g, 300, 1)
    outs = [python_stream(fn, g, s) for s in streams]
    for s, o in zip(streams, outs):
        assert g.run_stream(s) == o and g.float_ir.run_stream(s) == o
    text, plan = emit_stream(g, g.name)
    (d / "d.v").write_text(text)
    fi, fo, ni, no = stream_vectors(g, streams, outs)
    (d / "i.hex").write_text(fi)
    (d / "o.hex").write_text(fo)
    (d / "tb.v").write_text(emit_stream_testbench(g, ni, no, "i.hex", "o.hex"))
    return g, plan


@needs_sim
@pytest.mark.parametrize("clock", [None, 150], ids=["unpipelined", "clock150"])
@pytest.mark.parametrize("name", STREAMS)
def test_stream_rtl_matches_python(tmp_path, name, clock):
    """Python generator on Float values = IR model = Verilator, with random input gaps and output stalls.
    At 150 MHz the yield datapath (float operations) is pipelined with back-pressure."""
    g, plan = stream_files(tmp_path, name, clock)
    check_rtl(tmp_path, g.name)
    if clock and name == "scale_offset":
        assert plan is not None and plan.latency >= 4


def test_stream_ports_are_float_ports():
    g, _ = compile_file(PROGRAMS, "scale_offset")
    from siliconize.fixed import port_formats

    ins, outs = port_formats(g)
    assert [str(f) for f in ins + outs] == ["Float32", "Float32"] and g.state == []
    g, _ = compile_file(PROGRAMS, "float_running_sum")
    assert [str(r.type) for r in g.state] == ["UInt[16]"]      # the bit pattern of the Float16 accumulator


def test_stream_register_update_is_not_pipelined_so_a_float_feedback_is_warned_about():
    """The register update of one element is one clock cycle (it is the loop-carried dependency): a float
    accumulator at the board clock is reported by the timing check, not silently built."""
    c = steps.compile_design(PROGRAMS, "float_running_sum", board="mojo_v3")
    from siliconize.stream import next_state_delay

    assert next_state_delay(c.graph, "spartan6") > 1000 / 50


@needs_sim
def test_mojo_board_level_testbench_of_a_float_stream(tmp_path):
    """The Mojo V3 UART bridge simulation (chunks, PING credit, a stalled bridge) of a Stream[Float32] design."""
    from siliconize.cli import main

    args = [str(PROGRAMS), "-o", str(tmp_path), "--board", "mojo_v3", "--sim", "--lint", "--vectors", "300",
            "--top", "scale_offset"]
    assert main(args) == 0


def test_stream_float_literal_state_needs_a_type(tmp_path):
    src = write(tmp_path, "def f(xs: Stream[Float32]) -> Stream[Float32]:\n    acc = 0.0\n    for x in xs:\n"
                          "        acc = acc + x\n        yield acc\n")
    with pytest.raises(CompileError, match="no hardware format"):
        compile_file(src, "f")


def test_stream_float_literal_constants_are_fine(tmp_path):
    src = write(tmp_path, "def f(xs: Stream[Float32]) -> Stream[Float32]:\n    k = 0.5\n    for x in xs:\n"
                          "        yield x * k\n")
    g, c = compile_file(src, "f")
    for s in stream_inputs(g, 60, 2):
        assert g.run_stream(s) == python_stream(c.module.f, g, s)


# -- cycle level ----------------------------------------------------------------------------------------------

@needs_sim
def test_cycle_level_float_arithmetic(tmp_path):
    """A float accumulator updated every clock cycle: correct in simulation against the Python model; the timing
    check says that one float addition is longer than a 50 MHz cycle."""
    from siliconize.cli import main

    args = [str(PROGRAMS), "-o", str(tmp_path), "--sim", "--lint", "--top", "pulse_total"]
    assert main(args) == 0
