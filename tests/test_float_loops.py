# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""Floating point in while loops (FSM designs), Stream[Float] designs and cycle-level designs (M14.6).

Every design is checked Python = float-level IR = integer IR = Verilator RTL (lint clean); the stream designs also
through the board-level UART simulation.  Python (the function run on FloatValue arguments / streams) is the golden model.
"""

from pathlib import Path

import pytest

from siliconize import steps
from siliconize.frontend import CompileError, compile_file
from siliconize.stream import (emit_stream, emit_stream_testbench, python_stream, stream_inputs, stream_vectors)
from siliconize.testbench import emit_testbench, generate_inputs, golden_outputs, vector_file
from siliconize.tools import simulate
from siliconize.verilog import emit_verilog
from .helpers import HERE, check_rtl, needs_sim, sim_cache, write_design  # noqa: F401  (autouse fixture)

PROGRAMS = HERE / "float_loop_programs.py"
LOOPS = ["newton_sqrt", "newton_recip", "accumulate_until", "halvings", "products", "list_loop", "list_carry",
         "compare_loop", "convert_loop", "sqrt_loop", "divide_loop", "big_list_loop"]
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
def test_float_multiplications_share_integer_multipliers_without_a_clock(tmp_path):
    """`multipliers=1` and no clock (so no float units, see below): the multiplications of the loop body (24x24 and 11x11-bit
    mantissa products of the lowered float multiplications) run on one multiplier unit."""
    graph, compiler = compile_file(PROGRAMS, "products", dict(multipliers=1))
    muls = [u for u in graph.units if u.kind == "mul"]
    assert len(muls) == 1 and len(muls[0].bindings) == graph.unshared["mul"] >= 3
    assert not [u for u in graph.units if u.kind == "fop"]
    inputs, _ = generate_inputs(graph, 120, seed=2)
    for args, w in zip(inputs, golden_outputs(compiler.module.products, graph, inputs)):
        assert result(graph.run(*args)[0]) == w
    write_design(tmp_path, graph, compiler.module.products, inputs)
    check_rtl(tmp_path, "products")


# -- shared float units (M14.8) -----------------------------------------------------------------------------------

def float_units(graph):
    return {u.cls: len(u.bindings) for u in getattr(graph, "units", []) if u.kind == "fop"}


def test_float_operations_of_a_loop_share_one_pipelined_unit_per_operation_and_format():
    """Every float operation of one kind and format in a loop body is bound to one unit, instead of one copy of the
    soft-float logic each; the unit is the operation pipelined to the clock and takes an operation every cycle."""
    graph, _ = compile_file(PROGRAMS, "products", dict(clock=50))
    assert float_units(graph) == {"fop_add_Float16": 3, "fop_mul_Float16": 4}
    assert all(u.mc["II"] == 1 and u.mc["L"] >= 2 for u in graph.units)
    assert not any(n.op in ("mul", "floordiv") for n in graph.live_nodes())     # no copy of the logic is left
    assert graph.float_ir is not None and graph.float_ops["fop.mul<Float16>"] == 4
    assert "shared float unit add_Float16" in "\n".join(graph.describe())


def test_a_subtraction_runs_on_the_adder_and_x_greater_y_on_the_less_than_unit():
    graph, _ = compile_file(PROGRAMS, "newton_sqrt", dict(clock=50))
    assert float_units(graph) == {"fop_add_Float32": 2}         # x + a / x and x - y
    graph, _ = compile_file(PROGRAMS, "compare_loop", dict(clock=200))
    assert float_units(graph) == {"fop_lt_Float32": 2}          # x > y and x < y (>= and != are one operation each)


def test_conversions_and_roots_share_units_and_divisions_stay_on_the_integer_dividers():
    graph, _ = compile_file(PROGRAMS, "convert_loop", dict(clock=50))
    assert float_units(graph) == {"fop_add_Float32": 3, "fop_convert_Float16_Float32": 2,
                                  "fop_convert_Float32_Float16": 2, "fop_to_int_Float32_SInt_17": 2}
    assert float_units(compile_file(PROGRAMS, "sqrt_loop", dict(clock=50))[0]) == {"fop_sqrt_Float16": 2}
    graph, _ = compile_file(PROGRAMS, "divide_loop", dict(clock=50))
    assert not float_units(graph) and len([u for u in graph.units if u.kind == "div"]) == 2


def test_a_single_operation_and_designs_without_loops_or_a_clock_are_not_shared():
    assert float_units(compile_file(PROGRAMS, "newton_recip", dict(clock=50))[0]) == {"fop_add_Float32": 2, "fop_mul_Float32": 3}
    graph, _ = compile_file(PROGRAMS, "halvings", dict(clock=50))      # one multiplication, one comparison
    assert not float_units(graph)
    graph, _ = compile_file(PROGRAMS, "products", dict(multipliers=2))     # no clock: one cycle per phase is not a unit
    assert not float_units(graph) and "fop" not in {n.op for n in graph.live_nodes()}
    graph, _ = compile_file(HERE.parent / "examples" / "float_axpy.py", None, dict(clock=50))   # no loop
    assert not float_units(graph) and "fop" not in {n.op for n in graph.live_nodes()}


def test_a_float_unit_with_multipliers_takes_its_dsp_blocks_from_the_device_budget():
    """The Float32 multiplier unit is four DSP blocks; the integer multipliers share what the device has left
    (ice40up5k: 8 blocks; the five 16-bit products of the loop would need 5 more)."""
    graph, _ = compile_file(PROGRAMS, "mixed_products", dict(clock=50, fit="ice40up5k"))
    assert float_units(graph)["fop_mul_Float32"] == 2
    assert any("4 DSP blocks in the float units" in n for n in graph.notes)
    assert any("(4 used by float units): sharing 4 multipliers" in n for n in graph.notes)
    assert len([u for u in graph.units if u.kind == "mul"]) == 4
    graph, _ = compile_file(PROGRAMS, "mixed_products", dict(clock=50, fit="xc6slx9"))     # 16 blocks: all fit
    assert float_units(graph)["fop_mul_Float32"] == 2 and "no sharing required" in "\n".join(graph.notes)


def test_float_units_that_leave_no_dsp_block_for_the_multipliers_are_lowered():
    """On a device whose blocks the float multiplier unit takes entirely (ice40up5k, two lanes: 4 per lane), the
    design's own multipliers would have none: the float multiplications run on the shared integer multiplier instead
    (the adder, which has no DSP block, stays a unit)."""
    graph, compiler = compile_file(PROGRAMS, "mixed_products", dict(clock=50, fit="ice40up5k", lanes=2))
    assert "fop_mul_Float32" not in float_units(graph) and [u for u in graph.units if u.kind == "mul"]
    inputs, _ = generate_inputs(graph, 30, seed=4)
    for args, w in zip(inputs, golden_outputs(compiler.module.mixed_products, graph, inputs)):
        assert result(graph.run(*args)[0]) == w, args


def test_a_second_float_unit_is_added_where_it_shortens_the_schedule_and_fits_the_device():
    one, _ = compile_file(PROGRAMS, "wide_sum", dict(clock=50))             # no device: one unit per class
    two, compiler = compile_file(PROGRAMS, "wide_sum", dict(clock=50, fit="xc6slx9"))
    assert len(one.units) == 1 and len(two.units) == 2
    assert two.blocks[1].cycles_per_iteration <= one.blocks[1].cycles_per_iteration // 2 + 1
    assert any("more float units, 2 x add_Float32" in n for n in two.notes)
    tiny, _ = compile_file(PROGRAMS, "wide_sum", dict(clock=50, fit="ice40up5k", lanes=8))   # 660 LUTs per lane
    assert len(tiny.units) == 1
    inputs, _ = generate_inputs(two, 60, seed=6)
    for args, w in zip(inputs, golden_outputs(compiler.module.wide_sum, two, inputs)):
        assert result(two.run(*args)[0]) == w, args


def test_a_unit_that_saves_little_for_its_area_is_not_added():
    """Four independent additions: a second adder saves too little cycles for its ~550 LUTs."""
    graph, _ = compile_file(PROGRAMS, "tree_sum", dict(clock=50, fit="xc6slx9"))
    assert len(graph.units) == 1 and not any("more float units" in n for n in graph.notes)


@needs_sim
def test_two_float_units_in_rtl(tmp_path):
    c = steps.compile_design(PROGRAMS, "wide_sum", board="mojo_v3")
    assert len([u for u in c.graph.units if u.kind == "fop"]) == 2 and not c.graph.warnings
    inputs, _ = generate_inputs(c.graph, 60, seed=8)
    write_design(tmp_path, c.graph, c.compiler.module.wide_sum, inputs)
    check_rtl(tmp_path, "wide_sum")


def test_float_unit_results_equal_python_across_loop_pipelining_and_lanes():
    """Units under modulo scheduling (II < iteration length) and under lanes: the reference model equals Python."""
    for name in ("products", "newton_recip", "convert_loop"):
        for options in (dict(clock=50), dict(clock=100), dict(clock=50, lanes=2)):
            graph, compiler = compile_file(PROGRAMS, name, options)
            inputs, _ = generate_inputs(graph, 40, seed=7)
            for args, w in zip(inputs, golden_outputs(getattr(compiler.module, name), graph, inputs)):
                assert result(graph.run(*args)[0]) == w, (name, options, args)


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


def test_stream_float_feedback_takes_several_cycles_per_element_at_the_board_clock():
    """The register update of one element (the loop-carried dependency) is longer than the 50 MHz period: the
    stream takes k cycles per element (tests/test_stream_multicycle.py has the full checks)."""
    c = steps.compile_design(PROGRAMS, "float_running_sum", board="mojo_v3")
    from siliconize.board_design import design_verilog
    from siliconize.stream import next_state_delay

    assert next_state_delay(c.graph, "spartan6") > 1000 / 50
    design_verilog(c.graph, c.compiler, "p.py", None, "mojo_v3")
    assert c.graph.update_plan is not None and c.graph.update_plan.latency > 1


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


# -- the output does not depend on what was compiled before ------------------------------------------------------

def test_a_design_compiles_to_the_same_verilog_after_another_in_one_process(tmp_path):
    """A shared float unit's pipelined module is cached per format and clock and shared by every design that uses it
    (the Studio server and the snapshot script compile many designs in one process): its names must not depend on the
    designs compiled before (an earlier design left `advance` taken, the next one got `advance_1`)."""
    import os
    import subprocess
    import sys

    import siliconize

    env = dict(os.environ, PYTHONPATH=str(Path(siliconize.__file__).parent.parent))
    code = ("import sys; from siliconize.frontend import compile_file; from siliconize.verilog import emit_verilog; "
            "names = sys.argv[2:]; "
            "[emit_verilog(compile_file(sys.argv[1], n, dict(clock=50))[0]) for n in names[:-1]]; "
            "g, _ = compile_file(sys.argv[1], names[-1], dict(clock=50)); print(emit_verilog(g))")

    def verilog(*tops):
        r = subprocess.run([sys.executable, "-c", code, str(PROGRAMS), *tops], capture_output=True, text=True,
                           cwd=tmp_path, env=env)
        assert r.returncode == 0, r.stderr[-2000:]
        return r.stdout

    alone = verilog("convert_loop")
    assert "advance_1" not in alone
    assert verilog("newton_sqrt", "convert_loop") == alone


def test_counters_that_index_a_float_list_keep_their_range(tmp_path):
    """A float accumulator and a float output list with integer counters clamped by max(min(...)) (the folded dense loop
    of the float models, `_frows`, one row of 48 outputs): the range analysis must still bound every counter by its clamp. The float
    registers are fixed to their whole range, but the ascent rounds are still sized by them (the counters climb one step
    per round): with fewer rounds `o` was widened to 2**512 and `biases[o]` failed its index proof."""
    import inspect

    from siliconize.ml.folded import _frows

    src = tmp_path / "rows.py"
    src.write_text("from siliconize import *\n\n" + inspect.getsource(_frows) + '''

BIASES = [Float16(0.5 * (i % 7)) for i in range(48)]
WEIGHTS = [Float16(0.25 * (i % 5)) for i in range(48 * 3)]   # (48 outputs of 3 inputs)


def rows(x: Array[Float16, 3]) -> Float16:
    y = _frows(x, WEIGHTS, BIASES, Float16(0.0), False, 1, 3, 48)
    return y[47]
''')
    graph, _ = compile_file(src, "rows")
    ranges = {r.name: (r.lo, r.hi) for s in graph.stages for r in s.regs}
    for name in ("o_q", "k_q", "q_q"):
        assert name in ranges and ranges[name][1] < 64, ranges
