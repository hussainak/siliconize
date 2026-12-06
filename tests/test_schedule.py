# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""Scheduler: multi-cycle loop bodies, shared multipliers/dividers, lanes.

Every mode is checked four ways: the cycle-accurate schedule model against Python, Verilator RTL
simulation against Python, the RTL's cycle-by-cycle handshake against the model, and (where ISE is
available) the Xilinx XST netlist against Python.
"""

import re
import shutil
from pathlib import Path

import pytest

from siliconize import scheduling
from siliconize.frontend import CompileError, compile_file
from siliconize.scheduling import ScheduledGraph
from siliconize.sequential import SeqGraph
from siliconize.testbench import emit_testbench, generate_inputs, golden_outputs, vector_file
from siliconize.tools import find_verilator, find_yosys, simulate, synthesize
from siliconize.verilog import decl, emit_verilog, port_names

from . import sched_programs
from .helpers import EXAMPLES, HERE, ise_timing_unavailable, ise_unavailable, needs_sim, check_rtl, write_design

SCHED = HERE / "sched_programs.py"
SEQ = HERE / "seq_programs.py"
PROGS = HERE / "programs.py"

needs_yosys = pytest.mark.skipif(find_yosys() is None, reason="yosys not installed")

# (source, top, options): every new mode on many designs
CASES = [
    # timing-aware loop bodies (clock in MHz)
    (SEQ, "gcd", dict(clock=200)), (SEQ, "isqrt", dict(clock=200)), (SEQ, "isqrt", dict(clock=100)),
    (SEQ, "mac", dict(clock=200)), (SEQ, "collatz", dict(clock=200)), (SEQ, "two_loops", dict(clock=200)),
    (SEQ, "sum_squares", dict(clock=150)), (SEQ, "search", dict(clock=300)), (SEQ, "popcount_for", dict(clock=300)),
    (SCHED, "horner", dict(clock=150)), (SCHED, "chain", dict(clock=150)), (SCHED, "digit_sum", dict(clock=150)),
    # lanes
    (SEQ, "gcd", dict(lanes=3)), (SEQ, "isqrt", dict(lanes=2)), (SEQ, "two_loops", dict(lanes=4)),
    (SEQ, "count_to", dict(lanes=2)), (SEQ, "search", dict(lanes=5)), (SCHED, "gcd_lanes", {}),
    (EXAMPLES / "gcd.py", None, dict(lanes=2)),
    # resource sharing
    (SCHED, "mlp", dict(multipliers=4)), (SCHED, "mlp", dict(multipliers=1)), (SCHED, "mlp", dict(fit="xc6slx9")),
    (SCHED, "mlp_shared", {}), (SCHED, "products", dict(multipliers=1)), (SCHED, "chain", dict(multipliers=1)),
    (SCHED, "ratios", dict(dividers=1)), (SEQ, "scale", dict(multipliers=2)),
    (PROGS, "div_by_expr", dict(dividers=1)), (PROGS, "div_by_expr", dict(dividers=2, clock=100)),
    # (products by constants are adders, not multipliers: a multiplier budget leaves such designs as they are)
    # combinations
    (SCHED, "mlp", dict(multipliers=4, clock=150)), (SCHED, "mlp_shared", dict(lanes=2)),
    (SCHED, "chain", dict(multipliers=1, clock=150, lanes=2)), (SEQ, "mac", dict(multipliers=1, lanes=3, clock=200)),
    (SCHED, "products", dict(multipliers=1, clock=200)), (SEQ, "collatz", dict(lanes=2, clock=150)),
    # multi-cycle units: operations longer than one clock period
    (SCHED, "ratios", dict(dividers=1, clock=50)), (SCHED, "ratios", dict(dividers=2, clock=50)),
    (SCHED, "ratios", dict(dividers=1, clock=100)), (SCHED, "digit_sum", dict(clock=50)),
    (SCHED, "digit_sum", dict(clock=100, lanes=2)), (PROGS, "div_by_expr", dict(dividers=1, clock=50)),
    (PROGS, "div_by_expr", dict(dividers=2, clock=100)), (SEQ, "indexed_div", dict(clock=100)),
    (SCHED, "horner", dict(clock=100)), (SCHED, "horner", dict(clock=100, multipliers=1)),
    (SEQ, "collatz", dict(clock=100)),
]
MC_CASES = [c for c in CASES if c[1] in ("ratios", "digit_sum", "div_by_expr", "horner") and c[2].get("clock")
            and c[2]["clock"] <= 100]


def _id(case):
    src, top, opts = case
    return f"{top or src.stem}-" + ("-".join(f"{k}{v}" for k, v in opts.items()) or "decorated")


def _compile(src, top, opts):
    graph, compiler = compile_file(src, top, opts)
    return graph, getattr(compiler.module, graph.name)


def _vectors(graph, n=400, seed=7, limit=3000):
    inputs, _ = generate_inputs(graph, n, seed=seed)
    if len(inputs) > limit:
        inputs = inputs[:: len(inputs) // limit]
    return inputs


# -- the decorators are plain Python ------------------------------------------------------------
def test_decorators_are_noops_in_python():
    x = [100, -128, 7, 127]
    assert sched_programs.mlp_shared(x) == sched_programs.mlp(x)
    assert sched_programs.gcd_lanes(84, 36) == 12
    assert sched_programs.mlp_shared.__name__ == "mlp_shared"  # the function itself, not a wrapper
    assert sched_programs.gcd_lanes.__siliconize_options__ == {"lanes": 4}
    with pytest.raises(ValueError):
        scheduling.share()
    with pytest.raises(ValueError):
        scheduling.schedule(lanes=0)
    with pytest.raises(ValueError):
        scheduling.schedule(clock=-5)
    with pytest.raises(ValueError):
        scheduling.schedule(fit="no_such_device")


def test_options_from_decorator_and_override():
    g, _ = _compile(SCHED, "gcd_lanes", {})
    assert isinstance(g, ScheduledGraph) and g.lanes == 4
    g, _ = _compile(SCHED, "gcd_lanes", dict(lanes=2))        # the command line overrides the decorator
    assert g.lanes == 2
    g, _ = _compile(SCHED, "mlp_shared", {})
    assert len([u for u in g.units if u.cls == "mul"]) == 4


def test_other_decorators_are_rejected(tmp_path):
    p = tmp_path / "prog.py"
    p.write_text("import functools\nfrom siliconize import UInt\n@functools.lru_cache\n"
                 "def f(a: UInt[4]) -> UInt[4]:\n    return a\n")
    with pytest.raises(CompileError, match="decorators are not supported"):
        compile_file(p)


def test_default_is_unchanged():
    """Without options nothing is rescheduled: the existing one-cycle FSM / datapath backends."""
    for src, top in [(SEQ, "gcd"), (SEQ, "two_loops"), (SCHED, "mlp"), (EXAMPLES / "neuron.py", None)]:
        g, _ = _compile(src, top, {})
        assert not isinstance(g, ScheduledGraph)
    g, _ = _compile(SCHED, "mlp", dict(clock=50))   # combinational + clock: left to the datapath pipeliner
    assert not isinstance(g, ScheduledGraph)
    g, _ = _compile(SCHED, "mlp", dict(multipliers=100))  # budget not exceeded: nothing to share
    assert not isinstance(g, ScheduledGraph)
    g, _ = _compile(SEQ, "dot", dict(multipliers=1))  # constant weights are shift-add adders: no multiplier to share
    assert not isinstance(g, ScheduledGraph)


# -- the cycle-accurate model ----------------------------------------------------------------------
@pytest.mark.parametrize("case", CASES, ids=[_id(c) for c in CASES])
def test_model_matches_python(case):
    src, top, opts = case
    g, fn = _compile(src, top, opts)
    assert isinstance(g, ScheduledGraph)
    inputs = _vectors(g)
    for args, exp in zip(inputs, golden_outputs(fn, g, inputs)):
        got, cycles = g.run(*args)
        assert 1 <= cycles <= g.max_latency
        got = got if isinstance(got, tuple) else (got,)
        assert got == exp, f"{g.name}{args}: got {got}, expected {exp}"
    trace = g.stream(inputs[:300])
    assert [r for _, _, r in trace] == [g.run(*a)[0] for a in inputs[:300]]   # in input order
    outs = [o for _, o, _ in trace]
    assert outs == sorted(outs) and len(set(outs)) == len(outs)               # one result per cycle at most


@pytest.mark.parametrize("case", CASES, ids=[_id(c) for c in CASES])
def test_schedule_respects_constraints(case):
    src, top, opts = case
    g, _ = _compile(src, top, opts)
    budget = 1000 / g.options.clock - g.fam.reg_overhead if g.options.clock else None
    for b in g.blocks:
        assert len(b.delays) == b.X + 1 and len(b.states) == (b.X + 1 if b.II is None else b.II + b.X - b.D)
        assert b.kind == "idle" or 0 <= b.D <= b.X
        if budget is not None:
            for p, d in enumerate(b.delays):  # every phase fits the period, unless one operation alone does not
                warned = any(w.startswith("timing") for w in g.warnings)
                assert d <= budget + 1e-9 or b.long_ops or warned, (b.kind, p, d, budget)
    for cls, limit in g.limits.items():
        units = [u for u in g.units if u.cls == cls]
        assert len(units) <= limit
        for u in units:                                       # one operation per unit and state
            states = [st for sts, _ in u.spans for st in sts]
            for st in set(states):
                ops = {tuple(a.id for a in n.args) for sts, n in u.spans if st in sts}
                assert len(ops) == 1
            if u.mc:
                assert all(len(sts) == u.mc.get("II", u.mc["L"]) for sts, _ in u.spans)   # (a unit may take the next one in the last cycle)
    for kind in ("mul", "div"):
        if kind in g.limits:                                  # every operation is bound to a unit
            bound = sum(len(u.bindings) for u in g.units if u.kind == kind)
            assert bound >= g.unshared[kind]


def test_trivial_schedule_equals_one_cycle_fsm():
    """A schedule that changes nothing (budget not reached, no clock) has the FSM's exact timing."""
    for name in ["gcd", "isqrt", "mac", "two_loops", "search", "count_to", "collatz"]:
        plain, _ = _compile(SEQ, name, {})
        sched, _ = _compile(SEQ, name, dict(clock=1))  # 1 MHz: everything fits in one cycle
        assert all(b.X == 0 for b in sched.blocks) and not sched.phase_regs
        for args in _vectors(plain, 200):
            assert sched.run(*args) == plain.run(*args)
        assert sched.max_latency == plain.max_latency


def test_cycle_formula_and_split():
    """isqrt at 200 MHz: the iteration (9x9 multiply, compare, update) takes several cycles."""
    g, _ = _compile(SEQ, "isqrt", dict(clock=200))
    plain, _ = _compile(SEQ, "isqrt", {})
    loop = g.blocks[1]
    assert loop.D >= 1 and g.phase_regs                      # split into phases
    # 1 accept cycle + 8 iterations + the exiting evaluation, each D+1 cycles, + exit-only phases
    assert g.run(65535) == (255, 1 + 8 * (loop.D + 1) + loop.D + 1 + loop.exit_cycles)
    assert plain.run(65535) == (255, 10)
    assert max(loop.delays) < loop.orig_delay


def test_lanes_throughput():
    plain, _ = _compile(SEQ, "gcd", {})
    lanes, _ = _compile(SEQ, "gcd", dict(lanes=4))
    inputs = _vectors(plain, 500)[:500]
    span1 = sum(plain.run(*a)[1] for a in inputs)
    tr = lanes.stream(inputs)
    span4 = tr[-1][1] - tr[0][0]
    assert span4 * 2.5 < span1                                # > 2.5x the throughput with 4 lanes
    assert all(lanes.run(*a)[1] == plain.run(*a)[1] + 1 for a in inputs[:50])   # +1 cycle latency


def test_lane_valid_leaves_out_the_lane_ready():
    """XST 14.7 folds a lane's `in_valid && in_ready` into a LUT feeding itself when the lane's in_valid
    already contains its in_ready (docs/PORTABILITY.md): the wrapper must not put the ready in."""
    from siliconize.verilog import emit_verilog

    g, _ = _compile(SCHED, "chain", dict(multipliers=1, clock=150, lanes=2))
    v = emit_verilog(g)
    valids = re.findall(r"wire (lane\d+_valid) = ([^;]*);", v)
    assert len(valids) == 2, valids
    for name, expr in valids:
        assert "ready" not in expr and "free" not in expr, (name, expr)


def test_sharing_latency():
    g, _ = _compile(SCHED, "mlp", dict(multipliers=4))
    assert g.blocks[0].X + 1 == g.run(1, 2, 3, 4)[1] >= -(-56 // 4)
    tr = g.stream([(1, 2, 3, 4)] * 10)
    assert tr[1][0] - tr[0][0] == g.run(1, 2, 3, 4)[1]       # busy while working: II == latency


def test_describe_and_dump():
    g, _ = _compile(SCHED, "chain", dict(multipliers=1, clock=150, lanes=2))
    text = "\n".join(g.describe())
    assert "shared multiplier" in text and "2 lanes" in text and "per iteration" in text
    assert "unit mul" in g.dump()   # a multi-cycle unit (mul_mc0) at 150 MHz: the select decode no longer fits one cycle


def test_cli_reports_latency_and_throughput(tmp_path, capsys):
    from siliconize.cli import main

    assert main([str(SCHED), "--top", "mlp", "-o", str(tmp_path), "--max-multipliers", "4", "--vectors", "50"]) == 0
    out = capsys.readouterr().out
    assert "latency 14..14 cycles" in out or "latency" in out
    assert "throughput: one result per" in out and "shared multiplier" in out
    assert main([str(SEQ), "--top", "isqrt", "-o", str(tmp_path), "--clock", "200", "--lanes", "2",
                 "--vectors", "50"]) == 0
    out = capsys.readouterr().out
    assert "2 lanes" in out and "cycle(s) per iteration" in out


# -- RTL -------------------------------------------------------------------------------------------
def _write(tmp_path, g, fn, n=400):
    inputs = _vectors(g, n)
    return inputs, write_design(tmp_path, g, fn, inputs)


@needs_sim
@pytest.mark.parametrize("case", CASES, ids=[_id(c) for c in CASES])
def test_rtl_simulation_and_lint(tmp_path, case):
    g, fn = _compile(*case)
    _write(tmp_path, g, fn)
    check_rtl(tmp_path, g.name)


def _cycle_testbench(g, n, pattern=()):
    """Like the generated testbench, but logs the cycle of every accepted input and every result taken.

    out_ready follows `pattern` (cycle 0 = the cycle of the first accepted input; 1 after its end)."""
    ins, outs = port_names(g)
    types = [x.attrs["type"] for x in g.inputs] + [t for _, _, t in g.outputs]
    total = sum(t.width for t in types)
    pat = list(pattern) or [1]
    L = ["`timescale 1ns/1ps", "module tb;", f"reg [{total - 1}:0] vectors [0:{n - 1}];",
         "reg clk = 0, rst = 1, in_valid = 0, out_ready = 1; reg taken; integer cyc = 0, sent = 0, got = 0, t0 = 0;",
         f"reg [0:{len(pat) - 1}] pat = {len(pat)}'b{''.join('1' if p else '0' for p in pat)};"]
    L += [f"reg {decl(t)} {nm} = 0;" for nm, t in zip(ins, types)]
    L += [f"wire {decl(t)} {nm};" for nm, (_, _, t) in zip(outs, g.outputs)]
    L.append("wire in_ready, out_valid;")
    conns = [".clk(clk)", ".rst(rst)", ".in_valid(in_valid)", ".in_ready(in_ready)", ".out_valid(out_valid)",
             ".out_ready(out_ready)"]
    conns += [f".{x}({x})" for x in ins + outs]
    L.append(f"{g.name} dut ({', '.join(conns)});")
    L.append("always #5 clk = ~clk;")
    L.append("always @(posedge clk) cyc <= cyc + 1;")
    L.append(f"always @(negedge clk) out_ready = (sent == 0 || cyc - t0 >= {len(pat)}) ? 1'b1 : pat[cyc - t0];")
    hi = total - 1
    sl = []
    for t in types:
        sl.append(f"[{hi}:{hi - t.width + 1}]")
        hi -= t.width
    L.append("initial begin $readmemh(\"v.hex\", vectors); repeat (4) @(negedge clk); rst = 0;")
    L.append(f"  while (sent < {n}) begin @(negedge clk); in_valid = 1;")
    L += [f"    {nm} = vectors[sent]{s};" for nm, s in zip(ins, sl)]
    L.append("    #1 taken = in_ready; @(posedge clk); if (taken) begin $display(\"ACC %0d %0d\", sent, cyc); "
             "if (sent == 0) t0 = cyc; sent = sent + 1; end end")
    L.append("  @(negedge clk); in_valid = 0; end")
    L.append(f"always @(negedge clk) if (!rst && out_valid && out_ready) begin $display(\"OUT %0d %0d\", got, cyc); "
             f"got = got + 1; "
             f"if (got == {n}) begin $display(\"PASS:\"); $finish; end end")
    L.append(f"initial begin #({10 * (g.max_latency + 10) * n + 10 * len(pat) + 1000}); $display(\"FAIL: timeout\"); "
             "$finish; end")
    L.append("endmodule")
    return "\n".join(L) + "\n"


CYCLE_CASES = [(SCHED, "ratios", dict(dividers=1, clock=50)), (SCHED, "horner", dict(clock=100)),
               (SCHED, "digit_sum", dict(clock=100, lanes=2)),
               (SEQ, "isqrt", dict(clock=200)), (SEQ, "gcd", dict(lanes=3)), (SCHED, "mlp", dict(multipliers=4)),
               (SCHED, "chain", dict(multipliers=1, clock=150, lanes=2)), (SEQ, "two_loops", dict(lanes=2, clock=200)),
               (SCHED, "digit_sum", dict(clock=150, lanes=3))]


def _stall_pattern(n, seed, p=0.4):
    import random

    rng = random.Random(seed)
    return [1] + [int(rng.random() >= p) for _ in range(n - 1)]


@needs_sim
@pytest.mark.parametrize("stalls", [False, True], ids=["ready", "backpressure"])
@pytest.mark.parametrize("case", CYCLE_CASES, ids=[_id(c) for c in CYCLE_CASES])
def test_rtl_cycles_match_model(tmp_path, case, stalls):
    """The model is cycle-accurate: every accept and every result transfer happens on the predicted
    cycle, also under random output back-pressure (out_ready low on 40% of the cycles)."""
    g, fn = _compile(*case)
    inputs = _vectors(g, 150)[:150]
    pattern = _stall_pattern(min(150 * (g.max_latency + 4), 4000), seed=len(case[1] or "")) if stalls else []
    (tmp_path / "d.v").write_text(emit_verilog(g))
    (tmp_path / "v.hex").write_text(vector_file(g, inputs, golden_outputs(fn, g, inputs)))
    (tmp_path / "tb.v").write_text(_cycle_testbench(g, len(inputs), pattern))
    result = _run_tb(tmp_path)
    acc = [int(c) for c in re.findall(r"^ACC \d+ (\d+)$", result, re.M)]
    out = [int(c) for c in re.findall(r"^OUT \d+ (\d+)$", result, re.M)]
    assert len(acc) == len(out) == len(inputs), result[-1000:]
    model = g.stream(inputs, out_ready=pattern or None)
    t0 = acc[0]
    assert [a - t0 for a in acc] == [m[0] for m in model]
    assert [o - t0 for o in out] == [m[1] for m in model]
    if stalls:   # back-pressure really happened: it delayed results
        assert model != g.stream(inputs)


def _run_tb(d: Path) -> str:
    import subprocess

    v = find_verilator()
    cmd = [v, "--binary", "-Wno-fatal", "-Wno-lint", "-Wno-style", "--top-module", "tb", "-o", "simtb", "tb.v", "d.v"]
    subprocess.run(cmd, cwd=d, check=True, capture_output=True, text=True)
    return subprocess.run([str(d / "obj_dir" / "simtb")], cwd=d, capture_output=True, text=True).stdout


@needs_sim
def test_simulation_catches_bugs(tmp_path):
    """A corrupted expected value must FAIL for a shared design too."""
    g, fn = _compile(SCHED, "mlp", dict(multipliers=2))
    inputs, outputs = _write(tmp_path, g, fn, 100)
    outputs[42] = ((outputs[42][0] + 1) % (1 << 19),) + outputs[42][1:]
    (tmp_path / "v.hex").write_text(vector_file(g, inputs, outputs))
    result = simulate(tmp_path, "d.v", "tb.v", g.name, "verilator")
    assert not result.ok and "MISMATCH #42" in result.output


def _cells(r):
    stats = r.output[r.output.rfind("Printing statistics"):]
    cells = {}
    for n, c in re.findall(r"^\s+(\d+)\s+(\S+)\s*$", stats, re.M):
        cells[c] = cells.get(c, 0) + int(n)
    return cells


def test_fit_budget_counts_each_unit_at_its_own_width():
    """One 4-block multiplication among 20 one-block ones must not shrink every unit to 16 // 4 = 4: the worst
    case of n units is the n most expensive operations (4 + 12 = 16 blocks -> 13 units)."""
    g, _ = _compile(SCHED, "wide_among_narrow", dict(fit="xc6slx9"))
    assert g.limits["mul"] == 13, g.notes
    assert sum(sorted((scheduling.dsp_count(n, g.fam) for n in g.live_nodes() if scheduling.resource_class(n) == "mul"),
                      reverse=True)[:13]) <= 16


@needs_yosys
@pytest.mark.parametrize("opts, max_dsp", [({}, 999), (dict(fit="xc6slx9"), 16), (dict(multipliers=4), 4),
                                           (dict(multipliers=1), 1)], ids=["none", "fit", "mul4", "mul1"])
def test_sharing_reduces_dsp_blocks(tmp_path, opts, max_dsp):
    """yosys synth_xilinx -family xc6s: the DSP48A1 count drops to the budget; no latches."""
    g, fn = _compile(SCHED, "mlp", opts)
    _write(tmp_path, g, fn, 10)
    r = synthesize(tmp_path, "d.v", g.name, "spartan6")
    assert r.ok, r.summary
    cells = _cells(r)
    dsp = cells.get("DSP48A1", 0)
    assert not [c for c in cells if c.startswith(("LD", "$_DLATCH", "$dlatch", "$_SR"))], cells
    if not opts:
        assert dsp > 16                     # does not fit the XC6SLX9's 16 DSP48A1
    else:
        assert 1 <= dsp <= max_dsp, cells


@needs_yosys
@pytest.mark.parametrize("case", [(SEQ, "isqrt", dict(clock=200)), (SEQ, "gcd", dict(lanes=3)),
                                  (SCHED, "ratios", dict(dividers=1)), (SCHED, "chain", dict(multipliers=1, lanes=2))],
                         ids=["isqrt-clock", "gcd-lanes", "ratios-div", "chain-mul-lanes"])
def test_synthesis_no_latches(tmp_path, case):
    g, fn = _compile(*case)
    _write(tmp_path, g, fn, 10)
    r = synthesize(tmp_path, "d.v", g.name, "spartan6")
    assert r.ok, r.summary
    cells = _cells(r)
    assert any(c.startswith("FD") for c in cells)
    assert not [c for c in cells if c.startswith(("LD", "$_DLATCH", "$dlatch", "$_SR"))], cells


@needs_sim
def test_mojo_v3_board_simulation_shared(tmp_path):
    """The UART board wrapper drives a shared-multiplier design (in_ready low while busy)."""
    from siliconize.boards import mojo_v3

    g, fn = _compile(SCHED, "mlp_shared", {})
    inputs = [(1, 2, 3, 4), (-128, 127, -1, 0), (127, 127, 127, 127), (-128, -128, -128, -128), (5, -7, 99, -100),
              (0, 0, 0, 0)]
    outputs = golden_outputs(fn, g, inputs)
    (tmp_path / "d.v").write_text(emit_verilog(g))
    files = mojo_v3.write_files(tmp_path, g, "d.v", inputs, outputs)
    result = simulate(tmp_path, f"d.v {files['wrapper']}", files["tb"], "mojo_top", "verilator")
    assert result.ok, result.output[-2000:]


ISE_CASES = [(SCHED, "ratios", dict(dividers=1, clock=50)), (SCHED, "ratios", dict(dividers=2, clock=50)),
             (SCHED, "digit_sum", dict(clock=50)), (SCHED, "horner", dict(clock=100)),
             (SCHED, "mlp_shared", {}), (SCHED, "gcd_lanes", {}), (SEQ, "isqrt", dict(clock=200)),
             (SCHED, "products", dict(multipliers=1)), (SCHED, "ratios", dict(dividers=1)),
             (SCHED, "chain", dict(multipliers=1, clock=150, lanes=2))]


@pytest.mark.skipif(ise_unavailable() is not None, reason=str(ise_unavailable()))
@pytest.mark.parametrize("case", ISE_CASES, ids=[_id(c) for c in ISE_CASES])
def test_ise_netlist_matches_python(case, ise_dir):
    """XST's netlist of every new mode matches Python (Xilinx UNISIM models, Icarus)."""
    from siliconize.vendors import ise

    g, fn = _compile(*case)
    d = ise_dir
    inputs = _vectors(g, 300)[:1500]
    outputs = golden_outputs(fn, g, inputs)
    (d / f"{g.name}.v").write_text(emit_verilog(g))
    (d / f"{g.name}_vectors.hex").write_text(vector_file(g, inputs, outputs))
    (d / f"tb_{g.name}.v").write_text(emit_testbench(g, len(inputs), f"{g.name}_vectors.hex"))
    result = ise.netlist_check(d, f"{g.name}.v", g.name, f"tb_{g.name}.v")
    assert result.ok, result.summary


def test_seq_graph_untouched_types():
    g, _ = _compile(SEQ, "gcd", {})
    assert type(g) is SeqGraph


# -- multi-cycle units and timing warnings ----------------------------------------------------------
@pytest.mark.parametrize("case", MC_CASES, ids=[_id(c) for c in MC_CASES])
def test_long_operations_become_multicycle_units(case):
    """A divider / multiplier longer than one period is a multi-cycle unit, and then every phase's
    estimate fits the period (no timing warning)."""
    g, _ = _compile(*case)
    period = 1000.0 / g.options.clock
    assert any(u.mc for u in g.units)
    assert all(d + g.fam.reg_overhead <= period for b in g.blocks for d in b.delays), g.describe()
    assert not [w for w in g.warnings if w.startswith("timing")]


def test_ratios_divider_before_and_after():
    """The hardware finding: one shared divider at 50 MHz used to be one 22-26 ns operation."""
    g, _ = _compile(SCHED, "ratios", dict(dividers=1, clock=50))
    (u,) = [u for u in g.units if u.kind == "div"]
    assert u.mc and u.mc["L"] >= 2 and len(u.bindings) == 4
    assert max(d for b in g.blocks for d in b.delays) < 20.0 - g.fam.reg_overhead


def test_timing_warning_and_strict(tmp_path, capsys):
    """No silent timing failures: an estimate over the period warns, --strict makes it an error."""
    from siliconize.cli import main

    g, _ = _compile(SCHED, "products", dict(multipliers=1, clock=200))   # a DSP multiply > 5 ns
    assert [w for w in g.warnings if w.startswith("timing")]
    args = [str(SCHED), "--top", "products", "--max-multipliers", "1", "--clock", "200MHz", "--vectors", "20"]
    assert main(args + ["-o", str(tmp_path / "a")]) == 0
    assert "warning: timing" in capsys.readouterr().err
    assert main(args + ["-o", str(tmp_path / "b"), "--strict"]) == 1
    capsys.readouterr()
    # the datapath pipeliner too: a 40 x 40 multiply cannot be cut below one stage at 300 MHz
    args = [str(PROGS), "--top", "big", "--clock", "300MHz", "--vectors", "20"]
    assert main(args + ["-o", str(tmp_path / "c")]) == 0
    assert "warning: timing" in capsys.readouterr().err
    assert main(args + ["-o", str(tmp_path / "d"), "--strict"]) == 1
    capsys.readouterr()
    # and a design that meets its clock does not warn
    assert main([str(SCHED), "--top", "ratios", "--max-dividers", "1", "--clock", "50MHz", "--vectors", "20",
                 "-o", str(tmp_path / "e"), "--strict"]) == 0
    assert "warning: timing" not in capsys.readouterr().err


@pytest.mark.skipif(ise_timing_unavailable() is not None, reason=str(ise_timing_unavailable()))
@pytest.mark.parametrize("case", [(SCHED, "ratios", dict(dividers=1, clock=50)), (SCHED, "digit_sum", dict(clock=50))],
                         ids=["ratios-div1", "digit_sum"])
def test_ise_timing_met_with_multicycle_units(case, ise_dir):
    """Real place and route at 50 MHz (the finding: ratios had -3.55 ns slack)."""
    from siliconize.vendors import ise

    g, _ = _compile(*case)
    d = ise_dir
    (d / f"{g.name}.v").write_text(emit_verilog(g))
    r = ise.timing_check(d, f"{g.name}.v", g, 50.0)
    assert r.ok and r.report.worst_slack > 0, r.summary
