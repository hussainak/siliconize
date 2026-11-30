# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""delay model, automatic pipelining to a clock, vendor timing reports."""

import json
import re
import shutil

import pytest

from siliconize import timing
from siliconize.frontend import compile_file
from siliconize.pipeline import parse_clock, pipeline
from siliconize.testbench import generate_inputs
from siliconize.tools import lint, simulate
from siliconize.verilog import emit_verilog
from .helpers import EXAMPLES, HERE, ise_timing_unavailable, ise_unavailable, needs_sim, write_design

PROGRAMS = HERE / "programs.py"
PIPE = HERE / "pipe_programs.py"
FIXED = HERE / "fixed_programs.py"
DATA = HERE / "data"



def test_parse_clock():
    assert parse_clock("50MHz") == 50 and parse_clock("50 mhz") == 50 and parse_clock("50") == 50
    assert parse_clock("20ns") == pytest.approx(50) and parse_clock(50e6) == 50 and parse_clock("0.1GHz") == 100
    with pytest.raises(ValueError):
        parse_clock("fast")


def test_timing_interface_is_stable():
    """Other schedulers (loops, resource sharing) use these: signatures and Family fields stay."""
    g, _ = compile_file(PROGRAMS, "mixed")
    n = [x for x in g.live_nodes() if x.op == "mul"][0]
    for fam in timing.FAMILIES:
        f = timing.family(fam)
        assert f.lut > 0 and f.carry_per_bit > 0 and f.dsp_mul > 0 and f.dsp_width >= 16 and f.reg_overhead > 0
        assert timing.op_delay(n, fam) > 0 and timing.critical_path(g, fam) > 0
        assert set(timing.arrival_times(g, fam)) == {x.id for x in g.live_nodes()}
    with pytest.raises(ValueError, match="unknown device family"):
        timing.family("nope")


def _compile_probe(tmp_path, name, spec):
    if spec["source"].startswith("file:"):
        return compile_file(HERE.parent / spec["source"][5:], spec["top"])[0]
    p = tmp_path / f"{name}.py"
    p.write_text("from siliconize import SInt, UInt\n" + spec["source"])
    return compile_file(p, spec["top"])[0]


def test_model_against_ise_calibration(tmp_path):
    """The spartan6 model against real ISE 14.7 post-route timing of the calibration probes
    (docs/TIMING.md). It must stay on the safe side: never more than 10% below ISE on any probe
    with a real logic path, and not wildly pessimistic on the typical one."""
    probes = json.loads((DATA / "ise_spartan6_probes.json").read_text())
    ratios = {}
    for name, spec in probes.items():
        g = _compile_probe(tmp_path, name, spec)
        model = pipeline(g, 1.0, "spartan6", margin=0.0, input_delay=0.0).est_period
        if spec["ise_ns"] > 3.0:  # below that the harness and the clock tree dominate
            ratios[name] = model / spec["ise_ns"]
    low = {k: round(v, 2) for k, v in ratios.items() if v < 0.9}
    assert not low, f"model under-estimates ISE: {low}"
    med = sorted(ratios.values())[len(ratios) // 2]
    assert 1.0 <= med <= 1.3, med


@pytest.mark.parametrize("fw", ["torch", "keras", "jax"])
def test_no_adder_chain_runs_into_a_dsp_through_a_stage_register(fw):
    """XST folds an add/sub into the DSP pre-adder of the product it feeds together with the pipeline
    register between them, so the adder's stage and the product's stage become one path (iris_keras: ISE
    20.1 ns where the stages were planned at 17.8). Every such pair must fit the budget as one path."""
    from siliconize.pipeline import _arrivals

    g, _ = compile_file(EXAMPLES / "ml" / f"iris_{fw}_fpga.py", f"iris_{fw}")
    plan = pipeline(g, 50)
    stage = plan._stage
    arr = _arrivals(plan._sigs, stage, timing.family(plan.family).input_delay)
    merged = [(s, d) for s in plan._sigs for d in s.merge if stage.get(d) == stage[s.name] - 1]
    assert any(s.merge for s in plan._sigs), "the model must see the product / adder pairs"
    for s, d in merged:
        assert arr[d] + s.delay_in(stage, stage[s.name]) <= plan.budget + 1e-9, (d, s.name)


def test_wide_mux_select_pays_for_its_fanout(tmp_path):
    """A compare result that selects 16-bit muxes is a high-fanout net (bitonic16 on the Mojo: 1.0-2.3 ns nets,
    four times per path, ISE 19.4-21.6 ns where the plain model said 16.95): the model charges it."""
    src = tmp_path / "swap.py"
    src.write_text("from siliconize import UInt\n"
                   "def swap(a: UInt[16], b: UInt[16], c: UInt[16], d: UInt[16]) -> tuple[UInt[16], UInt[16], UInt[16]]:\n"
                   "    s = a < b\n"
                   "    return (a if s else b, b if s else a, c if s else d)\n")
    g, _ = compile_file(src, "swap")
    cmp_node = next(n for n in g.live_nodes() if n.op == "lt")
    fan = timing.fanouts(g)
    assert fan[cmp_node.id] == 3 * 16 > timing.FANOUT_FREE
    assert timing.fanout_delay(1) == 0.0 and timing.fanout_delay(timing.FANOUT_FREE) == 0.0
    assert timing.fanout_delay(2 * timing.FANOUT_FREE) == pytest.approx(timing.family("spartan6").fanout_ns)
    assert timing.op_delay(cmp_node, fanout=fan[cmp_node.id]) > timing.op_delay(cmp_node)
    assert timing.critical_path(g) > max(timing.op_delay(n) for n in g.live_nodes())


def test_latency_one_is_byte_identical():
    """When the design already fits the clock, the pipelined output is exactly the default one."""
    for name in ("add", "mixed", "div_const", "rom_big", "sort4"):
        g, _ = compile_file(PROGRAMS, name)
        plan = pipeline(g, "10MHz")
        assert plan.latency == 1 and plan.reg_bits == 0
        assert plan.verilog() == emit_verilog(g)


def test_divider_is_split_by_quotient_bits():
    g, _ = compile_file(PROGRAMS, "div_wide")
    unpipelined = timing.min_period(g)
    assert unpipelined > 60  # ~70 ns: 14 MHz (ISE: 72.7 ns)
    plan = pipeline(g, 50)
    assert plan.latency >= 4 and plan.meets and not plan.notes
    assert max(plan.stage_delays) <= plan.budget + 1e-9
    v = plan.verilog()
    assert "module div_wide_pipe" in v and "_comb" not in v
    regs = re.findall(r"reg\s+(?:signed )?\[\d+:0\] (div\w+_r\d+_s\d+);", v)
    assert regs, "the divider's partial remainders must be registered between stages"


def test_wide_multiplier_is_split():
    g, _ = compile_file(PROGRAMS, "big")
    assert pipeline(g, 50).notes and "partial products" in pipeline(g, 50).notes[0]
    plan = pipeline(g, 100)
    assert plan.meets and plan.latency > 1 and "_pp" in plan.verilog()


def test_retiming_reduces_registers():
    for name, src in (("mlp_iris", PIPE), ("div_wide", PROGRAMS), ("poly", PIPE)):
        g, _ = compile_file(src, name)
        plain, retimed = pipeline(g, 100, retime=False), pipeline(g, 100)
        assert retimed.latency == plain.latency and max(retimed.stage_delays) <= retimed.budget + 1e-9
        assert retimed.reg_bits <= plain.reg_bits


def test_fsm_designs_are_left_alone():
    g, _ = compile_file(EXAMPLES / "gcd.py")
    plan = pipeline(g, 50)
    assert "FSM" in plan.notes[0] and plan.verilog() == emit_verilog(g)


def _run(tmp_path, source, top, clock, n=400):
    graph, compiler = compile_file(source, top)
    plan = pipeline(graph, clock)
    inputs, _ = generate_inputs(graph, n, seed=11)
    outputs = write_design(tmp_path, graph, getattr(compiler.module, graph.name), inputs, plan.verilog(), plan.latency)
    return graph, plan, inputs, outputs


PIPE_CASES = [(PIPE, n, c) for n in ("mlp_iris", "dot8", "div_chain", "poly", "mul_wide") for c in (50, 125)]
PIPE_CASES += [(PROGRAMS, n, 150) for n in ("mixed", "loops", "big", "div_const", "div_var", "div_signs",
                                            "div_by_expr", "div_wide", "div_min", "shift_guard", "powers",
                                            "rom_big", "table_2d", "sort4")]
PIPE_CASES += [(EXAMPLES / "neuron.py", None, 150), (EXAMPLES / "fixed_neuron.py", None, 150),
               (EXAMPLES / "neuron_array.py", None, 150), (PROGRAMS, "div_wide", 50)]


@needs_sim
@pytest.mark.parametrize("source, top, clock", PIPE_CASES,
                         ids=[f"{(t or s.stem)}@{c}" for s, t, c in PIPE_CASES])
def test_pipelined_simulation(tmp_path, source, top, clock):
    """Pipelined RTL is lint-clean and bit-exact with Python, in order, at the new latency."""
    graph, plan, _, _ = _run(tmp_path, source, top, clock)
    assert lint(tmp_path, "d.v", graph.name).ok
    r = simulate(tmp_path, "d.v", "tb.v", graph.name, "verilator")
    assert r.ok, r.output[-2000:]
    assert plan.meets or plan.notes


@needs_sim
def test_pipelined_with_gaps_and_reset(tmp_path):
    """out_valid follows in_valid through the pipeline (bubbles and reset), on the Mojo wrapper
    whose input FIFO stalls the design whenever the output FIFO lacks room."""
    from siliconize.boards import mojo_v3

    graph, plan, inputs, outputs = _run(tmp_path, PROGRAMS, "div_wide", 50)
    assert plan.latency > 1
    files = mojo_v3.write_files(tmp_path, graph, "d.v", inputs, outputs, fifo_depth=4)
    r = simulate(tmp_path, f"d.v {files['wrapper']}", files["tb"], "mojo_top", "verilator")
    assert r.ok, r.output[-2000:]


def test_cli_clock(tmp_path, capsys):
    from siliconize.cli import main

    assert main([str(PROGRAMS), "--top", "div_wide", "-o", str(tmp_path / "a")]) == 0
    out = capsys.readouterr().out
    assert "latency 1 cycle, estimated Fmax" in out and "div_wide_comb" in out
    assert main([str(PROGRAMS), "--top", "div_wide", "-o", str(tmp_path / "b"), "--board", "mojo_v3", "--quick"]) == 0
    assert "pipelined for 50 MHz" in capsys.readouterr().out   # the board's clock is the default target
    assert main([str(PROGRAMS), "--top", "div_wide", "-o", str(tmp_path / "c"), "--clock", "50MHz"]) == 0
    out = capsys.readouterr().out
    assert re.search(r"pipelined for 50 MHz \(spartan6\): latency [4-9] cycle", out) and "div_wide_pipe" in out
    assert (tmp_path / "a" / "div_wide.v").read_text() != (tmp_path / "c" / "div_wide.v").read_text()


def test_parse_twr():
    from siliconize.vendors import ise

    bad = ise.parse_twr((DATA / "div_wide_100mhz_failed.twr").read_text())
    assert not bad.met and bad.period == 10.0 and bad.worst_slack == pytest.approx(-62.72)
    assert bad.errors == 109 and bad.min_period == pytest.approx(72.72) and bad.worst_path["levels"] == "112"
    assert "FAILED at 100.0 MHz" in bad.summary()
    good = ise.parse_twr((DATA / "add16_100mhz_met.twr").read_text())
    assert good.met and good.worst_slack == pytest.approx(7.422) and good.errors == 0
    assert "MET" in good.summary() and not ise.parse_twr("no constraints here").met
    assert ise._main([str(DATA / "add16_100mhz_met.twr")]) == 0
    assert ise._main([str(DATA / "div_wide_100mhz_failed.twr")]) == 1


# -- Xilinx ISE (Docker): netlist equivalence and real timing of pipelined designs -----------------

ISE_PIPE = [(PROGRAMS, "div_wide", 50), (PIPE, "mlp_iris", 50), (EXAMPLES / "fixed_neuron.py", None, 150),
            (PROGRAMS, "big", 100), (PIPE, "div_chain", 50), (PROGRAMS, "div_const", 150)]


@pytest.mark.skipif(ise_unavailable() is not None, reason=str(ise_unavailable()))
@pytest.mark.parametrize("source, top, clock", ISE_PIPE, ids=[f"{(t or s.stem)}@{c}" for s, t, c in ISE_PIPE])
def test_ise_netlist_of_pipelined_design(source, top, clock, ise_dir):
    """The circuit XST builds from the pipelined Verilog matches Python (UNISIM simulation)."""
    from siliconize.vendors import ise

    graph, _ = compile_file(source, top)
    d = ise_dir
    _, plan, _, _ = _run(d, source, top, clock, n=300)
    assert plan.latency > 1
    shutil.move(d / "d.v", d / f"{graph.name}.v")
    shutil.move(d / "v.hex", d / f"{graph.name}_vectors.hex")
    (d / "tb.v").write_text((d / "tb.v").read_text().replace('"v.hex"', f'"{graph.name}_vectors.hex"'))
    r = ise.netlist_check(d, f"{graph.name}.v", graph.name, "tb.v")
    assert r.ok, r.summary


@pytest.mark.skipif(ise_timing_unavailable() is not None, reason=str(ise_timing_unavailable()))
@pytest.mark.parametrize("name, worst_before", [("div_wide", -40.0), ("div_var", -1.0)])
def test_ise_timing_before_and_after(name, worst_before, ise_dir):
    """real place and route at 50 MHz. The run-time dividers fail unpipelined (div_wide
    ~73 ns, div_var ~24 ns: the hardware regression) and meet once pipelined; the report's
    slack has the right sign."""
    from siliconize.vendors import ise

    graph, _ = compile_file(PROGRAMS, name)
    d = ise_dir
    (d / "before.v").write_text(emit_verilog(graph))
    (d / "after.v").write_text(pipeline(graph, 50).verilog())
    before = ise.timing_check(d, "before.v", graph, 50.0, workdir="t_before")
    after = ise.timing_check(d, "after.v", graph, 50.0, workdir="t_after")
    assert before.report and not before.ok and before.report.worst_slack < worst_before, before.summary
    assert after.report and after.ok and after.report.worst_slack > 0, after.summary
