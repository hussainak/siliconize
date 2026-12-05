# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""Loop-carried lists in RAM (siliconize.memory).

The same four checks as every scheduled design: the cycle-accurate model against Python, Verilator RTL against
Python (and the RTL's cycles against the model), and the Xilinx XST netlist against Python. Plus the rule itself:
which lists become RAMs (and that the others stay as they were).
"""

import pytest

from siliconize import timing
from siliconize.frontend import compile_file
from siliconize.scheduling import ScheduledGraph
from siliconize.testbench import emit_testbench, generate_inputs, golden_outputs, vector_file
from siliconize.tools import find_yosys, synthesize
from siliconize.verilog import emit_verilog

from .helpers import HERE, ise_unavailable, needs_sim, check_rtl, write_design
from .test_schedule import _cycle_testbench, _run_tb

PROGS = HERE / "mem_programs.py"

# top -> [(list name, banks, depth)]: banks 1 = updated in place, 2 = double-buffered
RAMS = {
    "histogram": [("h", 1, 128)],
    "ring_sum": [("buf", 1, 64)],
    "butterflies": [("xs", 2, 64)],
    "shifter": [("xs", 1, 80)],
    "small_list": [],
    "handoff": [("xs", 2, 64), ("ys", 1, 64)],
    "handoff_break": [("xs", 2, 64), ("ys", 1, 64)],
    "two_same_name": [("xs", 1, 256), ("xs_1", 1, 128)],
    "later_readers": [("ys", 1, 64)],
    "float_ring": [("buf", 1, 64)],
    "phase_stores": [("buf", 1, 64)],
    "store_then_read": [("buf", 1, 64)],
}
IN_RAM = [t for t, v in RAMS.items() if v]


def _compile(top, **opts):
    graph, compiler = compile_file(PROGS, top, opts)
    return graph, getattr(compiler.module, top)


def _vectors(g, n=250, seed=3):
    return generate_inputs(g, n, seed=seed)[0]


@pytest.mark.parametrize("top", RAMS)
def test_which_lists_become_rams(top):
    g, _ = _compile(top)
    assert isinstance(g, ScheduledGraph)
    assert [(m.name, m.banks, m.depth) for m in g.memories] == RAMS[top]
    # one load stage per loop with RAMs, in front of the loop; the RAMs' registers are gone from the loop
    assert [s.kind for s in g.stages].count("load") == len(RAMS[top])
    for m in g.memories:
        assert m.depth * m.type.width >= timing.RAM_MIN_BITS
        assert not any(p[0] == m.name and len(p[1]) == 1 for s in g.stages if s.kind != "load" for p in s.paths)


@pytest.mark.parametrize("top", RAMS)
def test_model_matches_python(top):
    g, fn = _compile(top)
    inputs = _vectors(g)
    for args, exp in zip(inputs, golden_outputs(fn, g, inputs)):
        got, cycles = g.run(*args)
        assert 1 <= cycles <= g.max_latency
        assert (got if isinstance(got, tuple) else (got,)) == exp, f"{top}{args}"
    trace = g.stream(inputs[:100])
    assert [r for _, _, r in trace] == [g.run(*a)[0] for a in inputs[:100]]


@pytest.mark.parametrize("top", IN_RAM)
def test_ram_and_registers_agree(top, monkeypatch):
    """The same program with its lists as registers (RAM rule switched off) gives the same results."""
    g, _ = _compile(top)
    monkeypatch.setattr(timing, "RAM_MIN_BITS", 1 << 30)
    monkeypatch.setattr(timing, "RAM_MIN_BITS_STORED", 1 << 30)
    r, _ = _compile(top)
    assert g.memories and not r.memories
    for args in _vectors(g, 150):
        assert g.run(*args)[0] == r.run(*args)[0]


@pytest.mark.parametrize("top, latched", [("handoff", 2), ("handoff_break", 4)])
def test_a_handed_on_ram_is_copied_not_latched(top, latched):
    """`ys = list(xs)` after a loop that pushed into `xs`: the second loop's load stage copies the first RAM word by
    word (the counter, the source's bank and, when the loop's exit applies its last push, the push condition and the
    pushed value), where it used to latch all 64 words in registers behind a 64-way select."""
    g, _ = _compile(top)
    loads = [s for s in g.stages if s.kind == "load"]
    assert len(loads) == 2
    assert len(loads[0].regs) > 16               # the program's inputs, latched
    assert len(loads[1].regs) == latched


def test_later_loops_read_the_ram_not_registers():
    """The loops after the one that fills `ys` read its RAM (by index, through a permutation and at a constant): the list
    is in no later loop's registers, and no load stage copies it (the one load stage is the filling loop's)."""
    g, _ = _compile("later_readers")
    assert [s.kind for s in g.stages].count("load") == 1
    for st in g.stages[2:]:
        assert not any(p[0] == "ys" for p in st.paths)
        assert not any(p[0] == "zs" for p in st.paths)
    assert len(g.stages) == 4 and len(g.stages[1].regs) < 20


def test_stores_guarded_by_a_constant_compare_stay_two_writes():
    """`if ph == 1` / `if ph == 2` look like the index tests of elements 1 and 2: the list is still updated in place by its
    two stores (two memory writes, and the load loop's), not as a whole (one write per element: 64)."""
    g, _ = _compile("phase_stores")
    writes = [n for n in g.live_nodes() if n.op == "memwr"]
    assert len(writes) == 3, len(writes)


def test_ram_designs_pay_the_load_latency():
    """The price of a RAM: `depth` cycles to load it before the loop starts."""
    g, _ = _compile("histogram")
    assert g.run(*([3] * 16), 0, 3)[1] >= 128 + 2


def test_verilog_is_the_portable_ram_pattern():
    g, _ = _compile("histogram")
    v = emit_verilog(g)
    assert "h_ram [0:127]" in v and "h_rd <= h_ram[" in v and "<= h_wd;" in v
    assert "initial for" in v            # contents defined from the start (no X in simulation)
    for banned in ("RAMB", "RAM64", "$readmem", "SB_RAM"):
        assert banned not in v


@pytest.mark.skipif(find_yosys() is None, reason="yosys not installed")
@pytest.mark.parametrize("top", ["histogram", "butterflies"])
def test_yosys_infers_a_ram(tmp_path, top):
    g, fn = _compile(top)
    inputs = _vectors(g, 20)
    write_design(tmp_path, g, fn, inputs)
    r = synthesize(tmp_path, "d.v", g.name, "spartan6")
    assert r.ok, r.summary
    assert any(k in r.output for k in ("RAMB", "RAM64M", "RAM32M", "RAM128", "RAM256", "RAM64X", "RAM32X")), r.output[-1500:]


@needs_sim
@pytest.mark.parametrize("top", RAMS)
def test_rtl_simulation_and_lint(tmp_path, top):
    g, fn = _compile(top)
    write_design(tmp_path, g, fn, _vectors(g, 150))
    check_rtl(tmp_path, g.name)


@needs_sim
@pytest.mark.parametrize("stalls", [False, True], ids=["ready", "backpressure"])
@pytest.mark.parametrize("top", ["histogram", "ring_sum", "butterflies"])
def test_rtl_cycles_match_model(tmp_path, top, stalls):
    """The model is cycle-accurate for RAMs too: every accept and result on the predicted cycle."""
    import re

    g, fn = _compile(top)
    inputs = _vectors(g, 40)[:40]
    pattern = [1, 0, 0, 1, 0, 1, 1, 0] * 600 if stalls else []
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


@pytest.mark.heavy
@pytest.mark.skipif(ise_unavailable() is not None, reason=str(ise_unavailable()))
@pytest.mark.parametrize("top", [t for t in IN_RAM if t != "handoff_break"])    # (its 4,000-cycle vectors take too long in the
def test_ise_netlist_matches_python(top, ise_dir):                         # netlist; its RTL and the CNNs' netlists cover it)
    """XST's netlist (UNISIM simulation) of every RAM design matches Python."""
    from siliconize.vendors import ise

    g, fn = _compile(top)
    d = ise_dir
    inputs = _vectors(g, 60)
    outputs = golden_outputs(fn, g, inputs)
    (d / f"{g.name}.v").write_text(emit_verilog(g))
    (d / f"{g.name}_vectors.hex").write_text(vector_file(g, inputs, outputs))
    (d / f"tb_{g.name}.v").write_text(emit_testbench(g, len(inputs), f"{g.name}_vectors.hex"))
    result = ise.netlist_check(d, f"{g.name}.v", g.name, f"tb_{g.name}.v")
    assert result.ok, result.summary
