# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""Software-pipelined hardware loops (modulo scheduling): iteration k+1 starts II cycles after iteration k.

The same four checks as every scheduled design: the cycle-accurate model against Python, Verilator RTL against
Python (lint-clean), the RTL's accept / result cycles against the model (also under output back-pressure), and
the Xilinx XST netlist against Python. Plus the rule: which loops overlap, at which II, and that the overlap
shortens them (against the plain schedule of the same loop).
"""

import re

import pytest

from siliconize import scheduling
from siliconize.frontend import compile_file
from siliconize.scheduling import ScheduledGraph
from siliconize.testbench import emit_testbench, generate_inputs, golden_outputs, vector_file
from siliconize.verilog import emit_verilog

from .helpers import HERE, check_rtl, ise_unavailable, needs_sim, write_design
from .test_schedule import _cycle_testbench, _run_tb, _stall_pattern

MOD = HERE / "modulo_programs.py"
SEQ = HERE / "seq_programs.py"
MEM = HERE / "mem_programs.py"

# (source, top, options) -> (II, cycles per iteration of the plain schedule) of every hardware loop, in order;
# (None, n): the loop is not pipelined (n cycles per iteration as before)
EXPECT = {
    (MOD, "dot", (("clock", 100),)): [(1, 2)],
    (MOD, "fir_acc", (("clock", 100),)): [(1, 4)],                    # a rotating window: register to register
    (MOD, "fir_acc", (("clock", 100), ("multipliers", 1))): [(6, 7)],   # two products on one multiplier (operands registered first: 4 cycles, a new one every 3, chained)
    (MOD, "ram_scan", (("clock", 100),)): [(None, 1), (1, 4)],        # reads (3i) and writes (i) mod 64 meet 2+ iterations apart
    (MOD, "ram_stride", (("clock", 100),)): [(None, 1), (1, 4)],      # a[i + 3] = f(a[i]): the store is read 3 iterations later
    (MOD, "ram_two_areas", (("clock", 100),)): [(None, 1), (None, 1), (1, 2), (1, 5)],  # reads below 32, writes above: disjoint ranges
    (MOD, "ram_alias", (("clock", 100),)): [(None, 1), (2, 4)],       # data-dependent addresses: the order stays
    (MOD, "until_over", (("clock", 100),)): [(1, 2)],                 # a `break` known in the first cycle
    (MOD, "mac_limit", (("clock", 100),)): [(None, 3)],               # a `break` known late: not pipelined
    (MOD, "while_dot", (("clock", 100),)): [(1, 3)],
    (MOD, "fib_mul", (("clock", 100),)): [(None, 2)],                 # the product is the recurrence
    (MOD, "two_dots", (("clock", 100),)): [(1, 2), (1, 3)],
    (MOD, "dot", (("clock", 100), ("lanes", 2))): [(1, 2)],
    (SEQ, "mac", (("clock", 200),)): None,                            # (whatever the rule picks: checked below)
    (SEQ, "sum_squares", (("clock", 150),)): None,
    (SEQ, "search", (("clock", 300),)): None,
    (MEM, "histogram", ()): [(None, 1), (None, 2)],                   # read-modify-write of one RAM word
}
CASES = [(src, top, dict(opts)) for src, top, opts in EXPECT]


def _id(case):
    _, top, opts = case
    return f"{top}-" + ("-".join(f"{k}{v}" for k, v in opts.items()) or "decorated")


def _compile(src, top, opts):
    graph, compiler = compile_file(src, top, opts)
    return graph, getattr(compiler.module, graph.name)


def _vectors(g, n=400, seed=11):
    return generate_inputs(g, n, seed=seed)[0]


def _plain(monkeypatch, case):
    """The same design without software pipelining."""
    with monkeypatch.context() as m:
        m.setattr(scheduling, "_modulo_schedule", lambda *a, **k: None)
        return _compile(*case)[0]


@pytest.mark.parametrize("case", CASES, ids=[_id(c) for c in CASES])
def test_which_loops_are_pipelined(case, monkeypatch):
    src, top, opts = case
    g, _ = _compile(src, top, opts)
    plain = _plain(monkeypatch, case)
    loops = [(b.II, p.cycles_per_iteration) for b, p in zip(g.blocks[1:], plain.blocks[1:])]
    if EXPECT[src, top, tuple(opts.items())] is not None:
        assert loops == EXPECT[src, top, tuple(opts.items())], g.describe()
    for b, p in zip(g.blocks[1:], plain.blocks[1:]):
        if b.II is None:          # not pipelined: exactly the plain schedule
            assert (b.D, b.X, b.cycles_per_iteration) == (p.D, p.X, p.cycles_per_iteration)
            continue
        assert 1 <= b.II < p.D + 1 and b.II <= b.D and b.n_stages >= 2 and len(b.states) == b.II + b.X - b.D
        assert any("pipelined" in line for line in g.describe())
    assert g.max_latency <= plain.max_latency
    if any(b.II for b in g.blocks):
        assert g.max_latency < plain.max_latency
        for args in _vectors(g, 60):     # never slower than the plain schedule, the same results
            got, cycles = g.run(*args)
            assert (got, cycles <= plain.run(*args)[1]) == (plain.run(*args)[0], True)


@pytest.mark.parametrize("case", CASES, ids=[_id(c) for c in CASES])
def test_model_matches_python(case):
    g, fn = _compile(*case)
    assert isinstance(g, ScheduledGraph)
    inputs = _vectors(g)
    for args, exp in zip(inputs, golden_outputs(fn, g, inputs)):
        got, cycles = g.run(*args)
        assert 1 <= cycles <= g.max_latency
        got = got if isinstance(got, tuple) else (got,)
        assert got == exp, f"{g.name}{args}: got {got}, expected {exp}"
    trace = g.stream(inputs[:200])
    assert [r for _, _, r in trace] == [g.run(*a)[0] for a in inputs[:200]]


@needs_sim
@pytest.mark.parametrize("case", CASES, ids=[_id(c) for c in CASES])
def test_rtl_simulation_and_lint(tmp_path, case):
    g, fn = _compile(*case)
    write_design(tmp_path, g, fn, _vectors(g))
    check_rtl(tmp_path, g.name)


PIPELINED = [c for c in CASES if EXPECT[c[0], c[1], tuple(c[2].items())] and
             any(ii for ii, _ in EXPECT[c[0], c[1], tuple(c[2].items())])]


@needs_sim
@pytest.mark.parametrize("stalls", [False, True], ids=["ready", "backpressure"])
@pytest.mark.parametrize("case", PIPELINED, ids=[_id(c) for c in PIPELINED])
def test_rtl_cycles_match_model(tmp_path, case, stalls):
    """Every accept and every result transfer of the RTL happens on the cycle the model predicts."""
    g, fn = _compile(*case)
    inputs = _vectors(g, 120)[:120]
    pattern = _stall_pattern(min(120 * (g.max_latency + 4), 4000), seed=len(case[1])) if stalls else []
    (tmp_path / "d.v").write_text(emit_verilog(g))
    (tmp_path / "v.hex").write_text(vector_file(g, inputs, golden_outputs(fn, g, inputs)))
    (tmp_path / "tb.v").write_text(_cycle_testbench(g, len(inputs), pattern))
    result = _run_tb(tmp_path)
    acc = [int(c) for c in re.findall(r"^ACC \d+ (\d+)$", result, re.M)]
    out = [int(c) for c in re.findall(r"^OUT \d+ (\d+)$", result, re.M)]
    assert len(acc) == len(out) == len(inputs), result[-1000:]
    model = g.stream(inputs, out_ready=pattern or None)
    assert [a - acc[0] for a in acc] == [m[0] for m in model]
    assert [o - acc[0] for o in out] == [m[1] for m in model]


# Inputs that make the addresses of neighbouring iterations meet (all samples in one bin, equal consecutive
# addresses, a ramp, alternating bins): the overlap must never let an iteration miss a store of an earlier one.
ALIASING = [(MOD, "ram_alias", dict(clock=100)), (MOD, "ram_scan", dict(clock=100)),
            (MOD, "ram_stride", dict(clock=100)), (MOD, "ram_two_areas", dict(clock=100))]


def _aliasing_vectors(g):
    """xs patterns x loop counts (x the final read address for ram_two_areas) for a design of (xs[16], n[, k])."""
    top = g.name
    hi = g.inputs[0].hi
    patterns = [[0] * 16, [hi] * 16, [1] * 16, [min(i, hi) for i in range(16)], [i % 2 for i in range(16)],
                [(i // 2) % (hi + 1) for i in range(16)], [3, 3, 3, 4] * 4, [min(15 - i, hi) for i in range(16)]]
    n_hi = g.inputs[16].hi
    counts = sorted({0, 1, 2, 3, 4, 5, 15, 16, 17, n_hi})
    ks = [0, 3, 33, 63] if top == "ram_two_areas" else [None]
    return [(*xs, n, *([k] if k is not None else [])) for xs in patterns for n in counts for k in ks]


@pytest.mark.parametrize("case", ALIASING, ids=[_id(c) for c in ALIASING])
def test_aliasing_addresses_model(case):
    """Python = cycle model on inputs whose addresses collide in consecutive iterations."""
    g, fn = _compile(*case)
    inputs = _aliasing_vectors(g)
    for args, exp in zip(inputs, golden_outputs(fn, g, inputs)):
        got, _ = g.run(*args)
        assert (got if isinstance(got, tuple) else (got,)) == exp, f"{g.name}{args}"


@needs_sim
@pytest.mark.parametrize("case", ALIASING, ids=[_id(c) for c in ALIASING])
def test_aliasing_addresses_rtl(tmp_path, case):
    """Python = Verilator RTL (lint-clean) on the same inputs."""
    g, fn = _compile(*case)
    write_design(tmp_path, g, fn, _aliasing_vectors(g))
    check_rtl(tmp_path, g.name)


ISE_CASES = [(MOD, "ram_stride", dict(clock=100)), (MOD, "ram_alias", dict(clock=100)), (MOD, "dot", dict(clock=100)), (MOD, "fir_acc", dict(clock=100)), (MOD, "ram_scan", dict(clock=100)),
             (MOD, "until_over", dict(clock=100)), (MOD, "while_dot", dict(clock=100)),
             (MOD, "two_dots", dict(clock=100)), (MOD, "fir_acc", dict(clock=100, multipliers=1))]


@pytest.mark.skipif(ise_unavailable() is not None, reason=str(ise_unavailable()))
@pytest.mark.parametrize("case", ISE_CASES, ids=[_id(c) for c in ISE_CASES])
def test_ise_netlist_matches_python(case, ise_dir):
    """XST's netlist of a pipelined loop matches Python (Xilinx UNISIM models, Icarus)."""
    from siliconize.vendors import ise

    g, fn = _compile(*case)
    assert any(b.II for b in g.blocks)
    inputs = _vectors(g, 300)
    outputs = golden_outputs(fn, g, inputs)
    (ise_dir / f"{g.name}.v").write_text(emit_verilog(g))
    (ise_dir / f"{g.name}_vectors.hex").write_text(vector_file(g, inputs, outputs))
    (ise_dir / f"tb_{g.name}.v").write_text(emit_testbench(g, len(inputs), f"{g.name}_vectors.hex"))
    result = ise.netlist_check(ise_dir, f"{g.name}.v", g.name, f"tb_{g.name}.v")
    assert result.ok, result.summary


def test_board_build_falls_back_to_unpipelined_when_pipelined_does_not_fit(monkeypatch):
    """The decision to pipeline follows the device: a pipelined design the LUT estimate refuses is compiled again
    unpipelined (a design that fits, or an estimate that is not calibrated, keeps its pipelined loops)."""
    from siliconize import fit
    from siliconize.board_design import compile_board_design

    def verdict(luts, enforced=True):
        return lambda *a, **k: fit.Fit("xc6slx9", luts, 5720, luts, enforced)

    def loops(top="ram_stride"):
        return [b.II for b in compile_board_design(MOD, top, "mojo_v3")[0].blocks[1:]]

    with monkeypatch.context() as m:
        m.setattr(fit, "check", verdict(1000))
        assert loops() == [None, 1]                       # fits: pipelined
    with monkeypatch.context() as m:
        m.setattr(fit, "check", verdict(9000, enforced=False))
        assert loops() == [None, 1]                       # no calibrated estimate: as before
    with monkeypatch.context() as m:
        m.setattr(fit, "check", verdict(9000))
        assert loops() == [None, None]                    # refused: the unpipelined schedule
