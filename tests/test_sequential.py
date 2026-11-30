# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""Multi-cycle designs (hardware loops -> FSM) and array ports."""

import re

import pytest

from siliconize import Array, SInt, UInt
from siliconize.frontend import CompileError, compile_file
from siliconize.sequential import SeqGraph
from siliconize.testbench import call_python, emit_testbench, generate_inputs, golden_outputs, limit_vectors, vector_file, write_cycles
from siliconize.tools import find_yosys, simulate, synthesize
from siliconize.verilog import emit_verilog

from . import seq_programs
from .helpers import HERE, mojo_layout, needs_sim, check_rtl, write_design

PROGRAMS = HERE / "seq_programs.py"
SEQ = [f.__name__ for f in seq_programs.SEQUENTIAL]
COMB = [f.__name__ for f in seq_programs.COMBINATIONAL]
ALL = SEQ + COMB

needs_yosys = pytest.mark.skipif(find_yosys() is None, reason="yosys not installed")


def _compile(name):
    graph, compiler = compile_file(PROGRAMS, name)
    return graph, getattr(compiler.module, name)


def test_array_type():
    t = Array[SInt[8], 4]
    assert (t.elem, t.length) == (SInt[8], 4) and repr(t) == "Array[SInt[8], 4]"
    assert t([1, 200, -129, 3]) == [1, -56, 127, 3]
    with pytest.raises(TypeError):
        Array[SInt[8]]
    with pytest.raises(ValueError):
        Array[SInt[8], 0]


@pytest.mark.parametrize("name", SEQ)
def test_is_sequential(name):
    graph, _ = _compile(name)
    assert isinstance(graph, SeqGraph) and graph.stages


@pytest.mark.parametrize("name", COMB)
def test_arrays_stay_combinational(name):
    graph, _ = _compile(name)
    assert not getattr(graph, "stages", None)


@pytest.mark.parametrize("name", ALL)
def test_ir_matches_python(name):
    """The cycle-accurate FSM model is bit-exact with Python and within its latency bound."""
    graph, fn = _compile(name)
    inputs, _ = generate_inputs(graph, 1500, seed=11)
    for args, exp in zip(inputs, golden_outputs(fn, graph, inputs)):
        if isinstance(graph, SeqGraph) and graph.stages:
            got, cycles = graph.run(*args)
            assert 1 <= cycles <= graph.max_latency
        else:
            got = graph.interpret(*args)
        got = got if isinstance(got, tuple) else (got,)
        assert got == exp, f"{name}{args}: got {got}, expected {exp}"


def test_cycle_counts():
    g, _ = _compile("gcd")
    # 1 accept cycle + one per iteration + one to leave the loop
    assert g.run(12, 8) == (4, 4)            # (12,8) -> (4,8) -> (4,4)
    assert g.run(7, 7) == (7, 2)
    assert g.run(255, 1)[1] == 1 + 254 + 1
    g, _ = _compile("isqrt")
    assert g.run(65535) == (255, 10) and g.run(0) == (0, 10)
    g, _ = _compile("mac")
    assert g.run(0, 1, 2, 3, 4, 5, 6, 7, 8)[1] == 2
    assert g.run(5, 1, 2, 3, 4, 5, 6, 7, 8) == (1 * 5 + 2 * 6 + 3 * 7 + 4 * 8 + 1 * 5, 7)
    g, _ = _compile("two_loops")
    assert g.run(63, 3) == ((1, 2), 1)       # early return before the first loop
    g, _ = _compile("search")
    assert g.run(5, 6, 7, 8, 7) == (2, 4)    # return from inside the loop


def test_register_widths():
    """Widths come from a sound fixed point, not from guesses."""
    def regs(name):
        g, _ = _compile(name)
        return {r.name: r.type for s in g.stages for r in s.regs}

    assert regs("gcd") == {"a_q": UInt[8], "b_q": UInt[8]}              # `a - b` under `a > b` stays 8 bits
    assert regs("popcount_for")["count_q"] == UInt[5]                    # bounded by 16 iterations
    assert regs("mac")["acc_q"] == SInt[18]                              # 7 * (-128 * -128) fits
    assert regs("count_to")["i_q"] == UInt[6]                            # i < n caps i (widening + narrowing)
    assert regs("isqrt")["lo_q"] == UInt[8]
    g, _ = _compile("popcount")                                         # unbounded `while`: sound but wide
    assert {r.name: r.type for r in g.stages[0].regs}["count_q"] == UInt[13]
    assert any("accumulator" in n for n in g.stages[0].notes)


def test_certain_break_leaves_no_fallback_exit(monkeypatch):
    """`for i in range(N): ... if i == N - 1: break` never runs out of iterations: its exit values are the
    break's, so the registers carried into the iteration are not read again at the exit (no mux with them)."""
    from siliconize.sequential import _Lowering

    def exit_muxes():
        g, _ = _compile("break_last")
        return [n for n in g.live_nodes() if n.op == "mux" and any(a.op == "reg" for a in n.args)]

    assert not exit_muxes()
    monkeypatch.setattr(_Lowering, "_true_at_last", lambda self, p, head: False)      # the old lowering
    assert exit_muxes()


def test_netlist_simulation_is_limited_by_its_cost():
    """A gate-level run takes time ~ netlist lines x cycles (fft64_loop: 70 minutes for 1512 vectors): the
    testbench keeps fewer vectors then, and every vector when the run is short or the design single-cycle."""
    g, _ = _compile("gcd")
    tb = emit_testbench(g, 1512, "v.hex")
    assert limit_vectors(tb, 100, netlist_lines=2000) == tb and limit_vectors(tb, None, netlist_lines=10 ** 9) == tb
    cut = limit_vectors(tb, 100, netlist_lines=400_000, seconds=60)
    n = int(re.search(r"localparam integer N  = (\d+);", cut).group(1))
    assert 32 <= n < 1512 and cut.replace(f"N  = {n};", "N  = 1512;") == tb
    assert limit_vectors(tb, 100, netlist_lines=1_000_000, seconds=1).count("N  = 32;") == 1     # 32 while they fit
    # ... but never planned past half the simulator's time limit, and at least one vector
    assert limit_vectors(tb, 40_000, netlist_lines=70_000, seconds=1).count("N  = 2;") == 1
    assert limit_vectors(tb, 100, netlist_lines=10 ** 9, seconds=1).count("N  = 1;") == 1


def test_cycles_file_beside_the_testbench(tmp_path):
    g, _ = _compile("gcd")
    inputs = [(12, 8), (255, 1)]
    write_cycles(tmp_path / "tb_gcd.v", g, inputs)
    assert float((tmp_path / "tb_gcd.cycles").read_text()) == (g.run(12, 8)[1] + g.run(255, 1)[1]) / 2


def test_array_ports():
    g, fn = _compile("mac")
    assert [n.name for n in g.inputs] == ["n", "xs_0", "xs_1", "xs_2", "xs_3", "ws_0", "ws_1", "ws_2", "ws_3"]
    assert call_python(fn, g, (2, 1, 2, 3, 4, 10, 20, 30, 40)) == (50,)
    g, fn = _compile("scale")
    assert [name for name, _, _ in g.outputs] == ["result_0_0", "result_0_1", "result_0_2", "result_1"]
    assert call_python(fn, g, (1, 2, 3, 3)) == (3, 6, 9, 9)
    g, fn = _compile("prefix_sums")
    assert [name for name, _, _ in g.outputs] == ["result_0", "result_1", "result_2"]


def test_host_layout_with_arrays():
    from siliconize.host import pack, unpack

    g, _ = _compile("mac")
    lay = mojo_layout(g)
    assert lay["arg_shapes"] == [None, 4, 4] and (lay["in_bytes"], lay["out_bytes"]) == (9, 3)
    vals = (5, -1, 2, -128, 127, 3, -4, 5, -6)
    assert unpack(pack(vals, lay["inputs"], lay["in_bytes"]), lay["inputs"]) == vals


def _src(tmp_path, body):
    p = tmp_path / "prog.py"
    p.write_text("from siliconize import UInt, SInt, Array\n" + body)
    return p


def test_plain_while_compiles(tmp_path):
    g, _ = compile_file(_src(tmp_path, "def f(a: UInt[4]) -> UInt[4]:\n    while a:\n        a -= 1\n    return a\n"))
    assert g.run(9) == (0, 11)


def test_while_false_is_skipped(tmp_path):
    g, _ = compile_file(_src(tmp_path, "def f(a: UInt[4]) -> UInt[4]:\n    while False:\n        a += 1\n    return a\n"))
    assert not getattr(g, "stages", None)


_H = ("def _total(x, n):\n    acc = 0\n    for i in range(4):\n        if i >= n:\n            break\n        acc += x[i]\n"
      "    return acc\n"
      "def _cd(v):\n    while v > 1:\n        v -= 1\n    return v\n")


@pytest.mark.parametrize("src, message", [
    # a helper with a hardware loop is only allowed as a whole top-level statement
    (_H + "def f(x: Array[UInt[4], 4], n: UInt[3]) -> UInt[7]:\n    t = 0\n    if n > 1:\n        t = _total(x, n)\n"
     "    return t\n", "top-level statement"),
    (_H + "def f(x: Array[UInt[4], 4], n: UInt[3]) -> UInt[7]:\n    return _total(x, n) + 1\n", "top-level statement"),
    (_H + "def f(a: UInt[4]) -> UInt[4]:\n    return _cd(a) if a else 0\n", "top-level statement"),
    (_H + "def f(a: UInt[4]) -> UInt[7]:\n    s = 0\n    for i in range(a):\n        s += _cd(i)\n    return s\n",
     "top-level statement"),
    (_H + "def f(a: UInt[4]) -> UInt[7]:\n    s = 0\n    for i in range(2):\n        s += _cd(a + i)\n    return s\n",
     "top-level statement"),
    (_H + "def _g(v):\n    if v:\n        v = _cd(v)\n    return v\ndef f(a: UInt[4]) -> UInt[4]:\n    return _g(a)\n",
     "top-level statement"),
    ("def _g(v):\n    if v == 0:\n        return 5\n    while v > 1:\n        v -= 1\n    return v\n"
     "def f(a: UInt[4]) -> UInt[4]:\n    return _g(a)\n", "only `return` as its last statement"),
    # a list changed in a hardware loop through an alias would leave the alias stale
    ("def f(a: UInt[3]) -> UInt[4]:\n    xs = [0, 1]\n    ys = xs\n    for i in range(a):\n        xs[0] += 1\n"
     "    return ys[0]\n", "another name"),
    # a counter that grows without any bound the compiler can prove
    ("def f(a: UInt[4]) -> UInt[8]:\n    n = 0\n    x = a\n    while x != 1:\n        x = x * 3 + 1 if x & 1 else x >> 1\n"
     "        n += 1\n    return n\n", "cannot bound the value range of loop variable 'x'"),
    ("def f(a: UInt[4]) -> UInt[8]:\n    n = 0\n    while n != 1000:\n        n = n * 2 + a\n    return n\n",
     "cannot bound the value range of loop variable 'n'"),
    ("def f(a: UInt[4]) -> UInt[4]:\n    if a:\n        while a:\n            a -= 1\n    return a\n", "top level"),
    ("def f(a: UInt[4]) -> UInt[4]:\n    while a:\n        while a:\n            a -= 1\n    return a\n", "top level"),
    ("def f(a: UInt[4]) -> UInt[8]:\n    s = 0\n    for i in range(a):\n        for j in range(i):\n            s += j\n"
     "    return s\n", "nested hardware loops"),
    ("def f(a: UInt[4]) -> UInt[4]:\n    for i in range(0, a, a):\n        a -= 1\n    return a\n", "non-zero constant"),
    ("def f(a: UInt[4]) -> UInt[4]:\n    while a:\n        a -= 1\n    else:\n        a = 3\n    return a\n", "while/else"),
    ("def f(a: UInt[4]) -> UInt[4]:\n    xs = [a]\n    while a:\n        a -= 1\n        xs.append(a)\n    return a\n",
     "changes length"),
    ("def f(a: UInt[4]) -> UInt[4]:\n    for i in range(a):\n        y = i\n    return y\n", "every path"),
    ("def f(a: UInt[4]) -> UInt[4]:\n    for x in [1, 2, 3]:\n        if x == a:\n            break\n    return a\n",
     "range"),
    ("def f(a: UInt[4]) -> UInt[4]:\n    while a:\n        a -= 1\n        if a == 3:\n            return 1\n", "without returning"),
    ("def f(x: Array[UInt[4], 2]) -> Array[UInt[4], 3]:\n    return x\n", "array of 3 values"),
    ("def f(x: list) -> UInt[4]:\n    return 1\n", "Array"),
])
def test_errors(tmp_path, src, message):
    with pytest.raises(CompileError, match=message):
        compile_file(_src(tmp_path, src))


def _rtl(tmp_path, name, n=400, seed=3):
    graph, fn = _compile(name)
    inputs, _ = generate_inputs(graph, n, seed=seed)
    seq = isinstance(graph, SeqGraph) and graph.stages
    outputs = write_design(tmp_path, graph, fn, inputs, latency=graph.max_latency if seq else None)
    return graph, inputs, outputs


@needs_sim
@pytest.mark.parametrize("name", ALL)
def test_simulation_and_lint(tmp_path, name):
    _rtl(tmp_path, name)
    check_rtl(tmp_path, name)


@needs_sim
def test_simulation_catches_bugs(tmp_path):
    """Corrupted expected values must FAIL for a variable-latency design too."""
    graph, inputs, outputs = _rtl(tmp_path, "gcd", n=200)
    outputs[57] = ((outputs[57][0] + 1) % 256,)
    (tmp_path / "v.hex").write_text(vector_file(graph, inputs, outputs))
    result = simulate(tmp_path, "d.v", "tb.v", "gcd", "verilator")
    assert not result.ok and "MISMATCH #57" in result.output


@needs_sim
def test_watchdog(tmp_path):
    """A design slower than its declared bound is reported as a timeout, not a hang."""
    graph, inputs, outputs = _rtl(tmp_path, "gcd", n=50)
    (tmp_path / "tb.v").write_text(emit_testbench(graph, len(inputs), "v.hex", max_latency=2))
    result = simulate(tmp_path, "d.v", "tb.v", "gcd", "verilator")
    assert not result.ok and "timeout" in result.output


@needs_yosys
@pytest.mark.parametrize("name", ["gcd", "mac", "two_loops", "isqrt"])
def test_synthesis_spartan6_no_latches(tmp_path, name):
    _rtl(tmp_path, name, n=10)
    r = synthesize(tmp_path, "d.v", name, "spartan6")
    assert r.ok, r.summary
    assert "FD" in r.summary  # registers were inferred
    stats = r.output[r.output.rfind("Printing statistics"):]
    cells = re.findall(r"^\s+\d+\s+(\S+)\s*$", stats, re.M)
    assert cells and not [c for c in cells if c.startswith(("LD", "$_DLATCH", "$dlatch", "$_SR"))], cells


@needs_sim
def test_mojo_v3_board_simulation_multicycle(tmp_path):
    """The UART wrapper waits for in_ready and the variable-latency result."""
    from siliconize.boards import mojo_v3

    graph, fn = _compile("gcd")
    inputs = [(12, 8), (0, 5), (255, 1), (100, 75), (7, 7), (0, 0), (1, 255), (221, 13)]
    outputs = golden_outputs(fn, graph, inputs)
    (tmp_path / "d.v").write_text(emit_verilog(graph))
    files = mojo_v3.write_files(tmp_path, graph, "d.v", inputs, outputs)
    result = simulate(tmp_path, f"d.v {files['wrapper']}", files["tb"], "mojo_top", "verilator")
    assert result.ok, result.output[-2000:]


def test_helper_loop_is_the_same_fsm_as_the_loop_written_out():
    """A helper called at top level inlines to exactly the FSM of the loop written in the compiled function."""
    from siliconize.srcmap import strip_comments

    inline, helper = (strip_comments(emit_verilog(_compile(n)[0])).replace(n, "TOP")    # (source lines differ)
                      for n in ("helper_for_inline", "helper_for"))
    line = re.compile(r"line \d+")
    assert line.sub("line N", helper) == line.sub("line N", inline)
    assert len(_compile("helper_two_calls")[0].stages) == 2 and len(_compile("helper_calls_helper")[0].stages) == 2


def test_loop_helper_modifies_caller_list(tmp_path):
    """The loop inside the helper carries the caller's list; every alias sees the result (as in Python)."""
    g, fn = _compile("helper_procedure")
    assert g.run(1, 2, 3, 4, 3)[0] == tuple(call_python(fn, g, (1, 2, 3, 4, 3)))
    assert g.run(1, 2, 3, 4, 3)[0] == (3, 6, 9, 4)


def test_gap_program_from_the_dataflow_benchmarks(tmp_path):
    """The minimal program of the former test_bench_gaps xfail: `for ... break` in a helper, constant bound."""
    g, _ = compile_file(_src(tmp_path, "def total(x, n):\n    acc = 0\n    for i in range(n):\n        acc += x[i]\n"
                                       "        if i == n - 1:\n            break\n    return acc\n\n"
                                       "def f(x: Array[UInt[8], 4]) -> UInt[10]:\n    return total(x, 4)\n"))
    assert g.stages and g.run(1, 2, 3, 4)[0] == 10


_ROWS = '''def sums(x, n_in, n_out, lo, hi):
    out = [0] * n_out
    acc = 5
    i = 0
    j = 0
    for t in range(n_in * n_out):
        acc += x[max(min(i, n_in - 1), 0)] * (t % 7 - 3)
        last = i >= n_in - 1
        if last:
            out[max(min(j, n_out - 1), 0)] = min(max(acc, lo), hi)
        i = 0 if last else max(min(i + 1, n_in - 1), 0)
        j = max(min(j + (1 if last else 0), n_out - 1), 0)
        if last:
            acc = 5 - j
        if t == n_in * n_out - 1:
            break
    return out

def f(x: Array[SInt[8], 40]) -> Array[SInt[13], 30]:
    return sums(x, 40, 30, -3000, 3000)
'''


def test_restarting_accumulator_over_a_long_counted_loop(tmp_path):
    """1200 iterations (beyond the exact-range limit): `acc += ...` restarting at a bias every row is bounded by its
    restart values plus the trip count's increments, and a register that is a clamp of it (the result list written once
    per row) by its own range, although it depends on the accumulator. Bit-exact with Python."""
    g, compiler = compile_file(_src(tmp_path, _ROWS))
    assert g.stages and g.warnings == []
    inputs, _ = generate_inputs(g, 12, seed=2)
    for args, exp in zip(inputs, golden_outputs(compiler.module.f, g, inputs)):
        assert g.run(*args)[0] == tuple(exp)
