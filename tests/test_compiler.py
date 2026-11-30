# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
import itertools
import random
import re

import pytest

from siliconize import SInt, UInt
from siliconize.frontend import CompileError, compile_file
from siliconize.testbench import emit_testbench, generate_inputs, golden_outputs, vector_file
from siliconize.tools import find_yosys, simulate, synthesize
from siliconize.types import type_for_range
from siliconize.verilog import emit_verilog
from .helpers import EXAMPLES, HERE, ise_unavailable, mojo_layout, needs_sim, check_rtl, write_design

PROGRAMS = HERE / "programs.py"
SEQ_PROGRAMS = HERE / "seq_programs.py"
NAMES = [f.__name__ for f in __import__("tests.programs", fromlist=["ALL"]).ALL]


def test_types():
    assert UInt[8].max == 255 and SInt[8].min == -128
    assert SInt[4].wrap(9) == -7 and UInt[4].wrap(-1) == 15
    assert type_for_range(0, 0) == UInt[1]
    assert type_for_range(-1, 0) == SInt[1]
    assert type_for_range(-128, 127) == SInt[8]
    assert type_for_range(-129, 0) == SInt[9]
    assert type_for_range(0, 256) == UInt[9]


def _vectors(graph, n=3000):
    inputs, _ = generate_inputs(graph, n, seed=7)
    return inputs


@pytest.mark.parametrize("name", NAMES)
def test_ir_matches_python(name):
    """The compiled dataflow graph is bit-exact with the original Python function."""
    graph, compiler = compile_file(PROGRAMS, name)
    fn = getattr(compiler.module, name)
    expected = golden_outputs(fn, graph, _vectors(graph))
    for args, exp in zip(_vectors(graph), expected):
        got = graph.interpret(*args)
        got = got if isinstance(got, tuple) else (got,)
        assert got == exp, f"{name}{args}: got {got}, expected {exp}"


@pytest.mark.parametrize("name", NAMES)
def test_emits_verilog(name):
    graph, _ = compile_file(PROGRAMS, name)
    v = emit_verilog(graph)
    assert f"module {name}_comb" in v and f"module {name} (" in v


def test_widths_are_exact():
    graph, _ = compile_file(PROGRAMS, "add")
    assert graph.outputs[0][1].type == UInt[9] and not graph.warnings
    graph, _ = compile_file(PROGRAMS, "sub_signed")
    assert graph.outputs[0][1].type == SInt[9]
    graph, _ = compile_file(EXAMPLES / "neuron.py")
    assert all(node.lo >= 0 for _, node, _ in graph.outputs), "ReLU outputs must be proven non-negative"


def test_overflow_warning():
    graph, _ = compile_file(PROGRAMS, "wraps")
    assert graph.warnings and "wrap" in graph.warnings[0]


def test_constant_folding_and_cse():
    for name in NAMES:
        graph, _ = compile_file(PROGRAMS, name)
        for n in graph.live_nodes():
            assert not (n.args and all(a.is_const for a in n.args)), f"{name}: unfolded {n}"
    graph, _ = compile_file(PROGRAMS, "loops")
    # TABLE[3] == 0 multiplies away entirely, the other products by constants are shifts and adds;
    # `a >> 0` is `a`
    assert not any(n.op == "mul" for n in graph.live_nodes())


def test_annotation_does_not_truncate(tmp_path):
    graph, _ = _compile_source(tmp_path, "def f(a: UInt[8]) -> UInt[9]:\n    x: UInt[4] = a + 1\n    return x\n")
    assert graph.interpret(200) == 201 and "annotations do not truncate" in graph.warnings[0]


def _compile_source(tmp_path, src):
    p = tmp_path / "prog.py"
    p.write_text("from siliconize import UInt, SInt\n" + src)
    return compile_file(p)


_G = "def _g(xs):\n    xs[0] = 5\n"


@pytest.mark.parametrize("src, message", [
    ("def f(a: UInt[4]) -> UInt[4]:\n    if a:\n        while a:\n            a -= 1\n    return a\n", "top level"),
    ("def f(a: UInt[4]) -> UInt[4]:\n    if a:\n        return 1\n", "returns"),
    ("def f(a) -> UInt[4]:\n    return a\n", "type annotation"),
    ("def f(a: UInt[4]) -> UInt[4]:\n    if a:\n        x = 1\n    return x\n", "every path"),
    ("def f(a: UInt[4]) -> UInt[4]:\n    return f(a)\n", "recursion"),
    ("def f(a: UInt[4]) -> UInt[4]:\n    xs = [i for i in range(4) if i < a]\n    return xs[0]\n", "known at compile time"),
    ("def f(a: UInt[4]) -> UInt[4]:\n    return {i: a for i in range(2)}[0]\n", "not supported"),
    # division by zero, negative shifts, unbounded widths, float results
    ("def f(a: UInt[4], b: UInt[4]) -> UInt[4]:\n    return a // b\n", "divisor may be zero"),
    ("def f(a: SInt[4], b: SInt[4]) -> SInt[4]:\n    return a % b if b >= 0 else 0\n", "divisor may be zero"),
    ("def f(a: SInt[4], b: SInt[4]) -> SInt[4]:\n    return a // b if b > 0 or a else 0\n", "divisor may be zero"),
    ("def f(a: UInt[4]) -> UInt[4]:\n    return a % 0\n", "divisor is zero"),
    ("def f(a: UInt[4], b: UInt[4]) -> UInt[4]:\n    return a // (b - 3)\n", "divisor may be zero"),
    ("def f(a: UInt[4], b: SInt[4]) -> UInt[4]:\n    return a << b\n", "shift amount may be negative"),
    ("def f(a: UInt[4], b: SInt[4]) -> UInt[4]:\n    return a >> b if b != 0 else a\n", "shift amount may be negative"),
    ("def f(a: UInt[4], b: UInt[12]) -> UInt[4]:\n    return a << b\n", "limit of 1024"),
    ("def f(a: UInt[4]) -> UInt[4]:\n    return a ** -1\n", "float"),
    ("def f(a: UInt[4], b: UInt[2]) -> UInt[4]:\n    return a ** b\n", "constant exponent"),
    ("def f(a: UInt[4], b: SInt[2]) -> UInt[4]:\n    return 2 ** b\n", "exponent may be negative"),
    ("def f(a: UInt[8]) -> UInt[64]:\n    return a ** 200\n", "limit of 1024"),
    # IndexError, immutable objects, aliasing
    ("T = [1, 2, 3, 4, 5]\ndef f(i: UInt[3]) -> UInt[4]:\n    return T[i]\n", "out of range"),
    ("T = [1, 2, 3, 4, 5]\ndef f(i: SInt[4]) -> UInt[4]:\n    return T[i] if i < 5 else 0\n", "out of range"),
    ("def f(i: UInt[2]) -> UInt[4]:\n    xs = [1, 2]\n    xs[i] = 3\n    return xs[0]\n", "out of range"),
    ("def f(a: UInt[2]) -> UInt[4]:\n    xs = [1, 2]\n    return xs[2]\n", "out of range"),
    ("def f(a: UInt[2]) -> UInt[4]:\n    t = (1, 2)\n    t[0] = a\n    return t[0]\n", "cannot be modified"),
    ("T = [1, 2]\ndef f(a: UInt[2]) -> UInt[4]:\n    T[0] = a\n    return T[0]\n", "module-level"),
    ("T = [[1, 2]]\ndef f(a: UInt[2]) -> UInt[4]:\n    r = T[0]\n    r[0] = a\n    return r[0]\n", "module-level"),
    ("def f(a: UInt[2]) -> UInt[4]:\n    xs = [a, 1]\n    ys = xs\n    ys[0] = 2\n    return xs[0]\n", "another name"),
    ("def f(a: UInt[2]) -> UInt[4]:\n    xs = [a, 1]\n    ys = xs\n    ys.append(2)\n    return len(xs)\n", "another name"),
    ("def f(a: UInt[2]) -> UInt[4]:\n    xs = [a, 1]\n    ys = xs\n    ys += [2]\n    return len(xs)\n", "another name"),
    ("def f(a: UInt[2]) -> UInt[4]:\n    r = [a]\n    m = [r, r]\n    m[0][0] = 1\n    return m[1][0]\n", "another name"),
    ("def f(a: UInt[2]) -> UInt[4]:\n    m = [[a]] * 2\n    m[0][0] = 1\n    return m[1][0]\n", "another name"),
    ("def f(a: UInt[1]) -> UInt[4]:\n    xs = [1]\n    ys = [2]\n    zs = xs if a else ys\n    zs[0] = 3\n    return xs[0]\n",
     "another name"),
    # a helper that modifies a list argument (write-back to the caller): what cannot be represented is refused
    (_G + "def f(a: UInt[2]) -> UInt[4]:\n    xs = [a]\n    return _g(xs) + xs[0]\n", "whole statement"),
    (_G + "def _h(xs, n):\n    return n\ndef f(a: UInt[2]) -> UInt[4]:\n    xs = [a]\n    return _h(xs, _g(xs))\n",
     "whole statement"),
    (_G + "def f(a: UInt[2]) -> UInt[4]:\n    xs = [a, 1]\n    ys = [_g(xs), 0]\n    return ys[0]\n", "whole statement"),
    ("def _g(xs, ys):\n    xs[0] = ys[0]\n    ys[0] = 5\n"
     "def f(a: UInt[2]) -> UInt[4]:\n    xs = [a, 1]\n    _g(xs, xs)\n    return xs[0]\n", "another name"),
    (_G + "def f(a: UInt[2]) -> UInt[4]:\n    xs = [a, 1]\n    for v in xs:\n        _g(xs)\n    return xs[0]\n",
     "iterates"),
    (_G + "def f(a: UInt[2]) -> UInt[4]:\n    m = [[a, 1], [2, 3]]\n    for r in m:\n        _g(r)\n    return m[0][0]\n",
     "another name"),
    (_G + "def f(a: UInt[2], c: UInt[1]) -> UInt[4]:\n    xs = [a]\n    ys = [1]\n    zs = xs if c else ys\n"
     "    _g(zs)\n    return xs[0]\n", "several lists"),
    ("T = [1, 2]\n" + _G + "def f(a: UInt[2]) -> UInt[4]:\n    _g(T)\n    return a\n", "module-level"),
    (_G + "def f(a: UInt[2]) -> UInt[4]:\n    t = (a, 1)\n    _g(t)\n    return a\n", "cannot be modified"),
    ("def _p(xs):\n    return xs[0]\ndef f(a: UInt[2]) -> UInt[4]:\n    xs = [a]\n    x = _g2(xs)\n    return x\n"
     "def _g2(xs):\n    xs[0] = 1\n", "returns no value"),
    ("def _p(xs):\n    xs[0] = 1\ndef f(a: UInt[2]) -> UInt[4]:\n    xs = [a]\n    return _p(xs)\n", "returns no value"),
    ("def f(a: UInt[2]) -> UInt[4]:\n    a.sort()\n    return a\n", "statements are not supported"),
    ("def f(a: UInt[2]) -> UInt[4]:\n    xs = [a, 1]\n    for v in xs:\n        xs[1] = v\n    return xs[1]\n", "iterates"),
    ("def f(a: UInt[2]) -> UInt[4]:\n    xs = [a, 1]\n    return sum(xs[a:])\n", "slice bounds"),
    ("def f(a: UInt[2]) -> UInt[4]:\n    return list(zip([a], [a]))[0][0] + zip([a], [a])[0][0]\n", "zip"),
    ("def f(a: UInt[2]) -> UInt[4]:\n    return len([a] + (a,))\n", "concatenate"),
    ("def f(i: UInt[1], a: UInt[2]) -> UInt[4]:\n    m = [[a], [a, a]]\n    return m[i][0]\n", "different shapes"),
])
def test_errors(tmp_path, src, message):
    with pytest.raises(CompileError, match=message):
        _compile_source(tmp_path, src)


def test_error_points_at_source(tmp_path):
    with pytest.raises(CompileError) as exc:
        _compile_source(tmp_path, "def f(a: UInt[4]) -> UInt[4]:\n    return a / 2\n")
    assert "prog.py:3:" in str(exc.value) and "a / 2" in str(exc.value)




def test_guarded_ranges_are_exact(tmp_path):
    """Path conditions narrow the operand ranges of the guarded operation, so widths stay exact."""
    g, _ = _compile_source(tmp_path, "def f(a: UInt[8], b: SInt[4]) -> UInt[8]:\n    return a // b if b > 0 else 0\n")
    assert g.outputs[0][1].type == UInt[8] and not g.warnings
    g, _ = _compile_source(tmp_path, "def f(a: UInt[8], s: UInt[8]) -> UInt[11]:\n    return a << s if s < 4 else a\n")
    assert g.outputs[0][1].type == UInt[11]
    g, _ = _compile_source(tmp_path, "T = [5, 6, 7]\ndef f(i: SInt[8]) -> UInt[3]:\n    return T[i] if 0 <= i < 3 else 5\n")
    assert g.outputs[0][1].type == UInt[3] and g.interpret(-1) == 5 and g.interpret(2) == 7


def test_aliasing_that_python_allows(tmp_path):
    """Copies and rebinding are not aliases: these must compile (and match Python)."""
    src = ("def f(a: UInt[2]) -> UInt[4]:\n    xs = [a, 1]\n    ys = list(xs)\n    ys[0] = 3\n"
           "    xs = xs + [2]\n    xs[2] = a\n    zs = xs[:]\n    zs[0] = 0\n    return xs[0] + ys[0] + zs[2]\n")
    g, c = _compile_source(tmp_path, src)
    assert all(g.interpret(a) == c.module.f(a) for a in range(4))


def test_division_hardware_shape():
    """Constant divisors use a multiply by the reciprocal, never Verilog's `/` or `%` operators."""
    for name in ("div_const", "div_var", "div_wide"):
        graph, _ = compile_file(PROGRAMS, name)
        v = emit_verilog(graph)
        assert " / " not in v and " % " not in v
    v = emit_verilog(compile_file(PROGRAMS, "div_const")[0])
    assert "*" in v and "_t0" not in v  # no array-divider stages for constant divisors


SIM_M2 = ["div_const", "div_const_unsigned", "div_var", "div_var_unsigned", "div_signs", "div_by_expr",
          "div_and_guard", "div_wide", "div_min", "shift_var", "shift_guard", "powers", "sums", "index_read",
          "rom_big", "table_2d", "index_write", "nested_write", "histogram", "sort4"]


@needs_sim
@pytest.mark.parametrize("name", ["add", "mixed", "early_return", "builtins", "multi_out", "big"] + SIM_M2)
def test_simulation_and_lint(tmp_path, name):
    graph, compiler = compile_file(PROGRAMS, name)
    inputs, _ = generate_inputs(graph, 500, seed=3)
    write_design(tmp_path, graph, getattr(compiler.module, name), inputs)
    check_rtl(tmp_path, name)


@pytest.mark.skipif(find_yosys() is None, reason="yosys not installed")
@pytest.mark.parametrize("name", ["div_var", "div_const", "rom_big", "nested_write"])
def test_m2_synthesizes_without_latches(tmp_path, name):
    graph, _ = compile_file(PROGRAMS, name)
    (tmp_path / "d.v").write_text(emit_verilog(graph))
    result = synthesize(tmp_path, "d.v", name, "spartan6")
    assert result.ok, result.summary
    stats = result.output[result.output.rfind("Printing statistics"):]
    assert not re.search(r"\$dlatch|\$_DLATCH|LDCE|LDPE", stats), stats
    assert not re.search(r"^Latch inferred", result.output, re.M)


@needs_sim
def test_simulation_catches_bugs(tmp_path):
    """Sanity check of the checker itself: corrupt expected values must FAIL."""
    graph, compiler = compile_file(PROGRAMS, "add")
    inputs = list(itertools.islice(itertools.product(range(256), range(256)), 300))
    outputs = golden_outputs(compiler.module.add, graph, inputs)
    outputs[random.Random(0).randrange(len(outputs))] = (999 % 512,)
    outputs[123] = ((outputs[123][0] + 1) % 512,)
    (tmp_path / "d.v").write_text(emit_verilog(graph))
    (tmp_path / "v.hex").write_text(vector_file(graph, inputs, outputs))
    (tmp_path / "tb.v").write_text(emit_testbench(graph, len(inputs), "v.hex"))
    result = simulate(tmp_path, "d.v", "tb.v", "add", "verilator")
    assert not result.ok and "MISMATCH" in result.output


BOARD_CASES = [
    (EXAMPLES / "add.py", None),          # 2 bytes in, 2 bytes out
    (EXAMPLES / "neuron.py", None),       # 4 bytes in, 3 bytes out, 2 outputs
    (PROGRAMS, "ternary_seq"),            # 1 byte in, 1 byte out
]


@needs_sim
@pytest.mark.parametrize("leds", [False, True], ids=["leds_off", "leds_on"])
@pytest.mark.parametrize("source, top", BOARD_CASES, ids=["add", "neuron", "one_byte"])
def test_mojo_v3_board_simulation(tmp_path, source, top, leds):
    from siliconize.boards import mojo_v3

    graph, compiler = compile_file(source, top)
    inputs, _ = generate_inputs(graph, 300, seed=2)
    outputs = golden_outputs(getattr(compiler.module, graph.name), graph, inputs)
    (tmp_path / "d.v").write_text(emit_verilog(graph))
    files = mojo_v3.write_files(tmp_path, graph, "d.v", inputs, outputs, leds=leds)
    result = simulate(tmp_path, f"d.v {files['wrapper']}", files["tb"], "mojo_top", "verilator")
    assert result.ok, result.output[-2000:]


def test_host_packing_roundtrip(tmp_path):
    from siliconize.host import pack, read_golden, unpack

    graph, compiler = compile_file(EXAMPLES / "neuron.py")
    lay = mojo_layout(graph)
    assert (lay["in_bytes"], lay["out_bytes"]) == (4, 3)
    assert unpack(pack((-5, 7, -128, 127), lay["inputs"], 4), lay["inputs"]) == (-5, 7, -128, 127)
    inputs, _ = generate_inputs(graph, 20, seed=1)
    outputs = golden_outputs(compiler.module.layer, graph, inputs)
    (tmp_path / "v.hex").write_text(vector_file(graph, inputs, outputs))
    lay["golden_vectors"] = "v.hex"
    assert read_golden(tmp_path / "v.hex", lay) == list(zip(inputs, outputs))


@pytest.mark.skipif(ise_unavailable() is not None, reason=str(ise_unavailable()))
@pytest.mark.parametrize("source, top", [(EXAMPLES / "neuron.py", None), (EXAMPLES / "fixed_neuron.py", None),
                                         (PROGRAMS, "mixed"), (PROGRAMS, "early_return"),
                                         (PROGRAMS, "div_const"), (PROGRAMS, "div_var"), (PROGRAMS, "div_wide"),
                                         (PROGRAMS, "shift_var"), (PROGRAMS, "rom_big"), (PROGRAMS, "table_2d"),
                                         (PROGRAMS, "index_write"), (PROGRAMS, "sort4"),
                                         (EXAMPLES / "gcd.py", None), (EXAMPLES / "neuron_array.py", None),
                                         # helpers that modify list arguments; hardware loops in helpers
                                         (PROGRAMS, "mut_network"), (PROGRAMS, "mut_element_list"),
                                         (PROGRAMS, "mut_early_return"), (SEQ_PROGRAMS, "loop_helper_swap"),
                                         (SEQ_PROGRAMS, "helper_for"), (SEQ_PROGRAMS, "helper_calls_helper")],
                         ids=["neuron", "fixed_neuron", "mixed", "early_return", "div_const", "div_var", "div_wide",
                              "shift_var", "rom_big", "table_2d", "index_write", "sort4", "gcd", "neuron_array",
                              "mut_network", "mut_element_list", "mut_early_return", "loop_helper_swap",
                              "helper_for", "helper_calls_helper"])
def test_ise_netlist_matches_python(source, top, ise_dir):
    """The circuit XST actually builds must match Python (catches vendor-tool miscompiles)."""
    from siliconize.vendors import ise

    graph, compiler = compile_file(source, top)
    tmp_path = ise_dir
    inputs, _ = generate_inputs(graph, 300, seed=4)
    outputs = golden_outputs(getattr(compiler.module, graph.name), graph, inputs)
    (tmp_path / f"{graph.name}.v").write_text(emit_verilog(graph))
    (tmp_path / f"{graph.name}_vectors.hex").write_text(vector_file(graph, inputs, outputs))
    (tmp_path / f"tb_{graph.name}.v").write_text(emit_testbench(graph, len(inputs), f"{graph.name}_vectors.hex"))
    result = ise.netlist_check(tmp_path, f"{graph.name}.v", graph.name, f"tb_{graph.name}.v")
    assert result.ok, result.summary


def test_verilog_is_deterministic():
    """Same Python must give byte-identical Verilog in every process (no hash-order dependence)."""
    import subprocess
    import sys

    code = ("import sys; from siliconize.frontend import compile_file; from siliconize.verilog import emit_verilog; "
            f"g, _ = compile_file({str(PROGRAMS)!r}, 'branches'); sys.stdout.write(emit_verilog(g))")
    outs = {subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True,
                           env={**__import__("os").environ, "PYTHONHASHSEED": str(seed)}).stdout for seed in (1, 2, 3)}
    assert len(outs) == 1


def test_reserved_word_names_never_reach_verilog_bare(tmp_path):
    """A Python name equal to any IEEE 1800-2017 reserved word (`new`, `type`, `ref`, `final` ...) is
    legal Python but must not appear as a bare identifier in the Verilog: some vendor front ends read
    SystemVerilog, where it is a syntax error (found by the AES benchmark with a variable `new`)."""
    import keyword
    import re

    from siliconize.verilog import VERILOG_KEYWORDS

    def tokens(verilog):
        code = re.sub(r"/\*.*?\*/", "", verilog, flags=re.S)       # block comments
        code = re.sub(r"//[^\n]*", "", code)                         # line comments
        return set(re.findall(r"[A-Za-z_][A-Za-z0-9_$]*", code))

    baseline = tokens(emit_verilog(compile_file(PROGRAMS, "mixed")[0]))   # words the emitter itself uses
    names = sorted(w for w in VERILOG_KEYWORDS if w.isidentifier() and not keyword.iskeyword(w)
                   and w not in baseline and w.isascii())
    assert len(names) > 150
    params = ", ".join(f"{n}: UInt[2]" for n in names)
    body = " + ".join(names[:40])
    p = tmp_path / "prog.py"
    p.write_text("from siliconize import UInt\n\n"
                 f"def f({params}) -> UInt[10]:\n    total = {body}\n    return total\n")
    graph, _ = compile_file(p)
    found = tokens(emit_verilog(graph))
    bare = sorted(n for n in names if n in found)
    assert not bare, f"reserved words emitted as identifiers: {bare[:10]}"
    assert all(n + "_" in found for n in names), "renamed ports are missing"


def test_in_place_helper_call_statement(tmp_path):
    """The minimal program of the former test_bench_gaps xfail: `swap(xs, 0, 1)` changes the caller's list."""
    src = ("def swap(xs, i, j):\n    a, b = xs[i], xs[j]\n    xs[i] = b\n    xs[j] = a\n\n"
           "def f(a: UInt[8], b: UInt[8]) -> tuple[UInt[8], UInt[8]]:\n    xs = [a, b]\n    swap(xs, 0, 1)\n"
           "    return xs[0], xs[1]\n")
    g, c = _compile_source(tmp_path, src)
    assert g.interpret(3, 9) == (9, 3) == c.module.f(3, 9)
