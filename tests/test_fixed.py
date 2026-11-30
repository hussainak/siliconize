# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""Fixed point: Python runtime semantics, IR == Python, Verilator simulation, board packing."""

import json
import math
import random
from fractions import Fraction

import pytest

from siliconize import FixedPoint, SFixed, SInt, UFixed, UInt, saturate, wrap
from siliconize.fixed import MAX_FLOAT_FRAC, ROUNDING_MODES, port_formats, round_shift
from siliconize.frontend import CompileError, compile_file
from siliconize.testbench import generate_inputs, golden_outputs, vector_file
from siliconize.tools import simulate
from siliconize.verilog import emit_verilog
from .helpers import HERE, mojo_layout, needs_sim, check_rtl, write_design

PROGRAMS = HERE / "fixed_programs.py"
EXAMPLE = HERE.parent / "examples" / "fixed_neuron.py"
NAMES = [f.__name__ for f in __import__("tests.fixed_programs", fromlist=["ALL"]).ALL]
T = SFixed[4, 4]


# -- Python runtime ---------------------------------------------------------

def test_formats():
    t = SFixed[3, 5]
    assert (t.width, t.raw_type, str(t.min), str(t.max), str(t.eps)) == (8, SInt[8], "-4", "3.96875", "0.03125")
    u = UFixed[4, 4]
    assert (u.raw_type, str(u.min), str(u.max)) == (UInt[8], "0", "15.9375")
    assert UFixed[0, 4].max == Fraction(15, 16) and SFixed[1, 3].min == -1
    assert SFixed[3, 5] == SFixed[3, 5] != UFixed[3, 5] and hash(SFixed[3, 5]) == hash(SFixed[3, 5])
    assert repr(UFixed[2, 6]) == "UFixed[2, 6]"
    for bad in [(0, 0), (2, -1), (1.5, 2)]:
        with pytest.raises(ValueError):
            SFixed[bad]
    with pytest.raises(TypeError):
        SFixed[8]


def test_construction_and_raw():
    t = SFixed[3, 5]
    assert t(1.25).raw == 40 and t(1.25).frac == 5 and t(-1).raw == -32 and t(True).raw == 32
    assert t.from_raw(40) == 1.25 and t.from_raw(255).raw == -1  # from_raw wraps like SInt[8](...)
    assert t(t.from_raw(-77)).raw == -77
    assert UFixed[4, 4].from_raw(-1).raw == 255
    assert t.fits(1.25) and not t.fits(1.3) and not t.fits(4) and t.fits(t.min)
    assert str(t(0.1)) == "0.09375" and repr(t(0.1)) == "FixedPoint(0.09375, frac=5)"
    with pytest.raises(TypeError):
        t.from_raw(1.0)
    with pytest.raises(TypeError):
        t("1")


def _ref_round(x: Fraction, mode: str) -> int:
    if mode == "floor":
        return math.floor(x)
    if mode == "trunc":
        return math.trunc(x)
    if mode == "half_up":
        return math.floor(x + Fraction(1, 2))
    return round(x)  # Fraction rounds half to even


@pytest.mark.parametrize("mode", ROUNDING_MODES)
def test_rounding_matches_reference(mode):
    for raw in range(-300, 301):
        for k in range(0, 6):
            assert round_shift(raw, k, mode) == _ref_round(Fraction(raw, 1 << k), mode), (raw, k)


def test_default_rounding_is_nearest_even():
    t = SFixed[4, 0]
    assert [t(v).raw for v in (0.5, 1.5, 2.5, -0.5, -1.5, -2.5, 2.4999, 2.5001)] == [0, 2, 2, 0, -2, -2, 2, 3]
    assert [t(v, "half_up").raw for v in (0.5, 1.5, -0.5, -1.5)] == [1, 2, 0, -1]
    assert [t(v, "floor").raw for v in (0.9, -0.1)] == [0, -1]
    assert [t(v, "trunc").raw for v in (0.9, -0.9)] == [0, 0]
    # identical to Python's round() on the scaled value, for floats too
    rng = random.Random(1)
    for _ in range(2000):
        v = rng.uniform(-4, 4)
        assert SFixed[4, 6](v).raw == round(v * 64)
    with pytest.raises(ValueError):
        t(1, "banker")


def test_saturation_and_wrap_edges():
    t = SFixed[3, 2]  # [-4, 3.75]
    assert saturate(3.75, t) == 3.75 and saturate(3.875, t) == 3.75 and saturate(3.8, t) == 3.75
    assert saturate(100, t) == 3.75 and saturate(-4.1, t) == -4 and saturate(-4.125, t) == -4
    assert wrap(4, t) == -4 and t(4) == -4 and t(3.875) == -4  # rounds up to 4, then wraps
    assert t(-4.125) == -4 and t(-4.2) == 3.75 and t(-4.25) == 3.75  # -16.5 -> -16 (even); -16.8 -> -17 wraps
    u = UFixed[2, 2]
    assert saturate(-0.1, u) == 0 and saturate(-3, u) == 0 and u(-0.25) == 3.75
    assert saturate(3.9, u, rounding="floor") == 3.75
    with pytest.raises(ValueError):
        t(1, overflow="clip")


def test_arithmetic_is_exact():
    a, b = SFixed[3, 5](1.25), UFixed[2, 3](0.375)
    s, p = a + b, a * b
    assert (s.raw, s.frac, s) == (52, 5, 1.625)
    assert (p.raw, p.frac, p) == (120, 8, 0.46875)
    assert (a - b).frac == 5 and (b - a) == -0.875 and -a == -1.25 and abs(-a) == a
    assert (3 - a) == 1.75 and (a * 2).frac == 5 and (2 * a) == 2.5 and (a + True) == 2.25
    assert (a + 0.5) == 1.75 and (0.5 - a).frac == 5 and (a * 0.375).frac == 8
    assert (a >> 3) == Fraction(5, 32) and (a >> 3).frac == 8
    assert (a << 2) == 5 and (a << 2).frac == 3 and (a << 7).frac == 0 and (a << 7) == 160
    rng = random.Random(2)
    for _ in range(500):
        x = SFixed[6, 7].from_raw(rng.randrange(1 << 13))
        y = UFixed[3, 4].from_raw(rng.randrange(1 << 7))
        fx, fy = Fraction(x.raw, 1 << 7), Fraction(y.raw, 1 << 4)
        assert x * y == fx * fy and x + y == fx + fy and x - y == fx - fy
        assert (x < y) == (fx < fy) and (x >= y) == (fx >= fy) and (x == y) == (fx == fy)
        assert max(x, y) == max(fx, fy) and int(x) == int(fx)


def test_floats_are_used_exactly_or_rejected():
    a = SFixed[3, 5](1.25)
    with pytest.raises(ValueError, match="quantize it explicitly"):
        a * 0.1
    assert a * 2.0 ** -MAX_FLOAT_FRAC == Fraction(5, 4 << MAX_FLOAT_FRAC)
    # comparisons are exact against any float, never raise
    assert a > 0.1 and a != 0.1 and a == 1.25 and 1.25 == a and not (a < 1.25)
    assert hash(a) == hash(1.25) and hash(SFixed[4, 2](3)) == hash(3) and {a: 1}[1.25] == 1
    assert a < float("inf") and not a == float("nan")
    with pytest.raises(TypeError):
        a / 2
    with pytest.raises(TypeError):
        a & 1


def test_conversions_to_python_numbers():
    x = SFixed[4, 4](-2.75)
    assert int(x) == -2 and float(x) == -2.75 and bool(x) and not SFixed[4, 4](0)
    assert UInt[3](x) == UInt[3](-2) and str(x) == "-2.75" and str(SFixed[4, 4](3)) == "3"
    assert FixedPoint(5, 0) == 5 and x.as_fraction() == Fraction(-11, 4)


# -- compiler: IR == Python ---------------------------------------------------

@pytest.mark.parametrize("name", NAMES)
def test_ir_matches_python(name):
    graph, compiler = compile_file(PROGRAMS, name)
    inputs, _ = generate_inputs(graph, 3000, seed=7)
    expected = golden_outputs(getattr(compiler.module, name), graph, inputs)
    for args, exp in zip(inputs, expected):
        got = graph.interpret(*args)
        got = got if isinstance(got, tuple) else (got,)
        assert got == exp, f"{name}{args}: got {got}, expected {exp}"


def test_example_matches_python():
    graph, compiler = compile_file(EXAMPLE)
    assert not graph.warnings
    inputs, _ = generate_inputs(graph, 5000, seed=4)
    expected = golden_outputs(compiler.module.layer, graph, inputs)
    assert all(graph.interpret(*a) == e for a, e in zip(inputs, expected))
    assert len(set(expected)) > 100  # the outputs actually vary


def test_ports_and_widths():
    graph, _ = compile_file(PROGRAMS, "fx_mul")
    ins, outs = port_formats(graph)
    assert ins == [SFixed[3, 5], SFixed[4, 2]] and outs == [SFixed[7, 7]]
    assert [n.attrs["type"] for n in graph.inputs] == [SInt[8], SInt[6]]
    node = graph.outputs[0][1]
    assert node.op == "mul" and node.type == SInt[14] and not graph.warnings  # 7 frac bits: no shift
    graph, _ = compile_file(EXAMPLE)
    assert all(node.lo >= 0 for _, node, _ in graph.outputs)
    assert graph.outputs[0][2] == UInt[8]


def test_integer_graphs_have_no_formats():
    graph, _ = compile_file(HERE / "programs.py", "add")
    assert port_formats(graph) == ([None, None], [None])


def test_return_conversion_warnings():
    graph, _ = compile_file(PROGRAMS, "fx_implicit_round")
    assert any("rounded" in w for w in graph.warnings) and any("wrap" in w for w in graph.warnings)


def _compile_source(tmp_path, src):
    p = tmp_path / "prog.py"
    p.write_text("from siliconize import SFixed, UFixed, SInt, UInt, saturate, wrap\nT = SFixed[4, 4]\n" + src)
    return compile_file(p)


def test_local_annotation_does_not_convert(tmp_path):
    graph, _ = _compile_source(tmp_path, "def f(a: T) -> SFixed[8, 8]:\n    x: SFixed[4, 2] = a * a\n    return x\n")
    assert "annotations do not round" in graph.warnings[0]
    assert graph.interpret(T(1.0625).raw) == SFixed[8, 8](T(1.0625) * T(1.0625)).raw


@pytest.mark.parametrize("src, message", [
    ("def f(a: UInt[4]) -> T:\n    return a * 0.5\n", "floating-point arithmetic"),
    ("def f(a: T) -> T:\n    return a * 0.1\n", "quantize it explicitly"),
    ("def f(a: T) -> T:\n    return a / 2\n", "division"),
    ("def f(a: T) -> T:\n    return a & 1\n", "not defined for fixed-point"),
    ("def f(a: T) -> T:\n    return ~a\n", "not defined for fixed-point"),
    ("def f(a: T, n: UInt[2]) -> T:\n    return a >> n\n", "non-negative constant"),
    ("def f(a: T) -> UInt[8]:\n    return (a if a > 0 else 0).raw\n", "not well defined"),
    ("def f(a: T) -> T:\n    return T(a, rounding='banker')\n", "unknown rounding"),
    ("def f(a: T) -> T:\n    return saturate(a, 3)\n", "second argument"),
    ("def f(a: T) -> UInt[8]:\n    return [1, 2][a]\n", "fixed-point value cannot be used here"),
    ("def f(a: UInt[4]) -> UInt[4]:\n    return a + 1.5\n", "floating-point arithmetic"),
])
def test_errors(tmp_path, src, message):
    with pytest.raises(CompileError, match=message):
        _compile_source(tmp_path, src)


def test_float_constant_arithmetic_is_folded_exactly(tmp_path):
    graph, compiler = _compile_source(tmp_path, "def f(a: T) -> SFixed[8, 6]:\n    return a * -0.75 + (-0.5 < a) + T(2.3)\n")
    for raw in range(-128, 128):
        assert graph.interpret(raw) == SFixed[8, 6](compiler.module.f(T.from_raw(raw))).raw


# -- Verilator --------------------------------------------------------------



@needs_sim
@pytest.mark.parametrize("source, name", [
    (PROGRAMS, "fx_mul"), (PROGRAMS, "fx_round_modes"), (PROGRAMS, "fx_saturate"),
    (PROGRAMS, "fx_compare"), (PROGRAMS, "fx_tables"), (EXAMPLE, "layer"),
])
def test_simulation_and_lint(tmp_path, source, name):
    graph, compiler = compile_file(source, name)
    inputs, _ = generate_inputs(graph, 1000, seed=3)
    write_design(tmp_path, graph, getattr(compiler.module, name), inputs)
    check_rtl(tmp_path, name)


@needs_sim
def test_mojo_v3_board_simulation(tmp_path):
    from siliconize.boards import mojo_v3

    graph, compiler = compile_file(EXAMPLE)
    inputs, _ = generate_inputs(graph, 300, seed=2)
    outputs = golden_outputs(compiler.module.layer, graph, inputs)
    (tmp_path / "d.v").write_text(emit_verilog(graph))
    files = mojo_v3.write_files(tmp_path, graph, "d.v", inputs, outputs)
    result = simulate(tmp_path, f"d.v {files['wrapper']}", files["tb"], "mojo_top", "verilator")
    assert result.ok, result.output[-2000:]
    lay = json.loads((tmp_path / files["layout"]).read_text())
    assert [f["frac"] for f in lay["inputs"] + lay["outputs"]] == [4] * 6


def test_host_fixed_fields(tmp_path):
    from siliconize.host import pack, parse_arg, read_golden, show, unpack

    graph, compiler = compile_file(EXAMPLE)
    lay = mojo_layout(graph)
    assert (lay["in_bytes"], lay["out_bytes"]) == (4, 2)
    f_in, f_out = lay["inputs"][0], lay["outputs"][0]
    assert parse_arg("1.25", f_in) == 20 and parse_arg("-3", f_in) == -48 and parse_arg("0.03125", f_in) == 0
    assert show(53, f_out) == "3.3125" and show(255, f_out) == "15.9375"
    raw = tuple(parse_arg(v, f_in) for v in ("1.5", "-2.25", "0.75", "3"))
    assert unpack(pack(raw, lay["inputs"], 4), lay["inputs"]) == raw
    py = compiler.module.layer(*(SFixed[4, 4].from_raw(r) for r in raw))
    assert graph.interpret(*raw) == tuple(UFixed[4, 4](v).raw for v in py) == (53, 0)
    inputs, _ = generate_inputs(graph, 20, seed=1)
    outputs = golden_outputs(compiler.module.layer, graph, inputs)
    (tmp_path / "v.hex").write_text(vector_file(graph, inputs, outputs))
    lay["golden_vectors"] = "v.hex"
    assert read_golden(tmp_path / "v.hex", lay) == list(zip(inputs, outputs))
