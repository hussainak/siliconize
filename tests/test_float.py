# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""Floating point (M14.2): types, Python-side values, IR, golden vectors, host encoding, hardware lowering.

The checks run against the real soft-float algorithms (siliconize.softfloat, M14.1).
"""

import random

import numpy as np
import pytest

from siliconize import BFloat16, Float, Float16, Float32, Float64, Float8E5M2, SInt, UInt
from siliconize import floats, softfloat
from siliconize.fixed import port_formats
from siliconize.frontend import CompileError, Compiler, compile_file
from siliconize.testbench import call_python, generate_inputs, golden_outputs
from siliconize.tools import find_verilator
from .helpers import HERE, check_rtl, needs_sim, write_design

PROGRAMS = HERE / "float_programs.py"
NAMES = [f.__name__ for f in __import__("tests.float_programs", fromlist=["ALL"]).ALL]



def float_ir(source, name):
    """The float-level graph (before the soft-float lowering) and the function: needs no hardware algorithms."""
    compiler = Compiler(source)
    return compiler._compile(name), getattr(compiler.module, name)


def write(tmp_path, text, name="p.py"):
    path = tmp_path / name
    path.write_text("import numpy as np\nfrom siliconize import *\n" + text)
    return path


# -- types ------------------------------------------------------------------------------------------------------

def test_formats_and_aliases():
    assert (Float16.e, Float16.m, Float16.width) == (5, 10, 16)
    assert (BFloat16.e, BFloat16.m) == (8, 7) and (Float64.e, Float64.m) == (11, 52) and Float8E5M2.width == 8
    assert Float[8, 23] == Float32 and str(Float32) == "Float32" and str(Float[4, 3]) == "Float[4, 3]"
    assert Float32.raw_type == UInt[32]
    for bad in ((1, 3), (4, 0), (4,), (4.0, 3)):
        with pytest.raises((ValueError, TypeError)):
            Float[bad] if len(bad) != 2 else Float[bad[0], bad[1]]


def test_numpy_annotations():
    assert floats.float_annotation(np.float16) == floats.FloatType(5, 10, "float16")
    assert floats.float_annotation(np.float32).same_format(Float32)
    assert floats.float_annotation(np.float64) .same_format(Float64) and floats.float_annotation(int) is None
    with pytest.raises(ValueError):
        floats.float_annotation(np.longdouble)


def test_promotion():
    assert floats.promote(Float16, Float32) == Float32 and floats.promote(Float32, Float16) == Float32
    assert floats.promote(Float32, Float32) == Float32 and floats.promote(BFloat16, Float64) == Float64
    with pytest.raises(TypeError, match="no common format.*Float\\[8, 10\\]"):
        floats.promote(Float16, BFloat16)
    with pytest.raises(TypeError, match="NumPy floats and siliconize"):
        floats.promote(Float32, floats.float_annotation(np.float32))


# -- Python values ----------------------------------------------------------------------------------------------

def test_values_round_every_operation():
    x = Float16(1.0)
    assert (x + 2 ** -11).bits == x.bits                      # a tie goes to the even neighbour (1.0)
    assert (x + 3 * 2 ** -12).bits == Float16(1 + 2 ** -10).bits
    assert float(Float16(0.1)) == float(np.float16(0.1)) and str(Float16(0.1)) == "0.1"
    assert float(Float32(1) / 3) == float(np.float32(1) / np.float32(3))
    assert (x * 70000).bits == Float16(float("inf")).bits     # int literals adopt the format; overflow is inf
    assert isinstance(Float32(2) + 1, floats.FloatValue) and (Float32(2) + 1).ftype == Float32


def test_values_ieee_comparisons_and_nan():
    nan, zero, nzero = Float32(float("nan")), Float32(0), -Float32(0)
    assert nan.bits == 0x7FC00000 and (nan + 1).bits == 0x7FC00000 and (-nan).bits == 0x7FC00000
    assert not (nan < 1) and not (nan == nan) and nan != nan and zero == nzero and nzero.bits == 0x80000000
    assert bool(nan) and not bool(zero) and abs(Float32(-3)) == 3
    assert min(Float32(1), nan) is not nan and max(nan, Float32(1)) is nan      # Python's min/max semantics


def test_integer_casts_truncate_and_saturate():
    assert SInt[8](Float32(-3.9)) == -3 and UInt[4](Float32(7.99)) == 7
    assert SInt[8](Float32(1e9)) == 127 and SInt[8](Float32(-1e9)) == -128 and UInt[8](Float32(-5)) == 0
    assert SInt[8](Float32(float("nan"))) == 0 and SInt[8](Float32(float("inf"))) == 127
    assert SInt[8](np.float32(300.5)) == 127 and int(Float32(2.7)) == 2 and int(Float32(1e20)) == 2 ** 31 - 1


def test_mixing_errors_in_python():
    with pytest.raises(TypeError, match="no common format"):
        Float16(1) + floats.FloatValue(BFloat16, 0)
    assert Float32(1).__add__("x") is NotImplemented


@pytest.mark.parametrize("t, dtype", [(Float16, np.float16), (Float32, np.float32)])
def test_python_model_matches_numpy(t, dtype):
    rng = random.Random(7)
    u = np.dtype(f"uint{t.width}")
    patterns = floats.corner_patterns(t) + [floats.random_pattern(t, rng) for _ in range(300)]
    ops = {"add": np.add, "sub": np.subtract, "mul": np.multiply, "div": np.divide}
    with np.errstate(all="ignore"):
        for _ in range(1500):
            a, b = rng.choice(patterns), rng.choice(patterns)
            x, y = (np.array(p, u).view(dtype)[()] for p in (a, b))
            for kind, fn in ops.items():
                want = t.raw_of(fn(x, y))
                got = softfloat.python_op(t.fmt, kind, a, b)
                assert got == want, (kind, hex(a), hex(b), hex(got), hex(want))
            va, vb = t.from_raw(a), t.from_raw(b)
            assert (va < vb) == bool(x < y) and (va == vb) == bool(x == y) and (va != vb) == bool(x != y)
            # the NumPy-typed value of the same pattern computes the same as the FloatValue
            assert t.raw_of(t.from_raw(a) * t.from_raw(b)) == t.raw_of(x * y)


def test_raw_of_converts_anything_numeric():
    assert Float16.raw_of(1) == 0x3C00 and Float16.raw_of(1.5) == 0x3E00 and Float16.raw_of(np.float32(2)) == 0x4000
    assert Float32.raw_of(Float16(1.5)) == 0x3FC00000 and Float32.raw_of(float("nan")) == 0x7FC00000
    assert Float32.raw_of(np.int8(-2)) == 0xC0000000
    with pytest.raises(TypeError):
        Float32.raw_of("1.0")


def test_from_raw_gives_numpy_scalars_for_numpy_types():
    t = floats.float_annotation(np.float32)
    v = t.from_raw(0x3FC00000)
    assert type(v) is np.float32 and v == 1.5 and t.raw_of(v) == 0x3FC00000
    assert type(Float32.from_raw(0x3FC00000)) is floats.FloatValue


# -- golden vectors ---------------------------------------------------------------------------------------------

def test_corner_patterns_cover_the_special_values():
    t = Float16
    c = set(floats.corner_patterns(t))
    assert {0x0000, 0x8000, 0x0001, 0x03FF, 0x0400, 0x7BFF, 0xFBFF, 0x7C00, 0xFC00, 0x7E00, 0x3C00, 0xBC00} <= c
    assert all(not t.is_nan(p) or p == t.canonical_nan for p in c)
    assert Float8E5M2.width == 8 and len(floats.domain(Float8E5M2)) == floats.domain_size(Float8E5M2)


def test_small_input_spaces_are_exhaustive_without_nan_payloads():
    graph, _ = float_ir(PROGRAMS, "f_relu")           # Float32: too big
    vectors, exhaustive = generate_inputs(graph, 200, seed=1)
    assert not exhaustive and len(vectors) > 100
    assert all(not Float32.is_nan(v[0]) or v[0] == Float32.canonical_nan for v in vectors)
    floats_seen = {Float32.from_raw(v[0]).bits for v in vectors}
    assert {0, 0x80000000, 0x7F800000, 0xFF800000, 0x7FC00000, 0x3F800000} <= floats_seen


# -- front end ---------------------------------------------------------------------------------------------------

def test_ports_ir_and_formats():
    graph, _ = float_ir(PROGRAMS, "f_axpy")
    ins, outs = port_formats(graph)
    assert ins == [Float32] * 3 and outs == [Float32]
    assert [n.attrs["type"] for n in graph.inputs] == [UInt[32]] * 3
    assert [n.attrs["kind"] for n in graph.live_nodes() if n.op == "fop"] == ["mul", "add"]
    dump = graph.dump()
    assert "fop.mul<Float32>" in dump and "fop.add<Float32>" in dump


def test_mixed_formats_promote_with_conversion_nodes():
    graph, _ = float_ir(PROGRAMS, "f_mixed")
    kinds = [(n.attrs["kind"], str(n.attrs["ftype"])) for n in graph.live_nodes() if n.op == "fop"]
    assert ("convert", "Float16") in kinds and ("mul", "Float32") in kinds and ("add", "Float32") in kinds
    assert sum(k == "convert" for k, _ in kinds) == 1          # the conversion of `a` is shared (CSE)


def test_int_and_literal_operands_adopt_the_float_format():
    graph, _ = float_ir(PROGRAMS, "f_from_int")
    kinds = sorted(n.attrs["kind"] for n in graph.live_nodes() if n.op == "fop")
    assert kinds == ["add", "from_int", "mul"]                    # the literal 3 is a constant pattern
    consts = [n.attrs["value"] for n in graph.live_nodes() if n.op == "const"]
    assert 0x40400000 in consts                                   # 3.0 as a Float32


def test_constant_float_operations_fold():
    graph, _ = float_ir(PROGRAMS, "f_dot")
    assert all(n.attrs["kind"] in ("mul", "add") for n in graph.live_nodes() if n.op == "fop")


def test_return_and_ports_in_reports():
    from siliconize import steps

    graph, _ = float_ir(PROGRAMS, "f_np16")
    assert steps.ports(graph) == ([("x", "np.float16"), ("y", "np.float16")], [("result", "np.float16")])


@pytest.mark.parametrize("name", [n for n in NAMES])
def test_ir_matches_python(name):
    """Python (per-operation rounding) == the float-level IR, bit for bit, on the golden vectors."""
    graph, fn = float_ir(PROGRAMS, name)
    inputs, _ = generate_inputs(graph, 300, seed=5)
    for args, want in zip(inputs, golden_outputs(fn, graph, inputs)):
        got = graph.interpret(*args)
        assert (got if isinstance(got, tuple) else (got,)) == want, (name, args)


def test_numpy_float_golden_equals_siliconize_float_golden():
    """f_np (np.float32) and the same program on Float32 compute the same bits."""
    graph, fn = float_ir(PROGRAMS, "f_np")

    def f32(x: Float32, y: Float32) -> Float32:
        return x * y - 1.0

    inputs, _ = generate_inputs(graph, 300, seed=2)
    for a, b in inputs:
        assert call_python(fn, graph, (a, b))[0] == Float32.raw_of(f32(Float32.from_raw(a), Float32.from_raw(b)))


# -- compile errors ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize("src, message", [
    ("def f(a: Float16, b: BFloat16) -> Float32:\n    return a + b\n", "no common format.*convert one operand explicitly"),
    ("def f(a: Float32, b: np.float32) -> Float32:\n    return a + b\n", "NumPy floats and siliconize"),
    ("def f(a: Float32, n: np.int8) -> Float32:\n    return a + n\n", "NumPy integers cannot be mixed"),
    ("def f(a: Float32) -> Float32:\n    return a // 2\n", "not defined for floats"),
    ("def f(a: Float32) -> Float32:\n    return a ** 2\n", "not defined for floats"),
    ("def f(a: Float32) -> UInt[8]:\n    return a\n", "returned through the integer port"),
    ("def f(a: Float16) -> Float32:\n    return a\n", "convert explicitly, e.g. Float32"),
    ("def f(a: Float32, n: UInt[8]) -> UInt[8]:\n    return n + a\n", "returned through the integer port"),
    ("def f(a: Float32, c: UInt[1]) -> Float32:\n    return (a if c else 0.0) * 2.0\n", "depending on the branch"),
    ("def f(a: Float32, c: UInt[1]) -> Float32:\n    return a if c else 0.1\n", "not a constant exactly representable"),
    ("def f(a: Float32, b: Float16, c: UInt[1]) -> Float32:\n    return a if c else b\n", "different float formats"),
    ("def f(a: Float32) -> SInt[8]:\n    return a % 2\n", "not defined for floats"),
    ("def f(a: np.float32) -> SInt[8]:\n    return int(a)\n", "SInt\\[N\\]\\(x\\)"),
    ("def f(a: Float32) -> SInt[8]:\n    return a + 1\n", "returned through the integer port"),
])
def test_compile_errors(tmp_path, src, message):
    with pytest.raises(CompileError, match=message):
        Compiler(write(tmp_path, src))._compile("f") if "while" not in src else compile_file(write(tmp_path, src), "f")


def test_numpy_float_arrays_are_accepted(tmp_path):
    """Arrays of floats are M14.5 (tests/test_float_arrays.py); other NumPy float types are still errors."""
    graph, _ = float_ir(write(tmp_path, "def f(xs: NDArray[np.float32, 2]) -> np.float32:\n    return xs[0]\n"), "f")
    assert [str(f) for f in port_formats(graph)[0]] == ["np.float32"] * 2
    with pytest.raises(ValueError, match="only np.float16, np.float32 and np.float64"):
        Compiler(write(tmp_path, "def f(xs: NDArray[np.longdouble, 2]) -> np.float32:\n    return xs[0]\n"))


def test_float_as_integer_index_is_an_error(tmp_path):
    src = "def f(a: Float32) -> UInt[8]:\n    return UInt[8](1) + a\n"
    with pytest.raises(CompileError, match="returned through the integer port"):
        Compiler(write(tmp_path, src))._compile("f")


def test_ambiguous_value_is_fine_next_to_the_same_format_and_when_converted(tmp_path):
    src = ("def f(a: Float32, b: Float32, c: UInt[1]) -> Float32:\n"
           "    r = a if c else 0.0\n"
           "    return r * b + Float32(r)\n")
    graph, fn = float_ir(write(tmp_path, src), "f")
    inputs, _ = generate_inputs(graph, 100, seed=1)
    for args, want in zip(inputs, golden_outputs(fn, graph, inputs)):
        assert graph.interpret(*args) == want[0]


# -- host encoding ---------------------------------------------------------------------------------------------

def test_layout_and_host_fields():
    from siliconize.host import field_format, pack, parse_arg, show, unpack

    graph, _ = float_ir(PROGRAMS, "f_axpy")
    from siliconize.boards import bridge

    ins, outs, in_bits, out_bits = bridge.port_fields(graph)
    assert [f["float"] for f in ins + outs] == [[8, 23]] * 4 and (in_bits, out_bits) == (96, 32)
    assert all("frac" not in f and not f["signed"] for f in ins)
    assert field_format(ins[0]) == Float32 and field_format({"width": 8, "signed": True, "offset": 0}) is None
    assert parse_arg("1.5", ins[0]) == 0x3FC00000 and parse_arg("-2", ins[0]) == 0xC0000000
    assert parse_arg("inf", ins[0]) == 0x7F800000 and parse_arg("nan", ins[0]) == 0x7FC00000
    assert show(0x3FC00000, outs[0]) == "1.5" and show(0x7F800000, outs[0]) == "inf" and show(0xBF800000, outs[0]) == "-1"
    assert show(0x3DCCCCCD, outs[0]) == "0.1"
    raw = tuple(parse_arg(v, f) for v, f in zip(("0.1", "-7.25", "1e30"), ins))
    assert unpack(pack(raw, ins, 12), ins) == raw
    half = floats.FloatType(5, 10)
    assert parse_arg("65520", {"width": 16, "signed": False, "offset": 0, "float": [5, 10]}) == half.raw_of(float("inf"))


def test_layout_json_has_float_entries():
    graph, _ = float_ir(PROGRAMS, "f_np16")
    from siliconize.boards import bridge

    ins, outs, in_bits, out_bits = bridge.port_fields(graph)
    assert [f["float"] for f in ins + outs] == [[5, 10]] * 3 and (in_bits, out_bits) == (32, 16)


# -- hardware lowering with stand-in algorithms (machinery only) ----------------------------------------------------

FAKE = {
    "neg": ("from siliconize import UInt\ndef fake_neg(a: UInt[32]) -> UInt[32]:\n    return a ^ 2147483648\n", "fake_neg"),
    "abs": ("from siliconize import UInt\ndef fake_abs(a: UInt[32]) -> UInt[32]:\n    return a & 2147483647\n", "fake_abs"),
}


@pytest.fixture
def fake_algorithms(monkeypatch):
    """function_source replaced by the stand-ins of FAKE. Every cache built from function_source is cleared before and
    after, so the stand-ins never leak into later tests of the same worker (they did: neg of a NaN flipped its sign)."""
    def clear():
        floats._callee.cache_clear()
        softfloat._compiled.cache_clear()
    clear()
    monkeypatch.setattr(softfloat, "function_source", lambda fmt, op, int_type=None, to=None: FAKE[op])
    yield
    monkeypatch.undo()
    clear()


def test_lowering_splices_the_integer_algorithm(tmp_path, fake_algorithms):
    """The fop nodes are replaced by the integer graphs of function_source, and Verilator agrees with Python."""
    src = write(tmp_path, "def f(x: Float32) -> Float32:\n    return abs(-x)\n")
    graph, compiler = compile_file(src, "f")
    assert not any(n.op == "fop" for n in graph.live_nodes()) and graph.float_ir is not None
    assert graph.float_ops == {"fop.neg<Float32>": 1, "fop.abs<Float32>": 1} and "fop.neg<Float32>" in graph.dump()
    rng = random.Random(1)
    inputs = [(p,) for p in floats.corner_patterns(Float32) if not Float32.is_nan(p)]
    inputs += [(rng.getrandbits(32) & 0x7FFFFFFF & ~(1 << 30),) for _ in range(50)]
    inputs = [v for v in inputs if not Float32.is_nan(v[0])]
    for v in inputs:
        assert graph.interpret(*v) == graph.float_ir.interpret(*v)
    floats._callee.cache_clear()
    if find_verilator() is not None:
        d = tmp_path / "rtl"
        d.mkdir()
        write_design(d, graph, compiler.module.f, inputs)
        check_rtl(d, "f")


# -- the real hardware algorithms (M14.1) -----------------------------------------------------------------------------

@pytest.mark.parametrize("name", NAMES)
def test_hardware_ir_matches_python(name):
    graph, compiler = compile_file(PROGRAMS, name)
    assert not any(n.op == "fop" for n in graph.live_nodes())
    inputs, _ = generate_inputs(graph, 300, seed=11)
    fn = getattr(compiler.module, name)
    for args, want in zip(inputs, golden_outputs(fn, graph, inputs)):
        got = graph.interpret(*args)
        assert (got if isinstance(got, tuple) else (got,)) == want, (name, args)
        assert graph.float_ir.interpret(*args) == got


@needs_sim
@pytest.mark.parametrize("name", ["f_add", "f_mul", "f_axpy", "f_select", "f_compare", "f_from_int", "f_to_int",
                                  "f_mixed", "f_div", "f_np16", "f_custom"])
def test_rtl_simulation_matches_python(tmp_path, name):
    graph, compiler = compile_file(PROGRAMS, name)
    inputs, _ = generate_inputs(graph, 500, seed=3)
    write_design(tmp_path, graph, getattr(compiler.module, name), inputs)
    check_rtl(tmp_path, name)


@needs_sim
def test_mojo_v3_board_simulation(tmp_path):
    import json

    from siliconize.boards import mojo_v3
    from siliconize.tools import simulate
    from siliconize.verilog import emit_verilog

    graph, compiler = compile_file(PROGRAMS, "f_axpy")
    inputs, _ = generate_inputs(graph, 200, seed=2)
    outputs = golden_outputs(compiler.module.f_axpy, graph, inputs)
    (tmp_path / "d.v").write_text(emit_verilog(graph))
    files = mojo_v3.write_files(tmp_path, graph, "d.v", inputs, outputs)
    result = simulate(tmp_path, f"d.v {files['wrapper']}", files["tb"], "mojo_top", "verilator")
    assert result.ok, result.output[-2000:]
    lay = json.loads((tmp_path / files["layout"]).read_text())
    assert [f["float"] for f in lay["inputs"] + lay["outputs"]] == [[8, 23]] * 4


def test_device_api_takes_and_returns_floats():
    from siliconize import device

    for target in ("python", "ir", "sim"):
        with device.open(PROGRAMS, "f_axpy", target=target) as dev:
            r = dev.f_axpy(2.0, 1.5, 0.25)
            assert r == 3.25 and float(r) == 3.25 and str(r) == "3.25"
            assert dev.call_many([(1, 2, 3), (0.5, 0.5, 0.0)]) == [5.0, 0.25]
            assert device.check_against_python(dev, 200) > 0
    with device.open(PROGRAMS, "f_np", target="python") as dev:
        assert type(dev.f_np(2.0, 3.0)) is np.float32


def test_pipelined_float_design_meets_the_default_clock():
    """The lowered graph is ordinary integer logic: the pipeliner cuts it for the clock it is given."""
    from siliconize import steps

    built = steps.build_dataflow(steps.compile_design(PROGRAMS, "f_axpy", clock_mhz=50))
    assert built.plan is not None and not built.plan.warnings and built.plan.latency > 3 and max(built.plan.stage_delays) <= built.plan.budget
