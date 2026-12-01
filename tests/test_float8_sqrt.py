# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""Correctly rounded square root (any format) and the OCP float8 E4M3FN format (no infinities, one NaN pattern).

Both are checked against the exact rational model (tests/softfloat_oracle.py), NumPy (sqrt) and ml_dtypes (E4M3FN,
when installed), then through the compiler: Python = IR = Verilator RTL."""

from __future__ import annotations

import random

import numpy as np
import pytest

from siliconize import Float8E4M3FN, Float16, Float32, floats
from siliconize.frontend import CompileError, Compiler, compile_file
from siliconize.softfloat import BFLOAT16, FLOAT8_E4M3FN, FLOAT8_E5M2, FLOAT16, FLOAT32, FLOAT64, Format, python_op
from . import softfloat_oracle as oracle
from siliconize.testbench import generate_inputs, golden_outputs
from .helpers import HERE, check_rtl, needs_sim, write_design
from .test_softfloat import (BINARY, NP_TYPES, build, check_all, corners, int_values, np_bits, np_vals,
                             random_pattern)

E4M3 = Format(4, 3)
FN_FORMATS = [FLOAT8_E4M3FN, Format(3, 4, fn=True), Format(5, 2, fn=True), Format(2, 3, fn=True)]
SQRT_SMALL = [FLOAT8_E5M2, E4M3, Format(3, 4), Format(6, 1), Format(2, 5), Format(2, 1)] + FN_FORMATS


def patterns(fmt: Format, count: int, seed: int) -> list[int]:
    rng = random.Random(seed)
    return corners(fmt) + [random_pattern(fmt, rng) for _ in range(count)]


# -- sqrt ---------------------------------------------------------------------------------------

@pytest.mark.parametrize("fmt", SQRT_SMALL, ids=lambda f: f.tag)
def test_sqrt_small_formats_exhaustive(fmt):
    check_all(fmt, "sqrt", ((a,) for a in range(1 << fmt.width)), lambda a: oracle.op(fmt, "sqrt", a))


@pytest.mark.parametrize("fmt", [FLOAT16, BFLOAT16], ids=lambda f: f.tag)
def test_sqrt_16bit_exhaustive_vs_exact_model(fmt):
    check_all(fmt, "sqrt", ((a,) for a in range(1 << 16)), lambda a: oracle.op(fmt, "sqrt", a))


@pytest.mark.parametrize("fmt", [FLOAT32, FLOAT64, Format(6, 9), Format(7, 20), Format(3, 12)], ids=lambda f: f.tag)
def test_sqrt_exact_model_corners_and_random(fmt):
    check_all(fmt, "sqrt", ((a,) for a in patterns(fmt, 4000, 3)), lambda a: oracle.op(fmt, "sqrt", a))


def test_sqrt_perfect_squares_are_exact():
    f = FLOAT32
    for n in range(1, 4000):
        sq = python_op(f, "from_int", n * n, int_type="UInt[32]")
        assert python_op(f, "sqrt", sq) == python_op(f, "from_int", n, int_type="UInt[32]"), n


@pytest.mark.parametrize("fmt", [FLOAT16, FLOAT32, FLOAT64], ids=lambda f: f.tag)
def test_sqrt_numpy(fmt):
    pats = list(range(1 << 16)) if fmt == FLOAT16 else patterns(fmt, 30000, 5)
    with np.errstate(all="ignore"):
        want = np_bits(fmt, np.sqrt(np_vals(fmt, pats)))
    bad = [(a, python_op(fmt, "sqrt", a), w) for a, w in zip(pats, want) if python_op(fmt, "sqrt", a) != w]
    assert not bad, [tuple(hex(v) for v in t) for t in bad[:5]]


def test_sqrt_special_cases():
    f = FLOAT16
    assert python_op(f, "sqrt", f.sign_mask) == f.sign_mask                    # sqrt(-0) = -0
    assert python_op(f, "sqrt", 0) == 0
    assert python_op(f, "sqrt", f.inf) == f.inf                                # sqrt(+inf) = +inf
    assert python_op(f, "sqrt", f.inf | f.sign_mask) == f.qnan                 # sqrt(-inf) = NaN
    assert python_op(f, "sqrt", 0xBC00) == f.qnan                              # sqrt(-1) = NaN
    assert python_op(f, "sqrt", 1 | f.sign_mask) == f.qnan                     # a negative subnormal
    assert python_op(f, "sqrt", f.qnan) == f.qnan
    assert python_op(f, "sqrt", 0x4400) == 0x4000                              # sqrt(4) = 2
    assert python_op(f, "sqrt", 1) == 0x0C00                                   # sqrt(2**-24) = 2**-12
    n = FLOAT8_E4M3FN
    assert python_op(n, "sqrt", n.qnan) == n.qnan and python_op(n, "sqrt", 0xFF) == n.qnan
    assert python_op(n, "sqrt", 0x80) == 0x80 and python_op(n, "sqrt", 0x38) == 0x38     # sqrt(-0) = -0, sqrt(1) = 1


# -- E4M3FN -------------------------------------------------------------------------------------

def test_e4m3fn_format():
    n = FLOAT8_E4M3FN
    assert (n.width, n.bias, n.qnan, n.nan_limit, n.tag) == (8, 7, 0x7F, 0x7E, "e4m3fn")
    assert Format(4, 3) != n and Format(4, 3).fn is False


@pytest.mark.parametrize("fmt", FN_FORMATS, ids=lambda f: f.tag)
@pytest.mark.parametrize("op", BINARY)
def test_fn_binary_exhaustive(fmt, op):
    """Every pair of 8-bit patterns against the exact rational model."""
    check_all(fmt, op, ((a, b) for a in range(1 << fmt.width) for b in range(1 << fmt.width)),
              lambda a, b: oracle.op(fmt, op, a, b))


@pytest.mark.parametrize("fmt", FN_FORMATS, ids=lambda f: f.tag)
@pytest.mark.parametrize("op", ("neg", "abs"))
def test_fn_unary_exhaustive(fmt, op):
    check_all(fmt, op, ((a,) for a in range(1 << fmt.width)), lambda a: oracle.op(fmt, op, a))


@pytest.mark.parametrize("fmt", FN_FORMATS[:2], ids=lambda f: f.tag)
@pytest.mark.parametrize("int_type", ["SInt[8]", "UInt[8]", "SInt[4]", "UInt[3]", "SInt[16]", "UInt[16]", "SInt[40]"])
def test_fn_int_conversions_exhaustive(fmt, int_type):
    kind, n = int_type[:-1].split("[")
    n, signed = int(n), kind == "SInt"
    values = range(-(1 << (n - 1)), 1 << (n - 1)) if signed else range(1 << n)
    if n > 16:
        values = int_values(n, signed, 20000, 5)
    check_all(fmt, "from_int", ((v,) for v in values), lambda v: oracle.from_int(fmt, v), int_type=int_type)
    check_all(fmt, "to_int", ((a,) for a in range(256)), lambda a: oracle.to_int(fmt, a, signed, n), int_type=int_type)


@pytest.mark.parametrize("other", [FLOAT16, BFLOAT16, FLOAT32, FLOAT64, FLOAT8_E5M2, E4M3, Format(3, 4, fn=True),
                                   Format(5, 2, fn=True), Format(2, 1)], ids=lambda f: f.tag)
def test_fn_conversions_exhaustive(other):
    n = FLOAT8_E4M3FN
    check_all(n, "convert", ((a,) for a in range(256)), lambda a: oracle.convert(n, other, a), to=other)
    values = range(1 << other.width) if other.width <= 16 else patterns(other, 20000, 7)
    check_all(other, "convert", ((a,) for a in values), lambda a: oracle.convert(other, n, a), to=n)


def test_fn_special_cases():
    n = FLOAT8_E4M3FN
    nan = n.qnan
    assert python_op(n, "add", 0x7E, 0x7E) == nan                              # 448 + 448 overflows to NaN
    assert python_op(n, "add", 0x7E, 0x30) == 0x7E                             # 448 + 8 rounds back to 448
    assert python_op(n, "mul", 0x7E, 0x40) == nan                              # 448 * 2
    assert python_op(n, "div", 0x38, 0) == nan                                 # 1 / 0: there is no infinity
    assert python_op(n, "div", 0, 0) == nan and python_op(n, "div", 0x38, 0x80) == nan
    assert python_op(n, "mul", 0x7F, 0) == nan and python_op(n, "neg", 0xFF) == nan
    assert python_op(n, "to_int", nan, int_type="SInt[16]") == 0 and python_op(n, "to_int", 0x7E, int_type="SInt[16]") == 448
    assert python_op(n, "from_int", 464, int_type="UInt[16]") == 0x7E          # the tie goes to the even 448
    assert python_op(n, "from_int", 465, int_type="UInt[16]") == nan           # beyond the tie: NaN
    assert python_op(FLOAT16, "convert", 0x7C00, to=n) == nan                  # +inf -> NaN
    assert python_op(FLOAT16, "convert", 0x5F80, to=n) == nan                  # 480 -> NaN
    assert python_op(FLOAT16, "convert", 0x5F40, to=n) == 0x7E                 # 464 ties to 448
    assert python_op(FLOAT16, "convert", 0x5F41, to=n) == nan
    assert python_op(n, "convert", 0x7E, to=FLOAT16) == 0x5F00                 # 448 exactly
    assert python_op(n, "lt", 0x7E, 0x7F) == 0 and python_op(n, "ne", nan, nan) == 1 and python_op(n, "eq", 0, 0x80) == 1


def _ml(values):
    import ml_dtypes

    return np.array(values, dtype=np.uint8).view(ml_dtypes.float8_e4m3fn)


def _ml_bits(arr) -> list[int]:
    return [FLOAT8_E4M3FN.qnan if np.isnan(float(v)) else int(b) for v, b in zip(arr, arr.view(np.uint8))]


@pytest.mark.parametrize("op", ["add", "sub", "mul", "div"])
def test_fn_arithmetic_matches_ml_dtypes(op):
    pytest.importorskip("ml_dtypes", reason="ml_dtypes is an optional cross-check for E4M3FN")
    ufunc = {"add": np.add, "sub": np.subtract, "mul": np.multiply, "div": np.divide}[op]
    a = np.repeat(np.arange(256), 256)
    b = np.tile(np.arange(256), 256)
    with np.errstate(all="ignore"):
        want = _ml_bits(ufunc(_ml(a), _ml(b)))
    assert [python_op(FLOAT8_E4M3FN, op, int(x), int(y)) for x, y in zip(a, b)] == want


def test_fn_compare_and_convert_match_ml_dtypes():
    ml_dtypes = pytest.importorskip("ml_dtypes", reason="ml_dtypes is an optional cross-check for E4M3FN")
    n = FLOAT8_E4M3FN
    a, b = np.repeat(np.arange(256), 256), np.tile(np.arange(256), 256)
    for op, ufunc in (("lt", np.less), ("le", np.less_equal), ("eq", np.equal), ("ne", np.not_equal), ("gt", np.greater),
                      ("ge", np.greater_equal)):
        want = [int(v) for v in ufunc(_ml(a), _ml(b))]
        assert [python_op(n, op, int(x), int(y)) for x, y in zip(a, b)] == want, op
    every = np.arange(256)
    assert [python_op(n, "convert", int(p), to=FLOAT32) for p in every] == np_bits(FLOAT32, _ml(every).astype(np.float32))
    pats = patterns(FLOAT32, 30000, 9)
    with np.errstate(all="ignore"):
        want = _ml_bits(np_vals(FLOAT32, pats).astype(ml_dtypes.float8_e4m3fn))
    assert [python_op(FLOAT32, "convert", p, to=n) for p in pats] == want
    pats16 = list(range(1 << 16))
    with np.errstate(all="ignore"):
        want = _ml_bits(np_vals(FLOAT16, pats16).astype(ml_dtypes.float8_e4m3fn))
    assert [python_op(FLOAT16, "convert", p, to=n) for p in pats16] == want


# -- through the compiler -----------------------------------------------------------------------

@needs_sim
@pytest.mark.parametrize("fmt", [FLOAT16, FLOAT32, FLOAT8_E4M3FN, BFLOAT16], ids=lambda f: f.tag)
def test_hardware_sqrt(tmp_path, fmt):
    """Python = IR = Verilator RTL (lint clean)."""
    graph, fn, inputs = build(fmt, "sqrt", None, None, tmp_path)
    write_design(tmp_path, graph, fn, inputs)
    check_rtl(tmp_path, graph.name)


@needs_sim
@pytest.mark.parametrize("op", ["add", "sub", "mul", "div", "min", "lt", "neg"])
def test_hardware_fn(tmp_path, op):
    graph, fn, inputs = build(FLOAT8_E4M3FN, op, None, None, tmp_path)
    write_design(tmp_path, graph, fn, inputs)
    check_rtl(tmp_path, graph.name)


@needs_sim
@pytest.mark.parametrize("src, dst", [(FLOAT8_E4M3FN, FLOAT16), (FLOAT16, FLOAT8_E4M3FN), (FLOAT32, FLOAT8_E4M3FN)],
                         ids=lambda f: f.tag)
def test_hardware_fn_convert(tmp_path, src, dst):
    graph, fn, inputs = build(src, "convert", None, dst, tmp_path)
    write_design(tmp_path, graph, fn, inputs)
    check_rtl(tmp_path, graph.name)


# -- the language -------------------------------------------------------------------------------

PROGRAMS = HERE / "float_sqrt_programs.py"
NAMES = [f.__name__ for f in __import__("tests.float_sqrt_programs", fromlist=["ALL"]).ALL]


def test_float8e4m3fn_type():
    t = Float8E4M3FN
    assert (t.e, t.m, t.width, t.fn, str(t)) == (4, 3, 8, True, "Float8E4M3FN")
    assert t != floats.Float[4, 3] and not t.same_format(floats.Float[4, 3])
    assert (t.canonical_nan, floats.domain_size(t), len(floats.domain(t))) == (0x7F, 255, 255)
    assert float(t(448)) == 448.0 and t(480).bits == 0x7F and t(464).bits == 0x7E and t(-0.0).bits == 0x80
    assert str(t(0.1)) == "0.1" and float(t(2 ** -9)) == 2 ** -9 and (t(448) + t(448)).bits == 0x7F
    assert (t(1) / t(0)).bits == 0x7F and (t(-1) ** 0.5).bits == 0x7F and (t(9) ** 0.5).bits == t(3).bits
    assert floats.promote(t, Float16) == Float16 and floats.promote(Float32, t) == Float32
    with pytest.raises(TypeError, match="no common format"):
        floats.promote(t, floats.Float8E5M2)
    with pytest.raises(TypeError, match="no common format"):
        floats.promote(t, floats.Float[4, 5])


def test_float_values_sqrt():
    x = Float32(2)
    assert (x ** 0.5).bits == Float32(2 ** 0.5).bits and (Float32(-0.0) ** 0.5).bits == 0x80000000
    assert (Float32(-4) ** 0.5).bits == 0x7FC00000 and (Float32(float("inf")) ** 0.5).bits == 0x7F800000
    with pytest.raises(TypeError):
        x ** 2


@pytest.mark.parametrize("name", NAMES)
def test_language_ir_and_lowered_hardware_match_python(name):
    """Python (per-operation rounding) == the float-level IR == the integer logic of the soft-float algorithms."""
    graph, compiler = compile_file(PROGRAMS, name)
    assert not any(n.op == "fop" for n in graph.live_nodes())
    inputs, _ = generate_inputs(graph, 300, seed=11)
    fn = getattr(compiler.module, name)
    for args, want in zip(inputs, golden_outputs(fn, graph, inputs)):
        got = graph.interpret(*args)
        assert (got if isinstance(got, tuple) else (got,)) == want, (name, args)
        assert graph.float_ir.interpret(*args) == got


NPSQRT = ["f_npsqrt_scalar", "f_npsqrt_f16", "f_npsqrt_array"]


@pytest.mark.parametrize("name", NPSQRT)
def test_np_sqrt_ir_matches_python(name):
    """np.sqrt of NumPy floats (scalar and array): NumPy's result, a negative input is the canonical NaN."""
    graph, compiler = compile_file(PROGRAMS, name)
    inputs, _ = generate_inputs(graph, 300, seed=5)
    fn = getattr(compiler.module, name)
    with np.errstate(all="ignore"):
        wants = golden_outputs(fn, graph, inputs)
    for args, want in zip(inputs, wants):
        got = graph.interpret(*args)
        assert (got if isinstance(got, tuple) else (got,)) == want, (name, args)
        assert graph.float_ir.interpret(*args) == got


def test_np_sqrt_negative_is_nan():
    graph, _ = compile_file(PROGRAMS, "f_npsqrt_f16")
    assert graph.interpret(0xBC00) == 0x7E00 and graph.interpret(0x8000) == 0x8000   # sqrt(-1) = NaN, sqrt(-0) = -0


@pytest.mark.parametrize("name", NPSQRT)
@needs_sim
def test_np_sqrt_rtl_matches_python(tmp_path, name):
    graph, compiler = compile_file(PROGRAMS, name)
    inputs, _ = generate_inputs(graph, 500, seed=3)
    write_design(tmp_path, graph, getattr(compiler.module, name), inputs)
    check_rtl(tmp_path, name)


@pytest.mark.parametrize("src, message", [
    ("def f(a: UInt[8]) -> np.float32:\n    return np.sqrt(a)\n", "only supported for NumPy float"),
    ("def f(a: Float32) -> Float32:\n    return np.sqrt(a)\n", "only supported for NumPy float"),
])
def test_np_sqrt_errors(tmp_path, src, message):
    path = tmp_path / "p.py"
    path.write_text("import numpy as np\nfrom siliconize import *\n" + src)
    with pytest.raises(CompileError, match=message):
        Compiler(path)._compile("f")


@needs_sim
@pytest.mark.parametrize("name", ["f_pow_half", "f_pow_half16", "f_math_sqrt", "f_math_sqrt_converted", "f_np_sqrt", "f_fn",
                                  "f_fn_div", "f_fn_promote", "f_fn_convert", "f_fn_sqrt", "f_fn_to_int"])
def test_language_rtl_simulation_matches_python(tmp_path, name):
    graph, compiler = compile_file(PROGRAMS, name)
    inputs, _ = generate_inputs(graph, 500, seed=3)
    write_design(tmp_path, graph, getattr(compiler.module, name), inputs)
    check_rtl(tmp_path, name)


@pytest.mark.parametrize("src, message", [
    ("def f(a: Float32) -> Float32:\n    return a ** 2\n", "not defined for floats.*\\*\\* 0.5"),
    ("def f(a: np.float32) -> np.float32:\n    return a ** 0.5\n", "pow\\(\\)"),
    ("def f(a: Float32, b: Float32) -> Float32:\n    return math.sqrt(a) + math.sqrt(b)\n", "depending on the branch"),
    ("def f(a: Float32) -> Float32:\n    return -math.sqrt(a)\n", "convert it first"),
    ("def f(a: Float[8, 30]) -> Float[8, 30]:\n    return math.sqrt(a)\n", "round\n? ?twice|twice"),
    ("def f(a: UInt[8]) -> UInt[8]:\n    return math.sqrt(a)\n", "only supported for float values"),
])
def test_sqrt_compile_errors(tmp_path, src, message):
    path = tmp_path / "p.py"
    path.write_text("import math\nimport numpy as np\nfrom siliconize import *\n" + src)
    with pytest.raises(CompileError, match=message):
        Compiler(path)._compile("f")
