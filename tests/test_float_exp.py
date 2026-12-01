# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""The float exponential (softfloat op ``exp``, ``siliconize.exp``): accuracy against Python's ``math.exp`` (double
precision, far finer than any format here), special values, and Python = IR = Verilator RTL.

Documented accuracy (docs/FLOAT.md): within 0.52 ulp of the exact value for every format (not always the correctly rounded
result: about 99.5% are), measured exhaustively for float16 and bfloat16."""

from __future__ import annotations

import math
import random

import pytest

from siliconize import Float8E4M3FN, Float16, Float32, exp, floats
from siliconize.frontend import compile_file
from siliconize.softfloat import BFLOAT16, FLOAT8_E4M3FN, FLOAT8_E5M2, FLOAT16, FLOAT32, Format, function_source, python_op
from siliconize.testbench import golden_outputs
from .helpers import check_rtl, needs_sim, write_design
from .test_softfloat import corners, random_pattern

MAX_ULP = 0.52


def value(fmt: Format, bits: int) -> float:
    s, e, f = fmt.unpack(bits)
    if e == (1 << fmt.e) - 1 and (not fmt.fn or f == (1 << fmt.m) - 1):
        return math.nan if (f or fmt.fn) else (-math.inf if s else math.inf)
    v = f * 2.0 ** (1 - fmt.bias - fmt.m) if e == 0 else (f + (1 << fmt.m)) * 2.0 ** (e - fmt.bias - fmt.m)
    return -v if s else v


def max_finite(fmt: Format) -> float:
    return value(fmt, fmt.nan_limit - (0 if fmt.fn else 1))


def check_accuracy(fmt: Format, patterns) -> float:
    """Worst error in ulps of the result over `patterns`; saturation and specials are checked on the way."""
    worst = 0.0
    for b in patterns:
        out, x = python_op(fmt, "exp", b), value(fmt, b)
        if math.isnan(x):
            assert out == fmt.qnan
            continue
        if x > 709 or x < -745:                                          # beyond the double range of math.exp
            assert out == (0 if x < 0 else (fmt.qnan if fmt.fn else fmt.inf))
            continue
        want, got = math.exp(x), value(fmt, out)
        if math.isnan(got) or math.isinf(got):                           # overflow: the exact value is beyond the largest
            assert want > max_finite(fmt) and (fmt.fn or got == math.inf), (x, want)
            continue
        if got == 0.0:                                                   # underflow: at most half the smallest subnormal
            assert want <= 2.0 ** (-fmt.bias + 1 - fmt.m) * 0.5000001, (x, want)
            continue
        ulp = 2.0 ** (max(fmt.unpack(out)[1], 1) - fmt.bias - fmt.m)
        worst = max(worst, abs(got - want) / ulp)
    return worst


@pytest.mark.parametrize("fmt", [FLOAT16, BFLOAT16], ids=lambda f: f.tag)
def test_exp_16bit_exhaustive(fmt):
    assert check_accuracy(fmt, range(1 << 16)) <= MAX_ULP


@pytest.mark.parametrize("fmt", [FLOAT8_E5M2, FLOAT8_E4M3FN, Format(3, 4), Format(4, 3), Format(6, 9), Format(5, 6, fn=True)],
                         ids=lambda f: f.tag)
def test_exp_small_formats(fmt):
    assert check_accuracy(fmt, range(1 << fmt.width)) <= MAX_ULP


@pytest.mark.parametrize("fmt", [FLOAT32, Format(7, 30)], ids=lambda f: f.tag)
def test_exp_wide_formats_sampled(fmt):
    rng = random.Random(4)
    pats = corners(fmt) + [random_pattern(fmt, rng) for _ in range(3000)]
    reach = math.log(2) * (fmt.bias + fmt.m)
    for _ in range(3000):                                                # the interesting range: |x| up to the overflow
        x = rng.uniform(-reach, reach) * rng.choice((1.0, 1e-2, 1e-5))
        pats.append(floats.FloatType(fmt.e, fmt.m)(x).bits)
    assert check_accuracy(fmt, pats) <= MAX_ULP


def test_exp_special_values():
    f = FLOAT16
    one, zero, nzero = 0x3C00, 0, f.sign_mask
    assert python_op(f, "exp", zero) == one and python_op(f, "exp", nzero) == one          # e**0 = 1 exactly
    assert python_op(f, "exp", f.inf) == f.inf and python_op(f, "exp", f.inf | f.sign_mask) == 0
    assert python_op(f, "exp", f.qnan) == f.qnan and python_op(f, "exp", f.inf | 1) == f.qnan
    assert python_op(f, "exp", 0x3C00) == 0x4170                                           # e = 2.71875 in float16
    assert python_op(f, "exp", 0x4A00) == f.inf and python_op(f, "exp", 0xCC80) == 0       # e**12 overflows, e**-18 < 2**-25
    assert python_op(f, "exp", 1) == one and python_op(f, "exp", 1 | f.sign_mask) == one   # tiny |x|: 1
    assert python_op(f, "exp", 0x7BFF) == f.inf and python_op(f, "exp", 0xFBFF) == 0       # +-65504
    assert python_op(FLOAT8_E4M3FN, "exp", FLOAT8_E4M3FN.qnan) == FLOAT8_E4M3FN.qnan
    assert python_op(FLOAT8_E4M3FN, "exp", 0x7E) == FLOAT8_E4M3FN.qnan                     # overflow is the NaN (no infinity)


def test_exp_is_monotonic():
    for fmt in (FLOAT16, BFLOAT16):
        finite = [b for b in range(1 << (fmt.width - 1)) if b < fmt.inf]
        pos = [python_op(fmt, "exp", b) for b in finite]
        neg = [python_op(fmt, "exp", b | fmt.sign_mask) for b in finite]
        assert all(a <= b for a, b in zip(pos, pos[1:])) and all(a >= b for a, b in zip(neg, neg[1:]))
        assert all(n <= 0x3F80 if fmt == BFLOAT16 else n <= 0x3C00 for n in neg)            # e**-x <= 1


def test_siliconize_exp_in_python():
    x = Float16(0.5)
    y = exp(x)
    assert isinstance(y, floats.FloatValue) and y.ftype == Float16 and y.bits == python_op(FLOAT16, "exp", x.bits)
    assert float(y) == pytest.approx(math.exp(0.5), rel=2 ** -10)
    with pytest.raises(TypeError):
        exp(0.5)


# -- the compiler: Python = IR = RTL ---------------------------------------------------------------------------
def inputs_for(fmt: Format, count: int = 300):
    rng = random.Random(8)
    return [(b,) for b in corners(fmt) + [random_pattern(fmt, rng) for _ in range(count)]
            + [floats.FloatType(fmt.e, fmt.m)(rng.uniform(-30, 12)).bits for _ in range(count)]]


def build(fmt, tmp_path):
    source, name = function_source(fmt, "exp")
    path = tmp_path / f"{name}.py"
    path.write_text(source)
    graph, compiler = compile_file(path, name)
    assert not graph.warnings, graph.warnings
    fn = getattr(compiler.module, name)
    inputs = inputs_for(fmt)
    expected = golden_outputs(fn, graph, inputs)
    assert [(python_op(fmt, "exp", *a),) for a in inputs] == expected
    for args, want in zip(inputs, expected):
        assert (graph.interpret(*args),) == want
    return graph, fn, inputs


@pytest.mark.parametrize("fmt", [FLOAT16, BFLOAT16, FLOAT8_E4M3FN, FLOAT32], ids=lambda f: f.tag)
def test_exp_function_compiles_and_equals_python(fmt, tmp_path):
    build(fmt, tmp_path)


@needs_sim
@pytest.mark.parametrize("fmt", [FLOAT16, BFLOAT16, FLOAT8_E4M3FN, FLOAT32], ids=lambda f: f.tag)
def test_exp_rtl_equals_python(fmt, tmp_path):
    graph, fn, inputs = build(fmt, tmp_path)
    write_design(tmp_path, graph, fn, inputs)
    check_rtl(tmp_path, graph.name)


def test_user_program_with_exp_compiles_and_matches_python(tmp_path):
    """`exp` inside a user function (the lowering of the call, a shared unit next to other float operations)."""
    path = tmp_path / "p.py"
    path.write_text("from siliconize import Float16, exp\n\n\ndef f(x: Float16, y: Float16) -> Float16:\n"
                    "    return exp(x - y) / (exp(x) + exp(y))\n")
    graph, compiler = compile_file(path, "f")
    fn = compiler.module.f
    rng = random.Random(2)
    vals = [(Float16(rng.uniform(-8, 8)).bits, Float16(rng.uniform(-8, 8)).bits) for _ in range(60)]
    expected = golden_outputs(fn, graph, vals)
    for args, want in zip(vals, expected):
        assert (graph.interpret(*args),) == want
