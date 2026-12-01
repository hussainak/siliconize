# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""siliconize/softfloat.py: bit-exact floating point for any format.

1. against an independent exact model (tests/softfloat_oracle.py, fractions.Fraction): exhaustive on all
   input pairs for the 8-bit formats, corner values plus seeded random pairs for the others;
2. against NumPy's float16/32/64 (correctly rounded) for the 16/32/64-bit formats;
3. the generated source compiled by siliconize: Python = IR = Verilator RTL, and Yosys netlist simulation.
"""

from __future__ import annotations

import random

import numpy as np
import pytest

from siliconize.frontend import compile_file
from siliconize.softfloat import (BFLOAT16, FLOAT8_E5M2, FLOAT16, FLOAT32, FLOAT64, Format, function_source,
                                  python_op)
from siliconize.testbench import emit_testbench, golden_outputs, vector_file
from siliconize.vendors import yosys_netlist
from siliconize.verilog import emit_verilog
from . import softfloat_oracle as oracle
from .helpers import check_rtl, needs_sim, write_design

FLOAT8_E4M3 = Format(4, 3)
BINARY = ("add", "sub", "mul", "div", "lt", "le", "eq", "ne", "gt", "ge", "min", "max")
NP_TYPES = {FLOAT16: (np.float16, np.uint16), FLOAT32: (np.float32, np.uint32), FLOAT64: (np.float64, np.uint64)}


# -- test vectors -------------------------------------------------------------------------------

def corners(fmt: Format) -> list[int]:
    """Bit patterns worth testing in every format, both signs."""
    m, s = fmt.m, fmt.sign_mask
    base = {0, 1, 2, 3, (1 << m) - 1, 1 << (m - 1), 1 << m, (1 << m) + 1, fmt.inf - 1, fmt.inf - 2, fmt.inf,
            fmt.inf + 1, fmt.qnan, fmt.inf | ((1 << m) - 1), fmt.bias << m, (fmt.bias << m) + 1,
            ((fmt.bias << m) - 1), (fmt.bias + 1) << m, ((fmt.bias + 1) << m) + 1, (fmt.bias - 1) << m,
            ((fmt.bias + m) << m), ((fmt.bias - m) << m), (fmt.inf >> 1) + 3, 3 << m}
    return sorted({(b & (s - 1)) | sign for b in base for sign in (0, s)})


def random_pattern(fmt: Format, rng: random.Random) -> int:
    kind = rng.randrange(6)
    sign = rng.getrandbits(1) << (fmt.e + fmt.m)
    if kind == 0:
        return rng.getrandbits(fmt.width)
    if kind == 1:                                        # exponent near 1.0
        e = max(0, min((1 << fmt.e) - 2, fmt.bias + rng.randint(-6, 6)))
        return sign | (e << fmt.m) | rng.getrandbits(fmt.m)
    if kind == 2:                                        # subnormal
        return sign | rng.getrandbits(fmt.m)
    if kind == 3:                                        # extreme mantissas (ties, all ones)
        frac = rng.choice([0, 1, (1 << fmt.m) - 1, 1 << (fmt.m - 1), (1 << (fmt.m - 1)) - 1, (1 << (fmt.m - 1)) + 1])
        return sign | (rng.randrange(0, 1 << fmt.e) << fmt.m) | frac
    if kind == 4:                                        # near overflow / underflow
        e = rng.choice([0, 1, 2, (1 << fmt.e) - 2, (1 << fmt.e) - 3, (1 << fmt.e) - 1])
        return sign | (e << fmt.m) | rng.getrandbits(fmt.m)
    return sign | (rng.randrange(0, 1 << fmt.e) << fmt.m) | rng.getrandbits(fmt.m)


def related(fmt: Format, a: int, rng: random.Random) -> int:
    """A partner for `a` that exercises cancellation, rounding ties and alignment shifts."""
    e = (a >> fmt.m) & ((1 << fmt.e) - 1)
    kind = rng.randrange(4)
    if kind == 0:                                        # almost the same value, either sign
        return ((a ^ (rng.getrandbits(1) << (fmt.e + fmt.m))) + rng.randint(-3, 3)) & ((1 << fmt.width) - 1)
    if kind == 1:                                        # exponent a few below: alignment, ties
        e2 = max(0, e - rng.randint(0, fmt.m + 4))
        return (rng.getrandbits(1) << (fmt.e + fmt.m)) | (e2 << fmt.m) | rng.choice([0, 1 << (fmt.m - 1), rng.getrandbits(fmt.m)])
    if kind == 2:                                        # the negation
        return a ^ fmt.sign_mask
    return random_pattern(fmt, rng)


def pairs(fmt: Format, count: int, seed: int) -> list[tuple[int, int]]:
    rng = random.Random(seed)
    cs = corners(fmt)
    out = [(a, b) for a in cs for b in cs]
    for i in range(count):
        a = random_pattern(fmt, rng)
        out.append((a, related(fmt, a, rng) if i % 2 else random_pattern(fmt, rng)))
    return out


def int_values(n: int, signed: bool, count: int, seed: int) -> list[int]:
    lo, hi = (-(1 << (n - 1)), (1 << (n - 1)) - 1) if signed else (0, (1 << n) - 1)
    rng = random.Random(seed)
    vals = {lo, hi, 0, 1, lo + 1, hi - 1, min(hi, 255), min(hi, 256), min(hi, 257)}
    vals |= {v for k in range(0, n) for v in (min(hi, (1 << k) - 1), min(hi, 1 << k), min(hi, (1 << k) + 1)) if lo <= v <= hi}
    if signed:
        vals |= {-v for v in list(vals) if lo <= -v <= hi}
    vals |= {rng.randint(lo, hi) for _ in range(count)}
    vals |= {rng.getrandbits(rng.randint(1, n)) % (hi + 1) * rng.choice((-1, 1)) if signed else rng.getrandbits(rng.randint(1, n))
             for _ in range(count)}
    return sorted(v for v in vals if lo <= v <= hi)


def check_all(fmt: Format, op: str, cases, expected, **kw):
    bad = []
    for args in cases:
        got = python_op(fmt, op, *args, **kw)
        want = expected(*args)
        if got != want:
            bad.append((args, got, want))
            if len(bad) >= 5:
                break
    assert not bad, f"{fmt} {op}: (args, got, want) {[(tuple(hex(x) for x in a), hex(g), hex(w)) for a, g, w in bad]}"


# -- 1. the exact rational model ----------------------------------------------------------------

@pytest.mark.parametrize("fmt", [FLOAT8_E5M2, FLOAT8_E4M3], ids=lambda f: f.tag)
@pytest.mark.parametrize("op", BINARY)
def test_8bit_binary_exhaustive(fmt, op):
    """Every pair of 8-bit patterns."""
    check_all(fmt, op, ((a, b) for a in range(256) for b in range(256)), lambda a, b: oracle.op(fmt, op, a, b))


@pytest.mark.parametrize("fmt", [FLOAT8_E5M2, FLOAT8_E4M3], ids=lambda f: f.tag)
@pytest.mark.parametrize("op", ("neg", "abs"))
def test_8bit_unary_exhaustive(fmt, op):
    check_all(fmt, op, ((a,) for a in range(256)), lambda a: oracle.op(fmt, op, a))


@pytest.mark.parametrize("fmt", [FLOAT8_E5M2, FLOAT8_E4M3], ids=lambda f: f.tag)
@pytest.mark.parametrize("int_type", ["SInt[8]", "UInt[8]", "SInt[4]", "UInt[3]", "SInt[16]", "UInt[16]", "SInt[40]"])
def test_8bit_int_conversions_exhaustive(fmt, int_type):
    kind, n = int_type[:-1].split("[")
    n, signed = int(n), kind == "SInt"
    values = range(-(1 << (n - 1)), 1 << (n - 1)) if signed else range(1 << n)
    if n > 16:
        values = int_values(n, signed, 20000, 5)
    check_all(fmt, "from_int", ((v,) for v in values), lambda v: oracle.from_int(fmt, v), int_type=int_type)
    check_all(fmt, "to_int", ((a,) for a in range(256)), lambda a: oracle.to_int(fmt, a, signed, n), int_type=int_type)


@pytest.mark.parametrize("src, dst", [(FLOAT8_E5M2, FLOAT8_E4M3), (FLOAT8_E4M3, FLOAT8_E5M2), (FLOAT8_E5M2, FLOAT16),
                                      (FLOAT8_E4M3, FLOAT16), (FLOAT8_E4M3, BFLOAT16), (FLOAT8_E5M2, Format(3, 2)),
                                      (FLOAT8_E4M3, Format(2, 1)), (FLOAT8_E4M3, FLOAT32), (FLOAT8_E5M2, FLOAT64)],
                         ids=lambda f: f.tag)
def test_8bit_convert_exhaustive(src, dst):
    check_all(src, "convert", ((a,) for a in range(256)), lambda a: oracle.convert(src, dst, a), to=dst)
    # and every 16-bit pattern down to the 8-bit format
    check_all(FLOAT16, "convert", ((a,) for a in range(1 << 16)), lambda a: oracle.convert(FLOAT16, src, a), to=src)


@pytest.mark.parametrize("fmt", [FLOAT16, BFLOAT16, Format(3, 4), Format(6, 9), Format(2, 3), Format(7, 20), FLOAT32, FLOAT64],
                         ids=lambda f: f.tag)
@pytest.mark.parametrize("op", BINARY)
def test_exact_model_corners_and_random(fmt, op):
    check_all(fmt, op, pairs(fmt, 4000, 11), lambda a, b: oracle.op(fmt, op, a, b))


@pytest.mark.parametrize("fmt", [FLOAT16, BFLOAT16, Format(3, 4), Format(11, 52), FLOAT32], ids=lambda f: f.tag)
def test_exact_model_unary_and_int(fmt):
    cs = corners(fmt) + [random_pattern(fmt, random.Random(i)) for i in range(2000)]
    for op in ("neg", "abs"):
        check_all(fmt, op, ((a,) for a in cs), lambda a: oracle.op(fmt, op, a))
    for int_type in ("SInt[8]", "UInt[8]", "SInt[16]", "UInt[16]", "SInt[32]", "UInt[32]", "SInt[64]", "UInt[64]", "UInt[1]"):
        kind, n = int_type[:-1].split("[")
        n, signed = int(n), kind == "SInt"
        check_all(fmt, "to_int", ((a,) for a in cs), lambda a: oracle.to_int(fmt, a, signed, n), int_type=int_type)
        check_all(fmt, "from_int", ((v,) for v in int_values(n, signed, 1500, 3)), lambda v: oracle.from_int(fmt, v),
                  int_type=int_type)
    for dst in (FLOAT16, BFLOAT16, FLOAT32, FLOAT64, Format(3, 4), Format(2, 2), Format(6, 9)):
        check_all(fmt, "convert", ((a,) for a in cs), lambda a: oracle.convert(fmt, dst, a), to=dst)


def test_documented_special_cases():
    f = FLOAT16
    one, inf, nan = 0x3C00, f.inf, f.qnan
    assert python_op(f, "add", inf, inf | f.sign_mask) == nan
    assert python_op(f, "mul", 0, inf) == nan and python_op(f, "div", 0, 0) == nan and python_op(f, "div", inf, inf) == nan
    assert python_op(f, "div", one, 0) == inf and python_op(f, "div", one | f.sign_mask, 0) == inf | f.sign_mask
    assert python_op(f, "add", f.sign_mask, f.sign_mask) == f.sign_mask          # -0 + -0 = -0
    assert python_op(f, "add", 0, f.sign_mask) == 0                              # +0 + -0 = +0
    assert python_op(f, "sub", one, one) == 0
    assert python_op(f, "min", 0, f.sign_mask) == f.sign_mask and python_op(f, "max", f.sign_mask, 0) == 0
    assert python_op(f, "min", one, nan) == nan and python_op(f, "neg", nan) == nan and python_op(f, "abs", nan | f.sign_mask) == nan
    assert python_op(f, "eq", 0, f.sign_mask) == 1 and python_op(f, "eq", nan, nan) == 0 and python_op(f, "ne", nan, nan) == 1
    assert python_op(f, "to_int", nan, int_type="SInt[8]") == 0 and python_op(f, "to_int", inf, int_type="SInt[8]") == 127
    assert python_op(f, "to_int", 0xDA40, int_type="SInt[8]") == -128                # -200.0 saturates
    assert python_op(f, "to_int", 0xBC00, int_type="UInt[8]") == 0                   # -1.0 saturates at 0
    assert python_op(f, "from_int", 65520, int_type="UInt[32]") == inf               # rounds up to infinity
    with pytest.raises(ValueError):
        Format(1, 4)


# -- 2. NumPy ------------------------------------------------------------------------------------

def np_bits(fmt: Format, values) -> list[int]:
    """Bit patterns of NumPy floats, every NaN canonical."""
    ftype, utype = NP_TYPES[fmt]
    arr = np.asarray(values, dtype=ftype)
    bits = arr.view(utype).astype(object)
    return [fmt.qnan if np.isnan(v) else int(b) for v, b in zip(arr, bits)]


def np_vals(fmt: Format, patterns):
    ftype, utype = NP_TYPES[fmt]
    return np.array(patterns, dtype=utype).view(ftype)


NP_BINARY = {"add": np.add, "sub": np.subtract, "mul": np.multiply, "div": np.divide}
NP_COMPARE = {"lt": np.less, "le": np.less_equal, "eq": np.equal, "ne": np.not_equal, "gt": np.greater, "ge": np.greater_equal}


@pytest.mark.parametrize("fmt", [FLOAT16, FLOAT32, FLOAT64], ids=lambda f: f.tag)
@pytest.mark.parametrize("op", list(NP_BINARY) + list(NP_COMPARE))
def test_numpy_binary(fmt, op):
    cases = pairs(fmt, 20000, 21)
    x = np_vals(fmt, [a for a, _ in cases])
    y = np_vals(fmt, [b for _, b in cases])
    with np.errstate(all="ignore"):
        if op in NP_BINARY:
            want = np_bits(fmt, NP_BINARY[op](x, y))
        else:
            want = [int(v) for v in NP_COMPARE[op](x, y)]
    bad = [(a, b, python_op(fmt, op, a, b), w) for (a, b), w in zip(cases, want) if python_op(fmt, op, a, b) != w]
    assert not bad, [tuple(hex(v) for v in t) for t in bad[:5]]


@pytest.mark.parametrize("fmt", [FLOAT16, FLOAT32, FLOAT64], ids=lambda f: f.tag)
def test_numpy_conversions(fmt):
    ftype, _ = NP_TYPES[fmt]
    rng = random.Random(8)
    pats = corners(fmt) + [random_pattern(fmt, rng) for _ in range(10000)]
    x = np_vals(fmt, pats)
    for dst in (FLOAT16, FLOAT32, FLOAT64):                                        # float -> float
        want = np_bits(dst, x.astype(NP_TYPES[dst][0]))
        got = [python_op(fmt, "convert", a, to=dst) for a in pats]
        assert got == want, (fmt, dst)
    for n, signed in ((8, True), (8, False), (16, True), (32, True), (32, False), (64, True)):   # float -> int
        lo, hi = (-(1 << (n - 1)), (1 << (n - 1)) - 1) if signed else (0, (1 << n) - 1)
        int_type = f"{'SInt' if signed else 'UInt'}[{n}]"
        for a, v in zip(pats, x.astype(np.float64)):
            want = 0 if np.isnan(v) else (hi if v > 0 and np.isinf(v) else lo if np.isinf(v) else max(lo, min(hi, int(v))))
            assert python_op(fmt, "to_int", a, int_type=int_type) == want, (hex(a), int_type)
    for n, signed in ((8, True), (16, False), (32, True), (32, False), (64, True), (64, False)):  # int -> float
        if fmt == FLOAT16 and n > 32:
            continue                                                               # NumPy rounds twice there
        int_type = f"{'SInt' if signed else 'UInt'}[{n}]"
        vals = int_values(n, signed, 5000, 4)
        arr = np.array(vals, dtype=np.int64 if signed else np.uint64)
        want = np_bits(fmt, arr.astype(ftype))
        assert [python_op(fmt, "from_int", v, int_type=int_type) for v in vals] == want, (fmt, int_type)


# -- 3. through the compiler ---------------------------------------------------------------------

HW_FORMATS = [FLOAT16, FLOAT32]
HW_OPS = [(op, None, None) for op in ("add", "sub", "mul", "div", "neg", "abs", "lt", "le", "eq", "ne", "gt", "ge", "min", "max")]
HW_OPS += [("from_int", t, None) for t in ("SInt[16]", "UInt[8]", "SInt[40]")]
HW_OPS += [("to_int", t, None) for t in ("SInt[16]", "UInt[8]", "SInt[40]")]


def hw_inputs(fmt: Format, op: str, int_type, count: int = 300) -> list[tuple[int, ...]]:
    if op == "from_int":
        kind, n = int_type[:-1].split("[")
        return [(v,) for v in int_values(int(n), kind == "SInt", count, 2)]
    pats = [(a, b) for a, b in pairs(fmt, count, 6)]
    unary = op in ("neg", "abs", "sqrt", "to_int", "convert")
    return [(a,) for a, _ in pats] if unary else pats


def build(fmt, op, int_type, to, tmp_path):
    """Write, compile and check against Python the IR of one generated function; returns the pieces."""
    source, name = function_source(fmt, op, int_type, to)
    path = tmp_path / f"{name}.py"
    path.write_text(source)
    graph, compiler = compile_file(path, name)
    assert not graph.warnings, graph.warnings
    fn = getattr(compiler.module, name)
    inputs = hw_inputs(fmt, op, int_type)
    expected = golden_outputs(fn, graph, inputs)
    assert [(python_op(fmt, op, *args, int_type=int_type, to=to),) for args in inputs] == expected
    for args, exp in zip(inputs, expected):
        got = graph.interpret(*args)
        assert (got if isinstance(got, tuple) else (got,)) == exp, (op, args, got, exp)
    return graph, fn, inputs


def param_ids(p):
    return p.tag if isinstance(p, Format) else str(p)


@needs_sim
@pytest.mark.parametrize("fmt", HW_FORMATS, ids=lambda f: f.tag)
@pytest.mark.parametrize("op, int_type, to", HW_OPS, ids=lambda p: str(p))
def test_hardware_ir_and_rtl(tmp_path, fmt, op, int_type, to):
    """Python = IR = Verilator RTL (lint clean) on corner and random vectors."""
    graph, fn, inputs = build(fmt, op, int_type, to, tmp_path)
    write_design(tmp_path, graph, fn, inputs)
    check_rtl(tmp_path, graph.name)


@needs_sim
@pytest.mark.parametrize("src, dst", [(FLOAT16, FLOAT32), (FLOAT32, FLOAT16), (FLOAT32, BFLOAT16), (FLOAT32, FLOAT64),
                                      (FLOAT64, FLOAT32), (FLOAT16, FLOAT8_E5M2), (FLOAT8_E5M2, FLOAT16)], ids=lambda f: f.tag)
def test_hardware_convert(tmp_path, src, dst):
    graph, fn, inputs = build(src, "convert", None, dst, tmp_path)
    write_design(tmp_path, graph, fn, inputs)
    check_rtl(tmp_path, graph.name)


@needs_sim
@pytest.mark.parametrize("fmt", [FLOAT8_E5M2, BFLOAT16, FLOAT64, Format(3, 4)], ids=lambda f: f.tag)
@pytest.mark.parametrize("op", ["add", "mul", "div", "min"])
def test_hardware_other_formats(tmp_path, fmt, op):
    graph, fn, inputs = build(fmt, op, None, None, tmp_path)
    write_design(tmp_path, graph, fn, inputs)
    check_rtl(tmp_path, graph.name)


_YOSYS_UNAVAILABLE = yosys_netlist.available("xc6s")
NETLIST_CASES = [(FLOAT16, "add", None), (FLOAT16, "mul", None), (FLOAT16, "div", None), (FLOAT16, "lt", None),
                 (FLOAT16, "from_int", "SInt[16]"), (FLOAT16, "to_int", "SInt[16]"), (FLOAT32, "add", None),
                 (FLOAT32, "mul", None), (FLOAT32, "div", None), (FLOAT32, "min", None)]


@pytest.mark.skipif(_YOSYS_UNAVAILABLE is not None, reason=str(_YOSYS_UNAVAILABLE))
@pytest.mark.parametrize("family", ["xc6s", "ice40up", "ecp5"])
@pytest.mark.parametrize("fmt, op, int_type", NETLIST_CASES, ids=lambda p: param_ids(p))
def test_yosys_netlist_matches_python(tmp_path, request, family, fmt, op, int_type):
    """The circuit Yosys maps onto `family`'s primitives, simulated with that family's cell models."""
    if (family, fmt, op) == ("ice40up", FLOAT32, "div"):
        # YoWASP Yosys 0.71 `synth_ice40 -dsp` dies with "wasm trap: call stack exhausted" on the 27-stage
        # restoring divider: a tool crash, not a miscompile (xc6s and ecp5 pass; Verilator RTL passes).
        request.applymarker(pytest.mark.xfail(reason="Yosys wasm stack exhaustion on synth_ice40 -dsp", strict=True))
    graph, fn, inputs = build(fmt, op, int_type, None, tmp_path)
    inputs = inputs[:200]
    name = graph.name
    (tmp_path / f"{name}.v").write_text(emit_verilog(graph))
    (tmp_path / f"{name}_vectors.hex").write_text(vector_file(graph, inputs, golden_outputs(fn, graph, inputs)))
    (tmp_path / f"tb_{name}.v").write_text(emit_testbench(graph, len(inputs), f"{name}_vectors.hex"))
    result = yosys_netlist.netlist_check(tmp_path, f"{name}.v", name, f"tb_{name}.v", family)
    assert result.ok, result.summary
