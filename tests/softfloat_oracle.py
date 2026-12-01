# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""Independent exact model of binary floating point (fractions.Fraction, explicit round-to-nearest-even).

It shares no code with siliconize/softfloat.py: values are decoded to rationals, the operation is done
exactly, and `encode` rounds the exact result.  Used only by the tests."""

from __future__ import annotations

from fractions import Fraction
from math import isqrt

from siliconize.softfloat import Format

NAN = "nan"
INF = "inf"


def decode(fmt: Format, bits: int):
    """(sign, kind, value): kind 'nan' / 'inf' / 'fin'; value is the exact Fraction magnitude for 'fin'."""
    sign = bits >> (fmt.e + fmt.m)
    e = (bits >> fmt.m) & ((1 << fmt.e) - 1)
    f = bits & ((1 << fmt.m) - 1)
    if e == (1 << fmt.e) - 1:
        if fmt.fn:                                      # only exponent and mantissa all ones is NaN
            if f == (1 << fmt.m) - 1:
                return sign, NAN, None
        else:
            return sign, (NAN if f else INF), None
    if e == 0:
        return sign, "fin", Fraction(f) * Fraction(2) ** (1 - fmt.bias - fmt.m)
    return sign, "fin", Fraction((1 << fmt.m) + f) * Fraction(2) ** (e - fmt.bias - fmt.m)


def _floor_log2(x: Fraction) -> int:
    """floor(log2 x) for x > 0."""
    k = x.numerator.bit_length() - x.denominator.bit_length()
    return k if x >= Fraction(2) ** k else k - 1


def encode(fmt: Format, sign: int, x: Fraction) -> int:
    """Bits of `sign * x` rounded to nearest, ties to even (x >= 0 exact)."""
    s = sign << (fmt.e + fmt.m)
    if x == 0:
        return s
    ev = max(_floor_log2(x), 1 - fmt.bias)             # exponent of the quantum is ev - m
    scaled = x / Fraction(2) ** (ev - fmt.m)
    k = scaled.numerator // scaled.denominator
    rem = scaled - k
    if rem > Fraction(1, 2) or (rem == Fraction(1, 2) and k % 2 == 1):
        k += 1
    if k == 1 << (fmt.m + 1):                           # carry into the next binade
        k >>= 1
        ev += 1
    if k < 1 << fmt.m:                                  # subnormal (ev == 1 - bias)
        return s | k
    biased = ev + fmt.bias
    top = (1 << fmt.e) - 1
    if fmt.fn:                                          # no infinity: out of range is the NaN
        if biased > top or (biased == top and k - (1 << fmt.m) == (1 << fmt.m) - 1):
            return fmt.qnan
    elif biased >= top:
        return s | fmt.inf
    return s | (biased << fmt.m) | (k - (1 << fmt.m))


def _sval(sign: int, x: Fraction) -> Fraction:
    return -x if sign else x


def add(fmt: Format, a: int, b: int) -> int:
    sa, ka, xa = decode(fmt, a)
    sb, kb, xb = decode(fmt, b)
    if NAN in (ka, kb):
        return fmt.qnan
    if ka == INF or kb == INF:
        if ka == INF and kb == INF and sa != sb:
            return fmt.qnan
        return (sa if ka == INF else sb) << (fmt.e + fmt.m) | fmt.inf
    total = _sval(sa, xa) + _sval(sb, xb)
    if total == 0:
        return (sa & sb) << (fmt.e + fmt.m)             # x + (-x) = +0, (-0) + (-0) = -0
    return encode(fmt, 1 if total < 0 else 0, abs(total))


def sub(fmt: Format, a: int, b: int) -> int:
    return add(fmt, a, b ^ (1 << (fmt.e + fmt.m)))


def mul(fmt: Format, a: int, b: int) -> int:
    sa, ka, xa = decode(fmt, a)
    sb, kb, xb = decode(fmt, b)
    sign = sa ^ sb
    if NAN in (ka, kb) or (ka == INF and xb == 0) or (kb == INF and xa == 0):
        return fmt.qnan
    if INF in (ka, kb):
        return sign << (fmt.e + fmt.m) | fmt.inf
    return encode(fmt, sign, xa * xb)


def div(fmt: Format, a: int, b: int) -> int:
    sa, ka, xa = decode(fmt, a)
    sb, kb, xb = decode(fmt, b)
    sign = sa ^ sb
    s = sign << (fmt.e + fmt.m)
    if NAN in (ka, kb) or (ka == INF and kb == INF) or (ka == "fin" and kb == "fin" and xa == 0 and xb == 0):
        return fmt.qnan
    if ka == INF:
        return s | fmt.inf
    if kb == INF:
        return s
    if xb == 0:
        return fmt.qnan if fmt.fn else s | fmt.inf
    return encode(fmt, sign, xa / xb)


def _cmp_value(fmt: Format, bits: int):
    sign, kind, x = decode(fmt, bits)
    if kind == NAN:
        return None
    if kind == INF:
        return float("-inf") if sign else float("inf")
    return _sval(sign, x)


def compare(fmt: Format, op: str, a: int, b: int) -> int:
    x, y = _cmp_value(fmt, a), _cmp_value(fmt, b)
    if x is None or y is None:
        return 1 if op == "ne" else 0
    return int({"lt": x < y, "le": x <= y, "eq": x == y, "ne": x != y, "gt": x > y, "ge": x >= y}[op])


def minmax(fmt: Format, op: str, a: int, b: int) -> int:
    x, y = _cmp_value(fmt, a), _cmp_value(fmt, b)
    if x is None or y is None:
        return fmt.qnan
    if x == y:
        sign = fmt.sign_mask
        if x == 0:                                       # zeros of both signs: -0 is the smaller
            return (a if a & sign else b) if op == "min" else (a if not a & sign else b)
        return a
    return a if (x < y) == (op == "min") else b


def sqrt(fmt: Format, a: int) -> int:
    """Correctly rounded square root: the exact root lies between two integers at a scale far finer than the
    format, so a root that is not exact is represented by the midpoint of that interval (it is never a tie)."""
    sign, kind, x = decode(fmt, a)
    if kind == NAN or (sign and not (kind == "fin" and x == 0)):
        return fmt.qnan
    if kind == INF or x == 0:
        return a
    t = fmt.bias + fmt.m + 8
    scaled = x * 4 ** t
    r = isqrt(scaled.numerator // scaled.denominator)
    exact = scaled.denominator == 1 and r * r == scaled.numerator
    return encode(fmt, 0, Fraction(2 * r + (0 if exact else 1), 2 * 2 ** t))


def from_int(fmt: Format, value: int) -> int:
    return encode(fmt, 1 if value < 0 else 0, Fraction(abs(value)))


def to_int(fmt: Format, bits: int, signed: bool, n: int) -> int:
    lo, hi = (-(1 << (n - 1)), (1 << (n - 1)) - 1) if signed else (0, (1 << n) - 1)
    sign, kind, x = decode(fmt, bits)
    if kind == NAN:
        return 0
    if kind == INF:
        return lo if sign else hi
    t = int(x)                                           # truncation toward zero of the magnitude
    return max(lo, min(hi, -t if sign else t))


def convert(src: Format, dst: Format, bits: int) -> int:
    sign, kind, x = decode(src, bits)
    if kind == NAN:
        return dst.qnan
    if kind == INF:
        return dst.qnan if dst.fn else sign << (dst.e + dst.m) | dst.inf
    return encode(dst, sign, x)


def op(fmt: Format, name: str, *args: int) -> int:
    if name in ("add", "sub", "mul", "div"):
        return globals()[name](fmt, *args)
    if name in ("min", "max"):
        return minmax(fmt, name, *args)
    if name in ("lt", "le", "eq", "ne", "gt", "ge"):
        return compare(fmt, name, *args)
    (a,) = args
    if name == "sqrt":
        return sqrt(fmt, a)
    if decode(fmt, a)[1] == NAN:
        return fmt.qnan
    return a ^ fmt.sign_mask if name == "neg" else a & (fmt.sign_mask - 1)
