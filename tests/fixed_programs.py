# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""Fixed-point programs (each is valid plain Python; the Python run is the golden model)."""

from siliconize import SFixed, SInt, UFixed, UInt, saturate, wrap

Q = SFixed[2, 6]
COEFFS = [Q(0.3), Q(-1.7), Q(0.015625), Q(1.99)]  # quantized by Python at import time
FLOATS = [0.25, -0.375, 1.5]                      # dyadic: used exactly


def fx_add(a: SFixed[4, 4], b: UFixed[3, 2]) -> SFixed[6, 4]:
    return a + b - 0.5


def fx_mul(a: SFixed[3, 5], b: SFixed[4, 2]) -> SFixed[7, 7]:
    return a * b


def fx_round_modes(a: SFixed[5, 6]) -> tuple[SFixed[5, 2], SFixed[5, 2], SFixed[5, 2], SFixed[5, 2], SFixed[3, 0]]:
    t = SFixed[5, 2]
    return (t(a), t(a, "half_up"), t(a, rounding="floor"), t(a, rounding="trunc"),
            SFixed[3, 0](a, overflow="wrap"))


def fx_saturate(a: SFixed[6, 6]) -> tuple[SFixed[3, 2], UFixed[2, 3], SFixed[4, 1]]:
    return saturate(a, SFixed[3, 2]), saturate(a * a, UFixed[2, 3], rounding="floor"), wrap(a, SFixed[4, 1])


def fx_compare(a: SFixed[4, 4], b: UFixed[4, 2]) -> tuple[UInt[8], SFixed[5, 4], SFixed[5, 4]]:
    flags = (a < b) + 2 * (a >= 0.1) + 4 * (0.5 == a) + 8 * (-1 < a <= b) + 16 * (a != b)
    flags += 32 * (not a) + 64 * (a > -3.3) + 128 * bool(b)
    return flags, max(a, b, -2), min(abs(a), 3.25) - min(b, 1)


def fx_shift_int(a: SFixed[4, 4], n: SInt[4]) -> tuple[SFixed[4, 8], SFixed[8, 2], SInt[5], UInt[3], SInt[10], SFixed[4, 4]]:
    return (a >> 4, a << 2, int(a) + n, UInt[3](a), a.raw + n, SFixed[4, 4].from_raw(a.raw + 1))


def _relu(x):
    return x if x > 0 else 0


def fx_branches(a: SFixed[4, 3], b: SFixed[3, 4], c: UInt[1]) -> SFixed[6, 4]:
    if c:
        y = a - b
    else:
        y = a + 0.25
    if y > 6:
        return y - 6
    z = (a and b) - (a or 1.5)
    return _relu(y) + z


def fx_tables(x: SFixed[4, 4]) -> SFixed[12, 10]:
    acc = 0
    for c in COEFFS:
        acc = acc * x + c  # Horner: grows exactly
    for f in FLOATS:
        acc -= f * x
    return acc


def fx_implicit_round(a: SFixed[4, 6]) -> SFixed[5, 2]:
    return a * 3  # 6 fractional bits returned through a 2-bit port: rounded (with a warning)


def fx_int_mix(a: UFixed[2, 3], n: UInt[3]) -> tuple[UFixed[5, 3], SInt[6], UFixed[6, 4]]:
    s: UFixed[5, 3] = a * n
    return s, int(a * n) - n, a * a + n


ALL = [fx_add, fx_mul, fx_round_modes, fx_saturate, fx_compare, fx_shift_int, fx_branches, fx_tables,
       fx_implicit_round, fx_int_mix]
