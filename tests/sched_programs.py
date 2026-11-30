# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""Designs for the scheduler (timing-aware loops, resource sharing, lanes); each is plain Python."""

from siliconize import Array, SInt, UInt, schedule, share
from siliconize.ir import csd_digits

# A 4 -> 8 -> 3 MLP with 16-bit weights (from a fixed LCG, so the file is self-contained). The compiler
# turns a product by a constant of up to 4 signed digits into adders, which leaves nothing to share; the
# generator skips such weights so that every product here stays a multiplier (a DSP block).
def _weights(seed, rows, cols, lo=-32768, hi=32767, wide=True):
    out, x = [], seed
    for _ in range(rows):
        row = []
        for _ in range(cols):
            while True:
                x = (1103515245 * x + 12345) % (1 << 31)
                w = lo + x % (hi - lo + 1)
                if not wide or len(csd_digits(w)) > 4:
                    break
            row.append(w)
        out.append(row)
    return out


W1 = _weights(1, 8, 4)
B1 = [b[0] * 4 for b in _weights(2, 8, 1, -128, 127, False)]
W2 = _weights(3, 3, 8)
B2 = [b[0] * 8 for b in _weights(4, 3, 1, -128, 127, False)]


def mlp(x: Array[SInt[8], 4]) -> Array[SInt[32], 3]:
    """MLP: ReLU hidden layer requantized to 7 bits (>> 15, saturated), linear output layer."""
    hidden = []
    for w, b in zip(W1, B1):
        acc = b
        for wi, xi in zip(w, x):
            acc += wi * xi
        h = acc >> 15 if acc > 0 else 0
        hidden.append(min(h, 127))
    out = []
    for w, b in zip(W2, B2):
        acc = b
        for wi, hi in zip(w, hidden):
            acc += wi * hi
        out.append(acc)
    return out


@share(multipliers=4)
def mlp_shared(x: Array[SInt[8], 4]) -> Array[SInt[32], 3]:
    """The same MLP with at most 4 multipliers (the decorator is a no-op in Python)."""
    return mlp(x)


COEF = [3, -7, 12, 5, -1, 9, -4, 2]


def horner(x: SInt[8], n: UInt[3]) -> SInt[24]:
    """Polynomial by Horner's rule: a long loop body (ROM, wide multiply, add, explicit wrap)."""
    acc = 0
    for i in range(n + 1):
        acc = SInt[24](acc * x + COEF[i])
    return acc


def chain(a: UInt[8], b: UInt[8], n: UInt[4]) -> UInt[16]:
    """Two chained variable multiplies per iteration plus one before the loop."""
    x = UInt[16](a * b)
    for _ in range(n):
        x = UInt[16](x * a + (x >> 8) * b + 1)
    return x


def digit_sum(x: UInt[12], base: UInt[4]) -> UInt[8]:
    """Digit sum in a run-time base: // and % by the same variable divisor in one loop body."""
    b = max(base, 2)
    s = 0
    while x:
        s += x % b
        x = x // b
    return s


def ratios(a: UInt[8], b: UInt[8], c: UInt[4], d: UInt[4]) -> tuple[UInt[8], UInt[8], UInt[8], UInt[4]]:
    """Several run-time divisions in a combinational design."""
    bb = max(b, 1)
    cc = max(c, 1)
    dd = max(d, 1)
    return a // bb, a // cc, (a + b) // (dd + 1) if a + b < 256 else 0, b % dd


def products(a: SInt[8], b: SInt[8], c: SInt[8], d: SInt[8]) -> tuple[SInt[16], SInt[17], SInt[24]]:
    """Variable x variable products, some of them chained."""
    p = a * b
    q = c * d
    return p, p + q, (a * c) * (b + 1)


@schedule(lanes=4)
def gcd_lanes(a: UInt[8], b: UInt[8]) -> UInt[8]:
    """GCD with 4 FSM lanes (decorator: a no-op in Python)."""
    if a == 0:
        a = b
    if b == 0:
        b = a
    while a != b:
        if a > b:
            a -= b
        else:
            b -= a
    return a


def wide_among_narrow(x: Array[SInt[8], 20], y: Array[SInt[8], 20], a: SInt[32], b: SInt[32]) -> tuple[SInt[24], SInt[64]]:
    """Twenty 8-bit products and one 32x32 product (4 DSP blocks): not in ALL, used by the fit test only."""
    acc = 0
    for xi, yi in zip(x, y):
        acc += xi * yi
    return acc, a * b


SEQUENTIAL = [horner, chain, digit_sum, gcd_lanes]
COMBINATIONAL = [mlp, mlp_shared, ratios, products]
ALL = SEQUENTIAL + COMBINATIONAL
