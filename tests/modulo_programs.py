# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""Loops for software pipelining (modulo scheduling, siliconize.scheduling): each is plain Python.

Their bodies take several cycles at the clocks the tests use, while the values one iteration hands to the next
(an accumulator, a counter, a rotating window) take one: iterations can overlap.
"""

from siliconize import Array, SInt, UInt

COEF = [3, -7, 12, 5, -1, 9, -4, 2]


def dot(xs: Array[SInt[8], 16], ws: Array[SInt[8], 16], n: UInt[5]) -> SInt[20]:
    """Dot product of the first n elements: run-time indices, a multiply, an accumulator."""
    acc = 0
    for i in range(min(n, 16)):
        acc += xs[i] * ws[i]
    return acc


def fir_acc(x: Array[SInt[12], 8], n: UInt[4]) -> SInt[28]:
    """FIR-like accumulate: a rotating window of taps times a coefficient ROM indexed by the counter."""
    acc = 0
    taps = list(x)
    for i in range(n):
        acc += COEF[i % 8] * taps[0] * x[(i + 3) % 8]
        taps = taps[1:] + taps[:1]
    return acc


def ram_scan(xs: Array[UInt[8], 16], n: UInt[6]) -> UInt[32]:
    """A list in RAM read and written every iteration (a loop-carried RAM dependence: the next iteration may
    read what this one wrote), plus a multiply of the word read."""
    buf = [0] * 64
    total = 0
    for i in range(n):
        v = buf[(i * 3) % 64]
        buf[i % 64] = UInt[8](v + xs[i % 16])
        total += v * xs[(i + 5) % 16]
    return total


def until_over(xs: Array[UInt[8], 16], ws: Array[SInt[8], 16], key: UInt[8]) -> tuple[SInt[20], UInt[5]]:
    """A `break` decided by a cheap test (known in the iteration's first cycle): the loop still overlaps."""
    acc = 0
    count = 0
    for j in range(16):
        if xs[j] > key:
            break
        acc += xs[j] * ws[j]
        count += 1
    return acc, count


def mac_limit(xs: Array[SInt[8], 16], ws: Array[SInt[8], 16], limit: SInt[16]) -> tuple[SInt[20], UInt[5]]:
    """A `break` that depends on the product of this iteration: known late, so the next iteration waits for it."""
    acc = 0
    count = 0
    for j in range(16):
        p = xs[j] * ws[j] * xs[15 - j]
        if p > limit:
            break
        acc += p
        count += 1
    return acc, count


def while_dot(xs: Array[SInt[8], 16], ws: Array[SInt[8], 16], n: UInt[4]) -> SInt[20]:
    """A `while` loop with a variable trip count."""
    acc = 0
    i = 0
    while i < n:
        acc += xs[i] * ws[i] * ws[15 - i]
        i += 1
    return acc


def fib_mul(a: UInt[8], b: UInt[8], n: UInt[4]) -> UInt[16]:
    """A swap (`x, y = y, f(x, y)`): one register's next value is another register."""
    x = UInt[16](a)
    y = UInt[16](b)
    for _ in range(n):
        x, y = y, UInt[16](x * y + 1)
    return x


def two_dots(xs: Array[SInt[8], 16], ws: Array[SInt[8], 16], n: UInt[4], m: UInt[4]) -> tuple[SInt[20], SInt[20]]:
    """Two loops in sequence, each pipelined on its own (the second reads the first's result)."""
    acc = 0
    for i in range(n):
        acc += xs[i] * ws[i]
    acc2 = 0
    for j in range(m):
        acc2 += xs[15 - j] * ws[j] + (acc >> 4)
    return acc, acc2
