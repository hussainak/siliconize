# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""Floating point in while loops, stream designs and cycle-level designs (M14.6): test programs."""

from siliconize import Array, Float16, Float32, In, Out, SInt, Stream, UInt


def newton_sqrt(a: Float32) -> Float32:
    """Newton's iteration for the square root: stops when the step is small or after 20 steps."""
    x = a
    y = Float32(0.0)
    n = 0
    while n < 20 and abs(x - y) > 0.001:
        y = x
        x = (x + a / x) * 0.5
        n += 1
    return x


def newton_recip(d: Float32) -> Float32:
    """1 / d without a division: x = x * (2 - d * x), until the residual is small."""
    x = Float32(0.01)
    err = Float32(1.0)
    n = 0
    while n < 30 and abs(err) > 0.0001:
        x = x * (2.0 - d * x)
        err = 1.0 - d * x
        n += 1
    return x


def accumulate_until(x: Float32, step: Float32, limit: Float32) -> Float32:
    """A float accumulator in a loop whose trip count depends on the data."""
    acc = Float32(0.0)
    v = x
    n = 0
    while v < limit and n < 100:
        acc = acc + v
        v = v + step
        n += 1
    return acc


def halvings(x: Float32) -> UInt[8]:
    """An integer result of a loop with a float condition."""
    n = 0
    while x >= 1.0 and n < 255:
        x = x * 0.5
        n = UInt[8](n + 1)
    return n


def products(a: Float16, b: Float16, c: Float16) -> Float16:
    """Several float multiplications and additions in one loop body (the multipliers are shared)."""
    acc = Float16(0.0)
    n = 0
    while n < 4:
        acc = acc + a * b + b * c + c * a
        a = a * 0.5
        n += 1
    return acc


def list_loop(xs: Array[Float32, 4], limit: Float32) -> Float32:
    acc = Float32(0.0)
    i = 0
    while i < 4 and acc < limit:
        acc = acc + xs[i]
        i += 1
    return acc


def big_list_loop(x: Float32, n: UInt[8]) -> Float32:
    """A list of 256 floats (8192 bits: a RAM on a board) written and read in data-dependent loops (M16.11): the
    registers behind the list hold every bit pattern, whatever the range analysis could prove of its elements."""
    a = [Float32(0)] * 256
    i = 0
    while i < n:
        a[i % 256] = a[(i + 1) % 256] + x
        i += 1
    s = Float32(0)
    for j in range(n):
        s = s + a[j % 256]
    return s


def list_carry(xs: Array[Float16, 3], n: UInt[3]) -> Float16:
    ys = [Float16(0.0), Float16(0.0), Float16(0.0)]
    k = 0
    while k < n and k < 3:
        ys[k] = xs[k] * 2.0
        k += 1
    return ys[0] + ys[1] + ys[2]


def compare_loop(x: Float32, y: Float32) -> UInt[8]:
    """Comparisons of every kind and a subtraction in one loop body (> >= < != run on the < <= == units)."""
    c = UInt[8](0)
    i = 0
    while i < 5 and c < 100:
        if x > y:
            c = UInt[8](c + 1)
        if x >= y:
            c = UInt[8](c + 2)
        if x < y:
            c = UInt[8](c + 4)
        if x != y:
            c = UInt[8](c + 8)
        x = x * 0.5 - y
        i += 1
    return UInt[8](c)


def convert_loop(x: Float32, k: SInt[16], n: UInt[3]) -> SInt[17]:
    """Conversions between formats and to integers in one loop body."""
    a = Float32(k)
    s = Float32(0.0)
    i = 0
    while i < n:
        s = s + Float32(Float16(x)) - Float32(Float16(a))
        a = a + 1.0
        i += 1
    return SInt[17](SInt[17](s) + SInt[17](a))


def sqrt_loop(x: Float16, n: UInt[3]) -> Float16:
    """Two square roots per iteration (one unit, a deep pipeline)."""
    i = 0
    while i < n:
        x = x ** 0.5 + (x * 0.5) ** 0.5
        i += 1
    return x


def divide_loop(x: Float16, y: Float16, n: UInt[3]) -> Float16:
    """Two divisions per iteration: they stay on the shared iterative integer dividers, not on a float unit."""
    i = 0
    while i < n:
        x = x / y + y / x
        i += 1
    return x


def float_running_sum(xs: Stream[Float16]) -> Stream[Float16]:
    acc = Float16(0.0)
    for x in xs:
        acc = acc + x
        yield acc


def scale_offset(xs: Stream[Float32]) -> Stream[Float32]:
    for x in xs:
        yield x * 1.5 + 0.25


def ema(xs: Stream[Float16]) -> Stream[Float16]:
    """Exponential moving average: a float register fed back through a multiplication."""
    y = Float16(0.0)
    for x in xs:
        y = y + (x - y) * 0.25
        if y > 100.0:
            yield y


def pulse_total(sample: In[UInt[8]], total: Out[UInt[16]]):
    """Cycle level: a float accumulator updated every clock cycle."""
    acc = Float32(0.0)
    while True:
        yield
        acc = acc + Float32(sample.value)
        total.value = UInt[16](acc)


def tree_sum(a: Float32, b: Float32, c: Float32, d: Float32, n: UInt[3]) -> Float32:
    """Four independent additions per iteration: a second adder saves too little for its area (it did with eight
    additions while the adder was longer, before M14.16)."""
    acc = Float32(0.0)
    i = 0
    while i < n:
        acc = acc + ((a + b) + (c + d))
        a = a + b
        i += 1
    return acc


def wide_sum(a: Float32, b: Float32, c: Float32, d: Float32, e: Float32, f: Float32, g: Float32, h: Float32,
             n: UInt[3]) -> Float32:
    """Sixteen independent additions per iteration: one adder is the bottleneck, two halve the iteration."""
    acc = Float32(0.0)
    i = 0
    while i < n:
        s1 = ((a + b) + (c + d)) + ((e + f) + (g + h))
        s2 = ((a + c) + (b + d)) + ((e + g) + (f + h))
        acc = acc + (s1 + s2)
        a = a + b
        i += 1
    return acc


def mixed_products(a: Float32, b: Float32, k: UInt[15], m: UInt[15], n: UInt[3]) -> Float32:
    """Two float multiplications (one unit with DSP blocks) and several integer ones in one loop."""
    x = a
    y = b
    p = UInt[15](0)
    i = 0
    while i < n:
        x = x * b
        y = y * a
        p = UInt[15](p + k * m + k * i + m * i + k * k + m * m)
        i += 1
    return x + y + Float32(p)
