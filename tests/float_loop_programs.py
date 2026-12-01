# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""Floating point in while loops, stream designs and cycle-level designs (M14.6): test programs."""

from siliconize import Array, Float16, Float32, In, Out, Stream, UInt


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


def list_carry(xs: Array[Float16, 3], n: UInt[3]) -> Float16:
    ys = [Float16(0.0), Float16(0.0), Float16(0.0)]
    k = 0
    while k < n and k < 3:
        ys[k] = xs[k] * 2.0
        k += 1
    return ys[0] + ys[1] + ys[2]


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
