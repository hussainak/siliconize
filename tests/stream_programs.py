# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""Stream functions (generators over Stream[T]) for the stream tests."""

from siliconize import SFixed, SInt, Stream, UInt


def running_max(xs: Stream[SInt[12]]) -> Stream[SInt[12]]:
    m = -2048
    for x in xs:
        if x > m:
            m = x
        yield m


def moving_average(xs: Stream[UInt[8]]) -> Stream[UInt[8]]:
    window = [0, 0, 0, 0]
    for x in xs:
        window = [x] + window[:3]
        yield sum(window) // 4


def running_sum(xs: Stream[SInt[8]]) -> Stream[SInt[16]]:
    acc = 0
    for x in xs:
        acc = SInt[16](acc + x)          # explicit width: wraps the same way in Python
        yield acc


def evens(xs: Stream[UInt[6]]) -> Stream[UInt[6]]:
    for x in xs:                         # a filter: zero or one output per element
        if x % 2:
            continue
        yield x


def rle_decode(runs: Stream[tuple[UInt[8], UInt[3]]]) -> Stream[UInt[8]]:
    for value, count in runs:            # bounded expansion: up to 7 outputs per element
        for i in range(7):
            if i < count:
                yield value


def pairs(xs: Stream[UInt[4]]) -> Stream[tuple[UInt[4], UInt[4], UInt[5]]]:
    prev = 0
    n = 0
    for x in xs:
        if n % 2 == 1:
            yield prev, x, prev + x      # one output per two inputs
        prev = x
        n = (n + 1) % 2
    if n:
        yield prev, 0, prev              # odd length: the last element alone


def diff_stats(xs: Stream[SInt[8]]) -> Stream[tuple[SInt[9], UInt[1]]]:
    prev = 0
    first = True
    for x in xs:
        if not first:
            d = x - prev
            yield d, d > 0
            if d == 0:
                yield 0, 0               # a second output for repeated values
        first = False
        prev = x


def count_ends(xs: Stream[UInt[3]]) -> Stream[UInt[16]]:
    n = 0
    total = 0
    for x in xs:
        n = UInt[16](n + 1)
        total = UInt[16](total + x)
    yield n                              # only at the end: the length and the sum
    yield total


def fixed_ema(xs: Stream[SFixed[2, 6]]) -> Stream[SFixed[3, 6]]:
    avg = SFixed[3, 6](0)
    for x in xs:
        avg = SFixed[3, 6](avg + (x - avg) * 0.25)   # exponential moving average
        yield avg
