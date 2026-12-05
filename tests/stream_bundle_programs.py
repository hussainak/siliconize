# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""A program with stream functions and functions of numbers together (M16.2): one board design, the link in stream
mode.  `running_sum` has state; `rle_decode` makes up to 7 outputs per element (results do not pair with inputs);
`evens` is a filter; `add` and `gcd` (a loop) are called as streams of one element.  The hardware regression builds it
as one bundle (`python scripts/hw_regress.py --board B bundle_streams`)."""

import siliconize
from siliconize import SInt, Stream, UInt


@siliconize.hardware
def running_sum(xs: Stream[SInt[8]]) -> Stream[SInt[16]]:
    acc = 0
    for x in xs:
        acc = SInt[16](acc + x)
        yield acc


@siliconize.hardware
def rle_decode(runs: Stream[tuple[UInt[8], UInt[3]]]) -> Stream[UInt[8]]:
    for value, count in runs:
        for i in range(7):
            if i < count:
                yield value


@siliconize.hardware
def evens(xs: Stream[UInt[6]]) -> Stream[UInt[6]]:
    for x in xs:
        if x % 2:
            continue
        yield x


@siliconize.hardware
def add(a: UInt[8], b: UInt[8]) -> UInt[9]:
    return a + b


@siliconize.hardware
def gcd(a: UInt[12], b: UInt[12]) -> UInt[12]:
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
