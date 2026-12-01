# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""Stream designs with a loop-carried float update that is longer than the board clock (tests/test_stream_multicycle.py)."""

from siliconize import Float16, Float32, Stream


def running_sum32(xs: Stream[Float32]) -> Stream[Float32]:
    acc = Float32(0.0)
    for x in xs:
        acc = acc + x
        yield acc


def moving_average32(xs: Stream[Float32]) -> Stream[Float32]:
    """Exponential moving average: a float register fed back through a subtraction, a product and an addition."""
    y = Float32(0.0)
    for x in xs:
        y = y + (x - y) * 0.25
        yield y


def scale_offset16(xs: Stream[Float16]) -> Stream[Float16]:
    """No recurrence: pipelines at one element per cycle."""
    for x in xs:
        yield x * 1.5 + 0.25


def weighted_sum16(xs: Stream[Float16]) -> Stream[Float16]:
    """The product of each element does not depend on the register, the sum does."""
    acc = Float16(0.0)
    for x in xs:
        acc = acc + x * 0.5
        yield acc


def weighted_sum_scaled16(xs: Stream[Float16]) -> Stream[tuple[Float16, Float16]]:
    """Also yields the scaled element itself: a yield that does not depend on the register."""
    acc = Float16(0.0)
    for x in xs:
        w = x * 0.5
        acc = acc + w
        yield acc, w
