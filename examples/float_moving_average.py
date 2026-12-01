# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""Floating point in a stream: an exponential moving average of a Float32 stream.

Each output depends on the previous one through a subtraction, a product and an addition, which take longer than one
clock cycle: the compiler gives each element as many cycles as the update needs (from its timing model) and the
stream's valid/ready handshake paces the input. The Python generator is the golden model.

    python -m siliconize examples/float_moving_average.py --board <board> --sim
"""

from siliconize import Float32, Stream


def moving_average(xs: Stream[Float32]) -> Stream[Float32]:
    y = Float32(0.0)
    for x in xs:
        y = y + (x - y) * 0.25
        yield y


if __name__ == "__main__":
    print([float(v) for v in moving_average(Float32(v) for v in (4.0, 8.0, 8.0, 0.0))])
