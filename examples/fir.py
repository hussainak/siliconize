# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""A fixed-point FIR filter as a stream: one sample in, one filtered sample out, per handshake.

Samples are SFixed[1, 15] (Q1.15, [-1, 1)), the five low-pass coefficients plain floats quantized
to Q1.15.  The products and their sum are exact (30 fractional bits); only the final conversion to
the output format rounds (to nearest, ties to even), in Python and in hardware alike.

    >>> from examples.fir import fir
    >>> [float(y) for y in fir([0.5, 0.5, 0.5, 0.5, 0.5, 0.5])]
    [0.03125, 0.15625, 0.34375, 0.46875, 0.5, 0.5]

Hardware: the tap line `taps` is five 16-bit registers, the multiply-accumulate a combinational
datapath that `--clock` can pipeline; one sample per clock cycle.
"""

from siliconize import SFixed, Stream

SAMPLE = SFixed[1, 15]
COEF = SFixed[1, 15]
COEFFS = [0.0625, 0.25, 0.375, 0.25, 0.0625]   # a 5-tap binomial low-pass filter (sums to 1)


def fir(samples: Stream[SFixed[1, 15]]) -> Stream[SFixed[2, 15]]:
    taps = [0] * len(COEFFS)             # becomes SFixed[1, 15] registers with the first sample
    for x in samples:
        taps = [x] + taps[:-1]
        acc = 0
        for c, t in zip(COEFFS, taps):
            acc = acc + COEF(c) * t      # exact: 15 + 15 fractional bits
        yield SFixed[2, 15](acc)         # round to the output format


if __name__ == "__main__":
    print([float(y) for y in fir([0.5] * 6 + [-1.0] * 6)])
