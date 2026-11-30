# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""Fixed-point radix-2 FFT (32 and 64 points) on scaled integers, with a 1/2 scaling per stage.

Constant-geometry decimation in frequency (Pease): every stage has the same wiring. Butterfly i
reads x[i] and x[i + N/2] and writes y[2i] and y[2i + 1]:

    y[2i]     = (a + b) / 2
    y[2i + 1] = (a - b) * W / 2        W = exp(-2j*pi*e/N),  e = (i >> s) << s   (stage s = 0 .. log2 N - 1)

After log2(N) stages the result is X[k] / N in bit-reversed order, which the last line undoes with
a constant permutation. Because the wiring never changes, the stages are also one hardware loop.

Number format: inputs are SInt[12] (re and im), twiddles are Q1.14 integers (cos, sin times 2**14,
rounded), the product is rounded to nearest (half up) and halved in the same shift, `(v + 2**14) >> 15`,
and the sum path rounds `(a + b + 1) >> 1`. Values stay below sqrt(2) * 2**11 in magnitude (each
stage averages), so the SInt[13] wrap after each stage never changes a value for valid inputs.

Error bound (output units = 1 LSB of the SInt[13] result, which is X[k] / N): each stage adds at most
sqrt(2)/2 from rounding (0.5 per component) and at most sqrt(2) * 2**11 * sqrt(2) * 2**-15 = 0.125 from the
twiddle quantization (|dW| <= sqrt(2) * 2**-15, |a - b| / 2 <= sqrt(2) * 2**11); the stages that follow average
two errors of at most that size, so errors only add up: |X_hw[k] - X[k] / N| <= 0.832 * log2(N) LSB
(4.16 for 32 points, 5.0 for 64). Compared with `numpy.fft.fft(x) / N` in tests/test_bench_dataflow.py.
"""

import math

from siliconize import Array, SInt, share

Q = 14                                  # twiddle fraction bits


def twiddles(n):
    """TWR[s][i], TWI[s][i]: W = exp(-2j*pi*e/n) as Q1.14 integers for stage s, butterfly i."""
    stages = n.bit_length() - 1
    re = [[round(math.cos(2 * math.pi * ((i >> s) << s) / n) * (1 << Q)) for i in range(n // 2)]
          for s in range(stages)]
    im = [[-round(math.sin(2 * math.pi * ((i >> s) << s) / n) * (1 << Q)) for i in range(n // 2)]
          for s in range(stages)]
    return re, im


def bit_reversed(n):
    bits = n.bit_length() - 1
    return [int(format(i, f"0{bits}b")[::-1], 2) for i in range(n)]


TWR32, TWI32 = twiddles(32)
TWR64, TWI64 = twiddles(64)
REV32 = bit_reversed(32)
REV64 = bit_reversed(64)


def stage(xr, xi, s, n, twr, twi):
    """One constant-geometry stage on all n/2 butterflies; s may be a run-time value."""
    yr = [0] * n
    yi = [0] * n
    for i in range(n // 2):
        ar, ai = xr[i], xi[i]
        br, bi = xr[i + n // 2], xi[i + n // 2]
        dr, di = ar - br, ai - bi
        wr, wi = twr[s][i], twi[s][i]
        yr[2 * i] = SInt[13]((ar + br + 1) >> 1)
        yi[2 * i] = SInt[13]((ai + bi + 1) >> 1)
        yr[2 * i + 1] = SInt[13]((dr * wr - di * wi + (1 << (Q))) >> (Q + 1))
        yi[2 * i + 1] = SInt[13]((dr * wi + di * wr + (1 << (Q))) >> (Q + 1))
    return yr, yi


def reorder(xs, perm):
    out = []
    for k in perm:
        out.append(xs[k])
    return out


def fft32(re: Array[SInt[12], 32], im: Array[SInt[12], 32]) -> tuple[Array[SInt[13], 32], Array[SInt[13], 32]]:
    """Fully unrolled: the twiddles are constants, so most multipliers are shift-and-add networks."""
    xr, xi = list(re), list(im)
    for s in range(5):
        xr, xi = stage(xr, xi, s, 32, TWR32, TWI32)
    return reorder(xr, REV32), reorder(xi, REV32)


# The stages as a hardware loop: one stage per iteration, the twiddles come from a ROM indexed by s,
# and at most 16 multipliers are shared between the 64 products of a stage.
@share(multipliers=16)
def fft32_loop(re: Array[SInt[12], 32], im: Array[SInt[12], 32]) -> tuple[Array[SInt[13], 32], Array[SInt[13], 32]]:
    xr, xi = list(re), list(im)
    for s in range(5):
        xr, xi = stage(xr, xi, s, 32, TWR32, TWI32)
        if s == 4:
            break
    return reorder(xr, REV32), reorder(xi, REV32)


@share(multipliers=16)
def fft64_loop(re: Array[SInt[12], 64], im: Array[SInt[12], 64]) -> tuple[Array[SInt[13], 64], Array[SInt[13], 64]]:
    xr, xi = list(re), list(im)
    for s in range(6):
        xr, xi = stage(xr, xi, s, 64, TWR64, TWI64)
        if s == 5:
            break
    return reorder(xr, REV64), reorder(xi, REV64)


if __name__ == "__main__":
    print(fft32([100] * 32, [0] * 32)[0][:4])
