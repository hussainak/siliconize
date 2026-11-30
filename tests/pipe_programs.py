# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""Designs for automatic pipelining: deep or wide datapaths that do not meet 50 MHz on a
Spartan-6 as one combinational stage. Each is valid plain Python."""

from siliconize import Array, SInt, UInt

# An Iris-sized int8 MLP (4 -> 8 -> 3), the shape of the examples/ml designs: int8 weights and activations,
# int32-style accumulators, ReLU, and requantization of the hidden layer by multiply + shift.
W1 = [[23, -41, 77, 5], [-12, 64, -90, 33], [101, 7, -3, -58], [-77, -19, 45, 88],
      [14, 120, -66, -2], [-35, 52, 9, -127], [61, -88, 30, 47], [-5, -9, 113, 70]]
B1 = [120, -300, 45, 800, -64, 0, 310, -999]
W2 = [[31, -64, 12, 90, -7, 55, -101, 18], [-44, 27, 80, -13, 66, -92, 5, 39],
      [9, 100, -55, -31, 22, 48, 71, -120]]
B2 = [-50, 200, 7]
REQ_MUL, REQ_SHIFT = 77, 13


def mlp_iris(x: Array[SInt[8], 4]) -> tuple[SInt[16], SInt[16], SInt[16], UInt[2]]:
    hidden = []
    for w, b in zip(W1, B1):
        acc = b
        for wi, xi in zip(w, x):
            acc += wi * xi
        acc = max(acc, 0)
        hidden.append(min((acc * REQ_MUL) >> REQ_SHIFT, 127))
    logits = []
    for w, b in zip(W2, B2):
        acc = b
        for wi, hi in zip(w, hidden):
            acc += wi * hi
        logits.append(acc)
    best = 0
    if logits[1] > logits[best]:
        best = 1
    if logits[2] > logits[best]:
        best = 2
    return logits[0], logits[1], logits[2], best


def dot8(x: Array[SInt[8], 8], y: Array[SInt[8], 8]) -> SInt[19]:
    """Run-time weights: eight 8x8 multipliers and an adder tree."""
    acc = 0
    for a, b in zip(x, y):
        acc += a * b
    return acc


def div_chain(a: UInt[16], b: UInt[8], c: UInt[8]) -> tuple[UInt[16], UInt[8]]:
    """Two dependent run-time divisions (each one is an array divider)."""
    if b == 0 or c == 0:
        return 0, 0
    q = a // b
    return q // c, a % c


def poly(x: SInt[12]) -> SInt[48]:
    """Horner evaluation: a chain of dependent multiplies."""
    acc = 3
    for k in (-7, 11, 5, -2):
        acc = acc * x + k
    return acc


def mul_wide(a: SInt[32], b: SInt[32]) -> SInt[64]:
    return a * b


ALL = [mlp_iris, dot8, div_chain, poly, mul_wide]
