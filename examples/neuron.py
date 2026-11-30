# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""A tiny quantized neural-network layer: 4 int8 inputs -> 2 ReLU neurons.

Shows the direction of the project: weights are ordinary Python constants,
loops are unrolled into parallel multiply-accumulate hardware, and helper
functions are inlined.  Run `python examples/neuron.py` to use it as Python.
"""

from siliconize import SInt, UInt

WEIGHTS = [
    [3, -2, 5, 1],
    [-4, 7, 0, 2],
]
BIASES = [10, -20]


def relu(x):
    return x if x > 0 else 0


def layer(x0: SInt[8], x1: SInt[8], x2: SInt[8], x3: SInt[8]) -> tuple[UInt[12], UInt[12]]:
    xs = [x0, x1, x2, x3]
    out = []
    for weights, bias in zip(WEIGHTS, BIASES):
        acc = bias
        for w, x in zip(weights, xs):
            acc += w * x
        out.append(relu(acc))
    return out[0], out[1]


if __name__ == "__main__":
    print(layer(10, -3, 7, 100))
