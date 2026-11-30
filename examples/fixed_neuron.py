# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""A fixed-point neural-network layer: 4 inputs -> 2 ReLU neurons.

The weights are ordinary Python floats.  They are quantized to ``W`` with the
documented rounding (round to nearest, ties to even) - the compiler does the
same at compile time - and every multiply-accumulate is then exact: products
of SFixed[4, 4] activations and SFixed[2, 6] weights have 4 + 6 = 10
fractional bits, and the accumulator grows to whatever range analysis proves
necessary.  Only the final, explicit ``saturate(..., OUT)`` loses precision.

Run `python examples/fixed_neuron.py` to use it as plain Python.
"""

from siliconize import SFixed, UFixed, saturate

X = SFixed[4, 4]    # activations: [-8, 7.9375] in steps of 1/16
W = SFixed[2, 6]    # weights:     [-2, 1.984375] in steps of 1/64
OUT = UFixed[4, 4]  # outputs:     [0, 15.9375], saturating

WEIGHTS = [
    [0.75, -0.3, 1.2, 0.05],
    [-0.5, 0.9, 0.0, -1.1],
]
BIASES = [0.5, -0.25]


def relu(x):
    return x if x > 0 else 0


def layer(x0: X, x1: X, x2: X, x3: X) -> tuple[OUT, OUT]:
    xs = [x0, x1, x2, x3]
    out = []
    for weights, bias in zip(WEIGHTS, BIASES):
        acc = bias
        for w, x in zip(weights, xs):
            acc += W(w) * x
        out.append(saturate(relu(acc), OUT))
    return out[0], out[1]


if __name__ == "__main__":
    print(*layer(X(1.5), X(-2.25), X(0.75), X(3.0)))
