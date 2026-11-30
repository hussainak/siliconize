# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""The neuron layer of neuron.py with an array argument and an array result.

`x: Array[SInt[8], 4]` is a plain list in Python and four 8-bit ports
(`x_0` .. `x_3`) in hardware; the result list becomes `result_0`, `result_1`.
Run `python examples/neuron_array.py` to use it as Python.
"""

from siliconize import Array, SInt, UInt

WEIGHTS = [
    [3, -2, 5, 1],
    [-4, 7, 0, 2],
]
BIASES = [10, -20]


def relu(x):
    return x if x > 0 else 0


def layer(x: Array[SInt[8], 4]) -> Array[UInt[12], 2]:
    out = []
    for weights, bias in zip(WEIGHTS, BIASES):
        acc = bias
        for w, v in zip(weights, x):
            acc += w * v
        out.append(relu(acc))
    return out


if __name__ == "__main__":
    print(layer([10, -3, 7, 100]))
