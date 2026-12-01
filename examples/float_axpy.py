# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""Floating point: a * x + y in IEEE single precision (Float32).

This is an ordinary Python program - run it with `python examples/float_axpy.py`. Every operation rounds to Float32
exactly as the hardware does (round to nearest, ties to even), so this Python function is the golden model.
Compile it for a board with:

    python -m siliconize examples/float_axpy.py --board <board> --sim
"""

from siliconize import Float32


def axpy(a: Float32, x: Float32, y: Float32) -> Float32:
    return a * x + y


if __name__ == "__main__":
    a, x, y = Float32(1.5), Float32(2.25), Float32(-0.1)
    print(f"axpy({float(a)}, {float(x)}, {float(y)}) = {float(axpy(a, x, y))}")
