# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""Floating point in a loop: Newton's iteration for the square root, in Float32.

The loop runs until the step is small (or 20 steps), so the number of iterations depends on the input: the compiler
builds a state machine whose float multiplier and divider are shared by the iterations. Every operation rounds to
Float32 exactly as the hardware does, so this Python function is the golden model.

    python examples/float_newton.py
    python -m siliconize examples/float_newton.py --board <board> --sim
"""

from siliconize import Float32


def newton_sqrt(a: Float32) -> Float32:
    x = a
    y = Float32(0.0)
    n = 0
    while n < 20 and abs(x - y) > 0.001:
        y = x
        x = (x + a / x) * 0.5
        n += 1
    return x


if __name__ == "__main__":
    for v in (2.0, 10.0, 12345.0):
        print(f"newton_sqrt({v}) = {float(newton_sqrt(Float32(v)))}")
