# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""Greatest common divisor by repeated subtraction: a multi-cycle design.

The `while` loop becomes a small FSM that runs one iteration per clock cycle,
so the latency depends on the inputs (2 to 256 cycles here). The registers
for `a` and `b` stay 8 bits wide: the compiler proves `a - b` is positive
under `a > b`. Run `python examples/gcd.py` to use it as Python.
"""

from siliconize import UInt


def gcd(a: UInt[8], b: UInt[8]) -> UInt[8]:
    if a == 0:
        a = b
    if b == 0:
        b = a
    while a != b:
        if a > b:
            a -= b
        else:
            b -= a
    return a


if __name__ == "__main__":
    print(gcd(84, 36))
