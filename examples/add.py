# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""Step 1: add two numbers.

This is an ordinary Python program - run it with `python examples/add.py`.
Compile it to an FPGA design with:

    python -m siliconize examples/add.py --sim --synth ice40
"""

from siliconize import UInt


def add(a: UInt[8], b: UInt[8]) -> UInt[9]:
    return a + b


if __name__ == "__main__":
    print(f"add(200, 100) = {add(200, 100)}")
