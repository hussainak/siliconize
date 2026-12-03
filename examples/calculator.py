# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""A whole program with two functions on the FPGA: type two numbers, the board adds them and finds their
greatest common divisor, Python prints the answers.

    python examples/calculator.py                                   # plain Python
    python -m siliconize run --board <your-board> examples/calculator.py
    python -m siliconize run --board <your-board> --port sim examples/calculator.py   # the simulated board

With `siliconize run`, the first call of `add` or `gcd` compiles both into one design, verifies it against
these Python functions, builds it, loads it into the FPGA's RAM and from then on every call goes to the board.
The rest of the program (input, print, the loop) stays ordinary Python.
"""

import siliconize
from siliconize import UInt


@siliconize.hardware
def add(a: UInt[8], b: UInt[8]) -> UInt[9]:
    return a + b


@siliconize.hardware
def gcd(a: UInt[8], b: UInt[8]) -> UInt[8]:
    while b != 0:
        a, b = b, a % b
    return a


def read_numbers():
    """Two whole numbers from 0 to 255 typed on one line, or None to stop."""
    while True:
        line = input("Two numbers from 0 to 255 (q quits): ").strip()
        if line.lower() in ("q", "quit", ""):
            return None
        parts = line.split()
        if len(parts) == 2 and all(p.isdigit() and int(p) <= 255 for p in parts):
            return int(parts[0]), int(parts[1])
        print("  please type two whole numbers from 0 to 255, e.g. 12 18")


def main():
    while (numbers := read_numbers()) is not None:
        a, b = numbers
        print(f"  {a} + {b} = {add(a, b)}    gcd({a}, {b}) = {gcd(a, b)}")


if __name__ == "__main__":
    main()
