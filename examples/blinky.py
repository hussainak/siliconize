# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""Blink an LED: the "hello world" of FPGAs, in plain Python.

A cycle-level design is a generator: each ``yield`` is one clock cycle. The pin named ``led`` is wired to the
board's first LED by ``--board``, and ``clock_hz()`` is the board's clock, so the blink rate is the same on
every board.

    python -m siliconize examples/blinky.py --board <your-board>          # generate, lint, simulate
    python -m siliconize examples/blinky.py --board <your-board> --build  # bitstream for the board

Run it as plain Python to see the same behaviour, cycle by cycle (``siliconize.cycle.run_cycles``).
"""

from siliconize import Out, UInt, clock_hz

BLINK_HZ = 1          # on and off once per second


def blinky(led: Out[UInt[1]]):
    """Toggle the LED every half period."""
    half_period = clock_hz() // (2 * BLINK_HZ)
    n = 0
    while True:
        yield
        n += 1
        if n == half_period:
            n = 0
            led.value = 1 - led.value
