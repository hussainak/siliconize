# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""Hardware functions without parameters (M16.2): the call frame carries no arguments, the answer is computed on
every call.  `collatz27` is a loop (an FSM); `answer` is a plain datapath.  The hardware regression builds them as one
bundle with a function that has parameters (`python scripts/hw_regress.py --board B bundle_noparam`)."""

import siliconize
from siliconize import UInt


@siliconize.hardware
def answer() -> UInt[8]:
    return 6 * 7


@siliconize.hardware
def collatz27() -> UInt[8]:
    """Steps of the Collatz sequence from 27 to 1 (111)."""
    n = UInt[16](27)
    steps = 0
    while n != 1:
        if n % 2 == 0:
            n = UInt[16](n // 2)
        else:
            n = UInt[16](3 * n + 1)
        steps += 1
    return steps


@siliconize.hardware
def add(a: UInt[8], b: UInt[8]) -> UInt[9]:
    return a + b
