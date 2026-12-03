# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""A program with two hardware functions of different widths, one of them a loop (an FSM): the bundle of the
hardware regression (`python scripts/hw_regress.py --board B bundle_add_gcd`; scripts/hw_regress.py builds it with
`--bundle`) and `python -m siliconize run` (tests/test_run.py)."""

import siliconize
from siliconize import UInt


@siliconize.hardware
def add(a: UInt[8], b: UInt[8]) -> UInt[9]:
    return a + b


@siliconize.hardware
def gcd(a: UInt[12], b: UInt[12]) -> UInt[12]:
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
