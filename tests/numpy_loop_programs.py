# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""NumPy integer scalars and fixed-shape arrays inside hardware (`while`) loops (M16.2).  The golden model is each
function run with real NumPy, so the loop-carried values wrap exactly where NumPy wraps them.  The hardware regression
builds `numpy_loop_mix` (`python scripts/hw_regress.py --board B numpy_loop_mix`)."""

import numpy as np

from siliconize import NDArray, UInt

W = np.array([3, -2, 5, 7], dtype=np.int8)      # module-level NumPy values are constants
K = np.int16(300)


def wrap_sum(n: np.uint8, step: np.int8) -> np.int8:
    """An int8 accumulator that wraps, a uint8 counter."""
    acc = np.int8(0)
    k = np.uint8(0)
    while k < n:
        acc = acc + step
        k = k + np.uint8(1)
    return acc


def lfsr_block(seed: NDArray[np.uint8, 4], steps: np.uint8) -> NDArray[np.uint8, 4]:
    """A uint8 array shifted and mixed in place, element by element."""
    s = seed.copy()
    i = np.uint8(0)
    while i < steps:
        t = s[0] * np.uint8(5) + s[3]
        s[0] = s[1]
        s[1] = s[2]
        s[2] = s[3]
        s[3] = t
        i = i + np.uint8(1)
    return s


def scale_rounds(x: NDArray[np.int8, 3], rounds: np.uint8) -> NDArray[np.int16, 3]:
    """Whole-array arithmetic in the loop: the array is rebuilt every trip and wraps in int16."""
    v = x.astype(np.int16)
    i = np.uint8(0)
    while i < rounds:
        v = v * np.int16(3) - np.int16(1)
        i = i + np.uint8(1)
    return v


def numpy_loop_mix(a: np.uint8, b: np.int16) -> np.int16:
    """Scalars of two dtypes in one loop (the trip count is at most 99)."""
    acc = np.int16(0)
    w = np.uint8(a % np.uint8(100))
    while w != np.uint8(0):
        acc = acc * np.int16(7) + b
        w = w - np.uint8(1)
    return acc


def aug(a: np.uint8) -> np.int8:
    x = np.int8(100)
    n = 0
    while n < 20:
        x += np.int8(a)
        x *= np.int8(3)
        n += 1
    return x


def idx(a: np.uint8, v: NDArray[np.int8, 4]) -> np.int16:
    acc = np.int16(0)
    i = 0
    while i < 4:
        acc = acc + v[i] * W[i] + K
        i += 1
    return acc


def for_range(n: UInt[4], v: NDArray[np.int8, 4]) -> NDArray[np.int8, 4]:
    r = v.copy()
    for i in range(n):
        r = r + W
    return r


def writes(a: np.uint8, v: NDArray[np.uint8, 4]) -> NDArray[np.uint8, 4]:
    r = np.zeros(4, dtype=np.uint8)
    i = 0
    while i < 4:
        r[i] = v[i] + np.uint8(a) * np.uint8(i)
        i += 1
    return r


def brk(a: np.uint8) -> np.uint8:
    x = np.uint8(1)
    k = np.uint8(0)
    while k < np.uint8(10):
        x = x * np.uint8(3)
        k = k + np.uint8(1)
        if x > a:
            break
    return x


ALL = [wrap_sum, lfsr_block, scale_rounds, numpy_loop_mix, aug, idx, for_range, writes, brk]
