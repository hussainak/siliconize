# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""Requantize int16 activations to int8 with saturation, written with NumPy.

``np.clip`` saturates instead of wrapping: values beyond the int8 range stick at -128 / 127.
The multiply-and-shift rescaling uses int32 so it cannot overflow; ``.astype(np.int8)`` after
the clip is then exact.  siliconize builds the same arithmetic in hardware (a multiplier, a shift and
two comparators per element) and checks it against this function run with real NumPy.

    python -m siliconize examples/numpy_saturate.py --sim
"""

import numpy as np

from siliconize import NDArray

SCALE = np.int32(77)  # y = x * 77 / 64, i.e. about 1.2x
SHIFT = 6


def requantize(x: NDArray[np.int16, 4]) -> NDArray[np.int8, 4]:
    y = (x.astype(np.int32) * SCALE) >> SHIFT
    return np.clip(y, -128, 127).astype(np.int8)


if __name__ == "__main__":
    print(requantize(np.array([-32768, -100, 50, 32767], dtype=np.int16)))
