# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""int8 dot product and a small int8 matrix-vector product, written with NumPy.

This is ordinary NumPy code: run it with Python and it computes with NumPy's own types.  siliconize
builds hardware that computes *exactly* the same, including NumPy's dtype rules:

* ``x.astype(np.int32)`` widens before multiplying, so the int32 accumulation never overflows;
* without it, ``np.dot`` of two int8 arrays accumulates **in int8** and wraps around, exactly as
  NumPy does (see ``dot_wrapping``).

    python -m siliconize examples/numpy_dot.py --top matvec --sim
"""

import numpy as np

from siliconize import NDArray

# 3x4 weights and biases: compile-time constants, folded into the hardware
W = np.array([[12, -7, 3, 0],
              [-128, 127, 5, -9],
              [1, 2, 4, 8]], dtype=np.int8)
B = np.array([100, -2000, 7], dtype=np.int32)


def dot(x: NDArray[np.int8, 8], w: NDArray[np.int8, 8]) -> np.int32:
    """int8 x int8 dot product with an int32 accumulator (8 multipliers + an adder tree)."""
    return np.dot(x.astype(np.int32), w.astype(np.int32))


def dot_wrapping(x: NDArray[np.int8, 4], w: NDArray[np.int8, 4]) -> np.int8:
    """np.dot of int8 arrays: NumPy accumulates in int8, so the result wraps around."""
    return np.dot(x, w)


def matvec(x: NDArray[np.int8, 4]) -> NDArray[np.int32, 3]:
    """y = W @ x + B in int32."""
    return W.astype(np.int32) @ x.astype(np.int32) + B


if __name__ == "__main__":
    x = np.array([1, -2, 3, 127], dtype=np.int8)
    print("matvec:", matvec(x))
    print("dot_wrapping:", dot_wrapping(x, x), "(exact:", int(np.dot(x.astype(np.int64), x)), ")")
