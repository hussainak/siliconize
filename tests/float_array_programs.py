# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""Programs with arrays of floats (tests/test_float_arrays.py): Array[Float...], NDArray[np.float...], lists."""

import numpy as np

from siliconize import Array, BFloat16, Float16, Float32, NDArray, UInt


def dot4(a: Array[Float32, 4], b: Array[Float32, 4]) -> Float32:
    return sum(a[i] * b[i] for i in range(4))


def dot8(a: Array[Float32, 8], b: Array[Float32, 8]) -> Float32:
    acc = Float32(0)
    for i in range(8):
        acc += a[i] * b[i]
    return acc


def scale(a: Array[BFloat16, 3], k: BFloat16) -> Array[BFloat16, 3]:
    return [x * k for x in a]


def pick(a: Array[Float32, 4], i: UInt[2]) -> Float32:
    return a[i]


def prefix(a: Array[Float16, 4]) -> Array[Float16, 4]:
    out = [Float16(0)] * 4
    acc = Float16(0)
    for i in range(4):
        acc += a[i]
        out[i] = acc
    return out


def store_at(a: Array[Float32, 4], i: UInt[2], v: Float32) -> Array[Float32, 4]:
    xs = [x for x in a]
    xs[i] = v
    return xs


def relu_list(a: Array[Float32, 4]) -> Array[Float32, 4]:
    return [Float32(x if x > 0.0 else 0.0) for x in a]


def maxes(a: Array[Float32, 4]) -> tuple[Float32, Float32, Float32]:
    return max(a), min(a), sum(a)


def np_mul_add_div(x: NDArray[np.float32, 4], y: NDArray[np.float32, 4]) -> NDArray[np.float32, 4]:
    return x * y + 1.5 - x / y


def np_half_2d(x: NDArray[np.float16, (2, 2)], y: np.float16) -> NDArray[np.float16, (2, 2)]:
    z = -x * y
    z[0, 1] = abs(x[1, 0]) + y
    return z


def np_compare(x: NDArray[np.float32, 3], y: NDArray[np.float32, 3]) -> NDArray[np.bool_, 3]:
    return x < y


def np_store_runtime(x: NDArray[np.float32, 4], i: UInt[2], v: np.float32) -> NDArray[np.float32, 4]:
    y = x.copy()
    y[i] = v
    return y


def np_read_runtime(x: NDArray[np.float32, (2, 2)], i: UInt[1]) -> NDArray[np.float32, 2]:
    return x[i]


def np_sum_builtin(x: NDArray[np.float32, 5]) -> np.float32:
    return sum(x)


def np_inplace(x: NDArray[np.float32, 3], y: NDArray[np.float32, 3]) -> NDArray[np.float32, 3]:
    z = x.copy()
    z += y
    z *= 0.5
    return z


def np_loop_dot(x: NDArray[np.float32, 4], w: NDArray[np.float32, 4]) -> np.float32:
    acc = np.float32(0)
    for i in range(4):
        acc = acc + x[i] * w[i]
    return acc


def np_zeros_and_astype(n: UInt[4]) -> NDArray[np.float32, 3]:
    z = np.zeros(3, dtype=np.float32)
    z[1] = np.float32(n)
    return z + np.array([1, 2, 3], dtype=np.float32)


WEIGHTS = np.array([0.5, -1.25, 3.0, 0.1], dtype=np.float32)


def np_global_weights(x: NDArray[np.float32, 4]) -> NDArray[np.float32, 4]:
    return x * WEIGHTS


ALL = [dot4, dot8, scale, pick, prefix, store_at, relu_list, maxes, np_mul_add_div, np_half_2d, np_compare,
       np_store_runtime, np_read_runtime, np_sum_builtin, np_inplace, np_loop_dot, np_zeros_and_astype,
       np_global_weights]
