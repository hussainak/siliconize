# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""Floating-point test programs (tests/test_float.py)."""

import numpy as np

from siliconize import BFloat16, Float, Float16, Float32, SInt, UInt


def f_add(a: Float32, b: Float32) -> Float32:
    return a + b


def f_mul(a: Float16, b: Float16) -> Float16:
    return a * b


def f_axpy(a: Float32, x: Float32, y: Float32) -> Float32:
    return a * x + y


def f_div(a: BFloat16, b: BFloat16) -> BFloat16:
    return a / b


def f_select(a: Float16, b: Float16) -> Float16:
    return max(a, b) if a < b + 1.0 else min(a, -b)


def f_compare(a: Float32, b: Float32) -> UInt[3]:
    return UInt[3]((a < b) + 2 * (a == b) + 4 * (a != b))


def f_from_int(n: SInt[12], x: Float32) -> Float32:
    return x * n + 3


def f_to_int(x: Float32) -> SInt[8]:
    return SInt[8](x)


def f_mixed(a: Float16, b: Float32) -> Float32:
    return Float32(a) * b + a      # a is promoted to Float32 by the + as well


def f_relu(x: Float32) -> Float32:
    return Float32(x if x > 0.0 else 0.0)


def f_dot(a: Float16, b: Float16, c: Float16) -> Float16:
    acc = 0.0 * a
    for w, v in zip([0.5, -2.0, 1.25], [a, b, c]):
        acc += w * v
    return acc


def f_np(x: np.float32, y: np.float32) -> np.float32:
    return x * y - 1.0


def f_np16(x: np.float16, y: np.float16) -> np.float16:
    return abs(x) / y


def f_custom(x: Float[4, 3], y: Float[4, 3]) -> Float[4, 3]:
    return x * y + x


ALL = [f_add, f_mul, f_axpy, f_div, f_select, f_compare, f_from_int, f_to_int, f_mixed, f_relu, f_dot, f_np,
       f_np16, f_custom]
