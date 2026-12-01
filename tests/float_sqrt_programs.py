# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""Square-root and Float8E4M3FN test programs (tests/test_float8_sqrt.py)."""

import math

import numpy as np

from siliconize import Float8E4M3FN, Float16, Float32, Float64, NDArray


def f_pow_half(x: Float32) -> Float32:
    return x ** 0.5


def f_pow_half16(x: Float16, y: Float16) -> Float16:
    return x ** 0.5 + y


def f_math_sqrt(x: Float32, y: Float32) -> Float32:
    return math.sqrt(x) * y if x >= 0.0 else y       # math.sqrt raises for a negative number in Python


def f_math_sqrt_converted(x: Float16) -> Float16:
    return Float16(math.sqrt(x)) + Float16(math.sqrt(x)) if x >= 0.0 else Float16(0.0)


def f_math_sqrt64(x: Float64) -> Float64:
    return Float64(math.sqrt(x)) if x >= 0.0 else x


def f_np_sqrt(x: np.float32, y: np.float32) -> np.float32:
    return math.sqrt(x) * y if x >= 0.0 else y


def f_fn(a: Float8E4M3FN, b: Float8E4M3FN) -> Float8E4M3FN:
    return a * b + a


def f_fn_div(a: Float8E4M3FN, b: Float8E4M3FN) -> Float8E4M3FN:
    return a / b


def f_fn_promote(a: Float8E4M3FN, b: Float16) -> Float16:
    return a + b


def f_fn_convert(a: Float16, b: Float8E4M3FN) -> Float8E4M3FN:
    return Float8E4M3FN(a) - b


def f_fn_sqrt(a: Float8E4M3FN) -> Float8E4M3FN:
    return a ** 0.5


def f_fn_to_int(a: Float8E4M3FN) -> Float16:
    return Float16(a) + Float16(int(a))


def f_npsqrt_scalar(x: np.float32, y: np.float32) -> np.float32:
    return np.sqrt(x) + y                           # a negative x gives NaN (with a NumPy warning)


def f_npsqrt_f16(x: np.float16) -> np.float16:
    return np.sqrt(x)


def f_npsqrt_array(x: NDArray[np.float32, 4], y: NDArray[np.float32, 4]) -> NDArray[np.float32, 4]:
    return np.sqrt(x * x + y)


ALL = [f_pow_half, f_pow_half16, f_math_sqrt, f_math_sqrt_converted, f_math_sqrt64, f_np_sqrt, f_fn, f_fn_div,
       f_fn_promote, f_fn_convert, f_fn_sqrt, f_fn_to_int, f_npsqrt_scalar, f_npsqrt_f16, f_npsqrt_array]
