# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""Programs written with NumPy types (each is valid Python that runs with real NumPy).

The hardware must compute exactly what NumPy computes: wrap-around in NumPy's result dtype,
NEP 50 promotion of Python ints, floor division/modulo/shift edge cases, ...
"""

import numpy as np

from siliconize import NDArray, SInt, UInt

W = np.array([[3, -2, 5, 1], [-4, 7, 0, 2], [1, 1, -1, -1]], dtype=np.int8)
BIAS = np.array([10, -20, 5], dtype=np.int16)
LUT = [np.int8(5), np.int8(-3), np.int8(100), np.int8(-128)]


# -- scalars: wrap-around at every width ---------------------------------------------------------
def wrap_i8(a: np.int8, b: np.int8) -> np.int8:
    return a * b + a - b


def wrap_u8(a: np.uint8, b: np.uint8) -> np.uint8:
    return a - b * a + 7


def wrap_i16(a: np.int16, b: np.int16) -> np.int16:
    return a * b - (a << 3)


def wrap_u16(a: np.uint16, b: np.uint16) -> np.uint16:
    return a * b + (b - a)


def wrap_i32(a: np.int32, b: np.int32) -> np.int32:
    return a * b + a * a


def wrap_u32(a: np.uint32, b: np.uint32) -> np.uint32:
    return a * b - b * 3


def wrap_i64(a: np.int64, b: np.int64) -> np.int64:
    return a * b + (a - b)


def wrap_u64(a: np.uint64, b: np.uint64) -> np.uint64:
    return a * b - a - 1


# -- promotion (NEP 50) ---------------------------------------------------------------------------
def promote_i8_u8(a: np.int8, b: np.uint8) -> np.int16:
    return a * b - (a + b)  # int16


def promote_u16_i8(a: np.uint16, b: np.int8) -> np.int32:
    return a * b * b


def promote_u32_i32(a: np.uint32, b: np.int32) -> np.int64:
    return a * b - a  # int64


def promote_bool_int(a: np.bool_, b: np.int8) -> np.int8:
    return a + b * a - (b & a)


def weak_python_ints(a: np.uint8, b: np.int8) -> tuple[np.uint8, np.int8, np.uint8]:
    return a + 200, b * 3 - 100, 1 - a  # Python ints take the NumPy operand's dtype


def weak_runtime_int(a: UInt[4], b: np.int8) -> np.int8:
    return b * a + a  # a (a Python int in [0, 15]) fits int8


def python_int_stays_python(a: UInt[6], b: np.int8) -> SInt[16]:
    t = a * a * 4  # Python ints: no wrap-around
    return int(b) + t


# -- division, modulo, shifts, powers ------------------------------------------------------------
def floordiv_mod(a: np.int8, b: np.int8) -> tuple[np.int8, np.int8]:
    return a // b, a % b  # NumPy: x // 0 == x % 0 == 0, -128 // -1 wraps to -128


def floordiv_mixed(a: np.uint8, b: np.int8) -> tuple[np.int16, np.int16]:
    return a // b, a % b


def divmod_const(a: np.int16) -> tuple[np.int16, np.int16, np.int16]:
    q, r = divmod(a, 7)
    return q, r, a // -3


def shifts(a: np.int8, b: np.int8) -> tuple[np.int8, np.int8]:
    return a << b, a >> b  # amounts outside [0, 8): 0 / the sign, as in NumPy


def shifts_unsigned(a: np.uint8, b: np.uint8) -> tuple[np.uint8, np.uint8]:
    return a << b, a >> b


def shifts_const(a: np.int16) -> np.int16:
    return (a << 9) ^ (a >> 3) ^ (a << 16) ^ (a >> 20)


def powers(a: np.int8) -> tuple[np.int8, np.int8, np.int8]:
    return a ** 3, a ** 0, a ** 7


# -- unary, comparisons, booleans -------------------------------------------------------------------
def unary(a: np.int8, b: np.uint8) -> tuple[np.int8, np.uint8, np.int8, np.uint8, np.int8]:
    return -a, -b, ~a, ~b, abs(a)  # -(-128) == -128, abs(-128) == -128


def compares(a: np.int8, b: np.uint8) -> tuple[np.bool_, np.bool_, np.bool_, np.bool_]:
    return a < b, a == b, a >= -3, b > 300  # exact, even against out-of-range Python ints


def bool_logic(a: np.int8, b: np.int8) -> tuple[np.bool_, np.bool_, np.bool_]:
    p, q = a > 0, b > 0
    return p + q, p * q, (p ^ q) | ~p  # np.bool_ arithmetic is logical


def chained(a: np.int8, b: np.int8, c: np.int8) -> np.bool_:
    return a < b <= c


def control(a: np.int8, b: np.int8) -> np.int8:
    if a > b and b != 0:
        r = a - b
    elif a == b:
        r = np.int8(0)
    else:
        r = b * 2
    return r if r > -100 else -r


def relu_ambiguous(a: np.int8) -> np.int8:
    return a if a > 0 else 0  # an np.int8 or a Python int: only returned, so the value is exact


def accumulate(x: NDArray[np.int8, 4]) -> np.int8:
    acc = 0
    for v in x:
        if v > 0:
            acc += v  # acc is a Python int or an int8; acc + int8 is int8 either way
    return acc


def builtins(a: np.int8, b: np.uint8) -> tuple[np.int8, np.int16, SInt[10], np.bool_]:
    return min(a, np.int8(3)), max(np.int16(a), np.int16(b)), int(a) + int(b), bool(a)


def conversions(a: np.int16) -> tuple[np.int8, np.uint8, np.bool_, np.int16, np.uint16]:
    return np.int8(a), np.uint8(a), np.bool_(a), a.astype(np.int16), np.uint16(np.int8(a))


# -- arrays -----------------------------------------------------------------------------------------
def elementwise(x: NDArray[np.int8, 4], y: NDArray[np.int8, 4]) -> NDArray[np.int8, 4]:
    return x * y + x - (y >> 1)


def broadcast(m: NDArray[np.int8, (2, 3)], v: NDArray[np.uint8, 3]) -> NDArray[np.int16, (2, 3)]:
    return m * v + 1


def array_scalar(x: NDArray[np.int16, 3], s: np.int8) -> NDArray[np.int16, 3]:
    return (x - s) * 3 // 2


def dot_i8(x: NDArray[np.int8, 4], w: NDArray[np.int8, 4]) -> np.int8:
    return np.dot(x, w)  # int8 accumulation wraps, exactly like NumPy


def matvec_const(x: NDArray[np.int8, 4]) -> NDArray[np.int16, 3]:
    return W.astype(np.int16) @ x + BIAS


def matmul_2d(a: NDArray[np.int8, (2, 3)], b: NDArray[np.int8, (3, 2)]) -> NDArray[np.int16, (2, 2)]:
    return a.astype(np.int16) @ b.astype(np.int16)


def matmul_transpose(a: NDArray[np.int8, (2, 2)]) -> NDArray[np.int8, (2, 2)]:
    return np.matmul(a, a.T)


def reductions(x: NDArray[np.int8, (2, 3)]) -> tuple[np.int64, NDArray[np.int64, 3], NDArray[np.int8, 2], np.int8]:
    return x.sum(), np.sum(x, axis=0), x.max(axis=1), np.min(x)


def sum_builtin(x: NDArray[np.int8, 4]) -> tuple[np.int8, np.int64, np.int16]:
    return sum(x), x.sum(), x.sum(dtype=np.int16)  # builtin sum wraps in int8; .sum() is int64


def saturate(x: NDArray[np.int16, 4]) -> NDArray[np.int8, 4]:
    return np.clip(x, -128, 127).astype(np.int8)


def relu_where(x: NDArray[np.int8, 4]) -> NDArray[np.int8, 4]:
    return np.where(x > 0, x, 0)


def max_min(x: NDArray[np.int8, 3], y: NDArray[np.uint8, 3]) -> tuple[NDArray[np.int16, 3], NDArray[np.int8, 3]]:
    return np.maximum(x, y), np.minimum(x, -5)


def slicing(x: NDArray[np.int8, 6]) -> NDArray[np.int8, 4]:
    m = x.reshape(2, 3)
    return np.array([m[0, 0], m[1, -1], x[::-2].sum(dtype=np.int8), m[:, 1].max()], dtype=np.int8)


def runtime_index(x: NDArray[np.int8, 4], i: UInt[2], j: np.int8) -> tuple[np.int8, np.int8]:
    return x[i], (x[j] if -4 <= j < 4 else np.int8(0))


def runtime_index_2d(m: NDArray[np.int8, (3, 2)], i: UInt[2]) -> NDArray[np.int8, 2]:
    if i < 3:
        return m[i]
    return m[0] * 0


def build_and_update(a: np.int8, b: np.int8) -> NDArray[np.int8, 4]:
    z = np.zeros(4, dtype=np.int8)
    z[0] = a
    z[1:3] = b
    z += 100  # in place, wraps in int8
    z[3] += a  # z[3] + a is an int8 scalar: stored back
    return z


def setitem_runtime(x: NDArray[np.int8, 4], i: UInt[2], v: np.int8) -> NDArray[np.int8, 4]:
    y = x.copy()
    y[i] = v
    return y


def lut_index(i: UInt[2], a: np.int8) -> np.int8:
    return LUT[i] + a


def any_all(x: NDArray[np.int8, (2, 2)]) -> tuple[np.bool_, np.bool_, NDArray[np.bool_, 2]]:
    return (x > 0).any(), np.all(x != 0), np.any(x < -5, axis=1)


def reshape_transpose(x: NDArray[np.int8, 6]) -> NDArray[np.int8, (3, 2)]:
    return x.reshape((2, 3)).T * 2


def bool_array(x: NDArray[np.int8, 4]) -> NDArray[np.bool_, 4]:
    return (x > 0) & (x < 50) | (x == -128)


def array_to_list_port(x: NDArray[np.uint8, 3]) -> tuple[np.uint8, np.uint8, np.uint8]:
    a, b, c = x
    return a + b, b - c, c * a


def helper_call(x: NDArray[np.int8, 4]) -> np.int16:
    return _scaled(x).sum(dtype=np.int16)


def _scaled(v):
    return v.astype(np.int16) * 3 - 1


def int64_mixing(a: np.int64, b: np.uint32) -> np.int64:
    return a * b + (b << 31)


ALL = [wrap_i8, wrap_u8, wrap_i16, wrap_u16, wrap_i32, wrap_u32, wrap_i64, wrap_u64,
       promote_i8_u8, promote_u16_i8, promote_u32_i32, promote_bool_int, weak_python_ints, weak_runtime_int,
       python_int_stays_python, floordiv_mod, floordiv_mixed, divmod_const, shifts, shifts_unsigned, shifts_const,
       powers, unary, compares, bool_logic, chained, control, relu_ambiguous, accumulate, builtins, conversions,
       elementwise, broadcast, array_scalar, dot_i8, matvec_const, matmul_2d, matmul_transpose, reductions,
       sum_builtin, saturate, relu_where, max_min, slicing, runtime_index, runtime_index_2d, build_and_update,
       setitem_runtime, lut_index, any_all, reshape_transpose, bool_array, array_to_list_port, helper_call,
       int64_mixing]
