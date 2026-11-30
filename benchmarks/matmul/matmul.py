# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""Software matrix multiplication C = A x B, int8 inputs, exact int accumulators.

Row-major arrays: `a[i*n + k]`, `b[k*n + j]`, `c[i*n + j]`. The triple loop is the textbook one; the
compiler unrolls it, so the 4x4 version is 64 multipliers in one combinational block.
"""

from siliconize import Array, SInt, share


def matmul(a, b, n):
    c = []
    for i in range(n):
        for j in range(n):
            acc = 0
            for k in range(n):
                acc += a[i * n + k] * b[k * n + j]
            c.append(acc)
    return c


def matmul4(a: Array[SInt[8], 16], b: Array[SInt[8], 16]) -> Array[SInt[18], 16]:
    return matmul(a, b, 4)


@share(multipliers=16)
def matmul8(a: Array[SInt[8], 64], b: Array[SInt[8], 64]) -> Array[SInt[19], 64]:
    return matmul(a, b, 8)


def outer_product(c, a, b, k, n):
    """c += (column k of A) x (row k of B): all n*n accumulators update in parallel."""
    out = []
    for i in range(n):
        for j in range(n):
            out.append(c[i * n + j] + a[i * n + k] * b[k * n + j])
    return out


@share(multipliers=16)
def matmul8_loop(a: Array[SInt[8], 64], b: Array[SInt[8], 64]) -> Array[SInt[19], 64]:
    """The same product with the k loop in time: one outer-product update per iteration."""
    c = [0] * 64
    for k in range(8):
        c = outer_product(c, a, b, k, 8)
        if k == 7:
            break
    return c


if __name__ == "__main__":
    print(matmul4(list(range(16)), list(range(16))))
