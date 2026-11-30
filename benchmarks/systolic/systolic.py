# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""Output-stationary systolic array C = A x B, written PE by PE.

Every processing element (PE) `(i, j)` owns an accumulator `acc[i][j]` and two pass-through
registers: `ar` (the A value it just used, handed to PE `(i, j+1)`) and `br` (the B value, handed to
PE `(i+1, j)`). In each time step every PE does the same thing from the *previous* step's
registers:

    a_in = left neighbour's `ar`   (row i of A enters at the left edge, skewed by i steps)
    b_in = upper neighbour's `br`  (column j of B enters at the top edge, skewed by j steps)
    acc += a_in * b_in             (the MAC cell)
    ar, br = a_in, b_in            (pass the data on)

A[i][k] and B[k][j] meet in PE (i, j) at step i + j + k, so all results are ready after 3n - 2
steps. The time loop (in the helper `run`) is a hardware loop (it has a `break`), so one step is one clock cycle and
`ar`, `br`, `acc` are real registers; the PEs inside a step are an unrolled, parallel grid.
Row-major lists: `a[i*n + k]`, `b[k*n + j]`, `c[i*n + j]`.
"""

from siliconize import Array, SInt


def edge_a(a, i, t, n):
    """What row i of A feeds into the left edge at step t: A[i][t - i], zero outside the band."""
    k = t - i
    return a[i * n + k] if 0 <= k < n else 0


def edge_b(b, j, t, n):
    """What column j of B feeds into the top edge at step t: B[t - j][j]."""
    k = t - j
    return b[k * n + j] if 0 <= k < n else 0


def step(a, b, ar, br, acc, t, n):
    """One time step of the whole n x n grid: every PE reads only the previous step's registers."""
    na = [0] * (n * n)
    nb = [0] * (n * n)
    nacc = [0] * (n * n)
    for i in range(n):
        for j in range(n):
            a_in = edge_a(a, i, t, n) if j == 0 else ar[i * n + j - 1]
            b_in = edge_b(b, j, t, n) if i == 0 else br[(i - 1) * n + j]
            nacc[i * n + j] = acc[i * n + j] + a_in * b_in      # the MAC cell
            na[i * n + j] = a_in
            nb[i * n + j] = b_in
    return na, nb, nacc


def run(a, b, n):
    """The whole array: the time loop is a hardware loop (it has a `break`) inside this helper, which the
    compiled functions call as a top-level statement."""
    ar, br, acc = [0] * (n * n), [0] * (n * n), [0] * (n * n)   # per-PE registers: A passed right, B down, C
    for t in range(3 * n - 2):                                  # 3n - 2 steps
        ar, br, acc = step(a, b, ar, br, acc, t, n)
        if t == 3 * n - 3:
            break
    return acc


def systolic2(a: Array[SInt[8], 4], b: Array[SInt[8], 4]) -> Array[SInt[17], 4]:
    return run(a, b, 2)


def systolic4(a: Array[SInt[8], 16], b: Array[SInt[8], 16]) -> Array[SInt[18], 16]:
    return run(a, b, 4)


if __name__ == "__main__":
    print(systolic2([1, 2, 3, 4], [5, 6, 7, 8]))
