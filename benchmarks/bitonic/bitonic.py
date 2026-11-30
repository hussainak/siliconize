# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""Bitonic sorting network for UInt[16] values: sort16 and sort32, ascending.

The network is the classic one: for k = 2, 4, .., n (the size of the bitonic sequences being
merged) and j = k/2, .., 1 (the distance of the compared elements), element i is compared with
element i ^ j, ascending when bit k of i is clear and descending otherwise. A comparator is
`(lo, hi) = (min, max)`. `network(n)` lists every comparator as `(i, l, ascending)`; with constant
tables the loops unroll into a purely combinational network of n/2 * log2(n) * (log2(n) + 1) / 2
comparators (80 for n = 16, 240 for n = 32).
"""

from siliconize import Array, UInt


def network(n):
    """All comparators `(i, l, ascending)` of the n-input bitonic network, in layer order."""
    out = []
    k = 2
    while k <= n:
        j = k // 2
        while j >= 1:
            for i in range(n):
                if (i ^ j) > i:
                    out.append((i, i ^ j, (i & k) == 0))
            j //= 2
        k *= 2
    return out


NET16 = network(16)
NET32 = network(32)


def run_network(x, net):
    xs = list(x)
    for i, l, ascending in net:
        a, b = xs[i], xs[l]
        lo = a if a <= b else b          # the comparator: (min, max)
        hi = b if a <= b else a
        xs[i] = lo if ascending else hi
        xs[l] = hi if ascending else lo
    return xs


def sort16(x: Array[UInt[16], 16]) -> Array[UInt[16], 16]:
    return run_network(x, NET16)


def sort32(x: Array[UInt[16], 32]) -> Array[UInt[16], 32]:
    return run_network(x, NET32)


# The same network folded in time: one layer per loop iteration (15 layers for n = 32). Layer s
# compares element i with element i ^ DIST[s]; element i keeps the min when it is the lower element
# of its pair (bit DIST of i clear) in an ascending block (bit BLOCK of i clear), or the upper element of a
# descending one, and the max otherwise. Every comparator is evaluated by both of its elements.
DIST32 = [d for k in (2, 4, 8, 16, 32) for d in (k // 2, k // 4, k // 8, k // 16, k // 32) if d >= 1]
BLOCK32 = [k for k in (2, 4, 8, 16, 32) for d in (k // 2, k // 4, k // 8, k // 16, k // 32) if d >= 1]


def sort32_loop(x: Array[UInt[16], 32]) -> Array[UInt[16], 32]:
    xs = list(x)
    for s in range(15):
        d = DIST32[s]
        k = BLOCK32[s]
        ys = list(xs)
        for i in range(32):
            a = xs[i]
            p = (xs[i ^ 1] if d == 1 else xs[i ^ 2] if d == 2 else xs[i ^ 4] if d == 4
                 else xs[i ^ 8] if d == 8 else xs[i ^ 16])
            keep_min = ((i & d) == 0) == ((i & k) == 0)
            lo = a if a <= p else p
            hi = p if a <= p else a
            ys[i] = lo if keep_min else hi
        xs = ys
        if s == 14:
            break
    return xs


if __name__ == "__main__":
    print(sort16([5, 3, 9, 1, 15, 0, 7, 7, 2, 8, 6, 4, 12, 11, 10, 13]))
