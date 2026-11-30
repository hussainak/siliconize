# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""Multi-cycle programs: hardware loops and array ports (each is valid plain Python)."""

from siliconize import Array, SInt, UInt

WEIGHTS = [3, -2, 5, 1]


def gcd(a: UInt[8], b: UInt[8]) -> UInt[8]:
    """Euclid by subtraction; gcd(0, b) == b."""
    if a == 0:
        a = b
    if b == 0:
        b = a
    while a != b:
        if a > b:
            a -= b
        else:
            b -= a
    return a


def isqrt(n: UInt[16]) -> UInt[8]:
    """Integer square root by binary search."""
    lo = 0
    hi = 256
    while hi - lo > 1:
        mid = (lo + hi) >> 1
        if mid * mid <= n:
            lo = mid
        else:
            hi = mid
    return lo


def popcount(x: UInt[12]) -> UInt[4]:
    """Kernighan's bit count: one iteration per set bit."""
    count = 0
    while x:
        x &= x - 1
        count += 1
    return count


def popcount_for(x: UInt[16]) -> UInt[5]:
    """Bounded variant: `for` + `break` gives the counter an exact 5-bit width."""
    count = 0
    for _ in range(16):
        if x == 0:
            break
        x &= x - 1
        count += 1
    return count


def mac(n: UInt[3], xs: Array[SInt[8], 4], ws: Array[SInt[8], 4]) -> SInt[19]:
    """Multiply-accumulate over the first n elements (cycling through the arrays)."""
    acc = 0
    for i in range(n):
        acc += xs[0] * ws[0]
        xs = [xs[1], xs[2], xs[3], xs[0]]
        ws = [ws[1], ws[2], ws[3], ws[0]]
    return acc


def collatz(n: UInt[8]) -> UInt[8]:
    """Steps to reach 1; explicit widths (the trajectory of n < 256 stays below 2**16)."""
    x = UInt[16](n)
    steps = 0
    while x > 1:
        if x % 2 == 0:
            x = x // 2
        else:
            x = UInt[16](3 * x + 1)
        steps = UInt[8](steps + 1)
    return steps


def count_to(n: UInt[6]) -> UInt[7]:
    """Bound found by widening + narrowing: i < n caps i."""
    i = 0
    total = 0
    while i < n:
        i += 1
        total = total + 1 if total < 100 else total
    return i + total


def search(xs: Array[UInt[4], 4], key: UInt[4]) -> SInt[4]:
    """Return inside a hardware loop; index of key or -1."""
    for i in range(4):
        if xs[0] == key:
            return i
        xs = [xs[1], xs[2], xs[3], xs[0]]
    return -1


def two_loops(a: UInt[6], b: UInt[4]) -> tuple[UInt[8], UInt[10]]:
    """Two sequential loops, continue, a constant inner loop (unrolled) and an early return."""
    if a == 63:
        return 1, 2
    s = 0
    for i in range(b):
        if i & 1:
            continue
        for w in WEIGHTS:
            s += w
    t = a
    k = 0
    while t > 3:
        t -= 3
        k = UInt[3](k + 1)  # explicit width: the break keeps k <= 7
        if k == 7:
            break
    return s + k, t * 10 + b


def sum_squares(n: UInt[4]) -> UInt[12]:
    """Accumulator over a variable-length range."""
    acc = 0
    for i in range(1, n + 1):
        acc += i * i
    return acc


def indexed_div(xs: Array[UInt[4], 4], n: UInt[3]) -> UInt[8]:
    """Run-time indexing and division by a run-time value inside a hardware loop."""
    s = 0
    for i in range(n):
        s += xs[i % 4] // (i + 1)
    return s


def dot(x: Array[SInt[8], 4]) -> SInt[17]:
    """Purely combinational, with an array argument."""
    acc = 0
    for w, v in zip(WEIGHTS, x):
        acc += w * v
    return acc


def scale(x: Array[UInt[4], 3], k: UInt[2]) -> tuple[Array[UInt[6], 3], UInt[7]]:
    """Array result (combinational)."""
    ys = []
    for v in x:
        ys.append(v * k)
    return ys, ys[0] + ys[1]


def prefix_sums(x: Array[UInt[3], 3]) -> Array[UInt[5], 3]:
    out = []
    acc = 0
    for v in x:
        acc += v
        out.append(acc)
    return out


# Element stores inside a hardware loop must be carried by the loop. They were silently dropped
# (found by the RISC-V benchmark): the loop kept the initial list.
def store_augassign(n: UInt[3]) -> UInt[4]:
    xs = [0, 0]
    for _ in range(n):
        xs[0] += 1
    return xs[0]


def store_variable_index(n: UInt[3], k: UInt[1]) -> UInt[8]:
    xs = [0, 0, 0]
    for i in range(n):
        xs[k] = xs[k] + i + 1
    return xs[0] * 4 + xs[1] + xs[2]


def store_2d(n: UInt[2], k: UInt[1]) -> UInt[8]:
    m = [[0, 0], [0, 0]]
    for i in range(n):
        m[k][i % 2] += i + 1
    return m[0][0] + m[0][1] * 2 + m[1][0] * 4 + m[1][1] * 8


def store_while(n: UInt[3]) -> UInt[8]:
    xs = [1, 0]
    i = 0
    while i < n:
        xs[0] += i + 1
        xs[1] += 2
        i += 1
    return xs[0] * 2 + xs[1]


def comprehension_in_loop(n: UInt[3]) -> UInt[10]:
    """A comprehension variable is local to it: `i` here must not become a loop-carried register."""
    total = 0
    for _ in range(n):
        total += sum(i * i for i in range(3))
    return total


# A helper that modifies its list argument in place, called inside a hardware loop: the loop must carry the list.
def _swap(xs, i, j):
    t = xs[i]
    xs[i] = xs[j]
    xs[j] = t


def _step(xs, i):
    xs[i] = UInt[6](xs[i] + xs[(i + 1) % 4])
    return xs[i]


def loop_helper_swap(x: Array[UInt[4], 4], n: UInt[3]) -> Array[UInt[4], 4]:
    xs = list(x)
    for i in range(n):
        _swap(xs, i % 3, 3)
    return xs


def loop_helper_while(x: Array[UInt[4], 4], n: UInt[3]) -> tuple[Array[UInt[6], 4], UInt[10]]:
    xs = [v for v in x]
    ys = xs                         # an alias made before the loop: Python changes it too
    total = 0
    i = 0
    while i < n:
        v = _step(xs, i % 4)
        total = UInt[10](total + v)
        i += 1
    return ys, total


# -- hardware loops inside helper functions (called as a top-level statement) ----------------------------

def _total(x, n):
    """`for ... break` with a run-time bound."""
    acc = 0
    for i in range(4):
        if i >= n:
            break
        acc += x[i]
    return acc


def helper_for(x: Array[UInt[4], 4], n: UInt[3]) -> UInt[7]:
    t = _total(x, n)
    return t * 2


def helper_for_inline(x: Array[UInt[4], 4], n: UInt[3]) -> UInt[7]:
    """The same function with the loop written out: the helper version must be the same FSM."""
    acc = 0
    for i in range(4):
        if i >= n:
            break
        acc += x[i]
    return acc * 2


def _countdown(v):
    while v > 1:
        v = v - 2 if v > 3 else v - 1
    return v


def helper_while_return(a: UInt[6]) -> UInt[6]:
    return _countdown(a)


def helper_two_calls(a: UInt[6], b: UInt[6]) -> UInt[7]:
    """The same helper twice (two FSM stages) and a combinational segment in between."""
    p = _countdown(a)
    q = _countdown(b + p)
    return q + p


def _fill(xs, n):
    """A procedure: modifies the caller's list in a hardware loop, returns nothing."""
    for i in range(4):
        if i >= n:
            break
        xs[i] = xs[i] + i + 1


def helper_procedure(x: Array[UInt[4], 4], n: UInt[3]) -> Array[UInt[6], 4]:
    xs = list(x)
    _fill(xs, n)
    _fill(xs, n)
    return xs


def _normalize(v, n):
    k = 0
    while v > n:
        v = v >> 1
        k += 1
    r = _countdown(k)           # a helper with a loop after the loop
    return v + r


def helper_nested(a: UInt[6], n: UInt[4]) -> UInt[8]:
    if a == 0:
        return 99               # an early return of the compiled function, before the helper's loop
    r = _normalize(a, n + 1)
    return r + 1


def _outer(x, n):
    t = _total(x, n)            # a helper with a loop calling a helper with a loop
    return _countdown(t)


def helper_calls_helper(x: Array[UInt[4], 4], n: UInt[3]) -> UInt[7]:
    return _outer(x, n)



def _mid(x, n):
    s = _total(x, n)            # a loop two calls deep...
    return s + n                # ...then this caller's own variable


def helper_caller_vars(x: Array[UInt[4], 4], n: UInt[3], m: UInt[4]) -> UInt[8]:
    """Variables of every caller (n, m, x[3]) are read after an inlined helper's loop: the loop must latch them,
    since the input ports may already hold the next call's values."""
    t = _mid(x, n)
    return t + m + x[3]


def break_last(xs: Array[SInt[8], 4]) -> Array[SInt[10], 4]:
    """A counted loop that always breaks in its last iteration, with a list updated in the loop."""
    ys = list(xs)
    for i in range(3):
        ys = [ys[1] + i, ys[2] - ys[0], ys[3], SInt[10](ys[0] + ys[1])]
        if i == 2:
            break
    return ys


def break_early_or_last(n: UInt[3], x: UInt[6]) -> UInt[9]:
    """Two breaks: a data dependent one and the certain one of the last iteration."""
    acc = x
    for i in range(4):
        acc = UInt[9](acc * 2 + i)
        if i == n:
            break
        if i == 3:
            break
    return acc


SEQUENTIAL = [break_last, break_early_or_last, gcd, isqrt, popcount, popcount_for, mac, collatz, count_to, search, two_loops, sum_squares, indexed_div,
              store_augassign, store_variable_index, store_2d, store_while, comprehension_in_loop,
              loop_helper_swap, loop_helper_while, helper_for, helper_for_inline, helper_while_return, helper_two_calls,
              helper_procedure, helper_nested, helper_calls_helper, helper_caller_vars]
COMBINATIONAL = [dot, scale, prefix_sums]
ALL = SEQUENTIAL + COMBINATIONAL
