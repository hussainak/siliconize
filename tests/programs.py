# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""Programs exercising the supported Python subset (each is valid plain Python)."""

from siliconize import SInt, UInt

TABLE = [5, -3, 12, 0, 7]
SHIFT = 3


def add(a: UInt[8], b: UInt[8]) -> UInt[9]:
    return a + b


def sub_signed(a: UInt[8], b: UInt[8]) -> SInt[9]:
    return a - b


def mixed(a: SInt[6], b: UInt[5]) -> SInt[16]:
    return a * b - (b << 2) + (a >> 1) - ~a


def wraps(a: UInt[8], b: UInt[8]) -> UInt[8]:
    return a + b  # deliberately narrower: wraps like hardware does


def bitwise(a: SInt[7], b: UInt[6]) -> SInt[8]:
    return (a & b) ^ (a | 5) ^ (-a & 3)


def divmod_pow2(a: SInt[9]) -> SInt[9]:
    return a // 8 + a % 4 - (a >> 9)


def early_return(a: SInt[8], b: SInt[8]) -> SInt[10]:
    if a > b:
        return a - b
    elif a == b:
        return 0
    if b > 100:
        return b
    return a + b


def branches(a: UInt[6], b: UInt[6]) -> UInt[13]:
    x = a
    if a < b:
        x = b * 2
        y = 1
    else:
        y = 3
    if not (a & 1):
        x += y
    return x * y


def boolops(a: SInt[5], b: SInt[5]) -> SInt[6]:
    return (a and b) - (a or b) + (not a) + (0 < a < b)


def builtins(a: SInt[7], b: SInt[7], c: SInt[7]) -> UInt[8]:
    return abs(min(a, b, c)) + max(a, 0) - min(c, 0) // 2 * 0 + abs(max(b, -3))


def loops(a: UInt[6], b: UInt[6]) -> SInt[16]:
    acc = 0
    for i in range(len(TABLE)):
        acc += TABLE[i] * (a if i % 2 else b)
    for i, w in enumerate(TABLE):
        acc -= w + i
    for k in range(SHIFT):
        acc = acc + (a >> k)
    return acc


def _clamp(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


def inlined(a: SInt[10]) -> SInt[8]:
    return _clamp(a, -100, 100) + _clamp(a // 4, -27, 27)


Nibble = UInt[4]


def explicit_cast(a: UInt[8], b: SInt[8]) -> SInt[10]:
    low = UInt[4](a + b)
    s: SInt[9] = a + b
    return low + Nibble(b) - SInt[3](a) + s


def multi_out(a: UInt[4], b: UInt[4]) -> tuple[UInt[5], SInt[5], UInt[8]]:
    return a + b, a - b, a * b


def ternary_seq(a: UInt[3], s: UInt[1]) -> UInt[4]:
    xs = [a, a + 1] if s else [a + 2, a + 3]
    t, u = xs
    return t if t > 3 else u


def lists(a: UInt[4], b: UInt[4]) -> UInt[8]:
    vals = [a]
    vals.append(b)
    vals = vals + [a + b]
    total = 0
    for v in vals:
        total += v
    return total


def big(a: SInt[40], b: SInt[40]) -> SInt[81]:
    return a * b + a - b


ALL = [add, sub_signed, mixed, wraps, bitwise, divmod_pow2, early_return, branches, boolops,
       builtins, loops, inlined, explicit_cast, multi_out, ternary_seq, lists, big]


# -- arithmetic ------------------------------------------------------------------------

def div_const(a: SInt[10]) -> tuple[SInt[9], UInt[2], SInt[8], SInt[4], SInt[7], UInt[3], SInt[11]]:
    return a // 3, a % 3, a // -7, a % -7, a // 10, a % 6, a // -1 + a % -4 + a // -8


def div_const_unsigned(a: UInt[12]) -> tuple[UInt[9], UInt[4], UInt[3], UInt[13]]:
    return a // 10, a % 10, a // 1000, a // 7 * 7 + a % 7


def div_var(a: SInt[8], b: SInt[8]) -> tuple[SInt[9], SInt[8]]:
    return (a // b if b != 0 else 0), (a % b if b else a)


def div_var_unsigned(a: UInt[8], b: UInt[8]) -> tuple[UInt[8], UInt[8]]:
    if b == 0:
        return 0, 0
    return divmod(a, b)


def div_signs(a: SInt[8], b: SInt[5]) -> SInt[9]:
    # divisor proven positive on one path and negative on the other
    return a // b if b > 0 else (a % b - a // b if b < 0 else 0)


def div_by_expr(a: UInt[8], b: UInt[4]) -> tuple[UInt[8], UInt[4], UInt[7], SInt[9]]:
    return a // (b + 1), a % (b | 1), 100 // (b + 1), (-a) // (b + 1)


def div_and_guard(a: SInt[6], b: SInt[6]) -> UInt[1]:
    return b != 0 and a // b > 2


def div_wide(a: SInt[24], b: SInt[12]) -> tuple[SInt[25], SInt[12]]:
    if b == 0:
        return 0, 0
    return a // b, a % b


def div_min(a: SInt[8], b: SInt[2]) -> SInt[9]:
    # includes -128 // -1 == 128 (needs one more bit) and divisors -2, -1, 1
    return a // b if b else 0


def shift_var(a: SInt[6], b: UInt[3]) -> tuple[SInt[13], SInt[6], UInt[8], UInt[8]]:
    return a << b, a >> b, 1 << b, 200 >> b


def shift_guard(a: UInt[8], s: SInt[5]) -> UInt[14]:
    if 0 <= s < 6:
        return a << s
    if s < 0:
        return a >> -s
    return 0


def powers(a: SInt[5]) -> tuple[UInt[9], SInt[15], SInt[25], UInt[1], UInt[8]]:
    return a ** 2, a ** 3, a ** 5 - a ** 0, a ** 0, 2 ** (a & 7)


def sums(a: UInt[4], b: SInt[4], c: SInt[4]) -> tuple[SInt[7], SInt[9], UInt[4]]:
    return sum([a, b, c]), sum((a * b, c), 10), sum(range(5)) + sum([])


# -- indexing ------------------------------------------------------------------------

TABLE8 = [3, -1, 4, -1, 5, -9, 2, 6]
SQUARES = [k * k - 7 * k for k in range(64)]
W2 = [[1, -2, 3, 0], [4, 5, -6, 7], [0, 0, 1, 1], [-8, 9, 2, -3]]


def index_read(i: UInt[3], j: SInt[3]) -> tuple[SInt[5], SInt[5], SInt[5], SInt[5]]:
    xs = [i, j, i + j]
    return TABLE8[i], (xs[j] if -3 <= j <= 2 else 0), TABLE[min(i, 4)], TABLE8[-1 - (i & 3)]


def rom_big(i: UInt[6]) -> SInt[13]:
    return SQUARES[i]


def table_2d(i: UInt[2], j: UInt[2], x: SInt[4]) -> tuple[SInt[8], SInt[7]]:
    row = W2[i]
    return W2[i][j] * x, sum(row) + W2[j][i]


def index_early_return(i: UInt[3]) -> SInt[6]:
    if i >= 5:
        return 0
    return TABLE[i] + TABLE[-1 - i]


def index_write(i: UInt[2], v: SInt[4]) -> tuple[SInt[5], SInt[5], SInt[5], SInt[6]]:
    xs = [0, 1, 2, 3]
    xs[i] = v
    xs[3 - i] += 1
    xs[-1] -= v
    return xs[0], xs[1], xs[2], xs[3]


def nested_write(i: UInt[1], j: UInt[2], v: UInt[4]) -> SInt[10]:
    m = [[0] * 3, [1, 2, 3]]
    m[i][j % 3] = v
    m[1 - i][0] += v
    m[0][2] = m[1][j % 3] - 1
    return sum(m[0]) * 2 + sum(m[1]) - m[i][0]


def histogram(a: UInt[4], b: UInt[4], c: UInt[4]) -> tuple[UInt[2], UInt[2], UInt[2], UInt[2]]:
    counts = [0] * 4
    for x in (a, b, c):
        counts[x & 3] += 1
    return counts[0], counts[1], counts[2], counts[3]


def slicing(a: UInt[4], b: UInt[4]) -> UInt[10]:
    xs = [a, b, a + b, a * b, 7]
    ys = xs[1:4]
    zs = xs[::-1]
    t = TABLE[1:3] + list(TABLE[:1])
    t[0] = a
    return sum(ys) + zs[0] - zs[-1] + len(xs[::2]) + sum(t) + sum(xs[-2:0:-2])


def sort4(a: UInt[4], b: UInt[4], c: UInt[4], d: UInt[4]) -> tuple[UInt[4], UInt[4], UInt[4], UInt[4]]:
    xs = [a, b, c, d]
    for i in range(3):
        for j in range(3 - i):
            if xs[j] > xs[j + 1]:
                xs[j], xs[j + 1] = xs[j + 1], xs[j]
    return xs[0], xs[1], xs[2], xs[3]


def list_ops(a: UInt[3], i: UInt[2]) -> SInt[8]:
    xs = [a]
    xs += [1, 2]
    xs *= 2  # [a, 1, 2, a, 1, 2]
    ys = list(xs)
    ys[i] = 7  # ys is a copy: xs is unchanged
    return sum(xs) - sum(ys) + ys[i + 2]


# -- comprehensions: unrolled at compile time, variables local to the comprehension -----------

COMP_TABLE = [3, -1, 4, 1, -5]


def comprehensions(a: SInt[6], b: SInt[6]) -> SInt[20]:
    squares = [a * i for i in range(4)]
    shifted = [x + b for x in squares]
    evens = [a + i for i in range(6) if i % 2 == 0]               # filter decided at compile time
    grid = [[a * i + b * j for j in range(3)] for i in range(2)]  # nested: a 2-D list
    cross = [x * y for x in range(1, 3) for y in range(1, 3)]     # two generators in one comprehension
    weighted = sum(w * x for w, x in zip(COMP_TABLE, shifted + [b]))
    return weighted + max(evens) + sum(grid[1]) - min(x - b for x in squares) + sum(cross)


def comprehension_scope(a: UInt[4]) -> UInt[8]:
    i = 100                                  # a comprehension's variable does not leak out of it
    xs = [i + a for i in range(3)]
    total = 0
    for k, x in enumerate(x * 2 for x in xs):
        total += x * (k + 1)
    return total + (i - 100)


def comprehension_select(a: SInt[6], c: UInt[1]) -> SInt[10]:
    ys = [a if c else i for i in range(4)]    # per-element choice on run-time data: a conditional expression
    return sum(ys)


def ALL_M2():
    return [div_const, div_const_unsigned, div_var, div_var_unsigned, div_signs, div_by_expr, div_and_guard,
            div_wide, div_min, shift_var, shift_guard, powers, sums, index_read, rom_big, table_2d,
            index_early_return, index_write, nested_write, histogram, slicing, sort4, list_ops,
            comprehensions, comprehension_scope, comprehension_select]


ALL += ALL_M2()


# -- helpers that modify a list argument in place (Python passes the list object by reference) ---------

def _swap(xs, i, j):
    t = xs[i]
    xs[i] = xs[j]
    xs[j] = t


def _compare_exchange(xs, i, j):
    if xs[i] > xs[j]:
        _swap(xs, i, j)        # a nested helper call, itself modifying the caller's list


def _bump(xs, i, by):
    """Modifies the list and returns a value."""
    old = xs[i]
    xs[i] = old + by
    return old


def _grow(xs, v):
    xs.append(v)
    xs += [v + 1]


def _fix_row(m, r):
    m[r][0] = m[r][1] + 1      # modifies a list that is an element of the caller's list
    _swap(m[r], 1, 2)          # a helper modifying an element list in place


def _early(xs, i):
    if xs[i] > 5:
        xs[0] = 99
        return 1
    xs[1] += 1
    return 2


def mut_swap(a: UInt[4], b: UInt[4], c: UInt[4]) -> tuple[UInt[4], UInt[4], UInt[4]]:
    xs = [a, b, c]
    _swap(xs, 0, 2)
    _swap(xs, 1, a & 1)        # run-time index
    return xs[0], xs[1], xs[2]


def mut_network(a: UInt[4], b: UInt[4], c: UInt[4], d: UInt[4]) -> tuple[UInt[4], UInt[4], UInt[4], UInt[4]]:
    xs = [a, b, c, d]
    for i, j in ((0, 1), (2, 3), (0, 2), (1, 3), (1, 2)):
        _compare_exchange(xs, i, j)
    return xs[0], xs[1], xs[2], xs[3]


def mut_returns(a: UInt[4], b: UInt[4]) -> UInt[9]:
    xs = [a, b, 3]
    old = _bump(xs, 1, a)                  # `y = f(xs)`: modifies and returns
    new = _bump(xs, 0, old)
    return new * 4 + xs[0] + xs[1]


def mut_return_call(a: UInt[4]) -> UInt[6]:
    xs = [a, 1]
    return _bump(xs, 1, a)                 # `return f(xs)`: the modification is dropped, as in Python


def mut_append(a: UInt[3], b: UInt[3]) -> UInt[7]:
    xs = [a]
    _grow(xs, b)
    _grow(xs, a)
    return len(xs) * 8 + xs[0] + xs[1] + xs[2] + xs[3] + xs[4]


def mut_element_list(a: UInt[3], b: UInt[3], c: UInt[3]) -> tuple[UInt[5], UInt[5], UInt[5], UInt[5], UInt[5], UInt[5]]:
    m = [[a, b, c], [c, b, a]]
    _fix_row(m, 1)
    _swap(m[0], 0, 2)
    row = m[1]                             # an alias of the element: also updated
    _swap(row, 0, 1)
    return m[0][0], m[0][1], m[0][2], m[1][0], m[1][1], m[1][2]


def mut_alias(a: UInt[4], b: UInt[4]) -> tuple[UInt[4], UInt[4], UInt[4]]:
    xs = [a, b]
    ys = xs                                # the same list object: Python modifies both names
    _swap(xs, 0, 1)
    return ys[0], xs[0], ys[1]


def mut_branches(a: UInt[4], b: UInt[4], c: UInt[1]) -> tuple[UInt[5], UInt[5], UInt[5]]:
    xs = [a, b, 1]
    if c:
        _swap(xs, 0, 1)
    else:
        _bump(xs, 2, a)
    if a > b:
        _swap(xs, 1, 2)
    return xs[0], xs[1], xs[2]


def mut_early_return(a: UInt[4], b: UInt[4]) -> tuple[UInt[8], UInt[8], UInt[8]]:
    xs = [a, b]
    r = _early(xs, 1)                      # the modified list differs on the two return paths
    return xs[0], xs[1], r


def mut_unrolled_loop(a: UInt[4], b: UInt[4], c: UInt[4]) -> UInt[6]:
    xs = [a, b, c]
    for i in range(3):
        _bump(xs, i, xs[(i + 1) % 3])
    return xs[0] + xs[1] + xs[2]


def mut_temp(a: UInt[4]) -> UInt[6]:
    xs = [a, 1]
    _swap(list(xs), 0, 1)                  # a copy: xs is unchanged
    _swap(xs[:], 0, 1)
    return xs[0] * 2 + xs[1]


def ALL_MUT():
    return [mut_swap, mut_network, mut_returns, mut_return_call, mut_append, mut_element_list, mut_alias,
            mut_branches, mut_early_return, mut_unrolled_loop, mut_temp]


ALL += ALL_MUT()
