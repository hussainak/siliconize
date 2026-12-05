# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""Loop-carried lists that become RAMs (siliconize.memory): each is valid plain Python.

Every list is at least `timing.RAM_MIN_BITS` (512 bits), so the rule picks a RAM; the loops are scheduled
(`@share` / `@schedule`) because a RAM read takes a cycle.
"""

from siliconize import Array, Float32, SInt, UInt, share


@share(multipliers=1)
def histogram(xs: Array[UInt[7], 16], n: UInt[4], k: UInt[7]) -> UInt[8]:
    """Running histogram: a run-time store h[x] += 1 (in place), and a run-time read at the end."""
    h = [0] * 128
    for i in range(n):
        h[xs[i]] += 1
    return h[k] + h[3]


@share(multipliers=1)
def ring_sum(xs: Array[UInt[6], 40], n: UInt[5], k: UInt[6]) -> UInt[16]:
    """A ring buffer read and written at run-time positions, a guarded store, two stores in one iteration (reads before stores)."""
    buf = [0] * 64
    total = 0
    for i in range(n):
        total += buf[(i + 7) % 64]
        x = UInt[10](xs[i] + buf[(i + 33) % 64])
        buf[i % 64] = x
        if xs[i] > k:
            buf[(i * 5 + 1) % 64] = UInt[10](x + 1)
    return UInt[16](total)


@share(multipliers=2)
def butterflies(a: Array[SInt[10], 64], k: UInt[3]) -> SInt[16]:
    """Stages over a whole list (constant indices, every element rewritten: double-buffered)."""
    xs = list(a)
    for s in range(k):
        ys = [0] * 64
        for i in range(32):
            p, q = xs[i], xs[i + 32]
            ys[2 * i] = SInt[12](p + q)
            ys[2 * i + 1] = SInt[12](p - q)
        xs = ys
    return SInt[16](xs[5] + xs[60] - xs[33])


@share(multipliers=1)
def shifter(a: Array[UInt[8], 80], n: UInt[3]) -> UInt[12]:
    """Partial constant-index update (the first 79 elements move, the last stays): in place, all reads first."""
    xs = list(a)
    for _ in range(n):
        for i in range(79):
            xs[i] = xs[i + 1]
    return UInt[12](xs[0] + xs[40])


@share(multipliers=1)
def small_list(xs: Array[UInt[3], 8], n: UInt[3]) -> UInt[8]:
    """Too small for a RAM (8 x 3 bits): stays registers, output unchanged by the pass."""
    h = [0] * 8
    for i in range(n):
        h[xs[i]] += 1
    return h[1] + h[2]


@share(multipliers=1)
def handoff(a: Array[UInt[8], 16], k: UInt[8], n: UInt[5], m: UInt[4]) -> UInt[16]:
    """A RAM list filled by a conditional push (xs = xs[1:] + [v]) and handed to the next loop, which makes it a RAM of its
    own: the second loop's load stage copies the first RAM word by word instead of latching all 64 words."""
    xs = [0] * 64
    for i in range(m):
        if a[i] > k:
            xs = xs[1:] + [a[i]]
    ys = list(xs)
    total = 0
    for j in range(n):
        total += ys[(j * 7) % 64]
        ys[j] = UInt[8](ys[j + 3] + 1)
    return UInt[16](total + ys[0] + ys[63])


def _pushes(a, k, n):
    xs = [0] * 64
    for t in range(n):
        if a[t % 16] > k:
            xs = xs[1:] + [a[t % 16]]
        if t == n - 1:
            break
    return xs


@share(multipliers=1)
def handoff_break(a: Array[UInt[8], 16], k: UInt[8], n: UInt[5]) -> UInt[16]:
    """The same hand-over when the pushing loop (a helper with a counted loop whose `break` is certain in its last
    iteration, as the CNN's conv) applies its last push at the exit: the exit values are `c ? word j+1 : word j`
    (the last one `c ? pushed value : word 63`), a shifted copy."""
    ys = _pushes(a, k, 64)
    total = 0
    for j in range(n):
        total += ys[(j * 7) % 64]
        ys[j] = UInt[8](ys[j + 3] + 1)
    return UInt[16](total + ys[0] + ys[63])


@share(multipliers=1)
def two_same_name(a: Array[UInt[7], 16], n: UInt[4]) -> UInt[16]:
    """Two loops, each with its own RAM named xs (256 and 128 words): the RAMs must keep separate identities."""
    xs = [0] * 256
    first = 0
    for i in range(n):
        first += xs[(a[i] + 100 * i) % 256]
        xs[(a[i] + 100 * i) % 256] = UInt[8](i + 1)
    xs = [0] * 128
    second = 0
    for i in range(n):
        second += xs[(a[i] + 1) % 128]
        xs[a[i]] = UInt[8](2 * i + 1)
    return UInt[16](first + second)


@share(multipliers=1)
def later_readers(a: Array[SInt[8], 16], n: UInt[5], k: UInt[6]) -> SInt[20]:
    """A list a loop fills (in place) and two later loops only read: by a run-time index, through a permutation of its
    words (a transposed or sliced tensor: `zs`) and by a constant index. The later loops read the RAM; no registers
    carry the list and no load stage copies it."""
    ys = [0] * 64
    for i in range(n):
        ys[i] = SInt[9](a[i % 16] * 3 + i)
    zs = []
    for j in range(64):
        zs.append(ys[(5 * j + 3) % 64])
    total = 0
    for j in range(n):
        total += zs[(j * 3 + k) % 64]
    rest = 0
    for j in range(k):
        rest += ys[j] - zs[j]
    return SInt[20](total + rest + ys[7])


@share(multipliers=1)
def float_ring(x: Float32, n: UInt[6]) -> Float32:
    """A list of 64 floats in a data-dependent `while` loop: run-time reads and a run-time store (M16.11). A float is
    an opaque 32-bit pattern, so the list is a RAM of 32-bit words like any other."""
    buf = [Float32(0)] * 64
    total = Float32(0)
    i = 0
    while i < n:
        total = total + buf[(i + 7) % 64]
        buf[i % 64] = buf[(i + 33) % 64] + x
        i += 1
    return total + buf[3]


@share(multipliers=1)
def phase_stores(a: Array[UInt[6], 16], n: UInt[4], k: UInt[6]) -> UInt[16]:
    """Two stores guarded by a phase counter (`if ph == 1`, `if ph == 2`): the compared constants are also the numbers of
    elements 1 and 2 of the list, which must not make those elements' chains differ (the loops of a float LayerNorm or
    Softmax): the list stays in place with the two stores as two writes, not rewritten as a whole every iteration."""
    buf = [0] * 64
    ph = 0
    total = 0
    for i in range(n):
        x = a[i]
        old = buf[i % 64]
        total += buf[(i + 7) % 64]
        if ph == 1:
            buf[(i * 3) % 64] = UInt[8](x + 1)
        if ph == 2:
            buf[(i * 5 + 1) % 64] = UInt[8](x + old)
        ph = 0 if ph == 2 else ph + 1
    return UInt[16](total + buf[k])


@share(multipliers=1)
def store_then_read(a: Array[UInt[6], 16], b: Array[UInt[6], 16], n: UInt[4]) -> UInt[16]:
    """A read after a store to the same list in one iteration (M16.18): the read at the stored address sees the new
    value, at another address the old one, and both happen with data-dependent addresses (the parity of b[i] picks equal or next)."""
    buf = [0] * 64
    total = 0
    for i in range(n):
        w = a[i]
        buf[w] = UInt[8](w + i + 1)
        total += buf[(w + b[i] % 2) % 64] + buf[b[i]] + buf[w] * 2
        if b[i] > 40:
            buf[(w + 1) % 64] = UInt[8](b[i] + total)
            total += buf[(w + 1 + b[i] % 2) % 64]
    return UInt[16](total + buf[3])
