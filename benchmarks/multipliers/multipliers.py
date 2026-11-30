# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""16-bit multiplier architectures, signed and unsigned, built from bit operations (no `*`).

    mul_plain_*     a * b                          (what the synthesizer maps: DSP48A1 or LUTs)
    mul_shiftadd_*  iterative shift-and-add        (a hardware loop: one adder, 16 cycles)
    mul_array_*     array multiplier               (one carry-save row per partial product, then one adder)
    mul_booth_*     radix-4 Booth                  (8 or 9 recoded partial products, balanced adder tree)
    mul_wallace_*   Wallace tree                   (3:2 carry-save compressor layers, then one adder)

All of them work on 32-bit two's complement words (`& MASK`): the product of two 16-bit values
fits in 32 bits, signed or not, so the low 32 bits are the exact product. A "carry-save adder" is
the word-level full adder `(x ^ y ^ z, majority(x, y, z) << 1)`. `n` and `signed` are parameters of
the helpers so that the tests can check the same code exhaustively at 8 bits; the 16-bit tops
below are what gets compiled.
"""

from siliconize import SInt, UInt


def mask(n):
    return (1 << (2 * n)) - 1


def partial_products(a, b, n, signed):
    """pp_i = a << i when bit i of b is set. With a signed b the top bit has weight -2**(n-1)."""
    m = mask(n)
    pps = []
    for i in range(n):
        w = ((a & m) << i) & m
        if signed and i == n - 1:
            w = (-w) & m
        pps.append(w if (b >> i) & 1 else 0)
    return pps


def csa(x, y, z, m):
    """3:2 carry-save adder on words: x + y + z == s + c (mod 2**32)."""
    return x ^ y ^ z, (((x & y) | (x & z) | (y & z)) << 1) & m


def array(a, b, n, signed):
    m = mask(n)
    s, c = 0, 0
    for pp in partial_products(a, b, n, signed):
        s, c = csa(s, c, pp, m)
    return (s + c) & m


def wallace(a, b, n, signed):
    m = mask(n)
    words = partial_products(a, b, n, signed)
    for _ in range(8):              # layers until two words are left (n = 16 needs 6); a fixed count, not a `while`
        if len(words) > 2:
            nxt = []
            for g in range(0, len(words) - 2, 3):
                s, c = csa(words[g], words[g + 1], words[g + 2], m)
                nxt.append(s)
                nxt.append(c)
            nxt += words[len(words) // 3 * 3:]
            words = nxt
    return (words[0] + words[1]) & m


def booth_products(a, b, n, signed):
    """Radix-4 Booth: digit k = b[2k-1] + b[2k] - 2*b[2k+1], in -2..2 (b[j] = sign bit for j >= n)."""
    m = mask(n)
    pps = []
    for k in range(n // 2 if signed else n // 2 + 1):
        lo = 0 if k == 0 else (b >> (2 * k - 1)) & 1
        mid = (b >> (2 * k)) & 1
        hi = (b >> (2 * k + 1)) & 1
        one = lo ^ mid
        two = (hi & (1 - mid) & (1 - lo)) | ((1 - hi) & mid & lo)
        neg = hi & (1 - (mid & lo))
        mag = ((a & m) if one else 0) | (((a & m) << 1) & m if two else 0)
        pp = ((-mag) & m) if neg else mag
        pps.append((pp << (2 * k)) & m)
    return pps


def add_tree(words, m):
    for _ in range(5):              # log2(9) rounded up
        if len(words) > 1:
            nxt = []
            for i in range(0, len(words) - 1, 2):
                nxt.append((words[i] + words[i + 1]) & m)
            if len(words) % 2:
                nxt.append(words[-1])
            words = nxt
    return words[0]


def booth(a, b, n, signed):
    return add_tree(booth_products(a, b, n, signed), mask(n))


def as_signed(x, n):
    """The low 2n bits of x as a signed number (what `SInt[2n](x)` does)."""
    return x - (1 << (2 * n)) if x >> (2 * n - 1) else x


# -- the compiled 16-bit designs ------------------------------------------------------------------
def mul_plain_u(a: UInt[16], b: UInt[16]) -> UInt[32]:
    return a * b


def mul_plain_s(a: SInt[16], b: SInt[16]) -> SInt[32]:
    return a * b


def mul_array_u(a: UInt[16], b: UInt[16]) -> UInt[32]:
    return array(a, b, 16, False)


def mul_array_s(a: SInt[16], b: SInt[16]) -> SInt[32]:
    return SInt[32](array(a, b, 16, True))


def mul_wallace_u(a: UInt[16], b: UInt[16]) -> UInt[32]:
    return wallace(a, b, 16, False)


def mul_wallace_s(a: SInt[16], b: SInt[16]) -> SInt[32]:
    return SInt[32](wallace(a, b, 16, True))


def mul_booth_u(a: UInt[16], b: UInt[16]) -> UInt[32]:
    return booth(a, b, 16, False)


def mul_booth_s(a: SInt[16], b: SInt[16]) -> SInt[32]:
    return SInt[32](booth(a, b, 16, True))


# Shift-and-add as a hardware loop (it has to sit directly in the compiled function): each cycle adds
# the shifted multiplicand when the low bit of the shifted multiplier is set.
def mul_shiftadd_u(a: UInt[16], b: UInt[16]) -> UInt[32]:
    acc, x, y = 0, a, b
    for i in range(16):
        if y & 1:
            acc = (acc + x) & 0xFFFFFFFF
        x = (x << 1) & 0xFFFFFFFF
        y >>= 1
        if i == 15:
            break
    return acc


def mul_shiftadd_s(a: SInt[16], b: SInt[16]) -> SInt[32]:
    acc, x, y = 0, a & 0xFFFFFFFF, b & 0xFFFF
    for i in range(16):
        if y & 1:
            acc = (acc - x if i == 15 else acc + x) & 0xFFFFFFFF   # the sign bit of b weighs -2**15
        x = (x << 1) & 0xFFFFFFFF
        y >>= 1
        if i == 15:
            break
    return SInt[32](acc)


if __name__ == "__main__":
    print(mul_booth_s(-1234, 4321), -1234 * 4321)
