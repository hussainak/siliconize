# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""SHA-256 compression function (FIPS 180-4): one 512-bit block per call, one round per clock.

`compress(msg, state)` takes the 16 message words of one block and the 8-word chaining state
and returns the new state (the state plus the 64 rounds' result, as in section 6.2.2). Padding
and chaining across blocks are host code (see `sha256_digest`). The message schedule is a
rolling 16-word window, so the loop needs no variable indexing except the round-constant ROM.
Run `python benchmarks/sha256/sha256.py` to hash "abc" as plain Python.
"""

from siliconize import Array, UInt

K = [
    0x428A2F98, 0x71374491, 0xB5C0FBCF, 0xE9B5DBA5, 0x3956C25B, 0x59F111F1, 0x923F82A4, 0xAB1C5ED5,
    0xD807AA98, 0x12835B01, 0x243185BE, 0x550C7DC3, 0x72BE5D74, 0x80DEB1FE, 0x9BDC06A7, 0xC19BF174,
    0xE49B69C1, 0xEFBE4786, 0x0FC19DC6, 0x240CA1CC, 0x2DE92C6F, 0x4A7484AA, 0x5CB0A9DC, 0x76F988DA,
    0x983E5152, 0xA831C66D, 0xB00327C8, 0xBF597FC7, 0xC6E00BF3, 0xD5A79147, 0x06CA6351, 0x14292967,
    0x27B70A85, 0x2E1B2138, 0x4D2C6DFC, 0x53380D13, 0x650A7354, 0x766A0ABB, 0x81C2C92E, 0x92722C85,
    0xA2BFE8A1, 0xA81A664B, 0xC24B8B70, 0xC76C51A3, 0xD192E819, 0xD6990624, 0xF40E3585, 0x106AA070,
    0x19A4C116, 0x1E376C08, 0x2748774C, 0x34B0BCB5, 0x391C0CB3, 0x4ED8AA4A, 0x5B9CCA4F, 0x682E6FF3,
    0x748F82EE, 0x78A5636F, 0x84C87814, 0x8CC70208, 0x90BEFFFA, 0xA4506CEB, 0xBEF9A3F7, 0xC67178F2,
]
MASK = 0xFFFFFFFF
IV = [0x6A09E667, 0xBB67AE85, 0x3C6EF372, 0xA54FF53A, 0x510E527F, 0x9B05688C, 0x1F83D9AB, 0x5BE0CD19]


def rotr(x, n):
    return ((x >> n) | (x << (32 - n))) & MASK


def compress(msg: Array[UInt[32], 16], state: Array[UInt[32], 8]) -> Array[UInt[32], 8]:
    w = list(msg)
    a, b, c, d, e, f, g, h = state
    i = 0
    while i < 64:
        s1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25)
        ch = (e & f) ^ (~e & MASK & g)
        t1 = (h + s1 + ch + K[i] + w[0]) & MASK
        s0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22)
        maj = (a & b) ^ (a & c) ^ (b & c)
        t2 = (s0 + maj) & MASK
        # next message word W[i+16]; the window shifts by one
        x, y = w[1], w[14]
        sg0 = rotr(x, 7) ^ rotr(x, 18) ^ (x >> 3)
        sg1 = rotr(y, 17) ^ rotr(y, 19) ^ (y >> 10)
        wn = (w[0] + sg0 + w[9] + sg1) & MASK
        w = w[1:] + [wn]
        h = g
        g = f
        f = e
        e = (d + t1) & MASK
        d = c
        c = b
        b = a
        a = (t1 + t2) & MASK
        i += 1
    return [(state[0] + a) & MASK, (state[1] + b) & MASK, (state[2] + c) & MASK, (state[3] + d) & MASK,
            (state[4] + e) & MASK, (state[5] + f) & MASK, (state[6] + g) & MASK, (state[7] + h) & MASK]


def sha256_digest(data: bytes, block=compress) -> bytes:
    """Host side: pad, split into blocks, chain the state through `block` (the design or its device)."""
    padded = data + b"\x80" + b"\0" * (-(len(data) + 9) % 64) + (8 * len(data)).to_bytes(8, "big")
    state = list(IV)
    for off in range(0, len(padded), 64):
        words = [int.from_bytes(padded[off + 4 * j: off + 4 * j + 4], "big") for j in range(16)]
        state = list(block(words, state))
    return b"".join(s.to_bytes(4, "big") for s in state)


if __name__ == "__main__":
    print(sha256_digest(b"abc").hex())
