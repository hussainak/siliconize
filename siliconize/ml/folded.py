# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""The hardware loops of the folded layout (see codegen.py), written as ordinary Python.

The functions are copied verbatim into every generated module (``codegen`` takes their source with
``inspect.getsource``), so what the tests run here is what siliconize compiles. A layer helper is one
hardware loop and is called as a whole statement. Keep the rules of the compiler in mind: a loop
bound may only use the helper's parameters (constants at the call), and an index must be provably in range.
"""


def _pad(x, c, h, w, ph, pw):
    """Zero padding of a (c, h, w) map: wiring only."""
    out = []
    for p in range(c):
        for r in range(h + 2 * ph):
            for q in range(w + 2 * pw):
                if ph <= r < h + ph and pw <= q < w + pw:
                    out.append(x[p * h * w + (r - ph) * w + (q - pw)])
                else:
                    out.append(0)
    return out


def _rotate(x, size):
    """Every plane of `size` elements moves one place (the first element goes to the end): wiring only."""
    out = []
    for i in range(len(x)):
        out.append(x[i - i % size + (i % size + 1) % size])
    return out


def _conv(x, weights, biases, mults, shift, cin, cout, h, w, kh, kw, sh, sw, lo, hi):
    """Conv2D of a (cin, h, w) map into (cout, oh, ow); a Dense layer is the 1x1 case on (n, 1, 1).

    One loop iteration per (output channel, input position), the window always at the same places of
    the rotating map; positions that are not the top-left corner of a window are computed and dropped.
    shift == 0: the int32 accumulators are the result; otherwise
    y = clamp((acc * M + (1 << (shift - 1))) >> shift, lo, hi).
    """
    hw = h * w
    out = [0] * (cout * ((h - kh) // sh + 1) * ((w - kw) // sw + 1))
    r = 0
    c = 0
    ch = 0
    for t in range(cout * h * w):
        acc = biases[ch]
        for ci in range(cin):
            for i in range(kh):
                for j in range(kw):
                    acc += weights[ch][(ci * kh + i) * kw + j] * x[ci * hw + i * w + j]
        if shift > 0:
            acc = min(max((acc * mults[ch] + (1 << (shift - 1))) >> shift, lo), hi)
        if r % sh == 0 and c % sw == 0 and r <= h - kh and c <= w - kw:
            out = out[1:] + [acc]
        x = _rotate(x, hw)
        c += 1
        if c == w:
            c = 0
            r += 1
            if r == h:
                r = 0
                ch = min(ch + 1, cout - 1)
        if t == cout * h * w - 1:
            break
    return out


def _pool(x, c, h, w, kh, kw, sh, sw, is_max):
    """Max or average pooling of a (c, h, w) map, all channels at once, one iteration per input position.

    Average = (sum + k // 2) // k, round half up.
    """
    hw = h * w
    ohw = ((h - kh) // sh + 1) * ((w - kw) // sw + 1)
    out = [0] * (c * ohw)
    r = 0
    col = 0
    for t in range(h * w):
        pooled = []
        for p in range(c):
            v = x[p * hw]
            for i in range(kh):
                for j in range(kw):
                    if i + j > 0:
                        v = max(v, x[p * hw + i * w + j]) if is_max else v + x[p * hw + i * w + j]
            pooled.append(v if is_max else (v + kh * kw // 2) // (kh * kw))
        if r % sh == 0 and col % sw == 0 and r <= h - kh and col <= w - kw:
            shifted = []
            for i in range(c * ohw):
                shifted.append(pooled[i // ohw] if i % ohw == ohw - 1 else out[i + 1])
            out = shifted
        x = _rotate(x, hw)
        col += 1
        if col == w:
            col = 0
            r += 1
        if t == h * w - 1:
            break
    return out
