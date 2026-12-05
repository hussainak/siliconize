# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""The hardware loops of the folded layout (see codegen.py), written as ordinary Python.

The functions are copied verbatim into every generated module (``codegen`` takes their source with
``inspect.getsource``), so what the tests run here is what siliconize compiles. A layer helper is one
hardware loop and is called as a whole statement. Keep the rules of the compiler in mind: a loop
bound may only use the helper's parameters (constants at the call), and an index must be provably in range.
"""

from siliconize import SInt, exp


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


def _rotate(x, size, by):
    """Every plane of `size` elements moves `by` places (the first elements go to the end): wiring only."""
    out = []
    for i in range(len(x)):
        out.append(x[i - i % size + (i % size + by) % size])
    return out


def _conv(x, weights, biases, mults, shift, cin, cout, h, w, kh, kw, sh, sw, lo, hi, groups, dh, dw, ph, pw):
    """Conv2D of a (cin, h, w) map into (cout, oh, ow); a Dense layer is the 1x1 case on (n, 1, 1).
    Output channel `ch` reads the `cin // groups` channels of its group `ch // (cout // groups)`. The `kh` x `kw` taps
    are `dh` rows and `dw` columns apart (dilation), so a window spans `(kh - 1) * dh + 1` rows and `(kw - 1) * dw + 1`
    columns. The map is zero padded by `ph` rows and `pw` columns on each side without storing the zeros: the taps
    that fall outside the map read 0 (the caller makes sure the window is larger than twice the padding).

    One loop iteration per (output channel, input position), the window always at the same places of
    the rotating map; positions that are not the top-left corner of a window are computed and dropped.
    shift == 0: the int32 accumulators are the result; otherwise
    y = clamp((acc * M + (1 << (shift - 1))) >> shift, lo, hi).
    """
    hw = h * w
    cg = cin // groups
    eh = (kh - 1) * dh + 1
    ew = (kw - 1) * dw + 1
    out = [0] * (cout * ((h + 2 * ph - eh) // sh + 1) * ((w + 2 * pw - ew) // sw + 1))
    if ph > 0 or pw > 0:            # the window's first position is (-ph, -pw): turn the map back (wiring)
        x = _rotate(x, hw, hw - (ph * w + pw) % hw)
    r = 0
    c = 0
    ch = 0
    for t in range(cout * h * w):
        acc = biases[ch]
        g = ch // (cout // groups)
        for ci in range(cg):
            for i in range(kh):
                for j in range(kw):
                    v = 0
                    for k in range(groups):
                        if g == k:
                            v = x[(k * cg + ci) * hw + (i * dh * w + j * dw) % hw]
                    if ph > 0 or pw > 0:
                        if r + i * dh < ph or r + i * dh >= h + ph or c + j * dw < pw or c + j * dw >= w + pw:
                            v = 0
                    acc += weights[ch][(ci * kh + i) * kw + j] * v
        if shift > 0:
            acc = min(max((acc * mults[ch] + (1 << (shift - 1))) >> shift, lo), hi)
        if r % sh == 0 and c % sw == 0 and r <= h + 2 * ph - eh and c <= w + 2 * pw - ew:
            out = out[1:] + [acc]
        x = _rotate(x, hw, 1)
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
        x = _rotate(x, hw, 1)
        col += 1
        if col == w:
            col = 0
            r += 1
        if t == h * w - 1:
            break
    return out


def _dense_rom(x, weights, biases, mults, shift, rows, n_in, n_out, lo, hi, acc_bits):
    """Dense layer with its weights in a ROM, which Yosys/XST/Quartus map to block RAM: one multiply-accumulate per
    iteration (rows * n_out * n_in iterations), the weight read at the counter `w` (weights are row-major, so the
    ROM is one flat table of 8-bit words and fills the RAM blocks completely). `rows` > 1 is the same weights
    applied to every row of a (rows, n_in) tensor (a transformer's per-token layer): the ROM is read again for every row.

    The accumulator restarts at the bias of the next output; the last term of an output requantizes (shift == 0: no
    requantization, the int32 accumulator) and stores y = clamp(., lo, hi) at the output counter `o`. The input
    address `k` walks the row again for every output and moves on to the next row after its last output. The clamps
    of the counters never act: they bound the counters for the range analysis of long loops (more than 1024
    iterations), which cannot use a branch condition to bound a register; `lo, hi` of an output layer are the
    accumulator's proven range. `acc_bits` is the width of that range: the accumulator is `SInt[acc_bits]`, a wrap that
    never acts (the proven range holds), so its register is as wide as one output's sum, not as one of the loop's
    iterations (the range analysis bounds a restarting accumulator by the trip count of the whole loop).
    (`range(max(trips, 1025))`: the compiler's exact range analysis lowers the loop body once
    per trip up to 1024 trips, minutes for a loop that reads a large tensor; the loop ends at `break` all the same.)
    """
    out = [0] * (rows * n_out)
    acc = biases[0]
    i = 0
    j = 0
    k = 0
    o = 0
    w = 0
    for t in range(max(rows * n_out * n_in + 1, 1025)):
        if t == rows * n_out * n_in:       # the exit check comes first: the loop leaves with every result stored
            break
        acc = SInt[acc_bits](acc + (weights[w] if w < n_out * n_in else 0) * x[max(min(k, rows * n_in - 1), 0)])
        last = i >= n_in - 1
        if last:
            y = acc
            if shift > 0:
                y = (acc * mults[max(min(j, n_out - 1), 0)] + (1 << (shift - 1))) >> shift
            out[max(min(o, rows * n_out - 1), 0)] = min(max(y, lo), hi)
            o = max(min(o + 1, rows * n_out - 1), 0)
        i = 0 if last else max(min(i + 1, n_in - 1), 0)
        wrap = last and j >= n_out - 1
        k = max(min(k + 1, rows * n_in - 1), 0) if (not last or wrap) else max(min(k - (n_in - 1), rows * n_in - 1), 0)
        w = 0 if w >= n_out * n_in - 1 else max(min(w + 1, n_out * n_in - 1), 0)
        j = 0 if wrap else max(min(j + (1 if last else 0), n_out - 1), 0)
        if last:
            acc = biases[j]
    return out


def _dense_rom_rt(x, weights, biases, mults, shifts, rows, n_in, n_out, lo, hi, acc_bits, requant):
    """`_dense_rom` with every number of the network in a table loaded at run time (`RUNTIME_TABLES` of the module,
    siliconize/memory.py): `weights` (row-major), `biases` (int32), and for a hidden layer `mults` (M0) and `shifts` (n - 1),
    so one bitstream serves every network of this shape. Nothing about the values is known at compile time, so
    the accumulator holds the widest sum any int8 input and weight and any int32 bias can make (`acc_bits`), and the
    requantization shifts by the table's amount: round half up of acc * M0 / 2**n is ((acc * M0 >> (n - 1)) + 1) >> 1.
    A table is read inside the loop only: the bias is added at the first term of an output (`i == 0`) instead of
    being the accumulator's start."""
    out = [0] * (rows * n_out)
    acc = 0
    i = 0
    j = 0
    k = 0
    o = 0
    w = 0
    for t in range(max(rows * n_out * n_in + 1, 1025)):
        if t == rows * n_out * n_in:       # the exit check comes first: the loop leaves with every result stored
            break
        first = biases[max(min(j, n_out - 1), 0)] if i == 0 else acc
        acc = SInt[acc_bits](first + (weights[w] if w < n_out * n_in else 0) * x[max(min(k, rows * n_in - 1), 0)])
        last = i >= n_in - 1
        if last:
            y = acc
            if requant:
                y = (((acc * mults[max(min(j, n_out - 1), 0)]) >> shifts[max(min(j, n_out - 1), 0)]) + 1) >> 1
            out[max(min(o, rows * n_out - 1), 0)] = min(max(y, lo), hi)
            o = max(min(o + 1, rows * n_out - 1), 0)
        i = 0 if last else max(min(i + 1, n_in - 1), 0)
        wrap = last and j >= n_out - 1
        k = max(min(k + 1, rows * n_in - 1), 0) if (not last or wrap) else max(min(k - (n_in - 1), rows * n_in - 1), 0)
        w = 0 if w >= n_out * n_in - 1 else max(min(w + 1, n_out * n_in - 1), 0)
        j = 0 if wrap else max(min(j + (1 if last else 0), n_out - 1), 0)
    return out


def _matmul_rom(a, b, batch, m, k, n, mult, shift, acc_bits):
    """a @ b for (batch, m, k) @ (batch, k, n) int8 tensors, one multiply-accumulate per iteration, both operands read
    at a counter (the same sum order as the unrolled `_matmul`): int32 sums requantized and clamped to int8.

    `ai` / `bi` are the operand addresses: along p, `ai` steps by 1 and `bi` by n; the next column j rereads the row
    of `a` and moves `bi` to the next column; the next row i rereads all of `b` of this batch; the next batch continues.
    """
    out = [0] * (batch * m * n)
    acc = 0
    p = 0
    j = 0
    i = 0
    ai = 0
    bi = 0
    o = 0
    for t in range(max(batch * m * n * k + 1, 1025)):
        if t == batch * m * n * k:          # the exit check comes first: the loop leaves with every result stored
            break
        acc = SInt[acc_bits](acc + a[max(min(ai, batch * m * k - 1), 0)] * b[max(min(bi, batch * k * n - 1), 0)])
        lp = p >= k - 1
        lj = j >= n - 1
        li = i >= m - 1
        if lp:
            out[max(min(o, batch * m * n - 1), 0)] = min(max((acc * mult + (1 << (shift - 1))) >> shift, -128), 127)
            o = max(min(o + 1, batch * m * n - 1), 0)
            acc = 0
        if not lp:
            ai = max(min(ai + 1, batch * m * k - 1), 0)
            bi = max(min(bi + n, batch * k * n - 1), 0)
        elif not lj:
            ai = max(min(ai - (k - 1), batch * m * k - 1), 0)
            bi = max(min(bi - (k - 1) * n + 1, batch * k * n - 1), 0)
        elif not li:
            ai = max(min(ai + 1, batch * m * k - 1), 0)
            bi = max(min(bi - (k * n - 1), batch * k * n - 1), 0)
        else:
            ai = max(min(ai + 1, batch * m * k - 1), 0)
            bi = max(min(bi + 1, batch * k * n - 1), 0)
        p = 0 if lp else max(min(p + 1, k - 1), 0)
        j = (0 if lj else max(min(j + 1, n - 1), 0)) if lp else j
        i = (0 if li else max(min(i + 1, m - 1), 0)) if lp and lj else i
    return out


def _fconv(x, weights, biases, zero, relu, cin, h, w, kh, kw, sh, sw, ph, pw, cout):
    """Float Conv2D (a Dense layer is the 1x1 case on (n, 1, 1)) of a (cin, h, w) map into (cout, oh, ow), the weights a
    flat ROM of floats in block RAM, one multiply-add per iteration (cout * oh * ow * cin * kh * kw iterations).

    The golden order of `floatmodel`: acc = bias, then for the taps in the order (input channel, kernel row, kernel
    column) acc = acc + w * x, the product and the sum each rounded to the format; a tap in the zero padding is not
    added (its iteration runs but changes nothing). The odometer of counters (dx, dy, ci, then the output column c, row r
    and channel ch) walks the taps of one output and then the next output; `wa` is the ROM address, which goes back to
    the filter's first weight at the next output of the same channel. `zero` is a typed 0.0 (the format), `relu` fuses
    ReLU (x if x > 0 else 0). The clamps never act: they bound the counters for the range analysis (see `_dense_rom`); the loop bound is written
    in the parameters only, as a hardware loop requires.
    """
    oh = (h + 2 * ph - kh) // sh + 1
    ow = (w + 2 * pw - kw) // sw + 1
    taps = cin * kh * kw
    n = cout * oh * ow
    out = [zero] * n
    acc = biases[0]
    dx = 0
    dy = 0
    ci = 0
    c = 0
    r = 0
    ch = 0
    o = 0
    wa = 0
    for t in range(max(cout * ((h + 2 * ph - kh) // sh + 1) * ((w + 2 * pw - kw) // sw + 1) * cin * kh * kw + 1, 1025)):
        if t == n * taps:                   # the exit check comes first: the loop leaves with every result stored
            break
        y = r * sh + dy - ph
        z = c * sw + dx - pw
        if y >= 0 and y < h and z >= 0 and z < w:
            acc = acc + weights[max(min(wa, cout * taps - 1), 0)] * x[max(min((ci * h + y) * w + z, cin * h * w - 1), 0)]
        ldx = dx >= kw - 1
        ldy = ldx and dy >= kh - 1
        last = ldy and ci >= cin - 1
        lc = last and c >= ow - 1
        lch = lc and r >= oh - 1
        if last:
            out[max(min(o, n - 1), 0)] = zero if relu and not acc > 0.0 else acc
            o = max(min(o + 1, n - 1), 0)
        dx = 0 if ldx else max(min(dx + 1, kw - 1), 0)
        dy = (0 if ldy else max(min(dy + 1, kh - 1), 0)) if ldx else dy
        ci = (0 if last else max(min(ci + 1, cin - 1), 0)) if ldy else ci
        c = (0 if lc else max(min(c + 1, ow - 1), 0)) if last else c
        r = (0 if lch else max(min(r + 1, oh - 1), 0)) if lc else r
        ch = max(min(ch + 1, cout - 1), 0) if lch else ch
        wa = max(min(wa - (taps - 1) if last and not lch else wa + 1, cout * taps - 1), 0)
        if last:
            acc = biases[ch]
    return out


def _fpool(x, zero, c, h, w, kh, kw, sh, sw, is_max, inv):
    """Float max or average pooling of a (c, h, w) map, one window element per iteration: the first of equal values for
    the maximum; the average is the window sum (left to right, each addition rounded) times `inv` (1 / (kh * kw)
    rounded to the format). `zero` is a typed 0.0 (the format)."""
    oh = (h - kh) // sh + 1
    ow = (w - kw) // sw + 1
    n = c * oh * ow
    out = [zero] * n
    best = x[0]
    dx = 0
    dy = 0
    q = 0
    r = 0
    p = 0
    o = 0
    for t in range(max(c * ((h - kh) // sh + 1) * ((w - kw) // sw + 1) * kh * kw + 1, 1025)):
        if t == n * kh * kw:
            break
        v = x[max(min((p * h + r * sh + dy) * w + q * sw + dx, c * h * w - 1), 0)]
        if dx == 0 and dy == 0:
            best = v
        elif is_max:
            best = v if v > best else best
        else:
            best = best + v
        ldx = dx >= kw - 1
        last = ldx and dy >= kh - 1
        lq = last and q >= ow - 1
        lr = lq and r >= oh - 1
        if last:
            out[max(min(o, n - 1), 0)] = best if is_max else best * inv
            o = max(min(o + 1, n - 1), 0)
        dx = 0 if ldx else max(min(dx + 1, kw - 1), 0)
        dy = (0 if last else max(min(dy + 1, kh - 1), 0)) if ldx else dy
        q = (0 if lq else max(min(q + 1, ow - 1), 0)) if last else q
        r = (0 if lr else max(min(r + 1, oh - 1), 0)) if lq else r
        p = max(min(p + 1, c - 1), 0) if lr else p
    return out


def _fnorm(xs, gains, offsets, zero, one, count, eps, center, relu, passes, n, rows):
    """Float LayerNorm (`center`) or RMSNorm of every row of `n` values of a (rows, n) tensor, one element per iteration, one
    shared float unit per operation kind whatever the row length. Every row takes `passes` passes (3 centered, else 2), the row
    read again by each: the sum (LayerNorm only: mean = sum / count, left to right), the sum of the squares of d = x - mean
    (or x) left to right with inv = 1 / sqrt(sum / count + eps) at its end, then y = (d * inv) * gain + offset (the offset
    of LayerNorm only), as `floatmodel._LAYERNORM` / `_RMSNORM` write it. `zero`, `one`, `count` and `eps` are typed
    constants of the format; `relu` fuses ReLU (x if x > 0 else 0)."""
    out = [zero] * (rows * n)
    acc = zero
    mean = zero
    inv = zero
    a = 0
    j = 0
    r = 0
    ph = 0 if center else 1
    for t in range(max(passes * rows * n + 1, 1025)):
        if t == passes * rows * n:          # the exit check comes first: the loop leaves with every result stored
            break
        x = xs[max(min(a, rows * n - 1), 0)]
        d = x - mean if center else x
        v = x if ph == 0 else d * d
        acc = v if j == 0 else acc + v          # the sum, then the sum of squares (one adder)
        q = acc / count
        last = j >= n - 1
        if center and last and ph == 0:
            mean = q
        if last and ph == 1:
            inv = one / ((q + eps) ** 0.5)
        if ph == 2:
            y = (d * inv) * gains[j]
            if center:
                y = y + offsets[j]
            out[max(min(a, rows * n - 1), 0)] = zero if relu and not y > 0.0 else y
        a = max(min(a - (n - 1) if last and ph != 2 else a + 1, rows * n - 1), 0)
        done = last and ph == 2
        j = 0 if last else max(min(j + 1, n - 1), 0)
        r = max(min(r + (1 if done else 0), rows - 1), 0)
        ph = ((0 if center else 1) if ph == 2 else ph + 1) if last else ph
    return out


def _fsoftmax(xs, zero, one, mask, has_mask, period, width, rows):
    """Float Softmax of every row of `width` values of a (rows, width) tensor, one element per iteration, one shared float unit
    per operation kind. Every row takes three passes, read again each time: the first largest kept value `best`, then
    e = exp(x - best) (stored, and summed left to right over the kept entries), then p = e * (1 / sum), as
    `floatmodel._SOFTMAX` writes it. `mask` holds `period` rows of 0 / 1 (1 = left out; the rows repeat down the tensor)
    when `has_mask`; a masked entry is exactly `zero`, a row with nothing kept is all `zero`."""
    es = [zero] * (rows * width)
    out = [zero] * (rows * width)
    best = zero
    total = zero
    inv = zero
    seen = 0
    a = 0
    j = 0
    r = 0
    m = 0
    ph = 0
    for t in range(max(3 * rows * width + 1, 1025)):
        if t == 3 * rows * width:
            break
        x = xs[max(min(a, rows * width - 1), 0)]
        keep = (mask[max(min(m * width + j, period * width - 1), 0)] == 0) if has_mask else True
        e = exp(x - best)
        if ph == 0 and keep:
            best = x if seen == 0 or x > best else best
            seen = 1
        if ph == 1:
            es[max(min(a, rows * width - 1), 0)] = e if keep else zero
            total = total + e if keep else total
        last = j >= width - 1
        if last and ph == 1:
            inv = one / total
        if ph == 2:
            out[max(min(a, rows * width - 1), 0)] = es[max(min(a, rows * width - 1), 0)] * inv if keep else zero
        a = max(min(a - (width - 1) if last and ph != 2 else a + 1, rows * width - 1), 0)
        done = last and ph == 2
        if done:
            total = zero
            seen = 0
        j = 0 if last else max(min(j + 1, width - 1), 0)
        r = max(min(r + (1 if done else 0), rows - 1), 0)
        m = (0 if m >= period - 1 else max(min(m + 1, period - 1), 0)) if done else m
        ph = (0 if ph == 2 else ph + 1) if last else ph
    return out



def _frows(x, weights, biases, zero, relu, rows, n_in, n_out):
    """Float Dense layer applied to every row of a (rows, n_in) tensor (a transformer's per-token layer), the weights a flat
    ROM of floats in block RAM, one multiply-add per iteration (rows * n_out * n_in iterations; the ROM is read again for every
    row). The golden order of `floatmodel`: acc = bias, then acc = acc + w * x for the inputs in order, the product and the sum
    each rounded. `k` walks the inputs, `o` the outputs of the row, `wa` is the ROM address (it goes back to 0 at the next
    row), `xa` the input address (back to the row's first input for the next output, on to the next row after the last
    output), `q` the output address; `relu` fuses ReLU. The clamps never act (they bound the counters for the range analysis,
    see `_fconv`)."""
    n = rows * n_out
    out = [zero] * n
    acc = biases[0]
    k = 0
    o = 0
    wa = 0
    xa = 0
    q = 0
    for t in range(max(rows * n_out * n_in + 1, 1025)):
        if t == rows * n_out * n_in:         # the exit check comes first: the loop leaves with every result stored
            break
        acc = acc + weights[max(min(wa, n_out * n_in - 1), 0)] * x[max(min(xa, rows * n_in - 1), 0)]
        lk = k >= n_in - 1
        lo = lk and o >= n_out - 1
        if lk:
            out[max(min(q, n - 1), 0)] = zero if relu and not acc > 0.0 else acc
            q = max(min(q + 1, n - 1), 0)
        k = 0 if lk else max(min(k + 1, n_in - 1), 0)
        o = (0 if lo else max(min(o + 1, n_out - 1), 0)) if lk else o
        wa = 0 if lo else max(min(wa + 1, n_out * n_in - 1), 0)
        xa = max(min(xa - (n_in - 1) if lk and not lo else xa + 1, rows * n_in - 1), 0)
        if lk:
            acc = biases[o]
    return out


def _fmatmul(a, b, zero, alpha, batch, m, kk, n):
    """Float MatMul of two activations: (batch, m, kk) @ (batch, kk, n) times `alpha` (1.0: no scale), one multiply-add per
    iteration. The golden order of `floatmodel`: acc = 0, acc = acc + a * b for p = 0 .. kk - 1 (the product and the sum each
    rounded), then the sum times alpha. The counters `p` (the inner index), `j`, `i` (the output's column and row) and `z`
    (the batch) walk the outputs in row-major order; `q` is the output address. The clamps never act (see `_fconv`)."""
    total = batch * m * n
    out = [zero] * total
    acc = zero
    p = 0
    j = 0
    i = 0
    z = 0
    q = 0
    for t in range(max(batch * m * n * kk + 1, 1025)):
        if t == total * kk:
            break
        acc = acc + a[max(min((z * m + i) * kk + p, batch * m * kk - 1), 0)] * b[max(min((z * kk + p) * n + j, batch * kk * n - 1), 0)]
        lp = p >= kk - 1
        lj = lp and j >= n - 1
        li = lj and i >= m - 1
        if lp:
            out[max(min(q, total - 1), 0)] = acc * alpha
            q = max(min(q + 1, total - 1), 0)
            acc = zero
        p = 0 if lp else max(min(p + 1, kk - 1), 0)
        j = (0 if lj else max(min(j + 1, n - 1), 0)) if lp else j
        i = (0 if li else max(min(i + 1, m - 1), 0)) if lj else i
        z = max(min(z + 1, batch - 1), 0) if li else z
    return out


def _fadd_loop(xs, ys, zero, n):
    """`floatmodel._ADD` as a hardware loop, one rounded sum per iteration (the tensor is read and written through RAM)."""
    out = [zero] * n
    for t in range(max(n + 1, 1025)):
        if t == n:
            break
        i = min(t, n - 1)
        out[i] = xs[i] + ys[i]
    return out


def _fgelu_loop(xs, zero, one, k1, c2, n):
    """`floatmodel._GELU` as a hardware loop, one element per iteration: y = x / (1 + exp(c2 * (x + k1 * (x * x * x)))),
    every operation rounded."""
    out = [zero] * n
    for t in range(max(n + 1, 1025)):
        if t == n:
            break
        i = min(t, n - 1)
        x = xs[i]
        out[i] = x / (one + exp(c2 * (x + k1 * (x * x * x))))
    return out


def _lut_loop(xs, table, n):
    """`codegen._LUT` as a hardware loop, one element per iteration: the tensor is read and written through RAM, so the
    table is one ROM, not one copy per element. (The exit check comes first, so the loop leaves with every element
    stored; `min(t, n - 1)` is the element: `t` runs to `n` only.)"""
    out = [0] * n
    for t in range(max(n + 1, 1025)):
        if t == n:
            break
        i = min(t, n - 1)
        out[i] = table[xs[i] + 128]
    return out


def _add_loop(xs, ys, ma, mb, shift, n):
    """`codegen._ADD` as a hardware loop, one element per iteration (see `_lut_loop`)."""
    out = [0] * n
    for t in range(max(n + 1, 1025)):
        if t == n:
            break
        i = min(t, n - 1)
        out[i] = min(max((xs[i] * ma + ys[i] * mb + (1 << (shift - 1))) >> shift, -128), 127)
    return out


def _mul_loop(xs, ys, m, shift, n):
    """`codegen._MUL` as a hardware loop, one element per iteration (see `_lut_loop`)."""
    out = [0] * n
    for t in range(max(n + 1, 1025)):
        if t == n:
            break
        i = min(t, n - 1)
        out[i] = min(max((xs[i] * ys[i] * m + (1 << (shift - 1))) >> shift, -128), 127)
    return out


def _rescale_loop(xs, m, shift, n):
    """`codegen._RESCALE` as a hardware loop, one element per iteration (see `_lut_loop`)."""
    out = [0] * n
    for t in range(max(n + 1, 1025)):
        if t == n:
            break
        i = min(t, n - 1)
        out[i] = min(max((xs[i] * m + (1 << (shift - 1))) >> shift, -128), 127)
    return out


def _embed_loop(ids, table, width, n):
    """`codegen._EMBED` as a hardware loop, one element per iteration: element j of the row of id r of the flat int8
    ROM `table` (rows of `width`), into a RAM tensor of `n` elements (see `_lut_loop`)."""
    out = [0] * n
    j = 0
    r = 0
    for t in range(max(n + 1, 1025)):
        if t == n:
            break
        out[min(t, n - 1)] = table[ids[r] * width + j]
        last = j >= width - 1
        j = 0 if last else max(min(j + 1, width - 1), 0)
        r = max(min(r + (1 if last else 0), len(ids) - 1), 0)
    return out


def _norm_stats(xs, center, eps, root_min, root_bits, recip, n, rows):
    """The first half of `codegen._NORM` as a hardware loop, one element (or one square-root digit) per iteration. Every
    row of `n` values takes three passes: the first sums it, the second sums the squares of d = n * x - sum (centered)
    or x, the third finds the integer square root of eps + that sum, one digit per iteration (`codegen._ISQRT`, with
    `squares` as its `v`). The result holds the sums of the rows, then the inverse roots recip // sqrt(...) of the rows
    (`_norm_apply` needs both). One adder, one comparator, one multiplier and one divider, whatever the row length.
    (The exit check comes first, so the loop leaves with every result stored; see `_dense_rom` for the counters. The
    clamps of the sums, of `squares` and of `root` (the scaled root of `_isqrt`) never act: they bound them for the range analysis.)"""
    stats = [0] * (2 * rows)
    cap = (1 << (2 * root_bits)) - 1
    total = 0
    squares = eps
    root = 0
    step = 1 << (2 * (root_bits - 1))
    a = 0
    j = 0
    r = 0
    ph = 0
    for t in range(max((2 * n + root_bits) * rows + 1, 1025)):
        if t == (2 * n + root_bits) * rows:
            break
        x = xs[max(min(a, rows * n - 1), 0)]
        d = n * x - total if center else x
        if ph == 0:
            total = min(max(total + x, -128 * n), 127 * n)
        if ph == 1:
            squares = min(squares + d * d, cap)
        if ph == 2:
            hit = squares >= root + step
            squares = min(max(squares - (root + step) if hit else squares, 0), cap)
            root = min((root >> 1) + step if hit else root >> 1, cap)
            step = step >> 2
        last = j >= (n - 1 if ph < 2 else root_bits - 1)
        if last and ph != 1:
            stats[max(min((0 if ph == 0 else rows) + r, 2 * rows - 1), 0)] = min(
                max(total if ph == 0 else recip // max(root, root_min), -128 * n), max(127 * n, recip // root_min))
        done = last and ph == 2
        if done:
            total = 0
            squares = eps
            root = 0
            step = 1 << (2 * (root_bits - 1))
        a = (max(min(a + 1, rows * n - 1), 0) if not (last and ph == 0) else max(min(a - (n - 1), rows * n - 1), 0)) \
            if ph < 2 else a
        j = 0 if last else max(min(j + 1, max(n, root_bits) - 1), 0)
        r = max(min(r + (1 if done else 0), rows - 1), 0)
        ph = (0 if ph == 2 else ph + 1) if last else ph
    return stats


def _norm_apply(xs, stats, gains, offsets, center, recip_shift, zmax, shift, n, rows):
    """The second half of `codegen._NORM`, one element per iteration: z = d * inverse root of its row, y = z * gain +
    offset requantized (`stats` of `_norm_stats`: the sums, then the inverse roots)."""
    out = [0] * (rows * n)
    j = 0
    r = 0
    for t in range(max(rows * n + 1, 1025)):
        if t == rows * n:
            break
        a = min(t, rows * n - 1)
        x = xs[a]
        d = n * x - stats[r] if center else x
        z = min(max((d * stats[rows + r] + (1 << (recip_shift - 1))) >> recip_shift, -zmax), zmax)
        out[a] = min(max((z * gains[j] + offsets[j] + (1 << (shift - 1))) >> shift, -128), 127)
        last = j >= n - 1
        j = 0 if last else max(min(j + 1, n - 1), 0)
        r = max(min(r + (1 if last else 0), rows - 1), 0)
    return out


def _softmax_stats(xs, table, width, mask, rows):
    """The first half of `codegen._SOFTMAX` as a hardware loop, one element per iteration: every row is read twice, the
    first pass finds its largest unmasked value, the second sums the exp table entries of top - x. The result holds the
    tops of the rows, then their sums (at least 1). `mask` holds `period` rows, which repeat down the tensor; `m` counts
    the row inside the period."""
    stats = [0] * (2 * rows)
    period = len(mask) // width
    top = -128
    total = 0
    a = 0
    j = 0
    r = 0
    m = 0
    ph = 0
    for t in range(max(2 * rows * width + 1, 1025)):
        if t == 2 * rows * width:
            break
        x = xs[max(min(a, rows * width - 1), 0)]
        masked = mask[max(min(m * width + j, period * width - 1), 0)]
        d = min(max(top - x, -256), 255) if masked == 0 else 0
        e = table[d] * (1 - masked)
        if masked == 0 and ph == 0:
            top = max(top, x)
        total = min(total + (e if ph == 1 else 0), 65535 * width)      # (the clamp never acts: it bounds the sum)
        last = j >= width - 1
        if last:
            stats[max(min(ph * rows + r, 2 * rows - 1), 0)] = min(max(top if ph == 0 else max(total, 1), -128), 65535 * width)
        done = last and ph == 1
        if done:
            top = -128
            total = 0
        a = max(min(a + 1, rows * width - 1), 0) if not (last and ph == 0) else max(min(a - (width - 1), rows * width - 1), 0)
        j = 0 if last else max(min(j + 1, width - 1), 0)
        r = max(min(r + (1 if done else 0), rows - 1), 0)
        m = (0 if m >= period - 1 else max(min(m + 1, period - 1), 0)) if done else m
        ph = 1 - ph if last else ph
    return stats


def _softmax_apply(xs, stats, table, width, mask, rows):
    """The second half of `codegen._SOFTMAX`, one element per iteration: the uint8 probability e * 255 / sum of the
    entry e = table[top - x] (0 where masked), `stats` of `_softmax_stats`."""
    out = [0] * (rows * width)
    period = len(mask) // width
    j = 0
    r = 0
    m = 0
    for t in range(max(rows * width + 1, 1025)):
        if t == rows * width:
            break
        a = min(t, rows * width - 1)
        masked = mask[max(min(m * width + j, period * width - 1), 0)]
        d = min(max(stats[r] - xs[a], -256), 255) if masked == 0 else 0
        e = table[d] * (1 - masked)
        den = max(stats[rows + r], 1)       # (never acts: the sum of a row is at least 1)
        out[a] = min((e * 255 + den // 2) // den, 255)
        last = j >= width - 1
        j = 0 if last else max(min(j + 1, width - 1), 0)
        r = max(min(r + (1 if last else 0), rows - 1), 0)
        m = (0 if m >= period - 1 else max(min(m + 1, period - 1), 0)) if last else m
    return out


def _gather(x, index, weights, shift):
    """Resampling of a flat map (nearest / bilinear up-sampling, the zero insertion of a transposed convolution):
    out[o] = (sum_k weights[o][k] * x[index[o][k]] + half) >> shift, the weights of an output summing to 1 << shift.

    Wiring and a few adders: every index is a constant.
    """
    out = []
    for taps, ws in zip(index, weights):
        acc = 1 << (shift - 1)
        for i, w in zip(taps, ws):
            acc += w * x[i]
        out.append(acc >> shift)
    return out


def _gates(v, weights, biases, mults, shift):
    """One int8 value per gate row: clamp(((bias + sum(w * v)) * M + half) >> shift, -128, 127) (a Dense layer)."""
    out = []
    for row, bias, m in zip(weights, biases, mults):
        acc = bias
        for w, a in zip(row, v):
            acc += w * a
        out.append(min(max((acc * m + (1 << (shift - 1))) >> shift, -128), 127))
    return out


def _lstm_unit(gi, gf, gg, go, c, sig, tanh_g, tanh_c, cell_frac, cell_max, cm, cn):
    """The elementwise work of one LSTM unit: [new c, new h] from its four gate values (int8) and its old c. The
    tables are int8 grids with 7 fractional bits (sigmoid 0..128, tanh -127..127), c has `cell_frac` fractional bits:
    c = f * c + i * g, h = o * tanh(c); tables are indexed by int8 + 128. The clamps of c (on entry) and of h never act
    (they are the bounds of their values): they give the range analysis of a long loop their range in one step."""
    i = sig[gi + 128]
    f = sig[gf + 128]
    g = tanh_g[gg + 128]
    o = sig[go + 128]
    c = min(max(c, -cell_max), cell_max)
    cj = ((f * c + 64) >> 7) + ((i * g + (1 << (13 - cell_frac))) >> (14 - cell_frac))
    cj = min(max(cj, -cell_max), cell_max)
    ct = min(max((cj * cm + (1 << (cn - 1))) >> cn, -128), 127)
    return [cj, min(max((o * tanh_c[ct + 128] + 64) >> 7, -127), 127)]


def _gru_unit(gr, gz, gn, gh, hold, sig, tanh_n):
    """The elementwise work of one GRU unit: its new h from the gate values (r, z, n input part, n hidden part) and
    its old h: n = tanh(xn + r * hn), h = (1 - z) * n + z * h (the reset multiplies only the hidden part). The clamp
    never acts (it bounds h for the range analysis of long loops)."""
    r = sig[gr + 128]
    z = sig[gz + 128]
    pre = min(max(gn + ((r * gh + 64) >> 7), -128), 127)
    return min(max(((128 - z) * tanh_n[pre + 128] + z * hold + 64) >> 7, -127), 127)


def _lstm(x, steps, feats, hid, weights, biases, mults, shift, sig, tanh_g, tanh_c, cell_frac, cell_max, cm, cn):
    """LSTM over a flat (steps, feats) sequence, zero initial state; returns the hidden state of every step.

    One loop iteration per hidden unit and time step (steps * hid iterations): the gate matmul over [x_t, h] (rows
    i, f, g, o) is the same hardware every iteration (h only changes at the end of a step), and one unit's
    elementwise work (four table lookups, the cell update) is done per iteration, so the tables and products are
    shared by all units: their cost in LUTs does not grow with `hid`. c, the new h and the output are written at
    the unit's index (a shift register would be a copy chain too long for the range analysis of a long loop).
    """
    out = [0] * (steps * hid)
    h = [0] * hid
    nh = [0] * hid
    c = [0] * hid
    j = 0
    for t in range(steps * hid):
        gates = _gates(x[:feats] + h, weights, biases, mults, shift)
        u = max(min(j, hid - 1), 0)
        cell = _lstm_unit(gates[u], gates[hid + u], gates[2 * hid + u], gates[3 * hid + u], c[u], sig, tanh_g, tanh_c,
                          cell_frac, cell_max, cm, cn)
        c[u] = cell[0]
        nh[u] = cell[1]
        out[t] = cell[1]
        last = j >= hid - 1
        if last:
            h = nh[:]
            x = x[feats:] + x[:feats]
        j = 0 if last else u + 1
        if t == steps * hid - 1:      # makes the time loop a hardware loop (one iteration per unit and step)
            break
    return out


def _lstm_rom(x, steps, feats, hid, w0, w1, w2, w3, biases, mults, shift, sig, tanh_g, tanh_c, cell_frac, cell_max,
              cm, cn):
    """`_lstm` with the gate weights in ROMs (block RAM): one multiply-accumulate per gate row per iteration, one
    iteration per (time step, hidden unit, input of [x_t, h]), so the gate matmul costs no LUTs per weight either.
    w0..w3 are the flat row-major weights of the rows i, f, g, o (hid rows of feats + hid weights each); the unit's
    four accumulators restart at its biases, and the last input requantizes them and runs the unit.
    """
    n = feats + hid
    out = [0] * (steps * hid)
    h = [0] * hid
    nh = [0] * hid
    c = [0] * hid
    a0 = biases[0]
    a1 = biases[hid]
    a2 = biases[2 * hid]
    a3 = biases[3 * hid]
    k = 0
    j = 0
    o = 0
    r = 0
    for t in range(steps * hid * (feats + hid)):
        v = (x[:feats] + h)[max(min(k, n - 1), 0)]
        a0 += w0[max(min(r, hid * n - 1), 0)] * v
        a1 += w1[max(min(r, hid * n - 1), 0)] * v
        a2 += w2[max(min(r, hid * n - 1), 0)] * v
        a3 += w3[max(min(r, hid * n - 1), 0)] * v
        lastk = k >= n - 1
        last = lastk and j >= hid - 1
        u = max(min(j, hid - 1), 0)
        if lastk:
            half = 1 << (shift - 1)
            cell = _lstm_unit(min(max((a0 * mults[u] + half) >> shift, -128), 127),
                              min(max((a1 * mults[hid + u] + half) >> shift, -128), 127),
                              min(max((a2 * mults[2 * hid + u] + half) >> shift, -128), 127),
                              min(max((a3 * mults[3 * hid + u] + half) >> shift, -128), 127),
                              c[u], sig, tanh_g, tanh_c, cell_frac, cell_max, cm, cn)
            c[u] = cell[0]
            nh[u] = cell[1]
            out[max(min(o, steps * hid - 1), 0)] = cell[1]
            nu = 0 if last else max(min(j + 1, hid - 1), 0)
            a0 = biases[nu]
            a1 = biases[hid + nu]
            a2 = biases[2 * hid + nu]
            a3 = biases[3 * hid + nu]
        if last:
            h = nh[:]
            x = x[feats:] + x[:feats]
        o = max(min(o + (1 if lastk else 0), steps * hid - 1), 0)
        j = 0 if last else max(min(j + (1 if lastk else 0), hid - 1), 0)
        k = 0 if lastk else max(min(k + 1, n - 1), 0)
        r = 0 if last else max(min(r + 1, hid * n - 1), 0)
        if t == steps * hid * (feats + hid) - 1:
            break
    return out


def _gru(x, steps, feats, hid, weights, biases, mults, shift, sig, tanh_n):
    """GRU over a flat (steps, feats) sequence, zero initial state; returns the hidden state of every step.

    Gate rows r, z (on [x_t, h]), then the n gate's input part and its hidden part (separate rows: the reset
    multiplies only the hidden part). r, z, h are int8 with 7 fractional bits. One loop iteration per hidden unit
    and time step, as in `_lstm`.
    """
    out = [0] * (steps * hid)
    h = [0] * hid
    nh = [0] * hid
    j = 0
    for t in range(steps * hid):
        gates = _gates(x[:feats] + h, weights, biases, mults, shift)
        u = max(min(j, hid - 1), 0)
        hj = _gru_unit(gates[u], gates[hid + u], gates[2 * hid + u], gates[3 * hid + u], h[u], sig, tanh_n)
        nh[u] = hj
        out[t] = hj
        last = j >= hid - 1
        if last:
            h = nh[:]
            x = x[feats:] + x[:feats]
        j = 0 if last else u + 1
        if t == steps * hid - 1:      # makes the time loop a hardware loop (one iteration per unit and step)
            break
    return out


def _gru_rom(x, steps, feats, hid, w0, w1, w2, w3, biases, mults, shift, sig, tanh_n):
    """`_gru` with the gate weights in ROMs, one multiply-accumulate per gate row per iteration (see `_lstm_rom`;
    the rows are r, z, n input part, n hidden part, the zero weights of the n parts included)."""
    n = feats + hid
    out = [0] * (steps * hid)
    h = [0] * hid
    nh = [0] * hid
    a0 = biases[0]
    a1 = biases[hid]
    a2 = biases[2 * hid]
    a3 = biases[3 * hid]
    k = 0
    j = 0
    o = 0
    r = 0
    for t in range(steps * hid * (feats + hid)):
        v = (x[:feats] + h)[max(min(k, n - 1), 0)]
        a0 += w0[max(min(r, hid * n - 1), 0)] * v
        a1 += w1[max(min(r, hid * n - 1), 0)] * v
        a2 += w2[max(min(r, hid * n - 1), 0)] * v
        a3 += w3[max(min(r, hid * n - 1), 0)] * v
        lastk = k >= n - 1
        last = lastk and j >= hid - 1
        u = max(min(j, hid - 1), 0)
        if lastk:
            half = 1 << (shift - 1)
            hj = _gru_unit(min(max((a0 * mults[u] + half) >> shift, -128), 127),
                           min(max((a1 * mults[hid + u] + half) >> shift, -128), 127),
                           min(max((a2 * mults[2 * hid + u] + half) >> shift, -128), 127),
                           min(max((a3 * mults[3 * hid + u] + half) >> shift, -128), 127), h[u], sig, tanh_n)
            nh[u] = hj
            out[max(min(o, steps * hid - 1), 0)] = hj
            nu = 0 if last else max(min(j + 1, hid - 1), 0)
            a0 = biases[nu]
            a1 = biases[hid + nu]
            a2 = biases[2 * hid + nu]
            a3 = biases[3 * hid + nu]
        if last:
            h = nh[:]
            x = x[feats:] + x[:feats]
        o = max(min(o + (1 if lastk else 0), steps * hid - 1), 0)
        j = 0 if last else max(min(j + (1 if lastk else 0), hid - 1), 0)
        k = 0 if lastk else max(min(k + 1, n - 1), 0)
        r = 0 if last else max(min(r + 1, hid * n - 1), 0)
        if t == steps * hid * (feats + hid) - 1:
            break
    return out
