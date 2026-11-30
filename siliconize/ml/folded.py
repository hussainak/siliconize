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


def _dense_rom(x, weights, biases, mults, shift, rows, n_in, n_out, lo, hi):
    """Dense layer with its weights in a ROM, which Yosys/XST/Quartus map to block RAM: one multiply-accumulate per
    iteration (rows * n_out * n_in iterations), the weight read at the counter `w` (weights are row-major, so the
    ROM is one flat table of 8-bit words and fills the RAM blocks completely). `rows` > 1 is the same weights
    applied to every row of a (rows, n_in) tensor (a transformer's per-token layer): the ROM is read again for every row.

    The accumulator restarts at the bias of the next output; the last term of an output requantizes (shift == 0: no
    requantization, the int32 accumulator) and stores y = clamp(., lo, hi) at the output counter `o`. The input
    address `k` walks the row again for every output and moves on to the next row after its last output. The clamps
    of the counters never act: they bound the counters for the range analysis of long loops (more than 1024
    iterations), which cannot use a branch condition to bound a register; `lo, hi` of an output layer are the
    accumulator's proven range. (`range(max(trips, 1025))`: the compiler's exact range analysis lowers the loop body once
    per trip up to 1024 trips, minutes for a loop that reads a large tensor; the loop ends at `break` all the same.)
    """
    out = [0] * (rows * n_out)
    acc = biases[0]
    i = 0
    j = 0
    k = 0
    o = 0
    w = 0
    for t in range(max(rows * n_out * n_in, 1025)):
        acc += (weights[w] if w < n_out * n_in else 0) * x[max(min(k, rows * n_in - 1), 0)]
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
        if t == rows * n_out * n_in - 1:
            break
    return out


def _matmul_rom(a, b, batch, m, k, n, mult, shift):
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
    for t in range(max(batch * m * n * k, 1025)):
        acc += a[max(min(ai, batch * m * k - 1), 0)] * b[max(min(bi, batch * k * n - 1), 0)]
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
        if t == batch * m * n * k - 1:
            break
    return out


def _norm_rows(xs, gains, offsets, center, eps, root_min, root_bits, recip, recip_shift, zmax, shift, rows):
    """`codegen._NORM` as a hardware loop, one row per iteration (the unrolled helper builds the divider and the
    square root once per row): LayerNorm (center) / RMSNorm of every row of len(gains) int8 values, integers only."""
    n = len(gains)
    out = [0] * (rows * n)
    for r in range(rows):
        total = 0
        for x in xs[:n]:
            total += x
        ds = []
        squares = eps
        for x in xs[:n]:
            d = n * x - total if center else x
            ds.append(d)
            squares += d * d
        inv = recip // max(_isqrt(squares, root_bits), root_min)      # noqa: F821 (_isqrt: the generated module's)
        ys = []
        for d, g, b in zip(ds, gains, offsets):
            z = min(max((d * inv + (1 << (recip_shift - 1))) >> recip_shift, -zmax), zmax)
            ys.append(min(max((z * g + b + (1 << (shift - 1))) >> shift, -128), 127))
        out = out[n:] + ys
        xs = xs[n:] + xs[:n]
        if r == rows - 1:       # makes the row loop a hardware loop
            break
    return out


def _softmax_rows(xs, table, width, mask, rows):
    """`codegen._SOFTMAX` as a hardware loop, one row per iteration: uint8 probabilities of every row of `width` int8
    values. `mask` holds `period` rows, which repeat down the tensor; `m` counts the row inside the period."""
    out = [0] * (rows * width)
    period = len(mask) // width
    m = 0
    for r in range(rows):
        top = -128
        for j in range(width):
            if mask[m * width + j] == 0:
                top = max(top, xs[j])
        es = []
        total = 0
        for j in range(width):
            masked = mask[m * width + j]
            d = top - xs[j]
            if masked != 0:
                d = 0
            e = table[d] * (1 - masked)
            es.append(e)
            total += e
        den = max(total, 1)
        ps = []
        for e in es:
            ps.append(min((e * 255 + den // 2) // den, 255))
        out = out[width:] + ps
        xs = xs[width:] + xs[:width]
        m = 0 if m >= period - 1 else max(min(m + 1, period - 1), 0)
        if r == rows - 1:       # makes the row loop a hardware loop
            break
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
