# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""Integer-only post-training quantization (the int8 scheme of TFLite and FPGA inference).

Notation: a real value ``r`` is represented by an integer ``q`` and a scale ``s``,
``r ~= s * q`` (symmetric, zero point 0).

* **Input**: ``s_in = max|x_calib| / 127``, ``q_x = clamp(floor(x / s_in + 1/2), -128, 127)``.
  This is the only float step and it runs on the host, before the FPGA.
* **Weights**: int8, symmetric, ``q_w = round(w / s_w)`` in ``[-127, 127]``. Hidden layers use
  one scale per output channel (``s_w[j] = max_i |w[j, i]| / 127``); the output layer uses
  one scale for the whole tensor so that all logits share a scale and argmax is meaningful.
* **Bias**: int32, ``q_b[j] = round(b[j] / (s_in * s_w[j]))``, i.e. on the accumulator's scale.
* **Accumulate**: ``acc[j] = q_b[j] + sum_i q_w[j, i] * q_x[i]`` exactly (the hardware sizes
  every adder from the value ranges, so this never overflows).
* **Requantize** (hidden layers): the real factor ``M[j] = s_in * s_w[j] / s_out`` is
  written as ``M0[j] * 2**-n[j]`` with an integer ``M0`` of ``multiplier_bits`` bits, and
  ``q_y = (acc * M0 + (1 << (n - 1))) >> n``: round half up. ``>>`` is Python's arithmetic
  (floor) shift, which siliconize implements exactly, so Python and hardware agree on negative
  values too.
* **Activation and clamp**: ``min(max(q_y, lo), hi)`` with ``[lo, hi] = [0, 127]`` after a
  ReLU (the ReLU *is* the lower clamp) and ``[-128, 127]`` otherwise. ``s_out`` comes from
  the calibration set: ``max |y_float| / 127``.
* **Conv2D** is a Dense layer over a sliding window: the same int8 weights (one scale per output
  channel), int32 bias, accumulation, requantization and clamp; zero padding is exact (zero point 0).
* **LSTM / GRU** (one layer, batch 1, zero initial state, a hardware loop over the time steps): the gate pre-activations
  are one Dense layer over ``[x_t, h]`` whose weights absorb both input scales (``w * s_x`` and ``u / 128``), requantized
  to an int8 table index; sigmoid and tanh are exact 256-entry tables (as in QLut) with *outputs* on a fixed 7-bit grid
  (sigmoid 0..128, tanh -127..127), so ``h`` is int8 with step 1/128. LSTM: ``c = (f * c) >> 7 + (i * g) >> 4`` with 10
  fractional bits (clamped to twice the calibrated range), ``h = (o * tanh(c)) >> 7``. GRU: ``n = tanh(xn + (r * hn) >> 7)``
  (the two halves of the n gate are separate rows), ``h = ((128 - z) * n + z * h) >> 7``. Sigmoid / tanh inputs are scaled
  to the calibrated range, limited to where the 7-bit output has saturated (6 and 3).
* **Upsample / transposed convolution**: nearest and bilinear resizing are taps ``out = sum(w_k * x[index_k]) >> 16`` with
  constant indexes and 16-bit fixed-point weights (the scale does not change); a transposed convolution is a zero
  insertion and padding (the same taps, weight 0 for a zero) and a stride-1 Conv2D with the flipped kernel.
* **Graph ops** (transformers, residual blocks; every tensor has its own scale ``s``, calibrated like a layer output):
  ``Add(a, b)`` is ``(a * Ma + b * Mb + (1 << (n - 1))) >> n`` with ``Ma = s_a / s_out`` and ``Mb = s_b / s_out``
  over one shared shift ``n``; ``Mul(a, b)`` and ``MatMul(a, b)`` accumulate ``a * b`` (int8 x int8, int32 sums) and
  requantize with ``M = s_a * s_b / s_out``. A constant operand is quantized to int8 with its own scale (broadcast
  to the tensor's shape). Transpose, Reshape, Slice and Concat only move values (a Concat first brings its inputs to
  the largest input scale). A ``Gather`` is the embedding table as int8 ROM indexed by the integer model input
  (scale: ``max|table| / 127``).
* **Softmax** (any axis, optional mask): per row, ``k = max - x`` indexes a 256-entry exp table, an integer sum and one
  division give uint8 probabilities (scale 1/255); excluded (masked) entries are exactly 0. A ``MatMul`` carries a constant
  ``alpha`` (the attention scale) in its requantization multiplier.
* **MaxPool** compares the int8 values (the scale is unchanged); **AvgPool** is
  ``(sum + k // 2) // k`` over the ``k`` values of a window (round half up, scale unchanged).
* **Output layer**: the int32 accumulators are the logits (scale ``s_in * s_w``); a ReLU on
  the output is ``max(acc, 0)``. The class is the first index of the maximum.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from ..types import type_for_range
from .graph import (ALIASES, GRU, LSTM, TAP_BITS, Activation, Add, Argmax, AvgPool, Concat, Conv2D, Dense, Gather, MatMul, MaxPool, ModelGraph, Mul, ReLU,
                    LayerNorm, RMSNorm, Softmax, UnsupportedLayer, Upsample, ZeroStuff, _Binary, _Reindex, _sigmoid, _windows, conv_sums)

INT8_MIN, INT8_MAX = -128, 127
WEIGHT_MAX = 127            # symmetric: -128 is never used for weights
INT32_MIN, INT32_MAX = -(1 << 31), (1 << 31) - 1


def quantize_multiplier(real: float, bits: int = 15) -> tuple[int, int]:
    """Return ``(m, n)`` with ``m * 2**-n ~= real``, ``2**(bits-1) <= m <= 2**bits`` and ``n >= 1``."""
    if not (real > 0 and math.isfinite(real)):
        raise ValueError(f"requantization multiplier must be positive and finite, got {real}")
    if bits < 2:
        raise ValueError("multiplier needs at least 2 bits")
    exp = math.floor(math.log2(real))           # 2**exp <= real < 2**(exp+1)
    n = bits - 1 - exp
    if n < 1:                                   # very large factor: keep the rounding term well defined
        n = 1
    if n > 62:
        raise ValueError(f"requantization multiplier {real} is too small to represent")
    m = int(math.floor(real * (1 << n) + 0.5))
    return m, n


def requantize(acc: int, m: int, n: int) -> int:
    """``round_half_up(acc * m / 2**n)`` with integers only (Python's ``>>`` floors)."""
    return (acc * m + (1 << (n - 1))) >> n


def clamp(v: int, lo: int, hi: int) -> int:
    return min(max(v, lo), hi)


def quantize_input_array(x, scale: float) -> np.ndarray:
    q = np.floor(np.asarray(x, dtype=np.float64) / scale + 0.5)
    return np.clip(q, INT8_MIN, INT8_MAX).astype(np.int64)


def _scale_for(maxabs: float, qmax: int) -> float:
    return float(maxabs) / qmax if maxabs > 0 else 1.0


def _interval_dot(weights, biases, in_ranges):
    """Exact value range of ``b + sum(w * x)`` for x in the given per-input ranges."""
    out = []
    for row, b in zip(weights, biases):
        lo = hi = b
        for w, (xlo, xhi) in zip(row, in_ranges):
            c = (w * xlo, w * xhi)
            lo += min(c)
            hi += max(c)
        out.append((lo, hi))
    return out


@dataclass
class QDense:
    """One Dense layer (plus an optional fused ReLU) in integer form."""

    weight: list[list[int]]           # int8, [out][in]
    bias: list[int]                   # int32, on the accumulator scale
    relu: bool
    in_scale: float
    weight_scale: list[float]         # one per output channel
    requant: list[tuple[int, int]] | None   # (M0, n) per output; None for the output layer
    out_scale: float                  # real value of one output step
    clamp: tuple[int, int] | None     # (lo, hi) after requantization
    in_ranges: list[tuple[int, int]] = field(default_factory=list)
    acc_ranges: list[tuple[int, int]] = field(default_factory=list)
    out_ranges: list[tuple[int, int]] = field(default_factory=list)
    rows: int = 1                     # > 1: applied to every row of a (rows, in_features) tensor
    src: tuple = (0,)                 # value numbers read and produced (0 = the model input), set by quantize
    out: int = 1

    @property
    def out_features(self) -> int:
        return len(self.weight)

    @property
    def in_features(self) -> int:
        return len(self.weight[0])

    def forward(self, q: np.ndarray) -> np.ndarray:
        """Integer reference on a batch ``(N, in)`` of int64 values."""
        w = np.asarray(self.weight, dtype=np.int64)
        acc = (q.reshape(len(q), self.rows, -1) @ w.T + np.asarray(self.bias, dtype=np.int64)).reshape(len(q), -1)
        if self.requant is None:
            return np.maximum(acc, 0) if self.relu else acc
        m = np.asarray([r[0] for r in self.requant], dtype=np.int64)
        n = np.asarray([r[1] for r in self.requant], dtype=np.int64)
        y = (acc.reshape(len(q), -1, len(m)) * m + (np.int64(1) << (n - 1))) >> n   # numpy >> on int64 floors, like Python
        lo, hi = self.clamp
        return np.clip(y, lo, hi).reshape(len(q), -1)


@dataclass
class QReLU:
    """A ReLU that does not directly follow a Dense layer: ``max(x, 0)``, scale unchanged."""

    in_ranges: list[tuple[int, int]] = field(default_factory=list)
    out_ranges: list[tuple[int, int]] = field(default_factory=list)
    src: tuple = (0,)
    out: int = 1

    def forward(self, q):
        return np.maximum(q, 0)


@dataclass
class QConv:
    """One Conv2D layer (plus an optional fused ReLU), integer form; weights are [out][in * kh * kw]."""

    weight: list[list[int]]
    bias: list[int]
    relu: bool
    in_scale: float
    weight_scale: list[float]
    requant: list[tuple[int, int]]
    out_scale: float
    clamp: tuple[int, int]
    in_shape: tuple
    out_shape: tuple
    kernel: tuple
    stride: tuple
    padding: tuple
    in_ranges: list[tuple[int, int]] = field(default_factory=list)
    acc_ranges: list[tuple[int, int]] = field(default_factory=list)
    out_ranges: list[tuple[int, int]] = field(default_factory=list)
    src: tuple = (0,)
    out: int = 1
    groups: int = 1
    dilation: tuple = (1, 1)

    @property
    def out_features(self) -> int:
        return int(np.prod(self.out_shape))

    def forward(self, q: np.ndarray) -> np.ndarray:
        c, h, w = self.in_shape
        (ph, pw), (kh, kw) = self.padding, self.kernel
        maps = np.pad(q.reshape(-1, c, h, w), ((0, 0), (0, 0), (ph, ph), (pw, pw)))
        win = _windows(maps.reshape(len(maps), -1), (c, h + 2 * ph, w + 2 * pw), kh, kw, *self.stride, *self.dilation)
        wt = np.asarray(self.weight, dtype=np.int64).reshape(len(self.weight), c // self.groups, kh, kw)
        acc = conv_sums(win, wt, self.groups) + np.asarray(self.bias, dtype=np.int64)[None, :, None, None]
        m = np.asarray([r[0] for r in self.requant], dtype=np.int64)[None, :, None, None]
        n = np.asarray([r[1] for r in self.requant], dtype=np.int64)[None, :, None, None]
        y = (acc * m + (np.int64(1) << (n - 1))) >> n
        return np.clip(y, *self.clamp).reshape(len(q), -1)


@dataclass
class QLut:
    """Any elementwise nonlinearity: ``table[q + 128]`` is the int8 result for the int8 input ``q``.

    Exact by construction: the 256 entries are the float function of the dequantized input, requantized
    (round half up, clamped to int8) to the output scale. One mechanism for every op.
    """

    op: str
    table: list[int]
    in_scale: float
    out_scale: float
    in_ranges: list[tuple[int, int]] = field(default_factory=list)
    out_ranges: list[tuple[int, int]] = field(default_factory=list)
    src: tuple = (0,)
    out: int = 1

    def forward(self, q):
        return np.asarray(self.table, dtype=np.int64)[q - INT8_MIN]


@dataclass
class QPool:
    """MaxPool or AvgPool on int8 feature maps (the scale does not change)."""

    kind: str                          # "max" | "avg"
    size: tuple
    stride: tuple
    in_shape: tuple
    out_shape: tuple
    in_ranges: list[tuple[int, int]] = field(default_factory=list)
    out_ranges: list[tuple[int, int]] = field(default_factory=list)
    src: tuple = (0,)
    out: int = 1

    def forward(self, q: np.ndarray) -> np.ndarray:
        win = _windows(q, self.in_shape, *self.size, *self.stride)
        if self.kind == "max":
            y = win.max(axis=(-2, -1))
        else:
            k = self.size[0] * self.size[1]
            y = (win.sum(axis=(-2, -1)) + k // 2) // k
        return y.reshape(len(q), -1)


NORM_FRAC = 8                  # fractional bits of the normalized value z
NORM_GAIN_BITS = 8             # fractional bits of the integer gain
SOFTMAX_ONE = 65535            # table entry for a zero difference
SOFTMAX_OUT = 255              # probability 1.0


@dataclass
class QNorm:
    """LayerNorm (``center``) or RMSNorm on an int8 vector, requantized to int8; see the module docstring."""

    center: bool
    in_scale: float
    out_scale: float
    gains: list[int]                  # round(weight / out_scale * 2**NORM_GAIN_BITS)
    offsets: list[int]                # round(bias / out_scale * 2**(NORM_FRAC + NORM_GAIN_BITS))
    eps_term: int                     # epsilon on the integer scale, added under the root
    root_min: int                     # isqrt(eps_term): the least possible root
    root_bits: int                    # isqrt needs this many result bits
    recip: int                        # round(sqrt(n) * 2**(NORM_FRAC + recip_shift))
    recip_shift: int
    zmax: int                         # |z| bound (clamp that never acts; it bounds the widths)
    in_ranges: list[tuple[int, int]] = field(default_factory=list)
    out_ranges: list[tuple[int, int]] = field(default_factory=list)
    src: tuple = (0,)
    out: int = 1

    @property
    def n(self) -> int:
        return len(self.gains)

    def forward(self, q: np.ndarray) -> np.ndarray:
        n = self.n
        q = q.reshape(len(q), -1, n)                          # every row of a (rows, features) tensor
        d = n * q - q.sum(axis=2, keepdims=True) if self.center else q
        sq = self.eps_term + (d * d).sum(axis=2)
        root = np.maximum([[math.isqrt(int(v)) for v in row] for row in sq], self.root_min).astype(np.int64)
        inv = self.recip // root
        z = np.clip((d * inv[:, :, None] + (1 << (self.recip_shift - 1))) >> self.recip_shift, -self.zmax, self.zmax)
        shift = NORM_FRAC + NORM_GAIN_BITS
        y = (z * np.asarray(self.gains, dtype=np.int64) + np.asarray(self.offsets, dtype=np.int64) + (1 << (shift - 1))) >> shift
        return np.clip(y, INT8_MIN, INT8_MAX).reshape(len(q), -1)


def softmax_table(scale: float) -> list[int]:
    """``round(65535 * exp(-scale * k))`` for every int8 difference ``k`` = 0..255."""
    return [int(math.floor(SOFTMAX_ONE * math.exp(-scale * k) + 0.5)) for k in range(256)]


@dataclass
class QSoftmax:
    """Softmax over the last axis of an int8 tensor (rows of ``width``) to uint8 probabilities (scale 1/255).
    ``mask`` (0/1 per element of the first ``len(mask) // width`` rows, repeated down the tensor) excludes entries:
    their probability is exactly zero and they take no part in the maximum."""

    in_scale: float
    table: list[int]
    width: int
    mask: list[int]
    out_scale: float = 1.0 / SOFTMAX_OUT
    in_ranges: list[tuple[int, int]] = field(default_factory=list)
    out_ranges: list[tuple[int, int]] = field(default_factory=list)
    src: tuple = (0,)
    out: int = 1

    def forward(self, q: np.ndarray) -> np.ndarray:
        q = q.reshape(len(q), -1, self.width)
        masked = np.resize(np.asarray(self.mask, dtype=bool).reshape(-1, self.width), q.shape[1:])
        top = np.where(masked, -(1 << 20), q).max(axis=2, keepdims=True)
        index = np.where(masked, 0, top - q)
        e = np.asarray(self.table, dtype=np.int64)[index] * ~masked
        total = np.maximum(e.sum(axis=2, keepdims=True), 1)
        return np.minimum((e * SOFTMAX_OUT + total // 2) // total, SOFTMAX_OUT).reshape(len(q), -1)


def _quantize_norm(layer, scale, ranges, out_scale) -> QNorm:
    n, center = len(layer.weight), isinstance(layer, LayerNorm)
    lo, hi = min(r[0] for r in ranges), max(r[1] for r in ranges)
    # epsilon on the integer scale: LayerNorm sums (n x - sum)^2 = n^3 var, RMSNorm sums x^2 = n mean(x^2)
    eps_term = max(1, int(round((n ** 3 if center else n) * layer.eps / scale ** 2)))
    dmax = n * (hi - lo) if center else max(abs(lo), abs(hi))
    root_max = math.isqrt(eps_term + n * dmax * dmax)
    shift = root_max.bit_length() + 2                      # the reciprocal keeps >= 10 bits at the largest root
    gains = [int(np.rint(w / out_scale * (1 << NORM_GAIN_BITS))) for w in layer.weight]
    bias = layer.bias if center else np.zeros(n)
    offsets = [int(np.rint(b / out_scale * (1 << (NORM_FRAC + NORM_GAIN_BITS)))) for b in bias]
    return QNorm(center, scale, out_scale, gains, offsets, eps_term, math.isqrt(eps_term), root_max.bit_length(),
                 int(np.rint(math.sqrt(n) * (1 << (NORM_FRAC + shift)))), shift,
                 int(math.ceil(math.sqrt(n) * (1 << NORM_FRAC))) + 1, ranges, [(INT8_MIN, INT8_MAX)] * len(ranges))


SIGMOID_LIMIT, TANH_LIMIT = 6.0, 3.0   # beyond these a sigmoid / tanh with a 7-bit output has saturated
GATE_FRAC = 7                         # fractional bits of every gate output and of h
CELL_FRAC = 10                        # fractional bits of the LSTM cell state


@dataclass
class QGather:
    """Resampling taps (Upsample, the zero insertion of a transposed convolution): see ``folded._gather``."""

    index: list[list[int]]
    weights: list[list[int]]
    shift: int
    in_shape: tuple
    out_shape: tuple
    what: str
    in_ranges: list[tuple[int, int]] = field(default_factory=list)
    out_ranges: list[tuple[int, int]] = field(default_factory=list)
    src: tuple = (0,)
    out: int = 1

    def forward(self, q):
        idx, w = np.asarray(self.index), np.asarray(self.weights, dtype=np.int64)
        return ((q[:, idx] * w).sum(axis=-1) + (1 << (self.shift - 1))) >> self.shift


@dataclass
class QRecurrent:
    """LSTM or GRU in integer form (see the module docstring); one Dense-like matrix over ``[x_t, h]``."""

    cell: str                         # "lstm" | "gru"
    steps: int
    feats: int
    hid: int
    sequence: bool
    weights: list[list[int]]          # int8 rows over [x_t, h]: LSTM i f g o; GRU r z, n (input part), n (hidden part)
    biases: list[int]
    mults: list[int]                  # M0 << (shift - n) per row
    shift: int
    in_scale: float
    row_scale: list[float]
    tables: dict                      # name -> 256 entries: "sig", and "tanh_g" "tanh_c" (LSTM) or "tanh_n" (GRU)
    scales: dict                      # name -> real value of one step of the table input
    cell_max: int = 0                 # LSTM: clamp of c
    cell_requant: tuple = (1, 1)      # LSTM: (M0, n) from c to the int8 input of tanh_c
    out_scale: float = 1.0 / (1 << GATE_FRAC)
    in_ranges: list[tuple[int, int]] = field(default_factory=list)
    out_ranges: list[tuple[int, int]] = field(default_factory=list)
    src: tuple = (0,)
    out: int = 1

    def forward(self, q):
        n, hid, one = len(q), self.hid, 1 << GATE_FRAC
        seq = q.reshape(n, self.steps, self.feats)
        w, b, m = (np.asarray(v, dtype=np.int64) for v in (self.weights, self.biases, self.mults))
        table = {k: np.asarray(v, dtype=np.int64) for k, v in self.tables.items()}
        h = np.zeros((n, hid), dtype=np.int64)
        c = np.zeros((n, hid), dtype=np.int64)
        outs = []
        for t in range(self.steps):
            acc = np.concatenate([seq[:, t], h], axis=1) @ w.T + b
            g = np.clip((acc * m + (1 << (self.shift - 1))) >> self.shift, INT8_MIN, INT8_MAX)
            a, b1, c1, d = (g[:, k * hid:(k + 1) * hid] for k in range(4))
            if self.cell == "lstm":
                i, f, o, gg = table["sig"][a + 128], table["sig"][b1 + 128], table["sig"][d + 128], table["tanh_g"][c1 + 128]
                c = ((f * c + (one >> 1)) >> GATE_FRAC) + (
                    (i * gg + (1 << (2 * GATE_FRAC - CELL_FRAC - 1))) >> (2 * GATE_FRAC - CELL_FRAC))
                c = np.clip(c, -self.cell_max, self.cell_max)
                cm, cn = self.cell_requant
                ct = np.clip((c * cm + (1 << (cn - 1))) >> cn, INT8_MIN, INT8_MAX)
                h = (o * table["tanh_c"][ct + 128] + (one >> 1)) >> GATE_FRAC
            else:
                r, z = table["sig"][a + 128], table["sig"][b1 + 128]
                pre = np.clip(c1 + ((r * d + (one >> 1)) >> GATE_FRAC), INT8_MIN, INT8_MAX)
                h = ((one - z) * table["tanh_n"][pre + 128] + z * h + (one >> 1)) >> GATE_FRAC
            outs.append(h)
        return np.concatenate(outs, axis=1) if self.sequence else h

    @property
    def out_features(self) -> int:
        return len(self.out_ranges)


def _lut_table(fn, in_scale, out_scale, lo=INT8_MIN, hi=INT8_MAX):
    """The 256 entries of ``fn`` over the dequantized int8 inputs, requantized (round half up) and clamped."""
    return [clamp(int(math.floor(v / out_scale + 0.5)), lo, hi) for v in fn(in_scale * np.arange(INT8_MIN, INT8_MAX + 1))]


def _quantize_recurrent(layer, scale, calib, per_channel, multiplier_bits) -> QRecurrent:
    """Quantize an LSTM / GRU whose input has step ``scale``; ``calib`` are the float inputs (N, steps * features)."""
    trace = {}
    layer.forward(calib, trace)
    peak = {k: max(float(np.max(np.abs(a))) for a in v) for k, v in trace.items()}
    n, one = layer.hidden, float(1 << GATE_FRAC)
    lstm = isinstance(layer, LSTM)
    # one Dense over [x_t, h]: the input scales move into the weights, so the two halves share one accumulator scale
    rows = [(np.concatenate([layer.w_ih[k * n:(k + 1) * n] * scale, layer.w_hh[k * n:(k + 1) * n] / one], axis=1),
             (layer.b_ih + layer.b_hh)[k * n:(k + 1) * n]) for k in range(layer.GATES)]
    if not lstm:                                # the n gate: input part and hidden part are separate rows
        rows[2] = (np.concatenate([layer.w_ih[2 * n:] * scale, np.zeros((n, n))], axis=1), layer.b_ih[2 * n:])
        rows.append((np.concatenate([np.zeros((n, layer.features)), layer.w_hh[2 * n:] / one], axis=1), layer.b_hh[2 * n:]))
    qw, row_scale = _quantize_weights(np.concatenate([r[0] for r in rows]), per_channel, False)
    qb = [int(np.rint(b / s)) for b, s in zip(np.concatenate([r[1] for r in rows]), row_scale)]
    s_sig = _scale_for(min(peak["sigmoid"], SIGMOID_LIMIT), INT8_MAX)
    s_tanh = _scale_for(min(peak["tanh"], TANH_LIMIT), INT8_MAX)
    # the table-input step of each gate row: i f g o (LSTM) / r z n_x n_h (GRU)
    target = [s_sig] * (2 * n) + [s_tanh] * n + [s_sig] * n if lstm else [s_sig] * (2 * n) + [s_tanh] * (2 * n)
    requant = [quantize_multiplier(s / t, multiplier_bits) for s, t in zip(row_scale, target)]
    shift = max(k for _, k in requant)
    mults = [m << (shift - k) for m, k in requant]
    tables, scales = {"sig": _lut_table(_sigmoid, s_sig, 1 / one, 0, 1 << GATE_FRAC)}, {"sig": s_sig}
    if lstm:
        s_cell = _scale_for(min(peak["cell"], TANH_LIMIT), INT8_MAX)
        tables["tanh_g"] = _lut_table(np.tanh, s_tanh, 1 / one, -127, 127)
        tables["tanh_c"] = _lut_table(np.tanh, s_cell, 1 / one, -127, 127)
        scales.update(tanh_g=s_tanh, tanh_c=s_cell)
        cell_max = int(math.ceil(max(2.0 * peak["cell"], 1.0) * (1 << CELL_FRAC)))
        cell_requant = quantize_multiplier(1.0 / (1 << CELL_FRAC) / s_cell, multiplier_bits)
    else:
        tables["tanh_n"] = _lut_table(np.tanh, s_tanh, 1 / one, -127, 127)
        scales["tanh_n"] = s_tanh
        cell_max, cell_requant = 0, (1, 1)
    return QRecurrent("lstm" if lstm else "gru", layer.steps, layer.features, n, layer.sequence, qw, qb, mults, shift,
                      scale, row_scale, tables, scales, cell_max, cell_requant,
                      in_ranges=[(INT8_MIN, INT8_MAX)] * layer.in_features, out_ranges=[(-127, 127)] * layer.out_features)


def _quantize_gather(layer, ranges) -> QGather:
    taps = layer.taps(TAP_BITS)
    lo, hi = min(r[0] for r in ranges), max(r[1] for r in ranges)
    if isinstance(layer, ZeroStuff):
        lo, hi = min(lo, 0), max(hi, 0)
    return QGather([t[0] for t in taps], [t[1] for t in taps], TAP_BITS, layer.in_shape, layer.out_shape(layer.in_shape),
                   layer.describe(), ranges, [(lo, hi)] * len(taps))


def _requant_array(acc, m, n):
    """``requantize`` on an int64 array (numpy ``>>`` floors, like Python's)."""
    return (acc * m + (np.int64(1) << (n - 1))) >> n


@dataclass
class QBinary:
    """``Add``: ``(a * mult_a + b * mult_b + half) >> shift``; ``Mul``: ``(a * b * mult_a + half) >> shift``; both
    clamped to int8. ``const`` (int8 values, flat) replaces the second operand when it is a constant."""

    op: str                            # "add" | "mul"
    mult_a: int
    mult_b: int
    shift: int
    const: list[int] | None
    const_scale: float | None
    out_scale: float
    in_ranges: list[tuple[int, int]] = field(default_factory=list)
    out_ranges: list[tuple[int, int]] = field(default_factory=list)
    src: tuple = (0,)
    out: int = 1

    def forward(self, a, b=None):
        b = np.asarray(self.const, dtype=np.int64)[None, :] if self.const is not None else b
        acc = a * b * self.mult_a if self.op == "mul" else a * self.mult_a + b * self.mult_b
        return np.clip(_requant_array(acc, 1, self.shift), INT8_MIN, INT8_MAX)


@dataclass
class QMatMul:
    """``a @ b`` for int8 tensors (..., M, K) @ (..., K, N): int32 sums, ``(acc * mult + half) >> shift``, int8."""

    shape_a: tuple
    shape_b: tuple
    mult: int
    shift: int
    out_scale: float
    in_ranges: list[tuple[int, int]] = field(default_factory=list)
    out_ranges: list[tuple[int, int]] = field(default_factory=list)
    src: tuple = (0,)
    out: int = 1

    @property
    def dims(self) -> tuple:
        """(batch, M, K, N)."""
        return int(np.prod(self.shape_a[:-2])), self.shape_a[-2], self.shape_a[-1], self.shape_b[-1]

    def forward(self, a, b):
        acc = np.matmul(a.reshape(len(a), *self.shape_a), b.reshape(len(b), *self.shape_b)).reshape(len(a), -1)
        return np.clip(_requant_array(acc, self.mult, self.shift), INT8_MIN, INT8_MAX)


@dataclass
class QReindex:
    """Transpose / Slice / Concat: ``out[j] = concat(inputs)[index[j]]`` (wiring, scale unchanged)."""

    index: list[int]
    out_scale: float
    in_ranges: list[tuple[int, int]] = field(default_factory=list)
    out_ranges: list[tuple[int, int]] = field(default_factory=list)
    src: tuple = (0,)
    out: int = 1

    def forward(self, *qs):
        return np.concatenate(qs, axis=1)[:, np.asarray(self.index, dtype=np.int64)]


@dataclass
class QRescale:
    """``clamp((x * mult + half) >> shift)``: an int8 tensor on another scale (the inputs of a Concat)."""

    mult: int
    shift: int
    out_scale: float
    in_ranges: list[tuple[int, int]] = field(default_factory=list)
    out_ranges: list[tuple[int, int]] = field(default_factory=list)
    src: tuple = (0,)
    out: int = 1

    def forward(self, q):
        return np.clip(_requant_array(q, self.mult, self.shift), INT8_MIN, INT8_MAX)


@dataclass
class QEmbed:
    """Token embedding: the int8 table (a ROM), one row per integer id of the model input."""

    table: list[list[int]]
    out_scale: float
    in_ranges: list[tuple[int, int]] = field(default_factory=list)
    out_ranges: list[tuple[int, int]] = field(default_factory=list)
    src: tuple = (0,)
    out: int = 1

    def forward(self, ids):
        return np.asarray(self.table, dtype=np.int64)[ids].reshape(len(ids), -1)


@dataclass
class QuantizedModel:
    """An integer-only model ready for code generation."""

    in_features: int
    input_scale: float
    stages: list
    argmax: bool                       # the source model itself ended with argmax
    float_graph: ModelGraph
    multiplier_bits: int = 15
    per_channel: bool = True
    weight_bits: int = 8
    input_ids: int | None = None       # the input is integer token ids below this value (not int8 features)
    output_scale: float = 1.0          # real value of one output step

    # -- properties ---------------------------------------------------------------------
    @property
    def folded(self) -> bool:
        """Does the model have feature-map layers (code generation then uses one hardware loop per layer)?"""
        return any(isinstance(s, (QConv, QPool, QGather)) for s in self.stages)

    @property
    def in_shape(self):
        return self.float_graph.in_shape

    @property
    def out_features(self) -> int:
        return len(self.stages[-1].out_ranges)

    @property
    def logit_scale(self) -> float:
        return self.output_scale

    @property
    def logit_ranges(self) -> list[tuple[int, int]]:
        return self.stages[-1].out_ranges

    # -- integer inference (reference; the generated module must agree exactly) --------
    def quantize_input(self, x) -> np.ndarray:
        if self.input_ids is not None:
            return np.rint(np.asarray(x, dtype=np.float64)).astype(np.int64)
        return quantize_input_array(x, self.input_scale)

    def forward_int(self, q, scores: bool = False) -> np.ndarray:
        """Integer logits for already-quantized int8 inputs ``(N, in)`` or ``(in,)``.

        With a final Softmax the result is its uint8 probabilities; ``scores=True`` returns its int8 input
        instead (what the class is the argmax of).
        """
        q = np.asarray(q, dtype=np.int64)
        single = q.ndim == 1
        q = np.atleast_2d(q)
        lo, hi = (0, self.input_ids - 1) if self.input_ids is not None else (INT8_MIN, INT8_MAX)
        if q.min(initial=lo) < lo or q.max(initial=hi) > hi:
            raise ValueError(f"quantized inputs must be {'token ids' if self.input_ids is not None else 'int8 values'}"
                             f" in [{lo}, {hi}]")
        vals = {0: q}
        stages = self.stages[:-1] if scores and isinstance(self.stages[-1], QSoftmax) else self.stages
        for s in stages:
            vals[s.out] = s.forward(*[vals[v] for v in s.src])
        q = vals[stages[-1].out]
        return q[0] if single else q

    def predict_int(self, x, quantized: bool = False) -> np.ndarray:
        """Class indices (first maximum) from float features, or int8 ones with ``quantized=True``."""
        q = np.asarray(x) if quantized else self.quantize_input(x)
        return np.argmax(self.forward_int(q, scores=True), axis=-1)

    def logits_float(self, x) -> np.ndarray:
        """Dequantized logits (``logit_scale * int logits``) for float inputs."""
        return self.forward_int(self.quantize_input(x)) * self.logit_scale

    # -- code generation ------------------------------------------------------------------
    def to_siliconize_source(self, top_name: str = "classify", outputs: str = "both", board=None, **kwargs) -> str:
        """The generated module.  With a `board` whose device RAM the weights would overflow and which has an SDRAM, the
        weights move to external memory (siliconize.ml.streamed): the module is then a stream design."""
        from . import streamed
        from .codegen import generate_source

        if streamed.streams_weights(self, board) and not kwargs.get("runtime_weights"):
            return streamed.generate_source(self, top_name, title=kwargs.get("title"))

        return generate_source(self, top_name, outputs=outputs, **kwargs)

    def runtime_tables(self) -> dict[str, list[int]]:
        """The words of the run-time tables of a ``runtime_weights=True`` module (name -> words): this network's weights,
        biases and requantization numbers. Two models of one shape (the same layer sizes and ReLUs) have the same names
        and depths, so either one's words fit a bitstream built from the other's module."""
        from .codegen import runtime_tables

        return runtime_tables(self)

    def load_weights(self, target):
        """Write this network's weights into a board that holds a ``runtime_weights=True`` design (any network of the same
        shape): `target` is a :class:`siliconize.host.Board` or a ``siliconize.device`` handle on a board (``dev.board``).
        Refuses a network of another shape or with values the bitstream cannot hold (before changing anything on the board)."""
        board = getattr(target, "board", target)
        words = self.runtime_tables()
        have = [t["name"] for t in (board.lay.get("tables") or {"list": []})["list"]]
        if sorted(have) != sorted(words):
            raise ValueError(f"this network has tables {sorted(words)} but the board's design has {sorted(have)}: "
                             "another shape (or not a runtime_weights design)")
        board.load_tables(words)

    def write(self, path, top_name: str | None = None, outputs: str = "both", **kwargs):
        """Write the module. With a `board` the layout is chosen for its FPGA (`device` defaults to it) and checked
        with the fit estimate of that board (fitloop.py): while the design does not fit, more stages move to loops."""
        from pathlib import Path

        from . import fitloop, layout, streamed

        path = Path(path)
        top = top_name or path.stem.replace("-", "_")
        path.parent.mkdir(parents=True, exist_ok=True)
        board = kwargs.get("board")
        if board is not None and kwargs.get("device") is None:
            kwargs["device"] = layout.board_device(board)

        def write_with(min_ram):
            path.write_text(self.to_siliconize_source(top, outputs=outputs, min_ram=min_ram, **kwargs))

        if board is None or kwargs.get("runtime_weights") or streamed.streams_weights(self, board):
            write_with(0)
        else:
            fitloop.write_fitted(self, path, top, board, kwargs["device"], write_with)
        if streamed.streams_weights(self, board) and not kwargs.get("runtime_weights"):     # the weights go to the board's memory: its image
            path.with_name(f"{path.stem}_weights.bin").write_bytes(bytes(streamed.image_bytes(self)))
        return path


def _best_scale(w, wmax, weight_bits):
    """Scale of the weights ``w``: max/qmax for 8 bits; below 8 bits the clipping point that minimizes the squared
    rounding error (a few outliers otherwise leave the 15 levels of int4 mostly unused)."""
    top = float(np.max(np.abs(w)))
    if weight_bits >= 8 or top == 0:
        return _scale_for(top, wmax)
    errs = [(float(np.sum((w - np.clip(np.rint(w / s), -wmax, wmax) * s) ** 2)), s)
            for s in (top * f / wmax for f in np.linspace(0.4, 1.0, 31))]
    return float(min(errs)[1])


def _quantize_weights(w, per_channel, tensor_scale_for_all, weight_bits=8):
    """Signed ``weight_bits`` weights (symmetric, ``+-(2**(bits-1) - 1)``) of a (out, ...) tensor flattened to
    (out, n), and their per-channel scales."""
    wmax = (1 << (weight_bits - 1)) - 1
    w = w.reshape(w.shape[0], -1)
    if per_channel and not tensor_scale_for_all:
        scales = [_best_scale(row, wmax, weight_bits) for row in w]
    else:
        scales = [_best_scale(w, wmax, weight_bits)] * w.shape[0]
    qw = [[int(v) for v in np.clip(np.rint(row / s), -wmax, wmax)] for row, s in zip(w, scales)]
    return qw, scales


@dataclass
class _Val:
    """A tensor while quantizing: its value number (0 = the model input), the float activations on the calibration
    set (N, size), its scale and the integer range of every element."""

    vid: int
    x: np.ndarray
    scale: float
    ranges: list


def _lohi(ranges):
    return np.asarray([r[0] for r in ranges], dtype=np.int64), np.asarray([r[1] for r in ranges], dtype=np.int64)


def _clip_ranges(lo, hi, mult, shift):
    """Int8 ranges of ``(acc * mult + half) >> shift`` clamped, for accumulator bounds ``lo`` .. ``hi``."""
    lo, hi = (np.clip(_requant_array(v, mult, shift), INT8_MIN, INT8_MAX) for v in (lo, hi))
    return [(int(a), int(b)) for a, b in zip(lo.reshape(-1), hi.reshape(-1))]


def _quantize_binary(layer, a, b, bits):
    """``Add`` / ``Mul`` of two tensors, or of a tensor and a constant (``b`` is None): the stage."""
    if layer.const is not None:
        c = np.broadcast_to(layer.const, layer.in_shapes[0]).reshape(-1)
        cs = _scale_for(np.max(np.abs(c)), WEIGHT_MAX)
        qc = [int(v) for v in np.clip(np.rint(c / cs), -WEIGHT_MAX, WEIGHT_MAX)]
        b, y = _Val(-1, None, cs, [(v, v) for v in qc]), layer.forward(a.x)
    else:
        qc, cs, y = None, None, layer.forward(a.x, b.x)
    out_scale = _scale_for(np.max(np.abs(y)), INT8_MAX)
    (alo, ahi), (blo, bhi) = _lohi(a.ranges), _lohi(b.ranges)
    if isinstance(layer, Mul):
        mult_a, shift = quantize_multiplier(a.scale * b.scale / out_scale, bits)
        mult_b, mult = 0, mult_a
        prods = np.stack([alo * blo, alo * bhi, ahi * blo, ahi * bhi])
        acc_lo, acc_hi = prods.min(axis=0), prods.max(axis=0)
    else:
        (mult_a, na), (mult_b, nb) = (quantize_multiplier(v.scale / out_scale, bits) for v in (a, b))
        shift = max(na, nb)
        mult_a, mult_b, mult = mult_a << (shift - na), mult_b << (shift - nb), 1
        acc_lo, acc_hi = alo * mult_a + blo * mult_b, ahi * mult_a + bhi * mult_b
    if max(np.max(np.abs(acc_lo)), np.max(np.abs(acc_hi))) * mult >= 1 << 62:
        raise UnsupportedLayer(f"{layer.describe()}: accumulator range too large for the int64 reference")
    return QBinary("mul" if isinstance(layer, Mul) else "add", mult_a, mult_b, shift, qc, cs, out_scale, [],
                   _clip_ranges(acc_lo, acc_hi, mult, shift)), y


def _quantize_matmul(layer, a, b, bits):
    """``a @ b`` of two int8 tensors: the stage."""
    sa, sb = layer.in_shapes
    y = layer.forward(a.x, b.x)
    out_scale = _scale_for(np.max(np.abs(y)), INT8_MAX)
    mult, shift = quantize_multiplier(layer.alpha * a.scale * b.scale / out_scale, bits)
    batch = int(np.prod(sa[:-2]))
    alo, ahi = (v.reshape(batch, *sa[-2:]) for v in _lohi(a.ranges))
    blo, bhi = (v.reshape(batch, *sb[-2:]) for v in _lohi(b.ranges))
    prods = np.stack([al[:, :, :, None] * bl[:, None, :, :] for al in (alo, ahi) for bl in (blo, bhi)])   # (4, B, M, K, N)
    acc_lo, acc_hi = prods.min(axis=0).sum(axis=2), prods.max(axis=0).sum(axis=2)
    if max(np.max(np.abs(acc_lo)), np.max(np.abs(acc_hi))) * mult >= 1 << 62:
        raise UnsupportedLayer("MatMul: accumulator range too large for the int64 reference")
    return QMatMul(tuple(sa), tuple(sb), mult, shift, out_scale, [], _clip_ranges(acc_lo, acc_hi, mult, shift)), y


def _quantize_softmax(layer, v, emit):
    """Softmax over ``layer.axis`` of an int8 tensor: the stage, between two wiring stages that move the axis last and
    back when it is not the last one. Returns the output value."""
    shape = tuple(layer.in_shapes[0])
    axis = layer.axis % len(shape)
    perm = [a for a in range(len(shape)) if a != axis] + [axis]
    last = axis == len(shape) - 1
    y = layer.forward(v.x)
    mask = np.zeros(shape, dtype=bool) if layer.mask is None else np.broadcast_to(layer.mask, shape)

    def wire(src, index, scale, x):
        ranges = [src.ranges[k] for k in index]
        return emit(QReindex([int(k) for k in index], scale, [], ranges), [src], x, scale)

    positions = np.arange(int(np.prod(shape))).reshape(shape)
    if not last:
        index = positions.transpose(perm).reshape(-1)
        to_last = lambda a: a.reshape(len(a), *shape).transpose(0, *[p + 1 for p in perm]).reshape(len(a), -1)  # noqa: E731
        v = wire(v, index, v.scale, to_last(v.x))
        mask = mask.transpose(perm)
    rows = mask.reshape(-1, mask.shape[-1])
    period = next(p for p in range(1, len(rows) + 1)
                  if len(rows) % p == 0 and np.all(rows == np.resize(rows[:p], rows.shape)))
    stage = QSoftmax(v.scale, softmax_table(v.scale), rows.shape[1], [int(m) for m in rows[:period].reshape(-1)],
                     in_ranges=[], out_ranges=[(0, SOFTMAX_OUT)] * len(v.ranges))
    out = emit(stage, [v], y if last else to_last(y), 1.0 / SOFTMAX_OUT)
    if not last:
        back = np.arange(positions.size).reshape([shape[p] for p in perm]).transpose(np.argsort(perm)).reshape(-1)
        out = wire(out, back, out.scale, y)
    return out


def _quantize_embedding(layer, ids, vocab):
    """``Gather`` on the integer ids: the int8 table as a ROM."""
    scale = _scale_for(np.max(np.abs(layer.table)), WEIGHT_MAX)
    table = np.clip(np.rint(layer.table / scale), -WEIGHT_MAX, WEIGHT_MAX).astype(np.int64)
    reachable = table[:vocab]
    padded = np.zeros((1 << type_for_range(0, vocab - 1).width, table.shape[1]), dtype=np.int64)   # every id of the port
    rows = min(len(table), len(padded))
    padded[:rows] = table[:rows]
    column = [(int(lo), int(hi)) for lo, hi in zip(reachable.min(axis=0), reachable.max(axis=0))]
    return QEmbed(padded.tolist(), scale, [], column * len(ids.ranges)), layer.forward(ids.x)


def quantize(graph: ModelGraph, calib_x, multiplier_bits: int = 15, per_channel: bool = True,
             weight_bits: int = 8) -> QuantizedModel:
    """Post-training quantization of ``graph`` using the calibration inputs ``calib_x`` (N, in).

    ``weight_bits`` (2..8, default 8) is the width of the Dense/Conv weights; activations stay int8.
    """
    if not 2 <= weight_bits <= 8:
        raise ValueError("weight_bits must be between 2 and 8")
    calib_x = np.atleast_2d(np.asarray(calib_x, dtype=np.float64))
    if calib_x.shape[1] != graph.in_features:
        raise ValueError(f"calibration data has {calib_x.shape[1]} features, the model expects {graph.in_features}")
    layers = graph.layers
    argmax = graph.ends_with_argmax
    n_layers = len(layers) - argmax
    t = n_layers                                      # the Dense layer behind the output (through ReLUs and reshapes)
    while t > 0 and isinstance(layers[t - 1], (ReLU, *ALIASES)):
        t = graph.sources(t - 1)[0]
    output_dense = t - 1 if t > 0 and isinstance(layers[t - 1], Dense) else None

    input_scale = _scale_for(np.max(np.abs(calib_x)), INT8_MAX)
    vocab = graph.input_vocab
    if vocab is None:
        scale, ranges = input_scale, [(INT8_MIN, INT8_MAX)] * graph.in_features
    else:                                             # integer token ids: no scale, exact ranges
        if calib_x.min() < 0 or calib_x.max() >= vocab or np.any(calib_x != np.rint(calib_x)):
            raise ValueError(f"calibration token ids must be integers in [0, {vocab - 1}]")
        input_scale, scale, ranges = 1.0, 1.0, [(0, vocab - 1)] * graph.in_features
    env = {0: _Val(0, calib_x, scale, ranges)}        # tensor number -> value
    stages: list = []

    def emit(stage, inputs, x, scale):
        stage.src, stage.out = tuple(v.vid for v in inputs), len(stages) + 1
        stage.in_ranges = [r for v in inputs for r in v.ranges] if len(inputs) > 1 else inputs[0].ranges
        stages.append(stage)
        return _Val(stage.out, x, scale, stage.out_ranges)

    def fused_relu(i):
        """The layer index of a ReLU that directly follows layer ``i`` (through reshapes), or None."""
        j = i + 1
        while j < n_layers and isinstance(layers[j], ALIASES) and graph.sources(j) == (j,) and graph.uses[j] == 1:
            j += 1
        if j < n_layers and isinstance(layers[j], ReLU) and graph.sources(j) == (j,) and graph.uses[j] == 1 \
                and graph.uses[i + 1] == 1:
            return j
        return None

    i = 0
    while i < n_layers:
        layer = layers[i]
        inputs = [env[s] for s in graph.sources(i)]
        v = inputs[0]
        scale, ranges, x_float = v.scale, v.ranges, v.x
        if isinstance(layer, ALIASES):
            env[i + 1] = v
        elif isinstance(layer, ReLU):
            out = [(max(lo, 0), max(hi, 0)) for lo, hi in ranges]
            env[i + 1] = emit(QReLU(ranges, out), inputs, np.maximum(x_float, 0), scale)
        elif isinstance(layer, Activation):
            y_float = layer.forward(x_float)
            out_scale = _scale_for(np.max(np.abs(y_float)), INT8_MAX)
            table = _lut_table(layer.forward, scale, out_scale)
            out = [(min(table[lo - INT8_MIN:hi - INT8_MIN + 1]), max(table[lo - INT8_MIN:hi - INT8_MIN + 1]))
                   for lo, hi in ranges]
            env[i + 1] = emit(QLut(layer.op, table, scale, out_scale, ranges, out), inputs, y_float, out_scale)
        elif isinstance(layer, (LSTM, GRU)):
            y_float = layer.forward(x_float)
            stage = _quantize_recurrent(layer, scale, x_float, per_channel, multiplier_bits)
            env[i + 1] = emit(stage, inputs, y_float, stage.out_scale)
        elif isinstance(layer, (Upsample, ZeroStuff)):
            stage = _quantize_gather(layer, ranges)
            env[i + 1] = emit(stage, inputs, layer.forward(x_float), scale)
        elif isinstance(layer, (LayerNorm, RMSNorm)):
            y_float = layer.forward(x_float)
            out_scale = _scale_for(np.max(np.abs(y_float)), INT8_MAX)
            env[i + 1] = emit(_quantize_norm(layer, scale, ranges, out_scale), inputs, y_float, out_scale)
        elif isinstance(layer, Softmax):
            env[i + 1] = _quantize_softmax(layer, inputs[0], emit)
        elif isinstance(layer, (MaxPool, AvgPool)):
            lo, hi = min(r[0] for r in ranges), max(r[1] for r in ranges)
            out = [(lo, hi)] * int(np.prod(layer.out_shape(layer.in_shape)))
            env[i + 1] = emit(QPool("max" if isinstance(layer, MaxPool) else "avg", layer.size, layer.stride,
                                    layer.in_shape, layer.out_shape(layer.in_shape), ranges, out), inputs,
                              layer.forward(x_float), scale)
        elif isinstance(layer, (Dense, Conv2D)):
            j = fused_relu(i)
            relu = j is not None
            is_output = i == output_dense
            qw, w_scale = _quantize_weights(layer.weight, per_channel, is_output, weight_bits)
            acc_scale = [scale * s for s in w_scale]
            qb = [int(np.rint(b / s)) for b, s in zip(layer.bias, acc_scale)]
            if any(not (INT32_MIN <= b <= INT32_MAX) for b in qb):
                raise UnsupportedLayer(f"layer {i}: a bias does not fit int32 after quantization")
            y_float = layer.forward(x_float)
            if relu:
                y_float = np.maximum(y_float, 0)
            if isinstance(layer, Conv2D):
                xlo, xhi = min(r[0] for r in ranges), max(r[1] for r in ranges)
                if max(layer.padding):                      # padded zeros take part in the sums
                    xlo, xhi = min(xlo, 0), max(xhi, 0)
                per_channel_acc = _interval_dot(qw, qb, [(xlo, xhi)] * len(qw[0]))
                n_pos = int(np.prod(layer.out_shape(layer.in_shape))) // len(qw)
                acc_ranges = [r for r in per_channel_acc for _ in range(n_pos)]
                chan = [k // n_pos for k in range(len(acc_ranges))]
            else:
                width = len(qw[0])
                acc_ranges = [r for row in range(layer.rows)
                              for r in _interval_dot(qw, qb, ranges[row * width:(row + 1) * width])]
                chan = [k % len(qw) for k in range(len(acc_ranges))]      # a Dense output is its own channel
            if is_output:
                out_ranges = [(max(lo, 0), max(hi, 0)) for lo, hi in acc_ranges] if relu else acc_ranges
                stage = QDense(qw, qb, relu, scale, w_scale, None, acc_scale[0], None, ranges, acc_ranges, out_ranges,
                               layer.rows)
                out_scale = acc_scale[0]
                assert isinstance(layer, Dense)
            else:
                out_scale = _scale_for(np.max(np.abs(y_float)), INT8_MAX)
                requant = [quantize_multiplier(s / out_scale, multiplier_bits) for s in acc_scale]
                lo, hi = (0, INT8_MAX) if relu else (INT8_MIN, INT8_MAX)
                out_ranges = [(clamp(requantize(alo, requant[ch][0], requant[ch][1]), lo, hi),
                               clamp(requantize(ahi, requant[ch][0], requant[ch][1]), lo, hi))
                              for (alo, ahi), ch in zip(acc_ranges, chan)]
                if isinstance(layer, Conv2D):
                    stage = QConv(qw, qb, relu, scale, w_scale, requant, out_scale, (lo, hi), layer.in_shape,
                                  layer.out_shape(layer.in_shape), layer.kernel, layer.stride, layer.padding, ranges,
                                  acc_ranges, out_ranges, groups=layer.groups, dilation=layer.dilation)
                else:
                    stage = QDense(qw, qb, relu, scale, w_scale, requant, out_scale, (lo, hi), ranges, acc_ranges,
                                   out_ranges, layer.rows)
            for (alo, ahi), ch in zip(acc_ranges, chan):
                m = stage.requant[ch][0] if stage.requant else 1
                if max(abs(alo), abs(ahi)) * m >= 1 << 62:
                    raise UnsupportedLayer(f"layer {i}: accumulator range too large for the int64 reference")
            env[j + 1 if relu else i + 1] = emit(stage, inputs, y_float, out_scale)
            i = j if relu else i                           # the fused ReLU (and reshapes before it) are consumed
        elif isinstance(layer, _Binary):
            stage, y = _quantize_binary(layer, inputs[0], inputs[1] if len(inputs) > 1 else None, multiplier_bits)
            env[i + 1] = emit(stage, inputs, y, stage.out_scale)
        elif isinstance(layer, MatMul):
            stage, y = _quantize_matmul(layer, *inputs, multiplier_bits)
            env[i + 1] = emit(stage, inputs, y, stage.out_scale)
        elif isinstance(layer, _Reindex):
            top = max(u.scale for u in inputs)
            if isinstance(layer, Concat) and any(u.scale != top for u in inputs):      # one scale for all inputs
                for k, u in enumerate(inputs):
                    if u.scale != top:
                        m, n = quantize_multiplier(u.scale / top, multiplier_bits)
                        inputs[k] = emit(QRescale(m, n, top, [], _clip_ranges(*_lohi(u.ranges), m, n)), [u], u.x, top)
            index = layer.index()
            every = [r for u in inputs for r in u.ranges]
            env[i + 1] = emit(QReindex([int(k) for k in index], top, [], [every[k] for k in index]), inputs,
                              layer.forward(*[u.x for u in inputs]), top)
        elif isinstance(layer, Gather):
            stage, y = _quantize_embedding(layer, v, vocab)
            env[i + 1] = emit(stage, inputs, y, stage.out_scale)
        else:  # pragma: no cover - ModelGraph.validate refuses every other layer
            raise UnsupportedLayer(f"layer {i} ({layer.kind}) cannot be quantized")
        i += 1
    final = env[n_layers]
    return QuantizedModel(graph.in_features, input_scale, stages, argmax, graph, multiplier_bits, per_channel, weight_bits,
                          vocab, final.scale)
