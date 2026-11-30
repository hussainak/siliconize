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
* **MaxPool** compares the int8 values (the scale is unchanged); **AvgPool** is
  ``(sum + k // 2) // k`` over the ``k`` values of a window (round half up, scale unchanged).
* **Output layer**: the int32 accumulators are the logits (scale ``s_in * s_w``); a ReLU on
  the output is ``max(acc, 0)``. The class is the first index of the maximum.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .graph import Argmax, AvgPool, Conv2D, Dense, Flatten, MaxPool, ModelGraph, ReLU, UnsupportedLayer, _windows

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

    @property
    def out_features(self) -> int:
        return len(self.weight)

    @property
    def in_features(self) -> int:
        return len(self.weight[0])

    def forward(self, q: np.ndarray) -> np.ndarray:
        """Integer reference on a batch ``(N, in)`` of int64 values."""
        w = np.asarray(self.weight, dtype=np.int64)
        acc = q @ w.T + np.asarray(self.bias, dtype=np.int64)
        if self.requant is None:
            return np.maximum(acc, 0) if self.relu else acc
        m = np.asarray([r[0] for r in self.requant], dtype=np.int64)
        n = np.asarray([r[1] for r in self.requant], dtype=np.int64)
        y = (acc * m + (np.int64(1) << (n - 1))) >> n      # numpy >> on int64 floors, like Python
        lo, hi = self.clamp
        return np.clip(y, lo, hi)


@dataclass
class QReLU:
    """A ReLU that does not directly follow a Dense layer: ``max(x, 0)``, scale unchanged."""

    in_ranges: list[tuple[int, int]] = field(default_factory=list)
    out_ranges: list[tuple[int, int]] = field(default_factory=list)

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

    @property
    def out_features(self) -> int:
        return int(np.prod(self.out_shape))

    def forward(self, q: np.ndarray) -> np.ndarray:
        c, h, w = self.in_shape
        (ph, pw), (kh, kw) = self.padding, self.kernel
        maps = np.pad(q.reshape(-1, c, h, w), ((0, 0), (0, 0), (ph, ph), (pw, pw)))
        win = _windows(maps.reshape(len(maps), -1), (c, h + 2 * ph, w + 2 * pw), kh, kw, *self.stride)
        wt = np.asarray(self.weight, dtype=np.int64).reshape(len(self.weight), c, kh, kw)
        acc = np.einsum("ncrsyx,ocyx->nors", win, wt) + np.asarray(self.bias, dtype=np.int64)[None, :, None, None]
        m = np.asarray([r[0] for r in self.requant], dtype=np.int64)[None, :, None, None]
        n = np.asarray([r[1] for r in self.requant], dtype=np.int64)[None, :, None, None]
        y = (acc * m + (np.int64(1) << (n - 1))) >> n
        return np.clip(y, *self.clamp).reshape(len(q), -1)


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

    def forward(self, q: np.ndarray) -> np.ndarray:
        win = _windows(q, self.in_shape, *self.size, *self.stride)
        if self.kind == "max":
            y = win.max(axis=(-2, -1))
        else:
            k = self.size[0] * self.size[1]
            y = (win.sum(axis=(-2, -1)) + k // 2) // k
        return y.reshape(len(q), -1)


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

    # -- properties ---------------------------------------------------------------------
    @property
    def folded(self) -> bool:
        """Does the model have feature-map layers (code generation then uses one hardware loop per layer)?"""
        return any(isinstance(s, (QConv, QPool)) for s in self.stages)

    @property
    def in_shape(self):
        return self.float_graph.in_shape

    @property
    def out_features(self) -> int:
        return len(self.stages[-1].out_ranges)

    @property
    def logit_scale(self) -> float:
        return [s for s in self.stages if isinstance(s, QDense)][-1].out_scale

    @property
    def logit_ranges(self) -> list[tuple[int, int]]:
        return self.stages[-1].out_ranges

    # -- integer inference (reference; the generated module must agree exactly) --------
    def quantize_input(self, x) -> np.ndarray:
        return quantize_input_array(x, self.input_scale)

    def forward_int(self, q) -> np.ndarray:
        """Integer logits for already-quantized int8 inputs ``(N, in)`` or ``(in,)``."""
        q = np.asarray(q, dtype=np.int64)
        single = q.ndim == 1
        q = np.atleast_2d(q)
        if q.min(initial=0) < INT8_MIN or q.max(initial=0) > INT8_MAX:
            raise ValueError("quantized inputs must be int8 values in [-128, 127]")
        for s in self.stages:
            q = s.forward(q)
        return q[0] if single else q

    def predict_int(self, x, quantized: bool = False) -> np.ndarray:
        """Class indices (first maximum) from float features, or int8 ones with ``quantized=True``."""
        q = np.asarray(x) if quantized else self.quantize_input(x)
        return np.argmax(self.forward_int(q), axis=-1)

    def logits_float(self, x) -> np.ndarray:
        """Dequantized logits (``logit_scale * int logits``) for float inputs."""
        return self.forward_int(self.quantize_input(x)) * self.logit_scale

    # -- code generation ------------------------------------------------------------------
    def to_siliconize_source(self, top_name: str = "classify", outputs: str = "both", **kwargs) -> str:
        from .codegen import generate_source

        return generate_source(self, top_name, outputs=outputs, **kwargs)

    def write(self, path, top_name: str | None = None, outputs: str = "both", **kwargs):
        from pathlib import Path

        path = Path(path)
        top = top_name or path.stem.replace("-", "_")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.to_siliconize_source(top, outputs=outputs, **kwargs))
        return path


def _quantize_weights(w, per_channel, tensor_scale_for_all):
    """int8 weights of a (out, ...) tensor flattened to (out, n), and their per-channel scales."""
    w = w.reshape(w.shape[0], -1)
    if per_channel and not tensor_scale_for_all:
        scales = [_scale_for(np.max(np.abs(row)), WEIGHT_MAX) for row in w]
    else:
        scales = [_scale_for(np.max(np.abs(w)), WEIGHT_MAX)] * w.shape[0]
    qw = [[int(v) for v in np.clip(np.rint(row / s), -WEIGHT_MAX, WEIGHT_MAX)] for row, s in zip(w, scales)]
    return qw, scales


def quantize(graph: ModelGraph, calib_x, multiplier_bits: int = 15, per_channel: bool = True) -> QuantizedModel:
    """Post-training quantization of ``graph`` using the calibration inputs ``calib_x`` (N, in)."""
    calib_x = np.atleast_2d(np.asarray(calib_x, dtype=np.float64))
    if calib_x.shape[1] != graph.in_features:
        raise ValueError(f"calibration data has {calib_x.shape[1]} features, the model expects {graph.in_features}")
    layers = [l for l in graph.layers if not isinstance(l, Flatten)]
    argmax = bool(layers) and isinstance(layers[-1], Argmax)
    if argmax:
        layers = layers[:-1]
    dense_positions = [i for i, l in enumerate(layers) if isinstance(l, Dense)]
    last_dense = dense_positions[-1]
    if any(not isinstance(l, ReLU) for l in layers[last_dense + 1:]):
        raise UnsupportedLayer("only a ReLU may follow the last Dense layer")

    scale = _scale_for(np.max(np.abs(calib_x)), INT8_MAX)
    ranges = [(INT8_MIN, INT8_MAX)] * graph.in_features
    x_float = calib_x
    stages: list = []
    i = 0
    while i < len(layers):
        layer = layers[i]
        if isinstance(layer, ReLU):
            x_float = np.maximum(x_float, 0)
            out = [(max(lo, 0), max(hi, 0)) for lo, hi in ranges]
            stages.append(QReLU(ranges, out))
            ranges = out
            i += 1
            continue
        if isinstance(layer, (MaxPool, AvgPool)):
            lo, hi = min(r[0] for r in ranges), max(r[1] for r in ranges)
            x_float = layer.forward(x_float)
            out = [(lo, hi)] * int(np.prod(layer.out_shape(layer.in_shape)))
            stages.append(QPool("max" if isinstance(layer, MaxPool) else "avg", layer.size, layer.stride,
                                layer.in_shape, layer.out_shape(layer.in_shape), ranges, out))
            ranges = out
            i += 1
            continue
        assert isinstance(layer, (Dense, Conv2D))
        relu = i + 1 < len(layers) and isinstance(layers[i + 1], ReLU)
        is_output = i == last_dense
        qw, w_scale = _quantize_weights(layer.weight, per_channel, is_output)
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
        else:
            acc_ranges = _interval_dot(qw, qb, ranges)
        # (output channel of every output element: a Dense output is its own channel)
        chan = [k // (len(acc_ranges) // len(qw)) for k in range(len(acc_ranges))]
        if is_output:
            out_ranges = [(max(lo, 0), max(hi, 0)) for lo, hi in acc_ranges] if relu else acc_ranges
            stage = QDense(qw, qb, relu, scale, w_scale, None, acc_scale[0], None, ranges, acc_ranges, out_ranges)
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
                              acc_ranges, out_ranges)
            else:
                stage = QDense(qw, qb, relu, scale, w_scale, requant, out_scale, (lo, hi), ranges, acc_ranges,
                               out_ranges)
        for (alo, ahi), ch in zip(acc_ranges, chan):
            m = stage.requant[ch][0] if stage.requant else 1
            if max(abs(alo), abs(ahi)) * m >= 1 << 62:
                raise UnsupportedLayer(f"layer {i}: accumulator range too large for the int64 reference")
        stages.append(stage)
        ranges = out_ranges
        x_float = y_float
        scale = out_scale
        i += 2 if relu else 1
    return QuantizedModel(graph.in_features, _scale_for(np.max(np.abs(calib_x)), INT8_MAX), stages, argmax, graph,
                          multiplier_bits, per_channel)
