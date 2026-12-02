# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""Float inference (M14.7): a model imported with ``weight_format="float16" | "bfloat16" | "float32"`` keeps its
weights *and* activations in that IEEE format instead of int8 quantization (opt-in, never chosen automatically).

The generated module is an ordinary siliconize program over ``Float16`` / ``BFloat16`` / ``Float32`` ports, so the whole
verification chain (Python = IR = RTL) applies unchanged. The arithmetic is fixed, because the generated Python is the
golden model:

* every weight and bias is rounded once to the format (nearest, ties to even);
* Dense / Conv: ``acc = bias``; then for every tap in order (Dense: input 0, 1, ...; Conv: input channel, kernel row,
  kernel column) ``acc = acc + w * x``: the product is rounded, then the sum is rounded (no fused multiply-add, no wider
  accumulator); a convolution skips the taps that fall in the zero padding;
* ReLU is ``x if x > 0 else 0`` (a NaN gives 0), max pooling keeps the first of equal values, average pooling is the sum of
  the window (left to right) times the rounded reciprocal of the window size, Add is a rounded sum;
* LayerNorm (per row, over the last axis, ``f`` features): ``mean = sum(x) / f`` (sum left to right), ``d = x - mean``,
  ``var = sum(d * d) / f``, ``inv = 1 / sqrt(var + eps)``, ``y = (d * inv) * weight + bias``; RMSNorm: ``ms = sum(x * x) / f``,
  ``inv = 1 / sqrt(ms + eps)``, ``y = (x * inv) * weight``. ``eps``, the weights and ``f`` are rounded to the format first;
  the division and the square root are the correctly rounded ``div`` / ``sqrt`` of softfloat;
* Softmax (per row of the last axis; the masked entries are left out, a row without any gives zeros): ``best`` = the first
  largest entry, ``e = exp(x - best)`` with the float exponential of softfloat (``siliconize.exp``: within 0.52 ulp, docs/FLOAT.md),
  ``inv = 1 / sum(e)`` (sum left to right), ``p = e * inv``. A Softmax that is the last layer (before the Argmax) leaves the
  class to its scores, like the int8 models: the class is the first largest *score*, and a model that outputs the class only
  does not compute the Softmax at all;
* Dense on a sequence (a tensor of rows): the same ``acc = bias; acc = acc + w * x`` for every row; MatMul of two activations
  (``(.., M, K) @ (.., K, N)``, attention scores and the weighted values): ``acc = 0``, then ``acc = acc + a * b`` for the
  inner index in order, each product and sum rounded, then ``acc * alpha`` when the scale is not 1; Transpose, Slice,
  Concat and Reshape only move values;
* GELU (the tanh form): ``x / (1 + exp(C2 * (x + K1 * (x * x * x))))``, ``K1 = 0.044715``, ``C2 = -2 sqrt(2 / pi)`` rounded to the
  format, every operation rounded (the erf form is refused: it has no definition from the softfloat operations);
* the class is the first largest logit.

:meth:`FloatModel.forward` repeats this in NumPy (exact: operations are done in float64, which holds every product
and almost every sum of the narrow formats exactly, and rounded to the format by :func:`round_to`); the tests check it
against the generated module run as Python.
"""

from __future__ import annotations

import copy
import inspect
import keyword
from collections import Counter
from dataclasses import dataclass, field

import numpy as np

from ..floats import FloatType
from ..softfloat import python_op
from ..types import type_for_range
from . import folded as loops
from .codegen import _TAKE, _fmt_list
from .graph import (ALIASES, Activation, Add, Argmax, AvgPool, Conv2D, Dense, LayerNorm, MatMul, MaxPool, ModelGraph, ReLU,
                    RMSNorm, Softmax, UnsupportedLayer, _Reindex)

# name -> (exponent bits, stored mantissa bits, type name in the generated module)
FORMATS = {"float16": (5, 10, "Float16"), "bfloat16": (8, 7, "BFloat16"), "float32": (8, 23, "Float32")}
OUTPUT_MODES = ("both", "logits", "class")
NORMS = (LayerNorm, RMSNorm)
SUPPORTED = (Dense, Conv2D, MaxPool, AvgPool, ReLU, Add, Argmax, *NORMS, Softmax, MatMul, Activation, _Reindex, *ALIASES)

# GELU (the tanh form, the one that is exactly 0.5 x (1 + tanh(u)) = x / (1 + exp(-2u)) with u = sqrt(2/pi) (x + 0.044715 x^3)):
# y = x / (1 + exp(GELU_C2 * (x + GELU_K1 * (x * x * x)))), every operation rounded to the format, exp the float exponential of
# softfloat. The erf form has no such definition from the softfloat operations: it is refused.
GELU_K1 = 0.044715
GELU_C2 = -2.0 * float(np.sqrt(2.0 / np.pi))


# LUTs of one float adder and multiplier on its own (Yosys synth_xilinx, Spartan-6, LUT1..LUT6 cells: docs/FLOAT.md,
# bfloat16 from scripts/float_cost.py) and the DSP48A1 blocks of a multiplier. The rest is fitted to the whole generated
# designs (Yosys, Mojo V3 flow at 50 MHz, docs/ML.md "Float inference": Iris 2,231 / 1,902 / 4,898 LUTs in float16 / bfloat16 / float32, the digits CNN 3,794 as loops,
# 10,418 with the pooling unrolled): "loop" is the control and pipeline registers of one hardware loop beyond its
# operators (`folded._fconv` / `_fpool`: counters, addresses, RAM ports), "cmp" one unrolled pooling comparison
# including the multiplexing of its operands out of a RAM tensor, "input" an input port of a loop that reads them.
# The digits CNN is float16 only. Other families use the Spartan-6 figures. These are estimates for
# the layout decision; the board flow (`--board`) measures the real design.
#
# M14.13 adds the units of LayerNorm / RMSNorm / Softmax, unrolled (scripts/float_cost.py --ops div sqrt exp, Yosys, Spartan-6,
# LUT1..LUT6 cells, one combinational unit each): "div", "sqrt" and "exp" LUTs, "dsp_div" and "dsp_exp" DSP48A1 blocks. The
# exponential is the big one (fixed-point multipliers: range reduction and four to six polynomial / table products).
# M14.15 adds the loop forms (`folded._fnorm`, `_fsoftmax`): "norm" / "softmax" are the LUTs of one such loop beyond the loops
# before it, units included (the scheduler shares the float units and builds them multi-cycle, so they are far smaller than the
# stand-alone units above), fitted to the whole designs (Yosys, Mojo V3 flow: the test models of tests/test_ml_float_norm.py
# minus the Dense loops around them, docs/ML.md "Float inference").
FLOAT_COST = {"float16": {"add": 302, "mul": 238, "dsp": 1, "cmp": 90, "loop": 900, "input": 12,
                          "div": 618, "sqrt": 258, "exp": 414, "dsp_div": 1, "dsp_exp": 11, "norm": 1600, "softmax": 950},
              "bfloat16": {"add": 263, "mul": 213, "dsp": 1, "cmp": 90, "loop": 700, "input": 12,
                           "div": 388, "sqrt": 175, "exp": 362, "dsp_div": 1, "dsp_exp": 6, "norm": 1350, "softmax": 800},
              "float32": {"add": 670, "mul": 650, "dsp": 4, "cmp": 160, "loop": 1700, "input": 24,
                          "div": 2402, "sqrt": 1964, "exp": 1079, "dsp_div": 4, "dsp_exp": 31, "norm": 3550, "softmax": 2000}}


def unit_uses(mul=0, add=0, cmp=0, div=0, sqrt=0, exp=0) -> dict:
    """The float operations a layer needs, by kind (multiply, add / subtract, comparison, divide, square root, exponential)."""
    return {"mul": mul, "add": add, "cmp": cmp, "div": div, "sqrt": sqrt, "exp": exp}


def loop_units(layer) -> tuple:
    """The float operation kinds one loop of the layer needs, one shared unit each (`folded._fconv`, `_fpool`, `_fnorm`,
    `_fsoftmax`)."""
    if isinstance(layer, NORMS):
        return ("add", "mul", "div", "sqrt")
    if isinstance(layer, Softmax):
        return ("cmp", "add", "mul", "div", "exp")
    if isinstance(layer, MaxPool):
        return ("cmp",)
    if isinstance(layer, Activation):                       # GELU
        return ("mul", "add", "div", "exp")
    if isinstance(layer, Add):
        return ("add",)
    return ("mul", "add")                                   # Dense, Conv, AvgPool, MatMul


class ModelDoesNotFit(ValueError):
    """The float model does not fit the device (reported, never worked around by changing the format)."""


def check_format(weight_format: str) -> tuple:
    if weight_format not in FORMATS:
        raise ValueError(f"weight_format must be one of {', '.join(FORMATS)}, got {weight_format!r}")
    return FORMATS[weight_format]


def round_to(x, e: int, m: int):
    """``x`` (float64, any shape) rounded to the nearest value of the format with ``e`` exponent and ``m`` mantissa
    bits, ties to even, subnormals included, overflow to infinity (NaN stays NaN)."""
    x = np.asarray(x, dtype=np.float64)
    bias = (1 << (e - 1)) - 1
    with np.errstate(all="ignore"):
        _, ex = np.frexp(np.abs(x))                    # |x| = f * 2**ex, f in [0.5, 1)
        quantum = np.ldexp(1.0, np.maximum(ex - 1, 1 - bias) - m)
        y = np.rint(x / quantum) * quantum
        return np.where(np.abs(y) > (2.0 - 2.0 ** -m) * 2.0 ** bias, np.copysign(np.inf, x), y)


def literal(v: float, e: int, m: int) -> str:
    """The shortest decimal that rounds (through float64, like the compiler's literals) to the format value ``v``."""
    if not np.isfinite(v):
        raise UnsupportedLayer(f"a weight is {v}: not finite in the chosen float format (the value overflows it)")
    for digits in range(1, 18):
        s = f"{v:.{digits}g}"
        if float(round_to(float(s), e, m)) == v:
            return s if ("." in s or "e" in s or "n" in s) else s + ".0"
    return repr(float(v))


# -- the hardware helpers of the generated module (T is the format's type name) -------------------------------------
_DENSE = '''def _dense(xs, weights, biases):
    """bias + sum(w * x) for every output: products and sums rounded to {T}, inputs in order."""
    outs = []
    for row, bias in zip(weights, biases):
        acc = {T}(bias)
        for w, x in zip(row, xs):
            acc = acc + w * x
        outs.append(acc)
    return outs'''

_CONV = '''def _conv(x, weights, biases, cin, h, w, kh, kw, sh, sw, ph, pw):
    """Conv2D of a (cin, h, w) map into (cout, oh, ow): bias + sum(w * x) over (channel, row, column) in order;
    the taps in the zero padding are skipped."""
    out = []
    for o in range(len(weights)):
        for r in range((h + 2 * ph - kh) // sh + 1):
            for c in range((w + 2 * pw - kw) // sw + 1):
                acc = {T}(biases[o])
                for ci in range(cin):
                    for dy in range(kh):
                        for dx in range(kw):
                            y = r * sh + dy - ph
                            z = c * sw + dx - pw
                            if 0 <= y < h and 0 <= z < w:
                                acc = acc + weights[o][(ci * kh + dy) * kw + dx] * x[(ci * h + y) * w + z]
                out.append(acc)
    return out'''

_MAXPOOL = '''def _maxpool(x, c, h, w, kh, kw, sh, sw):
    """Maximum of every window (the first of equal values)."""
    out = []
    for p in range(c):
        for r in range((h - kh) // sh + 1):
            for q in range((w - kw) // sw + 1):
                best = x[(p * h + r * sh) * w + q * sw]
                for dy in range(kh):
                    for dx in range(kw):
                        if dy > 0 or dx > 0:
                            v = x[(p * h + r * sh + dy) * w + q * sw + dx]
                            if v > best:
                                best = v
                out.append(best)
    return out'''

_AVGPOOL = '''def _avgpool(x, c, h, w, kh, kw, sh, sw, inv):
    """Sum of every window (left to right) times inv = 1 / (kh * kw) rounded to {T}."""
    out = []
    for p in range(c):
        for r in range((h - kh) // sh + 1):
            for q in range((w - kw) // sw + 1):
                acc = x[(p * h + r * sh) * w + q * sw]
                for dy in range(kh):
                    for dx in range(kw):
                        if dy > 0 or dx > 0:
                            acc = acc + x[(p * h + r * sh + dy) * w + q * sw + dx]
                out.append(acc * inv)
    return out'''

_RELU = '''def _relu(xs):
    out = []
    for x in xs:
        out.append(x if x > 0.0 else {T}(0.0))
    return out'''

_ADD = '''def _add(xs, ys):
    out = []
    for x, y in zip(xs, ys):
        out.append(x + y)
    return out'''

_ADD_CONST = '''def _add_const(xs, consts):
    out = []
    for x, c in zip(xs, consts):
        out.append(x + c)
    return out'''

_MATMUL = '''def _matmul(a, b, batch, m, kk, n):
    """(batch, m, kk) @ (batch, kk, n): acc = 0, acc = acc + a * b over the inner index in order, products and sums rounded to {T}."""
    out = []
    for z in range(batch):
        for i in range(m):
            for j in range(n):
                acc = {T}(0.0)
                for p in range(kk):
                    acc = acc + a[(z * m + i) * kk + p] * b[(z * kk + p) * n + j]
                out.append(acc)
    return out'''

_SCALE = '''def _scale(xs, alpha):
    out = []
    for x in xs:
        out.append(x * alpha)
    return out'''

_GELU = '''def _gelu(xs, one, k1, c2):
    """GELU (tanh form) of every value: x / (1 + exp(c2 * (x + k1 * (x * x * x)))), every operation rounded to {T}."""
    out = []
    for x in xs:
        out.append(x / (one + exp(c2 * (x + k1 * (x * x * x)))))
    return out'''

_ARGMAX = '''def _argmax(xs):
    """Index of the first largest value (same tie rule as numpy/torch argmax)."""
    best = xs[0]
    index = 0
    for i in range(1, len(xs)):
        if xs[i] > best:
            best = xs[i]
            index = i
    return index'''


_LAYERNORM = '''def _layernorm(xs, weight, bias, count, eps):
    """LayerNorm of one row: mean = sum / count, d = x - mean, inv = 1 / sqrt(sum(d * d) / count + eps), y = (d * inv) * weight
    + bias. Every operation rounded to {T}, the sums left to right."""
    acc = xs[0]
    for i in range(1, len(xs)):
        acc = acc + xs[i]
    mean = acc / count
    ds = []
    for x in xs:
        ds.append(x - mean)
    sq = ds[0] * ds[0]
    for i in range(1, len(ds)):
        sq = sq + ds[i] * ds[i]
    inv = {T}(1.0) / ((sq / count + eps) ** 0.5)
    out = []
    for d, w, b in zip(ds, weight, bias):
        out.append((d * inv) * w + b)
    return out'''

_RMSNORM = '''def _rmsnorm(xs, weight, count, eps):
    """RMSNorm of one row: inv = 1 / sqrt(sum(x * x) / count + eps), y = (x * inv) * weight. Every operation rounded to {T}."""
    sq = xs[0] * xs[0]
    for i in range(1, len(xs)):
        sq = sq + xs[i] * xs[i]
    inv = {T}(1.0) / ((sq / count + eps) ** 0.5)
    out = []
    for x, w in zip(xs, weight):
        out.append((x * inv) * w)
    return out'''

_SOFTMAX = '''def _softmax(xs):
    """Softmax of one row: e = exp(x - first largest), p = e * (1 / sum(e)). Every operation rounded to {T}, the sum left to
    right, exp the float exponential of siliconize (within 0.52 ulp)."""
    best = xs[0]
    for i in range(1, len(xs)):
        if xs[i] > best:
            best = xs[i]
    es = []
    for x in xs:
        es.append(exp(x - best))
    total = es[0]
    for i in range(1, len(es)):
        total = total + es[i]
    inv = {T}(1.0) / total
    out = []
    for e in es:
        out.append(e * inv)
    return out'''


@dataclass
class FloatModel:
    """A model whose weights and activations are floats of one format; see the module docstring for the arithmetic."""

    float_graph: ModelGraph            # the original float64 graph (importer reference)
    weight_format: str
    layers: list                       # the graph's layers with weights, biases and constants rounded to the format
    in_features: int
    argmax: bool
    classes: list | None = field(default=None)
    _exp_cache: dict = field(default_factory=dict, repr=False, compare=False)

    # -- properties ------------------------------------------------------------------------
    @property
    def e(self) -> int:
        return FORMATS[self.weight_format][0]

    @property
    def m(self) -> int:
        return FORMATS[self.weight_format][1]

    @property
    def type_name(self) -> str:
        return FORMATS[self.weight_format][2]

    @property
    def weight_bits(self) -> int:
        return 1 + self.e + self.m

    @property
    def out_features(self) -> int:
        return self.float_graph.out_features

    @property
    def n_weights(self) -> int:
        return sum(l.weight.size for l in self.layers if isinstance(l, (Dense, Conv2D)))

    def rnd(self, x):
        return round_to(x, self.e, self.m)

    # -- the reference (NumPy) -----------------------------------------------------------------------
    @property
    def final_softmax(self) -> int | None:
        """Index of the Softmax that is the model's last layer (before the Argmax), else None: the class is the first
        largest of its *scores* (its input), and a model that outputs the class only leaves the Softmax out."""
        last = len(self.layers) - 1 - isinstance(self.layers[-1], Argmax)
        return last if last >= 0 and isinstance(self.layers[last], Softmax) else None

    def forward(self, x, scores: bool = False) -> np.ndarray:
        """Logits (as float64 values of the format) of float features ``(N, in)`` or ``(in,)``; the features are
        rounded to the format first (the module's ports take that format). ``scores=True``: the input of a final Softmax
        instead of its probabilities (what the class is the first largest of)."""
        x = np.asarray(x, dtype=np.float64)
        single = x.ndim == 1
        env = [self.rnd(np.atleast_2d(x))]
        graph = self.float_graph
        for i, layer in enumerate(self.layers):
            if isinstance(layer, Argmax):
                break
            if scores and i == self.final_softmax:
                env.append(env[graph.sources(i)[0]])
                break
            ins = [env[t] for t in graph.sources(i)]
            env.append(self._layer(layer, *ins, shape=graph.shapes[graph.sources(i)[0]]))
        y = env[-1]
        return y[0] if single else y

    def softmax_rows(self, layer: Softmax, shape) -> list:
        """The kept entries (indices into the row, ascending) of every row of the last axis of a tensor of `shape`: all of
        them without a mask, else the ones the (constant) mask does not exclude."""
        f = shape[-1]
        masked = np.zeros(shape, dtype=bool) if layer.mask is None else np.broadcast_to(layer.mask, shape)
        return [np.flatnonzero(~row) for row in masked.reshape(-1, f)]

    def softmax_mask(self, layer: Softmax, shape):
        """The mask of the loop form: ``(period, f)`` 0 / 1 rows (1 = left out) that repeat down the rows of the tensor, the
        shortest period that does it; None without a mask."""
        if layer.mask is None:
            return None
        f = shape[-1]
        masked = np.broadcast_to(layer.mask, shape).reshape(-1, f).astype(np.int64)
        period = next(p for p in range(1, len(masked) + 1)
                      if len(masked) % p == 0 and np.array_equal(masked, np.tile(masked[:p], (len(masked) // p, 1))))
        return masked[:period]

    def exp(self, x):
        """The float exponential of the format (softfloat's ``exp``, the algorithm of the hardware) of every value."""
        t = FloatType(self.e, self.m)
        out = np.empty(x.size)
        for j, v in enumerate(x.reshape(-1)):
            v = float(v)
            if v not in self._exp_cache:
                self._exp_cache[v] = float(t.from_raw(python_op(t.fmt, "exp", t.bits_of(v))))
            out[j] = self._exp_cache[v]
        return out.reshape(x.shape)

    def _norm(self, layer, a, shape):
        """LayerNorm / RMSNorm of every row of the last axis, in the order of the module docstring."""
        n, f = len(a), shape[-1]
        x = a.reshape(n, -1, f)
        count = float(self.rnd(float(f)))
        with np.errstate(all="ignore"):
            d = x
            if isinstance(layer, LayerNorm):
                acc = x[..., 0]
                for k in range(1, f):
                    acc = self.rnd(acc + x[..., k])
                d = self.rnd(x - self.rnd(acc / count)[..., None])
            sq = self.rnd(d[..., 0] * d[..., 0])
            for k in range(1, f):
                sq = self.rnd(sq + self.rnd(d[..., k] * d[..., k]))
            inv = self.rnd(1.0 / self.rnd(np.sqrt(self.rnd(self.rnd(sq / count) + layer.eps))))
            y = self.rnd(self.rnd(d * inv[..., None]) * layer.weight)
            if isinstance(layer, LayerNorm):
                y = self.rnd(y + layer.bias)
        return y.reshape(n, -1)

    def _softmax(self, layer, a, shape):
        """Softmax of every row of the last axis (the kept entries only), in the order of the module docstring."""
        n, f = len(a), shape[-1]
        x = a.reshape(n, -1, f)
        out = np.zeros_like(x)
        with np.errstate(all="ignore"):
            for r, kept in enumerate(self.softmax_rows(layer, shape)):
                if not len(kept):
                    continue
                xs = x[:, r, kept]
                best = xs[:, 0]
                for k in range(1, xs.shape[1]):
                    best = np.where(xs[:, k] > best, xs[:, k], best)
                e = self.exp(self.rnd(xs - best[:, None]))
                total = e[:, 0]
                for k in range(1, e.shape[1]):
                    total = self.rnd(total + e[:, k])
                out[:, r, kept] = self.rnd(e * self.rnd(1.0 / total)[:, None])
        return out.reshape(n, -1)

    def _matmul(self, layer, a, b):
        """MatMul of two activations in the order of the module docstring."""
        n, (sa, sb) = len(a), layer.in_shapes
        a, b = a.reshape(n, *sa), b.reshape(n, *sb)
        acc = np.zeros((n, *sa[:-1], sb[-1]))
        for p in range(sa[-1]):
            acc = self.rnd(acc + self.rnd(a[..., :, p, None] * b[..., None, p, :]))
        return (acc if layer.alpha == 1.0 else self.rnd(acc * layer.alpha)).reshape(n, -1)

    def gelu_constants(self) -> tuple:
        """(K1, C2) of the GELU, rounded to the format."""
        return float(self.rnd(GELU_K1)), float(self.rnd(GELU_C2))

    def _layer(self, layer, a, *rest, shape=None):
        n, b = len(a), rest[0] if rest else None
        if isinstance(layer, ALIASES):
            return a
        if isinstance(layer, _Reindex):
            return layer.forward(a, *rest)
        if isinstance(layer, MatMul):
            return self._matmul(layer, a, b)
        if isinstance(layer, Activation):
            k1, c2 = self.gelu_constants()
            with np.errstate(all="ignore"):
                t = self.rnd(a + self.rnd(k1 * self.rnd(self.rnd(a * a) * a)))
                return self.rnd(a / self.rnd(1.0 + self.exp(self.rnd(c2 * t))))
        if isinstance(layer, NORMS):
            return self._norm(layer, a, shape)
        if isinstance(layer, Softmax):
            return self._softmax(layer, a, shape)
        if isinstance(layer, ReLU):
            return np.where(a > 0.0, a, 0.0)
        if isinstance(layer, Add):
            return self.rnd(a + (b if layer.const is None else layer.operand(b)))
        if isinstance(layer, Dense):
            x = a.reshape(n, layer.rows, layer.in_features)
            acc = np.broadcast_to(layer.bias, (n, layer.rows, layer.out_features)).copy()
            for k in range(layer.in_features):
                acc = self.rnd(acc + self.rnd(layer.weight[None, None, :, k] * x[:, :, None, k]))
            return acc.reshape(n, -1)
        if isinstance(layer, Conv2D):
            c, h, w = layer.in_shape
            (kh, kw), (sh, sw), (ph, pw) = layer.kernel, layer.stride, layer.padding
            xp = np.pad(a.reshape(n, c, h, w), ((0, 0), (0, 0), (ph, ph), (pw, pw)))
            _, oh, ow = layer.out_shape(layer.in_shape)
            acc = np.broadcast_to(layer.bias[None, :, None, None], (n, len(layer.bias), oh, ow)).copy()
            for ci in range(c):
                for dy in range(kh):
                    for dx in range(kw):
                        patch = xp[:, ci, dy:dy + sh * (oh - 1) + 1:sh, dx:dx + sw * (ow - 1) + 1:sw]
                        acc = self.rnd(acc + self.rnd(layer.weight[None, :, ci, dy, dx, None, None] * patch[:, None]))
            return acc.reshape(n, -1)
        # pooling
        c, h, w = layer.in_shape
        (kh, kw), (sh, sw) = layer.size, layer.stride
        _, oh, ow = layer.out_shape(layer.in_shape)
        maps = a.reshape(n, c, h, w)
        taps = [maps[:, :, dy:dy + sh * (oh - 1) + 1:sh, dx:dx + sw * (ow - 1) + 1:sw] for dy in range(kh) for dx in range(kw)]
        acc = taps[0]
        for v in taps[1:]:
            acc = np.where(v > acc, v, acc) if isinstance(layer, MaxPool) else self.rnd(acc + v)
        if isinstance(layer, AvgPool):
            acc = self.rnd(acc * float(self.rnd(1.0 / (kh * kw))))
        return acc.reshape(n, -1)

    def predict(self, x) -> np.ndarray:
        """Class indices (first maximum, comparisons as in the hardware) from float features."""
        y = self.forward(x, scores=True)
        best, index = y[..., 0].copy(), np.zeros(y.shape[:-1], dtype=np.int64)
        for k in range(1, y.shape[-1]):
            better = y[..., k] > best
            best, index = np.where(better, y[..., k], best), np.where(better, k, index)
        return index

    # -- cost accounting -----------------------------------------------------------------------------------------
    def stage_uses(self):
        """(layer, {"mul", "add", "cmp", "div", "sqrt", "exp"}) of every layer that costs float units apart from ReLU
        (Dense, Conv, pooling, LayerNorm, RMSNorm, Softmax, MatMul, GELU, Add): its float operations as the unrolled module writes them (a
        convolution skips the taps in the zero padding). As loops (`layout.float_costs`) every one of these layers
        has one shared unit per operation kind instead."""
        for i, layer in enumerate(self.layers):
            if isinstance(layer, NORMS):
                shape = self.float_graph.shapes[self.float_graph.sources(i)[0]]
                f, ln = shape[-1], isinstance(layer, LayerNorm)
                rows = int(np.prod(shape)) // f
                yield layer, unit_uses(mul=rows * 3 * f, add=rows * ((4 * f - 1) if ln else f), div=rows * (3 if ln else 2), sqrt=rows)
            elif isinstance(layer, Softmax):
                shape = self.float_graph.shapes[self.float_graph.sources(i)[0]]
                kept = [len(k) for k in self.softmax_rows(layer, shape) if len(k)]
                yield layer, unit_uses(mul=sum(kept), add=sum(2 * k - 1 for k in kept), cmp=sum(k - 1 for k in kept), div=len(kept),
                                  exp=sum(kept))
            elif isinstance(layer, Dense):
                yield layer, unit_uses(mul=layer.rows * layer.weight.size, add=layer.rows * layer.weight.size)
            elif isinstance(layer, MatMul):
                sa, sb = layer.in_shapes
                outputs, taps = int(np.prod(sa[:-1])) * sb[-1], int(np.prod(sa[:-1])) * sb[-1] * sa[-1]
                yield layer, unit_uses(mul=taps + outputs * (layer.alpha != 1.0), add=taps)
            elif isinstance(layer, Activation):
                size = int(np.prod(self.float_graph.shapes[i + 1]))
                yield layer, unit_uses(mul=4 * size, add=2 * size, div=size, exp=size)
            elif isinstance(layer, Add):
                yield layer, unit_uses(add=int(np.prod(self.float_graph.shapes[i + 1])))
            elif isinstance(layer, Conv2D):
                c, h, w = layer.in_shape
                (kh, kw), (sh, sw), (ph, pw) = layer.kernel, layer.stride, layer.padding
                _, oh, ow = layer.out_shape(layer.in_shape)
                taps = sum(0 <= r * sh + dy - ph < h and 0 <= q * sw + dx - pw < w for r in range(oh) for q in range(ow)
                           for dy in range(kh) for dx in range(kw)) * c * layer.weight.shape[0]
                yield layer, unit_uses(mul=taps, add=taps)
            elif isinstance(layer, (MaxPool, AvgPool)):
                c, oh, ow = layer.out_shape(layer.in_shape)
                n = c * oh * ow * (layer.size[0] * layer.size[1] - 1)
                yield layer, (unit_uses(cmp=n) if isinstance(layer, MaxPool) else unit_uses(mul=c * oh * ow, add=n))

    def op_counts(self) -> dict:
        """Float operations of one inference as the unrolled module writes them (before the compiler shares any)."""
        ops = {"mul": 0, "add": 0, "cmp": max(self.out_features - 1, 0), "div": 0, "sqrt": 0, "exp": 0}   # cmp: the class
        for _, uses in self.stage_uses():
            for k, v in uses.items():
                ops[k] += v
        for i, layer in enumerate(self.layers):
            size = int(np.prod(self.float_graph.shapes[i + 1])) if i + 1 < len(self.float_graph.shapes) else 0
            if isinstance(layer, ReLU):
                ops["cmp"] += size
        return ops

    def fit_estimate(self, device: str | None = None) -> dict:
        """Estimate of the cost on ``device`` (a ``scheduling.DEVICES`` name; default the largest known) in the layout
        ``layout.choose_layout`` picks for it: LUTs (``FLOAT_COST``: float operators and loop control), DSP blocks (one
        multiplier for the loops, one per weight use for a layer left unrolled), the weights' block RAM and ``fits``. The
        compiler's own board fit check (``--board``, siliconize/fit.py) measures the real design; a model that does not
        fit is reported, never changed to a narrower format."""
        from ..scheduling import DEVICES
        from .layout import DEFAULT_DEVICE, choose_layout

        name = device or DEFAULT_DEVICE
        lay = choose_layout(self, name)
        dev, ops, cost = DEVICES[name], self.op_counts(), FLOAT_COST[self.weight_format]
        blocks = {"mul": cost["dsp"], "div": cost["dsp_div"], "exp": cost["dsp_exp"]}              # DSP48A1 per unit of a kind
        shared = {k for l, _ in self.stage_uses() if id(l) in lay.ram_layers for k in loop_units(l)}      # one unit per kind
        dsp = sum(u["mul"] * cost["dsp"] + u["div"] * cost["dsp_div"] + u["exp"] * cost["dsp_exp"]
                  for l, u in self.stage_uses() if id(l) not in lay.ram_layers) + sum(blocks.get(k, 0) for k in shared)
        return {"device": name, "luts": lay.luts, "device_luts": dev["luts"], "dsp": dsp, "device_dsp": dev["dsp"],
                "weight_ram_bits": lay.ram_bits, "fits": lay.fits, "layout": lay, **ops}

    def check_fit(self, device: str | None = None) -> dict:
        """:meth:`fit_estimate`, raising :class:`ModelDoesNotFit` (with the numbers) when the model cannot fit."""
        est = self.fit_estimate(device)
        if not est["fits"]:
            raise ModelDoesNotFit(
                f"the {self.weight_format} model does not fit {est['device']} even with its layers as loops and the weights in "
                f"block RAM: about {est['luts']} LUTs of {est['device_luts']} and {est['weight_ram_bits']} bits of weights in "
                f"RAM ({est['mul']} multiplies, {est['add']} adds unrolled). The format is not changed for you: use a bigger "
                "device, a smaller model, or the default int8 import")
        return est

    # -- code generation ----------------------------------------------------------------------------
    def to_siliconize_source(self, top_name: str = "classify", outputs: str = "both", title: str | None = None,
                             report: str | None = None, examples=None, class_names=None, device: str | None = None) -> str:
        """The generated module (a normal siliconize program with ``{type}`` ports)."""
        if outputs not in OUTPUT_MODES:
            raise ValueError(f"outputs must be one of {OUTPUT_MODES}")
        if not top_name.isidentifier() or keyword.iskeyword(top_name) or top_name.startswith("_"):
            raise ValueError(f"{top_name!r} is not a valid public function name")
        T, e, m = self.type_name, self.e, self.m
        est = self.check_fit(device) if device else self.fit_estimate()      # a named device that cannot fit stops here
        ram = est["layout"].ram_layers                                         # the layers that run as hardware loops
        g = self.float_graph
        n_in, n_out = self.in_features, self.out_features
        class_names = g.class_names if class_names is None else class_names
        title = title or f"{n_in}-input classifier"
        lits = lambda a: ", ".join(literal(float(v), e, m) for v in np.asarray(a).reshape(-1))   # noqa: E731
        doc = [
            f"{title}: generated by siliconize.ml from a {g.source} model. Do not edit by hand.",
            "",
            f"Model     : {g.summary()}",
        ] + [f"            ({note})" for note in g.notes] + [
            f"Inputs    : x, {n_in} {T} features (ports x_0..x_{n_in - 1}); raw features, rounded to {T} by the host.",
            f"Outputs   : {n_out} {T} logits and/or the class index (the first largest logit).",
            f"Arithmetic: {self.weight_format} weights and activations (no int8 quantization). Weights and biases are rounded once",
            "            to the format; Dense/Conv: acc = bias, then acc = acc + w * x for every input in order, the product",
            "            and the sum each rounded (no fused multiply-add, no wider accumulator); ReLU = x if x > 0 else 0;",
            "            LayerNorm / RMSNorm / Softmax in the order of siliconize/ml/floatmodel.py (exp: siliconize.exp).",
            "            Every operation is bit-exact IEEE (round to nearest even): this function is its own golden model.",
            f"Cost      : {est['mul']} multiplies, {est['add']} adds, {est['cmp']} comparisons"
            + "".join(f", {est[k]} {name}" for k, name in (("div", "divisions"), ("sqrt", "square roots"), ("exp", "exponentials"))
                      if est[k]) + f" if unrolled; {self.n_weights} weights of {self.weight_bits} bits.",
            f"Layout    : {len(ram)} layer(s) as hardware loops, one multiply-add, comparison or row element per iteration, weights in block RAM "
            f"ROMs: about {est['luts']} LUTs, {est['dsp']} DSP blocks, {est['weight_ram_bits']} RAM bits "
            f"(estimate; {est['device']} has {est['device_luts']} LUTs, {est['device_dsp']} DSP blocks)." if ram else
            f"Layout    : unrolled, one multiplier and adder per weight use: about {est['luts']} LUTs, {est['dsp']} DSP blocks "
            f"before sharing (estimate; {est['device']} has {est['device_luts']} LUTs, {est['device_dsp']} DSP blocks).",
            "            Folded layers add acc = acc + w * x in the same order as unrolled ones (the module is its own golden model).",
            "",
            "The top function below is the hardware *and* its golden model:",
            "    python -m siliconize <this file> --lint --sim --synth spartan6",
        ]
        if report:
            doc += [""] + report.rstrip().splitlines()
        skipped = self.final_softmax if outputs == "class" else None            # a Softmax nobody reads: left out
        needs_exp = any(isinstance(l, Softmax) and i != skipped or isinstance(l, Activation) for i, l in enumerate(self.layers))
        lines = ['"""' + "\n".join(doc).replace('"""', "'''") + '\n"""', "", f"from siliconize import {T}, UInt" + (", exp" if needs_exp else ""), ""]
        if class_names is not None:
            lines.append("CLASS_NAMES = " + repr(list(class_names)))
            lines.append("")

        # -- constants and the body of the top function -----------------------------------------------
        needed, body, names = set(), [], {0: "inputs"}
        body.append("    inputs = [" + ", ".join(f"x_{k}" for k in range(n_in)) + "]")
        graph_layers = [l for l in self.layers if not isinstance(l, Argmax)]
        uses = Counter(t for i in range(len(graph_layers)) for t in g.sources(i))
        zero = f"{T}(0.0)"
        fused = set()                            # ReLU layers folded into the loop of the layer before them
        for i, layer in enumerate(graph_layers):
            if (i > 0 and isinstance(layer, ReLU) and g.sources(i) == (i,) and id(graph_layers[i - 1]) in ram and uses[i] == 1
                    and isinstance(graph_layers[i - 1], (Dense, Conv2D, *NORMS))):
                fused.add(i)
        for i, layer in enumerate(graph_layers):
            srcs = [names[t] for t in g.sources(i)]
            var = names[i + 1] = f"h{i}" if i < len(graph_layers) - 1 else "logits"
            if isinstance(layer, ALIASES) or i in fused or i == skipped:
                names[i + 1] = srcs[0]
                continue
            if isinstance(layer, (Dense, Conv2D)):
                lines.append(f"# Layer {i}: {layer.describe()}" + (" + ReLU" if i + 1 in fused else ""))
                rows = layer.weight.reshape(layer.weight.shape[0], -1)
                if id(layer) in ram:            # flat typed lists: block-RAM ROMs (folded._fconv)
                    lines.append(f"L{i}_WEIGHTS = [{T}(v) for v in [\n" + "\n".join(f"    {lits(row)}," for row in rows) + "\n]]")
                    lines.append(f"L{i}_BIASES = [{T}(v) for v in [{lits(layer.bias)}]]")
                else:
                    lines.append(f"L{i}_WEIGHTS = [\n" + "\n".join(f"    [{lits(row)}]," for row in rows) + "\n]")
                    lines.append(f"L{i}_BIASES = [{lits(layer.bias)}]")
                lines.append("")
            if isinstance(layer, Dense) and layer.rows > 1 and id(layer) in ram:
                needed.add(loops._frows)
                expr = (f"_frows({srcs[0]}, L{i}_WEIGHTS, L{i}_BIASES, {zero}, {i + 1 in fused}, {layer.rows}, "
                        f"{layer.in_features}, {layer.out_features})")
            elif isinstance(layer, (Dense, Conv2D)) and id(layer) in ram:
                needed.add(loops._fconv)
                (kh, kw), (sh, sw), (ph, pw), (c, h, w) = ((1, 1), (1, 1), (0, 0), (layer.in_features, 1, 1)) if isinstance(
                    layer, Dense) else (layer.kernel, layer.stride, layer.padding, layer.in_shape)
                expr = (f"_fconv({srcs[0]}, L{i}_WEIGHTS, L{i}_BIASES, {zero}, {i + 1 in fused}, {c}, {h}, {w}, {kh}, {kw}, "
                        f"{sh}, {sw}, {ph}, {pw}, {layer.weight.shape[0]})")
            elif isinstance(layer, Dense):
                needed.add(_DENSE)
                shape = g.shapes[g.sources(i)[0]]
                expr = " + ".join(f"_dense({_row(srcs[0], r, layer.in_features, shape)}, L{i}_WEIGHTS, L{i}_BIASES)"
                                  for r in range(layer.rows))
            elif isinstance(layer, Conv2D):
                needed.add(_CONV)
                (kh, kw), (sh, sw), (ph, pw), (c, h, w) = layer.kernel, layer.stride, layer.padding, layer.in_shape
                expr = f"_conv({srcs[0]}, L{i}_WEIGHTS, L{i}_BIASES, {c}, {h}, {w}, {kh}, {kw}, {sh}, {sw}, {ph}, {pw})"
            elif isinstance(layer, (MaxPool, AvgPool)):
                c, h, w = layer.in_shape
                args = f"{srcs[0]}, {c}, {h}, {w}, {layer.size[0]}, {layer.size[1]}, {layer.stride[0]}, {layer.stride[1]}"
                inv = literal(float(self.rnd(1.0 / (layer.size[0] * layer.size[1]))), e, m) if isinstance(layer, AvgPool) else None
                if id(layer) in ram:
                    needed.add(loops._fpool)
                    expr = (f"_fpool({srcs[0]}, {zero}, {c}, {h}, {w}, {layer.size[0]}, {layer.size[1]}, {layer.stride[0]}, "
                            f"{layer.stride[1]}, {isinstance(layer, MaxPool)}, {zero if inv is None else f'{T}({inv})'})")
                elif isinstance(layer, MaxPool):
                    needed.add(_MAXPOOL)
                    expr = f"_maxpool({args})"
                else:
                    needed.add(_AVGPOOL)
                    expr = f"_avgpool({args}, {inv})"
            elif isinstance(layer, NORMS):
                shape = g.shapes[g.sources(i)[0]]
                f, ln, looped = shape[-1], isinstance(layer, LayerNorm), id(layer) in ram
                lines.append(f"# Layer {i}: {layer.describe()}" + (" + ReLU" if i + 1 in fused else ""))
                rom = (lambda a: f"[{T}(v) for v in [{lits(a)}]]") if looped else (lambda a: f"[{lits(a)}]")   # noqa: E731
                lines.append(f"L{i}_WEIGHT = {rom(layer.weight)}")
                if ln:
                    lines.append(f"L{i}_BIAS = {rom(layer.bias)}")
                lines.append("")
                consts = f"{T}({literal(float(self.rnd(float(f))), e, m)}), {T}({literal(layer.eps, e, m)})"
                rows = int(np.prod(shape)) // f
                if looped:
                    needed.add(loops._fnorm)
                    expr = (f"_fnorm({srcs[0]}, L{i}_WEIGHT, L{i}_{'BIAS' if ln else 'WEIGHT'}, {zero}, {T}(1.0), {consts}, {ln}, "
                            f"{i + 1 in fused}, {3 if ln else 2}, {f}, {rows})")
                else:
                    needed.add(_LAYERNORM if ln else _RMSNORM)
                    rest = f"L{i}_WEIGHT, " + (f"L{i}_BIAS, " if ln else "") + consts
                    expr = " + ".join(f"{'_layernorm' if ln else '_rmsnorm'}({_row(srcs[0], r, f, shape)}, {rest})"
                                      for r in range(rows))
            elif isinstance(layer, Softmax):
                shape = g.shapes[g.sources(i)[0]]
                f = shape[-1]
                kept_rows = self.softmax_rows(layer, shape)
                if id(layer) in ram:
                    mask = self.softmax_mask(layer, shape)
                    needed.add(loops._fsoftmax)
                    if mask is not None:
                        lines += [f"# 1 = left out of the Softmax; the {len(mask)} row(s) repeat down the tensor",
                                  f"L{i}_MASK = [" + ", ".join(str(int(v)) for v in mask.reshape(-1)) + "]", ""]
                    expr = (f"_fsoftmax({srcs[0]}, {zero}, {T}(1.0), {f'L{i}_MASK' if mask is not None else '[0]'}, "
                            f"{mask is not None}, {1 if mask is None else len(mask)}, {f}, {len(kept_rows)})")
                elif all(len(kept) == f for kept in kept_rows):
                    needed.add(_SOFTMAX)
                    expr = " + ".join(f"_softmax({_row(srcs[0], r, f, shape)})" for r in range(len(kept_rows)))
                else:                           # a masked tensor: the kept entries of each row, zeros in the masked places
                    needed.add(_SOFTMAX)
                    cells = []
                    for r, kept in enumerate(kept_rows):
                        if len(kept):
                            body.append(f"    s{i}_{r} = _softmax([" + ", ".join(f"{srcs[0]}[{r * f + k}]" for k in kept) + "])")
                        place = {int(k): j for j, k in enumerate(kept)}
                        cells += [f"s{i}_{r}[{place[k]}]" if k in place else zero for k in range(f)]
                    expr = "[" + ", ".join(cells) + "]"
            elif isinstance(layer, ReLU):
                needed.add(_RELU)
                expr = f"_relu({srcs[0]})"
            elif isinstance(layer, MatMul):
                (*lead, mm, kk), n_cols = layer.in_shapes[0], layer.in_shapes[1][-1]
                batch, alpha = int(np.prod(lead)), f"{T}({literal(layer.alpha, e, m)})"
                if id(layer) in ram:
                    needed.add(loops._fmatmul)
                    expr = f"_fmatmul({srcs[0]}, {srcs[1]}, {zero}, {alpha}, {batch}, {mm}, {kk}, {n_cols})"
                else:
                    needed.add(_MATMUL)
                    expr = f"_matmul({srcs[0]}, {srcs[1]}, {batch}, {mm}, {kk}, {n_cols})"
                    if layer.alpha != 1.0:
                        needed.add(_SCALE)
                        expr = f"_scale({expr}, {alpha})"
            elif isinstance(layer, Activation):                        # GELU, tanh form
                k1, c2 = (f"{T}({literal(v, e, m)})" for v in self.gelu_constants())
                if id(layer) in ram:
                    needed.add(loops._fgelu_loop)
                    expr = f"_fgelu_loop({srcs[0]}, {zero}, {T}(1.0), {k1}, {c2}, {int(np.prod(g.shapes[i + 1]))})"
                else:
                    needed.add(_GELU)
                    expr = f"_gelu({srcs[0]}, {T}(1.0), {k1}, {c2})"
            elif isinstance(layer, _Reindex):
                index = [int(k) for k in layer.index()]
                both = " + ".join(srcs)
                if index == list(range(len(index))):
                    expr = both                                        # a Concat of one input in order: wiring
                else:
                    lines += [f"# Layer {i}: {layer.describe()} (wiring only)", _fmt_list(f"G{i}_INDEX", index), ""]
                    needed.add(_TAKE)
                    expr = f"_take({both}, G{i}_INDEX)"
            else:                                                      # Add
                size = int(np.prod(g.shapes[i + 1]))
                if layer.const is None and id(layer) in ram:
                    needed.add(loops._fadd_loop)
                    expr = f"_fadd_loop({srcs[0]}, {srcs[1]}, {zero}, {size})"
                elif layer.const is None:
                    needed.add(_ADD)
                    expr = f"_add({srcs[0]}, {srcs[1]})"
                elif id(layer) in ram:
                    needed.add(loops._fadd_loop)
                    lines.append(f"A{i}_CONST = [{T}(v) for v in [{lits(layer.operand(None))}]]")
                    lines.append("")
                    expr = f"_fadd_loop({srcs[0]}, A{i}_CONST, {zero}, {size})"
                else:
                    needed.add(_ADD_CONST)
                    lines.append(f"A{i}_CONST = [{lits(layer.operand(None))}]")
                    lines.append("")
                    expr = f"_add_const({srcs[0]}, A{i}_CONST)"
            body.append(f"    {var} = {expr}")
        logits = names[len(graph_layers)]
        scores = names[g.sources(self.final_softmax)[0]] if self.final_softmax is not None and skipped is None else logits
        class_type = type_for_range(0, max(n_out - 1, 0))
        rets, types = [], []
        if outputs in ("both", "logits"):
            rets += [f"{logits}[{k}]" for k in range(n_out)]
            types += [T] * n_out
        if outputs in ("both", "class"):
            needed.add(_ARGMAX)
            rets.append(f"_argmax({scores})")
            types.append(f"UInt[{class_type.width}]")
        ret_ann = types[0] if len(types) == 1 else "tuple[" + ", ".join(types) + "]"
        params = ", ".join(f"x_{k}: {T}" for k in range(n_in))
        order = (_DENSE, _CONV, _MAXPOOL, _AVGPOOL, _RELU, _ADD, _ADD_CONST, _LAYERNORM, _RMSNORM, _SOFTMAX, _MATMUL, _SCALE, _GELU,
                 _TAKE, _ARGMAX)
        lines.append("")
        folded_helpers = [inspect.getsource(f) for f in (loops._fconv, loops._fpool, loops._fnorm, loops._fsoftmax, loops._frows,
                                                                                   loops._fmatmul, loops._fadd_loop, loops._fgelu_loop) if f in needed]
        lines.append("\n\n\n".join([src.replace("{T}", T) for src in order if src in needed]
                                  + [h.rstrip("\n") for h in folded_helpers]))
        lines += ["", "", f"def {top_name}({params}) -> {ret_ann}:"] + body + ["    return " + ", ".join(rets)]

        # -- host-side helpers (plain Python, never hardware) ---------------------------------------
        class_expr = {"both": "out[-1]", "class": "out", "logits": "max(range(len(out)), key=lambda j: (out[j], -j))"}[outputs]
        lines += [
            "", "",
            "def predict(features):",
            f'    """Host side: float features -> class index, through the {self.weight_format} model above."""',
            f"    out = {top_name}(*[{T}(f) for f in features])",
            f"    return int({class_expr})",
        ]
        if examples is not None:
            xs, ys = examples
            xs = np.asarray(xs, dtype=np.float64)
            ys = [int(v) for v in np.asarray(ys).reshape(-1)]
            lines += ["", "", "# Held-out examples (float features, label) for the demo below; not hardware."]
            lines.append("EXAMPLES = [\n" + "\n".join(
                "    ([" + ", ".join(repr(float(v)) for v in row) + f"], {y})," for row, y in zip(xs, ys)) + "\n]")
            show = "CLASS_NAMES[c]" if class_names is not None else "c"
            lines += ["", "", 'if __name__ == "__main__":', "    correct = 0",
                      "    for i, (features, label) in enumerate(EXAMPLES):",
                      "        c = predict(features)", "        correct += c == label", "        if i < 5:",
                      f"            print(f\"{{features}} -> class {{{show}}} (label {{label}})\")",
                      f"    print(f\"{self.weight_format} model accuracy on {{len(EXAMPLES)}} held-out examples: "
                      "{correct / len(EXAMPLES):.3f}\")"]
        else:
            lines += ["", "", 'if __name__ == "__main__":', f"    print({top_name}(*[{T}(0.0)] * {n_in}))"]
        return "\n".join(lines) + "\n"

    def write(self, path, top_name: str | None = None, outputs: str = "both", **kwargs):
        from pathlib import Path

        path = Path(path)
        top = top_name or path.stem.replace("-", "_")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.to_siliconize_source(top, outputs=outputs, **kwargs))
        return path


def _row(name: str, r: int, f: int, shape) -> str:
    """Row `r` (of `f` entries) of the list `name` holding a tensor of `shape`: the list itself when it is one row."""
    return name if int(np.prod(shape)) == f else f"{name}[{r * f}:{(r + 1) * f}]"


def build_float_model(graph: ModelGraph, weight_format: str) -> FloatModel:
    """Round the weights of ``graph`` to the format; refuse (by layer) what float mode does not do yet."""
    e, m, _ = check_format(weight_format)
    for i, layer in enumerate(graph.layers):
        if not isinstance(layer, SUPPORTED):
            what = layer.describe() if layer.describe().startswith(layer.kind) else f"{layer.kind}: {layer.describe()}"
            raise UnsupportedLayer(
                f"layer {i} ({what}) is not supported with weight_format={weight_format!r}; float inference does "
                "Dense (also per row of a sequence), Conv, MaxPool, AvgPool, ReLU, GELU (tanh form), Flatten, Reshape, Transpose, Slice, "
                "Concat, Add, MatMul, LayerNorm, RMSNorm and Softmax (use the default int8 import for other layers)")
        if isinstance(layer, Activation) and layer.op != "gelu_tanh":
            raise UnsupportedLayer(
                f"layer {i} (Activation: {layer.describe()}) is not supported with weight_format={weight_format!r}; the only "
                "activation float inference does is GELU in its tanh form (gelu_tanh): the erf form and the others have no "
                "definition from the softfloat operations (use the tanh form, or the default int8 import)")
        if isinstance(layer, Softmax):
            shape = graph.shapes[graph.sources(i)[0]]
            if layer.axis % len(shape) != len(shape) - 1:
                raise UnsupportedLayer(f"layer {i} ({layer.describe()}) is not supported with weight_format={weight_format!r}: "
                                       "float inference does the Softmax over the last axis only")
    layers = []
    for layer in graph.layers:
        new = copy.copy(layer)
        if isinstance(layer, (Dense, Conv2D)):
            new.weight, new.bias = round_to(layer.weight, e, m), round_to(layer.bias, e, m)
        elif isinstance(layer, Add) and layer.const is not None:
            new.const = round_to(layer.const, e, m)
        elif isinstance(layer, MatMul):
            new.alpha = float(round_to(layer.alpha, e, m))
        elif isinstance(layer, NORMS):
            new.weight, new.eps = round_to(layer.weight, e, m), float(round_to(layer.eps, e, m))
            if isinstance(layer, LayerNorm):
                new.bias = round_to(layer.bias, e, m)
        layers.append(new)
    return FloatModel(graph, weight_format, layers, graph.in_features, graph.ends_with_argmax, graph.class_names)
