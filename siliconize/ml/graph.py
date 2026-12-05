# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""A tiny, framework-neutral layer graph.

Every front end (PyTorch, Keras, JAX, ONNX) produces a :class:`ModelGraph`: an ordered (topological) list of
layers applied to one input, a flat vector of ``in_features`` values, a (channels, height, width) feature map
flattened in that order, or integer token ids. The graph holds the trained *float* weights as NumPy arrays and
can run itself in float (``forward``), which is how the importers are checked against the framework's own output.

Tensors are numbered: tensor 0 is the model input and tensor ``k + 1`` the output of ``layers[k]``. A layer reads
the previous tensor unless ``layer.src`` names its inputs (a tuple of tensor numbers), so a tensor may be used by
several layers (a residual connection) and a layer may take several tensors (``Add``, ``MatMul``, ``Concat``).
Every tensor is a flat vector in row-major order; ``ModelGraph.shapes[t]`` is its shape.

Layers: :class:`Dense` (with bias; on a (rows, features) tensor it is applied to every row), :class:`Conv2D`
(:func:`Conv1D` is a Conv2D of height 1; ``groups``, ``dilation``), :func:`ConvTranspose2D` (a :class:`ZeroStuff` and a Conv2D), :class:`Upsample`,
:class:`LSTM` and :class:`GRU` (one layer over a flat sequence), :class:`MaxPool`, :class:`AvgPool`, :class:`Flatten`, :class:`ReLU`,
:class:`Identity` and a last :class:`Argmax`; for transformers :class:`Add` and :class:`Mul` (of two activations,
or of an activation and a constant), :class:`MatMul` (of two activations), :class:`Transpose`, :class:`Reshape`,
:class:`Concat`, :class:`Slice` (a Split is several Slices) and :class:`Gather` (a token-embedding table indexed by
the integer model input); on vectors also :class:`Activation` (sigmoid, tanh, GELU, SiLU, ...: one lookup-table
layer), :class:`LayerNorm`, :class:`RMSNorm` (on every row of a sequence) and :class:`Softmax` (over any axis, with a
mask: attention scores). :func:`attention` builds scaled dot-product attention from them. Two composites,
:class:`GroupNorm` and :class:`Bidirectional` (a recurrent layer in both time directions), are replaced by the layers
they are made of when the :class:`ModelGraph` is built (:class:`Flip` reverses an axis, for the backward direction).
BatchNorm is not a layer: :func:`fold_batchnorm` folds it into the Dense/Conv2D before it at import.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field

import numpy as np


class UnsupportedLayer(ValueError):
    """A layer or operation the ML flow cannot (yet) turn into hardware."""


@dataclass
class Layer:
    src = None          # tensor numbers read by the layer (None: the previous tensor); set by the front ends
    in_shapes = ()      # shapes of the inputs, bound by ModelGraph.validate
    arity = 1           # number of tensors read (None: any number)

    @property
    def kind(self) -> str:
        return type(self).__name__

    def forward(self, x: np.ndarray) -> np.ndarray:  # pragma: no cover - overridden
        raise UnsupportedLayer(f"{self.kind} layers are not supported yet")

    def describe(self) -> str:
        return self.kind


@dataclass
class Dense(Layer):
    """``y = x @ weight.T + bias`` with ``weight`` of shape ``(out_features, in_features)``.

    The (out, in) layout is PyTorch's; Keras/JAX kernels are transposed by their importer.
    """

    weight: np.ndarray
    bias: np.ndarray | None = None
    rows: int = field(default=1, repr=False)      # > 1: applied to every row of a (rows, in_features) tensor

    def __post_init__(self):
        self.weight = np.asarray(self.weight, dtype=np.float64)
        if self.weight.ndim != 2:
            raise UnsupportedLayer(f"Dense weight must be 2-D, got shape {self.weight.shape}")
        if self.bias is None:
            self.bias = np.zeros(self.weight.shape[0])
        self.bias = np.asarray(self.bias, dtype=np.float64).reshape(-1)
        if self.bias.shape != (self.weight.shape[0],):
            raise UnsupportedLayer(f"Dense bias shape {self.bias.shape} does not match {self.weight.shape[0]} outputs")

    @property
    def in_features(self) -> int:
        return self.weight.shape[1]

    @property
    def out_features(self) -> int:
        return self.weight.shape[0]

    def forward(self, x):
        if self.rows > 1:
            return (x.reshape(len(x), self.rows, -1) @ self.weight.T + self.bias).reshape(len(x), -1)
        return x @ self.weight.T + self.bias

    def describe(self):
        return f"Dense({self.in_features} -> {self.out_features})" + (f" per row of {self.rows}" if self.rows > 1 else "")


@dataclass
class ReLU(Layer):
    def forward(self, x):
        return np.maximum(x, 0.0)


def _erf(x):
    return np.vectorize(math.erf, otypes=[np.float64])(x)


def _hard_sigmoid(x, a, b):
    return np.clip(a * x + b, 0.0, 1.0)


# op -> float function of x and the layer's alpha / beta (which the front ends fill with the framework's constants)
_ACTIVATIONS = {
    "sigmoid": lambda x, a, b: 1.0 / (1.0 + np.exp(-x)),
    "tanh": lambda x, a, b: np.tanh(x),
    "gelu": lambda x, a, b: 0.5 * x * (1.0 + _erf(x / math.sqrt(2.0))),                       # erf form
    "gelu_tanh": lambda x, a, b: 0.5 * x * (1.0 + np.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * x ** 3))),
    "silu": lambda x, a, b: x / (1.0 + np.exp(-x)),                                           # Swish
    "hardsigmoid": _hard_sigmoid,                                                             # clip(a*x + b, 0, 1)
    "hardswish": lambda x, a, b: x * _hard_sigmoid(x, a, b),
    "leaky_relu": lambda x, a, b: np.where(x >= 0, x, a * x),                                 # slope a below 0
    "elu": lambda x, a, b: np.where(x >= 0, x, a * (np.exp(np.minimum(x, 0.0)) - 1.0)),
    "clip": lambda x, a, b: np.clip(x, a, b),                                                 # ReLU6 = clip(0, 6)
    "exp": lambda x, a, b: np.exp(x),
}
ACTIVATION_OPS = tuple(_ACTIVATIONS)


@dataclass
class Activation(Layer):
    """An elementwise nonlinearity ``y = f(x)``; in hardware always a 256-entry int8 lookup table (QLut).

    ``op`` is one of :data:`ACTIVATION_OPS`; ``alpha`` / ``beta`` are the op's constants (the front ends fill
    in the framework's own defaults). ReLU keeps its own layer (it fuses into the Dense requantization).
    """

    op: str
    alpha: float = 0.0
    beta: float = 0.0
    fn: object = field(default=None, repr=False, compare=False)   # op "elementwise": any float function (JAX front end)

    def __post_init__(self):
        if self.op == "elementwise" and self.fn is not None:
            return
        if self.op not in _ACTIVATIONS:
            raise UnsupportedLayer(f"unknown activation {self.op!r}; supported: {', '.join(ACTIVATION_OPS)}")
        self.alpha, self.beta = float(self.alpha), float(self.beta)

    def forward(self, x):
        if self.fn is not None:
            return np.asarray(self.fn(x), dtype=np.float64)
        return _ACTIVATIONS[self.op](x, self.alpha, self.beta)

    def describe(self):
        consts = {"hardsigmoid": 2, "hardswish": 2, "clip": 2, "leaky_relu": 1, "elu": 1}.get(self.op, 0)
        return self.op + (f"({', '.join(f'{v:g}' for v in (self.alpha, self.beta)[:consts])})" if consts else "")


@dataclass
class Identity(Layer):
    """No-op (e.g. Dropout in inference mode, a linear activation). ``flatten=True``: a Flatten / reshape to a
    vector of a chain model, which in a model with graph ops (:data:`GRAPH_OPS`) is kept as a :class:`Flatten`."""

    flatten: bool = False

    def forward(self, x):
        return x


@dataclass
class Argmax(Layer):
    """Index of the largest value (first one on ties, like NumPy/PyTorch/JAX)."""

    def forward(self, x):
        return np.argmax(x, axis=-1)


MASK_FLOOR = -1e4       # an additive attention-mask entry at or below this is "minus infinity" (exported masks use
                        # -inf, the float minimum, -1e9 or -1e4)


def mask_from_additive(c):
    """The boolean "excluded" array of an additive attention mask (0 where kept, <= ``MASK_FLOOR`` where excluded),
    or None when the constant is anything else (a relative-position bias, ...)."""
    c = np.asarray(c, dtype=np.float64)
    masked = c <= MASK_FLOOR
    return masked if np.all(masked | (c == 0)) else None


@dataclass
class Softmax(Layer):
    """Softmax over ``axis`` of a tensor without batch axis (a vector: the model's final layer, optionally followed
    by Argmax; attention scores in the middle of a model). ``mask`` (boolean, broadcast to the tensor): True entries
    are excluded, as if they were minus infinity (causal / padding masks): their probability is exactly zero."""
    axis: int = -1
    mask: np.ndarray | None = None

    def __post_init__(self):
        if self.mask is not None:
            self.mask = np.asarray(self.mask, dtype=bool)

    def out_shape(self, shape):
        if not -len(shape) <= self.axis < len(shape):
            raise UnsupportedLayer(f"Softmax axis {self.axis} does not fit a tensor of shape {tuple(shape)}")
        if self.mask is not None:
            try:
                ok = np.broadcast_shapes(self.mask.shape, tuple(shape)) == tuple(shape)
            except ValueError:
                ok = False
            if not ok:
                raise UnsupportedLayer(f"Softmax mask of shape {self.mask.shape} cannot be broadcast to {tuple(shape)}")
        return tuple(shape)

    def forward(self, x):
        shape = self.in_shapes[0] if self.in_shapes else (x.shape[1],)
        axis = self.axis % len(shape) + 1
        x = x.reshape(len(x), *shape)
        if self.mask is not None:
            masked = np.broadcast_to(self.mask, shape)[None]
            x = np.where(masked, -np.inf, x)
        e = np.exp(x - np.max(x, axis=axis, keepdims=True))
        y = e / np.maximum(np.sum(e, axis=axis, keepdims=True), 1e-300)
        return y.reshape(len(y), -1)

    def describe(self):
        return "Softmax" + (f"(axis {self.axis}{', masked' if self.mask is not None else ''})"
                            if self.axis != -1 or self.mask is not None else "")


def _affine_vector(weight, bias, name, size=None):
    weight = None if weight is None else np.asarray(weight, dtype=np.float64).reshape(-1)
    bias = None if bias is None else np.asarray(bias, dtype=np.float64).reshape(-1)
    if size is None:
        size = (weight if weight is not None else bias).shape[0]
    weight = np.ones(size) if weight is None else weight
    bias = np.zeros(size) if bias is None else bias
    if weight.shape != (size,) or bias.shape != (size,):
        raise UnsupportedLayer(f"{name} scale/bias shapes {weight.shape}, {bias.shape} do not match {size} features")
    return weight, bias


@dataclass
class LayerNorm(Layer):
    """``y = weight * (x - mean) / sqrt(var + eps) + bias`` over the features (the last axis: a vector, or every row of
    a (rows, features) tensor)."""

    weight: np.ndarray
    bias: np.ndarray | None = None
    eps: float = 1e-5

    def __post_init__(self):
        self.weight, self.bias = _affine_vector(self.weight, self.bias, "LayerNorm")

    def forward(self, x):
        x = x.reshape(len(x), -1, len(self.weight))             # every row of a (rows, features) tensor
        d = x - x.mean(axis=-1, keepdims=True)
        y = d / np.sqrt((d * d).mean(axis=-1, keepdims=True) + self.eps) * self.weight + self.bias
        return y.reshape(len(y), -1)

    def describe(self):
        return f"LayerNorm({len(self.weight)})"


@dataclass
class RMSNorm(Layer):
    """``y = weight * x / sqrt(mean(x^2) + eps)`` over the features (the last axis, like :class:`LayerNorm`)."""

    weight: np.ndarray
    eps: float = 1e-6

    def __post_init__(self):
        self.weight, _ = _affine_vector(self.weight, None, "RMSNorm")

    def forward(self, x):
        x = x.reshape(len(x), -1, len(self.weight))
        return (x / np.sqrt((x * x).mean(axis=-1, keepdims=True) + self.eps) * self.weight).reshape(len(x), -1)

    def describe(self):
        return f"RMSNorm({len(self.weight)})"


@dataclass
class GroupNorm(Layer):
    """``y = weight * (x - mean) / sqrt(var + eps) + bias`` per group: the channels (the first axis of the tensor)
    are split into ``groups`` runs of consecutive channels and every group is normalized over all its channels and
    positions; ``weight`` and ``bias`` are per channel. A composite: :class:`ModelGraph` expands it into a
    :class:`LayerNorm` over every group (a group is one row) and, where they are not 1 / 0, a per-channel
    :class:`Mul` and :class:`Add`. ``groups`` = channels is an instance norm, ``groups`` = 1 a norm over the whole tensor."""

    groups: int
    weight: np.ndarray | None = None
    bias: np.ndarray | None = None
    eps: float = 1e-5

    def __post_init__(self):
        self.groups = int(self.groups)
        if self.groups < 1:
            raise UnsupportedLayer("GroupNorm needs at least one group")
        self.weight, self.bias = (None if v is None else np.asarray(v, dtype=np.float64).reshape(-1)
                                  for v in (self.weight, self.bias))

    def out_shape(self, shape):
        c = shape[0]
        if c % self.groups or any(v is not None and v.shape != (c,) for v in (self.weight, self.bias)):
            raise UnsupportedLayer(f"{self.describe()}: needs {c} channels divisible by the groups, with one scale and "
                                   f"offset per channel (the tensor is {'x'.join(map(str, shape))})")
        return tuple(shape)

    def forward(self, x):
        shape = self.in_shapes[0]
        c = shape[0]
        y = x.reshape(len(x), self.groups, -1)
        y = ((y - y.mean(axis=-1, keepdims=True)) / np.sqrt(y.var(axis=-1, keepdims=True) + self.eps)).reshape(len(x), c, -1)
        if self.weight is not None:
            y = y * self.weight[None, :, None]
        if self.bias is not None:
            y = y + self.bias[None, :, None]
        return y.reshape(len(x), -1)

    def expand(self, put, src):
        """The layers of this one, appended with ``put(layer, *tensors)`` (it returns the new tensor number)."""
        shape = self.in_shapes[0]
        n = int(np.prod(shape)) // self.groups
        t = put(LayerNorm(np.ones(n), np.zeros(n), self.eps), put(Reshape((self.groups, n)), src))
        t = put(Reshape(shape), t)
        per_channel = (shape[0],) + (1,) * (len(shape) - 1)
        if self.weight is not None and np.any(self.weight != 1):
            t = put(Mul(self.weight.reshape(per_channel)), t)
        if self.bias is not None and np.any(self.bias != 0):
            t = put(Add(self.bias.reshape(per_channel)), t)
        return t

    def describe(self):
        return f"GroupNorm({self.groups} groups)"


def fold_batchnorm(layers, mean, var, gamma, beta, eps):
    """Fold an inference-mode BatchNorm into the Dense/Conv2D that is the last of ``layers`` (no hardware).

    ``y = gamma * (x - mean) / sqrt(var + eps) + beta`` per output channel is a scale and a shift of the
    layer's own outputs: the weight rows are scaled and the bias becomes ``(bias - mean) * scale + beta``.
    """
    layer = next((l for l in reversed(layers) if not isinstance(l, Identity)), None)
    if not isinstance(layer, (Dense, Conv2D)):
        raise UnsupportedLayer("BatchNorm can only be folded into the Dense/Conv layer right before it "
                               f"(it follows {layer.kind if layer else 'the input'}: put it before the activation)")
    channels = layer.weight.shape[0]
    mean, var, gamma, beta = (np.broadcast_to(np.asarray(v, dtype=np.float64).reshape(-1), (channels,))
                              for v in (mean, var, gamma, beta))
    scale = gamma / np.sqrt(var + float(eps))
    layer.weight = layer.weight * scale.reshape((-1,) + (1,) * (layer.weight.ndim - 1))
    layer.bias = (layer.bias - mean) * scale + beta


# -- layers on feature maps ---------------------------------------------------------------
# A feature map is a flat vector in (channels, height, width) order (PyTorch / ONNX NCHW); the
# graph tracks the shape, so ``forward`` of these layers needs the shape bound by ModelGraph.
def _pair(v, name):
    v = (v, v) if isinstance(v, (int, np.integer)) else tuple(int(a) for a in v)
    if len(v) != 2:
        raise UnsupportedLayer(f"{name} must be one or two integers, got {v}")
    return v


def _windows(x, shape, kh, kw, sh, sw, dh=1, dw=1):
    """Sliding windows of a batch of flat feature maps: shape (N, C, OH, OW, kh, kw). With a dilation (dh, dw) the
    ``kh`` x ``kw`` taps are spread: a window spans ``(kh - 1) * dh + 1`` rows and ``(kw - 1) * dw + 1`` columns."""
    c, h, w = shape
    maps = x.reshape(-1, c, h, w)
    win = np.lib.stride_tricks.sliding_window_view(maps, ((kh - 1) * dh + 1, (kw - 1) * dw + 1), axis=(2, 3))
    return win[:, :, ::sh, ::sw, ::dh, ::dw]


def conv_sums(win, weight, groups):
    """The sums of a convolution: windows (N, C, OH, OW, kh, kw) and a weight (O, C // groups, kh, kw) -> (N, O, OH, OW).
    Output channel ``o`` reads the ``C // groups`` input channels of group ``o // (O // groups)``. Works on floats and
    on integers (the quantized layer)."""
    if groups == 1:
        return np.einsum("ncrsyx,ocyx->nors", win, weight)
    n, c, oh, ow, kh, kw = win.shape
    o = weight.shape[0]
    y = np.einsum("ngcrsyx,gocyx->ngors", win.reshape(n, groups, c // groups, oh, ow, kh, kw),
                  weight.reshape(groups, o // groups, c // groups, kh, kw))
    return y.reshape(n, o, oh, ow)


@dataclass
class Conv2D(Layer):
    """``y[o] = bias[o] + sum_{i,dy,dx} weight[o,i,dy,dx] * x[g*C/G + i, sy*r+ey*dy-py, sx*c+ex*dx-px]``, zero padding,
    ``g = o // (out_channels / groups)`` the group of output ``o``, ``(ey, ex)`` the dilation (the taps are spread).

    ``weight`` is (out_channels, in_channels / groups, kh, kw), like PyTorch/ONNX. ``groups`` > 1 is a grouped
    convolution; ``groups`` = in_channels a depthwise one.
    """

    weight: np.ndarray
    bias: np.ndarray | None = None
    stride: tuple = (1, 1)
    padding: tuple = (0, 0)
    in_shape: tuple | None = field(default=None, repr=False)
    groups: int = 1
    dilation: tuple = (1, 1)

    def __post_init__(self):
        self.weight = np.asarray(self.weight, dtype=np.float64)
        if self.weight.ndim != 4:
            raise UnsupportedLayer(f"Conv2D weight must be 4-D (out, in, kh, kw), got shape {self.weight.shape}")
        self.bias = np.zeros(self.weight.shape[0]) if self.bias is None else np.asarray(self.bias, np.float64).reshape(-1)
        if self.bias.shape != (self.weight.shape[0],):
            raise UnsupportedLayer(f"Conv2D bias shape {self.bias.shape} does not match {self.weight.shape[0]} channels")
        self.stride, self.padding = _pair(self.stride, "stride"), _pair(self.padding, "padding")
        self.dilation = _pair(self.dilation, "dilation")
        if min(self.stride) < 1 or min(self.padding) < 0 or min(self.dilation) < 1:
            raise UnsupportedLayer("Conv2D needs stride >= 1, dilation >= 1 and padding >= 0")
        self.groups = int(self.groups)
        if self.groups < 1 or self.weight.shape[0] % self.groups:
            raise UnsupportedLayer(f"Conv2D with {self.weight.shape[0]} output channels cannot have {self.groups} groups")

    @property
    def kernel(self) -> tuple:
        return self.weight.shape[2:]

    @property
    def extent(self) -> tuple:
        """Rows and columns a window spans: the taps spread by the dilation."""
        return tuple((k - 1) * d + 1 for k, d in zip(self.kernel, self.dilation))

    def out_shape(self, shape):
        c, h, w = shape
        if c != self.weight.shape[1] * self.groups:
            raise UnsupportedLayer(f"{self.describe()} expects {self.weight.shape[1] * self.groups} input channels, got {c}")
        (kh, kw), (sh, sw), (ph, pw) = self.extent, self.stride, self.padding
        oh, ow = (h + 2 * ph - kh) // sh + 1, (w + 2 * pw - kw) // sw + 1
        if oh < 1 or ow < 1:
            raise UnsupportedLayer(f"{self.describe()}: the {kh}x{kw} kernel window does not fit a {h}x{w} input")
        return self.weight.shape[0], oh, ow

    def forward(self, x):
        c, h, w = self.in_shape
        (ph, pw) = self.padding
        maps = x.reshape(-1, c, h, w)
        maps = np.pad(maps, ((0, 0), (0, 0), (ph, ph), (pw, pw)))
        win = _windows(maps.reshape(len(maps), -1), (c, h + 2 * ph, w + 2 * pw), *self.kernel, *self.stride, *self.dilation)
        y = conv_sums(win, self.weight, self.groups) + self.bias[None, :, None, None]
        return y.reshape(len(y), -1)

    def describe(self):
        o, i, kh, kw = self.weight.shape
        return f"Conv2D({i * self.groups} -> {o}, {kh}x{kw}" + (f", stride {self.stride}" if self.stride != (1, 1) else "") + \
            (f", padding {self.padding}" if self.padding != (0, 0) else "") + \
            (f", dilation {self.dilation}" if self.dilation != (1, 1) else "") + \
            (f", {self.groups} groups" if self.groups != 1 else "") + ")"


def Conv1D(weight, bias=None, stride=1, padding=0, groups=1, dilation=1) -> Conv2D:
    """A 1-D convolution is a Conv2D on a (channels, 1, length) map; ``weight`` is (out, in / groups, k)."""
    weight = np.asarray(weight, dtype=np.float64)
    if weight.ndim != 3:
        raise UnsupportedLayer(f"Conv1D weight must be 3-D (out, in, k), got shape {weight.shape}")
    return Conv2D(weight[:, :, None, :], bias, (1, int(stride)), (0, int(padding)), groups=groups,
                  dilation=(1, int(dilation)))


@dataclass
class _Pool(Layer):
    size: tuple = (2, 2)
    stride: tuple | None = None          # default: the window size (non-overlapping)
    in_shape: tuple | None = field(default=None, repr=False)

    def __post_init__(self):
        self.size = _pair(self.size, "pool size")
        self.stride = self.size if self.stride is None else _pair(self.stride, "pool stride")
        if min(self.size) < 1 or min(self.stride) < 1:
            raise UnsupportedLayer(f"{self.kind} needs window and stride >= 1")

    def out_shape(self, shape):
        c, h, w = shape
        (kh, kw), (sh, sw) = self.size, self.stride
        oh, ow = (h - kh) // sh + 1, (w - kw) // sw + 1
        if oh < 1 or ow < 1:
            raise UnsupportedLayer(f"{self.describe()} does not fit a {h}x{w} input")
        return c, oh, ow

    def _reduce(self, win):                # pragma: no cover - overridden
        raise NotImplementedError

    def forward(self, x):
        win = _windows(x, self.in_shape, *self.size, *self.stride)
        y = self._reduce(win)
        return y.reshape(len(y), -1)

    def describe(self):
        return f"{self.kind}({self.size[0]}x{self.size[1]}" + \
            (f", stride {self.stride}" if self.stride != self.size else "") + ")"


@dataclass
class MaxPool(_Pool):
    def _reduce(self, win):
        return win.max(axis=(-2, -1))


@dataclass
class AvgPool(_Pool):
    def _reduce(self, win):
        return win.mean(axis=(-2, -1))


@dataclass
class Flatten(Layer):
    """Feature map -> vector. The flat order is already (channels, height, width), so this only changes the shape."""

    def forward(self, x):
        return x


@dataclass
class Reshape(Layer):
    """Another shape of the same values (row-major order): wiring only. ``shape`` has no batch axis."""
    shape: tuple

    def __post_init__(self):
        self.shape = tuple(int(d) for d in self.shape)

    def out_shape(self, shape):
        size, known = int(np.prod(shape)), int(np.prod([d for d in self.shape if d != -1]))
        if self.shape.count(-1) > 1 or known == 0 or (size % known if -1 in self.shape else size != known):
            raise UnsupportedLayer(f"Reshape of {tuple(shape)} to {self.shape} changes the number of values")
        return tuple(size // known if d == -1 else d for d in self.shape)

    def forward(self, x):
        return x

    def describe(self):
        return f"Reshape({'x'.join(map(str, self.shape))})"


@dataclass
class _Reindex(Layer):
    """A layer that only moves values (no arithmetic): ``out[j] = concat(inputs)[index()[j]]``."""

    def index(self) -> np.ndarray:                  # pragma: no cover - overridden
        raise NotImplementedError

    def forward(self, *xs):
        return np.concatenate(xs, axis=1)[:, self.index()]


@dataclass
class Transpose(_Reindex):
    """``np.transpose(x, perm)`` of a tensor without batch axis."""
    perm: tuple

    def __post_init__(self):
        self.perm = tuple(int(a) for a in self.perm)

    def out_shape(self, shape):
        if sorted(self.perm) != list(range(len(shape))):
            raise UnsupportedLayer(f"Transpose permutation {self.perm} does not fit a tensor of shape {tuple(shape)}")
        return tuple(shape[a] for a in self.perm)

    def index(self):
        return np.arange(int(np.prod(self.in_shapes[0]))).reshape(self.in_shapes[0]).transpose(self.perm).reshape(-1)

    def describe(self):
        return f"Transpose{self.perm}"


@dataclass
class Slice(_Reindex):
    """``x[..., start:stop, ...]`` along ``axis`` (step 1); a Split is one Slice per output."""
    axis: int
    start: int
    stop: int

    def _bounds(self, shape):
        axis = self.axis % len(shape)
        start, stop, _ = slice(self.start, self.stop).indices(shape[axis])
        if stop <= start:
            raise UnsupportedLayer(f"Slice [{self.start}:{self.stop}] of axis {self.axis} of {tuple(shape)} is empty")
        return axis, start, stop

    def out_shape(self, shape):
        axis, start, stop = self._bounds(shape)
        return tuple(stop - start if a == axis else d for a, d in enumerate(shape))

    def index(self):
        shape = self.in_shapes[0]
        axis, start, stop = self._bounds(shape)
        sel = tuple(slice(start, stop) if a == axis else slice(None) for a in range(len(shape)))
        return np.arange(int(np.prod(shape))).reshape(shape)[sel].reshape(-1)

    def describe(self):
        return f"Slice(axis {self.axis}, {self.start}:{self.stop})"


@dataclass
class Flip(_Reindex):
    """``np.flip(x, axis)`` of a tensor without batch axis (the time reversal of a bidirectional recurrent layer)."""
    axis: int = 0

    def out_shape(self, shape):
        if not -len(shape) <= self.axis < len(shape):
            raise UnsupportedLayer(f"Flip axis {self.axis} does not fit a tensor of shape {tuple(shape)}")
        return tuple(shape)

    def index(self):
        shape = self.in_shapes[0]
        return np.flip(np.arange(int(np.prod(shape))).reshape(shape), self.axis).reshape(-1)

    def describe(self):
        return f"Flip(axis {self.axis})"


@dataclass
class Concat(_Reindex):
    axis: int = -1
    arity = None

    def out_shape(self, *shapes):
        axis = self.axis % len(shapes[0])
        if any(len(s) != len(shapes[0]) or any(a != b for k, (a, b) in enumerate(zip(s, shapes[0])) if k != axis)
               for s in shapes):
            raise UnsupportedLayer(f"Concat of {[tuple(s) for s in shapes]} along axis {self.axis}: shapes differ")
        return tuple(sum(s[axis] for s in shapes) if a == axis else d for a, d in enumerate(shapes[0]))

    def index(self):
        parts, offset = [], 0
        for shape in self.in_shapes:
            parts.append(np.arange(int(np.prod(shape))).reshape(shape) + offset)
            offset += int(np.prod(shape))
        return np.concatenate(parts, axis=self.axis % len(self.in_shapes[0])).reshape(-1)

    def describe(self):
        return f"Concat(axis {self.axis})"


@dataclass
class _Binary(Layer):
    """Elementwise ``a op b`` of two tensors of the same shape, or of a tensor and a constant ``const`` that is
    broadcast to its shape (NumPy rules, no batch axis)."""
    const: np.ndarray | None = None

    def __post_init__(self):
        if self.const is not None:
            self.const = np.asarray(self.const, dtype=np.float64)

    def out_shape(self, *shapes):
        if self.const is None:
            if len(shapes) != 2 or tuple(shapes[0]) != tuple(shapes[1]):
                raise UnsupportedLayer(f"{self.kind} of two activations needs equal shapes, got "
                                       f"{[tuple(s) for s in shapes]}")
        else:
            if len(shapes) != 1:
                raise UnsupportedLayer(f"{self.kind} with a constant takes one activation")
            try:
                if tuple(np.broadcast_shapes(self.const.shape, tuple(shapes[0]))) != tuple(shapes[0]):
                    raise ValueError
            except ValueError:
                raise UnsupportedLayer(f"{self.kind}: the constant of shape {self.const.shape} cannot be broadcast to "
                                       f"{tuple(shapes[0])}") from None
        return tuple(shapes[0])

    @property
    def arity(self):
        return 2 if self.const is None else 1

    def operand(self, b):
        """The second operand, flattened to the batch's (N, size) layout."""
        if self.const is None:
            return b
        return np.broadcast_to(self.const, self.in_shapes[0]).reshape(1, -1)

    def describe(self):
        return self.kind + ("(constant)" if self.const is not None else "")


@dataclass
class Add(_Binary):
    def forward(self, a, b=None):
        return a + self.operand(b)


@dataclass
class Mul(_Binary):
    def forward(self, a, b=None):
        return a * self.operand(b)


@dataclass
class MatMul(Layer):
    """``alpha * (a @ b)`` of two activations (no constant weights, e.g. Q @ K^T / sqrt(d)): (..., M, K) @ (..., K, N),
    equal leading axes. ``alpha`` is a constant scale folded into the requantization."""
    alpha: float = 1.0
    arity = 2

    def out_shape(self, sa, sb):
        if len(sa) < 2 or len(sa) != len(sb) or tuple(sa[:-2]) != tuple(sb[:-2]) or sa[-1] != sb[-2]:
            raise UnsupportedLayer(f"MatMul of {tuple(sa)} and {tuple(sb)}: needs (..., M, K) @ (..., K, N) with equal "
                                   "leading axes (transpose or reshape first)")
        return (*sa[:-2], sa[-2], sb[-1])

    def forward(self, a, b):
        sa, sb = self.in_shapes
        return self.alpha * np.matmul(a.reshape(len(a), *sa), b.reshape(len(b), *sb)).reshape(len(a), -1)

    def describe(self):
        return "MatMul" + (f"(x {self.alpha:.6g})" if self.alpha != 1.0 else "")


@dataclass
class Gather(Layer):
    """Token embedding: row ``table[id]`` for every integer id of the model input (the table is a ROM)."""
    table: np.ndarray

    def __post_init__(self):
        self.table = np.asarray(self.table, dtype=np.float64)
        if self.table.ndim != 2:
            raise UnsupportedLayer(f"Gather needs a 2-D table (vocabulary, features), got shape {self.table.shape}")

    def out_shape(self, shape):
        return (*shape, self.table.shape[1])

    def forward(self, ids):
        ids = np.rint(ids).astype(np.int64)
        if ids.size and (ids.min() < 0 or ids.max() >= len(self.table)):
            raise ValueError(f"token ids must be in [0, {len(self.table) - 1}]")
        return self.table[ids].reshape(len(ids), -1)

    def describe(self):
        return f"Gather({self.table.shape[0]} x {self.table.shape[1]})"


# -- recurrent layers (sequences) --------------------------------------------------------------
def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


@dataclass
class _Recurrent(Layer):
    """A single-layer unidirectional recurrent layer over a flat sequence of ``steps`` x ``features`` values.

    The input is the flat (time, feature) vector (batch 1, zero initial state); the output is the last hidden
    state, or with ``sequence`` the hidden state of every step (time-major, flat). The weights have ``GATES`` blocks
    of ``hidden`` rows, in the canonical gate order of the subclass (the front ends reorder their own).
    """

    w_ih: np.ndarray                   # (gates * hidden, features)
    w_hh: np.ndarray                   # (gates * hidden, hidden)
    b_ih: np.ndarray | None = None
    b_hh: np.ndarray | None = None
    steps: int = 1
    sequence: bool = False
    GATES = 0

    def __post_init__(self):
        self.w_ih, self.w_hh = (np.asarray(w, dtype=np.float64) for w in (self.w_ih, self.w_hh))
        rows = self.w_ih.shape[0]
        if self.w_ih.ndim != 2 or self.w_hh.ndim != 2 or rows % self.GATES or self.w_hh.shape != (rows, rows // self.GATES):
            raise UnsupportedLayer(f"{self.kind} weights of shapes {self.w_ih.shape}, {self.w_hh.shape} do not fit "
                                   f"{self.GATES} gates of one hidden size")
        self.b_ih, self.b_hh = (np.zeros(rows) if b is None else np.asarray(b, dtype=np.float64).reshape(-1)
                                for b in (self.b_ih, self.b_hh))
        if self.b_ih.shape != (rows,) or self.b_hh.shape != (rows,):
            raise UnsupportedLayer(f"{self.kind} bias shapes {self.b_ih.shape}, {self.b_hh.shape} do not match {rows} rows")
        self.steps = int(self.steps)
        if self.steps < 1:
            raise UnsupportedLayer(f"{self.kind} needs at least one time step")

    @property
    def features(self) -> int:
        return self.w_ih.shape[1]

    @property
    def hidden(self) -> int:
        return self.w_hh.shape[1]

    @property
    def in_features(self) -> int:
        return self.steps * self.features

    @property
    def out_features(self) -> int:
        return self.hidden * (self.steps if self.sequence else 1)

    def _step(self, xt, h, state, trace):    # pragma: no cover - overridden
        raise NotImplementedError

    def forward(self, x, trace=None):
        """``trace``: a dict that collects (name -> list of arrays) the internal values the quantizer calibrates on."""
        seq = x.reshape(len(x), self.steps, self.features)
        h = np.zeros((len(x), self.hidden))
        state = {"c": np.zeros((len(x), self.hidden))}
        hs = []
        for t in range(self.steps):
            h = self._step(seq[:, t], h, state, trace)
            hs.append(h)
        return np.concatenate(hs, axis=1) if self.sequence else h

    def describe(self):
        return f"{self.kind}({self.features} -> {self.hidden}, {self.steps} steps" + (", sequence" if self.sequence else "") + ")"


@dataclass
class LSTM(_Recurrent):
    """``i, f, g, o`` gates (rows in that order): ``c = f * c + i * g``, ``h = o * tanh(c)``."""

    GATES = 4

    def _step(self, xt, h, state, trace):
        n = self.hidden
        z = xt @ self.w_ih.T + h @ self.w_hh.T + self.b_ih + self.b_hh
        i, f, g, o = (z[:, k * n:(k + 1) * n] for k in range(4))
        c = _sigmoid(f) * state["c"] + _sigmoid(i) * np.tanh(g)
        state["c"] = c
        if trace is not None:
            trace.setdefault("sigmoid", []).extend([i, f, o])
            trace.setdefault("tanh", []).extend([g])
            trace.setdefault("cell", []).append(c)
        return _sigmoid(o) * np.tanh(c)


@dataclass
class GRU(_Recurrent):
    """``r, z, n`` gates (rows in that order), the reset applied after the hidden matmul (PyTorch, Keras 3 default):
    ``n = tanh(W_n x + b_in + r * (U_n h + b_hn))``, ``h = (1 - z) * n + z * h``."""

    GATES = 3

    def _step(self, xt, h, state, trace):
        n = self.hidden
        gx, gh = xt @ self.w_ih.T + self.b_ih, h @ self.w_hh.T + self.b_hh
        r_pre, z_pre = gx[:, :n] + gh[:, :n], gx[:, n:2 * n] + gh[:, n:2 * n]
        r, z = _sigmoid(r_pre), _sigmoid(z_pre)
        npre = gx[:, 2 * n:] + r * gh[:, 2 * n:]
        if trace is not None:
            trace.setdefault("sigmoid", []).extend([r_pre, z_pre])
            trace.setdefault("tanh", []).extend([npre])
        return (1.0 - z) * np.tanh(npre) + z * h


@dataclass
class Bidirectional(Layer):
    """A bidirectional recurrent layer: ``forward_layer`` reads the sequence in time order, ``backward_layer`` (the
    same kind and sizes, its own weights) reads it reversed; the outputs are concatenated per step (``sequence``: a
    (steps, 2 * hidden) tensor) or are the two last states (``2 * hidden`` values: the forward one after the last step,
    the backward one after the first step). A composite: :class:`ModelGraph` expands it into the two :class:`LSTM` /
    :class:`GRU` layers, a :class:`Flip` of the time axis before the backward one (and after it when it returns a
    sequence) and a :class:`Concat`."""

    forward_layer: _Recurrent
    backward_layer: _Recurrent

    def __post_init__(self):
        f, b = self.forward_layer, self.backward_layer
        if type(f) is not type(b) or (f.steps, f.features, f.hidden) != (b.steps, b.features, b.hidden):
            raise UnsupportedLayer(f"Bidirectional needs two layers of one kind and size, got {f.describe()} and {b.describe()}")
        self.sequence = f.sequence

    steps = property(lambda self: self.forward_layer.steps)
    features = property(lambda self: self.forward_layer.features)
    hidden = property(lambda self: self.forward_layer.hidden)
    in_features = property(lambda self: self.forward_layer.in_features)

    @property
    def sequence(self) -> bool:
        return self.forward_layer.sequence

    @sequence.setter
    def sequence(self, value):                    # the front ends decide it after the layer is built
        self.forward_layer.sequence = self.backward_layer.sequence = bool(value)

    def out_shape(self, shape):
        return (self.steps, 2 * self.hidden) if self.sequence else (2 * self.hidden,)

    def expand(self, put, src):
        """The layers of this one, appended with ``put(layer, *tensors)`` (it returns the new tensor number)."""
        steps, hidden = self.steps, self.hidden
        ahead = put(self.forward_layer, src)
        behind = put(self.backward_layer, put(Flip(0), put(Reshape((steps, self.features)), src)))
        if not self.sequence:
            return put(Concat(-1), ahead, behind)
        ahead, behind = put(Reshape((steps, hidden)), ahead), put(Reshape((steps, hidden)), behind)
        return put(Concat(-1), ahead, put(Flip(0), behind))

    def describe(self):
        return f"Bidirectional({self.forward_layer.describe()})"


# -- resampling of feature maps ----------------------------------------------------------------
TAP_BITS = 16                     # fractional bits of the weights of one tap (they sum to 1 << TAP_BITS)


def _axis_taps(n_in, n_out, mode, align_corners):
    """Per output coordinate, the ``(source index, weight)`` pairs of one axis (weights sum to 1).

    ``nearest`` copies the source ``floor(o * n_in / n_out)`` (PyTorch ``nearest``); ``linear`` interpolates the
    two neighbours at the half-pixel centre (or at the corners with ``align_corners``).
    """
    taps = []
    for o in range(n_out):
        if mode == "nearest":
            taps.append([(min(o * n_in // n_out, n_in - 1), 1.0)])
            continue
        if align_corners:
            src = o * (n_in - 1) / (n_out - 1) if n_out > 1 else 0.0
        else:
            src = min(max((o + 0.5) * n_in / n_out - 0.5, 0.0), n_in - 1.0)
        lo = min(int(math.floor(src)), n_in - 1)
        hi = min(lo + 1, n_in - 1)
        frac = src - lo
        taps.append([(lo, 1.0 - frac), (hi, frac)] if frac > 0 and hi != lo else [(lo, 1.0)])
    return taps


def _fixed_point(weights, bits):
    """Integers proportional to ``weights`` that sum to exactly ``1 << bits``."""
    ints = [int(round(v * (1 << bits))) for v in weights]
    ints[int(np.argmax(ints))] += (1 << bits) - sum(ints)
    return ints


def _taps_2d(shape, size, mode, align_corners, bits=None):
    """The taps of every element of the resized (c, oh, ow) map as ``([source indexes], [weights])`` rows, all of
    the same length (padded with weight 0). Weights are floats, or with ``bits`` integers summing to ``1 << bits``."""
    c, h, w = shape
    ys, xs = (_axis_taps(n, m, mode, align_corners) for n, m in ((h, size[0]), (w, size[1])))
    rows = []
    for ch in range(c):
        for ty in ys:
            for tx in xs:
                rows.append([(ch * h * w + sy * w + sx, wy * wx) for sy, wy in ty for sx, wx in tx])
    width = max(len(r) for r in rows)
    out = []
    for r in rows:
        idx, wts = [i for i, _ in r], [v for _, v in r]
        if bits is not None:
            wts = _fixed_point(wts, bits)
        out.append((idx + [idx[0]] * (width - len(idx)), wts + [0] * (width - len(wts))))
    return out


def _apply_taps(x, taps):
    return np.stack([sum(w * x[:, i] for i, w in zip(*row)) for row in taps], axis=1)


@dataclass
class Upsample(Layer):
    """Resize of a (channels, height, width) map to ``size``, or by ``scale`` (floor of the input size times it);
    ``mode`` is ``nearest`` or ``linear`` (bilinear)."""

    size: tuple | None = None
    scale: tuple | None = None
    mode: str = "nearest"
    align_corners: bool = False
    in_shape: tuple | None = field(default=None, repr=False)

    def __post_init__(self):
        if (self.size is None) == (self.scale is None):
            raise UnsupportedLayer("Upsample needs a size or a scale")
        if self.size is not None:
            self.size = _pair(self.size, "upsample size")
        else:
            self.scale = tuple(float(v) for v in (self.scale if isinstance(self.scale, (tuple, list)) else (self.scale,) * 2))
        if self.mode not in ("nearest", "linear"):
            raise UnsupportedLayer(f"resize mode {self.mode!r} is not supported (nearest, linear)")

    def out_shape(self, shape):
        if self.size is None:
            self.size = tuple(int(math.floor(d * s + 1e-9)) for d, s in zip(shape[1:], self.scale))
        if min(self.size) < 1:
            raise UnsupportedLayer("Upsample needs a positive output size")
        return (shape[0], *self.size)

    def taps(self, bits=None):
        return _taps_2d(self.in_shape, self.size, self.mode, self.align_corners, None if bits is None else TAP_BITS)

    def forward(self, x):
        return _apply_taps(x, self.taps())

    def describe(self):
        return f"Upsample({'x'.join(map(str, self.size)) if self.size else self.scale}, {self.mode})"


@dataclass
class ZeroStuff(Layer):
    """Zero insertion and padding of a map (the first half of a transposed convolution): ``stride - 1`` zeros between
    neighbours, then ``(top, left, bottom, right)`` zeros around."""

    stride: tuple
    pad: tuple
    in_shape: tuple | None = field(default=None, repr=False)

    def out_shape(self, shape):
        c, h, w = shape
        (sh, sw), (top, left, bottom, right) = self.stride, self.pad
        return c, (h - 1) * sh + 1 + top + bottom, (w - 1) * sw + 1 + left + right

    def taps(self, bits=None):
        """Per output element: its one source and weight 1 (``1 << TAP_BITS`` in fixed point); a zero reads
        element 0 with weight 0."""
        c, h, w = self.in_shape
        _, oh, ow = self.out_shape(self.in_shape)
        (sh, sw), (top, left, _, _) = self.stride, self.pad
        one = 1.0 if bits is None else 1 << TAP_BITS
        rows = []
        for ch in range(c):
            for r in range(oh):
                for q in range(ow):
                    y, x = r - top, q - left
                    real = y >= 0 and x >= 0 and y % sh == 0 and x % sw == 0 and y // sh < h and x // sw < w
                    rows.append(([ch * h * w + (y // sh) * w + x // sw if real else 0], [one if real else 0]))
        return rows

    def forward(self, x):
        return _apply_taps(x, self.taps())

    def describe(self):
        return f"ZeroStuff(stride {self.stride}, pad {self.pad})"


def ConvTranspose2D(weight, bias=None, stride=1, padding=0, output_padding=0) -> list:
    """A transposed convolution as its two layers: :class:`ZeroStuff` then a stride-1 :class:`Conv2D` with the
    flipped, transposed kernel. ``weight`` is (in, out, kh, kw), like PyTorch/ONNX.

    The output is ``(h - 1) * stride - 2 * padding + kernel + output_padding`` long (dilation 1, one group).
    """
    weight = np.asarray(weight, dtype=np.float64)
    if weight.ndim != 4:
        raise UnsupportedLayer(f"ConvTranspose weight must be 4-D (in, out, kh, kw), got shape {weight.shape}")
    stride, padding, output_padding = (_pair(v, n) for v, n in ((stride, "stride"), (padding, "padding"),
                                                                 (output_padding, "output_padding")))
    kh, kw = weight.shape[2:]
    if any(p > k - 1 for p, k in zip(padding, (kh, kw))) or min(stride) < 1:
        raise UnsupportedLayer("ConvTranspose needs stride >= 1 and padding <= kernel - 1")
    pads = (kh - 1 - padding[0], kw - 1 - padding[1])
    stuff = ZeroStuff(stride, (pads[0], pads[1], pads[0] + output_padding[0], pads[1] + output_padding[1]))
    return [stuff, Conv2D(weight.transpose(1, 0, 2, 3)[:, :, ::-1, ::-1], bias)]


def ConvTranspose1D(weight, bias=None, stride=1, padding=0, output_padding=0) -> list:
    """A 1-D transposed convolution: a 2-D one on a height of 1; ``weight`` is (in, out, k)."""
    weight = np.asarray(weight, dtype=np.float64)
    if weight.ndim != 3:
        raise UnsupportedLayer(f"ConvTranspose1D weight must be 3-D (in, out, k), got shape {weight.shape}")
    return ConvTranspose2D(weight[:, :, None, :], bias, (1, stride), (0, padding), (0, output_padding))


SUPPORTED = (Dense, ReLU, Activation, Identity, Argmax, Conv2D, MaxPool, AvgPool, Flatten, Softmax, LayerNorm, RMSNorm, LSTM,
             GRU, Upsample, ZeroStuff, Reshape, Transpose, Slice, Flip, Concat, Add, Mul, MatMul, Gather, GroupNorm,
             Bidirectional)
GRAPH_OPS = (Reshape, Transpose, Slice, Flip, Concat, Add, Mul, MatMul, Gather)      # the layers beyond a plain chain
COMPOSITES = (GroupNorm, Bidirectional)         # layers ModelGraph replaces by the layers they are made of
ALIASES = (Flatten, Reshape)                                                  # change the shape, not the values


def squeezed(shape) -> tuple:
    """``shape`` without its size-1 axes: front ends that see full framework shapes (a batch axis of 1 that a
    transformer moves around, a head axis of 1) track tensors this way, so only axes that carry data are named."""
    return tuple(int(d) for d in shape if d != 1)


def squeezed_axis(shape, axis: int) -> int | None:
    """Axis ``axis`` of ``shape`` as a (negative, from the end) axis of ``squeezed(shape)``; None for a size-1 axis."""
    axis %= len(shape)
    if shape[axis] == 1:
        return None
    return sum(1 for d in shape[axis + 1:] if d != 1) * -1 - 1


def squeezed_perm(shape, perm) -> list:
    """The permutation ``perm`` of the axes of ``shape`` as one of ``squeezed(shape)``."""
    kept = [a for a, d in enumerate(shape) if d != 1]
    return [kept.index(p) for p in perm if shape[p] != 1]


def attention(put, q, k, v, q_shape, scale=None, mask=None):
    """Scaled dot-product attention ``softmax(Q K^T * scale + mask) V`` as graph layers; returns the output tensor.

    ``put(layer, *tensors)`` appends a layer reading those tensors and returns the new tensor number (front ends
    provide it); ``q``, ``k``, ``v`` are tensor numbers of shape (..., T, d) with equal leading axes (the heads);
    ``scale`` defaults to ``1 / sqrt(d)``; ``mask`` is the boolean "excluded" array of the scores (..., Tq, Tk)."""
    rank = len(q_shape)
    kt = put(Transpose([*range(rank - 2), rank - 1, rank - 2]), k)
    scores = put(MatMul(alpha=float(1 / math.sqrt(q_shape[-1]) if scale is None else scale)), q, kt)
    return put(MatMul(), put(Softmax(-1, mask), scores), v)


def fold_bias_after_reshape(layers, c, shape) -> bool:
    """Fold the constant ``c`` (broadcast to ``shape``, the output of the last layer, with its batch axis) into the bias of
    the ``Dense`` before a final ``Reshape`` that only splits its features (a ``DenseGeneral`` / Keras ``EinsumDense``: the
    converters write the bias as a separate ``Add``). True when ``c`` is one value per feature, so nothing is left to add."""
    if len(layers) < 2 or not isinstance(layers[-1], Reshape) or not isinstance(layers[-2], Dense):
        return False
    dense = layers[-2]
    cols = np.broadcast_to(np.asarray(c, dtype=np.float64), shape).reshape(-1, dense.weight.shape[0])
    if not np.all(cols == cols[0]):
        return False
    dense.bias = dense.bias + cols[0]
    return True


def split_heads(put, t, steps, heads, d):
    """(steps, heads * d) -> (heads, steps, d) as graph layers (a single head stays as it is)."""
    return t if heads == 1 else put(Transpose((1, 0, 2)), put(Reshape((steps, heads, d)), t))


def merge_heads(put, t, steps, heads, d):
    """(heads, steps, d) -> (steps, heads * d): the inverse of :func:`split_heads`."""
    return t if heads == 1 else put(Reshape((steps, heads * d)), put(Transpose((1, 0, 2)), t))


def _fuse_attention(layers):
    """Fold the scale and the mask of attention scores into their neighbours (no hardware): a constant scalar ``Mul``
    right before or after a ``MatMul`` becomes its ``alpha`` (part of the requantization), and an additive mask ``Add`` right
    before a ``Softmax`` becomes the Softmax's ``mask``. Only where nothing else reads the intermediate tensor."""
    layers = list(layers)                       # a layer that changes (alpha, mask) is copied: the caller's stay as they are
    srcs = [l.src if l.src is not None else (k,) for k, l in enumerate(layers)]
    uses = [0] * (len(layers) + 1)
    for s in srcs:
        for t in s:
            uses[t] += 1
    kept, position, tensor, masks = [], {}, {0: 0}, {}
    for k, layer in enumerate(layers):
        old = srcs[k]
        new = tuple(tensor[t] for t in old)
        const = getattr(layer, "const", None)
        if isinstance(layer, Mul) and const is not None and const.size == 1 and float(const.reshape(-1)[0]) > 0 \
                and uses[k + 1] == 1:
            j = old[0] - 1 if old[0] > 0 and uses[old[0]] == 1 and isinstance(layers[old[0] - 1], MatMul) \
                else next((j for j, l in enumerate(layers) if isinstance(l, MatMul) and (k + 1) in srcs[j]), None)
            if j is not None:                                       # a scalar before or after a MatMul: its alpha
                scaled = copy.copy(kept[position[j]] if j < k else layers[j])
                scaled.alpha *= float(const.reshape(-1)[0])
                if j < k:
                    kept[position[j]] = scaled
                else:
                    layers[j] = scaled
                tensor[k + 1] = new[0]
                continue
        if isinstance(layer, Add) and const is not None and uses[k + 1] == 1 and mask_from_additive(const) is not None \
                and any(isinstance(l, Softmax) and (k + 1) in srcs[j] for j, l in enumerate(layers)):
            masks[k + 1] = mask_from_additive(const)
            tensor[k + 1] = new[0]
            continue
        if isinstance(layer, Softmax) and old[0] in masks:
            layer = copy.copy(layer)
            layer.mask = masks[old[0]] if layer.mask is None else layer.mask | masks[old[0]]
        position[k] = len(kept)
        kept.append(layer)
        tensor[k + 1] = len(kept)
        layer.src = None if new == (len(kept) - 1,) else new
    return kept


@dataclass
class ModelGraph:
    """A model of layers in topological order, applied to one input (a vector of ``in_features`` values, or
    ``in_features`` integer token ids when the first layers are :class:`Gather`); ``in_shape`` = (channels,
    height, width) when the input is an image. Without ``layer.src`` it is a chain."""

    layers: list[Layer]
    in_features: int
    source: str = "numpy"           # which framework it came from (for documentation)
    notes: list[str] = field(default_factory=list)
    in_shape: tuple | None = None
    class_names: list | None = None     # label of each output index (e.g. scikit-learn ``classes_``)

    def __post_init__(self):
        self.layers = _fuse_attention(self._without_identities(self.layers))
        self.validate()
        if any(isinstance(l, COMPOSITES) for l in self.layers):
            self.layers = self._expanded(self.layers)       # their shapes are known now
            self.validate()

    @staticmethod
    def _expanded(layers):
        """The layers with every composite (:data:`COMPOSITES`) replaced by the layers it is made of."""
        out, tensor = [], {0: 0}

        def put(layer, *tensors):
            layer.src = None if tensors == (len(out),) else tensors
            out.append(layer)
            return len(out)

        for k, layer in enumerate(layers):
            srcs = tuple(tensor[t] for t in (layer.src if layer.src is not None else (k,)))
            tensor[k + 1] = layer.expand(put, *srcs) if isinstance(layer, COMPOSITES) else put(layer, *srcs)
        return out

    @staticmethod
    def _without_identities(layers):
        """Drop the Identity layers (a flattening one stays as a Flatten when the model has graph ops); a layer that
        read an Identity's output reads the Identity's source."""
        if not any(isinstance(l, Identity) for l in layers):
            return list(layers)
        dag = any(isinstance(l, GRAPH_OPS) for l in layers)
        kept, tensor = [], {0: 0}
        for k, layer in enumerate(layers):
            srcs = tuple(tensor[s] for s in (layer.src if layer.src is not None else (k,)))
            if isinstance(layer, Identity):
                if not (dag and layer.flatten):
                    tensor[k + 1] = srcs[0]
                    continue
                layer = Flatten()
            kept.append(layer)
            tensor[k + 1] = len(kept)
            layer.src = None if srcs == (len(kept) - 1,) else srcs
        return kept

    def sources(self, i: int) -> tuple:
        """Tensor numbers read by ``layers[i]``."""
        src = self.layers[i].src
        return (i,) if src is None else tuple(src)

    def validate(self):
        shape = tuple(self.in_shape) if self.in_shape is not None else (self.in_features,)
        if int(np.prod(shape)) != self.in_features:
            raise UnsupportedLayer(f"input shape {shape} does not have {self.in_features} values")
        self.in_shape = shape if len(shape) == 3 else None
        users = [i for i in range(len(self.layers)) if 0 in self.sources(i)]       # the layers reading the input
        if len(shape) == 3 and shape[1] == 1 and any(isinstance(l, GRAPH_OPS) for l in self.layers) \
                and not any(isinstance(self.layers[i], (Conv2D, MaxPool, AvgPool)) for i in users):
            shape = (shape[0], shape[2])            # a (C, 1, L) signal that no convolution reads is a (C, L) sequence
        self.shapes = [shape]                       # the shape of every tensor: the input, then each layer's output
        self.uses = [0] * (len(self.layers) + 1)    # how many layers read each tensor
        for i, layer in enumerate(self.layers):
            if not isinstance(layer, SUPPORTED):
                raise UnsupportedLayer(
                    f"layer {i} ({layer.kind}) is not supported yet; supported layers: "
                    + ", ".join(c.__name__ for c in SUPPORTED))
            srcs = self.sources(i)
            if any(not 0 <= t <= i for t in srcs):
                raise UnsupportedLayer(f"layer {i} ({layer.describe()}) reads tensors {srcs}, which are not computed yet")
            if not srcs or layer.arity is not None and len(srcs) != layer.arity:
                raise UnsupportedLayer(f"layer {i} ({layer.describe()}) reads {len(srcs)} tensors")
            for t in srcs:
                self.uses[t] += 1
            layer.in_shapes = tuple(self.shapes[t] for t in srcs)
            shape = self.shapes[srcs[0]]
            if isinstance(layer, Argmax) and (i != len(self.layers) - 1 or layer.src is not None):
                raise UnsupportedLayer("Argmax must be the last layer")
            if isinstance(layer, Dense):
                width = int(np.prod(shape))
                if layer.in_features == width:
                    layer.rows, shape = 1, (layer.out_features,)
                elif len(shape) >= 2 and shape[-1] == layer.in_features:     # applied to every row
                    layer.rows, shape = int(np.prod(shape[:-1])), (*shape[:-1], layer.out_features)
                else:
                    raise UnsupportedLayer(
                        f"layer {i} ({layer.describe()}) expects {layer.in_features} inputs but receives {width}")
            elif isinstance(layer, (LSTM, GRU, Bidirectional)):
                if int(np.prod(shape)) != layer.in_features:
                    raise UnsupportedLayer(f"layer {i} ({layer.describe()}) expects {layer.in_features} inputs "
                                           f"({layer.steps} steps of {layer.features}) but receives {int(np.prod(shape))}")
                shape = layer.out_shape(shape) if isinstance(layer, Bidirectional) else (layer.out_features,)
            elif isinstance(layer, GroupNorm):
                shape = layer.out_shape(shape)
            elif isinstance(layer, (Conv2D, MaxPool, AvgPool, Upsample, ZeroStuff)):
                if len(shape) != 3:
                    raise UnsupportedLayer(f"layer {i} ({layer.describe()}) needs an image input (channels, height, "
                                           f"width), but receives a vector of {int(np.prod(shape))}")
                layer.in_shape = shape
                shape = layer.out_shape(shape)
            elif isinstance(layer, Flatten):
                shape = (int(np.prod(shape)),)
            elif isinstance(layer, GRAPH_OPS):
                shape = layer.out_shape(*layer.in_shapes)
            elif isinstance(layer, Softmax):
                shape = layer.out_shape(shape)
            elif isinstance(layer, (LayerNorm, RMSNorm)):
                if len(layer.weight) != shape[-1]:
                    raise UnsupportedLayer(f"layer {i} ({layer.describe()}) expects {len(layer.weight)} features "
                                           f"but receives {'x'.join(map(str, shape))}")
            self.shapes.append(shape)
        for t, n in enumerate(self.uses[:-1]):
            if n == 0:
                raise UnsupportedLayer(f"tensor {t} is never used: every layer must contribute to the output")
        if not any(isinstance(l, (Dense, LSTM, GRU, Bidirectional)) for l in self.layers):
            raise UnsupportedLayer("the model has no Dense/Linear layer")
        self.out_features = int(np.prod(shape))
        embeds = [isinstance(self.layers[i], Gather) for i in users]
        if any(embeds) and not all(embeds):
            raise UnsupportedLayer("the model input is used both as token ids (Gather) and as features")
        self.input_vocab = min((self.layers[i].table.shape[0] for i in users), default=0) if any(embeds) else None
        if self.input_vocab is None and any(isinstance(l, Gather) for l in self.layers):
            raise UnsupportedLayer("Gather is only supported on the model input (integer token ids)")

    @property
    def is_dag(self) -> bool:
        """Does the model use more than a chain of Dense/Conv/Pool/ReLU layers?"""
        return any(isinstance(l, GRAPH_OPS) for l in self.layers)

    @property
    def ends_with_argmax(self) -> bool:
        return bool(self.layers) and isinstance(self.layers[-1], Argmax)

    def forward(self, x: np.ndarray, logits: bool = True) -> np.ndarray:
        """Float reference. With ``logits=True`` a trailing Argmax is skipped."""
        env = [np.asarray(x, dtype=np.float64)]
        for i, layer in enumerate(self.layers):
            if logits and isinstance(layer, Argmax):
                break
            env.append(layer.forward(*[env[t] for t in self.sources(i)]))
        return env[-1]

    def predict(self, x: np.ndarray) -> np.ndarray:
        return np.argmax(self.forward(x, logits=True), axis=-1)

    def fold_input_normalization(self, mean, std) -> "ModelGraph":
        """Fold ``(x - mean) / std`` preprocessing into the first layer (Dense or Conv2D).

        The returned graph takes *raw* features, so the FPGA sees raw measurements and the
        host does no float preprocessing beyond the input scale. ``mean`` and ``std`` are
        per feature for a Dense layer; for a Conv2D layer one value or one per input channel
        (with zero padding, a nonzero mean cannot be folded exactly and is rejected).
        """
        layers = list(self.layers)
        first = layers[0] if layers else None
        if self.uses[0] != 1:
            raise UnsupportedLayer("input normalization cannot be folded into the first layer: the input is used again")
        if isinstance(first, Dense):
            mean = np.asarray(mean, dtype=np.float64).reshape(-1)
            std = np.asarray(std, dtype=np.float64).reshape(-1)
            w = first.weight / std
            layers[0] = Dense(w, first.bias - w @ mean)
            layers[0].src = first.src
        elif isinstance(first, Conv2D) and first.groups == 1:
            cin = first.weight.shape[1]
            mean = np.broadcast_to(np.asarray(mean, dtype=np.float64).reshape(-1), (cin,))
            std = np.broadcast_to(np.asarray(std, dtype=np.float64).reshape(-1), (cin,))
            if max(first.padding) and np.any(mean != 0):
                raise UnsupportedLayer("a nonzero input mean cannot be folded into a padded convolution")
            w = first.weight / std[None, :, None, None]
            layers[0] = Conv2D(w, first.bias - np.einsum("oiyx,i->o", w, mean), first.stride, first.padding, dilation=first.dilation)
            layers[0].src = first.src
        else:
            raise UnsupportedLayer("input normalization can only be folded into a leading Dense or ungrouped Conv2D layer")
        return ModelGraph(layers, self.in_features, self.source, self.notes + ["input normalization folded into layer 0"],
                          self.in_shape, self.class_names)

    def summary(self) -> str:
        start = "x".join(map(str, self.in_shape)) if self.in_shape else str(self.in_features)
        return " -> ".join([f"in[{start}]"] + [l.describe() + ("" if l.src is None else " of " + ",".join(
            "in" if t == 0 else f"#{t}" for t in l.src)) for l in self.layers])
