# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""A tiny, framework-neutral layer graph.

Every front end (PyTorch, Keras, JAX, ONNX) produces a :class:`ModelGraph`: an ordered list of
layers applied one after the other to one input, a flat vector of ``in_features`` values or a
(channels, height, width) feature map flattened in that order. The graph holds the trained
*float* weights as NumPy arrays and can run itself in float (``forward``), which is how the
importers are checked against the framework's own output.

Layers: :class:`Dense` (with bias), :class:`Conv2D` (:func:`Conv1D` is a Conv2D of height 1),
:class:`MaxPool`, :class:`AvgPool`, :class:`Flatten`, :class:`ReLU`, :class:`Identity` and a last
:class:`Argmax`.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


class UnsupportedLayer(ValueError):
    """A layer or operation the ML flow cannot (yet) turn into hardware."""


@dataclass
class Layer:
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
        return x @ self.weight.T + self.bias

    def describe(self):
        return f"Dense({self.in_features} -> {self.out_features})"


@dataclass
class ReLU(Layer):
    def forward(self, x):
        return np.maximum(x, 0.0)


@dataclass
class Identity(Layer):
    """No-op (e.g. Dropout in inference mode, a linear activation)."""

    def forward(self, x):
        return x


@dataclass
class Argmax(Layer):
    """Index of the largest value (first one on ties, like NumPy/PyTorch/JAX)."""

    def forward(self, x):
        return np.argmax(x, axis=-1)


# -- layers on feature maps ---------------------------------------------------------------
# A feature map is a flat vector in (channels, height, width) order (PyTorch / ONNX NCHW); the
# graph tracks the shape, so ``forward`` of these layers needs the shape bound by ModelGraph.
def _pair(v, name):
    v = (v, v) if isinstance(v, (int, np.integer)) else tuple(int(a) for a in v)
    if len(v) != 2:
        raise UnsupportedLayer(f"{name} must be one or two integers, got {v}")
    return v


def _windows(x, shape, kh, kw, sh, sw):
    """Sliding windows of a batch of flat feature maps: shape (N, C, OH, OW, kh, kw)."""
    c, h, w = shape
    maps = x.reshape(-1, c, h, w)
    win = np.lib.stride_tricks.sliding_window_view(maps, (kh, kw), axis=(2, 3))
    return win[:, :, ::sh, ::sw]


@dataclass
class Conv2D(Layer):
    """``y[o] = bias[o] + sum_{i,dy,dx} weight[o,i,dy,dx] * x[i, sy*r+dy-py, sx*c+dx-px]``, zero padding.

    ``weight`` is (out_channels, in_channels, kh, kw), like PyTorch/ONNX.
    """

    weight: np.ndarray
    bias: np.ndarray | None = None
    stride: tuple = (1, 1)
    padding: tuple = (0, 0)
    in_shape: tuple | None = field(default=None, repr=False)

    def __post_init__(self):
        self.weight = np.asarray(self.weight, dtype=np.float64)
        if self.weight.ndim != 4:
            raise UnsupportedLayer(f"Conv2D weight must be 4-D (out, in, kh, kw), got shape {self.weight.shape}")
        self.bias = np.zeros(self.weight.shape[0]) if self.bias is None else np.asarray(self.bias, np.float64).reshape(-1)
        if self.bias.shape != (self.weight.shape[0],):
            raise UnsupportedLayer(f"Conv2D bias shape {self.bias.shape} does not match {self.weight.shape[0]} channels")
        self.stride, self.padding = _pair(self.stride, "stride"), _pair(self.padding, "padding")
        if min(self.stride) < 1 or min(self.padding) < 0:
            raise UnsupportedLayer("Conv2D needs stride >= 1 and padding >= 0")

    @property
    def kernel(self) -> tuple:
        return self.weight.shape[2:]

    def out_shape(self, shape):
        c, h, w = shape
        if c != self.weight.shape[1]:
            raise UnsupportedLayer(f"{self.describe()} expects {self.weight.shape[1]} input channels, got {c}")
        (kh, kw), (sh, sw), (ph, pw) = self.kernel, self.stride, self.padding
        oh, ow = (h + 2 * ph - kh) // sh + 1, (w + 2 * pw - kw) // sw + 1
        if oh < 1 or ow < 1:
            raise UnsupportedLayer(f"{self.describe()}: the {kh}x{kw} kernel does not fit a {h}x{w} input")
        return self.weight.shape[0], oh, ow

    def forward(self, x):
        c, h, w = self.in_shape
        (ph, pw) = self.padding
        maps = x.reshape(-1, c, h, w)
        maps = np.pad(maps, ((0, 0), (0, 0), (ph, ph), (pw, pw)))
        win = _windows(maps.reshape(len(maps), -1), (c, h + 2 * ph, w + 2 * pw), *self.kernel, *self.stride)
        y = np.einsum("ncrsyx,ocyx->nors", win, self.weight) + self.bias[None, :, None, None]
        return y.reshape(len(y), -1)

    def describe(self):
        o, i, kh, kw = self.weight.shape
        return f"Conv2D({i} -> {o}, {kh}x{kw}" + (f", stride {self.stride}" if self.stride != (1, 1) else "") + \
            (f", padding {self.padding}" if self.padding != (0, 0) else "") + ")"


def Conv1D(weight, bias=None, stride=1, padding=0) -> Conv2D:
    """A 1-D convolution is a Conv2D on a (channels, 1, length) map; ``weight`` is (out, in, k)."""
    weight = np.asarray(weight, dtype=np.float64)
    if weight.ndim != 3:
        raise UnsupportedLayer(f"Conv1D weight must be 3-D (out, in, k), got shape {weight.shape}")
    return Conv2D(weight[:, :, None, :], bias, (1, int(stride)), (0, int(padding)))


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


SUPPORTED = (Dense, ReLU, Identity, Argmax, Conv2D, MaxPool, AvgPool, Flatten)


@dataclass
class ModelGraph:
    """A sequential model: ``layers`` applied in order to a vector of ``in_features``
    (``in_shape`` = (channels, height, width) when the input is an image)."""

    layers: list[Layer]
    in_features: int
    source: str = "numpy"           # which framework it came from (for documentation)
    notes: list[str] = field(default_factory=list)
    in_shape: tuple | None = None
    class_names: list | None = None     # label of each output index (e.g. scikit-learn ``classes_``)

    def __post_init__(self):
        self.layers = [l for l in self.layers if not isinstance(l, Identity)]
        self.validate()

    def validate(self):
        shape = tuple(self.in_shape) if self.in_shape is not None else (self.in_features,)
        if int(np.prod(shape)) != self.in_features:
            raise UnsupportedLayer(f"input shape {shape} does not have {self.in_features} values")
        self.in_shape = shape if len(shape) == 3 else None
        self.shapes = [shape]                       # the shape after each layer (and before the first)
        for i, layer in enumerate(self.layers):
            if not isinstance(layer, SUPPORTED):
                raise UnsupportedLayer(
                    f"layer {i} ({layer.kind}) is not supported yet; supported layers: "
                    + ", ".join(c.__name__ for c in SUPPORTED))
            if isinstance(layer, Argmax) and i != len(self.layers) - 1:
                raise UnsupportedLayer("Argmax must be the last layer")
            if isinstance(layer, Dense):
                width = int(np.prod(shape))
                if layer.in_features != width:
                    raise UnsupportedLayer(
                        f"layer {i} ({layer.describe()}) expects {layer.in_features} inputs but receives {width}")
                shape = (layer.out_features,)
            elif isinstance(layer, (Conv2D, MaxPool, AvgPool)):
                if len(shape) != 3:
                    raise UnsupportedLayer(f"layer {i} ({layer.describe()}) needs an image input (channels, height, "
                                           f"width), but receives a vector of {int(np.prod(shape))}")
                layer.in_shape = shape
                shape = layer.out_shape(shape)
            elif isinstance(layer, Flatten):
                shape = (int(np.prod(shape)),)
            self.shapes.append(shape)
        if not any(isinstance(l, Dense) for l in self.layers):
            raise UnsupportedLayer("the model has no Dense/Linear layer")
        self.out_features = int(np.prod(shape))

    @property
    def ends_with_argmax(self) -> bool:
        return bool(self.layers) and isinstance(self.layers[-1], Argmax)

    def forward(self, x: np.ndarray, logits: bool = True) -> np.ndarray:
        """Float reference. With ``logits=True`` a trailing Argmax is skipped."""
        x = np.asarray(x, dtype=np.float64)
        for layer in self.layers:
            if logits and isinstance(layer, Argmax):
                break
            x = layer.forward(x)
        return x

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
        if isinstance(first, Dense):
            mean = np.asarray(mean, dtype=np.float64).reshape(-1)
            std = np.asarray(std, dtype=np.float64).reshape(-1)
            w = first.weight / std
            layers[0] = Dense(w, first.bias - w @ mean)
        elif isinstance(first, Conv2D):
            cin = first.weight.shape[1]
            mean = np.broadcast_to(np.asarray(mean, dtype=np.float64).reshape(-1), (cin,))
            std = np.broadcast_to(np.asarray(std, dtype=np.float64).reshape(-1), (cin,))
            if max(first.padding) and np.any(mean != 0):
                raise UnsupportedLayer("a nonzero input mean cannot be folded into a padded convolution")
            w = first.weight / std[None, :, None, None]
            layers[0] = Conv2D(w, first.bias - np.einsum("oiyx,i->o", w, mean), first.stride, first.padding)
        else:
            raise UnsupportedLayer("input normalization can only be folded into a leading Dense or Conv2D layer")
        return ModelGraph(layers, self.in_features, self.source, self.notes + ["input normalization folded into layer 0"],
                          self.in_shape, self.class_names)

    def summary(self) -> str:
        start = "x".join(map(str, self.in_shape)) if self.in_shape else str(self.in_features)
        return " -> ".join([f"in[{start}]"] + [l.describe() for l in self.layers])
