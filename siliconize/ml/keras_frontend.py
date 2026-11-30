# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""Keras / TensorFlow -> ModelGraph, by reading the layers and weights of a ``keras.Sequential``.

Supported layers: ``InputLayer``, ``Dense`` (activation ``"relu"`` or ``"linear"``/None, with
or without bias), ``Conv2D``/``Conv1D`` (``"valid"`` padding, or ``"same"`` with stride 1 and an odd
kernel), ``MaxPooling``/``AveragePooling`` 1D/2D (``"valid"``), ``ReLU`` (plain, no
``max_value``/``negative_slope``/``threshold``), ``Activation("relu" | "linear")``, ``Dropout`` and
``Flatten``. Anything else raises :class:`UnsupportedLayer` naming the layer.

Keras keeps images channels-last. The graph is channels-first, so kernels are transposed and the
Dense layer after a ``Flatten`` gets its columns reordered; an image input must have one channel
(its flat order is then the same in both). :class:`ChannelsLast` holds that bookkeeping; the TFLite front end
(also channels-last) shares it.

``graph_from_keras`` takes a model or the path of a ``.keras`` / ``.h5`` file (loaded with
``keras.models.load_model(path, compile=False)``; ``safe_mode`` stays on, so a file with a Lambda layer is refused).
"""

from __future__ import annotations

import os

import numpy as np

from .graph import AvgPool, Conv2D, Dense, Identity, MaxPool, ModelGraph, ReLU, UnsupportedLayer

_PLANNED = ("GlobalAveragePooling1D", "GlobalAveragePooling2D", "GlobalMaxPooling1D", "GlobalMaxPooling2D",
            "DepthwiseConv2D", "SeparableConv2D", "Conv1DTranspose", "Conv2DTranspose")


def symmetric_padding(what, padding, kernel, strides):
    """Per-axis padding of ``"valid"`` / ``"same"`` (any case); ``same`` only where it is symmetric."""
    padding = padding.lower()
    if padding == "valid":
        return (0,) * len(kernel)
    if padding == "same" and all(k % 2 == 1 for k in kernel) and all(t == 1 for t in strides):
        return tuple((k - 1) // 2 for k in kernel)
    raise UnsupportedLayer(f"{what}: padding {padding!r} is only supported as 'valid', or "
                           "'same' with stride 1 and an odd kernel")


class ChannelsLast:
    """Where a channels-last model is in the channels-first graph: the feature-map shape, and a pending Flatten.

    ``image`` is the (channels, height, width) of the current feature map, None once it is a flat vector;
    ``reorder`` is the (H, W, C) of a Flatten that the next Dense layer's columns must undo.
    """

    def __init__(self, dims):
        """``dims``: the per-example input shape, (features,), (length, 1) or (height, width, 1)."""
        self.image = self.reorder = None
        self.in_shape = None
        if len(dims) > 1:
            if dims[-1] != 1:
                raise UnsupportedLayer("image inputs with several channels are not supported "
                                       "(the model is channels-last, the hardware input is channels-first)")
            self.image = (1, 1, dims[0]) if len(dims) == 2 else (1, dims[0], dims[1])
            self.in_shape = self.image
        self.n_in = int(np.prod(dims))

    def require_image(self, what):
        if self.image is None:
            raise UnsupportedLayer(f"{what} needs an image input")

    def feature(self, layer):
        """Record a Conv/pool layer."""
        self.image = layer.out_shape(self.image)

    def flatten(self):
        if self.image is not None:
            c, h, w = self.image
            self.reorder, self.image = (h, w, c), None

    def dense(self, weight):
        """``weight`` (out, in) in the model's (H, W, C) flat order -> the graph's (C, H, W) order."""
        if self.reorder is not None:
            h, w, c = self.reorder
            weight = weight.reshape(-1, h, w, c).transpose(0, 3, 1, 2).reshape(weight.shape[0], -1)
            self.reorder = None
        self.image = None
        return weight


def _activation(name, layer):
    if name in (None, "linear"):
        return []
    if name == "relu":
        return [ReLU()]
    raise UnsupportedLayer(f"Keras layer {layer.name!r}: activation {name!r} is not supported (use 'relu' or 'linear')")


def _activation_name(act):
    if act is None:
        return None
    if isinstance(act, str):
        return act
    return getattr(act, "__name__", str(act))


def _feature_layer(layer, cls, is_1d):
    """Conv/pool Layer of a Keras layer; 1-D layers become 2-D ones on a height of 1."""
    cfg = layer.get_config()
    if cls.startswith("Conv"):
        kernel = np.asarray(layer.kernel.numpy(), dtype=np.float64)          # (k.., in, out)
        bias = np.asarray(layer.bias.numpy(), dtype=np.float64) if layer.use_bias else None
        if tuple(cfg.get("dilation_rate", (1,))) != (1,) * len(cfg.get("dilation_rate", (1,))) or cfg.get("groups", 1) != 1:
            raise UnsupportedLayer(f"Keras layer {layer.name!r}: dilation and groups are not supported")
        weight = np.moveaxis(kernel, (-1, -2), (0, 1))                      # (out, in, k..)
        strides = tuple(cfg["strides"])
        if is_1d:
            weight = weight[:, :, None, :]
            strides, ksize = (1, strides[0]), (1, kernel.shape[0])
        else:
            ksize = kernel.shape[:2]
        pad = symmetric_padding(f"Keras layer {layer.name!r}", layer.padding,
                                (kernel.shape[0],) if is_1d else ksize, strides[-1:] if is_1d else strides)
        return Conv2D(weight, bias, strides, (0, pad[0]) if is_1d else pad)
    size, strides = tuple(cfg["pool_size"]), tuple(cfg["strides"])
    if layer.padding != "valid":
        raise UnsupportedLayer(f"Keras layer {layer.name!r}: only 'valid' pooling is supported")
    if is_1d:
        size, strides = (1, size[0]), (1, strides[0])
    return (MaxPool if cls.startswith("Max") else AvgPool)(size, strides)


def graph_from_keras(model) -> ModelGraph:
    """``model``: a ``keras.Sequential``, or the path of a ``.keras`` / ``.h5`` file holding one."""
    import keras

    if isinstance(model, (str, os.PathLike)):
        model = keras.models.load_model(model, compile=False)
    if not isinstance(model, keras.Sequential):
        raise UnsupportedLayer("only keras.Sequential models are supported (functional/subclassed models: "
                               "export to a Sequential, or use the JAX/PyTorch front ends)")
    in_shape = model.inputs[0].shape if getattr(model, "inputs", None) else None
    if in_shape is None or len(in_shape) not in (2, 3, 4) or any(d is None for d in in_shape[1:]):
        raise UnsupportedLayer(f"the model must take a (batch, features) or image input; got shape {in_shape} "
                               "(build it with keras.Input(shape=...))")
    track = ChannelsLast([int(d) for d in in_shape[1:]])
    layers = []
    for layer in model.layers:
        cls = type(layer).__name__
        if cls == "InputLayer":
            continue
        if cls == "Dense":
            kernel = np.asarray(layer.kernel.numpy(), dtype=np.float64)       # (in, out)
            bias = np.asarray(layer.bias.numpy(), dtype=np.float64) if layer.use_bias else None
            layers.append(Dense(track.dense(kernel.T), bias))
            layers += _activation(_activation_name(layer.activation), layer)
        elif cls in ("Conv1D", "Conv2D", "MaxPooling1D", "MaxPooling2D", "AveragePooling1D", "AveragePooling2D"):
            track.require_image(f"Keras layer {layer.name!r} ({cls})")
            new = _feature_layer(layer, cls, cls.endswith("1D"))
            layers.append(new)
            track.feature(new)
            if cls.startswith("Conv"):
                layers += _activation(_activation_name(layer.activation), layer)
        elif cls == "ReLU":
            cfg = layer.get_config()
            if cfg.get("max_value") is not None or cfg.get("negative_slope", 0) or cfg.get("threshold", 0):
                raise UnsupportedLayer(f"Keras layer {layer.name!r}: only a plain ReLU is supported")
            layers.append(ReLU())
        elif cls == "Activation":
            layers += _activation(_activation_name(layer.activation), layer)
        elif cls in ("Dropout", "GaussianDropout", "GaussianNoise", "AlphaDropout"):
            layers.append(Identity())          # no-ops at inference
        elif cls == "Flatten":
            track.flatten()
            layers.append(Identity())
        elif cls in _PLANNED:
            raise UnsupportedLayer(f"Keras layer {layer.name!r} ({cls}) is not supported")
        else:
            raise UnsupportedLayer(f"Keras layer {layer.name!r} ({cls}) is not supported "
                                   "(supported: Dense, Conv1D/2D, pooling, ReLU, Activation, Dropout, Flatten)")
    return ModelGraph(layers, track.n_in, source="Keras", in_shape=track.in_shape)
