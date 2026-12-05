# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""Keras / TensorFlow -> ModelGraph, by reading the layers and weights of a ``keras.Sequential`` or of a functional
``keras.Model`` with one input and one output (a tensor may feed several layers: a residual connection).

Supported layers: ``InputLayer``, ``Dense`` (activation ``"relu"`` or ``"linear"``/None, with
or without bias), ``Conv2D``/``Conv1D`` (``"valid"`` padding, or ``"same"`` with stride 1 and an odd
kernel; ``groups``, ``dilation_rate``) and ``DepthwiseConv2D``, ``MaxPooling``/``AveragePooling`` 1D/2D (``"valid"``), ``ReLU`` (plain, no
``max_value``/``negative_slope``/``threshold``), ``Activation("relu" | "linear")``, ``Dropout`` and
``Flatten``, ``LeakyReLU``, ``ELU``, ``Softmax`` (last axis), ``BatchNormalization`` (folded into the Dense/Conv layer before
it), ``LayerNormalization`` and ``RMSNormalization`` (over the features of a vector), ``GroupNormalization`` (channels last, on a
feature map or a vector), the lookup-table activations
(``sigmoid``, ``tanh``, ``gelu``, ``silu``, ``hard_sigmoid``, ``hard_swish``, ``elu``, ``leaky_relu``, ``relu6``,
``exponential``: :class:`Activation`), ``LSTM`` and ``GRU`` (forward, or inside ``Bidirectional(merge_mode="concat")``, default activations, ``reset_after=True``, as the first
layer or after another recurrent layer; ``return_sequences`` or the last state; an input of (steps, features)),
``Conv1DTranspose`` / ``Conv2DTranspose`` (``valid`` / ``same``) and ``UpSampling1D`` / ``UpSampling2D`` (nearest, bilinear);
and for transformers ``MultiHeadAttention`` (self or cross attention, ``use_causal_mask``; no ``attention_mask`` tensor,
``attention_axes``, ``use_gate`` or ``sliding_window``), ``Add``, ``Multiply``, ``Concatenate``, ``Dot`` (of two activations; ``axes`` (2, 1) or
(2, 2), no normalization), ``Reshape``, ``Permute``, ``Cropping1D``, ``Rescaling`` (a constant scale and offset) and
``Embedding`` (token ids as the integer model input); ``Dense`` on a (rows, features) tensor is applied to every row.
Anything else raises :class:`UnsupportedLayer` naming the layer.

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

from .graph import (GRU, LSTM, Activation, Add, AvgPool, Bidirectional, Concat, Conv2D, ConvTranspose1D, ConvTranspose2D,
                    Dense, Gather, GroupNorm, Identity, LayerNorm, MatMul, MaxPool, ModelGraph, Mul, ReLU, Reshape, RMSNorm,
                    Slice, Softmax, Transpose, UnsupportedLayer, Upsample, attention, fold_batchnorm, merge_heads,
                    split_heads, squeezed)

_PLANNED = ("GlobalAveragePooling1D", "GlobalAveragePooling2D", "GlobalMaxPooling1D", "GlobalMaxPooling2D",
            "SeparableConv2D")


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


_TABLES = {                          # Keras activation name -> Activation (Keras 3 constants)
    "sigmoid": ("sigmoid",), "tanh": ("tanh",), "gelu": ("gelu",), "gelu_tanh": ("gelu_tanh",),
    "silu": ("silu",), "swish": ("silu",), "hard_sigmoid": ("hardsigmoid", 1 / 6, 0.5),
    "hard_silu": ("hardswish", 1 / 6, 0.5), "hard_swish": ("hardswish", 1 / 6, 0.5), "elu": ("elu", 1.0),
    "leaky_relu": ("leaky_relu", 0.2), "relu6": ("clip", 0.0, 6.0), "exponential": ("exp",),
}


def _last_axis(layer, cls):
    """Softmax / normalization layers must work over the last axis (the features / channels)."""
    axis = layer.axis if isinstance(layer.axis, (list, tuple)) else [layer.axis]
    if len(axis) != 1 or axis[0] not in (-1, len(layer.input.shape) - 1):
        raise UnsupportedLayer(f"Keras layer {layer.name!r} ({cls}): only the last axis is supported (axis={layer.axis})")


def _activation(name, layer):
    if name in (None, "linear"):
        return []
    if name == "relu":
        return [ReLU()]
    if name in _TABLES:
        return [Activation(*_TABLES[name])]
    if name == "softmax":
        return [Softmax()]
    raise UnsupportedLayer(f"Keras layer {layer.name!r}: activation {name!r} is not supported (use 'relu', 'softmax', "
                           f"'linear' or one of {', '.join(sorted(_TABLES))})")


def _activation_name(act):
    """Name of a Keras activation (a string or a function); ``gelu(approximate=True)`` is ``gelu_tanh``."""
    if act is None:
        return None
    if isinstance(act, str):
        return act
    if hasattr(act, "func"):                                  # functools.partial(keras.activations.gelu, approximate=True)
        return "gelu_tanh" if act.func.__name__ == "gelu" and act.keywords.get("approximate") else act.func.__name__
    return getattr(act, "__name__", str(act))


def _feature_layer(layer, cls, is_1d):
    """Conv/pool Layer of a Keras layer; 1-D layers become 2-D ones on a height of 1."""
    cfg = layer.get_config()
    if cls.startswith("Conv") or cls == "DepthwiseConv2D":
        kernel = np.asarray(layer.kernel.numpy(), dtype=np.float64)          # (k.., in / groups, out)
        bias = np.asarray(layer.bias.numpy(), dtype=np.float64) if layer.use_bias else None
        dilation = tuple(cfg.get("dilation_rate", (1,)))
        groups = cfg.get("groups", 1)
        if cls == "DepthwiseConv2D":                                         # (kh, kw, in, multiplier): one group per input
            groups = kernel.shape[2]
            kernel = kernel.reshape(*kernel.shape[:2], 1, -1)
        weight = np.moveaxis(kernel, (-1, -2), (0, 1))                      # (out, in / groups, k..)
        strides = tuple(cfg["strides"])
        extent = tuple((k - 1) * d + 1 for k, d in zip(kernel.shape[:len(dilation)], dilation))      # the window's span
        pad = symmetric_padding(f"Keras layer {layer.name!r}", layer.padding, extent, strides[-1:] if is_1d else strides)
        if is_1d:
            weight, strides, dilation, pad = weight[:, :, None, :], (1, strides[0]), (1, dilation[0]), (0, pad[0])
        return Conv2D(weight, bias, strides, pad, groups=groups, dilation=dilation)
    size, strides = tuple(cfg["pool_size"]), tuple(cfg["strides"])
    if layer.padding != "valid":
        raise UnsupportedLayer(f"Keras layer {layer.name!r}: only 'valid' pooling is supported")
    if is_1d:
        size, strides = (1, size[0]), (1, strides[0])
    return (MaxPool if cls.startswith("Max") else AvgPool)(size, strides)


def _recurrent(layer, cls, steps, backward=False):
    """The :class:`LSTM` / :class:`GRU` of a Keras layer (gate order i f c o / z r h -> i f g o / r z n)."""
    cfg = layer.get_config()
    if bool(cfg.get("go_backwards")) != backward or cfg.get("stateful") or cfg.get("activation") != "tanh" \
            or cfg.get("recurrent_activation") != "sigmoid" or not cfg.get("use_bias", True):
        raise UnsupportedLayer(f"Keras layer {layer.name!r} ({cls}): only a stateless layer with tanh / sigmoid "
                               "activations and a bias is supported (forward, or backward inside Bidirectional)")
    kernel, recurrent, bias = (np.asarray(v.numpy(), dtype=np.float64) for v in
                               (layer.cell.kernel, layer.cell.recurrent_kernel, layer.cell.bias))
    hid = recurrent.shape[0]
    if cls == "LSTM":
        return LSTM(kernel.T, recurrent.T, bias, None, steps=steps, sequence=cfg["return_sequences"])
    if not cfg.get("reset_after", True):
        raise UnsupportedLayer(f"Keras layer {layer.name!r} (GRU): only reset_after=True (the default) is supported")
    order = np.concatenate([np.arange(hid, 2 * hid), np.arange(hid), np.arange(2 * hid, 3 * hid)])    # z r h -> r z n
    return GRU(kernel.T[order], recurrent.T[order], bias[0][order], bias[1][order], steps=steps,
               sequence=cfg["return_sequences"])


def _bidirectional(layer, steps):
    """The :class:`Bidirectional` layer of a Keras ``Bidirectional(LSTM | GRU)`` (outputs concatenated)."""
    inner = type(layer.forward_layer).__name__
    if inner not in ("LSTM", "GRU") or layer.merge_mode != "concat" or layer.get_config()["layer"]["config"].get("return_state"):
        raise UnsupportedLayer(f"Keras layer {layer.name!r} (Bidirectional): only an LSTM or GRU with merge_mode='concat' "
                               "and no returned states is supported")
    return Bidirectional(_recurrent(layer.forward_layer, inner, steps),
                         _recurrent(layer.backward_layer, inner, steps, backward=True))


def _transpose_layers(layer, cls):
    """:func:`ConvTranspose2D` / :func:`ConvTranspose1D` layers of a Keras ``Conv*DTranspose`` layer."""
    cfg = layer.get_config()
    n = 1 if cls == "Conv1DTranspose" else 2
    if any(d != 1 for d in cfg.get("dilation_rate", (1,))) or cfg.get("groups", 1) != 1:
        raise UnsupportedLayer(f"Keras layer {layer.name!r}: dilation and groups are not supported")
    kernel = np.asarray(layer.kernel.numpy(), dtype=np.float64)                  # (k.., out, in)
    weight = np.moveaxis(kernel, (-1, -2), (0, 1))                               # (in, out, k..)
    bias = np.asarray(layer.bias.numpy(), dtype=np.float64) if layer.use_bias else None
    strides = tuple(cfg["strides"])
    out_pad = tuple(cfg.get("output_padding") or (0,) * n)
    if layer.padding == "same":
        if any(o for o in out_pad):
            raise UnsupportedLayer(f"Keras layer {layer.name!r}: output_padding with padding='same' is not supported")
        # output = input * stride: crop (kernel - stride) from the full output, the odd one off the end
        crop = [k - t for k, t in zip(kernel.shape[:n], strides)]
        padding = tuple(max(c, 0) // 2 for c in crop)
        out_pad = tuple(2 * p - c for p, c in zip(padding, crop))
    else:
        padding = (0,) * n
    return (ConvTranspose2D if n == 2 else ConvTranspose1D)(weight, bias, *((strides, padding, out_pad) if n == 2 else
                                                                            (strides[0], padding[0], out_pad[0])))


def _multi_head_attention(layer, node, put, tensor):
    """``MultiHeadAttention`` of a functional model as Dense projections, Q K^T / Softmax / V and the output Dense; returns the
    output tensor. ``put(layer, *tensors)`` appends a graph layer reading those tensors and returns its tensor number;
    ``tensor`` maps a KerasTensor id to its tensor number."""
    cfg, called = layer.get_config(), node.arguments
    args = list(called.args) + [called.kwargs[k] for k in ("key",) if k in called.kwargs]
    extra = set(called.kwargs) - {"use_causal_mask", "key", "return_attention_scores", "training"}
    tensors = {id(t) for t in node.input_tensors}
    if extra or cfg["use_gate"] or cfg["sliding_window"] or cfg["output_shape"] is not None \
            or tuple(cfg["attention_axes"] or (1,)) != (1,) or called.kwargs.get("return_attention_scores") \
            or len(called.args) > 3 or {id(a) for a in args} != tensors or len(args) < 2 or any(a is None for a in args):
        raise UnsupportedLayer(f"Keras layer {layer.name!r} (MultiHeadAttention): only query / value / key tensors over the "
                               "step axis, with use_causal_mask, are supported (no attention_mask, attention_axes, "
                               "use_gate, sliding_window, output_shape or returned scores)")
    query, value, key = args[0], args[1], args[2] if len(args) > 2 else args[1]
    heads, (tq, tk) = cfg["num_heads"], (int(query.shape[1]), int(key.shape[1]))

    def project(source, kernel, bias, steps):
        """Dense of every row to heads * size, then (heads, steps, size)."""
        w = np.asarray(kernel.numpy(), dtype=np.float64)                                    # (in, heads, size)
        b = np.asarray(bias.numpy(), dtype=np.float64).reshape(-1) if bias is not None else None
        out = put(Dense(w.reshape(w.shape[0], -1).T, b), tensor[id(source)])
        return split_heads(put, out, steps, heads, w.shape[2])

    q = project(query, layer._query_dense.kernel, layer._query_dense.bias, tq)
    k = project(key, layer._key_dense.kernel, layer._key_dense.bias, tk)
    v = project(value, layer._value_dense.kernel, layer._value_dense.bias, tk)
    dk, dv = cfg["key_dim"], cfg["value_dim"] or cfg["key_dim"]
    excluded = np.triu(np.ones((tq, tk), dtype=bool), 1) if called.kwargs.get("use_causal_mask") \
        else np.zeros((tq, tk), dtype=bool)
    scores = (heads, tq, tk)
    out = attention(put, q, k, v, (heads, tq, dk) if heads > 1 else (tq, dk), None,
                    np.broadcast_to(excluded, scores).reshape(squeezed(scores)))
    out = merge_heads(put, out, tq, heads, dv)
    w = np.asarray(layer._output_dense.kernel.numpy(), dtype=np.float64)                    # (heads, dv, out)
    bias = layer._output_dense.bias
    return put(Dense(w.reshape(-1, w.shape[-1]).T, np.asarray(bias.numpy(), dtype=np.float64) if bias is not None else None), out)


def graph_from_keras(model) -> ModelGraph:
    """``model``: a ``keras.Sequential`` or functional ``keras.Model``, or the path of a ``.keras`` / ``.h5`` file."""
    import keras

    if isinstance(model, (str, os.PathLike)):
        model = keras.models.load_model(model, compile=False)
    functional = type(model).__name__ == "Functional"
    if not isinstance(model, keras.Sequential) and not functional:
        raise UnsupportedLayer("only keras.Sequential and functional keras.Model models are supported "
                               "(subclassed models: use the JAX/PyTorch front ends)")
    in_shape = model.inputs[0].shape if getattr(model, "inputs", None) else None
    if in_shape is None or len(in_shape) not in (2, 3, 4) or any(d is None for d in in_shape[1:]):
        raise UnsupportedLayer(f"the model must take a (batch, features) or image input; got shape {in_shape} "
                               "(build it with keras.Input(shape=...))")
    if functional and (len(model.inputs) != 1 or len(model.outputs) != 1):
        raise UnsupportedLayer("a functional model must have one input and one output")
    dims = [int(d) for d in in_shape[1:]]
    first = next((type(l).__name__ for l in model.layers if type(l).__name__ != "InputLayer"), None)
    recurrent = first in ("LSTM", "GRU", "Bidirectional")                 # a flat (time, feature) input, read by the layer
    steps = dims[0] if len(dims) == 2 else 1
    sequence = functional and len(dims) > 1 and dims[-1] != 1 and not recurrent   # (steps, features): a Reshape after the flat input
    track = ChannelsLast([int(np.prod(dims))] if sequence or recurrent else dims)
    layers = []
    tensor = {id(model.inputs[0]): 0}          # functional models: KerasTensor -> tensor number in the graph
    cur = ()                                   # the tensors the next layer pushed reads (empty: the previous one)

    def put(layer, *sources):
        push(layer, sources)
        return len(layers)

    def push(layer, sources=()):
        nonlocal cur
        cur = sources or cur
        if cur and cur != (len(layers),):
            layer.src = cur
        cur = ()
        layers.append(layer)

    if sequence:
        push(Reshape(dims))
        tensor[id(model.inputs[0])] = 1
    for layer in model.layers:
        cls = type(layer).__name__
        if cls == "InputLayer":
            continue
        if functional:
            if len(layer._inbound_nodes) != 1:
                raise UnsupportedLayer(f"Keras layer {layer.name!r} is used more than once (shared layers are not supported)")
            node = layer._inbound_nodes[0]
            cur = tuple(tensor[id(t)] for t in node.input_tensors)

        def activation(name):
            for act in _activation(name, layer):
                push(act)

        if cls in ("LSTM", "GRU"):
            push(_recurrent(layer, cls, steps))
        elif cls == "Bidirectional":
            push(_bidirectional(layer, steps))
        elif cls in ("Conv1DTranspose", "Conv2DTranspose", "UpSampling1D", "UpSampling2D"):
            track.require_image(f"Keras layer {layer.name!r} ({cls})")
            if cls.startswith("Conv"):
                for part in _transpose_layers(layer, cls):
                    push(part)
                    track.feature(part)
                activation(_activation_name(layer.activation))
            else:
                cfg = layer.get_config()
                size = tuple(cfg["size"])
                mode = "linear" if cfg.get("interpolation", "nearest") == "bilinear" else cfg.get("interpolation", "nearest")
                push(Upsample(scale=(1, size[0]) if cls == "UpSampling1D" else size, mode=mode))
                track.feature(layers[-1])
        elif cls == "Dense":
            kernel = np.asarray(layer.kernel.numpy(), dtype=np.float64)       # (in, out)
            bias = np.asarray(layer.bias.numpy(), dtype=np.float64) if layer.use_bias else None
            push(Dense(track.dense(kernel.T), bias))
            activation(_activation_name(layer.activation))
        elif cls in ("Conv1D", "Conv2D", "DepthwiseConv2D", "MaxPooling1D", "MaxPooling2D", "AveragePooling1D", "AveragePooling2D"):
            track.require_image(f"Keras layer {layer.name!r} ({cls})")
            new = _feature_layer(layer, cls, cls.endswith("1D"))
            push(new)
            track.feature(new)
            if cls.startswith(("Conv", "Depthwise")):
                activation(_activation_name(layer.activation))
        elif cls == "ReLU":
            cfg = layer.get_config()
            top, slope = cfg.get("max_value"), cfg.get("negative_slope") or 0
            if cfg.get("threshold", 0) or (top is not None and slope):
                raise UnsupportedLayer(f"Keras layer {layer.name!r}: ReLU with a threshold, or with both max_value "
                                       "and negative_slope, is not supported")
            push(Activation("clip", 0.0, top) if top is not None else
                 Activation("leaky_relu", slope) if slope else ReLU())
        elif cls == "LeakyReLU":
            push(Activation("leaky_relu", layer.get_config().get("negative_slope", 0.3)))
        elif cls == "ELU":
            push(Activation("elu", layer.get_config().get("alpha", 1.0)))
        elif cls in ("Softmax", "BatchNormalization", "LayerNormalization", "RMSNormalization"):
            _last_axis(layer, cls)
            weights = {v.path.rsplit("/", 1)[-1]: np.asarray(v.numpy(), dtype=np.float64) for v in layer.weights}
            if cls == "Softmax":
                push(Softmax())
            elif cls == "BatchNormalization":
                if functional and (cur != (len(layers),) or sum(t is node.input_tensors[0] for l in model.layers
                                                                for n in l._inbound_nodes for t in n.input_tensors) != 1):
                    raise UnsupportedLayer(f"Keras layer {layer.name!r}: BatchNormalization can only be folded into the "
                                           "layer right before it, whose output nothing else reads")
                fold_batchnorm(layers, weights["moving_mean"], weights["moving_variance"], weights.get("gamma", 1.0),
                               weights.get("beta", 0.0), layer.epsilon)
            else:
                if track.image is not None or track.reorder is not None:
                    raise UnsupportedLayer(f"Keras layer {layer.name!r} ({cls}) is only supported on a flat vector (not on "
                                           "or right after a feature map)")
                gamma = weights.get("gamma", weights.get("scale", np.ones(int(layer.input.shape[-1]))))
                push(LayerNorm(gamma, weights.get("beta"), layer.epsilon) if cls == "LayerNormalization"
                     else RMSNorm(gamma, layer.epsilon))
        elif cls == "GroupNormalization":
            _last_axis(layer, cls)
            if track.reorder is not None or (track.image is None and len(layer.input.shape) != 2):
                raise UnsupportedLayer(f"Keras layer {layer.name!r} (GroupNormalization) is only supported on a feature map "
                                       "or a flat vector (channels last), not on a sequence or after a Flatten")
            push(GroupNorm(layer.groups, layer.gamma.numpy() if layer.scale else None,
                           layer.beta.numpy() if layer.center else None, layer.epsilon))
        elif cls == "Activation":
            activation(_activation_name(layer.activation))
        elif cls in ("Dropout", "GaussianDropout", "GaussianNoise", "AlphaDropout"):
            push(Identity())          # no-ops at inference
        elif cls == "Flatten":
            track.flatten()
            push(Identity(flatten=True))
        elif cls in ("Add", "Multiply"):
            push(Add() if cls == "Add" else Mul())
        elif cls == "Concatenate":
            axis = layer.axis
            if axis == 0 or len(node.output_tensors[0].shape) < 2:
                raise UnsupportedLayer(f"Keras layer {layer.name!r}: concatenate along a feature axis, not the batch axis")
            push(Concat(axis - 1 if axis > 0 else axis))
        elif cls == "Dot":
            axes = tuple(a % len(node.input_tensors[0].shape) for a in (layer.axes if isinstance(layer.axes, (list, tuple))
                                                                          else (layer.axes, layer.axes)))
            if layer.normalize or len(node.input_tensors[0].shape) != 3 or axes not in ((2, 1), (2, 2)):
                raise UnsupportedLayer(f"Keras layer {layer.name!r}: only Dot of two (batch, steps, features) tensors "
                                       "with axes (2, 1) or (2, 2) and no normalization is supported")
            if axes == (2, 2):                       # a @ b^T: transpose b first
                sources = cur
                cur = (sources[1],)
                push(Transpose((1, 0)))
                cur = (sources[0], len(layers))
            push(MatMul())
        elif cls == "MultiHeadAttention":
            if not functional:
                raise UnsupportedLayer(f"Keras layer {layer.name!r} (MultiHeadAttention) needs a functional model")
            tensor[id(node.output_tensors[0])] = _multi_head_attention(layer, node, put, tensor)
            cur = ()
            continue
        elif cls == "Reshape":
            push(Reshape(layer.target_shape))
        elif cls == "Permute":
            push(Transpose([d - 1 for d in layer.dims]))
        elif cls == "Cropping1D":
            steps = int(node.input_tensors[0].shape[1]) if functional else int(layer.input.shape[1])
            lo, hi = layer.cropping
            push(Slice(0, lo, steps - hi))
        elif cls == "Rescaling":
            scale, offset = np.asarray(layer.scale, dtype=np.float64), np.asarray(layer.offset, dtype=np.float64)
            if np.any(scale != 1):
                push(Mul(scale))
            if np.any(offset != 0):
                push(Add(offset))
            if np.all(scale == 1) and np.all(offset == 0):
                push(Identity())
        elif cls == "Embedding":
            push(Gather(np.asarray(layer.embeddings.numpy(), dtype=np.float64)))
        elif cls in _PLANNED:
            raise UnsupportedLayer(f"Keras layer {layer.name!r} ({cls}) is not supported")
        else:
            raise UnsupportedLayer(f"Keras layer {layer.name!r} ({cls}) is not supported "
                                   "(supported: Dense, Conv1D/2D, pooling, ReLU, Activation, Dropout, Flatten, Add, "
                                   "Multiply, Concatenate, Dot, Reshape, Permute, Cropping1D, Rescaling, Embedding)")
        if functional:
            tensor[id(node.output_tensors[0])] = len(layers)
    if functional and tensor.get(id(model.outputs[0])) != len(layers):
        raise UnsupportedLayer("the model must return the result of its last layer")
    return ModelGraph(layers, track.n_in, source="Keras", in_shape=track.in_shape)
