# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""TensorFlow Lite -> ModelGraph, by reading the ``.tflite`` flatbuffer of a straight chain of layers.

Supported operators: ``FULLY_CONNECTED``, ``CONV_2D`` (``VALID``, or ``SAME`` with stride 1 and an odd kernel; no
dilation), ``MAX_POOL_2D`` / ``AVERAGE_POOL_2D`` (``VALID``), ``RELU``, ``RESHAPE`` (to ``(batch, features)``, or a
leading one to an image), a last ``ARG_MAX``, and the fused activations ``NONE`` / ``RELU`` of the layers. A
``QUANTIZE`` / ``DEQUANTIZE`` on an activation is dropped; on a stored weight it is folded. The shape arithmetic
the converter emits around a ``Flatten`` (``SHAPE``, ``STRIDED_SLICE``, ``PACK``) is skipped. Anything else
(``SOFTMAX``, ``TANH``, ``DEPTHWISE_CONV_2D``, ``ADD`` ...) raises :class:`UnsupportedLayer` naming the operator.

An int8 / uint8 / int16 model keeps its weights as integers with a scale and zero point (per tensor or per
channel). They are dequantized to float, and the activation scales are ignored: siliconize.ml quantizes the float
function again with its own scheme (docs/ML.md), so the result is *its* integer model, not TFLite's kernels.
This is the policy of the ONNX QDQ import.

The flatbuffer is read with the schema that ships inside TensorFlow (``tensorflow.lite.python.schema_py_generated``),
because the interpreter's op list lacks the layer options (strides, padding, fused activation).

TFLite is channels-last like Keras, so the Keras bookkeeping (:class:`ChannelsLast`) is shared: kernels are
transposed, an image input has one channel, and the layer after a flatten gets its columns reordered.
"""

from __future__ import annotations

import os

import numpy as np

from .graph import Argmax, AvgPool, Conv2D, Dense, Identity, MaxPool, ModelGraph, ReLU, UnsupportedLayer
from .keras_frontend import ChannelsLast, symmetric_padding

_SHAPE_OPS = {"SHAPE", "STRIDED_SLICE", "PACK"}            # converter-generated shape arithmetic around a Flatten
_FUSED = {0: "NONE", 1: "RELU", 2: "RELU_N1_TO_1", 3: "RELU6", 4: "TANH", 5: "SIGN_BIT"}
_PADDING = {0: "same", 1: "valid"}
_NUMPY = {"FLOAT32": np.float32, "FLOAT16": np.float16, "FLOAT64": np.float64, "INT32": np.int32, "INT64": np.int64,
          "INT16": np.int16, "INT8": np.int8, "UINT8": np.uint8}


def _enum_names(cls):
    """{value: NAME} of a flatbuffer enum class."""
    return {v: k for k, v in vars(cls).items() if k.isupper() and isinstance(v, int)}


class _Model:
    """The only subgraph of a ``.tflite`` file: tensors, constants and operators by name."""

    def __init__(self, buf: bytes):
        from tensorflow.lite.python import schema_py_generated as schema

        self.model = schema.ModelT.InitFromPackedBuf(bytearray(buf), 0)
        if len(self.model.subgraphs) != 1:
            raise UnsupportedLayer(f"the model must have one subgraph (it has {len(self.model.subgraphs)})")
        self.graph = self.model.subgraphs[0]
        self.op_names = _enum_names(schema.BuiltinOperator)
        self.dtypes = {c: _NUMPY.get(n) for c, n in _enum_names(schema.TensorType).items()}

    def op_name(self, op):
        code = self.model.operatorCodes[op.opcodeIndex]
        return self.op_names.get(max(code.builtinCode, code.deprecatedBuiltinCode), f"CUSTOM({code.customCode})")

    def constant(self, i):
        """Float64 values of a stored tensor (dequantized if integer with a scale); None if not stored."""
        if i < 0:
            return None
        t = self.graph.tensors[i]
        data = self.model.buffers[t.buffer].data
        if data is None or len(data) == 0:
            return None
        dtype = self.dtypes.get(t.type)
        if dtype is None:
            raise UnsupportedLayer(f"tensor {t.name.decode()!r}: unsupported element type {t.type}")
        value = np.frombuffer(bytes(bytearray(data)), dtype=dtype).reshape(t.shape).astype(np.float64)
        q = t.quantization
        if q is None or q.scale is None or len(q.scale) == 0:
            return value
        scale = np.asarray(q.scale, dtype=np.float64)
        zero = np.zeros_like(scale) if q.zeroPoint is None or len(q.zeroPoint) == 0 \
            else np.asarray(q.zeroPoint, dtype=np.float64)
        if scale.size > 1:                                  # per channel, along quantizedDimension
            shape = [1] * value.ndim
            shape[q.quantizedDimension] = -1
            scale, zero = scale.reshape(shape), zero.reshape(shape)
        return (value - zero) * scale


def _activation(op_name, fused):
    name = _FUSED.get(fused, str(fused))
    if name == "NONE":
        return []
    if name == "RELU":
        return [ReLU()]
    raise UnsupportedLayer(f"TFLite {op_name}: fused activation {name} is not supported (use RELU or none)")


def graph_from_tflite(model, input_shape=None) -> ModelGraph:
    """``model``: the bytes of a ``.tflite`` file, or its path.

    ``input_shape``: the per-example shape in the model's own (channels-last) layout, (height, width, 1),
    (length, 1) or (features,); default: the model input's shape without the batch dimension.
    """
    if isinstance(model, (str, os.PathLike)):
        with open(model, "rb") as f:
            model = f.read()
    m = _Model(model)
    g = m.graph
    if len(g.inputs) != 1 or len(g.outputs) != 1:
        raise UnsupportedLayer(f"the model must have one input and one output tensor "
                               f"(it has {len(g.inputs)} and {len(g.outputs)})")
    x_in = int(g.inputs[0])
    dims = [int(d) for d in (g.tensors[x_in].shape[1:] if input_shape is None else input_shape)]
    if not dims or any(d <= 0 for d in dims) or len(dims) > 3:
        raise UnsupportedLayer(f"input shape {dims} is not supported: give input_shape=(height, width, 1) or (features,)")
    track = ChannelsLast(dims)
    layers: list = []
    version = {x_in: 0}                       # activation tensor -> number of layers applied when it was produced
    folded: dict = {}                         # DEQUANTIZE of a stored weight

    def const(i):
        return folded[i] if i in folded else m.constant(i)

    for op in g.operators:
        name = m.op_name(op)
        ins, outs = [int(i) for i in op.inputs], [int(o) for o in op.outputs]
        if name in _SHAPE_OPS:
            continue
        acts = [i for i in ins if i in version]
        if not acts:                          # constants only: a stored weight's dequantization
            if name != "DEQUANTIZE" or const(ins[0]) is None:
                raise UnsupportedLayer(f"TFLite operator {name} on constants is not supported")
            folded[outs[0]] = const(ins[0])
            continue
        if any(version[i] != len(layers) for i in acts):
            raise UnsupportedLayer("a tensor is used after a later layer was applied: only straight chains of "
                                   "layers (no branches or skip connections) are supported")
        out, opts = outs[0], op.builtinOptions
        if name in ("QUANTIZE", "DEQUANTIZE"):
            pass                              # activations: fake quantization is dropped (see the docstring)
        elif name == "FULLY_CONNECTED":
            w = const(ins[1]) if len(ins) > 1 else None
            if w is None or w.ndim != 2:
                raise UnsupportedLayer("FULLY_CONNECTED: the weight must be a constant (out, in) matrix")
            if opts.weightsFormat != 0 or opts.keepNumDims:
                raise UnsupportedLayer("FULLY_CONNECTED: only the default weights format, without keep_num_dims, "
                                       "is supported")
            track.flatten()                   # a feature map is flattened implicitly
            layers.append(Dense(track.dense(w), const(ins[2]) if len(ins) > 2 else None))
            layers += _activation(name, opts.fusedActivationFunction)
        elif name == "CONV_2D":
            w = const(ins[1]) if len(ins) > 1 else None          # (out, kh, kw, in)
            if w is None or w.ndim != 4:
                raise UnsupportedLayer("CONV_2D: the weight must be a constant (out, kh, kw, in) kernel")
            track.require_image("TFLite CONV_2D")
            if opts.dilationHFactor != 1 or opts.dilationWFactor != 1:
                raise UnsupportedLayer("CONV_2D: dilation is not supported")
            strides = (int(opts.strideH), int(opts.strideW))
            pad = symmetric_padding("TFLite CONV_2D", _PADDING[opts.padding], w.shape[1:3], strides)
            layers.append(Conv2D(w.transpose(0, 3, 1, 2), const(ins[2]) if len(ins) > 2 else None, strides, pad))
            track.feature(layers[-1])
            layers += _activation(name, opts.fusedActivationFunction)
        elif name in ("MAX_POOL_2D", "AVERAGE_POOL_2D"):
            track.require_image(f"TFLite {name}")
            if _PADDING[opts.padding] != "valid":
                raise UnsupportedLayer(f"TFLite {name}: only VALID pooling is supported")
            size, strides = (int(opts.filterHeight), int(opts.filterWidth)), (int(opts.strideH), int(opts.strideW))
            layers.append((MaxPool if name == "MAX_POOL_2D" else AvgPool)(size, strides))
            track.feature(layers[-1])
            layers += _activation(name, opts.fusedActivationFunction)
        elif name == "RELU":
            layers.append(ReLU())
        elif name == "RESHAPE":
            shape = [int(d) for d in g.tensors[out].shape]
            if len(shape) == 2:
                track.flatten()
                layers.append(Identity())
            elif not layers and track.image is None and len(shape) in (3, 4) and shape[-1] == 1 \
                    and int(np.prod(shape[1:])) == track.n_in:
                track = ChannelsLast(shape[1:])      # a leading reshape of the flat input to an image
            else:
                raise UnsupportedLayer(f"RESHAPE to {shape}: only a reshape to (batch, features), or of the input "
                                       "to an image with one channel, is supported")
        elif name == "ARG_MAX":
            axis = const(ins[1]) if len(ins) > 1 else None
            if axis is None or int(axis) not in (-1, 1):
                raise UnsupportedLayer("ARG_MAX: only over the class axis")
            layers.append(Argmax())
        else:
            raise UnsupportedLayer(f"TFLite operator {name} is not supported (supported: FULLY_CONNECTED, CONV_2D, "
                                   "MAX_POOL_2D, AVERAGE_POOL_2D, RELU, RESHAPE, ARG_MAX; QUANTIZE/DEQUANTIZE "
                                   "pairs are folded)")
        version[out] = len(layers)
    if int(g.outputs[0]) not in version or version[int(g.outputs[0])] != len(layers):
        raise UnsupportedLayer("the model must return exactly one tensor computed from its input")
    return ModelGraph(layers, track.n_in, source="TFLite", in_shape=track.in_shape)
