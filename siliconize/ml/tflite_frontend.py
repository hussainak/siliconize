# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""TensorFlow Lite -> ModelGraph, by reading the ``.tflite`` flatbuffer of layers (a tensor may be used several times).

Supported operators: ``FULLY_CONNECTED`` (on a rank 3 tensor with ``keep_num_dims``: applied to every row),
``CONV_2D`` and ``DEPTHWISE_CONV_2D`` (``VALID``, or ``SAME`` with stride 1 and an odd window; dilation factors), ``MAX_POOL_2D`` /
``AVERAGE_POOL_2D`` (``VALID``), ``RELU``, the lookup-table nonlinearities ``LOGISTIC``, ``TANH``, ``GELU``, ``HARD_SWISH``, ``LEAKY_RELU``, ``ELU``,
``EXP``, ``RELU6`` and ``RELU_N1_TO_1`` (:class:`Activation`), a last ``SOFTMAX`` (beta 1), ``ADD`` / ``MUL`` (of two activations, or of an activation and a constant),
``BATCH_MATMUL`` (of two activations, or by a constant), ``TRANSPOSE``, ``CONCATENATION``, ``SPLIT`` / ``SPLIT_V`` /
``STRIDED_SLICE`` / ``SLICE`` (the batch axis stays whole), ``SELECT_V2`` of a constant condition (a Keras attention mask; ``FILL`` / ``LOGICAL_AND`` of constants are folded), ``GATHER`` (a constant embedding table indexed by the
integer model input), ``RESHAPE`` (to ``(batch, features)``, a leading one to an image, any other keeping a batch
axis of 1 first), a last ``ARG_MAX``, and the fused activations ``NONE`` / ``RELU`` of the layers. A
``QUANTIZE`` / ``DEQUANTIZE`` on an activation is dropped; on a stored weight it is folded. The shape arithmetic
the converter emits around a ``Flatten`` (``SHAPE``, ``STRIDED_SLICE``, ``PACK``) is skipped. Keras ``LayerNormalization`` is
not one TFLite operator: its chain of ``MEAN``, ``SQUARED_DIFFERENCE`` (or ``SUB`` and ``MUL``), ``ADD`` epsilon, ``RSQRT``, ``MUL``
gamma and ``ADD`` beta over the last axis is read as one :class:`LayerNorm` (:func:`_layer_norms`); those operators in any other
combination stay unsupported. Anything else
(``SAME`` pooling ...) raises :class:`UnsupportedLayer` naming the operator.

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
from collections import Counter, defaultdict

import numpy as np

from .graph import (Activation, Add, Argmax, AvgPool, Concat, Conv2D, Dense, Gather, Identity, LayerNorm, MatMul, MaxPool, ModelGraph,
                    Mul, ReLU, Reshape, Slice, Softmax, Transpose, UnsupportedLayer, fold_bias_after_reshape, mask_from_additive)
from .keras_frontend import ChannelsLast, symmetric_padding

_SHAPE_OPS = {"SHAPE", "STRIDED_SLICE", "PACK"}            # converter-generated shape arithmetic (on no activation)
_FUSED = {0: "NONE", 1: "RELU", 2: "RELU_N1_TO_1", 3: "RELU6", 4: "TANH", 5: "SIGN_BIT"}
_PADDING = {0: "same", 1: "valid"}
_NUMPY = {"FLOAT32": np.float32, "FLOAT16": np.float16, "FLOAT64": np.float64, "INT32": np.int32, "INT64": np.int64,
          "BOOL": np.bool_, "INT16": np.int16, "INT8": np.int8, "UINT8": np.uint8}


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


_TABLES = {                          # operator or fused activation -> Activation (from the operator's options)
    "LOGISTIC": lambda o: Activation("sigmoid"), "TANH": lambda o: Activation("tanh"),
    "GELU": lambda o: Activation("gelu_tanh" if o.approximate else "gelu"),
    "HARD_SWISH": lambda o: Activation("hardswish", 1 / 6, 0.5),
    "LEAKY_RELU": lambda o: Activation("leaky_relu", o.alpha), "ELU": lambda o: Activation("elu", 1.0),
    "EXP": lambda o: Activation("exp"), "RELU6": lambda o: Activation("clip", 0.0, 6.0),
    "RELU_N1_TO_1": lambda o: Activation("clip", -1.0, 1.0),
}


def _activation(op_name, fused):
    name = _FUSED.get(fused, str(fused))
    if name == "NONE":
        return []
    if name == "RELU":
        return [ReLU()]
    if name in _TABLES:
        return [_TABLES[name](None)]
    raise UnsupportedLayer(f"TFLite {op_name}: fused activation {name} is not supported")


def _layer_norms(ops, const, shape):
    """Find the LayerNorm chains of the operator list ``ops`` (name, inputs, outputs, options).

    Returns ``({index of a chain's last operator: (x, gamma, beta, eps)}, {indices of all chain operators})``. A chain is the
    converter's ``LayerNormalization`` over the last axis: ``m = MEAN(x)``, ``v = MEAN(SQUARED_DIFFERENCE(x, m))`` (or ``d = SUB(x, m)``
    and ``MUL(d, d)``), ``r = RSQRT(v + eps)``, a scale ``s = r`` or ``r * gamma``, then ``x * s + (NEG(m) * s [+ beta])`` (the Keras
    form) or ``d * s [+ beta]``. Every operand is matched exactly and no result inside the chain may be read outside it, so any other
    combination of these operators is left alone (and refused later as an unsupported operator)."""
    prod = {o: k for k, op in enumerate(ops) for o in op[2]}
    users = defaultdict(list)
    for k, op in enumerate(ops):
        for i in set(op[1]):
            users[i].append(k)

    def made(t, name):                    # the operator ``name`` that produces t, with two or one input
        k = prod.get(t)
        return k if k is not None and ops[k][0] == name else None

    def other(k, t):                      # the second operand of the binary operator k, given the first t
        a, b = ops[k][1]
        return b if a == t else a if b == t else None

    def scalar_or_vector(t, n):           # a constant operand of n values (or one), flattened
        c = const(t)
        return None if c is None or c.size not in (1, n) else np.ravel(c)

    def mean(t):                          # t = MEAN(x) over the last axis, kept: (operator, x)
        k = made(t, "MEAN")
        if k is None:
            return None
        x, axes = ops[k][1]
        a, rank = const(axes), len(shape(x))
        return (k, x) if a is not None and a.size == 1 and int(a.ravel()[0]) % rank == rank - 1 and ops[k][3].keepDims else None

    def user(t, name, operand=None):      # the one operator ``name`` reading t (and ``operand``): (operator, its result)
        found = [k for k in users[t] if ops[k][0] == name and len(ops[k][1]) == 2 and (operand is None or operand in ops[k][1])]
        return (found[0], ops[found[0]][2][0]) if len(found) == 1 else None

    chains, owned = {}, set()
    for r_k, (name, ins, outs, _) in enumerate(ops):
        if name != "RSQRT" or (add_k := made(ins[0], "ADD")) is None:
            continue
        a, b = ops[add_k][1]
        eps = next((const(i) for i in (a, b) if const(i) is not None and const(i).size == 1), None)
        var = mean(b if const(a) is not None else a)
        if eps is None or var is None:
            continue
        used, (var_k, sq) = {r_k, add_k, var[0]}, var
        sq_k, mul_k = made(sq, "SQUARED_DIFFERENCE"), made(sq, "MUL")
        d = None
        if sq_k is not None:
            x, m = ops[sq_k][1]
            used.add(sq_k)
        elif mul_k is not None and len(set(ops[mul_k][1])) == 1 and (sub_k := made(ops[mul_k][1][0], "SUB")) is not None:
            d = ops[mul_k][1][0]
            x, m = ops[sub_k][1]
            used |= {mul_k, sub_k}
        else:
            continue
        mu = mean(m)
        if mu is None or mu[1] != x:
            continue
        used.add(mu[0])
        n = shape(x)[-1]
        s, gamma = outs[0], np.ones(n)
        scale = [k for k in users[s] if ops[k][0] == "MUL" and scalar_or_vector(other(k, s), n) is not None]
        if len(scale) == 1 and len(users[s]) == 1:                        # r * gamma
            gamma, s = np.broadcast_to(scalar_or_vector(other(scale[0], s), n), n), ops[scale[0]][2][0]
            used.add(scale[0])
        beta = None
        if d is None:                     # x * s + (NEG(m) * s [+ beta])
            neg_k = next((k for k in users[m] if ops[k][0] == "NEG"), None)
            xs = user(s, "MUL", x)
            ms = None if neg_k is None else user(s, "MUL", ops[neg_k][2][0])
            if xs is None or ms is None:
                continue
            used |= {neg_k, xs[0], ms[0]}
            B = user(ms[1], "ADD")
            if B is not None and B[1] != xs[1] and (beta := scalar_or_vector(other(B[0], ms[1]), n)) is not None:
                used.add(B[0])            # (NEG(m) * s + beta) + x * s
                B = user(B[1], "ADD", xs[1])
            elif B is not None and xs[1] not in ops[B[0]][1]:
                B = None
            last = None if B is None else B[0]
        else:                             # d * s [+ beta]
            ds = user(s, "MUL", d)
            if ds is None:
                continue
            used.add(ds[0])
            B = user(ds[1], "ADD")
            if B is not None and (beta := scalar_or_vector(other(B[0], ds[1]), n)) is not None:
                last = B[0]
            else:
                last = ds[0]
        if last is None:
            continue
        used.add(last)
        inside = {o for k in used for o in ops[k][2]} - {ops[last][2][0]}
        if used & owned or any(u not in used for o in inside for u in users[o]):
            continue                      # a result of the chain is read outside it
        chains[last] = (x, gamma, beta, float(eps.ravel()[0]))
        owned |= used
    return chains, owned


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
    reads = Counter(int(i) for op in g.operators for i in op.inputs)         # how often an operator reads each tensor
    layers: list = []
    version = {x_in: 0}                       # activation tensor -> its tensor number in the graph (0 = the input)
    folded: dict = {}                         # DEQUANTIZE of a stored weight

    def const(i):
        return folded[i] if i in folded else m.constant(i)

    ops = [(m.op_name(op), [int(i) for i in op.inputs], [int(o) for o in op.outputs], op.builtinOptions) for op in g.operators]
    norms, in_norm = _layer_norms(ops, const, lambda t: [int(d) for d in g.tensors[t].shape])

    def push(layer, *tensors):
        """Append a layer reading the activations ``tensors``."""
        srcs = tuple(version[t] for t in tensors)
        layer.src = None if srcs == (len(layers),) else srcs
        layers.append(layer)

    def batch_axis(name, axis, tensor):
        """An axis of a TFLite tensor (batch first) as an axis of the graph tensor (which has no batch axis)."""
        rank = len(g.tensors[tensor].shape)
        axis %= rank
        if axis == 0:
            raise UnsupportedLayer(f"TFLite {name}: the batch axis (the first) cannot be changed")
        return axis - 1

    for k, (name, ins, outs, opts) in enumerate(ops):
        if k in norms:                        # the last operator of a LayerNormalization chain
            x, gamma, beta, eps = norms[k]
            push(LayerNorm(gamma, beta, eps), x)
            version[outs[0]] = len(layers)
            continue
        if k in in_norm:
            continue
        acts = [i for i in ins if i in version]
        if name == "SHAPE" or name in _SHAPE_OPS and not acts:
            continue

        if not acts:                          # constants only: a stored weight's dequantization, or a mask's boolean arithmetic
            if name == "FILL" and const(ins[1]) is not None:
                folded[outs[0]] = np.full([int(d) for d in g.tensors[outs[0]].shape], const(ins[1]))
            elif name == "LOGICAL_AND" and all(const(i) is not None for i in ins):
                folded[outs[0]] = np.logical_and(*(const(i) != 0 for i in ins))
            elif name == "DEQUANTIZE" and const(ins[0]) is not None:
                folded[outs[0]] = const(ins[0])
            else:
                raise UnsupportedLayer(f"TFLite operator {name} on constants is not supported")
            continue
        out = outs[0]
        if name in ("QUANTIZE", "DEQUANTIZE"):
            version[out] = version[acts[0]]   # activations: fake quantization is dropped (see the docstring)
            continue
        if name == "FULLY_CONNECTED":
            w = const(ins[1]) if len(ins) > 1 else None
            if w is None or w.ndim != 2:
                raise UnsupportedLayer("FULLY_CONNECTED: the weight must be a constant (out, in) matrix")
            rows = track.image is None and len(g.tensors[ins[0]].shape) > 2
            if opts.weightsFormat != 0 or (opts.keepNumDims != rows):
                raise UnsupportedLayer("FULLY_CONNECTED: only the default weights format is supported, with "
                                       "keep_num_dims on a tensor of rank above 2 (and without it below)")
            track.flatten()                   # a feature map is flattened implicitly
            push(Dense(track.dense(w), const(ins[2]) if len(ins) > 2 else None), ins[0])
            layers += _activation(name, opts.fusedActivationFunction)
        elif name in ("ADD", "MUL"):
            c = [const(i) for i in ins if i not in version]
            if len(acts) == 2:
                push(Add() if name == "ADD" else Mul(), *acts)
            elif len(acts) == 1 and len(c) == 1 and c[0] is not None:
                c = np.asarray(c[0], dtype=np.float64)
                if name == "ADD" and not opts.fusedActivationFunction and reads[acts[0]] == 1 \
                        and version[acts[0]] == len(layers) \
                        and fold_bias_after_reshape(layers, c, [int(d) for d in g.tensors[acts[0]].shape]):
                    version[out] = len(layers)             # the bias of the Dense before the Reshape (Keras EinsumDense)
                    continue
                c = c[0] if c.ndim > 1 and c.shape[0] == 1 else c                      # drop the batch axis
                push(Add(c) if name == "ADD" else Mul(c), acts[0])
            else:
                raise UnsupportedLayer(f"TFLite {name}: supported are activation {name} activation and activation "
                                       f"{name} constant")
            layers += _activation(name, opts.fusedActivationFunction)
        elif name == "SELECT_V2":             # the attention mask of Keras: where(keep, scores, -large) -> an additive mask
            keep, a, b = (const(i) if i not in version else None for i in ins)
            if len(acts) != 1 or keep is None or (ins[1] in version) == (ins[2] in version):
                raise UnsupportedLayer("SELECT_V2: only a constant condition choosing between an activation and a constant")
            fill = a if b is None else b
            excluded = (keep == 0) if ins[1] in version else (keep != 0)
            if fill is None or np.asarray(fill).size != 1 or mask_from_additive(np.where(excluded, np.ravel(fill)[0], 0.0)) is None:
                raise UnsupportedLayer("SELECT_V2: the replaced scores must be a large negative number (an attention mask)")
            mask = np.where(excluded, np.ravel(fill)[0], 0.0)
            push(Add(mask[0] if mask.shape[0] == 1 else mask), acts[0])
        elif name == "BATCH_MATMUL":
            sources = [i for i in ins if i in version]
            if len(sources) == 2:
                if opts.adjX:
                    raise UnsupportedLayer("BATCH_MATMUL: only a transposed right operand (adj_y) is supported")
                if opts.adjY:                 # (.., N, K): transpose its last two axes first
                    perm = list(range(len(g.tensors[sources[1]].shape) - 1))
                    perm[-2:] = perm[-1], perm[-2]
                    push(Transpose(perm), sources[1])
                    layers.append(MatMul())
                    layers[-1].src = (version[sources[0]], len(layers) - 1)
                else:
                    push(MatMul(), *sources)
            else:
                w = const(ins[1]) if len(ins) > 1 else None
                if w is None or opts.adjX or w.ndim not in (2, 3) or (w.ndim == 3 and w.shape[0] != 1):
                    raise UnsupportedLayer("BATCH_MATMUL: expected activation @ activation, or activation @ a constant "
                                           "matrix")
                w = w[0] if w.ndim == 3 else w
                push(Dense(w if opts.adjY else w.T, None), ins[0])
        elif name == "TRANSPOSE":
            perm = const(ins[1]) if len(ins) > 1 else None
            if perm is None or int(perm[0]) != 0:
                raise UnsupportedLayer("TRANSPOSE: the batch axis (the first) cannot be moved")
            push(Transpose([int(q) - 1 for q in perm[1:]]), ins[0])
        elif name == "CONCATENATION":
            if len(acts) != len(ins):
                raise UnsupportedLayer("CONCATENATION: every input must be an activation")
            push(Concat(batch_axis(name, int(opts.axis), out)), *acts)
            layers += _activation(name, opts.fusedActivationFunction)
        elif name in ("SPLIT", "SPLIT_V", "SLICE", "STRIDED_SLICE"):
            x = acts[0]
            shape = [int(d) for d in g.tensors[x].shape]
            cuts = []                          # (axis, start, stop) per output
            if name in ("SPLIT", "SPLIT_V"):
                axis = const(ins[0] if name == "SPLIT" else ins[2])
                sizes = [int(g.tensors[o].shape[int(axis) % len(shape)]) for o in outs]
                start = 0
                for o, size in zip(outs, sizes):
                    cuts.append((o, int(axis), start, start + size))
                    start += size
            else:
                begin, end = const(ins[1]), const(ins[2])
                if name == "SLICE":
                    end = np.where(end < 0, shape, begin + end)
                    strides, bmask, emask = np.ones(len(shape)), 0, 0
                else:
                    strides = const(ins[3])
                    bmask, emask = int(opts.beginMask), int(opts.endMask)
                    if opts.ellipsisMask or opts.newAxisMask or opts.shrinkAxisMask or np.any(strides != 1):
                        raise UnsupportedLayer("STRIDED_SLICE: only plain x[a:b] slices (step 1) are supported")
                for a_, (b_, e_, n_) in enumerate(zip(begin, end, shape)):
                    b_, e_ = (0 if bmask >> a_ & 1 else int(b_)), (n_ if emask >> a_ & 1 else int(e_))
                    b_, e_ = (b_ + n_ if b_ < 0 else b_), (min(e_ + n_ if e_ < 0 else e_, n_))
                    if (b_, e_) != (0, n_):
                        cuts.append((outs[0], a_, b_, e_))
            tensor, count = x, 0
            for o, axis, lo, hi in cuts:
                push(Slice(batch_axis(name, axis, x), lo, hi), tensor)
                if name in ("SPLIT", "SPLIT_V"):
                    version[o] = len(layers)
                else:                          # several cut axes: one Slice after the other
                    version[outs[0]] = len(layers)
                    tensor = outs[0]
            if not cuts:                       # the whole tensor
                version[out] = version[x]
            continue
        elif name == "GATHER":
            table = const(ins[0])
            if table is None or table.ndim != 2 or len(acts) != 1 or opts.axis != 0 or opts.batchDims != 0:
                raise UnsupportedLayer("GATHER: only a constant 2-D table indexed by the integer model input (a token "
                                       "embedding) is supported")
            push(Gather(table), acts[0])
        elif name in ("CONV_2D", "DEPTHWISE_CONV_2D"):
            w = const(ins[1]) if len(ins) > 1 else None          # (out, kh, kw, in / groups); depthwise: (1, kh, kw, out)
            if w is None or w.ndim != 4:
                raise UnsupportedLayer(f"{name}: the weight must be a constant 4-D kernel")
            track.require_image(f"TFLite {name}")
            strides, dilation = (int(opts.strideH), int(opts.strideW)), (int(opts.dilationHFactor), int(opts.dilationWFactor))
            extent = tuple((k - 1) * d + 1 for k, d in zip(w.shape[1:3], dilation))
            pad = symmetric_padding(f"TFLite {name}", _PADDING[opts.padding], extent, strides)
            depthwise = name == "DEPTHWISE_CONV_2D"
            weight = w.transpose(3, 0, 1, 2) if depthwise else w.transpose(0, 3, 1, 2)       # (out, in / groups, kh, kw)
            groups = track.image[0] // weight.shape[1]
            push(Conv2D(weight, const(ins[2]) if len(ins) > 2 else None, strides, pad, groups=groups, dilation=dilation), ins[0])
            track.feature(layers[-1])
            layers += _activation(name, opts.fusedActivationFunction)
        elif name in ("MAX_POOL_2D", "AVERAGE_POOL_2D"):
            track.require_image(f"TFLite {name}")
            if _PADDING[opts.padding] != "valid":
                raise UnsupportedLayer(f"TFLite {name}: only VALID pooling is supported")
            size, strides = (int(opts.filterHeight), int(opts.filterWidth)), (int(opts.strideH), int(opts.strideW))
            push((MaxPool if name == "MAX_POOL_2D" else AvgPool)(size, strides), ins[0])
            track.feature(layers[-1])
            layers += _activation(name, opts.fusedActivationFunction)
        elif name == "RELU":
            push(ReLU(), ins[0])
        elif name in _TABLES:
            push(_TABLES[name](opts), ins[0])
        elif name == "SOFTMAX":
            if opts.beta != 1.0:
                raise UnsupportedLayer(f"SOFTMAX: only beta = 1 is supported (beta = {opts.beta})")
            push(Softmax(), ins[0])
        elif name == "RESHAPE":
            shape = [int(d) for d in g.tensors[out].shape]
            if len(shape) == 2:
                track.flatten()
                push(Identity(flatten=True), ins[0])
            elif not layers and track.image is None and len(shape) in (3, 4) and shape[-1] == 1 \
                    and int(np.prod(shape[1:])) == track.n_in:
                track = ChannelsLast(shape[1:])      # a leading reshape of the flat input to an image
                push(Identity(), ins[0])
            elif len(shape) > 2 and shape[0] == 1:
                push(Reshape(shape[1:]), ins[0])
            else:
                raise UnsupportedLayer(f"RESHAPE to {shape}: only a reshape to (batch, features), of the input to an "
                                       "image with one channel, or to a shape with a batch axis of 1 first, is supported")
        elif name == "ARG_MAX":
            axis = const(ins[1]) if len(ins) > 1 else None
            if axis is None or int(axis) not in (-1, 1):
                raise UnsupportedLayer("ARG_MAX: only over the class axis")
            push(Argmax(), ins[0])
        else:
            raise UnsupportedLayer(f"TFLite operator {name} is not supported (supported: FULLY_CONNECTED, CONV_2D, "
                                   "MAX_POOL_2D, AVERAGE_POOL_2D, RELU, LOGISTIC, TANH, GELU, HARD_SWISH, LEAKY_RELU, ELU, EXP, RELU6, "
                                   "RELU_N1_TO_1, SOFTMAX, ADD, MUL, BATCH_MATMUL, TRANSPOSE, "
                                   "CONCATENATION, SPLIT, SLICE, STRIDED_SLICE, GATHER, RESHAPE, ARG_MAX; "
                                   "QUANTIZE/DEQUANTIZE pairs are folded)")
        version[out] = len(layers)
    if int(g.outputs[0]) not in version or version[int(g.outputs[0])] != len(layers):
        raise UnsupportedLayer("the model must return exactly one tensor computed from its input")
    return ModelGraph(layers, track.n_in, source="TFLite", in_shape=track.in_shape)
