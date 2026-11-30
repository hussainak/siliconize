# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""ONNX -> ModelGraph: a float or a quantize-dequantize (QDQ) graph of straight-chain layers.

Supported operators: ``Gemm``, ``MatMul`` (+ ``Add`` of a constant bias), ``Conv`` (1-D and 2-D, symmetric
padding, ``group = 1``, no dilation), ``MaxPool``, ``AveragePool`` (no padding, no ``ceil_mode``), ``Relu``,
``Flatten``, ``Reshape`` (to a vector, or a leading one to an image), ``Identity``, ``Dropout``, a leading
``Sub`` / ``Div`` by constants (input standardization, folded into the first layer) and a last
``ArgMax``. In a QDQ graph (``onnxruntime.quantization``, ``quantize_static`` with ``QuantFormat.QDQ``) a
``DequantizeLinear`` of a stored weight is folded into the float weight, and the ``QuantizeLinear`` /
``DequantizeLinear`` pairs on activations are dropped: siliconize.ml quantizes again with its own scheme
(docs/ML.md), so the result is *its* integer model of the graph's float function, not onnxruntime's.
Anything else (``Softmax``, ``QLinearConv``, ``Add`` of two activations, ...) raises :class:`UnsupportedLayer`.
"""

from __future__ import annotations

import numpy as np

from .graph import (Argmax, AvgPool, Conv1D, Conv2D, Dense, Identity, MaxPool, ModelGraph, ReLU,
                    UnsupportedLayer)


def _attrs(node):
    from onnx import helper

    return {a.name: helper.get_attribute_value(a) for a in node.attribute}


def _padding(node, a, kernel, strides):
    """Per-axis symmetric padding from ``pads`` or ``auto_pad``."""
    n = len(kernel)
    mode = a.get("auto_pad", b"NOTSET")
    mode = mode.decode() if isinstance(mode, bytes) else mode
    if mode in ("SAME_UPPER", "SAME_LOWER"):
        if all(k % 2 == 1 for k in kernel) and all(s == 1 for s in strides):
            return tuple((k - 1) // 2 for k in kernel)
        raise UnsupportedLayer(f"{node.op_type} {node.name!r}: auto_pad={mode} only with stride 1 and an odd kernel")
    pads = a.get("pads")
    if not pads:
        return (0,) * n
    if len(pads) != 2 * n or any(b != e for b, e in zip(pads[:n], pads[n:])):
        raise UnsupportedLayer(f"{node.op_type} {node.name!r}: only symmetric padding is supported (pads={list(pads)})")
    return tuple(int(p) for p in pads[:n])


def _dequantize(ins, a, consts):
    """Constant folding of ``DequantizeLinear(weight, scale[, zero_point])``."""
    q = np.asarray(consts[ins[0]], dtype=np.float64)
    scale = np.asarray(consts[ins[1]], dtype=np.float64)
    zero = np.asarray(consts[ins[2]], dtype=np.float64) if len(ins) > 2 else np.zeros(())
    if scale.ndim:                                  # per channel: broadcast along `axis` (default 1)
        shape = [1] * q.ndim
        shape[a.get("axis", 1) % q.ndim] = -1
        scale, zero = scale.reshape(shape), (zero.reshape(shape) if zero.ndim else zero)
    return (q - zero) * scale


def graph_from_onnx(model, input_shape=None) -> ModelGraph:
    """``model``: an ``onnx.ModelProto``, or the path of a ``.onnx`` file.

    ``input_shape``: per-example shape (channels, height, width), (channels, length) or (features,);
    default: the model input's shape without the batch dimension.
    """
    import onnx
    from onnx import numpy_helper

    if isinstance(model, (str, bytes)) or hasattr(model, "__fspath__"):
        model = onnx.load(model)
    g = model.graph
    consts = {i.name: numpy_helper.to_array(i) for i in g.initializer}
    consts = {k: v.astype(np.float64) if v.dtype.kind == "f" else v for k, v in consts.items()}
    inputs = [i for i in g.input if i.name not in consts]
    if len(inputs) != 1:
        raise UnsupportedLayer(f"the model must take exactly one tensor input (it takes {len(inputs)})")
    if input_shape is None:
        dims = [d.dim_value if d.HasField("dim_value") else None for d in inputs[0].type.tensor_type.shape.dim]
        if len(dims) < 2 or any(d is None or d <= 0 for d in dims[1:]):
            raise UnsupportedLayer(f"input {inputs[0].name!r} has shape {dims}: give input_shape=(channels, ...)")
        input_shape = dims[1:]
    input_shape = tuple(int(d) for d in input_shape)
    if len(input_shape) not in (1, 2, 3):
        raise UnsupportedLayer(f"unsupported input shape {input_shape}")
    n_in = int(np.prod(input_shape))
    in_shape = None if len(input_shape) == 1 else input_shape if len(input_shape) == 3 else \
        (input_shape[0], 1, input_shape[1])

    layers: list = []
    version = {inputs[0].name: 0}            # activation tensor -> number of layers applied when it was produced
    pending_dense = None                       # last Dense whose output is the current activation (bias may follow)
    pre = {"mean": None, "std": None}          # a leading (x - mean) / std

    for node in g.node:
        op, a = node.op_type, _attrs(node)
        ins = [i for i in node.input if i]
        acts = [i for i in ins if i in version]
        for i in acts:
            if version[i] != len(layers):
                raise UnsupportedLayer(f"{i} is used after a later layer was applied: only straight chains of "
                                       "layers (no branches or skip connections) are supported")
        out = node.output[0]
        if op == "Constant":
            consts[out] = numpy_helper.to_array(a["value"]).astype(np.float64)
            continue
        if not acts:                               # constant computation: only a stored weight's dequantization
            if op != "DequantizeLinear":
                raise UnsupportedLayer(f"ONNX operator {op} on constants is not supported")
            consts[out] = _dequantize(ins, a, consts)
            continue
        if op in ("Dropout", "Identity", "QuantizeLinear", "DequantizeLinear"):
            version[out] = len(layers)             # activations: fake quantization is dropped (see the docstring)
            continue
        x = acts[0]
        if op == "Gemm":
            w, c = consts.get(ins[1]), consts.get(ins[2]) if len(ins) > 2 else None
            if w is None or a.get("transA", 0):
                raise UnsupportedLayer(f"Gemm {node.name!r}: expected activation, weight constant (no transA)")
            w = w * a.get("alpha", 1.0)
            w = w if a.get("transB", 0) else w.T
            layers.append(Dense(w, None if c is None else np.broadcast_to(c, (w.shape[0],)) * a.get("beta", 1.0)))
            pending_dense = layers[-1]
        elif op == "MatMul":
            w = consts.get(ins[1]) if len(ins) > 1 else None
            if w is None or w.ndim != 2:
                raise UnsupportedLayer(f"MatMul {node.name!r}: expected activation @ constant matrix")
            layers.append(Dense(w.T, None))
            pending_dense = layers[-1]
        elif op == "Add":
            other = [i for i in ins if i != x]
            c = consts.get(other[0]) if len(acts) == 1 and other else None
            if c is None:
                raise UnsupportedLayer(f"Add {node.name!r}: only activation + constant bias is supported")
            if pending_dense is None or layers[-1] is not pending_dense:
                raise UnsupportedLayer("a bias Add must directly follow a MatMul/Gemm layer")
            pending_dense.bias = pending_dense.bias + np.broadcast_to(np.asarray(c).reshape(-1),
                                                                      pending_dense.bias.shape)
        elif op in ("Sub", "Div") and not layers and len(acts) == 1 and ins[0] == x and consts.get(ins[1]) is not None \
                and (pre["std"] is None or op == "Div"):
            # a leading (x - mean) / std: folded into the first layer at the end
            c = np.asarray(consts[ins[1]], dtype=np.float64).reshape(-1)
            if op == "Sub":
                pre["mean"] = c
            else:
                pre["std"] = c
        elif op == "Relu":
            layers.append(ReLU())
            pending_dense = None
        elif op == "Conv":
            w = consts.get(ins[1]) if len(ins) > 1 else None
            b = consts.get(ins[2]) if len(ins) > 2 else None
            if w is None or w.ndim not in (3, 4):
                raise UnsupportedLayer(f"Conv {node.name!r}: the weight must be a constant (out, in, k) or "
                                       "(out, in, kh, kw)")
            n = w.ndim - 2
            strides = tuple(a.get("strides", [1] * n))
            if any(d != 1 for d in a.get("dilations", [1] * n)) or a.get("group", 1) != 1:
                raise UnsupportedLayer(f"Conv {node.name!r}: dilation and groups are not supported")
            pads = _padding(node, a, w.shape[2:], strides)
            layers.append(Conv2D(w, b, strides, pads) if n == 2 else Conv1D(w, b, strides[0], pads[0]))
            pending_dense = None
        elif op in ("MaxPool", "AveragePool"):
            size = tuple(a["kernel_shape"])
            strides = tuple(a.get("strides", [1] * len(size)))
            if any(_padding(node, a, size, strides)) or a.get("ceil_mode", 0):
                raise UnsupportedLayer(f"{op} {node.name!r}: padding and ceil_mode are not supported")
            if any(d != 1 for d in a.get("dilations", [1] * len(size))):
                raise UnsupportedLayer(f"{op} {node.name!r}: dilation is not supported")
            two_d = (lambda t: t if len(t) == 2 else (1, t[0]))      # a 1-D pool is a 2-D one of height 1
            layers.append((MaxPool if op == "MaxPool" else AvgPool)(two_d(size), two_d(strides)))
            pending_dense = None
        elif op == "Flatten":
            if a.get("axis", 1) != 1:
                raise UnsupportedLayer(f"Flatten {node.name!r}: only axis=1 is supported")
            layers.append(Identity())
        elif op == "Reshape":
            shape = consts.get(ins[1]) if len(ins) > 1 else None
            if shape is None:
                raise UnsupportedLayer(f"Reshape {node.name!r}: the new shape must be a constant")
            shape = [int(v) for v in shape]
            if len(shape) == 2:
                layers.append(Identity())
            elif not layers and in_shape is None and len(shape) in (3, 4) and -1 not in shape[1:]:
                in_shape = tuple(shape[1:]) if len(shape) == 4 else (shape[1], 1, shape[2])
            else:
                raise UnsupportedLayer(f"Reshape {node.name!r}: only a reshape to (batch, features), or of the input "
                                       "to an image, is supported")
        elif op == "ArgMax":
            if a.get("axis", 1) not in (-1, 1):
                raise UnsupportedLayer(f"ArgMax {node.name!r}: only over the class axis")
            layers.append(Argmax())
            pending_dense = None
        else:
            raise UnsupportedLayer(f"ONNX operator {op} is not supported (supported: Gemm, MatMul+Add, Conv, MaxPool, "
                                   "AveragePool, Relu, Flatten, Reshape, Identity, Dropout, ArgMax; QDQ pairs are folded)")
        version[out] = len(layers)

    outs = [o.name for o in g.output]
    if len(outs) != 1 or outs[0] not in version or version[outs[0]] != len(layers):
        raise UnsupportedLayer("the model must return exactly one tensor computed from its input")
    graph = ModelGraph(layers, n_in, source="ONNX", in_shape=in_shape)
    if pre["mean"] is not None or pre["std"] is not None:
        graph = graph.fold_input_normalization(0.0 if pre["mean"] is None else pre["mean"],
                                               1.0 if pre["std"] is None else pre["std"])
    return graph
