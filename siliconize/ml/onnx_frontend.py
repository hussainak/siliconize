# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""ONNX -> ModelGraph: a float or a quantize-dequantize (QDQ) graph of layers (a tensor may be used by several nodes).

Supported operators: ``Gemm``, ``MatMul`` (by a constant matrix, or of two activations; + ``Add`` of a constant bias),
``Add`` / ``Sub`` / ``Mul`` (of two activations, or of an activation and a constant), ``Conv`` (1-D and 2-D, symmetric
padding, ``group``, ``dilations``), ``MaxPool``, ``AveragePool`` (no padding, no ``ceil_mode``), ``Relu``,
``Flatten``, ``Reshape`` (to a vector, a leading one to an image, any other keeping the batch axis first),
``Transpose``, ``Concat``, ``Slice``, ``Split`` (the batch axis stays first and untouched), ``Gather`` (a constant
embedding table indexed by the integer model input), the lookup-table nonlinearities ``Sigmoid``, ``Tanh``, ``Gelu``
(both forms), ``HardSigmoid``, ``HardSwish``, ``LeakyRelu``, ``Elu``, ``Clip`` (ReLU6) and ``Exp``
(:class:`Activation`), ``Identity``, ``Dropout``, ``Squeeze`` / ``Unsqueeze``, ``LSTM`` and ``GRU`` (forward or ``direction="bidirectional"``, batch 1,
default activations, no initial state or peepholes; GRU with ``linear_before_reset=1``; output ``Y`` = every step or
``Y_h`` = the last), ``ConvTranspose`` (1-D and 2-D, symmetric ``pads``, no dilation or groups), ``Resize`` (nearest, linear), a leading ``Sub`` / ``Div`` by constants (input standardization, folded
into the first layer), ``BatchNormalization`` (inference mode, folded into the ``Gemm`` / ``MatMul`` / ``Conv`` before it),
``LayerNormalization`` and ``RMSNormalization`` over the last axis (of every row of a sequence), ``GroupNormalization`` and
``InstanceNormalization`` (PyTorch exports a ``GroupNorm`` as a ``Reshape``, ``InstanceNormalization``, ``Reshape``, ``Mul``, ``Add``
chain: that works as it is), ``Softmax`` over any
axis (attention scores) and the opset-23 ``Attention`` operator, a last ``ArgMax``. Tensors are tracked without their
size-1 axes (the batch axis of 1 that exporters move around attention), and constant computations (shape arithmetic
around a reshape or a scale) are folded first (:func:`_fold_constants`). In a QDQ graph (``onnxruntime.quantization``, ``quantize_static`` with ``QuantFormat.QDQ``) a
``DequantizeLinear`` of a stored weight is folded into the float weight, and the ``QuantizeLinear`` /
``DequantizeLinear`` pairs on activations are dropped: siliconize.ml quantizes again with its own scheme
(docs/ML.md), so the result is *its* integer model of the graph's float function, not onnxruntime's.
Anything else (``QLinearConv``, ...) raises :class:`UnsupportedLayer`.
"""

from __future__ import annotations

import numpy as np

from .graph import (GRU, LSTM, Activation, Add, Argmax, AvgPool, Bidirectional, Concat, Conv1D, Conv2D, ConvTranspose1D,
                    ConvTranspose2D, Dense, Gather, GroupNorm, Identity, LayerNorm, MatMul, MaxPool, ModelGraph, Mul, ReLU,
                    Reshape, RMSNorm, Slice, Softmax, Transpose, UnsupportedLayer, Upsample, attention, fold_batchnorm,
                    mask_from_additive, merge_heads, split_heads, squeezed, squeezed_axis, squeezed_perm)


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


def _clip(node, a, consts):
    """``Clip``: min / max are inputs from opset 11 (an omitted one is an empty name), attributes before."""
    names = list(node.input)[1:] + ["", ""]
    lo, hi = (consts.get(n) if n else a.get(k) for n, k in zip(names, ("min", "max")))
    if any(n and consts.get(n) is None for n in names[:2]):
        raise UnsupportedLayer(f"Clip {node.name!r}: min and max must be constants")
    return Activation("clip", -np.inf if lo is None else float(lo), np.inf if hi is None else float(hi))


_TABLES = {                          # ONNX operator -> Activation (node, attributes, constants)
    "Sigmoid": lambda n, a, c: Activation("sigmoid"), "Tanh": lambda n, a, c: Activation("tanh"),
    "Gelu": lambda n, a, c: Activation("gelu_tanh" if _text(a.get("approximate", "none")) == "tanh" else "gelu"),
    "HardSigmoid": lambda n, a, c: Activation("hardsigmoid", a.get("alpha", 0.2), a.get("beta", 0.5)),
    "HardSwish": lambda n, a, c: Activation("hardswish", 1 / 6, 0.5),
    "LeakyRelu": lambda n, a, c: Activation("leaky_relu", a.get("alpha", 0.01)),
    "Elu": lambda n, a, c: Activation("elu", a.get("alpha", 1.0)), "Exp": lambda n, a, c: Activation("exp"),
    "Clip": _clip,
}


def _text(v):
    return v.decode() if isinstance(v, bytes) else v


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


def _static_shapes(model):
    """Tensor name -> full shape (batch axis of 1 included) from ONNX shape inference, for every tensor whose shape
    is fully known; the dynamic batch axis counts as 1."""
    import onnx

    m = onnx.ModelProto()
    m.CopyFrom(model)
    for i in m.graph.input:
        dims = i.type.tensor_type.shape.dim
        if len(dims) and not dims[0].HasField("dim_value"):
            dims[0].dim_value = 1
    try:
        m = onnx.shape_inference.infer_shapes(m, data_prop=True)
    except Exception:                                          # no shapes: the front end falls back to batch-first rules
        return m, {}
    shapes = {}
    for v in [*m.graph.input, *m.graph.value_info, *m.graph.output]:
        dims = [d.dim_value if d.HasField("dim_value") else None for d in v.type.tensor_type.shape.dim]
        if v.type.tensor_type.HasField("shape") and all(d is not None for d in dims):
            shapes[v.name] = tuple(dims)
    return m, shapes


def _evaluate(node, consts):
    """The outputs of a node whose inputs are all constants (shape arithmetic, a Sqrt of a head size, ...)."""
    from onnx.reference import ReferenceEvaluator

    feeds = {i: np.asarray(consts[i]) for i in node.input if i}
    for i, v in feeds.items():
        feeds[i] = v.astype(np.float32) if v.dtype == np.float64 else v          # the model's own precision
    for name, value in zip(node.output, ReferenceEvaluator(node).run(None, feeds)):
        consts[name] = value.astype(np.float64) if value.dtype.kind == "f" else value


def _fold_constants(model):
    """The model with its constant computations done (``Shape`` of an activation of known shape, the arithmetic on
    shapes and on head sizes that exporters emit around a reshape or a scale) and the static shape of every tensor.
    Shape inference and folding alternate, since a folded shape lets inference name the next tensor."""
    import onnx
    from onnx import numpy_helper

    model, shapes = _static_shapes(model)
    consts = {i.name: numpy_helper.to_array(i) for i in model.graph.initializer}
    for n in model.graph.node:
        if n.op_type == "Constant":
            consts[n.output[0]] = numpy_helper.to_array(next(a for a in n.attribute if a.name == "value").t)
    for _ in range(16):
        keep, folded = [], False
        for node in model.graph.node:
            ins = [i for i in node.input if i]
            if node.op_type == "Shape" and node.input[0] in shapes and node.input[0] not in consts:
                consts[node.output[0]] = np.asarray(shapes[node.input[0]], dtype=np.int64)
            elif node.op_type not in ("Constant", "DequantizeLinear") and ins and all(i in consts for i in ins):
                _evaluate(node, consts)
            else:
                keep.append(node)
                continue
            folded = True
            for name in node.output:
                v = consts[name]
                model.graph.initializer.append(numpy_helper.from_array(v.astype(np.float32) if v.dtype == np.float64 else v,
                                                                       name))
        if not folded:
            break
        del model.graph.node[:]
        model.graph.node.extend(keep)
        model, shapes = _static_shapes(model)
    return model, shapes


def _attention(node, a, ins, shapes, consts, version, put) -> int:
    """The ONNX ``Attention`` operator as graph layers; returns the output's tensor number."""
    q, k, v = (version[n] for n in ins[:3])
    qs, ks, vs = (shapes[n] for n in ins[:3])
    heads = int(a.get("q_num_heads", 1)) if len(qs) == 3 else qs[1]
    if len(qs) not in (3, 4) or len(ks) != len(qs) or len(vs) != len(qs) or int(a.get("kv_num_heads", heads)) != heads \
            or (len(qs) == 4 and not qs[1] == ks[1] == vs[1]):
        raise UnsupportedLayer(f"Attention {node.name!r}: Q {qs}, K {ks}, V {vs}: 3-D inputs with equal q_num_heads / "
                               "kv_num_heads, or 4-D inputs with equal heads")
    tq, tk = qs[-2] if len(qs) == 4 else qs[1], ks[-2] if len(qs) == 4 else ks[1]
    if len(qs) == 3:                                   # (1, T, heads * d) -> (heads, T, d)
        def split(t, shape):
            return split_heads(put, t, shape[1], heads, shape[2] // heads)
        q, k, v = split(q, qs), split(k, ks), split(v, vs)
    excluded = np.triu(np.ones((tq, tk), dtype=bool), 1) if a.get("is_causal", 0) else np.zeros((tq, tk), dtype=bool)
    if len(ins) > 3:
        m = consts.get(ins[3])
        if m is None:
            raise UnsupportedLayer(f"Attention {node.name!r}: the attention mask must be a constant")
        m = np.asarray(m)
        additive = None if m.dtype == bool else mask_from_additive(m)
        if m.dtype != bool and additive is None:
            raise UnsupportedLayer(f"Attention {node.name!r}: an additive mask must hold 0 (kept) or a large negative "
                                   "number (excluded)")
        excluded = excluded | (~m if m.dtype == bool else additive)
    d = (qs[-1] if len(qs) == 4 else qs[2] // heads)
    scores = (heads, tq, tk)
    out = attention(put, q, k, v, (*scores[:-2], tq, d) if heads > 1 else (tq, d), a.get("scale"),
                    np.broadcast_to(excluded, scores).reshape(squeezed(scores)))
    if len(qs) == 3 and heads > 1:                     # (heads, T, d) -> (1, T, heads * d)
        out = merge_heads(put, out, tq, heads, shapes[ins[2]][2] // heads)
    return out


_GATE_ORDER = {"LSTM": [0, 2, 3, 1], "GRU": [1, 0, 2]}      # ONNX gate blocks (i o f c / z r h) -> (i f g o / r z n)


def _recurrent(node, a, consts, steps, used):
    """The :class:`LSTM` / :class:`GRU` layer of an ONNX node, the names of its used outputs and its sequence flag."""
    op = node.op_type
    ins = list(node.input) + [""] * 8
    n_gates = len(_GATE_ORDER[op])
    direction = _text(a.get("direction", b"forward"))
    if direction not in ("forward", "bidirectional") or any(ins[3 + k] for k in (1, 2, 3, 4)) or \
            "activations" in a or a.get("clip") is not None or a.get("input_forget", 0):
        raise UnsupportedLayer(f"{op} {node.name!r}: only a forward or bidirectional layer with the default activations, "
                               "no initial state, sequence_lens, peepholes or clip is supported")
    n_dir = 2 if direction == "bidirectional" else 1
    if op == "GRU" and not a.get("linear_before_reset", 0):
        raise UnsupportedLayer(f"GRU {node.name!r}: only linear_before_reset=1 (PyTorch, Keras 3) is supported")
    w, r = consts.get(ins[1]), consts.get(ins[2])
    if w is None or r is None or w.shape[0] != n_dir:
        raise UnsupportedLayer(f"{op} {node.name!r}: W and R must be constants of {n_dir} direction(s)")
    hid = int(a["hidden_size"])
    b = consts.get(ins[3]) if ins[3] else np.zeros((n_dir, 2 * n_gates * hid))

    def gates(m):                       # (n_gates * hid, ...) blocks in the canonical order
        return np.concatenate([m[k * hid:(k + 1) * hid] for k in _GATE_ORDER[op]])

    outs = list(node.output) + ["", "", ""]
    seq, last = outs[0] in used, outs[1] in used
    if outs[2] in used or seq == last:
        raise UnsupportedLayer(f"{op} {node.name!r}: use either the output sequence Y or the last state Y_h (not the "
                               "cell state, not both)")
    cls = LSTM if op == "LSTM" else GRU
    cells = [cls(gates(w[d]), gates(r[d]), gates(b[d, :n_gates * hid]), gates(b[d, n_gates * hid:]), steps=steps, sequence=seq)
             for d in range(n_dir)]               # direction 0 forward, 1 backward
    return (Bidirectional(*cells) if n_dir == 2 else cells[0]), [outs[0] if seq else outs[1]]


def _resize(node, a, consts):
    """The :class:`Upsample` of a ``Resize`` node (scales or sizes of the spatial axes)."""
    ins = list(node.input) + ["", "", ""]
    mode = _text(a.get("mode", b"nearest"))
    ctm = _text(a.get("coordinate_transformation_mode", b"half_pixel"))
    near = _text(a.get("nearest_mode", b"round_prefer_floor"))
    scales, sizes = (consts.get(ins[k]) if ins[k] else None for k in (2, 3))
    if a.get("antialias", 0) or a.get("axes") is not None or (scales is None) == (sizes is None):
        raise UnsupportedLayer(f"Resize {node.name!r}: needs constant scales or sizes, without antialias or axes")
    spatial = (sizes if sizes is not None else scales)
    spatial = [v for v in spatial[2:]]
    if any(v != 1 for v in (scales[:2] if scales is not None else [])) or len(spatial) not in (1, 2):
        raise UnsupportedLayer(f"Resize {node.name!r}: only the spatial axes of a (N, C, L) or (N, C, H, W) tensor")
    if len(spatial) == 1:
        spatial = [1.0 if scales is not None else 1] + spatial
    kw = {"scale": tuple(float(v) for v in spatial)} if scales is not None else {"size": tuple(int(v) for v in spatial)}
    if mode == "nearest":
        # an integer factor gives the same pixels in every mode; otherwise only the floor rule (PyTorch) is implemented
        whole = scales is not None and all(float(v).is_integer() for v in spatial)
        if not whole and not (ctm == "asymmetric" and near == "floor"):
            raise UnsupportedLayer(f"Resize {node.name!r}: nearest needs an integer scale, or coordinate_transformation_"
                                   "mode=asymmetric with nearest_mode=floor")
        return Upsample(mode="nearest", **kw)
    if mode == "linear" and ctm in ("half_pixel", "pytorch_half_pixel", "align_corners"):
        return Upsample(mode="linear", align_corners=ctm == "align_corners", **kw)
    raise UnsupportedLayer(f"Resize {node.name!r}: mode {mode!r} with coordinate_transformation_mode {ctm!r} is not "
                           "supported (nearest, linear with half_pixel or align_corners)")


def graph_from_onnx(model, input_shape=None) -> ModelGraph:
    """``model``: an ``onnx.ModelProto``, or the path of a ``.onnx`` file.

    ``input_shape``: per-example shape (channels, height, width), (channels, length) or (features,);
    default: the model input's shape without the batch dimension.
    """
    import onnx
    from onnx import numpy_helper

    if isinstance(model, (str, bytes)) or hasattr(model, "__fspath__"):
        model = onnx.load(model)
    model, shapes = _fold_constants(model)
    g = model.graph
    consts = {i.name: numpy_helper.to_array(i) for i in g.initializer}
    consts = {k: v.astype(np.float64) if v.dtype.kind == "f" else v for k, v in consts.items()}
    inputs = [i for i in g.input if i.name not in consts]
    if len(inputs) != 1:
        raise UnsupportedLayer(f"the model must take exactly one tensor input (it takes {len(inputs)})")
    if input_shape is None:
        dims = [d.dim_value if d.HasField("dim_value") else None for d in inputs[0].type.tensor_type.shape.dim]
        first = next((n for n in g.node if inputs[0].name in n.input), None)
        if first is not None and first.op_type in _GATE_ORDER and not _attrs(first).get("layout", 0) and len(dims) == 3:
            dims = [None, dims[0], dims[2]]       # (time, batch, features): the batch dimension is in the middle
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
    version = {inputs[0].name: 0}            # activation tensor -> its tensor number in the graph (0 = the input)
    uses = {}                                  # tensor -> how many nodes (and graph outputs) read it
    for node in g.node:
        for i in node.input:
            uses[i] = uses.get(i, 0) + 1
    for o in g.output:
        uses[o.name] = uses.get(o.name, 0) + 1
    pending_dense = None                       # last Dense whose output is the current activation (bias may follow)
    pre = {"mean": None, "std": None}          # a leading (x - mean) / std
    used = {i for n in g.node for i in n.input} | {o.name for o in g.output}
    steps = input_shape[0] if len(input_shape) == 2 else 1       # time steps of the next recurrent layer

    def push(layer, *names):
        """Append a layer reading the activations ``names``."""
        srcs = tuple(version[n] for n in names)
        layer.src = None if srcs == (len(layers),) else srcs
        layers.append(layer)

    def axis_of(node, name, axis):
        """Axis ``axis`` of the ONNX tensor ``name`` as an axis of the graph tensor, which has no size-1 axes (the
        batch axis of 1 and the unit axes a transformer's reshapes leave): None for a size-1 axis."""
        if name in shapes:
            return squeezed_axis(shapes[name], axis)
        if axis == 0:                                        # no shapes: the batch axis is first and untouched
            raise UnsupportedLayer(f"{node.op_type} {node.name!r}: the batch axis cannot be changed")
        return axis - 1 if axis > 0 else axis

    def drop_unit_axes(name):
        """The layer just pushed produced ``name`` with a length-1 axis the graph does not track: reshape it away."""
        version[name] = len(layers)
        if name in shapes:
            push(Reshape(squeezed(shapes[name]) or (1,)), name)
            version[name] = len(layers)

    def put(layer, *tensors):
        """Append a layer reading tensor numbers; returns the new tensor number."""
        layer.src = None if tuple(tensors) == (len(layers),) else tuple(tensors)
        layers.append(layer)
        return len(layers)

    def operand(c, name):
        """A constant operand of an elementwise op on the tensor ``name``: a scalar, or the constant broadcast to the
        tensor without its size-1 axes."""
        c = np.asarray(c, dtype=np.float64)
        if c.size == 1:
            return c.reshape(())
        if name in shapes:
            return np.broadcast_to(c, shapes[name]).reshape(squeezed(shapes[name]))
        return c[0] if c.ndim > 1 and c.shape[0] == 1 else c                                # drop the batch axis

    for node in g.node:
        op, a = node.op_type, _attrs(node)
        ins = [i for i in node.input if i]
        acts = [i for i in ins if i in version]
        out = node.output[0]
        if op == "Constant":
            value = numpy_helper.to_array(a["value"])
            consts[out] = value.astype(np.float64) if value.dtype.kind == "f" else value
            continue
        if not acts:                               # constant computation: a stored weight's dequantization, shape arithmetic
            if op == "DequantizeLinear":
                consts[out] = _dequantize(ins, a, consts)
            else:
                _evaluate(node, consts)
            continue
        if op in ("LSTM", "GRU"):
            layer = _recurrent(node, a, consts, steps, used)
            push(layer[0], acts[0])
            pending_dense = None
            for name in layer[1]:
                if isinstance(layer[0], Bidirectional):          # (steps, 2, 1, hidden) / (2, 1, hidden): 2 * hidden per step
                    drop_unit_axes(name)
                else:
                    version[name] = len(layers)
            continue
        if op in ("Dropout", "Identity", "QuantizeLinear", "DequantizeLinear", "Squeeze", "Unsqueeze"):
            version[out] = version[acts[0]]        # activations: fake quantization is dropped (see the docstring)
            continue
        x = acts[0]
        if op == "Gemm":
            w, c = consts.get(ins[1]), consts.get(ins[2]) if len(ins) > 2 else None
            if w is None or a.get("transA", 0):
                raise UnsupportedLayer(f"Gemm {node.name!r}: expected activation, weight constant (no transA)")
            w = w * a.get("alpha", 1.0)
            w = w if a.get("transB", 0) else w.T
            push(Dense(w, None if c is None else np.broadcast_to(c, (w.shape[0],)) * a.get("beta", 1.0)), x)
            pending_dense = layers[-1]
        elif op == "MatMul":
            w = consts.get(ins[1]) if len(ins) > 1 else None
            if len(acts) == 2:
                push(MatMul(), *acts)
                pending_dense = None
            elif w is None or w.ndim != 2:
                raise UnsupportedLayer(f"MatMul {node.name!r}: expected activation @ constant matrix")
            else:
                push(Dense(w.T, None), x)
                pending_dense = layers[-1]
        elif op in ("Add", "Sub") and len(acts) == 1 and len(ins) == 2 and consts.get(ins[1] if ins[0] == x else ins[0]) \
                is not None and pending_dense is not None and layers[-1] is pending_dense and version[x] == len(layers) \
                and uses[x] == 1 and (op == "Add" or ins[0] == x) \
                and consts[ins[1] if ins[0] == x else ins[0]].size in (1, pending_dense.bias.size):
            c = np.asarray(consts[ins[1] if ins[0] == x else ins[0]]).reshape(-1)       # a bias of the layer before
            pending_dense.bias = pending_dense.bias + np.broadcast_to(-c if op == "Sub" else c, pending_dense.bias.shape)
        elif op in ("Sub", "Div") and not layers and len(acts) == 1 and ins[0] == x and consts.get(ins[1]) is not None \
                and (pre["std"] is None or op == "Div"):
            # a leading (x - mean) / std: folded into the first layer at the end
            c = np.asarray(consts[ins[1]], dtype=np.float64).reshape(-1)
            if op == "Sub":
                pre["mean"] = c
            else:
                pre["std"] = c
        elif op in ("Add", "Mul", "Sub", "Div"):
            other = [i for i in ins if i not in version]
            if len(acts) == 2 and op not in ("Sub", "Div"):
                push(Add() if op == "Add" else Mul(), *acts)
            elif len(acts) == 1 and len(other) == 1 and consts.get(other[0]) is not None \
                    and (op not in ("Sub", "Div") or ins[0] == x):
                c = operand(consts[other[0]], out)
                push(Mul(c if op == "Mul" else 1.0 / c) if op in ("Mul", "Div") else Add(-c if op == "Sub" else c), x)
            else:
                raise UnsupportedLayer(f"{op} {node.name!r}: supported are activation {op} activation and activation "
                                       f"{op} constant{' (x - c)' if op == 'Sub' else ''}")
            pending_dense = None
        elif op == "Relu":
            push(ReLU(), x)
            pending_dense = None
        elif op in _TABLES:
            push(_TABLES[op](node, a, consts), x)
            pending_dense = None
        elif op == "Conv":
            w = consts.get(ins[1]) if len(ins) > 1 else None
            b = consts.get(ins[2]) if len(ins) > 2 else None
            if w is None or w.ndim not in (3, 4):
                raise UnsupportedLayer(f"Conv {node.name!r}: the weight must be a constant (out, in, k) or "
                                       "(out, in, kh, kw)")
            n = w.ndim - 2
            strides = tuple(a.get("strides", [1] * n))
            dilation = tuple(a.get("dilations", [1] * n))
            pads = _padding(node, a, [(k - 1) * d + 1 for k, d in zip(w.shape[2:], dilation)], strides)
            groups = int(a.get("group", 1))
            push(Conv2D(w, b, strides, pads, groups=groups, dilation=dilation) if n == 2 else
                 Conv1D(w, b, strides[0], pads[0], groups, dilation[0]), x)
            pending_dense = None
        elif op == "ConvTranspose":
            w = consts.get(ins[1]) if len(ins) > 1 else None
            b = consts.get(ins[2]) if len(ins) > 2 else None
            if w is None or w.ndim not in (3, 4) or a.get("group", 1) != 1 or _text(a.get("auto_pad", b"NOTSET")) != "NOTSET" \
                    or "output_shape" in a or any(d != 1 for d in a.get("dilations", [1])):
                raise UnsupportedLayer(f"ConvTranspose {node.name!r}: a constant (in, out, k..) weight, one group, no "
                                       "dilation, auto_pad or output_shape")
            n = w.ndim - 2
            strides, out_pad = tuple(a.get("strides", [1] * n)), tuple(a.get("output_padding", [0] * n))
            pads = _padding(node, a, w.shape[2:], strides)
            pair = ConvTranspose2D(w, b, strides, pads, out_pad) if n == 2 else \
                ConvTranspose1D(w, b, strides[0], pads[0], out_pad[0])
            push(pair[0], x)
            layers.append(pair[1])
            pending_dense = None
        elif op == "Resize":
            push(_resize(node, a, consts), x)
            pending_dense = None
        elif op in ("MaxPool", "AveragePool"):
            size = tuple(a["kernel_shape"])
            strides = tuple(a.get("strides", [1] * len(size)))
            if any(_padding(node, a, size, strides)) or a.get("ceil_mode", 0):
                raise UnsupportedLayer(f"{op} {node.name!r}: padding and ceil_mode are not supported")
            if any(d != 1 for d in a.get("dilations", [1] * len(size))):
                raise UnsupportedLayer(f"{op} {node.name!r}: dilation is not supported")
            two_d = (lambda t: t if len(t) == 2 else (1, t[0]))      # a 1-D pool is a 2-D one of height 1
            push((MaxPool if op == "MaxPool" else AvgPool)(two_d(size), two_d(strides)), x)
            pending_dense = None
        elif op == "Flatten":
            if a.get("axis", 1) != 1:
                raise UnsupportedLayer(f"Flatten {node.name!r}: only axis=1 is supported")
            push(Identity(flatten=True), x)
        elif op == "Reshape":
            shape = consts.get(ins[1]) if len(ins) > 1 else None
            if shape is None:
                raise UnsupportedLayer(f"Reshape {node.name!r}: the new shape must be a constant")
            shape = [int(v) for v in shape]
            if not layers and in_shape is None and len(shape) in (3, 4) and -1 not in shape[1:]:
                in_shape = tuple(shape[1:]) if len(shape) == 4 else (shape[1], 1, shape[2])
                push(Identity(), x)
            elif out in shapes and x in shapes:
                if squeezed(shapes[out]) == squeezed(shapes[x]):               # only size-1 axes change: no data moves
                    version[out] = version[x]
                    continue
                push(Reshape(squeezed(shapes[out])) if len(squeezed(shapes[out])) > 1 else Identity(flatten=True), x)
            elif len(shape) == 2:
                push(Identity(flatten=True), x)
            elif len(shape) > 2 and shape[0] in (1, -1):
                push(Reshape(shape[1:]), x)
            else:
                raise UnsupportedLayer(f"Reshape {node.name!r}: the new shape must keep the batch axis first (got {shape})")
        elif op in ("Squeeze", "Unsqueeze"):                      # only size-1 axes change: no data moves
            version[out] = version[x]
            continue
        elif op == "Transpose":
            perm = list(a.get("perm", []))
            if x in shapes:
                perm = squeezed_perm(shapes[x], perm or list(reversed(range(len(shapes[x])))))
            elif not perm or perm[0] != 0:
                raise UnsupportedLayer(f"Transpose {node.name!r}: give a perm that keeps the batch axis first")
            else:
                perm = [p - 1 for p in perm[1:]]
            if perm == sorted(perm):                                # only size-1 axes move
                version[out] = version[x]
                continue
            push(Transpose(perm), x)
        elif op == "Concat":
            axis = axis_of(node, x, a["axis"])
            if len(acts) != len(ins) or axis is None:
                raise UnsupportedLayer(f"Concat {node.name!r}: every input must be an activation, joined along an axis "
                                       "of length > 1 (the batch axis cannot be changed)")
            push(Concat(axis), *acts)
        elif op in ("Slice", "Split"):
            consts_in = [consts.get(i) if i else None for i in node.input[1:]]
            if op == "Slice":
                if len(consts_in) < 3 or any(c is None for c in consts_in[:3]) or (len(consts_in) > 3 and consts_in[3] is not None
                                                                                   and np.any(consts_in[3] != 1)):
                    raise UnsupportedLayer(f"Slice {node.name!r}: starts, ends and axes must be constants, steps 1")
                unit = False                                    # did a slice leave an axis of length 1?
                for start, end, axis in zip(*(np.atleast_1d(c).astype(int) for c in consts_in[:3])):
                    ax = axis_of(node, x, int(axis))
                    if ax is None:                              # a size-1 axis: nothing to cut
                        continue
                    push(Slice(ax, int(start), int(min(end, 1 << 30))), x)
                    unit |= x in shapes and len(range(*slice(int(start), int(end)).indices(shapes[x][int(axis)]))) == 1
                    version[out] = len(layers)
                    x = out                         # several axes: one Slice after the other
                if x != out:
                    version[out] = version[x]
                elif unit:
                    drop_unit_axes(out)
            else:
                raw_axis = a.get("axis", 0)
                axis = axis_of(node, x, raw_axis)
                sizes = a.get("split") if consts_in[:1] == [] or consts_in[0] is None else consts_in[0]
                if sizes is None:
                    raise UnsupportedLayer(f"Split {node.name!r}: give the sizes of the parts (split)")
                start = 0
                for name, size in zip(node.output, [int(v) for v in sizes]):
                    if axis is None or x in shapes and size == shapes[x][raw_axis % len(shapes[x])]:
                        version[name] = version[x]               # the whole axis, or a size-1 axis: nothing to cut
                    else:
                        push(Slice(axis, start, start + size), x)
                        version[name] = len(layers)
                        if size == 1:
                            drop_unit_axes(name)
                    start += size
            pending_dense = None
            continue
        elif op == "Gather" and x in version and ins[0] == x and consts.get(ins[1]) is not None:
            index = np.asarray(consts[ins[1]]).reshape(-1)               # one element of an axis (a "select")
            if index.size != 1 or x not in shapes:
                raise UnsupportedLayer(f"Gather {node.name!r}: a constant index of one element along an axis is supported")
            axis = axis_of(node, x, a.get("axis", 0))
            if axis is not None:
                push(Slice(axis, int(index[0]), int(index[0]) + 1), x)
                drop_unit_axes(out)
            else:
                version[out] = version[x]
                continue
        elif op == "Gather":
            table = consts.get(ins[0])
            if table is None or table.ndim != 2 or a.get("axis", 0) != 0 or len(acts) != 1 or ins[1] != x:
                raise UnsupportedLayer(f"Gather {node.name!r}: only a constant 2-D table indexed by the integer model "
                                       "input (a token embedding) or one element along an axis is supported")
            push(Gather(table), x)
            pending_dense = None
        elif op == "BatchNormalization":
            params = [consts.get(i) for i in ins[1:5]]
            if len(ins) != 5 or any(c is None for c in params) or a.get("training_mode", 0) or len(node.output) > 1:
                raise UnsupportedLayer(f"BatchNormalization {node.name!r}: only inference mode with constant "
                                       "scale, bias, mean and variance is supported")
            gamma, beta, mean, var = params
            if version[x] != len(layers) or uses[x] != 1:
                raise UnsupportedLayer(f"BatchNormalization {node.name!r}: it can only be folded into the layer right before "
                                       "it, whose output nothing else reads")
            fold_batchnorm(layers, mean, var, gamma, beta, a.get("epsilon", 1e-5))
        elif op in ("LayerNormalization", "RMSNormalization"):
            scale, bias = consts.get(ins[1]) if len(ins) > 1 else None, consts.get(ins[2]) if len(ins) > 2 else None
            rank = len(shapes[x]) if x in shapes else 2
            if scale is None or a.get("axis", -1) not in (-1, rank - 1) or len(node.output) > 1 and any(node.output[1:]):
                raise UnsupportedLayer(f"{op} {node.name!r}: only over the last axis of a vector, with a constant scale "
                                       "and a single output")
            eps = a.get("epsilon", 1e-5)
            push(LayerNorm(scale, bias, eps) if op == "LayerNormalization" else RMSNorm(scale, eps), x)
            pending_dense = None
        elif op in ("GroupNormalization", "InstanceNormalization"):
            scale, bias = (consts.get(ins[k]) if len(ins) > k else None for k in (1, 2))
            if scale is None or bias is None or len(node.output) > 1 and any(node.output[1:]):
                raise UnsupportedLayer(f"{op} {node.name!r}: needs a constant scale and bias and a single output")
            if op == "InstanceNormalization":                              # one group per channel
                groups = scale.size
            else:
                groups = int(a["num_groups"])
                if scale.size == groups and groups != (shapes[x][1] if x in shapes else groups):
                    scale, bias = (np.repeat(v, shapes[x][1] // groups) for v in (scale, bias))   # opset 18: per group
                elif scale.size == groups and x not in shapes:
                    raise UnsupportedLayer(f"{op} {node.name!r}: the shape of its input is unknown, so a scale per group "
                                           "cannot be told from one per channel")
            push(GroupNorm(groups, scale, bias, a.get("epsilon", 1e-5)), x)
            pending_dense = None
        elif op == "Softmax":
            axis = axis_of(node, x, a.get("axis", -1))
            if axis is None:
                raise UnsupportedLayer(f"Softmax {node.name!r}: over an axis of length 1")
            push(Softmax(axis), x)
            pending_dense = None
        elif op == "Attention":                                   # opset 23: Q, K, V (3-D with heads packed, or 4-D)
            if len(acts) != 3 or len(ins) > 4 or any(n not in shapes for n in ins[:3]) or a.get("softcap", 0) \
                    or len(node.output) > 1 and any(node.output[1:]):
                raise UnsupportedLayer(f"Attention {node.name!r}: Q, K, V (activations) and at most an attention mask "
                                       "constant; no cache, softcap or extra outputs")
            version[out] = _attention(node, a, ins, shapes, consts, version, put)
            pending_dense = None
            continue
        elif op == "ArgMax":
            if a.get("axis", 1) not in (-1, 1):
                raise UnsupportedLayer(f"ArgMax {node.name!r}: only over the class axis")
            push(Argmax(), x)
            pending_dense = None
        else:
            raise UnsupportedLayer(f"ONNX operator {op} is not supported (supported: Gemm, MatMul, Add, Sub, Mul, Conv, "
                                   "MaxPool, AveragePool, Relu, Sigmoid, Tanh, Gelu, HardSigmoid, HardSwish, LeakyRelu, Elu, "
                                   "Clip, Exp, BatchNormalization, LayerNormalization, RMSNormalization, Softmax, LSTM, GRU, "
                                   "ConvTranspose, Resize, Flatten, Squeeze, Unsqueeze, Reshape, Transpose, Concat, Slice, Split, Gather, Identity, Dropout, ArgMax; QDQ pairs "
                                   "are folded)")
        version[out] = len(layers)

    outs = [o.name for o in g.output]
    if len(outs) != 1 or outs[0] not in version or version[outs[0]] != len(layers):
        raise UnsupportedLayer("the model must return exactly one tensor computed from its input")
    graph = ModelGraph(layers, n_in, source="ONNX", in_shape=in_shape)
    if pre["mean"] is not None or pre["std"] is not None:
        graph = graph.fold_input_normalization(0.0 if pre["mean"] is None else pre["mean"],
                                               1.0 if pre["std"] is None else pre["std"])
    return graph
