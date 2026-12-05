# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""PyTorch -> ModelGraph, via ``torch.export`` (ATen-level graph of the trained module).

Tracing (rather than walking ``nn.Sequential`` children) means any simple ``nn.Module``
whose ``forward`` is made of linear layers, ReLUs and the graph ops below works, written however the user
likes (``F.relu``, ``torch.relu``, ``nn.ReLU``, ``x @ W.T + b`` with parameters, ...). A value may be used
several times (a residual connection). Besides the layers: ``+`` and ``*`` of two activations or of an
activation and a constant, ``@`` / ``torch.bmm`` of two activations, ``transpose`` / ``permute``, ``view`` /
``reshape``, ``torch.cat``, ``split`` and slicing (the batch axis stays first and untouched) and
``nn.Embedding`` on an integer input (the example input is then a Long tensor of token ids). Elementwise
nonlinearities (sigmoid, tanh, GELU, SiLU, hardsigmoid, hardswish, leaky_relu, ELU, hardtanh / ReLU6, clamp, exp)
become one :class:`Activation` each, a 256-entry int8 lookup table. ``nn.MultiheadAttention`` and
``scaled_dot_product_attention`` become Q K^T / softmax / V layers (:func:`graph.attention`); tensors are tracked
without their size-1 axes, so the batch axis of 1 that ``MultiheadAttention`` transposes away is no obstacle.
``nn.GroupNorm`` is a :class:`GroupNorm` (the channels are the first axis after the batch). ``nn.LSTM`` / ``nn.GRU`` (batch 1,
zero initial state, any number of layers, also ``bidirectional=True``) read their last hidden state (``h_n``, or ``out[:, -1]``
of a unidirectional layer) or the whole output sequence; ``Conv1d/2d`` take ``groups`` and ``dilation``;
``ConvTranspose1d/2d`` and ``Upsample`` / ``F.interpolate`` (nearest, bilinear) are the resampling layers of docs/ML.md.
"""

from __future__ import annotations

import operator
import os
from pathlib import Path

import numpy as np

from .graph import (GRU, LSTM, Activation, Add, Argmax, AvgPool, Bidirectional, Concat, Conv1D, Conv2D, ConvTranspose1D,
                    ConvTranspose2D, Dense, Flatten, Gather, GroupNorm, Identity, LayerNorm, MatMul, MaxPool, ModelGraph, Mul,
                    ReLU, Reshape, RMSNorm, Slice, Softmax, Transpose, UnsupportedLayer, Upsample, attention, fold_batchnorm,
                    mask_from_additive, squeezed, squeezed_axis, squeezed_perm)


def _gelu(args, kwargs):
    approximate = kwargs.get("approximate", "none")
    if approximate not in ("none", "tanh"):
        raise UnsupportedLayer(f"gelu approximate={approximate!r} is not supported")
    return Activation("gelu_tanh" if approximate == "tanh" else "gelu")


def _elu(args, kwargs):
    alpha, scale, input_scale = (list(args[1:]) + [1.0, 1.0, 1.0])[:3]
    if (scale, input_scale) != (1.0, 1.0):
        raise UnsupportedLayer("elu with scale / input_scale other than 1 is not supported")
    return Activation("elu", kwargs.get("alpha", alpha))


def _bounds(args, kwargs, names, default):
    lo, hi = (list(args[1:]) + [None, None])[:2] if args[1:] else (kwargs.get(names[0]), kwargs.get(names[1]))
    lo, hi = (default[0] if lo is None else lo), (default[1] if hi is None else hi)
    if not all(isinstance(v, (int, float)) for v in (lo, hi)):
        raise UnsupportedLayer("clamp / hardtanh bounds must be numbers")
    return Activation("clip", float(lo), float(hi))


# ATen op -> Activation from the call's (args, kwargs); the first argument is the activation
_TABLES = {
    "sigmoid": lambda a, k: Activation("sigmoid"), "tanh": lambda a, k: Activation("tanh"), "gelu": _gelu,
    "silu": lambda a, k: Activation("silu"), "exp": lambda a, k: Activation("exp"),
    "hardsigmoid": lambda a, k: Activation("hardsigmoid", 1 / 6, 0.5),
    "hardswish": lambda a, k: Activation("hardswish", 1 / 6, 0.5),
    "leaky_relu": lambda a, k: Activation("leaky_relu", k.get("negative_slope", a[1] if len(a) > 1 else 0.01)),
    "elu": _elu,
    "hardtanh": lambda a, k: _bounds(a, k, ("min_val", "max_val"), (-1.0, 1.0)),
    "clamp": lambda a, k: _bounds(a, k, ("min", "max"), (-np.inf, np.inf)),
}


def _bad_mask():
    raise UnsupportedLayer("an additive attention mask must hold 0 (kept) or a large negative number (excluded), "
                           "not other biases")


def _ops():
    import torch

    aten = torch.ops.aten
    o = {}

    def add(name, overload, kind):
        packet = getattr(aten, name, None)
        if packet is not None and hasattr(packet, overload):
            o[getattr(packet, overload)] = kind

    add("linear", "default", "linear")
    add("addmm", "default", "addmm")
    add("mm", "default", "mm")
    add("baddbmm", "default", "baddbmm")
    add("matmul", "default", "matmul")
    add("t", "default", "t")
    add("permute", "default", "permute")
    add("transpose", "int", "transpose")
    add("add", "Tensor", "add")
    add("mul", "Tensor", "mul")
    add("div", "Tensor", "div")
    add("div", "Scalar", "div")
    add("mul", "Scalar", "mul")
    add("add", "Scalar", "add")
    add("unsqueeze", "default", "noop")
    add("squeeze", "dim", "noop")
    add("squeeze", "dims", "noop")
    add("squeeze", "default", "noop")
    add("scaled_dot_product_attention", "default", "sdpa")
    add("bmm", "default", "matmul")
    add("cat", "default", "cat")
    add("split", "Tensor", "split")
    add("split_with_sizes", "default", "split")
    add("chunk", "default", "split")
    add("slice", "Tensor", "slice")
    add("embedding", "default", "embedding")
    for name in ("relu", "relu_"):
        add(name, "default", "relu")
    for name, ov in (("dropout", "default"), ("clone", "default"), ("alias", "default"), ("detach", "default"),
                     ("contiguous", "default"), ("_to_copy", "default")):
        add(name, ov, "identity")
    for name in _TABLES:
        add(name, "default", f"table:{name}")
    add("lstm", "input", "lstm")
    add("gru", "input", "gru")
    add("select", "int", "select")
    add("conv_transpose1d", "default", "conv_transpose1d")
    add("conv_transpose2d", "input", "conv_transpose2d")
    for name in ("upsample_nearest1d", "upsample_nearest2d", "upsample_linear1d", "upsample_bilinear2d"):
        add(name, "vec", "upsample")
    add("flatten", "using_ints", "flatten")
    add("view", "default", "reshape")
    add("reshape", "default", "reshape")
    add("unflatten", "int", "reshape")
    add("argmax", "default", "argmax")
    add("softmax", "int", "softmax")
    add("_softmax", "default", "softmax")
    add("layer_norm", "default", "layer_norm")
    add("group_norm", "default", "group_norm")
    add("native_group_norm", "default", "native_group_norm")
    add("rms_norm", "default", "rms_norm")
    add("batch_norm", "default", "batch_norm")
    add("_native_batch_norm_legit_no_training", "default", "batch_norm_legit")
    add("native_layer_norm", "default", "native_layer_norm")
    o[operator.getitem] = "getitem"
    for name in ("conv1d", "conv2d", "max_pool1d", "max_pool2d", "avg_pool1d", "avg_pool2d"):
        add(name, "default", name)
    for name in ("convolution", "max_pool2d_with_indices", "adaptive_avg_pool2d", "adaptive_avg_pool1d",
                 "adaptive_max_pool2d"):
        add(name, "default", "conv/pool")
    return o


_PLANNED = {"conv/pool": "this convolution or pooling form (use nn.Conv1d/Conv2d, MaxPool, AvgPool)"}


def _ints(value, n, default):
    """A torch int-list argument (kernel/stride/padding) as a tuple of n ints."""
    if value is None or (isinstance(value, (list, tuple)) and len(value) == 0):
        return default
    if isinstance(value, str):
        raise UnsupportedLayer(f"string padding {value!r} is not supported (give the padding as numbers)")
    value = [value] if isinstance(value, int) else list(value)
    return tuple(value * n) if len(value) == 1 else tuple(value)


def _feature_layer(kind, args, weight, bias):
    """Conv/pool Layer from the arguments of an ATen conv1d/conv2d/max_pool/avg_pool call."""
    n = 2 if kind.endswith("2d") else 1

    def one_d(t):                       # a 1-D layer is the 2-D one on a height of 1
        return t if n == 2 else (1, t[0])

    if kind.startswith("conv"):
        stride = _ints(args[3] if len(args) > 3 else None, n, (1,) * n)
        padding = _ints(args[4] if len(args) > 4 else None, n, (0,) * n)
        dilation = _ints(args[5] if len(args) > 5 else None, n, (1,) * n)
        groups = args[6] if len(args) > 6 else 1
        if n == 2:
            return Conv2D(weight, bias, stride, padding, groups=groups, dilation=dilation)
        return Conv1D(weight, bias, stride[0], padding[0], groups, dilation[0])
    size = _ints(args[1], n, None)
    stride = _ints(args[2] if len(args) > 2 else None, n, size)
    padding = _ints(args[3] if len(args) > 3 else None, n, (0,) * n)
    if any(padding):
        raise UnsupportedLayer(f"{kind}: padding is not supported")
    if kind.startswith("max"):
        dilation = _ints(args[4] if len(args) > 4 else None, n, (1,) * n)
        ceil = args[5] if len(args) > 5 else False
        if any(d != 1 for d in dilation):
            raise UnsupportedLayer(f"{kind}: dilation is not supported")
    else:
        ceil = args[4] if len(args) > 4 else False
        if len(args) > 6 and args[6] is not None:
            raise UnsupportedLayer(f"{kind}: divisor_override is not supported")
    if ceil:
        raise UnsupportedLayer(f"{kind}: ceil_mode is not supported")
    cls = MaxPool if kind.startswith("max") else AvgPool
    return cls(one_d(size), one_d(stride))


def _recurrent_layers(kind, node, args, const):
    """The :class:`LSTM` / :class:`GRU` layers of an ``aten.lstm.input`` / ``aten.gru.input`` call (one per stacked
    layer; all but the last return sequences), and whether the input is (batch, time, features)."""
    x, hx, params, has_bias, num_layers, _dropout, _training, bidirectional, batch_first = args[:9]
    shape = tuple(x.meta["val"].shape)
    batch, steps, feats = (shape[0], shape[1], shape[2]) if batch_first else (shape[1], shape[0], shape[2])
    if batch != 1:
        raise UnsupportedLayer(f"{node.target}: only batch 1 is supported (the input is {shape})")
    states = hx if isinstance(hx, (list, tuple)) else [hx]
    if any(const(h) is None or np.any(const(h) != 0) for h in states):
        raise UnsupportedLayer(f"{node.target}: only a zero initial state is supported")
    per, directions = 4 if has_bias else 2, 2 if bidirectional else 1
    cls, layers = LSTM if kind == "lstm" else GRU, []
    for k in range(num_layers):
        cells = [cls(*(const(p) for p in params[(k * directions + d) * per:(k * directions + d + 1) * per]), steps=steps,
                     sequence=k < num_layers - 1) for d in range(directions)]       # forward, then reverse
        layers.append(Bidirectional(*cells) if bidirectional else cells[0])
    return layers, bool(batch_first)


def _upsample(node, args):
    """Upsample layer of an ``aten.upsample_*.vec`` call (the traced output size is the size)."""
    name = str(node.target)
    out = tuple(node.meta["val"].shape)[2:]
    scales = args[-1]
    if "nearest" in name and scales is not None and not all(float(v).is_integer() for v in scales):
        raise UnsupportedLayer(f"{node.target}: a fractional scale factor is not supported (give the output size)")
    size = out if len(out) == 2 else (1, out[0])
    if "nearest" in name:
        return Upsample(size, mode="nearest")
    return Upsample(size, mode="linear", align_corners=bool(args[2]))


def _load_weights(model, weights):
    """Load a ``.safetensors`` file or a ``.pt``/``.pth`` state_dict into ``model`` (strictly)."""
    import torch

    path = Path(weights)
    suffix = path.suffix.lower()
    if suffix == ".safetensors":
        from safetensors.torch import load_file

        state = load_file(str(path))
    elif suffix in (".pt", ".pth"):
        try:
            state = torch.load(str(path), map_location="cpu", weights_only=True)
        except Exception as e:
            raise ValueError(f"{path} is not a plain state_dict ({e}). siliconize never unpickles whole models, because "
                             "unpickling runs code: load a trusted whole-model file yourself with "
                             "torch.load(path, weights_only=False) and pass the module, or save model.state_dict() "
                             "(or a .safetensors / .pt2 file)") from e
        if not isinstance(state, dict):
            raise ValueError(f"{path} does not hold a state_dict (a dict of tensors), got {type(state).__name__}")
    else:
        raise ValueError(f"weights file {path.name!r}: expected .safetensors, .pt or .pth (a state_dict)")
    model.load_state_dict(state, strict=True)


def graph_from_torch(model, example_x, input_shape=None, weights=None) -> ModelGraph:
    """Trace ``model`` (in eval mode) on ``example_x`` of shape (N, in) and build its layer graph.

    ``model`` is an ``nn.Module``, a ``torch.export.ExportedProgram`` (used as it is) or the path of a ``.pt2``
    file saved with ``torch.export.save``. ``weights``: ``.safetensors`` / ``.pt`` / ``.pth`` state_dict file
    loaded into an ``nn.Module`` first.

    ``input_shape``: per-example shape the module takes, (channels, height, width) or (channels, length);
    the hardware input is the flat (channels, ...) vector. Default: the flat vector itself (a leading
    ``view``/``Unflatten`` to an image is recognised). An ExportedProgram fixes its own input shape: it must
    be flat (1, features) or the image/signal shape (1, C, H, W) / (1, C, L).
    """
    import torch

    exported = isinstance(model, (str, os.PathLike, torch.export.ExportedProgram))
    if exported and weights is not None:
        raise ValueError("weights= is for an nn.Module; an ExportedProgram or .pt2 file already holds its weights")
    ids = np.asarray(example_x).dtype.kind in "iu"          # integer token ids (the model starts with an embedding)
    example = torch.as_tensor(np.asarray(example_x), dtype=torch.int64 if ids else torch.float32)
    if example.ndim == 1:
        example = example[None]
    if example.ndim != 2:
        raise UnsupportedLayer(f"only flat feature vectors are supported (example shape {tuple(example.shape)})")
    n_in = example.shape[1]
    in_shape = None
    if input_shape is not None:
        input_shape = tuple(int(v) for v in input_shape)
        if int(np.prod(input_shape)) != n_in or len(input_shape) not in (2, 3):
            raise UnsupportedLayer(f"input_shape {input_shape} does not fit {n_in} features")
        in_shape = input_shape if len(input_shape) == 3 else (input_shape[0], 1, input_shape[1])
        example = example.reshape(1, *input_shape)
    if exported:
        ep = model if isinstance(model, torch.export.ExportedProgram) else torch.export.load(str(model))
        spec = [n for n in ep.graph_module.graph.nodes
                if n.op == "placeholder" and n.name in ep.graph_signature.user_inputs]
        shape = tuple(spec[0].meta["val"].shape) if len(spec) == 1 and "val" in spec[0].meta else None
        if shape is None or len(shape) not in (2, 3, 4) or int(np.prod([int(d) for d in shape[1:]])) != n_in:
            raise ValueError(f"the exported program's input shape {shape} does not match the {n_in} calibration "
                             "features: export it with torch.export.export(model.eval(), (x,)) where x is one "
                             "row, shape (1, features) (or (1, C, H, W) / (1, C, L) for an image or signal)")
        if len(shape) > 2:
            ep_shape = tuple(int(d) for d in shape[1:])
            ep_shape = ep_shape if len(ep_shape) == 3 else (ep_shape[0], 1, ep_shape[1])
            if in_shape is not None and in_shape != ep_shape:
                raise ValueError(f"input_shape {input_shape} differs from the exported program's input {shape}")
            in_shape = ep_shape
        elif input_shape is not None:
            raise ValueError(f"input_shape {input_shape} given, but the exported program takes flat rows {shape}: "
                             "export it with an input of that shape instead")
    else:
        model = model.eval()
        if weights is not None:
            _load_weights(model, weights)
        with torch.no_grad():
            ep = torch.export.export(model, (example,))
    sig = ep.graph_signature
    consts = {}
    for name, fqn in sig.inputs_to_parameters.items():
        consts[name] = ep.state_dict[fqn]
    for name, fqn in sig.inputs_to_buffers.items():
        consts[name] = ep.state_dict[fqn] if fqn in ep.state_dict else ep.constants[fqn]
    for name, fqn in getattr(sig, "inputs_to_lifted_tensor_constants", {}).items():
        consts[name] = ep.constants[fqn]
    user_inputs = list(sig.user_inputs)
    if len(user_inputs) != 1:
        raise UnsupportedLayer(f"the model must take exactly one tensor input (it takes {len(user_inputs)})")

    ops = _ops()
    # Each FX value is either a constant tensor (NumPy) or an activation, tagged with its tensor number
    # in the graph (0 = the input, k = the output of layer k - 1).
    values: dict[str, object] = {}
    layers: list = []

    class _Act:
        def __init__(self, tensor):
            self.tensor = tensor

    def is_act(arg):
        return hasattr(arg, "name") and isinstance(values.get(arg.name), _Act)

    def push(layer, *args):
        """Append a layer reading the activations ``args`` (FX nodes)."""
        srcs = tuple(values[x.name].tensor for x in args)
        layer.src = None if srcs == (len(layers),) else srcs
        layers.append(layer)
        return layer

    pending_dense = None        # last Dense whose output is the current activation (bias may follow)
    recurrent = {}              # FX node name -> (its layers, batch_first, output used: None, 0 = sequence, 1 = last state)

    def const(arg):
        v = values.get(arg.name) if hasattr(arg, "name") else None
        return None if isinstance(v, _Act) else v

    def shape_of(arg):
        """The full framework shape of an FX value (the batch axis of 1 included)."""
        return tuple(int(d) for d in arg.meta["val"].shape)

    def put(layer, *tensors):
        """Append a layer reading tensor numbers; returns the new tensor number."""
        layer.src = None if tuple(tensors) == (len(layers),) else tuple(tensors)
        layers.append(layer)
        return len(layers)

    def squeeze_to(full_shape):
        """A Reshape to ``squeezed(full_shape)`` of the tensor just produced (a size-1 axis does not exist here)."""
        put(Reshape(squeezed(full_shape) or (1,)), len(layers))

    live, todo = set(), [n for n in ep.graph_module.graph.nodes if n.op == "output"]
    while todo:                                  # only what the output needs (MHA also computes attention weights)
        node = todo.pop()
        if node not in live:
            live.add(node)
            todo.extend(node.all_input_nodes)
    output = None
    for node in ep.graph_module.graph.nodes:
        if node not in live:
            continue
        if node.op == "placeholder":
            if node.name in consts:
                values[node.name] = consts[node.name].detach().double().numpy()
            elif node.name in user_inputs:
                values[node.name] = _Act(0)
            else:
                raise UnsupportedLayer(f"unexpected graph input {node.name}")
            continue
        if node.op == "output":
            output = node.args[0]
            break
        if node.op != "call_function":
            raise UnsupportedLayer(f"unsupported FX node {node.op} {node.target}")
        if not node.users:                  # an output nobody reads (the cell state of an LSTM, ...)
            continue
        if node.target is operator.getitem and isinstance(values.get(node.args[0].name), list):
            values[node.name] = values[node.args[0].name][node.args[1]]       # one part of a split
            continue
        kind = ops.get(node.target)
        args = node.args
        acts = [a for a in node.all_input_nodes if is_act(a)]
        if not acts:                 # pure constant computation (e.g. transposing a weight): evaluate it
            import torch.fx

            vals = torch.fx.node.map_arg(args, lambda a: torch.as_tensor(values[a.name]))
            kw = torch.fx.node.map_arg(node.kwargs, lambda a: torch.as_tensor(values[a.name]))
            res = node.target(*vals, **kw).detach()
            values[node.name] = np.ascontiguousarray((res.double() if res.is_floating_point() else res).numpy())
            continue
        if kind is None:
            raise UnsupportedLayer(f"PyTorch operation {node.target} is not supported (supported: Linear, Conv, "
                                   "pooling, ReLU, sigmoid, tanh, GELU, SiLU, hardsigmoid, hardswish, leaky_relu, ELU, "
                                   "hardtanh / clamp, exp, BatchNorm, LayerNorm, RMSNorm, Softmax, LSTM, GRU, ConvTranspose, "
                                   "Upsample, Dropout/Identity, Flatten of a vector, argmax)")
        if kind in _PLANNED:
            raise UnsupportedLayer(f"{node.target}: {_PLANNED[kind]} are not supported yet")
        if kind == "linear":
            if not is_act(args[0]):
                raise UnsupportedLayer("linear() must be applied to the activation")
            w = const(args[1])
            b = const(args[2]) if len(args) > 2 and args[2] is not None else None
            if w is None:
                raise UnsupportedLayer("linear() weight must be a parameter")
            pending_dense = push(Dense(w, b), args[0])
        elif kind in ("addmm", "mm", "matmul", "baddbmm"):
            if kind in ("addmm", "baddbmm"):
                bias, a, bmat = args[0], args[1], args[2]
            else:
                bias, a, bmat = None, args[0], args[1]
            if is_act(a) and is_act(bmat) and (bias is None or kind == "baddbmm" and const(bias) is not None):
                push(MatMul(), a, bmat)           # two activations (Q @ K^T), maybe plus a constant (a mask)
                if bias is not None:
                    full = shape_of(node)
                    put(Add(np.broadcast_to(const(bias), full).reshape(squeezed(full))), len(layers))
                pending_dense = None
            else:
                if not is_act(a) or const(bmat) is None:
                    raise UnsupportedLayer(f"{node.target}: expected activation @ weight")
                w = const(bmat).T                     # x @ W  ->  Dense with weight W.T
                b = const(bias) if bias is not None else None
                if w.ndim != 2:
                    raise UnsupportedLayer(f"{node.target}: weight must be 2-D")
                pending_dense = push(Dense(w, b), a)
        elif kind in ("add", "mul", "div"):
            a, b = args[0], args[1]
            act_side = [x for x in (a, b) if is_act(x)]
            other = b if act_side and act_side[0] is a else a
            c = None if len(act_side) != 1 else const(other) if hasattr(other, "name") else np.asarray(other, np.float64)
            if kind == "div" and (len(act_side) != 1 or act_side[0] is not a):
                raise UnsupportedLayer(f"{node.target}: only an activation divided by a constant is supported")
            if len(act_side) == 2:
                push(Add() if kind == "add" else Mul(), a, b)
                pending_dense = None
            elif c is None:
                raise UnsupportedLayer(f"{node.target}: supported are activation {kind} activation and activation "
                                       f"{kind} constant")
            elif kind == "add" and pending_dense is not None and layers[-1] is pending_dense \
                    and len(act_side[0].users) == 1:
                pending_dense.bias = pending_dense.bias + np.broadcast_to(np.asarray(c, dtype=np.float64).reshape(-1),
                                                                          pending_dense.bias.shape)      # a bias
            else:
                c = np.asarray(c, dtype=np.float64)
                c = 1.0 / c if kind == "div" else c
                full = shape_of(node)
                c = c.reshape(()) if c.size == 1 else np.broadcast_to(c, full).reshape(squeezed(full))   # no size-1 axes
                push(Add(c) if kind == "add" else Mul(c), act_side[0])
                pending_dense = None
        elif kind == "relu":
            push(ReLU(), args[0])
            pending_dense = None
        elif kind.startswith("table:"):
            if not is_act(args[0]):
                raise UnsupportedLayer(f"{node.target} must be applied to the activation")
            push(_TABLES[kind[6:]](args, node.kwargs), args[0])
            pending_dense = None
        elif kind in ("conv1d", "conv2d"):
            w, b = const(args[1]), const(args[2]) if len(args) > 2 and args[2] is not None else None
            if not is_act(args[0]) or w is None:
                raise UnsupportedLayer(f"{node.target}: expected activation, weight parameter")
            push(_feature_layer(kind, args, w, b), args[0])
            pending_dense = None
        elif kind in ("max_pool1d", "max_pool2d", "avg_pool1d", "avg_pool2d"):
            push(_feature_layer(kind, args, None, None), args[0])
            pending_dense = None
        elif kind in ("lstm", "gru"):
            if not is_act(args[0]):
                raise UnsupportedLayer(f"{node.target}: the input must be the model's activation")
            new, batch_first = _recurrent_layers(kind, node, args, const)
            push(new[0], args[0])
            layers.extend(new[1:])
            recurrent[node.name] = [new, batch_first, None]
            pending_dense = None
        elif kind in ("conv_transpose1d", "conv_transpose2d"):
            n = 2 if kind.endswith("2d") else 1
            w, b = const(args[1]), const(args[2]) if len(args) > 2 and args[2] is not None else None
            if not is_act(args[0]) or w is None:
                raise UnsupportedLayer(f"{node.target}: expected activation, weight parameter")
            stride, padding, out_pad = (_ints(args[i] if len(args) > i else None, n, (0 if i > 3 else 1,) * n) for i in (3, 4, 5))
            if (args[6] if len(args) > 6 else 1) != 1 or any(d != 1 for d in _ints(args[7] if len(args) > 7 else None, n, (1,) * n)):
                raise UnsupportedLayer(f"{node.target}: groups and dilation are not supported")
            pair = (ConvTranspose2D if n == 2 else ConvTranspose1D)(w, b, stride if n == 2 else stride[0],
                                                                    padding if n == 2 else padding[0],
                                                                    out_pad if n == 2 else out_pad[0])
            push(pair[0], args[0])
            layers.append(pair[1])
            pending_dense = None
        elif kind == "upsample":
            push(_upsample(node, args), args[0])
            pending_dense = None
        elif kind in ("identity", "flatten", "reshape"):
            to_vector = kind != "identity"
            if kind != "identity":
                shape = shape_of(node) if "val" in node.meta else None
                if shape is None:
                    raise UnsupportedLayer(f"{node.target}: the shape of the result is unknown")
                if len(shape) in (3, 4) and not layers and in_shape is None:
                    to_vector = False
                    # a leading view/Unflatten of the flat input to an image or a signal
                    in_shape = tuple(shape[1:]) if len(shape) == 4 else (shape[1], 1, shape[2])
                elif squeezed(shape) == squeezed(shape_of(args[0])):           # only size-1 axes change: no data moves
                    values[node.name] = values[args[0].name]
                    continue
                elif len(squeezed(shape)) > 1:
                    push(Reshape(squeezed(shape)), args[0])
                    values[node.name] = _Act(len(layers))
                    continue
            push(Identity(flatten=to_vector), args[0])
        elif kind == "noop":                                              # unsqueeze / squeeze: only size-1 axes change
            values[node.name] = values[args[0].name]
            continue
        elif kind in ("permute", "transpose"):
            full = shape_of(args[0])
            rank = len(full)
            perm = list(args[1]) if kind == "permute" else list(range(rank))
            if kind == "transpose":
                d0, d1 = args[1] % rank, args[2] % rank
                perm[d0], perm[d1] = perm[d1], perm[d0]
            perm = squeezed_perm(full, [p % rank for p in perm])
            if perm != sorted(perm):
                push(Transpose(perm), args[0])
            else:                                                         # only size-1 axes move
                values[node.name] = values[args[0].name]
                continue
        elif kind == "cat":
            parts, dim = list(args[0]), args[1] if len(args) > 1 else node.kwargs.get("dim", 0)
            axis = squeezed_axis(shape_of(parts[0]), dim) if all(hasattr(x, "meta") for x in parts) else None
            if not all(is_act(x) for x in parts) or axis is None:
                raise UnsupportedLayer(f"{node.target}: concatenate activations along an axis of size > 1 (the batch "
                                       "axis cannot be changed)")
            push(Concat(axis), *parts)
        elif kind in ("split", "slice", "select"):
            last = layers[-1] if layers else None
            info = next((r for r in recurrent.values() if last is r[0][-1]), None) if kind == "select" else None
            if info is not None and not isinstance(last, Bidirectional) and last.sequence and args[1] == (1 if info[1] else 0) and args[2] in (-1, last.steps - 1):
                last.sequence = False                  # out[:, -1] of a recurrent sequence is its last state
                push(Identity(), args[0])
                values[node.name] = _Act(len(layers))
                continue
            src_shape = shape_of(args[0])
            dim = {"split": 2, "slice": 1, "select": 1}[kind]
            dim = (args[dim] if len(args) > dim else node.kwargs.get("dim", 0)) % len(src_shape)
            axis = squeezed_axis(src_shape, dim)
            if kind == "select":
                index = args[2] % src_shape[dim]
                start, stop = index, index + 1
            elif kind == "slice":
                step = args[4] if len(args) > 4 else 1
                start, stop = (args[2] if len(args) > 2 else None) or 0, args[3] if len(args) > 3 else None
                if step != 1:
                    raise UnsupportedLayer(f"{node.target}: only step 1 is supported")
                stop = src_shape[dim] if stop is None else min(stop, src_shape[dim])
            if kind != "split" and axis is None or kind == "slice" and start == 0 and stop == src_shape[dim]:
                values[node.name] = values[args[0].name]               # a size-1 axis, or the whole axis: nothing to do
                continue
            if kind == "split":
                parts, start = [], 0
                for part in node.meta["val"]:
                    size = int(part.shape[dim])
                    if axis is None or size == src_shape[dim]:
                        parts.append(values[args[0].name])
                    else:
                        push(Slice(axis, start, start + size), args[0])
                        if size == 1:
                            squeeze_to(part.shape)
                        parts.append(_Act(len(layers)))
                    start += size
                values[node.name] = parts
                continue
            push(Slice(axis, start, stop), args[0])
            if stop - start == 1:                                          # the axis disappears (select / length 1)
                squeeze_to(shape_of(node))
        elif kind == "embedding":
            table = const(args[0])
            if table is None or not is_act(args[1]):
                raise UnsupportedLayer(f"{node.target}: a constant table indexed by the (integer) model input is expected")
            push(Gather(table), args[1])
        elif kind == "argmax":
            push(Argmax(), args[0])
            pending_dense = None
        elif kind == "softmax":
            axis = squeezed_axis(shape_of(args[0]), args[1])
            if axis is None:
                raise UnsupportedLayer("softmax over an axis of size 1")
            push(Softmax(axis), args[0])
            pending_dense = None
        elif kind == "sdpa":
            def arg(i, name, default=None):
                return args[i] if len(args) > i else node.kwargs.get(name, default)

            q, k, v = args[:3]
            mask, dropout, causal, scale = arg(3, "attn_mask"), arg(4, "dropout_p", 0.0), arg(5, "is_causal", False), \
                arg(6, "scale")
            if dropout or arg(7, "enable_gqa", False) or not all(is_act(x) for x in (q, k, v)):
                raise UnsupportedLayer(f"{node.target}: dropout, grouped-query attention and constant keys/values are "
                                       "not supported")
            sq, sk, sv = (squeezed(shape_of(x)) for x in (q, k, v))
            if len(sq) < 2 or not len(sq) == len(sk) == len(sv) or sq[:-2] != sk[:-2] or sk[:-2] != sv[:-2]:
                raise UnsupportedLayer(f"{node.target}: query {sq}, key {sk}, value {sv} (without size-1 axes) must be "
                                       "(..., T, d) with the same heads")
            out_full, tq, tk = shape_of(node), shape_of(q)[-2], shape_of(k)[-2]
            scores = (*out_full[:-1], tk)                                 # (1, heads, Tq, Tk)
            excluded = np.zeros((tq, tk), dtype=bool)
            if causal:
                excluded = np.triu(np.ones((tq, tk), dtype=bool), 1)
            if mask is not None:
                m = const(mask)
                if m is None:
                    raise UnsupportedLayer(f"{node.target}: the attention mask must be a constant")
                m = np.asarray(m)
                excluded = excluded | (~m.astype(bool) if m.dtype == bool else
                                       (mask_from_additive(m) if mask_from_additive(m) is not None else _bad_mask()))
            excluded = np.broadcast_to(excluded, scores).reshape(squeezed(scores))
            tensor = attention(put, *(values[x.name].tensor for x in (q, k, v)), sq, scale, excluded)
            values[node.name] = _Act(tensor)
            pending_dense = None
            continue
        elif kind in ("layer_norm", "native_layer_norm", "rms_norm"):
            weight = const(args[2]) if len(args) > 2 and args[2] is not None else None
            bias = const(args[3]) if kind != "rms_norm" and len(args) > 3 and args[3] is not None else None
            if len(args[1]) != 1 or not is_act(args[0]):
                raise UnsupportedLayer(f"{node.target}: only over the last axis of a vector (normalized_shape of one dimension)")
            n = int(args[1][0])
            if kind == "rms_norm":
                eps = args[3] if len(args) > 3 and args[3] is not None else float(np.finfo(np.float32).eps)
                push(RMSNorm(np.ones(n) if weight is None else weight, eps), args[0])
            else:
                push(LayerNorm(np.ones(n) if weight is None else weight, bias, args[4]), args[0])
            pending_dense = None
        elif kind in ("group_norm", "native_group_norm"):
            # group_norm(x, groups, weight, bias, eps, cudnn); native_group_norm(x, weight, bias, N, C, HxW, groups, eps)
            groups, w_arg, b_arg, eps = ((args[1], 2, 3, args[4]) if kind == "group_norm" else (args[6], 1, 2, args[7]))
            weight = const(args[w_arg]) if args[w_arg] is not None else None
            bias = const(args[b_arg]) if args[b_arg] is not None else None
            if not is_act(args[0]):
                raise UnsupportedLayer(f"{node.target}: it must be applied to the activation")
            push(GroupNorm(groups, weight, bias, eps), args[0])
            pending_dense = None
        elif kind in ("batch_norm", "batch_norm_legit"):
            # batch_norm(x, w, b, mean, var, training, momentum, eps, cudnn); legit(x, w, b, mean, var, momentum, eps)
            ps = [const(a) if a is not None else None for a in args[1:5]]
            training = args[5] if kind == "batch_norm" else False
            eps = args[7] if kind == "batch_norm" else args[6]
            if ps[2] is None or ps[3] is None or training:
                raise UnsupportedLayer(f"{node.target}: only inference mode (model.eval()) with running statistics is supported")
            gamma, beta = ps[0] if ps[0] is not None else 1.0, ps[1] if ps[1] is not None else 0.0
            if not is_act(args[0]) or values[args[0].name].tensor != len(layers) or len(args[0].users) != 1:
                raise UnsupportedLayer(f"{node.target}: it can only be folded into the layer right before it, whose output "
                                       "nothing else reads")
            fold_batchnorm(layers, ps[2], ps[3], gamma, beta, eps)
        elif kind == "getitem" and args[0].name in recurrent:
            # output 0 is every step, output 1 the last hidden state (of the one layer)
            group = recurrent[args[0].name]
            if args[1] not in (0, 1) or group[2] not in (None, args[1]) or (args[1] == 1 and len(group[0]) > 1):
                raise UnsupportedLayer("a recurrent layer's output sequence and its final state cannot both be used, "
                                       "the cell state is not supported and a stack returns only its sequence")
            group[2] = args[1]
            group[0][-1].sequence = args[1] == 0
            if isinstance(group[0][-1], Bidirectional) and args[1] == 1:      # h_n is (2, 1, hidden): forward, then backward
                put(Reshape(squeezed(shape_of(node)) or (1,)), len(layers))
        elif kind == "getitem":
            if args[1] != 0:
                raise UnsupportedLayer("only the first output of a normalization layer is supported")
        else:  # pragma: no cover
            raise UnsupportedLayer(f"unsupported operation {node.target}")
        values[node.name] = _Act(len(layers))

    outs = output if isinstance(output, (list, tuple)) else [output]
    if len(outs) != 1 or not is_act(outs[0]):
        raise UnsupportedLayer("the model must return exactly one tensor computed from its input")
    if values[outs[0].name].tensor != len(layers):
        raise UnsupportedLayer("the model must return the result of its last layer")
    return ModelGraph(layers, n_in, source="PyTorch", in_shape=in_shape)
