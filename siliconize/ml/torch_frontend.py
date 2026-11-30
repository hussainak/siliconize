# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""PyTorch -> ModelGraph, via ``torch.export`` (ATen-level graph of the trained module).

Tracing (rather than walking ``nn.Sequential`` children) means any simple ``nn.Module``
whose ``forward`` is a chain of linear layers and ReLUs works, written however the user
likes (``F.relu``, ``torch.relu``, ``nn.ReLU``, ``x @ W.T + b`` with parameters, ...).
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from .graph import (Argmax, AvgPool, Conv1D, Conv2D, Dense, Flatten, Identity, MaxPool, ModelGraph, ReLU,
                    UnsupportedLayer)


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
    add("matmul", "default", "matmul")
    add("t", "default", "t")
    add("permute", "default", "permute")
    add("transpose", "int", "transpose")
    add("add", "Tensor", "add")
    for name in ("relu", "relu_"):
        add(name, "default", "relu")
    for name, ov in (("dropout", "default"), ("clone", "default"), ("alias", "default"), ("detach", "default"),
                     ("contiguous", "default"), ("_to_copy", "default")):
        add(name, ov, "identity")
    add("flatten", "using_ints", "flatten")
    add("view", "default", "reshape")
    add("reshape", "default", "reshape")
    add("unflatten", "int", "reshape")
    add("argmax", "default", "argmax")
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
        if any(d != 1 for d in dilation) or groups != 1:
            raise UnsupportedLayer(f"{kind}: dilation and groups are not supported")
        if n == 2:
            return Conv2D(weight, bias, stride, padding)
        return Conv1D(weight, bias, stride[0], padding[0])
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
    example = torch.as_tensor(np.asarray(example_x), dtype=torch.float32)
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
    # Each FX value is either a constant tensor (NumPy) or an activation, tagged with the
    # number of layers applied so far: a layer may only consume the *latest* activation, which
    # rejects branching graphs (residuals, two heads) instead of silently mis-chaining them.
    values: dict[str, object] = {}
    layers: list = []

    class _Act:
        def __init__(self, version):
            self.version = version

    def is_act(arg):
        return hasattr(arg, "name") and isinstance(values.get(arg.name), _Act)

    def check_latest(arg):
        if values[arg.name].version != len(layers):
            raise UnsupportedLayer(f"{arg.name} is used after a later layer was applied: only straight "
                                   "chains of layers (no branches or skip connections) are supported")
    pending_dense = None        # last Dense whose output is the current activation (bias may follow)

    def const(arg):
        v = values.get(arg.name) if hasattr(arg, "name") else None
        return None if isinstance(v, _Act) else v

    output = None
    for node in ep.graph_module.graph.nodes:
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
        kind = ops.get(node.target)
        args = node.args
        acts = [a for a in node.all_input_nodes if is_act(a)]
        for a in acts:
            check_latest(a)
        if not acts:                 # pure constant computation (e.g. transposing a weight): evaluate it
            import torch.fx

            vals = torch.fx.node.map_arg(args, lambda a: torch.as_tensor(values[a.name]))
            kw = torch.fx.node.map_arg(node.kwargs, lambda a: torch.as_tensor(values[a.name]))
            values[node.name] = np.ascontiguousarray(node.target(*vals, **kw).detach().double().numpy())
            continue
        if kind is None:
            raise UnsupportedLayer(f"PyTorch operation {node.target} is not supported (supported: Linear, ReLU, "
                                   "Dropout/Identity, Flatten of a vector, argmax)")
        if kind in _PLANNED:
            raise UnsupportedLayer(f"{node.target}: {_PLANNED[kind]} are not supported yet")
        if kind == "linear":
            if not is_act(args[0]):
                raise UnsupportedLayer("linear() must be applied to the activation")
            w = const(args[1])
            b = const(args[2]) if len(args) > 2 and args[2] is not None else None
            if w is None:
                raise UnsupportedLayer("linear() weight must be a parameter")
            pending_dense = Dense(w, b)
            layers.append(pending_dense)
        elif kind in ("addmm", "mm", "matmul"):
            if kind == "addmm":
                bias, a, bmat = args[0], args[1], args[2]
            else:
                bias, a, bmat = None, args[0], args[1]
            if not is_act(a) or const(bmat) is None:
                raise UnsupportedLayer(f"{node.target}: expected activation @ weight")
            w = const(bmat).T                     # x @ W  ->  Dense with weight W.T
            b = const(bias) if bias is not None else None
            if w.ndim != 2:
                raise UnsupportedLayer(f"{node.target}: weight must be 2-D")
            pending_dense = Dense(w, b)
            layers.append(pending_dense)
        elif kind == "add":
            a, b = args[0], args[1]
            act_side = [x for x in (a, b) if is_act(x)]
            other = b if act_side and act_side[0] is a else a
            c = const(other) if hasattr(other, "name") else np.asarray(other, dtype=np.float64)
            if len(act_side) != 1 or c is None:
                raise UnsupportedLayer(f"{node.target}: only activation + constant bias is supported")
            if pending_dense is None or layers[-1] is not pending_dense:
                raise UnsupportedLayer("a bias add must directly follow a linear layer")
            pending_dense.bias = pending_dense.bias + np.broadcast_to(np.asarray(c, dtype=np.float64).reshape(-1),
                                                                      pending_dense.bias.shape)
        elif kind == "relu":
            layers.append(ReLU())
            pending_dense = None
        elif kind in ("conv1d", "conv2d"):
            w, b = const(args[1]), const(args[2]) if len(args) > 2 and args[2] is not None else None
            if not is_act(args[0]) or w is None:
                raise UnsupportedLayer(f"{node.target}: expected activation, weight parameter")
            layers.append(_feature_layer(kind, args, w, b))
            pending_dense = None
        elif kind in ("max_pool1d", "max_pool2d", "avg_pool1d", "avg_pool2d"):
            layers.append(_feature_layer(kind, args, None, None))
            pending_dense = None
        elif kind in ("identity", "flatten", "reshape"):
            if kind != "identity":
                shape = tuple(node.meta["val"].shape) if "val" in node.meta else None
                if shape is not None and len(shape) in (3, 4) and not layers and in_shape is None:
                    # a leading view/Unflatten of the flat input to an image or a signal
                    in_shape = tuple(shape[1:]) if len(shape) == 4 else (shape[1], 1, shape[2])
                elif shape is None or len(shape) != 2:
                    raise UnsupportedLayer(f"{node.target}: only reshapes to a (batch, features) vector are supported")
            layers.append(Identity())
        elif kind == "argmax":
            layers.append(Argmax())
            pending_dense = None
        else:  # pragma: no cover
            raise UnsupportedLayer(f"unsupported operation {node.target}")
        values[node.name] = _Act(len(layers))

    outs = output if isinstance(output, (list, tuple)) else [output]
    if len(outs) != 1 or not is_act(outs[0]):
        raise UnsupportedLayer("the model must return exactly one tensor computed from its input")
    check_latest(outs[0])
    return ModelGraph(layers, n_in, source="PyTorch", in_shape=in_shape)
