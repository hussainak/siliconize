# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""JAX -> ModelGraph, by interpreting the jaxpr of a pure function ``f(params, x)``.

``jax.make_jaxpr`` turns the function into primitives; this module runs a small abstract
interpreter over them. Every value is either *constant* (derived only from ``params`` and
literals; evaluated with NumPy/JAX) or the *activation* (derived from ``x``). Primitives on
the activation map to layers:

* ``dot_general(x, W)`` / ``dot_general(W, x)``  -> Dense (``x @ W``, ``W @ x``, ``x @ W.T``)
* ``add(x, b)`` / ``sub(x, b)`` right after it   -> the Dense bias
* ``max(x, 0)``                                   -> ReLU (``jax.nn.relu``, ``jnp.maximum(x, 0)``)
* ``argmax(x)`` on the feature axis               -> Argmax
* ``lax.conv_general_dilated(x, W)`` (+ ``b``)    -> Conv2D / Conv1D (any layout, e.g. NCHW/OIHW or flax's
  NHWC/HWIO; symmetric padding, no dilation or groups)
* ``reduce_window_max`` / ``reduce_window_sum`` followed by ``/ window size`` -> MaxPool / AvgPool (no padding)
* ``x.reshape(N, C, H, W)`` of the input row      -> its image shape; ``y.reshape(N, -1)`` of a feature map -> Flatten
* type conversions / copies / no-op reshapes      -> nothing
* ``pjit``, ``custom_jvp_call``, ``custom_vjp_call``, ``closed_call``, ``remat``: interpreted
  recursively, so ``jax.jit``-wrapped helpers and ``jax.nn`` functions work.

Anything else that touches the activation raises :class:`UnsupportedLayer` naming the
primitive. Flax/Equinox models work the same way when written as ``f(params, x)``
(e.g. ``lambda p, x: module.apply(p, x)``) as long as they only use these primitives.

An image activation knows which of its axes is the batch (the first), the channels and the spatial axes (from the
convolution's dimension numbers). The graph is channels-first (C, H, W), so a channels-last feature map that is
flattened gets the next Dense layer's columns reordered (as for Keras), and the input row, which is the image in the
function's own layout, must already be in channels-first order (one channel, or NCHW).
"""

from __future__ import annotations

import numpy as np

from .graph import Argmax, AvgPool, Conv1D, Conv2D, Dense, Flatten, MaxPool, ModelGraph, ReLU, UnsupportedLayer

_CALLS = ("pjit", "jit", "closed_call", "core_call", "custom_jvp_call", "custom_vjp_call", "custom_vjp_call_jaxpr",
          "remat", "checkpoint", "remat2", "custom_lin")
_PASS = ("convert_element_type", "copy", "copy_p", "optimization_barrier", "stop_gradient")


class _Act:
    """The activation: `version` = number of layers before it; `shape` with the batch axis first for an image;
    `axes` = (channel axis, spatial axes...) of an image once a convolution named them, `image` for an image whose
    axes are not named yet (the reshaped input row)."""
    __slots__ = ("version", "shape", "axes", "image")

    def __init__(self, version, shape, axes=None, image=False):
        self.version = version
        self.shape = tuple(shape)
        self.axes = None if axes is None else tuple(axes)
        self.image = image or axes is not None

    def like(self, version, shape):
        return _Act(version, shape, self.axes, self.image)

    def chw(self):
        """(channels, height, width) of one example, a 1-D map as height 1."""
        c, *s = (self.shape[a] for a in self.axes)
        return (c, 1, s[0]) if len(s) == 1 else (c, *s)

    def chw_order(self):
        """For each value of the example in the array's own (row-major) order, its index in (C, H, W) order."""
        idx = np.arange(int(np.prod(self.chw()))).reshape([self.shape[a] for a in self.axes])
        return np.transpose(idx, np.argsort(self.axes)).reshape(-1)


def _sub_jaxpr(eqn):
    """(jaxpr, consts) of a call-like equation."""
    for key in ("jaxpr", "call_jaxpr", "fun_jaxpr"):
        j = eqn.params.get(key)
        if j is None:
            continue
        if hasattr(j, "jaxpr") and hasattr(j, "consts"):      # ClosedJaxpr
            return j.jaxpr, list(j.consts)
        if hasattr(j, "eqns"):                                  # open Jaxpr
            return j, []
    raise UnsupportedLayer(f"cannot look inside JAX primitive {eqn.primitive.name}")


class _Interpreter:
    def __init__(self):
        self.layers: list = []
        self.in_shape = None          # (C, H, W) of an image input, from the first convolution
        self.reorder = None           # (C, H, W) index of each column of the next Dense (a channels-last Flatten)
        self.sum_pool = 0             # window size of a reduce_window_sum still waiting for its division

    def latest(self, v: _Act, prim: str):
        if v.version != len(self.layers):
            raise UnsupportedLayer(f"{prim}: an earlier activation is reused after a later layer: only straight "
                                   "chains of layers (no branches or skip connections) are supported")

    def out_act(self, eqn, like=None):
        shape = eqn.outvars[0].aval.shape
        return _Act(len(self.layers), shape) if like is None else like.like(len(self.layers), shape)

    def run(self, jaxpr, consts, args):
        env = {}

        def read(v):
            if type(v).__name__ == "Literal":                     # constants inlined in the jaxpr (unhashable)
                return np.asarray(v.val)
            if v in env:
                return env[v]
            raise UnsupportedLayer(f"unbound JAX variable {v}")

        for var, val in zip(jaxpr.constvars, consts):
            env[var] = np.asarray(val)
        for var, val in zip(jaxpr.invars, args):
            env[var] = val
        for eqn in jaxpr.eqns:
            vals = [read(v) for v in eqn.invars]
            outs = self.eqn(eqn, vals)
            for var, val in zip(eqn.outvars, outs):
                env[var] = val
        return [read(v) for v in jaxpr.outvars]

    def eqn(self, eqn, vals):
        prim = eqn.primitive.name
        acts = [v for v in vals if isinstance(v, _Act)]
        if prim in _CALLS:
            jaxpr, consts = _sub_jaxpr(eqn)
            return self.run(jaxpr, consts, vals)
        if not acts:                                              # constant folding with JAX itself
            import jax.numpy as jnp

            out = eqn.primitive.bind(*[jnp.asarray(v) for v in vals], **eqn.params)   # first-order primitives
            outs = out if eqn.primitive.multiple_results else [out]
            return [np.asarray(o) for o in outs]
        for a in acts:
            self.latest(a, prim)
        if self.sum_pool and prim not in ("div", "mul"):
            raise UnsupportedLayer("reduce_window_sum: only average pooling (the window sum divided by its size) is "
                                   "supported")
        if len(eqn.outvars) != 1:
            raise UnsupportedLayer(f"JAX primitive {prim} with several results is not supported on the activation")
        if prim == "dot_general":
            return [self.dot(eqn, vals)]
        if prim in ("add", "add_any", "sub"):
            return [self.bias(eqn, vals, prim)]
        if prim in ("div", "mul") and self.sum_pool:
            return [self.average(eqn, vals, prim)]
        if prim == "max":
            other = [v for v in vals if not isinstance(v, _Act)]
            if len(acts) != 1 or len(other) != 1 or np.any(np.asarray(other[0]) != 0):
                raise UnsupportedLayer("max(): only max(x, 0) (ReLU) is supported on the activation")
            self.layers.append(ReLU())
            return [self.out_act(eqn, acts[0])]
        if prim == "argmax":
            axes = eqn.params.get("axes", ())
            if acts[0].image or tuple(axes) != (len(acts[0].shape) - 1,):
                raise UnsupportedLayer("argmax must run over the feature (last) axis of a vector")
            self.layers.append(Argmax())
            return [self.out_act(eqn)]
        if prim in _PASS:
            return [acts[0].like(acts[0].version, eqn.outvars[0].aval.shape)]
        if prim == "conv_general_dilated":
            return [self.conv(eqn, vals)]
        if prim in ("reduce_window_max", "reduce_window_sum"):
            return [self.pool(eqn, acts[0], prim)]
        if prim in ("reshape", "squeeze", "expand_dims", "broadcast_in_dim"):
            return [self.reshape(eqn, acts[0], prim)]
        raise UnsupportedLayer(f"JAX primitive {prim!r} is not supported on the activation (supported: x @ W, + b, "
                               "jax.nn.relu / max(x, 0), argmax, lax.conv_general_dilated, max/average pooling "
                               "by reduce_window)")

    def reshape(self, eqn, act, prim):
        shape = tuple(eqn.outvars[0].aval.shape)
        size = int(np.prod(shape))
        if size != int(np.prod(act.shape)):
            raise UnsupportedLayer(f"{prim}: changes the number of values")
        if act.image:
            if act.axes is None or prim != "reshape" or shape[-1] != size // act.shape[0] or len(shape) > 2:
                raise UnsupportedLayer(f"{prim}: a feature map can only be flattened (y.reshape(N, -1)) after a "
                                       "convolution or pooling")
            order = act.chw_order()
            self.reorder = None if np.array_equal(order, np.arange(len(order))) else order
            self.layers.append(Flatten())
            return _Act(len(self.layers), shape)
        if prim == "reshape" and len(shape) in (3, 4) and not self.layers and act.version == 0:
            return _Act(0, shape, image=True)          # the input row as an image; its axes come with the first conv
        if len(shape) > 2 or (shape[-1:] != act.shape[-1:]):
            raise UnsupportedLayer(f"{prim}: only no-op reshapes of the feature vector, a reshape of the input row to "
                                   "an image (N, C, H, W) / (N, C, L) and the flattening of a feature map are supported")
        return _Act(act.version, shape)

    def named(self, act, axes, prim):
        """The image `act` seen with channel/spatial `axes` (batch first): name them, or check they match."""
        if not act.image:
            raise UnsupportedLayer(f"{prim} needs an image: reshape the input row first (x.reshape(N, C, H, W))")
        if act.axes is None:
            act = _Act(act.version, act.shape, axes)
            order = act.chw_order()
            if not np.array_equal(order, np.arange(len(order))):
                raise UnsupportedLayer(f"{prim}: an input image with several channels must be channels-first (the "
                                       "hardware input row is in (C, H, W) order); transpose the data, not the model")
            self.in_shape = act.chw()
        elif act.axes != tuple(axes):
            raise UnsupportedLayer(f"{prim}: the layout of the feature map changes between layers ({act.axes} -> "
                                   f"{tuple(axes)})")
        return act

    def conv(self, eqn, vals):
        x, w = vals[0], vals[1]
        if not isinstance(x, _Act) or isinstance(w, _Act):
            raise UnsupportedLayer("conv_general_dilated: the input must be the activation and the kernel a parameter")
        p = eqn.params
        lhs, rhs, out = p["dimension_numbers"]
        if lhs[0] != 0 or out[0] != 0:
            raise UnsupportedLayer("conv_general_dilated: the batch must be the first axis")
        if len(lhs) not in (3, 4):
            raise UnsupportedLayer(f"conv_general_dilated: only 1-D and 2-D convolutions are supported ({len(lhs) - 2}-D)")
        if any(d != 1 for d in (*p["lhs_dilation"], *p["rhs_dilation"])) or p["feature_group_count"] != 1 \
                or p["batch_group_count"] != 1:
            raise UnsupportedLayer("conv_general_dilated: dilation and groups are not supported")
        pads = [tuple(int(v) for v in q) for q in p["padding"]]
        if any(a != b for a, b in pads):
            raise UnsupportedLayer(f"conv_general_dilated: only symmetric padding is supported ({pads})")
        x = self.named(x, lhs[1:], "conv_general_dilated")
        weight = np.transpose(np.asarray(w, dtype=np.float64), rhs)          # (out, in, spatial...) like OIHW
        stride, pad = tuple(p["window_strides"]), tuple(a for a, _ in pads)
        self.layers.append(Conv2D(weight, None, stride, pad) if len(lhs) == 4 else
                           Conv1D(weight, None, stride[0], pad[0]))
        return _Act(len(self.layers), eqn.outvars[0].aval.shape, out[1:])

    def pool(self, eqn, act, prim):
        p = eqn.params
        if act.axes is None:
            raise UnsupportedLayer(f"{prim}: pooling is only supported after a convolution")
        c, *spatial = act.axes
        win, stride = p["window_dimensions"], p["window_strides"]
        if win[0] != 1 or win[c] != 1 or stride[0] != 1 or stride[c] != 1:
            raise UnsupportedLayer(f"{prim}: the window must only cover the spatial axes")
        if any(q != (0, 0) for q in map(tuple, p["padding"])) or any(d != 1 for d in (*p["base_dilation"],
                                                                                         *p["window_dilation"])):
            raise UnsupportedLayer(f"{prim}: padding and dilation are not supported")
        size, step = tuple(win[a] for a in spatial), tuple(stride[a] for a in spatial)
        size, step = (size, step) if len(spatial) == 2 else ((1, *size), (1, *step))
        self.layers.append((MaxPool if prim == "reduce_window_max" else AvgPool)(size, step))
        if prim == "reduce_window_sum":
            self.sum_pool = int(np.prod(size))
        return self.out_act(eqn, act)

    def average(self, eqn, vals, prim):
        """The division of a window sum by its size: the AvgPool already in the graph."""
        act, c = vals
        if not isinstance(act, _Act) or isinstance(c, _Act) or np.asarray(c).size != 1:
            raise UnsupportedLayer(f"{prim}: a window sum must be divided by a constant")
        k = float(np.asarray(c)) if prim == "div" else 1.0 / float(np.asarray(c))
        if not np.isclose(k, self.sum_pool):
            raise UnsupportedLayer(f"reduce_window_sum: divided by {k:g}, not by the window size {self.sum_pool} "
                                   "(only average pooling is supported)")
        self.sum_pool = 0
        return act.like(act.version, eqn.outvars[0].aval.shape)

    def dot(self, eqn, vals):
        (lc, rc), (lb, rb) = eqn.params["dimension_numbers"]
        if lb or rb:
            raise UnsupportedLayer("dot_general with batch dimensions is not supported")
        a, b = vals
        lc, rc = tuple(lc), tuple(rc)
        if any(isinstance(v, _Act) and v.image for v in vals):
            raise UnsupportedLayer("dot_general on a feature map: flatten it first (y.reshape(N, -1))")
        if isinstance(a, _Act) and not isinstance(b, _Act):
            w = np.asarray(b, dtype=np.float64)
            if w.ndim != 2 or lc != (len(a.shape) - 1,):
                raise UnsupportedLayer("dot_general: expected x @ W with a 2-D W")
            weight = w.T if rc == (0,) else w                     # x @ W  or  x @ W.T
        elif isinstance(b, _Act) and not isinstance(a, _Act):
            w = np.asarray(a, dtype=np.float64)
            if w.ndim != 2 or len(b.shape) != 1 or rc != (0,):
                raise UnsupportedLayer("dot_general: W @ x is only supported for a 1-D x")
            weight = w if lc == (1,) else w.T                     # W @ x  or  W.T @ x
        else:
            raise UnsupportedLayer("dot_general: exactly one side must be a parameter")
        if self.reorder is not None:                              # columns from the array's order to (C, H, W)
            cols = np.empty_like(weight)
            cols[:, self.reorder] = weight
            weight, self.reorder = cols, None
        self.layers.append(Dense(weight))
        return self.out_act(eqn)

    def bias(self, eqn, vals, prim):
        acts = [v for v in vals if isinstance(v, _Act)]
        consts = [v for v in vals if not isinstance(v, _Act)]
        if len(acts) != 1 or len(consts) != 1:
            raise UnsupportedLayer(f"{prim}: only activation + constant bias is supported")
        if prim == "sub" and not isinstance(vals[0], _Act):
            raise UnsupportedLayer("sub: only x - b is supported")
        act = acts[0]
        last = self.layers[-1] if self.layers else None
        if not isinstance(last, (Dense, Conv2D)):
            raise UnsupportedLayer(f"{prim}: a bias must directly follow x @ W or a convolution")
        feature = act.axes[0] if act.axes else len(act.shape) - 1     # one value per output feature / channel
        c = np.moveaxis(np.broadcast_to(np.asarray(consts[0], dtype=np.float64), act.shape), feature, -1)
        c = c.reshape(-1, act.shape[feature])
        if not np.all(c == c[0]):
            raise UnsupportedLayer(f"{prim}: the bias must be the same for every example (and every position of "
                                   "a feature map)")
        last.bias = last.bias + (-c[0] if prim == "sub" else c[0])
        return self.out_act(eqn, act)


def graph_from_jax(fn, params, example_x) -> ModelGraph:
    """Trace ``fn(params, x)`` with ``example_x`` of shape (in,) or (N, in)."""
    import jax

    example_x = np.asarray(example_x, dtype=np.float32)
    if example_x.ndim not in (1, 2, 3, 4):
        raise UnsupportedLayer(f"example shape {example_x.shape}: expected (in,), (N, in) or a batch of images "
                               "(N, C, H, W) / (N, C, L) in the function's own layout")
    closed = jax.make_jaxpr(fn)(params, example_x)
    leaves = jax.tree_util.tree_leaves(params)
    jaxpr = closed.jaxpr
    if len(jaxpr.invars) != len(leaves) + 1:
        raise UnsupportedLayer("fn must have the signature f(params, x) with x a single array")
    interp = _Interpreter()
    args = [np.asarray(l) for l in leaves] + [_Act(0, example_x.shape, image=example_x.ndim > 2)]
    outs = interp.run(jaxpr, list(closed.consts), args)
    if len(outs) != 1 or not isinstance(outs[0], _Act) or outs[0].image or interp.sum_pool:
        raise UnsupportedLayer("fn must return exactly one vector computed from x")
    interp.latest(outs[0], "output")
    n_in = int(np.prod(example_x.shape[1:])) if example_x.ndim > 2 else int(example_x.shape[-1])
    return ModelGraph(interp.layers, n_in, source="JAX", in_shape=interp.in_shape)
