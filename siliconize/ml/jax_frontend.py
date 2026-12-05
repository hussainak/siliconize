# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""JAX -> ModelGraph, by interpreting the jaxpr of a pure function ``f(params, x)``.

``jax.make_jaxpr`` turns the function into primitives; this module runs a small abstract
interpreter over them. Every value is either *constant* (derived only from ``params`` and
literals; evaluated with NumPy/JAX) or the *activation* (derived from ``x``). Primitives on
the activation map to layers:

* ``dot_general(x, W)`` / ``dot_general(W, x)``  -> Dense (``x @ W``, ``W @ x``, ``x @ W.T``)
* ``add(x, b)`` / ``sub(x, b)`` right after it   -> the Dense bias (``x + c``, ``x - c``, ``x * c``, ``x / c`` with a constant array ``c`` -> Add / Mul with a
  constant; ``x + y``, ``x * y`` of two activations -> Add / Mul)
* ``jax.nn.softmax(x)`` on the feature axis       -> Softmax (recognized by its primitives; a hand-written softmax is
  refused like any other primitive). LayerNorm/BatchNorm written in JAX are not recognized (no single primitive).
* any other elementwise computation on one activation (``jnp.tanh``, ``jax.nn.sigmoid`` / ``gelu`` / ``silu`` /
  ``elu`` / ``leaky_relu`` / ``relu6`` / ``hard_swish``, ``jnp.exp``, ``jnp.clip``, ``x * 2``, ...  built from the
  primitives in ``_ELEMENTWISE`` and scalar constants) -> one :class:`Activation`, a 256-entry int8 lookup table of
  the whole function
* ``dot_general`` of two activations (``q @ k.T``, batched, the batch axes anywhere: Flax's ``bqhd,bkhd->bhqk``)  -> MatMul
  (Transpose layers put the batch axes first); ``dot_general`` with a parameter that has several output or contracted axes
  (``DenseGeneral``: ``btd,dhk->bthk``) -> Reshape, Dense, Reshape
* ``jnp.where(constant mask, scores, -large)`` (``select_n``) -> an additive mask, folded into the Softmax; a positive scalar
  scale of the scores (a MatMul output) or of the queries (a Dense output) is folded into the MatMul / the Dense
  (``jax.nn.dot_product_attention`` is not read: its 5-D grouped ``dot_general`` is refused)
* ``transpose``, ``reshape``, ``concatenate``, ``slice``, ``split``  -> Transpose, Reshape / Flatten, Concat, Slice
* ``table[ids]`` / ``jnp.take`` of integer token ids (the example input is then an integer array) -> Gather
* ``max(x, 0)``                                   -> ReLU (``jax.nn.relu``, ``jnp.maximum(x, 0)``)
* ``argmax(x)`` on the feature axis               -> Argmax
* ``lax.conv_general_dilated(x, W)`` (+ ``b``)    -> Conv2D / Conv1D (any layout, e.g. NCHW/OIHW or flax's
  NHWC/HWIO; symmetric padding, ``feature_group_count``, ``rhs_dilation``)
* ``reduce_window_max`` / ``reduce_window_sum`` followed by ``/ window size`` -> MaxPool / AvgPool (no padding)
* ``x.reshape(N, C, H, W)`` of the input row      -> its image shape; ``y.reshape(N, -1)`` of a feature map -> Flatten
* type conversions / copies / no-op reshapes      -> nothing
* ``pjit``, ``custom_jvp_call``, ``custom_vjp_call``, ``closed_call``, ``remat``: interpreted
  recursively, so ``jax.jit``-wrapped helpers and ``jax.nn`` functions work.

A value may be used several times (a residual connection). Anything else that touches the activation raises
:class:`UnsupportedLayer` naming the primitive. Flax/Equinox models work the same way when written as ``f(params, x)``
(e.g. ``lambda p, x: module.apply(p, x)``) as long as they only use these primitives.

An image activation knows which of its axes is the batch (the first), the channels and the spatial axes (from the
convolution's dimension numbers). The graph is channels-first (C, H, W), so a channels-last feature map that is
flattened gets the next Dense layer's columns reordered (as for Keras), and the input row, which is the image in the
function's own layout, must already be in channels-first order (one channel, or NCHW).
"""

from __future__ import annotations

import numpy as np

from .graph import (Activation, Add, Argmax, AvgPool, Concat, Conv1D, Conv2D, Dense, Flatten, Gather, Identity, MatMul, MaxPool,
                    ModelGraph, Mul, ReLU, Reshape, Slice, Softmax, Transpose, UnsupportedLayer, fold_bias_after_reshape, mask_from_additive)

_CALLS = ("pjit", "jit", "closed_call", "core_call", "custom_jvp_call", "custom_vjp_call", "custom_vjp_call_jaxpr",
          "remat", "checkpoint", "remat2", "custom_lin")
_SOFTMAX_PRIMS = {"reduce_max", "max", "stop_gradient", "broadcast_in_dim", "sub", "exp", "reduce_sum", "div"}
_PASS = ("convert_element_type", "copy", "copy_p", "optimization_barrier", "stop_gradient")


_ELEMENTWISE = frozenset((
    "neg", "add", "add_any", "sub", "mul", "div", "max", "min", "abs", "sign", "exp", "expm1", "log", "log1p", "tanh",
    "logistic", "erf", "erfc", "sqrt", "rsqrt", "pow", "integer_pow", "square", "sin", "cos", "atan", "sinh", "cosh",
    "ge", "gt", "le", "lt", "eq", "ne", "select_n", "and", "or", "not", "convert_element_type", "copy", "copy_p"))


class _Act:
    """The activation: `version` = number of layers before it; `shape` with the batch axis first for an image;
    `axes` = (channel axis, spatial axes...) of an image once a convolution named them, `image` for an image whose
    axes are not named yet (the reshaped input row)."""
    __slots__ = ("version", "shape", "axes", "image", "ids", "batched")

    def __init__(self, version, shape, axes=None, image=False, ids=False, batched=True):
        self.version = version          # the tensor number in the graph (0 = the input, k = the output of layer k - 1)
        self.shape = tuple(shape)
        self.axes = None if axes is None else tuple(axes)
        self.image = image or axes is not None
        self.ids = ids                  # integer token ids
        self.batched = batched          # the first axis is the example's batch axis (of 1), which graph tensors lack

    @property
    def off(self) -> int:
        return 1 if self.batched else 0

    def like(self, version, shape):
        return _Act(version, shape, self.axes, self.image, self.ids, self.batched)

    def chw(self):
        """(channels, height, width) of one example, a 1-D map as height 1."""
        c, *s = (self.shape[a] for a in self.axes)
        return (c, 1, s[0]) if len(s) == 1 else (c, *s)

    def chw_order(self):
        """For each value of the example in the array's own (row-major) order, its index in (C, H, W) order."""
        idx = np.arange(int(np.prod(self.chw()))).reshape([self.shape[a] for a in self.axes])
        return np.transpose(idx, np.argsort(self.axes)).reshape(-1)


def _per_example(fn, shape):
    """``fn`` was traced on arrays of ``shape``; apply it (jitted) to any number of values, ``size`` at a time."""
    import jax
    import jax.numpy as jnp

    jitted, size = jax.jit(fn), int(np.prod(shape))

    def apply(x):
        flat = np.asarray(x, dtype=np.float32).reshape(-1)
        padded = np.pad(flat, (0, -len(flat) % size)).reshape(-1, *shape)
        out = np.concatenate([np.asarray(jitted(jnp.asarray(c))).reshape(-1) for c in padded])
        return out[:len(flat)].reshape(np.shape(x))
    return apply


class _Elem(_Act):
    """The activation after elementwise primitives that are not a layer (yet): ``fn`` maps the activation at
    ``version`` to this value. It becomes one Activation layer when something else (or the output) consumes it."""
    __slots__ = ("fn", "settled")

    def __init__(self, base, shape, fn):
        super().__init__(base.version, shape, base.axes, base.image, base.ids, base.batched)
        self.fn, self.settled = fn, None


class _Mark:
    """The ``ids < 0`` / ``ids + size`` halves of the index normalization that ``table[ids]`` adds before a gather."""
    __slots__ = ("kind", "act")

    def __init__(self, kind, act):
        self.kind, self.act = kind, act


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
        self.uses = {}                # variable -> number of reads in the jaxpr being interpreted
        self.plain_input = {}         # id(image input) -> the same input as a plain tensor (after a Reshape layer)

    def push(self, layer, *acts):
        """Append a layer reading the activations ``acts``."""
        srcs = tuple(a.version for a in acts)
        layer.src = None if srcs == (len(self.layers),) else srcs
        self.layers.append(layer)

    def per_example(self, act):
        return act.shape[act.off:]

    def axis(self, prim, axis, act):
        """An axis of an activation as an axis of the graph tensor (which has no batch axis)."""
        if axis < act.off:
            raise UnsupportedLayer(f"{prim}: the batch axis cannot be changed")
        return axis - act.off

    def plain(self, act):
        """An image-shaped input that no convolution named, as an ordinary tensor of its shape (a Reshape layer)."""
        if id(act) not in self.plain_input:
            self.push(Reshape(self.per_example(act)), act)
            self.plain_input[id(act)] = _Act(len(self.layers), act.shape)
        return self.plain_input[id(act)]

    def settle(self, v):
        """An ordinary activation for ``v``: a pending elementwise function becomes a layer (once)."""
        if not isinstance(v, _Elem):
            return v
        if v.settled is None:
            self.push(Activation("elementwise", fn=_per_example(v.fn, v.shape)), v)
            v.settled = _Act(len(self.layers), v.shape, v.axes, v.image, v.ids, v.batched)
        return v.settled

    def elementwise(self, eqn, vals):
        """Compose the primitive onto the pending function of the activation (constants are folded in)."""
        fns = [(v.fn if isinstance(v, _Elem) else (lambda x: x)) if isinstance(v, _Act) else (lambda x, c=v: c)
               for v in vals]
        base = next(v for v in vals if isinstance(v, _Act))
        prim, params = eqn.primitive, eqn.params
        dtypes = [v.aval.dtype for v in eqn.invars]

        def fn(x):
            import jax.numpy as jnp

            return prim.bind(*[jnp.asarray(f(x), dtype=t) for f, t in zip(fns, dtypes)], **params)
        return _Elem(base, eqn.outvars[0].aval.shape, fn)

    @staticmethod
    def composable(vals):
        """Can the primitive join the pending elementwise function: one base tensor, uniform constants?"""
        acts = [v for v in vals if isinstance(v, _Act)]
        return len({a.version for a in acts}) == 1 and all(np.size(v) == 1 or np.all(np.asarray(v) == np.asarray(v).flat[0])
                                                  for v in vals if not isinstance(v, _Act))

    def out_act(self, eqn, like=None):
        shape = eqn.outvars[0].aval.shape
        return _Act(len(self.layers), shape) if like is None else like.like(len(self.layers), shape)

    def run(self, jaxpr, consts, args, outer_uses=()):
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
        outer = self.uses
        self.uses = {}
        for var in [v for e in jaxpr.eqns for v in e.invars] + list(jaxpr.outvars):
            if type(var).__name__ == "Literal":
                continue
            self.uses[var] = self.uses.get(var, 0) + 1
        for var, n in zip(jaxpr.invars, outer_uses):                # a caller that reads the argument again
            self.uses[var] = self.uses.get(var, 0) + max(n - 1, 0)
        for eqn in jaxpr.eqns:
            vals = [read(v) for v in eqn.invars]
            outs = self.eqn(eqn, vals)
            for var, val in zip(eqn.outvars, outs):
                env[var] = val
        self.uses = outer
        return [read(v) for v in jaxpr.outvars]

    def eqn(self, eqn, vals):
        prim = eqn.primitive.name
        acts = [v for v in vals if isinstance(v, _Act)]
        if prim in _CALLS:
            jaxpr, consts = _sub_jaxpr(eqn)
            if self.is_softmax(jaxpr, vals):
                self.push(Softmax(), self.settle(acts[0]))
                return [self.out_act(eqn)]
            return self.run(jaxpr, consts, vals, [0 if type(v).__name__ == "Literal" else self.uses.get(v, 0)
                                                     for v in eqn.invars])
        if any(isinstance(v, _Mark) for v in vals) or (acts and acts[0].ids and prim != "gather"):
            return [self.index_math(eqn, vals, prim)]
        if acts and prim != "conv_general_dilated" and prim not in _PASS:        # an unnamed image is a plain tensor
            vals = [self.plain(v) if isinstance(v, _Act) and v.image and v.axes is None else v for v in vals]
            acts = [v for v in vals if isinstance(v, _Act)]
        if not acts:                                              # constant folding with JAX itself
            import jax.numpy as jnp

            out = eqn.primitive.bind(*[jnp.asarray(v) for v in vals], **eqn.params)   # first-order primitives
            outs = out if eqn.primitive.multiple_results else [out]
            return [np.asarray(o) for o in outs]
        if self.sum_pool and prim not in ("div", "mul"):
            raise UnsupportedLayer("reduce_window_sum: only average pooling (the window sum divided by its size) is "
                                   "supported")
        if prim == "split":
            return self.split(eqn, acts[0])
        if len(eqn.outvars) != 1:
            raise UnsupportedLayer(f"JAX primitive {prim} with several results is not supported on the activation")
        if prim == "select_n" and not isinstance(vals[0], (_Act, _Elem)):     # a constant condition: an attention mask
            return [self.mask(eqn, vals)]
        scaled = self.scale_scores(eqn, vals, prim)
        if scaled is not None:
            return [scaled]
        if any(isinstance(a, _Elem) for a in acts):              # a pending elementwise function
            if prim in _ELEMENTWISE and self.composable(vals):
                return [self.elementwise(eqn, vals)]
            vals = [self.settle(v) for v in vals]
            acts = [v for v in vals if isinstance(v, _Act)]
        if prim == "dot_general":
            return [self.dot(eqn, vals)]
        if prim in ("div", "mul") and self.sum_pool:
            return [self.average(eqn, vals, prim)]
        if prim == "max":
            other = [v for v in vals if not isinstance(v, _Act)]
            if len(acts) == 1 and len(other) == 1 and not np.any(np.asarray(other[0]) != 0):
                self.push(ReLU(), acts[0])
                return [self.out_act(eqn, acts[0])]
        if prim in ("add", "add_any", "sub"):
            folded = self.fold_bias(eqn, vals, prim)
            if folded is not None:
                return [folded]
        if prim == "argmax":
            axes = eqn.params.get("axes", ())
            if acts[0].image or tuple(axes) != (len(acts[0].shape) - 1,):
                raise UnsupportedLayer("argmax must run over the feature (last) axis of a vector")
            self.push(Argmax(), acts[0])
            return [self.out_act(eqn)]
        if prim in _PASS:
            return [acts[0].like(acts[0].version, eqn.outvars[0].aval.shape)]
        if prim in _ELEMENTWISE and self.composable(vals):
            return [self.elementwise(eqn, vals)]
        if prim == "conv_general_dilated":
            return [self.conv(eqn, vals)]
        if prim in ("reduce_window_max", "reduce_window_sum"):
            return [self.pool(eqn, acts[0], prim)]
        if prim in ("reshape", "squeeze", "expand_dims", "broadcast_in_dim"):
            return [self.reshape(eqn, acts[0], prim)]
        if prim == "transpose":
            perm = tuple(eqn.params["permutation"])
            if acts[0].batched and perm[0] != 0:
                raise UnsupportedLayer("transpose: the batch axis (the first) cannot be moved")
            self.push(Transpose([p - acts[0].off for p in perm[acts[0].off:]]), acts[0])
            return [self.out_act(eqn, acts[0])]
        if prim == "concatenate":
            if len(acts) != len(vals):
                raise UnsupportedLayer("concatenate: every operand must be an activation")
            self.push(Concat(self.axis(prim, eqn.params["dimension"], acts[0])), *acts)
            return [self.out_act(eqn, acts[0])]
        if prim == "slice":
            return [self.slice(eqn, acts[0])]
        if prim == "gather":
            return [self.gather(eqn, vals)]
        if prim in ("add", "add_any", "sub", "mul", "div"):
            return [self.arithmetic(eqn, vals, prim)]
        raise UnsupportedLayer(f"JAX primitive {prim!r} is not supported on the activation (supported: x @ W, + b, "
                               "x + y, x * y, x @ y, jax.nn.relu / max(x, 0), argmax, lax.conv_general_dilated, "
                               "max/average pooling by reduce_window, transpose, reshape, concatenate, slice, split, "
                               "table[ids])")

    @staticmethod
    def is_softmax(jaxpr, vals):
        """Is this call ``jax.nn.softmax`` of the activation over its last axis (a vector)?"""
        names = [e.primitive.name for e in jaxpr.eqns]
        if len(vals) != 1 or not isinstance(vals[0], _Act) or vals[0].image or not _SOFTMAX_PRIMS.issuperset(names) \
                or not {"reduce_max", "exp", "reduce_sum", "div"}.issubset(names):
            return False
        last = len(vals[0].shape) - 1
        return all(tuple(e.params["axes"]) == (last,) for e in jaxpr.eqns if e.primitive.name.startswith("reduce_"))

    def index_math(self, eqn, vals, prim):
        """Integer token ids pass through the normalization of negative indices that ``table[ids]`` puts before
        a gather (``select_n(ids < 0, ids, ids + size)``): ids are never negative."""
        acts = [v for v in vals if isinstance(v, _Act)]
        marks = [v for v in vals if isinstance(v, _Mark)]
        consts = [v for v in vals if not isinstance(v, (_Act, _Mark))]
        shape = eqn.outvars[0].aval.shape
        if prim == "lt" and len(acts) == 1 and len(consts) == 1 and not np.any(consts[0]):
            return _Mark("negative", acts[0])
        if prim == "add" and len(acts) == 1 and len(consts) == 1:
            return _Mark("shifted", acts[0])
        if prim == "select_n" and sorted(m.kind for m in marks) == ["negative", "shifted"] and len(acts) == 1:
            return acts[0].like(acts[0].version, shape)       # select_n(ids < 0, ids, ids + size)
        if prim in ("convert_element_type", "broadcast_in_dim", "reshape", "squeeze", "expand_dims") and len(acts) == 1:
            return acts[0].like(acts[0].version, shape)
        raise UnsupportedLayer(f"JAX primitive {prim!r} on integer token ids is not supported (ids may only index an "
                               "embedding table: table[ids])")

    def gather(self, eqn, vals):
        """``table[ids]``: a constant (vocabulary, features) table indexed by the integer model input."""
        table, ids = vals[0], vals[1]
        dn = eqn.params["dimension_numbers"]
        if isinstance(table, _Act) or not isinstance(ids, _Act) or not ids.ids or np.ndim(table) != 2 \
                or tuple(dn.collapsed_slice_dims) != (0,) or tuple(dn.start_index_map) != (0,) \
                or tuple(dn.offset_dims) != (len(eqn.outvars[0].aval.shape) - 1,) or dn.operand_batching_dims:
            raise UnsupportedLayer("gather: only a constant 2-D table indexed by the integer model input "
                                   "(an embedding, table[ids]) is supported")
        self.push(Gather(np.asarray(table, dtype=np.float64)), ids)
        return _Act(len(self.layers), eqn.outvars[0].aval.shape, batched=ids.batched)

    def slice(self, eqn, act):
        """``x[:, a:b]``: one Slice per cut axis (the batch axis stays whole)."""
        p = eqn.params
        strides = p.get("strides") or (1,) * len(act.shape)
        if any(t != 1 for t in strides):
            raise UnsupportedLayer("slice: only step 1 is supported")
        cut = [(a, lo, hi) for a, (lo, hi, n) in enumerate(zip(p["start_indices"], p["limit_indices"], act.shape))
               if (lo, hi) != (0, n)]
        out, cur = act, act
        for a, lo, hi in cut:
            self.push(Slice(self.axis("slice", a, act), lo, hi), cur)
            shape = tuple(hi - lo if k == a else n for k, n in enumerate(cur.shape))
            out = cur = cur.like(len(self.layers), shape)
        return out

    def split(self, eqn, act):
        """``jnp.split``: one Slice per part."""
        axis, parts, start = self.axis("split", eqn.params["axis"], act), [], 0
        for size, var in zip(eqn.params["sizes"], eqn.outvars):
            self.push(Slice(axis, start, start + size), act)
            parts.append(act.like(len(self.layers), var.aval.shape))
            start += size
        return parts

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
            self.push(Flatten(), act)
            return _Act(len(self.layers), shape)
        if prim == "reshape" and len(shape) in (3, 4) and not self.layers and act.version == 0:
            return _Act(0, shape, image=True)          # the input row as an image; its axes come with the first conv
        if act.batched and act.shape[0] == 1 and shape == act.shape[1:]:      # the batch axis (of 1) dropped
            return _Act(act.version, shape, batched=False)
        if not act.batched and shape == (1, *act.shape):                      # ... and added again
            return _Act(act.version, shape)
        if len(shape) <= 2 and shape[-1:] == act.shape[-1:]:
            return act.like(act.version, shape)                              # no-op
        if not act.batched or shape[0] != act.shape[0] or act.shape[0] != 1:
            raise UnsupportedLayer(f"{prim}: a reshape must keep the batch axis (of 1) first")
        self.push(Identity(flatten=True) if len(shape) == 2 else Reshape(shape[1:]), act)
        return _Act(len(self.layers), shape)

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
        if any(d != 1 for d in p["lhs_dilation"]):
            raise UnsupportedLayer("conv_general_dilated: input (lhs) dilation is not supported")
        if p["batch_group_count"] != 1:
            raise UnsupportedLayer("conv_general_dilated: batch groups are not supported")
        pads = [tuple(int(v) for v in q) for q in p["padding"]]
        if any(a != b for a, b in pads):
            raise UnsupportedLayer(f"conv_general_dilated: only symmetric padding is supported ({pads})")
        x = self.named(x, lhs[1:], "conv_general_dilated")
        weight = np.transpose(np.asarray(w, dtype=np.float64), rhs)          # (out, in, spatial...) like OIHW
        stride, pad = tuple(p["window_strides"]), tuple(a for a, _ in pads)
        groups = int(p["feature_group_count"])
        dilation = tuple(p["rhs_dilation"])
        self.push(Conv2D(weight, None, stride, pad, groups=groups, dilation=dilation) if len(lhs) == 4 else
                  Conv1D(weight, None, stride[0], pad[0], groups, dilation[0]), x)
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
        self.push((MaxPool if prim == "reduce_window_max" else AvgPool)(size, step), act)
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
        a, b = vals
        lc, rc, lb, rb = tuple(lc), tuple(rc), tuple(lb), tuple(rb)
        if any(isinstance(v, _Act) and v.image for v in vals):
            raise UnsupportedLayer("dot_general on a feature map: flatten it first (y.reshape(N, -1))")
        if isinstance(a, _Act) and isinstance(b, _Act):
            return self.matmul(eqn, a, b, lc, rc, lb, rb)
        if lb or rb:
            raise UnsupportedLayer("dot_general with batch dimensions is only supported between two activations")
        if isinstance(a, _Act) and not isinstance(b, _Act) and (np.ndim(b) > 2 or len(lc) > 1):
            return self.dense_general(eqn, a, np.asarray(b, dtype=np.float64), lc, rc)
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
        act = a if isinstance(a, _Act) else b
        self.push(Dense(weight), act)
        return self.out_act(eqn, act)

    def dense_general(self, eqn, a, w, lc, rc):
        """``x @ W`` with the last ``k`` axes of the activation contracted against the first ``k`` of a parameter ``W`` that
        may have several output axes (Flax ``DenseGeneral``: ``einsum('btd,dhk->bthk')``, the heads' output projection
        ``'bthk,hkd->btd'``): a Reshape to one feature axis if needed, a Dense, a Reshape to the output axes."""
        k, rank = len(lc), len(a.shape)
        rc, lc = (tuple(t) for t in zip(*sorted(zip(rc, lc))))              # contracted axis pairs, in W's order
        if tuple(lc) != tuple(range(rank - k, rank)) or tuple(rc) != tuple(range(k)) or a.image or rank - k < a.off:
            raise UnsupportedLayer("dot_general: expected x @ W contracting the last axes of x with the first axes of W")
        if k > 1:
            self.push(Reshape((*a.shape[a.off:rank - k], int(np.prod(a.shape[rank - k:])))), a)
            a = a.like(len(self.layers), (*a.shape[:rank - k], int(np.prod(a.shape[rank - k:]))))
        self.push(Dense(w.reshape(int(np.prod(w.shape[:k])), -1).T), a)
        out = eqn.outvars[0].aval.shape
        dense = a.like(len(self.layers), (*a.shape[:-1], int(np.prod(w.shape[k:]))))
        if len(w.shape) - k > 1:
            self.push(Reshape(out[a.off:]), dense)
            return a.like(len(self.layers), out)
        return dense

    def matmul(self, eqn, a, b, lc, rc, lb, rb):
        """``a @ b`` of two activations with one contracted axis, one free axis on each side and the batch axes ``lb`` / ``rb``
        (the example's batch axis first): (..., M, K) @ (..., K, N), ``q @ k.T``, or the heads anywhere
        (``einsum('bqhd,bkhd->bhqk')`` of Flax). Each side is transposed to (batch..., rows, K) / (batch..., K, columns) when it
        is not so already; the result is (batch..., M, N), in the order ``dot_general`` gives."""
        rank = len(a.shape)
        if len(b.shape) != rank or a.batched != b.batched or len(lc) != 1 or len(rc) != 1 or len(lb) != len(rb) \
                or rank != len(lb) + 2 or (a.batched and (lb[:1] != (0,) or rb[:1] != (0,))):
            raise UnsupportedLayer("dot_general of two activations: only one contracted and one free axis on each side, "
                                   "with matching batch axes (the example's batch axis first) is supported")
        free = lambda v, c, bt: next(d for d in range(rank) if d not in (*c, *bt))              # noqa: E731
        operands = []
        for act, perm in ((a, (*lb, free(a, lc, lb), *lc)), (b, (*rb, *rc, free(b, rc, rb)))):
            if perm != tuple(range(rank)):
                self.push(Transpose([p - act.off for p in perm[act.off:]]), act)
                act = act.like(len(self.layers), tuple(act.shape[p] for p in perm))
            operands.append(act)
        self.push(MatMul(), *operands)
        return self.out_act(eqn, a)

    def scale_scores(self, eqn, vals, prim):
        """``x * c`` / ``x / c`` with a positive scalar right after a MatMul or a Dense (a DenseGeneral's Reshape in between)
        that nothing else reads, as attention scales its scores or its queries. After a MatMul: a Mul layer, which the graph
        folds into the MatMul's requantization (:func:`graph._fuse_attention`). After a Dense: its weights and bias are
        scaled. None for anything else (the elementwise table)."""
        acts = [v for v in vals if isinstance(v, _Act)]
        consts = [v for v in vals if not isinstance(v, _Act)]
        if prim not in ("mul", "div") or len(acts) != 1 or len(consts) != 1 or np.size(consts[0]) != 1 \
                or not isinstance(acts[0], _Act) or isinstance(acts[0], _Elem) or (prim == "div" and acts[0] is not vals[0]) \
                or not self.layers or acts[0].version != len(self.layers) or float(np.ravel(consts[0])[0]) <= 0 \
                or self.uses.get(next(v for v, x in zip(eqn.invars, vals) if x is acts[0]), 0) != 1:
            return None
        c = float(np.ravel(consts[0])[0])
        factor = c if prim == "mul" else 1.0 / c
        last = self.layers[-1]
        if isinstance(last, MatMul):
            self.push(Mul(np.float64(factor)), acts[0])
            return self.out_act(eqn, acts[0])
        dense = self.layers[-2] if isinstance(last, Reshape) and len(self.layers) > 1 else last
        if not isinstance(dense, Dense):
            return None
        dense.weight, dense.bias = dense.weight * factor, dense.bias * factor
        return acts[0].like(acts[0].version, eqn.outvars[0].aval.shape)

    def mask(self, eqn, vals):
        """``jnp.where(keep, scores, -large)``: ``select_n`` of a constant condition between an activation and a constant
        becomes an additive mask (0 or the large negative number), which the graph folds into the Softmax."""
        pred, *cases = vals
        acts = [i for i, v in enumerate(cases) if isinstance(v, _Act)]
        if isinstance(pred, _Act) or len(acts) != 1 or len(cases) != 2 or any(isinstance(v, _Elem) for v in cases):
            raise UnsupportedLayer("select_n: only jnp.where(constant condition, scores, constant) is supported "
                                   "(an attention mask)")
        act, fill = cases[acts[0]], np.broadcast_to(np.asarray(cases[1 - acts[0]], dtype=np.float64), eqn.outvars[0].aval.shape)
        excluded = np.broadcast_to(np.asarray(pred) == bool(acts[0] == 0), fill.shape)       # the constant is chosen here
        c = np.where(excluded, fill, 0.0)
        if mask_from_additive(c) is None:
            raise UnsupportedLayer("select_n: the replaced scores must be a large negative number (an attention mask)")
        self.push(Add(c[0] if act.batched else c), act)
        return self.out_act(eqn, act)

    def fold_bias(self, eqn, vals, prim):
        """``x + c`` / ``x - c`` right after a Dense / Conv layer whose output nothing else reads: that layer's bias
        (the result, or None when it is not that case)."""
        acts = [v for v in vals if isinstance(v, _Act)]
        consts = [v for v in vals if not isinstance(v, _Act)]
        last = self.layers[-1] if self.layers else None
        if len(acts) != 1 or len(consts) != 1 or (prim == "sub" and not isinstance(vals[0], _Act)) \
                or not isinstance(last, (Dense, Conv2D, Reshape)) or acts[0].version != len(self.layers):
            return None
        act = acts[0]
        if self.uses.get(next(v for v, x in zip(eqn.invars, vals) if x is act), 0) != 1:
            return None
        c = np.broadcast_to(np.asarray(consts[0], dtype=np.float64), eqn.outvars[0].aval.shape)
        if isinstance(last, Reshape):                                        # the Reshape that split a DenseGeneral's features
            return self.out_act(eqn, act) if fold_bias_after_reshape(self.layers, -c if prim == "sub" else c, c.shape) else None
        feature = act.axes[0] if act.axes else len(act.shape) - 1           # one value per output feature / channel
        cols = np.moveaxis(c, feature, -1).reshape(-1, act.shape[feature])
        if not np.all(cols == cols[0]):
            return None
        last.bias = last.bias + (-cols[0] if prim == "sub" else cols[0])
        return self.out_act(eqn, act)

    def arithmetic(self, eqn, vals, prim):
        """``x + y`` / ``x * y`` of two activations; ``x + c``, ``x - c``, ``x * c``, ``x / c`` with a constant array."""
        acts = [v for v in vals if isinstance(v, _Act)]
        consts = [v for v in vals if not isinstance(v, _Act)]
        if len(acts) == 2:
            if acts[0].batched != acts[1].batched:
                raise UnsupportedLayer(f"{prim}: operands of different rank")
            if prim not in ("add", "add_any", "mul"):
                raise UnsupportedLayer(f"{prim}: only x + y and x * y of two activations are supported")
            self.push(Add() if prim != "mul" else Mul(), *acts)
            return self.out_act(eqn, acts[0])
        if len(acts) != 1 or len(consts) != 1 or (prim in ("sub", "div") and not isinstance(vals[0], _Act)):
            raise UnsupportedLayer(f"{prim}: supported are activation {prim} activation and activation {prim} constant")
        act, c = acts[0], np.broadcast_to(np.asarray(consts[0], dtype=np.float64), eqn.outvars[0].aval.shape)
        if act.image:
            raise UnsupportedLayer(f"{prim}: a constant can only be combined with a feature map as the bias of the "
                                   "convolution before it")
        c = c[0] if act.batched else c                                       # the constant without the batch axis
        self.push(Add(-c) if prim == "sub" else Add(c) if prim in ("add", "add_any") else
                  Mul(c) if prim == "mul" else Mul(1.0 / c), act)
        return self.out_act(eqn, act)


def graph_from_jax(fn, params, example_x) -> ModelGraph:
    """Trace ``fn(params, x)`` with ``example_x`` of shape (in,) or (N, in)."""
    import jax

    example_x = np.asarray(example_x)
    ids = example_x.dtype.kind in "iu"                       # integer token ids (the function indexes an embedding)
    example_x = example_x.astype(np.int32 if ids else np.float32)
    if example_x.ndim not in (1, 2, 3, 4):
        raise UnsupportedLayer(f"example shape {example_x.shape}: expected (in,), (N, in) or a batch of images "
                               "(N, C, H, W) / (N, C, L) in the function's own layout")
    closed = jax.make_jaxpr(fn)(params, example_x)
    leaves = jax.tree_util.tree_leaves(params)
    jaxpr = closed.jaxpr
    if len(jaxpr.invars) != len(leaves) + 1:
        raise UnsupportedLayer("fn must have the signature f(params, x) with x a single array")
    interp = _Interpreter()
    args = [np.asarray(l) for l in leaves] + [_Act(0, example_x.shape, image=example_x.ndim > 2, ids=ids,
                                                   batched=example_x.ndim >= 2)]
    outs = [interp.settle(o) for o in interp.run(jaxpr, list(closed.consts), args)]
    if len(outs) != 1 or not isinstance(outs[0], _Act) or outs[0].image or interp.sum_pool:
        raise UnsupportedLayer("fn must return exactly one vector computed from x")
    if outs[0].version != len(interp.layers):
        raise UnsupportedLayer("fn must return the result of its last layer")
    n_in = int(np.prod(example_x.shape[1:])) if example_x.ndim > 2 else int(example_x.shape[-1])
    return ModelGraph(interp.layers, n_in, source="JAX", in_shape=interp.in_shape)
