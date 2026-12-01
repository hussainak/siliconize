# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""NumPy float arrays (``NDArray[np.float32, shape]``) in the front end.

A float NumPy array is an :class:`~siliconize.np_lower.NpArray` whose dtype is a NumPy float dtype and whose items
are the *bit patterns* of its elements (IR nodes, like an integer array's items), so everything that only moves
elements (indexing by constants and run-time values, slicing, reshape, ``.T``, stores, if-conversion, ports) is the
integer machinery unchanged.  An element read out of the array is a :class:`~siliconize.float_lower.FloatNode`
with the NumPy float format (``np.float32`` scalars: every operation rounds once, nearest even, like NumPy's).

Supported: elementwise ``+ - * /``, unary ``-`` and ``abs``, comparisons (an ``np.bool_`` array), broadcasting,
Python numbers and NumPy float scalars as operands (NEP 50: Python numbers adopt the array's format), in-place
``+=`` and friends, ``astype``, ``np.zeros`` / ``np.array`` with a float dtype, ``for x in a``, and Python's
``sum`` / ``min`` / ``max`` / ``abs`` over the elements (left to right, rounded after every addition, which is
exactly what Python does with NumPy scalars).

Refused with a clear error: ``np.sum``, ``.sum()``, ``np.dot``, ``@``, ``np.matmul``, ``np.max`` ... on float arrays.
NumPy adds float arrays *pairwise* (blocks of 8 elements, a different rounding order than a loop) and its dot
products use BLAS, so a hardware accumulation in a fixed order would not reproduce NumPy's bits; the golden model of
this compiler is exactly what NumPy computes, so these are not offered: write the accumulation as a loop or
``sum(a[i] * b[i] for i in range(n))`` and the hardware computes it in exactly that order.
"""

from __future__ import annotations

import ast

from . import floats as fl
from . import ir
from .fixed_lower import FloatConst
from .float_lower import _BINOPS, FloatNode
from .np_lower import NpArray, NpScalar, _index_array, _size, is_float_array, numpy


class NumpyFloatLowering:
    """Mixin for frontend.Compiler (with NumpyLowering and FloatLowering)."""

    # -- elements ---------------------------------------------------------------------------
    def np_element(self, node: ir.Node, dtype):
        """An array element as a value: a float, or a NumPy integer scalar."""
        if dtype.kind == "f":
            return FloatNode(node, fl.np_float_type(dtype))
        return NpScalar(node, [dtype])

    def np_elements(self, arr: NpArray) -> list:
        """The element values of `arr` in C order (what a port or a list holds)."""
        if arr.dtype.kind == "f":
            return [self.np_element(x, arr.dtype) for x in arr.items]
        return list(arr.items)

    def npf_array(self, shape, ftype: fl.FloatType, nodes) -> NpArray:
        return NpArray(shape, numpy().dtype(ftype.np), nodes)

    # -- operands ---------------------------------------------------------------------------
    def npf_parts(self, v, where):
        """(element values, shape) of an operand of a float array operation."""
        if is_float_array(v):
            return self.np_elements(v), v.shape
        if isinstance(v, (FloatNode, FloatConst, ir.Node)):  # a Python int or float is weak: adopts the format
            return [v], ()
        if isinstance(v, (NpScalar, NpArray)):
            raise self.error("NumPy integer values cannot be mixed with float arrays: NumPy would compute in a float "
                             "format chosen by its promotion rules; convert explicitly, e.g. a.astype(np.float32)", where)
        raise self.error("this value cannot be combined with a NumPy float array here", where)

    def npf_operands(self, operands, where):
        """(format of the result, [(element values, shape)], broadcast shape, index maps)."""
        parts = [self.npf_parts(v, where) for v in operands]
        t = self.fl_common([p[0][0] for p in parts], where)
        shape, maps = self._np_broadcast([p[1] for p in parts], where)
        return t, parts, shape, maps

    def _npf_elementwise(self, kind: str, left, right, where):
        t, parts, shape, maps = self.npf_operands([left, right], where)
        return t, shape, [self.fop(kind, t, *[self.fl_to(p[0][m[k]], t, where) for p, m in zip(parts, maps)])
                          for k in range(_size(shape))]

    # -- operators --------------------------------------------------------------------------
    def npf_binop(self, op: ast.operator, left, right, where):
        if isinstance(op, ast.MatMult):
            raise self.error(self.npf_refusal("@"), where)
        kind = _BINOPS.get(type(op))
        if kind is None:
            raise self.error(f"operator {type(op).__name__} is not defined for NumPy float arrays "
                             "(supported: + - * /)", where)
        t, shape, items = self._npf_elementwise(kind, left, right, where)
        return self.npf_array(shape, t, items)

    def npf_compare(self, opname: str, left, right, where):
        _, shape, items = self._npf_elementwise(opname, left, right, where)
        return NpArray(shape, numpy().dtype(bool), items)

    def npf_unary(self, op: ast.unaryop, v: NpArray, where):
        if isinstance(op, ast.Not):
            return self.np_truthy(v, where)
        if isinstance(op, ast.UAdd):
            return v
        if not isinstance(op, ast.USub):
            raise self.error("operator ~ is not defined for NumPy float arrays", where)
        t = fl.np_float_type(v.dtype)
        return self.npf_array(v.shape, t, [self.fop("neg", t, x) for x in v.items])

    def npf_abs(self, v: NpArray, where):
        t = fl.np_float_type(v.dtype)
        return self.npf_array(v.shape, t, [self.fop("abs", t, x) for x in v.items])

    def npf_inplace(self, op, current: NpArray, rhs, where) -> NpArray:
        """`a OP= rhs` on a float array: the result converted back to the array's format (casting 'same_kind')."""
        result = self.npf_binop(op, current, rhs, where)
        if result.shape != current.shape:
            raise self.error(f"in-place result of shape {result.shape} does not fit the array of shape "
                             f"{current.shape} (NumPy raises ValueError)", where)
        return NpArray(current.shape, current.dtype, self.npf_store(result, current.dtype, current.shape, where),
                       current.prov)

    # -- stores and conversions -------------------------------------------------------------
    def npf_store(self, value, dt, shape, where) -> list:
        """Raw bit patterns for storing `value` into positions of `shape` of a float array of dtype `dt`."""
        t = fl.np_float_type(dt)
        if isinstance(value, NpArray):
            if value.dtype.kind != "f":
                raise self.error("an integer array cannot be stored into a float array here; convert it with "
                                 ".astype(np.float32)", where)
            try:
                m = numpy().broadcast_to(_index_array(value.shape), shape).ravel().tolist()
            except ValueError:
                raise self.error(f"cannot store an array of shape {value.shape} into a selection of shape {shape} "
                                 "(NumPy raises ValueError)", where) from None
            elems = self.np_elements(value)
            return [self.fl_to(elems[k], t, where) for k in m]
        if isinstance(value, NpScalar):
            raise self.error(f"a NumPy integer cannot be stored into a float array here; convert it with {t}(x)", where)
        return [self.fl_to(value, t, where)] * _size(shape)

    def npf_astype(self, base, dt, where):
        """`base.astype(dt)` where `dt` or the dtype of `base` is a float type: a conversion per element (nearest even)."""
        if dt.kind != "f":
            raise self.error("float to integer conversion is not supported on NumPy arrays (NumPy's cast of an "
                             "out-of-range or NaN value is undefined behaviour in C); use SInt[N](x) / UInt[N](x) "
                             "on the elements, which saturate", where)
        t = fl.np_float_type(dt)
        if isinstance(base, NpScalar):
            return FloatNode(self.fl_to(base.node, t, where), t)
        return self.npf_array(base.shape, t, [self.fl_to(x, t, where) for x in self.np_elements(base)])

    def npf_call_sqrt(self, e: ast.Call, env: dict, self_value):
        """``np.sqrt(x)`` of a NumPy float scalar or array: correctly rounded in NumPy too (a negative x is NaN, with a
        warning, where the hardware gives the canonical NaN).  The result keeps the dtype."""
        x = self.lower_expr(e.args[0], env) if self_value is None else self_value
        if len(e.args) != (1 if self_value is None else 0) or e.keywords:
            raise self.error("np.sqrt takes exactly one value", e)
        if is_float_array(x):
            t = fl.np_float_type(x.dtype)
            return self.npf_array(x.shape, t, [self.fop("sqrt", t, n) for n in x.items])
        if isinstance(x, FloatNode) and x.ftype.np:
            self.fl_unambiguous(x, e)
            return FloatNode(self.fop("sqrt", x.ftype, x.node), x.ftype)
        raise self.error("np.sqrt is only supported for NumPy float values (np.float16/32/64 scalars and arrays); "
                         "NumPy computes it in float64 for integers: convert first, e.g. np.float32(x)", e)

    # -- refusals ---------------------------------------------------------------------------
    @staticmethod
    def npf_refusal(name: str) -> str:
        if name.split(".")[-1].strip("@") in ("sum", "dot", "matmul", "") or name == "@":
            return (f"{name} on NumPy float arrays is not supported: NumPy adds float arrays pairwise (blocks of 8) and "
                    "computes dot products with BLAS, so a fixed hardware order would not reproduce NumPy's bits. "
                    "Write the accumulation explicitly, e.g. sum(a[i] * b[i] for i in range(n)), which adds left to "
                    "right with a rounding after every addition")
        return (f"{name} on NumPy float arrays is not supported (supported: + - * /, comparisons, abs, indexing, "
                "slicing, loops, Python's sum / min / max over the elements); write it with elementwise operations, "
                "e.g. `x if x > 0.0 else 0.0` in a loop or comprehension")

    def npf_reject(self, name: str, values, where):
        """An error if a float array or scalar reaches one of the integer-only NumPy functions."""
        if any(is_float_array(v) or isinstance(v, FloatNode) for v in values):
            raise self.error(self.npf_refusal(name), where)
