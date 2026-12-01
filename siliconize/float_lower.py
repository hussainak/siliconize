# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""Floating point in the front end (siliconize.floats): float values are IR nodes holding bit patterns.

A float value in the compiler is a :class:`FloatNode`: an integer IR node with the bit pattern plus the
compile-time format.  Every float operation is an ``fop`` node (evaluated bit-exactly by the IR interpreter,
replaced by the integer logic of siliconize.softfloat before scheduling, see floats.lower_graph).

The Python golden model decides the typing rules.  A value that is a ``Float32`` on one branch and a Python
float / int literal on the other (``x if c else 0.0``) has an *ambiguous* Python type; its value is exact
(the literal must be exactly representable), but arithmetic on it is only allowed next to an unambiguous
value of the same format, where Python's promotion and the hardware's agree.
"""

from __future__ import annotations

import ast
import math

from . import floats as fl
from . import ir
from .fixed_lower import FloatConst
from .np_lower import NpArray, NpScalar
from .types import HWType, type_for_range

_BINOPS = {ast.Add: "add", ast.Sub: "sub", ast.Mult: "mul", ast.Div: "div"}
_UNARY_INT = HWType(32, True)


class FloatNode:
    """Bit-pattern node + format; `ambiguous`: Python's type of the value depends on the branch taken."""

    __slots__ = ("node", "ftype", "ambiguous")

    def __init__(self, node: ir.Node, ftype: fl.FloatType, ambiguous: bool = False):
        self.node = node
        self.ftype = ftype
        self.ambiguous = ambiguous


class FloatLowering:
    """Mixin for frontend.Compiler (expects graph, error(), as_node(), module, functions)."""

    # -- building blocks ------------------------------------------------------
    def fop(self, kind: str, ftype: fl.FloatType, *args: ir.Node, int_type=None, dst=None) -> ir.Node:
        attrs = {"kind": kind, "ftype": ftype.plain(), "int_type": int_type, "dst": dst and dst.plain()}
        attrs["lo"], attrs["hi"] = fl.fop_range(attrs)
        return self.graph.op("fop", *args, **attrs)

    def fl_to(self, v, ftype: fl.FloatType, where) -> ir.Node:
        """The bit pattern of `v` (a float value, literal or integer) in the format `ftype`."""
        g = self.graph
        if isinstance(v, FloatNode):
            if v.ftype.same_format(ftype):
                return v.node
            return self.fop("convert", v.ftype, v.node, dst=ftype)
        if isinstance(v, FloatConst):
            return g.const(ftype.bits_of(v.value))
        if isinstance(v, NpScalar):
            v = v.node
        if isinstance(v, ir.Node):
            if v.is_const:
                return g.const(ftype.from_int(v.attrs["value"]))
            return self.fop("from_int", ftype, v, int_type=v.type)
        raise self.error("expected a number", where)

    def fl_common(self, values: list, where) -> fl.FloatType:
        """The format of an operation on `values` (at least one FloatNode); errors for ambiguous operands."""
        floats = [v for v in values if isinstance(v, FloatNode)]
        for v in values:
            if isinstance(v, NpScalar):
                raise self.error("NumPy integers cannot be mixed with floats; convert explicitly, e.g. "
                                 f"{floats[0].ftype.plain()}(x) / np.float32(x)", where)
            if not isinstance(v, (FloatNode, FloatConst, ir.Node)):
                raise self.error("expected a number", where)
        t = floats[0].ftype
        try:
            for v in floats[1:]:
                t = fl.promote(t, v.ftype)
        except TypeError as exc:
            raise self.error(str(exc), where) from None
        if any(v.ambiguous for v in floats):
            ok = len(values) == 2 and all(isinstance(v, FloatNode) and v.ftype.same_format(t) for v in values) \
                and not all(v.ambiguous for v in values)
            if not ok:
                raise self.error(
                    "this value is a Float or a Python number depending on the branch taken (e.g. `x if c else 0.0`), "
                    "so Python and the hardware could round differently; combine it only with a non-ambiguous value "
                    f"of the same format, or convert it first: {t.plain()}(x)", where)
        return t

    # -- expressions ----------------------------------------------------------
    def fl_binop(self, op: ast.operator, left, right, where):
        if isinstance(left, NpArray) or isinstance(right, NpArray):  # a float next to a NumPy array
            return self.np_binop(op, left, right, where)
        if isinstance(op, ast.Pow) and isinstance(left, FloatNode) and isinstance(right, FloatConst) and right.value == 0.5:
            if left.ftype.np:
                raise self.error("x ** 0.5 on a NumPy float is pow(), which differs from the square root for -0 and "
                                 "-inf; use math.sqrt(x) (a ValueError for negative x in Python)", where)
            return self.fl_sqrt(left, False, where)
        kind = _BINOPS.get(type(op))
        if kind is None:
            raise self.error(f"operator {type(op).__name__} is not defined for floats (supported: + - * / and "
                             "** 0.5)", where)
        t = self.fl_common([left, right], where)
        return FloatNode(self.fop(kind, t, self.fl_to(left, t, where), self.fl_to(right, t, where)), t)

    def fl_sqrt(self, v: FloatNode, via_math: bool, where) -> FloatNode:
        """The correctly rounded square root.  ``math.sqrt`` returns a Python float in the golden model, so its
        result is an ambiguous value (like a literal): it may only meet a Float of the same format, where Python
        converts it back exactly the way the hardware rounds (double rounding is innocuous for a square root)."""
        self.fl_unambiguous(v, where)
        t = v.ftype
        if via_math and not (t.e <= 11 and (t.m <= 25 or (t.e, t.m) == (11, 52))):
            raise self.error(f"math.sqrt(x) of a {t} is computed in Python's double precision, which would round "
                             f"twice for this format; write x ** 0.5 instead", where)
        return FloatNode(self.fop("sqrt", t, v.node), t, ambiguous=via_math)

    def fl_compare(self, op: str, left, right, where) -> ir.Node:
        if isinstance(left, NpArray) or isinstance(right, NpArray):
            return self.np_compare(op, left, right, where)
        t = self.fl_common([left, right], where)
        return self.fop(op, t, self.fl_to(left, t, where), self.fl_to(right, t, where))

    def fl_unary(self, op: ast.unaryop, v: FloatNode, where):
        if isinstance(op, ast.Not):
            return self.graph.op("eq", self.fl_truthy(v), self.graph.const(0))
        if isinstance(op, ast.UAdd):
            return v
        if not isinstance(op, ast.USub):
            raise self.error("operator ~ is not defined for floats", where)
        self.fl_unambiguous(v, where)
        return FloatNode(self.fop("neg", v.ftype, v.node), v.ftype)

    def fl_unambiguous(self, v: FloatNode, where):
        if v.ambiguous:
            raise self.error("this value is a Float or a Python number depending on the branch taken; convert it "
                             f"first: {v.ftype.plain()}(x)", where)

    def fl_truthy(self, v: FloatNode) -> ir.Node:
        """Python truthiness: not equal to zero (a NaN is true)."""
        return self.fop("ne", v.ftype, v.node, self.graph.const(0))

    def fl_select(self, cond: ir.Node, x, y, where) -> FloatNode:
        if cond.is_const:
            return x if cond.attrs["value"] else y
        if x is y:
            return x
        t, ambiguous = self.fl_branch_format([x, y], where)
        return FloatNode(self.graph.op("mux", cond, self.fl_to(x, t, where), self.fl_to(y, t, where)), t, ambiguous)

    def fl_branch_format(self, values: list, where):
        """(format, ambiguous) of a value that is one of `values` (the branches of a select): the floats must agree and
        a literal must be exactly representable in their format."""
        first = next(v for v in values if isinstance(v, FloatNode))
        t, ambiguous = first.ftype, False
        for v in values:
            if isinstance(v, FloatNode):
                if not v.ftype.same_format(t):
                    raise self.error(f"the branches have different float formats ({first.ftype} and {v.ftype}); "
                                     "convert one explicitly, e.g. Float32(x)", where)
                ambiguous |= v.ambiguous
                continue
            value = v.value if isinstance(v, FloatConst) else v.attrs["value"] if isinstance(v, ir.Node) and v.is_const else None
            if value is None or not t.exact(value):
                raise self.error(f"a {t} value and a number that is not a constant exactly representable in {t} "
                                 f"on the other branch: convert it explicitly, e.g. {t.plain()}(...)", where)
            ambiguous = True
        return t, ambiguous

    def fl_select_index(self, index: ir.Node, lo: int, cands: list, where) -> FloatNode:
        """Run-time `xs[i]` on a list holding floats: a multiplexer over the bit patterns."""
        t, ambiguous = self.fl_branch_format(cands, where)
        nodes = [self.fl_to(c, t, where) for c in cands]
        return FloatNode(self.graph.op("sel", index, *nodes, lo=lo), t, ambiguous)

    def fl_minmax(self, name: str, values: list, where):
        result = values[0]
        for v in values[1:]:  # Python keeps the first of equal values
            better = self.fl_compare("gt" if name == "max" else "lt", v, result, where)
            result = self.fl_select(better, v, result, where)
        return result

    def fl_to_int(self, v: FloatNode, t: HWType, where) -> ir.Node:
        self.fl_unambiguous(v, where)
        return self.fop("to_int", v.ftype, v.node, int_type=t)

    def fl_builtin(self, name: str, args: list, where):
        """abs/min/max/int/bool/sum with float arguments (NotImplemented otherwise)."""
        flat = args[0].items if name in ("min", "max", "sum") and len(args) == 1 and hasattr(args[0], "items") else args
        if not any(isinstance(a, FloatNode) for a in list(flat) + list(args)):
            return NotImplemented
        if name in ("min", "max"):
            return self.fl_minmax(name, list(flat), where)
        if name == "sum":
            acc = args[1] if len(args) == 2 else self.graph.const(0)
            for v in flat:
                acc = self.binop(ast.Add(), acc, v, where)
            return acc
        if len(args) != 1:
            raise self.error(f"{name}() takes exactly one argument", where)
        v = args[0]
        if name == "bool":
            return self.fl_truthy(v)
        if name == "abs":
            self.fl_unambiguous(v, where)
            return FloatNode(self.fop("abs", v.ftype, v.node), v.ftype)
        if name == "int":
            if v.ftype.np:
                raise self.error("int(x) of a NumPy float raises for NaN and infinity in Python; use the saturating "
                                 "SInt[N](x) / UInt[N](x) instead", where)
            return self.fl_to_int(v, _UNARY_INT, where)
        return NotImplemented

    # -- types and conversions --------------------------------------------------
    def fl_type_of(self, expr: ast.expr, env: dict):
        """The FloatType an expression like ``Float32``, ``Float[5, 2]`` or ``np.float32`` denotes, else None."""
        if not isinstance(expr, (ast.Name, ast.Attribute, ast.Subscript)):
            return None
        if any(isinstance(n, ast.Name) and n.id in env for n in ast.walk(expr)):
            return None
        return fl.float_annotation(self.fl_global(expr))

    def fl_global(self, expr: ast.expr):
        """The module-level object a dotted name like ``math.sqrt`` or ``Float32`` denotes, else None."""
        try:
            return eval(compile(ast.Expression(expr), str(self.path), "eval"), vars(self.module))  # noqa: S307
        except Exception:  # noqa: BLE001 - not a global: some other expression
            return None

    def fl_lower_call(self, e: ast.Call, env: dict):
        """``Float32(x)`` / ``np.float32(x)`` conversions, ``math.sqrt(x)`` and ``siliconize.exp(x)`` of a float; NotImplemented if `e` is
        neither."""
        t = self.fl_type_of(e.func, env)
        if t is None:
            if (isinstance(e.func, (ast.Name, ast.Attribute)) and not any(isinstance(n, ast.Name) and n.id in env
                                                                          for n in ast.walk(e.func))
                    and self.fl_global(e.func) is fl.exp and len(e.args) == 1 and not e.keywords):
                v = self.lower_expr(e.args[0], env)
                if not isinstance(v, FloatNode):
                    raise self.error("exp is only supported for float values (Float16, Float32, ...)", e)
                self.fl_unambiguous(v, e)
                return FloatNode(self.fop("exp", v.ftype, v.node), v.ftype)
            if (isinstance(e.func, (ast.Name, ast.Attribute)) and not any(isinstance(n, ast.Name) and n.id in env
                                                                          for n in ast.walk(e.func))
                    and self.fl_global(e.func) is math.sqrt and len(e.args) == 1 and not e.keywords):
                v = self.lower_expr(e.args[0], env)
                if isinstance(v, FloatNode):
                    return self.fl_sqrt(v, True, e)
                raise self.error("math.sqrt is only supported for float values (Float32, np.float32, ...)", e)
            return NotImplemented
        if len(e.args) != 1 or e.keywords:
            raise self.error(f"{t}(...) takes exactly one value", e)
        v = self.lower_expr(e.args[0], env)
        if not isinstance(v, (FloatNode, FloatConst, ir.Node, NpScalar)):
            raise self.error(f"cannot convert this value to {t}", e)
        return FloatNode(self.fl_to(v, t, e), t)

    def fl_from_python(self, obj):
        """A module-level float value (Float32(1.5), np.float32(2)) as a constant; NotImplemented otherwise."""
        if isinstance(obj, fl.FloatValue):
            return FloatNode(self.graph.const(obj.bits), obj.ftype)
        if fl.is_float_value(obj) and not getattr(obj, "ndim", 0):  # arrays: np_lower.np_from_python
            t, bits = fl.scalar_bits(obj)
            return FloatNode(self.graph.const(bits), fl.np_float_type(obj.dtype))
        return NotImplemented

    def fl_output(self, name: str, value, t: fl.FloatType, where) -> ir.Node:
        """The pattern of a returned value through a float port: the same format, or a literal / integer."""
        if isinstance(value, FloatNode) and not value.ftype.same_format(t):
            raise self.error(f"{name}: the function returns {value.ftype} but the port is {t}; convert explicitly, "
                             f"e.g. {t.plain()}(x)", where)
        if isinstance(value, NpScalar):
            raise self.error(f"{name}: a NumPy integer is returned through the float port {t}; "
                             f"convert explicitly, e.g. {t.plain()}(x)", where)
        return self.fl_to(value, t, where)

    def fl_check_annotation(self, stmt: ast.AnnAssign, value, ann_obj) -> bool:
        """Local `x: Float32 = value`: warns if the format differs (annotations never convert)."""
        t = fl.float_annotation(ann_obj)
        if t is None and not isinstance(value, FloatNode):
            return False
        have = value.ftype if isinstance(value, FloatNode) else None
        if t is None or have is None or not have.same_format(t):
            self.graph.warnings.append(
                f"line {stmt.lineno}: the value is not of the annotated type {ann_obj!r}; annotations do not "
                "convert - write Float32(x) (or SInt[N](x)) to convert explicitly")
        return True
