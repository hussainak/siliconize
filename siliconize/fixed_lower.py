# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""Lowering of fixed-point arithmetic (siliconize.fixed) to the integer IR.

A fixed-point value in the compiler is a :class:`FixedNode`: an integer IR
node holding the raw value plus a compile-time count of fractional bits.  The
frontend tracks exactly the same ``frac`` as :class:`siliconize.fixed.FixedPoint`
does at run time, so operands are aligned with constant shifts and the IR
stays purely integer (range analysis then gives exact widths).
"""

from __future__ import annotations

import ast
from fractions import Fraction
from math import ceil, floor, isfinite

from . import fixed as fx
from . import ir


class FixedNode:
    """Raw integer node + fractional bits.

    ``ambiguous`` marks values whose Python representation depends on which
    branch was taken (e.g. ``x if c else 0`` is a FixedPoint *or* the int 0):
    their value is exact, but ``.raw`` would not be well defined.
    """

    __slots__ = ("node", "frac", "ambiguous")

    def __init__(self, node: ir.Node, frac: int, ambiguous: bool = False):
        self.node = node
        self.frac = frac
        self.ambiguous = ambiguous


class FloatConst:
    """A Python float constant; only meaningful next to fixed-point values."""

    __slots__ = ("value",)

    def __init__(self, value: float):
        self.value = float(value)


def is_fixed_like(v) -> bool:
    return isinstance(v, (FixedNode, FloatConst))


_CMP_FLIP = {"lt": "gt", "le": "ge", "gt": "lt", "ge": "le", "eq": "eq", "ne": "ne"}
_CMP_EVAL = {"lt": lambda d: d < 0, "le": lambda d: d <= 0, "gt": lambda d: d > 0,
             "ge": lambda d: d >= 0, "eq": lambda d: d == 0, "ne": lambda d: d != 0}


class FixedLowering:
    """Mixin for frontend.Compiler (expects graph, error(), as_node(), module, functions)."""

    # -- operands ---------------------------------------------------------
    def fx_operand(self, v, where) -> FixedNode:
        """Any number (int node, FixedNode, float) as a FixedNode, exactly."""
        if isinstance(v, FixedNode):
            return v
        if isinstance(v, FloatConst):
            try:
                raw, frac = fx.float_to_dyadic(v.value)
            except ValueError as exc:
                raise self.error(str(exc), where) from None
            return FixedNode(self.graph.const(raw), frac)
        return FixedNode(self.as_node(v, where), 0)

    def fx_align(self, a: FixedNode, b: FixedNode):
        f = max(a.frac, b.frac)
        g = self.graph
        return g.op("shl", a.node, k=f - a.frac), g.op("shl", b.node, k=f - b.frac), f

    def _fx_float_check(self, left, right, where):
        if not (isinstance(left, FixedNode) or isinstance(right, FixedNode)):
            raise self.error(
                "floating-point arithmetic is not synthesizable; quantize with SFixed[i, f](...) "
                "(float constants may only be combined with fixed-point values)", where)

    # -- expressions ------------------------------------------------------
    def fx_binop(self, op: ast.operator, left, right, where):
        g = self.graph
        self._fx_float_check(left, right, where)
        if isinstance(op, (ast.LShift, ast.RShift)):
            if not isinstance(left, FixedNode):
                raise self.error("only a fixed-point value can be shifted here", where)
            k = right.attrs["value"] if isinstance(right, ir.Node) and right.is_const else None
            if k is None or k < 0:
                raise self.error("a fixed-point value can only be shifted by a non-negative constant", where)
            if isinstance(op, ast.RShift):  # exact: x * 2**-k
                return FixedNode(left.node, left.frac + k)
            if k <= left.frac:
                return FixedNode(left.node, left.frac - k)
            return FixedNode(g.op("shl", left.node, k=k - left.frac), 0)
        a, b = self.fx_operand(left, where), self.fx_operand(right, where)
        if isinstance(op, ast.Mult):
            return FixedNode(g.op("mul", a.node, b.node), a.frac + b.frac)
        if isinstance(op, (ast.Add, ast.Sub)):
            x, y, f = self.fx_align(a, b)
            return FixedNode(g.op("add" if isinstance(op, ast.Add) else "sub", x, y), f)
        if isinstance(op, (ast.Div, ast.FloorDiv, ast.Mod)):
            raise self.error("fixed-point division is not supported; multiply by a quantized reciprocal instead",
                             where)
        raise self.error(f"operator {type(op).__name__} is not defined for fixed-point values", where)

    def fx_unary(self, op: ast.unaryop, v, where):
        g = self.graph
        if isinstance(v, FloatConst):
            if isinstance(op, ast.USub):
                return FloatConst(-v.value)
            if isinstance(op, ast.UAdd):
                return v
            if isinstance(op, ast.Not):
                return g.const(int(not v.value))
            raise self.error("operator ~ is not defined for floats", where)
        if isinstance(op, ast.USub):
            return FixedNode(g.op("neg", v.node), v.frac, v.ambiguous)
        if isinstance(op, ast.UAdd):
            return v
        if isinstance(op, ast.Not):
            return g.op("eq", v.node, g.const(0))
        raise self.error("operator ~ is not defined for fixed-point values", where)

    def fx_compare(self, op: str, left, right, where) -> ir.Node:
        g = self.graph
        if isinstance(left, FloatConst) and isinstance(right, FloatConst):
            return g.const(int(ir.evaluate(op, [left.value, right.value], {})))  # as Python compares floats
        if isinstance(left, FloatConst):
            left, right, op = right, left, _CMP_FLIP[op]
        if isinstance(right, FloatConst):
            if not isfinite(right.value):  # +-inf / nan: decided by the constant alone
                return g.const(int(_CMP_EVAL[op](0.0 - right.value)))
            # Exact comparison against any float, without materializing it:
            # x OP c  <=>  raw OP c * 2**frac, and raw is an integer.
            a = self.fx_operand(left, where)
            q = Fraction(right.value) * (1 << a.frac)
            if q.denominator == 1:
                return g.op(op, a.node, g.const(int(q)))
            if op in ("eq", "ne"):
                return g.const(int(op == "ne"))
            if op in ("lt", "le"):
                return g.op("le", a.node, g.const(floor(q)))
            return g.op("ge", a.node, g.const(ceil(q)))
        a, b = self.fx_operand(left, where), self.fx_operand(right, where)
        x, y, _ = self.fx_align(a, b)
        return g.op(op, x, y)

    def fx_truthy(self, v) -> ir.Node:
        if isinstance(v, FloatConst):
            return self.graph.const(int(bool(v.value)))
        return self.graph.op("ne", v.node, self.graph.const(0))

    def fx_select(self, cond: ir.Node, x, y, where):
        if cond.is_const:  # decided at compile time: Python gets exactly that object
            return x if cond.attrs["value"] else y
        if x is y:
            return x
        a, b = self.fx_operand(x, where), self.fx_operand(y, where)
        ambiguous = (a.ambiguous or b.ambiguous or a.frac != b.frac
                     or not (isinstance(x, FixedNode) and isinstance(y, FixedNode)))
        p, q, f = self.fx_align(a, b)
        return FixedNode(self.graph.op("mux", cond, p, q), f, ambiguous)

    def fx_minmax(self, name: str, values: list, where):
        result = values[0]
        for v in values[1:]:  # Python keeps the first of equal values
            better = self.fx_compare("gt" if name == "max" else "lt", v, result, where)
            result = self.fx_select(better, v, result, where)
        return result

    def fx_abs(self, v, where):
        if isinstance(v, FloatConst):
            return FloatConst(abs(v.value))
        g = self.graph
        return FixedNode(g.op("mux", g.op("lt", v.node, g.const(0)), g.op("neg", v.node), v.node),
                         v.frac, v.ambiguous)

    def fx_to_int(self, v, where) -> ir.Node:
        """``int(x)``: truncation towards zero, exactly like FixedPoint.__int__ / int(float)."""
        if isinstance(v, FloatConst):
            return self.graph.const(int(v.value))
        return self.fx_round(v.node, v.frac, fx.ROUND_TRUNC)

    def fx_attribute(self, base, attr: str, where):
        if isinstance(base, fx.FixedType):
            if attr in ("min", "max", "eps"):
                p = getattr(base, attr)
                return FixedNode(self.graph.const(p.raw), p.frac)
            if attr in ("int_bits", "frac_bits", "width"):
                return self.graph.const(getattr(base, attr))
            raise self.error(f"{base} has no attribute {attr!r} usable in hardware", where)
        if isinstance(base, FixedNode):
            if attr in ("raw", "frac") and base.ambiguous:
                raise self.error(
                    f"x.{attr} is not well defined here: in Python this value is a different object (or an int) "
                    "depending on the branch taken; convert it explicitly first, e.g. SFixed[i, f](x).raw", where)
            if attr == "raw":
                return base.node
            if attr == "frac":
                return self.graph.const(base.frac)
        raise self.error(f"attribute {attr!r} is not supported here", where)

    # -- conversions ------------------------------------------------------
    def fx_round(self, node: ir.Node, k: int, rounding: str) -> ir.Node:
        """IR for fixed.round_shift(node, k, rounding)."""
        g = self.graph
        if k <= 0:
            return g.op("shl", node, k=-k)
        q = g.op("shr", node, k=k)
        if rounding == fx.ROUND_FLOOR:
            return q
        mask = g.const((1 << k) - 1)
        r = g.op("and", node, mask)
        half = g.const(1 << (k - 1))
        if rounding == fx.ROUND_TRUNC:
            up = g.op("and", g.op("lt", node, g.const(0)), g.op("ne", r, g.const(0)))
        elif rounding == fx.ROUND_HALF_UP:
            up = g.op("ge", r, half)
        else:  # nearest, ties to even
            tie_odd = g.op("and", g.op("eq", r, half), g.op("and", q, g.const(1)))
            up = g.op("or", g.op("gt", r, half), tie_odd)
        return g.op("add", q, up)

    def fx_convert(self, value, t: fx.FixedType, rounding: str, overflow: str, where) -> FixedNode:
        g = self.graph
        if isinstance(value, FloatConst):  # compile time, exactly as in Python
            p = t(value.value, rounding, overflow)
            return FixedNode(g.const(p.raw), p.frac)
        v = self.fx_operand(value, where)
        n = self.fx_round(v.node, v.frac - t.frac_bits, rounding)
        rt = t.raw_type
        if overflow == fx.OVERFLOW_SATURATE:
            if n.hi > rt.max:
                n = g.op("mux", g.op("gt", n, g.const(rt.max)), g.const(rt.max), n)
            if n.lo < rt.min:
                n = g.op("mux", g.op("lt", n, g.const(rt.min)), g.const(rt.min), n)
        return FixedNode(g.op("cast", n, type=rt), t.frac_bits)

    def fx_conversion_args(self, e: ast.Call, fn_name: str, positional: list, env: dict,
                           default_overflow: str | None):
        """Parse ``rounding=``/``overflow=`` (constant strings, positional or keyword)."""
        names = ["rounding", "overflow"] if default_overflow is None else ["rounding"]
        opts = {}
        if len(positional) > len(names):
            raise self.error(f"{fn_name}() takes too many arguments", e)
        items = list(zip(names, positional)) + [(k.arg, k.value) for k in e.keywords]
        for key, node in items:
            if key not in names or key in opts:
                raise self.error(f"{fn_name}(): unexpected argument {key!r}", node)
            if not (isinstance(node, ast.Constant) and isinstance(node.value, str)):
                raise self.error(f"{fn_name}(): {key}= must be a constant string", node)
            opts[key] = node.value
        rounding = opts.get("rounding", fx.DEFAULT_ROUNDING)
        overflow = opts.get("overflow", default_overflow or fx.DEFAULT_OVERFLOW)
        if rounding not in fx.ROUNDING_MODES:
            raise self.error(f"unknown rounding mode {rounding!r}; use one of {', '.join(fx.ROUNDING_MODES)}", e)
        if overflow not in fx.OVERFLOW_MODES:
            raise self.error(f"unknown overflow mode {overflow!r}; use 'wrap' or 'saturate'", e)
        return rounding, overflow

    def fx_type_of(self, expr: ast.expr, env: dict):
        """The FixedType an expression like ``SFixed[3, 5]`` or ``W8`` denotes, else None."""
        if isinstance(expr, ast.Name):
            if expr.id in env:
                value = env[expr.id]
                return value if isinstance(value, fx.FixedType) else None
            obj = getattr(self.module, expr.id, None)
            return obj if isinstance(obj, fx.FixedType) else None
        if isinstance(expr, ast.Subscript) and isinstance(expr.value, ast.Name) and expr.value.id not in env:
            if not isinstance(getattr(self.module, expr.value.id, None), fx._FixedFactory):
                return None
            try:
                obj = eval(compile(ast.Expression(expr), str(self.path), "eval"), vars(self.module))  # noqa: S307
            except Exception as exc:  # noqa: BLE001
                raise self.error(f"invalid fixed-point format: {exc}", expr) from exc
            return obj
        return None

    def fx_lower_call(self, e: ast.Call, env: dict):
        """Fixed-point conversion calls; returns NotImplemented if `e` is not one."""
        func = e.func
        t = self.fx_type_of(func, env)
        if t is not None:  # T(x, rounding=..., overflow=...)
            if not e.args:
                raise self.error(f"{t}(...) needs a value", e)
            rounding, overflow = self.fx_conversion_args(e, str(t), e.args[1:], env, None)
            return self.fx_convert(self.lower_expr(e.args[0], env), t, rounding, overflow, e)
        if isinstance(func, ast.Attribute) and func.attr == "from_raw":
            t = self.fx_type_of(func.value, env)
            if t is not None:
                if len(e.args) != 1 or e.keywords:
                    raise self.error(f"{t}.from_raw() takes exactly one integer", e)
                v = self.lower_expr(e.args[0], env)
                if is_fixed_like(v):
                    raise self.error(f"{t}.from_raw() needs an integer (use .raw to get one)", e)
                return FixedNode(self.graph.op("cast", self.as_node(v, e), type=t.raw_type), t.frac_bits)
        if isinstance(func, ast.Name) and func.id not in env:
            obj = getattr(self.module, func.id, None)
            if obj is fx.saturate or obj is fx.wrap:
                if len(e.args) < 2:
                    raise self.error(f"{func.id}(x, T) needs a value and a fixed-point format", e)
                t = self.fx_type_of(e.args[1], env)
                if t is None:
                    raise self.error(f"{func.id}(): the second argument must be a format such as SFixed[3, 5]",
                                     e.args[1])
                overflow = fx.OVERFLOW_SATURATE if obj is fx.saturate else fx.OVERFLOW_WRAP
                rounding, _ = self.fx_conversion_args(e, func.id, e.args[2:], env, overflow)
                return self.fx_convert(self.lower_expr(e.args[0], env), t, rounding, overflow, e)
        return NotImplemented

    def fx_builtin(self, name: str, args: list, where):
        """abs/min/max/int/bool with fixed-point arguments (NotImplemented otherwise)."""
        flat = args[0].items if name in ("min", "max") and len(args) == 1 and hasattr(args[0], "items") else args
        if not any(is_fixed_like(a) for a in flat):
            return NotImplemented
        if name in ("min", "max"):
            if not flat:
                raise self.error(f"{name}() needs at least one value", where)
            return self.fx_minmax(name, flat, where)
        if len(args) != 1:
            raise self.error(f"{name}() takes exactly one argument", where)
        if name == "abs":
            return self.fx_abs(args[0], where)
        if name == "int":
            return self.fx_to_int(args[0], where)
        if name == "bool":
            return self.fx_truthy(args[0])
        return NotImplemented

    # -- annotations and ports --------------------------------------------
    def fx_check_annotation(self, stmt: ast.AnnAssign, value, ann_obj) -> bool:
        """Local `x: T = value` involving fixed point: warn if `value` does not fit (never converts)."""
        t = fx.fixed_annotation(ann_obj)
        if t is None and not is_fixed_like(value):
            return False
        if t is None:
            if isinstance(value, FixedNode) or ann_obj is not None:
                self.graph.warnings.append(
                    f"line {stmt.lineno}: a fixed-point value is annotated with the integer type {ann_obj!r}; "
                    "annotations do not convert - use int(x) or a fixed-point format")
            return True
        v = self.fx_operand(value, stmt)
        if v.frac > t.frac_bits:
            self.graph.warnings.append(
                f"line {stmt.lineno}: value has {v.frac} fractional bits but the annotation {t} has "
                f"{t.frac_bits}; annotations do not round - write {t}(...) to convert explicitly")
        elif not self._fx_range_fits(v, t):
            self.graph.warnings.append(
                f"line {stmt.lineno}: value range {self._fx_range(v)} exceeds the annotation {t}; "
                f"annotations do not truncate - write {t}(...) to convert explicitly")
        return True

    @staticmethod
    def _fx_range(v: FixedNode) -> str:
        lo, hi = fx.FixedPoint(v.node.lo, v.frac), fx.FixedPoint(v.node.hi, v.frac)
        return f"[{lo}, {hi}]"

    @staticmethod
    def _fx_range_fits(v: FixedNode, t: fx.FixedType) -> bool:
        k = t.frac_bits - v.frac  # >= 0: callers check the fractional bits first
        return t.raw_type.min <= v.node.lo << k and v.node.hi << k <= t.raw_type.max

    def fx_output(self, name: str, value, t: fx.FixedType | None, int_type, where) -> ir.Node:
        """Raw output node for a returned value through a fixed (or integer) port.

        The hardware applies the same conversion as the golden model:
        ``T(value)`` (default rounding, wrap) for fixed ports and
        ``UInt/SInt[N](int(value))`` for integer ports.
        """
        g = self.graph
        if t is None:  # fixed value through an integer port: int() truncates
            g.warnings.append(
                f"{name}: a fixed-point value is returned through the integer port {int_type}; "
                "it is truncated towards zero (convert explicitly with int(x) or declare a fixed-point result)")
            return self.fx_to_int(value, where)
        if isinstance(value, FloatConst):
            return g.const(t.raw_of(value.value))
        v = self.fx_operand(value, where)
        if v.frac > t.frac_bits:
            g.warnings.append(
                f"{name}: the returned value has {v.frac} fractional bits but {t} keeps {t.frac_bits}; "
                f"it is rounded ({fx.DEFAULT_ROUNDING}) - write {t}(x) or saturate(x, {t}) to convert explicitly")
        node = self.fx_round(v.node, v.frac - t.frac_bits, fx.DEFAULT_ROUNDING)
        rt = t.raw_type
        if not (rt.min <= node.lo and node.hi <= rt.max):
            lo, hi = fx.FixedPoint(node.lo, t.frac_bits), fx.FixedPoint(node.hi, t.frac_bits)
            g.warnings.append(
                f"{name}: computed value range [{lo}, {hi}] does not fit the declared {t}; it will wrap around "
                f"(use saturate(x, {t}) to clamp, or widen the return type)")
        return node
