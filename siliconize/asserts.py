# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""Parameter ranges from plain Python asserts at the top of a function body.

    def f(a, b):
        assert 0 <= a < 1000        # a: UInt[10], proven
        assert -50 <= b <= 50       # b: SInt[7], proven

Recognised: comparisons of a parameter with an integer constant (a literal, a module-level integer
constant, or an expression of those: ``2**10 - 1``), chained (``lo <= x < hi``) or joined with ``and``,
in the unbroken run of ``assert`` statements that starts the body (after a docstring).  Several
asserts on one parameter intersect.  Anything else is not recognised and is left to the frontend.
"""

from __future__ import annotations

import ast
import operator

_BIN = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.FloorDiv: operator.floordiv,
        ast.Mod: operator.mod, ast.LShift: operator.lshift, ast.RShift: operator.rshift, ast.Pow: operator.pow}
_FLIPPED = {ast.Lt: ast.Gt, ast.LtE: ast.GtE, ast.Gt: ast.Lt, ast.GtE: ast.LtE, ast.Eq: ast.Eq}


def const_int(e: ast.expr, namespace: dict):
    """The integer value of a constant expression, or None if `e` is not one."""
    if isinstance(e, ast.Constant):
        return e.value if type(e.value) is int else None
    if isinstance(e, ast.Name):
        v = namespace.get(e.id)
        return v if type(v) is int else None
    if isinstance(e, ast.UnaryOp) and isinstance(e.op, (ast.USub, ast.UAdd)):
        v = const_int(e.operand, namespace)
        return None if v is None else (-v if isinstance(e.op, ast.USub) else v)
    if isinstance(e, ast.BinOp) and type(e.op) in _BIN:
        a, b = const_int(e.left, namespace), const_int(e.right, namespace)
        if a is None or b is None:
            return None
        if isinstance(e.op, (ast.Pow, ast.LShift)) and not 0 <= b <= 4096:
            return None
        if isinstance(e.op, (ast.FloorDiv, ast.Mod)) and b == 0 or isinstance(e.op, ast.RShift) and b < 0:
            return None
        return _BIN[type(e.op)](a, b)
    return None


def _compare_facts(cmp: ast.Compare, params, namespace):
    """[(param, lo, hi)] for one comparison chain, or None if any link is not `param <op> constant`."""
    out = []
    operands = [cmp.left, *cmp.comparators]
    for left, op, right in zip(operands, cmp.ops, operands[1:]):
        lp = left.id if isinstance(left, ast.Name) and left.id in params else None
        rp = right.id if isinstance(right, ast.Name) and right.id in params else None
        if lp and rp is None and (c := const_int(right, namespace)) is not None:
            name, kind = lp, type(op)
        elif rp and lp is None and (c := const_int(left, namespace)) is not None:
            name, kind = rp, _FLIPPED.get(type(op))  # c < p  is  p > c
        else:
            return None
        if kind is ast.Lt:
            out.append((name, None, c - 1))
        elif kind is ast.LtE:
            out.append((name, None, c))
        elif kind is ast.Gt:
            out.append((name, c + 1, None))
        elif kind is ast.GtE:
            out.append((name, c, None))
        elif kind is ast.Eq:
            out.append((name, c, c))
        else:
            return None
    return out


def _facts(test: ast.expr, params, namespace):
    if isinstance(test, ast.BoolOp) and isinstance(test.op, ast.And):
        parts = [_facts(v, params, namespace) for v in test.values]
        return None if any(p is None for p in parts) else [f for p in parts for f in p]
    if isinstance(test, ast.Compare):
        return _compare_facts(test, params, namespace)
    return None


def leading_asserts(fdef: ast.FunctionDef) -> list[ast.Assert]:
    body = fdef.body
    i = 1 if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) else 0
    run = []
    while i < len(body) and isinstance(body[i], ast.Assert):
        run.append(body[i])
        i += 1
    return run


def parameter_bounds(fdef: ast.FunctionDef, params, namespace: dict, error):
    """({param: [lo|None, hi|None, [assert statements]]}, [recognised assert statements]).

    `params`: the parameter names an assert may bound.  `error(message, node)` builds the exception
    raised for contradictory asserts."""
    bounds: dict = {}
    used = []
    for stmt in leading_asserts(fdef):
        facts = _facts(stmt.test, params, namespace)
        if facts is None:
            continue
        used.append(stmt)
        for name, lo, hi in facts:
            b = bounds.setdefault(name, [None, None, []])
            if lo is not None:
                b[0] = lo if b[0] is None else max(b[0], lo)
            if hi is not None:
                b[1] = hi if b[1] is None else min(b[1], hi)
            if stmt not in b[2]:
                b[2].append(stmt)
            if b[0] is not None and b[1] is not None and b[0] > b[1]:
                raise error(f"the asserts on parameter {name!r} allow no value (lower bound {b[0]} > upper bound {b[1]})", stmt)
    return bounds, used
