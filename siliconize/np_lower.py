# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""NumPy scalars and fixed-shape NumPy arrays, lowered to the integer IR.

A function may use NumPy integer types as annotations::

    import numpy as np
    from siliconize import NDArray

    def mac(x: NDArray[np.int8, 4], w: NDArray[np.int8, 4], b: np.int16) -> np.int16:
        return np.dot(x.astype(np.int16), w) + b

Inside such a function NumPy values behave **exactly as NumPy computes them** (the user's
function, run with real NumPy, is the golden model):

* every operation on NumPy integers produces NumPy's result dtype and wraps around in it
  (``np.int8(127) + np.int8(1) == -128``).  The result dtype is not hard-coded here: the
  installed NumPy (>= 2.0, NEP 50 promotion) is asked what it computes for the operand types
  (:func:`_probe`).  The IR computes the exact integer result and wraps it with a ``cast`` node,
  which is exactly modular arithmetic in the result dtype;
* Python ints are "weak" (NEP 50): ``np.int8(x) + 1`` is an int8.  NumPy raises OverflowError
  when such a Python int does not fit the result dtype, so the compiler requires a proof that it
  fits (a constant, or a value whose range fits) and raises a CompileError otherwise;
* ``//`` and ``%`` by zero give 0 (NumPy's integer semantics, with a RuntimeWarning in Python);
  shifts by an amount outside ``[0, bits)`` give 0 (``<<``) or the sign (``>>``), as NumPy does;
* comparisons are exact (NumPy compares mixed signed/unsigned and Python ints exactly) and give
  ``np.bool_``;  ``np.bool_`` arithmetic is logical (``+`` is or, ``*`` is and).

Anything whose NumPy semantics are unclear or value-dependent is a CompileError: floats,
operations NumPy rejects (``np.bool_ - np.bool_``, int64 with uint64 which NumPy computes in
float64), Python bools mixed with ``np.bool_`` (the compiler cannot tell a Python bool from an
int there), values whose NumPy type depends on the branch taken (``x if c else 0``) when that
type matters, aliasing that NumPy would make visible (views from slicing/reshape/.T), ...

Arrays have a compile-time shape and dtype; every element is an IR node (C order).  Their
semantics (slicing, reshape, transpose, broadcasting) are derived by applying the very same
operation with NumPy to an array of element *indices*, so they cannot drift from NumPy's.

NumPy is imported lazily: siliconize works without it, and only code that uses NumPy needs it.
"""

from __future__ import annotations

import ast
import functools
import itertools
import operator
import sys
import warnings

from . import ir
from .types import HWType

PY = "py"  # type tag of a plain Python int/bool value (an ir.Node)


def numpy():
    import numpy as np

    if int(np.__version__.split(".")[0]) < 2:
        raise ImportError(f"siliconize's NumPy support follows NumPy 2 promotion rules (NEP 50); found NumPy "
                          f"{np.__version__}, please upgrade to numpy>=2.0")
    return np


def _loaded():
    """The numpy module if the user's program imported it (never imports it ourselves)."""
    return sys.modules.get("numpy")


def hw_of(dtype) -> HWType:
    if dtype.kind == "b":
        return HWType(1, False)
    return HWType(dtype.itemsize * 8, dtype.kind == "i")


def dtype_name(dtype) -> str:
    return "bool" if dtype.kind == "b" else dtype.name


def as_dtype(obj):
    """The np.dtype of a NumPy scalar type (np.int8, np.bool_, ...), else None."""
    np = _loaded()
    if np is None or not (isinstance(obj, type) and issubclass(obj, np.generic)):
        return None
    dt = np.dtype(obj)
    if dt.kind not in "iub":
        raise ValueError(f"NumPy type {dt} is floating-point: arrays of floats are not supported yet (np.float16/32/64 "
                         "scalars are); NumPy integer types are np.int8 ... np.uint64 and np.bool_")
    return dt


# -- annotations ------------------------------------------------------------------------------

class NpScalarType:
    """A NumPy scalar port: ``x: np.int8`` (the function receives ``np.int8(v)``)."""

    def __init__(self, dtype):
        self.dtype = dtype
        self.hw = hw_of(dtype)


class NDArrayType:
    """A fixed-shape NumPy array port: ``NDArray[np.int8, 4]`` or ``NDArray[np.int8, (2, 3)]``.

    In Python the function receives an ``np.ndarray`` of that dtype and shape; in hardware it is
    ports like an ``Array`` of ``length`` elements of type ``elem`` (``x_0`` ... in C order).
    """

    def __init__(self, dtype, shape):
        shape = (shape,) if isinstance(shape, int) else shape
        if not (isinstance(shape, tuple) and shape and all(isinstance(n, int) and n >= 1 for n in shape)):
            raise ValueError(f"NDArray shape must be a positive integer or a tuple of them, got {shape!r}")
        from .floats import float_annotation

        self.ftype = float_annotation(dtype)  # np.float16/32/64: elements are float bit patterns (np_float.py)
        dt = numpy().dtype(self.ftype.np) if self.ftype else as_dtype(dtype)
        if dt is None:
            raise ValueError(f"NDArray element type must be a NumPy type such as np.int8 or np.float32, got {dtype!r}")
        self.dtype = dt
        self.shape = shape
        self.elem = self.ftype.raw_type if self.ftype else hw_of(dt)
        self.length = _size(shape)

    def __repr__(self):
        return f"NDArray[np.{dtype_name(self.dtype)}, {self.shape[0] if len(self.shape) == 1 else self.shape}]"


class _NDArrayFactory:
    def __getitem__(self, key) -> NDArrayType:
        if not (isinstance(key, tuple) and len(key) == 2):
            raise TypeError("use NDArray[dtype, shape], e.g. NDArray[np.int8, 4] or NDArray[np.int8, (4, 4)]")
        return NDArrayType(*key)


NDArray = _NDArrayFactory()


def np_annotation(ann):
    """NpScalarType / NDArrayType for a NumPy annotation (np.int8, NDArray[np.int8, 4]), else None."""
    if isinstance(ann, NDArrayType):
        return ann
    np = _loaded()
    if np is not None and ann is np.ndarray:
        raise ValueError("a NumPy array annotation needs a dtype and a fixed shape: use NDArray[np.int8, (4,)]")
    from .floats import float_annotation

    if float_annotation(ann) is not None:  # np.float16/32/64: a float port (siliconize.floats)
        return float_annotation(ann)
    dt = as_dtype(ann)
    return None if dt is None else NpScalarType(dt)


# -- compile-time values ----------------------------------------------------------------------

class NpScalar:
    """A NumPy scalar: an IR node plus its possible types.

    ``alts`` is the set of types the Python object may have, which is more than one when
    if-conversion merged different types (``x if c else 0`` is an np.int8 *or* a Python int).
    The value is exact either way; the type only matters when it changes what a later
    operation computes, which is then checked for every alternative (`_np_result_type`).
    """

    __slots__ = ("node", "alts")

    def __init__(self, node: ir.Node, alts):
        self.node = node
        self.alts = frozenset(alts)

    @property
    def dtype(self):
        (t,) = self.alts if len(self.alts) == 1 else (None,)
        return None if t == PY else t


class NpArray:
    """A NumPy array of compile-time shape: elements in C order; `prov` identifies its memory
    (views from slicing, reshape, .T, ... share it with their base, like Seq.prov for lists)."""

    __slots__ = ("shape", "dtype", "items", "prov")

    def __init__(self, shape, dtype, items, prov=None):
        from .frontend import _PROV

        self.shape = tuple(shape)
        self.dtype = dtype
        self.items = list(items)
        self.prov = frozenset([next(_PROV)]) if prov is None else prov


def is_np(v) -> bool:
    return isinstance(v, (NpScalar, NpArray))


def is_float_array(v) -> bool:
    """A NumPy float array: its items are bit patterns (np_float.py)."""
    return isinstance(v, NpArray) and v.dtype.kind == "f"


def _size(shape) -> int:
    n = 1
    for d in shape:
        n *= d
    return n


# -- NumPy's own answers, cached ----------------------------------------------------------------

_BIN_FUNCS = {
    "add": operator.add, "sub": operator.sub, "mul": operator.mul, "floordiv": operator.floordiv,
    "mod": operator.mod, "and": operator.and_, "or": operator.or_, "xor": operator.xor,
    "lshift": operator.lshift, "rshift": operator.rshift, "pow": operator.pow,
}


@functools.lru_cache(maxsize=None)
def _probe(kind: str, tags: tuple):
    """What NumPy computes for operands of these types: (dtype, None) or (None, error text)."""
    np = numpy()
    samples = [1 if t == PY else t.type(1) for t in tags]
    funcs = dict(_BIN_FUNCS, maximum=np.maximum, minimum=np.minimum, clip=np.clip,
                 where=lambda x, y: np.where(True, x, y),
                 dot=lambda x, y: np.dot(np.ones(1, x.dtype), np.ones(1, y.dtype)),
                 sum=lambda x: np.sum(np.ones(1, x.dtype)))
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")
        try:
            r = funcs[kind](*samples)
        except Exception as exc:  # noqa: BLE001 - reported as a compile error
            return None, f"{type(exc).__name__}: {exc}"
    return np.asarray(r).dtype, None


def _index_array(shape):
    return numpy().arange(_size(shape)).reshape(shape)


_AST_BINOPS = {
    ast.Add: "add", ast.Sub: "sub", ast.Mult: "mul", ast.FloorDiv: "floordiv", ast.Mod: "mod",
    ast.BitAnd: "and", ast.BitOr: "or", ast.BitXor: "xor", ast.LShift: "lshift", ast.RShift: "rshift",
    ast.Pow: "pow",
}
_SYMBOL = {"add": "+", "sub": "-", "mul": "*", "floordiv": "//", "mod": "%", "and": "&", "or": "|", "xor": "^",
           "lshift": "<<", "rshift": ">>", "pow": "**", "maximum": "np.maximum", "minimum": "np.minimum",
           "where": "np.where", "clip": "np.clip"}
_NOVALUE = object()


class NumpyLowering:
    """Mixin for frontend.Compiler: NumPy scalars and arrays (see the module docstring)."""

    # -- small helpers ------------------------------------------------------------------------
    def _np_cast(self, node: ir.Node, dt) -> ir.Node:
        """`node` converted to `dt` like a C cast: wrap-around (IR `cast`), or truthiness for bool."""
        if dt.kind == "b":
            return self.truthy(node, None)
        return self.graph.op("cast", node, type=hw_of(dt))

    def _np_require_fit(self, node, dt, where, what="Python integer"):
        t = hw_of(dt)
        lo, hi, _ = self.refine(node)
        if lo <= hi and not (t.min <= lo and hi <= t.max):
            val = f"{lo}" if lo == hi else f"in [{lo}, {hi}]"
            raise self.error(
                f"{what} {val} may be out of bounds for {dtype_name(dt)}; NumPy raises OverflowError for it. "
                f"Convert explicitly (np.{dtype_name(dt)}(x) wraps a NumPy value) or guard/clamp the value", where)

    @staticmethod
    def _maybe_pybool(node: ir.Node, depth=0) -> bool:
        """Might this Python value be a bool rather than an int (the IR does not tell them apart)?"""
        if depth > 8 or node.op in ir.COMPARE_OPS:
            return True
        if node.op == "mux":
            return all(NumpyLowering._maybe_pybool(a, depth + 1) for a in node.args[1:])
        if node.op in ("and", "or", "xor"):
            return all(NumpyLowering._maybe_pybool(a, depth + 1) for a in node.args)
        return False

    def _np_tags(self, v, where):
        if isinstance(v, NpScalar):
            return v.alts
        if isinstance(v, NpArray):
            return frozenset([v.dtype])
        if isinstance(v, ir.Node):
            return frozenset([PY])
        raise self._np_bad_operand(v, where)

    def _np_bad_operand(self, v, where):
        from .fixed_lower import FloatConst
        from .frontend import Seq

        if isinstance(v, FloatConst):
            return self.error("floats are not supported with NumPy values (NumPy would compute in floating point)",
                              where)
        if isinstance(v, Seq):
            return self.error("a Python list/tuple cannot be combined with NumPy values here (NumPy would convert it "
                              "with its own dtype rules); make it an array explicitly: np.array(xs, dtype=np.int8)",
                              where)
        return self.error("this value cannot be combined with NumPy values; convert it explicitly", where)

    def _np_parts(self, v, where):
        """(items, shape) of an operand: arrays as they are, scalars as shape ()."""
        if isinstance(v, NpArray):
            return v.items, v.shape
        if isinstance(v, NpScalar):
            return [v.node], ()
        if isinstance(v, ir.Node):
            return [v], ()
        raise self._np_bad_operand(v, where)

    def _np_make(self, shape, dt, items, prov=None):
        if shape == ():
            return NpScalar(items[0], [dt])
        return NpArray(shape, dt, items, prov)

    def _np_broadcast(self, shapes, where):
        np = numpy()
        try:
            out = np.broadcast_shapes(*shapes)
        except ValueError as exc:
            raise self.error(f"shapes {', '.join(str(s) for s in shapes)} cannot be broadcast together "
                             f"(NumPy raises ValueError: {exc})", where) from None
        return tuple(out), [np.broadcast_to(_index_array(s), out).ravel().tolist() for s in shapes]

    def _np_result_type(self, kind, operands, where):
        """NumPy's result dtype for `kind` applied to `operands`, the same for every possible type of each
        operand; Python ints are checked to fit it (NumPy raises OverflowError otherwise)."""
        tag_sets = [self._np_tags(v, where) for v in operands]
        results = set()
        for combo in itertools.product(*[sorted(s, key=str) for s in tag_sets]):
            if all(t == PY for t in combo):
                results.add(PY)
                continue
            for t, v in zip(combo, operands):
                if t == PY and any(u != PY and u.kind == "b" for u in combo):
                    node = v.node if isinstance(v, NpScalar) else v
                    if node.lo >= 0 and node.hi <= 1:
                        raise self.error(
                            "a Python bool/int (0 or 1) combined with np.bool_: NumPy treats Python bools and ints "
                            "differently here and the compiler cannot tell which this is; convert it explicitly, "
                            "e.g. np.bool_(x) or np.int64(x)", where)
            dt, err = _probe(kind, tuple(combo))
            types = ", ".join("Python int" if t == PY else dtype_name(t) for t in combo)
            if err is not None:
                raise self.error(f"NumPy does not support {_SYMBOL.get(kind, kind)} for ({types}): {err}", where)
            if dt.kind not in "iub":
                raise self.error(f"NumPy computes {_SYMBOL.get(kind, kind)} of ({types}) as {dt} (floating point), "
                                 "which is not supported in hardware; convert an operand explicitly, e.g. to np.int64",
                                 where)
            results.add(dt)
        if len(results) != 1:
            raise self._np_ambiguous(results, where)
        (r,) = results
        if r != PY:
            for v, tags in zip(operands, tag_sets):
                if PY in tags:
                    for node in self._np_parts(v, where)[0]:
                        self._np_require_fit(node, r, where)
        return r

    def _np_ambiguous(self, results, where):
        names = sorted("a Python int" if t == PY else f"np.{dtype_name(t)}" for t in results)
        return self.error(
            f"the result type depends on the branch taken ({' or '.join(names)}): an operand is a NumPy value on some "
            "paths and a different type on others, and NumPy computes differently for each. Make every branch produce "
            "the same type, e.g. np.int8(0) instead of 0", where)

    # -- operators ------------------------------------------------------------------------------
    def np_binop(self, op: ast.operator, left, right, where):
        if is_float_array(left) or is_float_array(right):
            return self.npf_binop(op, left, right, where)
        if isinstance(op, ast.MatMult):
            return self._np_matmul(left, right, where, "@")
        if isinstance(op, ast.Div):
            raise self.error("/ on NumPy integers gives float64 in NumPy, which is not supported in hardware; "
                             "use // for floor division", where)
        kind = _AST_BINOPS.get(type(op))
        if kind is None:
            raise self.error(f"operator {type(op).__name__} is not supported for NumPy values", where)
        return self._np_elementwise(kind, [left, right], where)

    def _np_elementwise(self, kind, operands, where, r=None):
        """`kind` element by element with broadcasting, in NumPy's result dtype `r` (computed if not given)."""
        if r is None:
            r = self._np_result_type(kind, operands, where)
        if r == PY:  # only Python values: NumPy would convert them with its default dtype
            raise self.error(f"{_SYMBOL[kind]} needs at least one NumPy operand here", where)
        parts = [self._np_parts(v, where) for v in operands]
        shape, maps = self._np_broadcast([p[1] for p in parts], where)
        items = [self._np_elem(kind, [p[0][m[k]] for p, m in zip(parts, maps)], r, where) for k in range(_size(shape))]
        return self._np_make(shape, r, items)

    def _np_elem(self, kind, args, r, where) -> ir.Node:
        """One element: the exact result, wrapped in the result dtype `r`."""
        g = self.graph
        if kind in ("maximum", "minimum"):
            x, y = args
            return g.op("mux", g.op("gt" if kind == "maximum" else "lt", y, x), y, x)
        if kind == "where":
            c, x, y = args
            return g.op("mux", self.truthy(c, where), x, y)
        if kind == "clip":  # np.clip == minimum(maximum(x, lo), hi)
            x, lo, hi = args
            return self._np_elem("minimum", [self._np_elem("maximum", [x, lo], r, where), hi], r, where)
        x, y = args
        if r.kind == "b":
            ops = {"add": "or", "or": "or", "mul": "and", "and": "and", "xor": "xor"}
            if kind not in ops:
                raise self.error(f"{_SYMBOL[kind]} on np.bool_ values is not supported", where)
            return g.op(ops[kind], x, y)
        if kind in ("floordiv", "mod"):
            return self._np_cast(self._np_divide(kind, x, y, where), r)
        if kind in ("lshift", "rshift"):
            return self._np_shift(kind, x, y, r, where)
        if kind == "pow":
            return self._np_pow(x, y, r, where)
        return self._np_cast(g.op(kind, x, y), r)

    def _np_divide(self, kind, x, y, where):
        """Python's exact // or %, except that NumPy gives 0 for a zero divisor (frontend.divide does the rest)."""
        g = self.graph
        op = ast.FloorDiv() if kind == "floordiv" else ast.Mod()
        lo, hi, excl = self.refine(y)
        if lo > hi:
            return g.const(0)
        if not (lo <= 0 <= hi) or 0 in excl:
            return self.divide(op, x, y, where)
        if lo == hi == 0:
            self.graph.warnings.append(f"line {getattr(where, 'lineno', '?')}: NumPy integer {_SYMBOL[kind]} by zero "
                                       "gives 0 (with a RuntimeWarning in Python)")
            return g.const(0)
        zero = g.op("eq", y, g.const(0))
        with self.guarded(zero, False):
            q = self.divide(op, x, y, where)
        return g.op("mux", zero, g.const(0), q)

    def _np_shift(self, kind, x, y, r, where):
        """NumPy shifts: amounts outside [0, bits) give 0 (<<) or the sign (>>); frontend.var_shift does the rest."""
        g = self.graph
        bits = hw_of(r).width
        out_of_range = g.op("shr", x, k=bits) if kind == "rshift" else g.const(0)
        lo, hi, _ = self.refine(y)
        if lo > hi or (lo == hi and not 0 <= lo < bits):
            return out_of_range
        op = ast.LShift() if kind == "lshift" else ast.RShift()
        if 0 <= lo and hi < bits:
            return self._np_cast(self.var_shift(op, x, y, where), r)
        ok = g.op("and", g.op("ge", y, g.const(0)), g.op("lt", y, g.const(bits)))
        with self.guarded(ok, True):
            s = self.var_shift(op, x, y, where)
        return g.op("mux", ok, self._np_cast(s, r), out_of_range)

    def _np_pow(self, x, y, r, where):
        g = self.graph
        if not y.is_const:
            raise self.error("** on NumPy integers needs a constant exponent", where)
        k = y.attrs["value"]
        if k < 0:
            raise self.error("NumPy raises ValueError for integers to negative integer powers", where)
        result, base = g.const(1), x
        while k:  # square-and-multiply, wrapping like NumPy after every multiplication
            if k & 1:
                result = self._np_cast(g.op("mul", result, base), r)
            k >>= 1
            if k:
                base = self._np_cast(g.op("mul", base, base), r)
        return self._np_cast(result, r)

    def np_unary(self, op: ast.unaryop, v, where):
        g = self.graph
        if isinstance(op, ast.Not):
            return g.op("eq", self.truthy(v, where), g.const(0))  # a Python bool
        if is_float_array(v):
            return self.npf_unary(op, v, where)
        tags = self._np_tags(v, where)
        if len(tags) != 1:
            raise self._np_ambiguous(tags, where)
        (r,) = tags
        items, shape = self._np_parts(v, where)
        if isinstance(op, ast.Invert):
            out = [g.op("xor", x, g.const(1)) if r.kind == "b" else self._np_cast(g.op("inv", x), r) for x in items]
            return self._np_make(shape, r, out)
        if r.kind == "b":
            raise self.error("NumPy does not support unary - or + on np.bool_ (use ~ or np.logical_not)", where)
        if isinstance(op, ast.UAdd):
            return v
        return self._np_make(shape, r, [self._np_cast(g.op("neg", x), r) for x in items])

    def np_abs(self, v, where):
        if is_float_array(v):
            return self.npf_abs(v, where)
        tags = self._np_tags(v, where)
        if len(tags) != 1:
            raise self._np_ambiguous(tags, where)
        (r,) = tags
        if r.kind in "bu":
            return v
        g = self.graph
        items, shape = self._np_parts(v, where)
        out = [self._np_cast(g.op("mux", g.op("lt", x, g.const(0)), g.op("neg", x), x), r) for x in items]
        return self._np_make(shape, r, out)

    def np_compare(self, opname: str, left, right, where):
        """Exact comparison (NumPy compares mixed signedness and Python ints exactly): np.bool_ result(s)."""
        if is_float_array(left) or is_float_array(right):
            return self.npf_compare(opname, left, right, where)
        tl, tr = self._np_tags(left, where), self._np_tags(right, where)
        bool_dt = numpy().dtype(bool)
        alts = {PY if (a == PY and b == PY) else bool_dt for a in tl for b in tr}
        (litems, lshape), (ritems, rshape) = self._np_parts(left, where), self._np_parts(right, where)
        shape, (ml, mr) = self._np_broadcast([lshape, rshape], where)
        items = [self.graph.op(opname, litems[ml[k]], ritems[mr[k]]) for k in range(_size(shape))]
        return NpScalar(items[0], alts) if shape == () else NpArray(shape, bool_dt, items)

    def np_truthy(self, v, where) -> ir.Node:
        if isinstance(v, NpArray):
            raise self.error("the truth value of a NumPy array is ambiguous (NumPy raises ValueError); "
                             "use .any() or .all()", where)
        return self.truthy(v.node, where)

    def np_select(self, cond: ir.Node, x, y, where):
        """`x if cond else y` (if-conversion) where x or y is a NumPy value."""
        if cond.is_const:  # decided at compile time: Python gets exactly that object
            return x if cond.attrs["value"] else y
        if x is y:
            return x
        g = self.graph
        if isinstance(x, NpArray) or isinstance(y, NpArray):
            if not (isinstance(x, NpArray) and isinstance(y, NpArray) and x.shape == y.shape and x.dtype == y.dtype):
                raise self.error("both branches must produce NumPy arrays of the same shape and dtype", where)
            return NpArray(x.shape, x.dtype, [g.op("mux", cond, a, b) for a, b in zip(x.items, y.items)],
                           x.prov | y.prov)
        tags = self._np_tags(x, where) | self._np_tags(y, where)
        return NpScalar(g.op("mux", cond, self._np_parts(x, where)[0][0], self._np_parts(y, where)[0][0]), tags)

    def np_select_index(self, index: ir.Node, lo: int, cands: list, where):
        """Run-time `xs[i]` on a Python list holding NumPy scalars."""
        if any(isinstance(c, NpArray) for c in cands):
            raise self.error("a list of NumPy arrays cannot be indexed by a run-time value", where)
        tags = frozenset().union(*(self._np_tags(c, where) for c in cands))
        nodes = [self._np_parts(c, where)[0][0] for c in cands]
        return NpScalar(self.graph.op("sel", index, *nodes, lo=lo), tags)

    def np_port_value(self, value, where):
        """A returned value as port values: NumPy scalars become nodes, arrays a flat list (C order)."""
        from .frontend import Seq

        if isinstance(value, NpScalar):
            return value.node
        if isinstance(value, NpArray):
            return Seq(self.np_elements(value), "list")
        if isinstance(value, Seq) and any(is_np(x) for x in value.items):
            return Seq([self.np_port_value(x, where) for x in value.items], value.kind, value.prov)
        return value

    def np_index_node(self, v, where) -> ir.Node:
        """A value used as a Python index / range bound (NumPy integers support __index__)."""
        if isinstance(v, NpScalar):
            if any(t != PY and t.kind == "b" for t in v.alts):
                raise self.error("np.bool_ cannot be used as an index", where)
            return v.node
        return self.as_node(v, where)

    # -- module-level constants ---------------------------------------------------------------
    def np_from_python(self, obj, name, where):
        np = _loaded()
        if np is None or not isinstance(obj, (np.ndarray, np.generic)):
            return NotImplemented
        from .frontend import GLOBAL_PROV, _PROV

        if obj.dtype.kind == "f" and obj.ndim >= 1 and obj.size:  # float weights: constant bit patterns
            from .floats import np_float_type

            t = np_float_type(obj.dtype)
            bits = obj.view(f"uint{t.width}").ravel().tolist()
            return NpArray(obj.shape, obj.dtype, [self.graph.const(b) for b in bits],
                           frozenset([GLOBAL_PROV, next(_PROV)]))
        if obj.dtype.kind not in "iub" or obj.ndim == 0 and isinstance(obj, np.ndarray) or obj.size == 0:
            raise self.error(f"global {name!r}: only NumPy integer/bool scalars and non-empty arrays can be used in "
                             f"hardware (it has dtype {obj.dtype}, shape {obj.shape})", where)
        if isinstance(obj, np.generic):
            return NpScalar(self.graph.const(int(obj)), [obj.dtype])
        return NpArray(obj.shape, obj.dtype, [self.graph.const(int(x)) for x in obj.ravel().tolist()],
                       frozenset([GLOBAL_PROV, next(_PROV)]))

    # -- statements -----------------------------------------------------------------------------
    def _np_check_mutable(self, arr: NpArray, env: dict, where):
        self.check_unaliased(arr.prov, env, where, "NumPy array", "`w = W.copy()`", ".copy()")

    def np_assign_subscript(self, target: ast.Subscript, value, env: dict):
        """`a[idx] = value` for a NumPy array `a` bound to a local name."""
        if not isinstance(target.value, ast.Name):
            raise self.error("only a NumPy array variable can be assigned by index; write a[i, j] = v "
                             "instead of a[i][j] = v", target)
        arr = self.lookup(target.value.id, env, target)
        self._np_check_mutable(arr, env, target)
        items = list(arr.items)
        for positions, cond in self._np_index_plan(arr, target.slice, env, target)[0]:
            new = self._np_convert_for_store(value, arr.dtype, positions.shape, target)
            for p, v in zip(positions.ravel().tolist(), new):
                items[p] = v if cond is None else self.graph.op("mux", cond, v, items[p])
        env[target.value.id] = NpArray(arr.shape, arr.dtype, items, arr.prov)

    def _np_convert_for_store(self, value, dt, shape, where) -> list:
        """Element values for storing `value` into positions of `shape` of a `dt` array."""
        if dt.kind == "f":
            return self.npf_store(value, dt, shape, where)
        if isinstance(value, NpArray):  # cast like astype (wraps)
            try:
                m = numpy().broadcast_to(_index_array(value.shape), shape).ravel().tolist()
            except ValueError:
                raise self.error(f"cannot store an array of shape {value.shape} into a selection of shape {shape} "
                                 "(NumPy raises ValueError)", where) from None
            return [self._np_cast(value.items[k], dt) for k in m]
        return [self._np_store_scalar(value, dt, where)] * _size(shape)

    def _np_store_scalar(self, v, dt, where) -> ir.Node:
        """A scalar stored into a `dt` array: NumPy raises OverflowError if it does not fit, so it must."""
        node = self._np_parts(v, where)[0][0]
        if dt.kind == "b":
            return self._np_cast(node, dt)
        self._np_require_fit(node, dt, where, "stored value")
        return node

    def np_aug_assign_name(self, stmt: ast.AugAssign, current: NpArray, rhs, env: dict):
        """`a += b` on an array modifies it in place."""
        self._np_check_mutable(current, env, stmt)
        env[stmt.target.id] = self.np_inplace(stmt.op, current, rhs, stmt)

    def np_inplace(self, op, current: NpArray, rhs, where) -> NpArray:
        """The result of `current OP= rhs`, stored back into `current`'s dtype (casting='same_kind')."""
        if is_float_array(current):
            return self.npf_inplace(op, current, rhs, where)
        kind = _AST_BINOPS.get(type(op))
        if kind is None:
            raise self.error(f"in-place {type(op).__name__} is not supported for NumPy arrays", where)
        result = self._np_elementwise(kind, [current, rhs], where)
        r = result.dtype
        if not numpy().can_cast(r, current.dtype, "same_kind"):
            raise self.error(f"NumPy cannot store the {dtype_name(r)} result of this in-place operation into the "
                             f"{dtype_name(current.dtype)} array (casting rule 'same_kind'); write a = a {_SYMBOL[kind]} b "
                             "or convert explicitly", where)
        items, shape = self._np_parts(result, where)
        if shape != current.shape:
            raise self.error(f"in-place result of shape {shape} does not fit the array of shape {current.shape} "
                             "(NumPy raises ValueError)", where)
        return NpArray(current.shape, current.dtype, [self._np_cast(x, current.dtype) for x in items], current.prov)

    # -- indexing -------------------------------------------------------------------------------
    def _np_index_plan(self, arr: NpArray, slice_ast, env, where):
        """([(element positions, condition)], run-time index node, its values): the flat positions the index
        selects (computed by NumPy on an array of positions), for each possible value of the (at most one)
        run-time integer index."""
        elts = slice_ast.elts if isinstance(slice_ast, ast.Tuple) else [slice_ast]
        if len(elts) > len(arr.shape):
            raise self.error(f"too many indices for an array with {len(arr.shape)} dimension(s) "
                             "(NumPy raises IndexError)", where)
        key, runtime = [], None
        for axis, e in enumerate(elts):
            if isinstance(e, ast.Slice):
                key.append(self.const_slice(e, env))
                continue
            if isinstance(e, ast.Constant) and (not isinstance(e.value, int) or isinstance(e.value, bool)):
                raise self.error("None, ... and bool indexes are not supported on NumPy arrays (a bool index is a "
                                 "mask in NumPy)", e)
            v = self.lower_expr(e, env)
            if isinstance(v, NpArray):
                raise self.error("indexing with an array (fancy or mask indexing) is not supported", e)
            if isinstance(v, ir.Node) and self._maybe_pybool(v) and not (
                    isinstance(e, ast.Call) and isinstance(e.func, ast.Name) and e.func.id == "int"):
                raise self.error("this index may be a Python bool, which NumPy treats as a mask, not as 0/1; "
                                 "convert it with int(...)", e)
            node = self.np_index_node(v, e)
            if node.is_const:
                key.append(node.attrs["value"])
                continue
            if runtime is not None:
                raise self.error("only one run-time index per subscript is supported", e)
            values = self._index_range(arr.shape[axis], node, e)
            runtime = (axis, node, values or [0])
            key.append(None)
        idx = _index_array(arr.shape)

        def positions(k):
            try:
                return numpy().asarray(idx[tuple(k)])
            except IndexError as exc:
                raise self.error(f"index out of range: {exc} (NumPy raises IndexError)", where) from None

        if runtime is None:
            return [(positions(key), None)], None, None
        axis, node, values = runtime
        g = self.graph
        cond = (lambda v: g.op("eq", node, g.const(v))) if len(values) > 1 else (lambda v: None)
        return [(positions(key[:axis] + [v] + key[axis + 1:]), cond(v)) for v in values], node, values

    def np_getitem(self, arr, slice_ast, env, where):
        if isinstance(arr, NpScalar):
            raise self.error("NumPy scalars cannot be indexed", where)
        plan, index, values = self._np_index_plan(arr, slice_ast, env, where)
        shape = plan[0][0].shape
        columns = [[arr.items[p] for p in positions.ravel().tolist()] for positions, _ in plan]
        if len(plan) == 1:
            items = columns[0]
        else:  # one run-time index: a mux tree / case ROM per element, exactly like a list (frontend)
            by_value, lo = dict(zip(values, columns)), values[0]
            items = [self._select_index(index, lo, [by_value.get(v, columns[0])[k] for v in range(lo, values[-1] + 1)],
                                        where) for k in range(_size(shape))]
        if shape == ():
            return self.np_element(items[0], arr.dtype)
        return NpArray(shape, arr.dtype, items, arr.prov)  # basic indexing gives a view

    def np_axis0_items(self, v, where) -> list:
        """What iterating over (or unpacking) an array gives: scalars, or row views."""
        if not isinstance(v, NpArray):
            raise self.error("NumPy scalars are not iterable", where)
        if len(v.shape) == 1:
            return [self.np_element(x, v.dtype) for x in v.items]
        m = len(v.items) // v.shape[0]
        return [NpArray(v.shape[1:], v.dtype, v.items[i * m:(i + 1) * m], v.prov) for i in range(v.shape[0])]

    def np_attribute(self, base, attr, where):
        from .frontend import Seq

        if isinstance(base, NpArray) and attr == "shape":
            return Seq([self.graph.const(n) for n in base.shape], "tuple")
        if isinstance(base, NpArray) and attr == "T":
            return self._np_rearrange(base, lambda a: a.T, where)
        raise self.error(f"attribute {attr!r} is not supported here (supported: .shape, .T)", where)

    def _np_rearrange(self, arr: NpArray, fn, where):
        """A view: `fn` (reshape, transpose) applied by NumPy to the element positions."""
        try:
            positions = fn(_index_array(arr.shape))
        except ValueError as exc:
            raise self.error(f"NumPy raises ValueError: {exc}", where) from None
        return NpArray(positions.shape, arr.dtype, [arr.items[p] for p in positions.ravel().tolist()], arr.prov)

    # -- calls ----------------------------------------------------------------------------------
    def _np_static(self, expr, env):
        """The Python object an expression like `np.dot` / `np.int8` names, else _NOVALUE."""
        if isinstance(expr, ast.Name):
            if expr.id in env or not hasattr(self.module, expr.id):
                return _NOVALUE
            return getattr(self.module, expr.id)
        if isinstance(expr, ast.Attribute):
            base = self._np_static(expr.value, env)
            if base is _NOVALUE or type(base).__name__ != "module":
                return _NOVALUE
            return getattr(base, expr.attr, _NOVALUE)
        return _NOVALUE

    def _np_dtype_arg(self, expr, env, where, required=True, floats=False):
        if expr is None:
            if required:
                raise self.error("dtype= is required (NumPy would choose a default dtype)", where)
            return None
        from .floats import float_annotation

        obj = self._np_static(expr, env)
        if floats and float_annotation(obj) is not None:
            return numpy().dtype(float_annotation(obj).np)
        try:
            dt = as_dtype(obj)
        except ValueError as exc:
            raise self.error(str(exc), expr) from None
        if dt is None:
            raise self.error("dtype must be a NumPy integer type such as np.int8", expr)
        return dt

    def _np_bind(self, e: ast.Call, name: str, params: list, required: int):
        """Map the call's arguments onto `params` (AST nodes); unknown or missing ones are errors."""
        if len(e.args) > len(params) or any(isinstance(a, ast.Starred) for a in e.args):
            raise self.error(f"{name}() takes at most {len(params)} arguments here", e)
        bound = dict(zip(params, e.args))
        for k in e.keywords:
            if k.arg not in params or k.arg in bound:
                raise self.error(f"{name}(): unsupported or repeated argument {k.arg!r} "
                                 f"(supported: {', '.join(params)})", k)
            bound[k.arg] = k.value
        missing = [p for p in params[:required] if p not in bound]
        if missing:
            raise self.error(f"{name}() needs {', '.join(missing)}", e)
        return bound

    def _np_const_ints(self, exprs, env, where) -> tuple:
        """Compile-time integers (a shape) from argument expressions; a tuple/list argument is unpacked."""
        from .frontend import Seq

        values = []
        for x in exprs:
            v = self.lower_expr(x, env)
            for item in (v.items if isinstance(v, Seq) else [v]):
                node = self.np_index_node(item, x)
                if not node.is_const:
                    raise self.error("shapes must be compile-time constants", x)
                values.append(node.attrs["value"])
        return tuple(values)

    def np_lower_call(self, e: ast.Call, env: dict):
        """NumPy functions (np.dot, np.int8(...), ...) and methods of NumPy values; NotImplemented otherwise."""
        np = _loaded()
        if np is None:
            return NotImplemented
        obj = self._np_static(e.func, env)
        if obj is not _NOVALUE:
            if isinstance(obj, type) and issubclass(obj, np.generic):
                return self._np_convert_call(obj, e, env)
            if (getattr(obj, "__module__", None) or "").split(".")[0] != "numpy" and not isinstance(obj, np.ufunc):
                return NotImplemented
            handler = self._np_functions(np).get(obj)
            if handler is None:
                raise self.error(f"np.{getattr(obj, '__name__', '?')} is not supported in hardware (supported: "
                                 "dtype conversions such as np.int8(x), np.dot, np.matmul, np.sum, np.max, np.min, "
                                 "np.any, np.all, np.maximum, np.minimum, np.clip, np.where, np.zeros, np.array, and np.sqrt of floats)", e)
            return handler(e, env, None)
        if isinstance(e.func, ast.Attribute):
            base = self.lower_expr(e.func.value, env)
            if is_np(base):
                return self._np_method(base, e.func.attr, e, env)
        return NotImplemented

    def _np_functions(self, np):
        return {np.dot: self._np_call_dot, np.matmul: self._np_call_dot, np.sum: self._np_call_reduce,
                np.max: self._np_call_reduce, np.min: self._np_call_reduce, np.any: self._np_call_reduce,
                np.all: self._np_call_reduce, np.maximum: self._np_call_minmax, np.minimum: self._np_call_minmax,
                np.clip: self._np_call_clip, np.where: self._np_call_where, np.zeros: self._np_call_zeros,
                np.array: self._np_call_array, np.sqrt: self.npf_call_sqrt}

    def _np_method(self, base, attr, e, env):
        """a.f(args): methods with a NumPy function equivalent are that function with `a` first."""
        np = numpy()
        if attr == "astype":
            b = self._np_bind(e, ".astype", ["dtype"], 1)
            dt = self._np_dtype_arg(b["dtype"], env, e, floats=True)
            if dt.kind == "f" or is_float_array(base):
                return self.npf_astype(base, dt, e)
            if isinstance(base, NpScalar):
                if PY in base.alts:
                    raise self._np_ambiguous(base.alts, e)
                return NpScalar(self._np_cast(base.node, dt), [dt])
            return NpArray(base.shape, dt, [self._np_cast(x, dt) for x in base.items])  # a copy; wraps like C casts
        if isinstance(base, NpArray) and attr == "copy" and not (e.args or e.keywords):
            return NpArray(base.shape, base.dtype, base.items)
        if isinstance(base, NpArray) and attr == "reshape" and not e.keywords:
            shape = self._np_const_ints(e.args, env, e)
            return self._np_rearrange(base, lambda a: a.reshape(shape), e)
        func = {"sum": np.sum, "max": np.max, "min": np.min, "any": np.any, "all": np.all, "dot": np.dot,
                "clip": np.clip}.get(attr)
        if func is None:
            raise self.error(f"NumPy method .{attr}() is not supported in hardware", e)
        return self._np_functions(np)[func](e, env, base)

    def _np_args(self, e, env, name, params, required, self_value):
        """Bound arguments of a call or of a method call (whose object is `self_value`), lowered."""
        if self_value is None:
            b = self._np_bind(e, name, params, required)
        else:  # a.f(x, ...) == np.f(a, x, ...)
            b = self._np_bind(e, name, params[1:], max(required - 1, 0))
            b[params[0]] = _Value(self_value)
        values = {k: v.value if isinstance(v, _Value) else self.lower_expr(v, env)
                  for k, v in b.items() if k not in ("axis", "dtype")}  # those two are compile-time constants
        self.npf_reject(name, values.values(), e)
        return b, values

    def _np_call_minmax(self, e, env, self_value):
        name = e.func.attr if isinstance(e.func, ast.Attribute) else e.func.id
        kind = "maximum" if name == "maximum" else "minimum"
        _, v = self._np_args(e, env, f"np.{kind}", ["x1", "x2"], 2, self_value)
        return self._np_elementwise(kind, [v["x1"], v["x2"]], e)

    def _np_call_clip(self, e, env, self_value):
        # stricter than NumPy, which special-cases some out-of-range Python int bounds: they must fit here
        _, v = self._np_args(e, env, "np.clip", ["a", "a_min", "a_max"], 3, self_value)
        return self._np_elementwise("clip", [v["a"], v["a_min"], v["a_max"]], e)

    def _np_call_where(self, e, env, self_value):
        b, v = self._np_args(e, env, "np.where", ["condition", "x", "y"], 3, self_value)
        x, y = v["x"], v["y"]
        if self._np_result_type("where", [x, y], e) == PY:  # NumPy converts them with its default types
            x, y = self._np_strong_python(x, b["x"]), self._np_strong_python(y, b["y"])
        r = self._np_result_type("where", [x, y], e)
        return self._np_elementwise("where", [v["condition"], x, y], e, r)  # NumPy gives a 0-d array for scalars

    def _np_strong_python(self, v, src):
        """A Python int with no NumPy operand next to it: int64 (bool for True/False), as np.asarray does.
        The IR does not tell bools from ints, so the source must make it clear."""
        np = numpy()
        lit = src.operand if isinstance(src, ast.UnaryOp) and isinstance(src.op, ast.USub) else src
        if isinstance(lit, ast.Constant) and type(lit.value) is bool:
            return NpScalar(v, [np.dtype(bool)])
        if not (isinstance(lit, ast.Constant) and type(lit.value) is int) and v.lo >= 0 and v.hi <= 1:
            raise self.error("this Python value may be a bool or an int (0/1), which NumPy converts to different "
                             "dtypes; convert it explicitly, e.g. np.int64(x)", src)
        dt = np.dtype(np.int64)
        self._np_require_fit(v, dt, src)
        return NpScalar(v, [dt])

    def _np_call_reduce(self, e, env, self_value):
        np = numpy()
        name = e.func.attr if isinstance(e.func, ast.Attribute) else e.func.id
        params = ["a", "axis", "dtype"] if name == "sum" else ["a", "axis"]
        b, v = self._np_args(e, env, f"np.{name}", params, 1, self_value)
        a = v["a"]
        if not isinstance(a, NpArray):
            raise self.error(f"np.{name}() needs a NumPy array", e)
        idx = _index_array(a.shape)
        if "axis" not in b:
            groups, out_shape = [idx.ravel().tolist()], ()
        else:
            (axis,) = self._np_const_ints([b["axis"]], env, e)
            if not -len(a.shape) <= axis < len(a.shape):
                raise self.error(f"axis {axis} is out of bounds for an array of dimension {len(a.shape)}", e)
            moved = np.moveaxis(idx, axis, -1)
            out_shape, groups = moved.shape[:-1], moved.reshape(-1, moved.shape[-1]).tolist()
        items = []
        for grp in groups:
            terms = [a.items[p] for p in grp]
            if name == "sum":  # exact sum, wrapped once: equal to NumPy's wrapping accumulation
                r = self._np_dtype_arg(b.get("dtype"), env, e, required=False) or _probe("sum", (a.dtype,))[0]
                items.append(self._np_cast(self.op_tree("add", terms), r))
            elif name in ("max", "min"):
                r = a.dtype
                items.append(self._np_reduce_select(name, terms))
            else:
                r = np.dtype(bool)
                items.append(self.op_tree("and" if name == "all" else "or", [self.truthy(x, e) for x in terms]))
        return self._np_make(tuple(out_shape), r, items)

    def _np_reduce_select(self, name, terms):
        g = self.graph
        node = terms[0]
        for x in terms[1:]:
            node = g.op("mux", g.op("gt" if name == "max" else "lt", x, node), x, node)
        return node

    def _np_matmul(self, left, right, where, name):
        if not (isinstance(left, NpArray) and isinstance(right, NpArray)):
            raise self.error(f"{name} needs NumPy arrays here (NumPy converts a Python value with its default dtype; "
                             "use * for scalars)", where)
        r, err = _probe("dot", (left.dtype, right.dtype))
        if err is not None or r.kind not in "iu":
            raise self.error(f"{name} of {dtype_name(left.dtype)} and {dtype_name(right.dtype)} arrays is not "
                             f"supported: {err or r}", where)
        a, b = left, right
        if len(a.shape) > 2 or len(b.shape) > 2:
            raise self.error(f"{name} is supported for 1-D and 2-D arrays only", where)
        k = a.shape[-1]
        if k != (b.shape[0] if len(b.shape) == 1 else b.shape[-2]):
            raise self.error(f"{name}: shapes {a.shape} and {b.shape} are not aligned (NumPy raises ValueError)", where)
        rows = a.shape[0] if len(a.shape) == 2 else 1
        cols = b.shape[1] if len(b.shape) == 2 else 1
        g = self.graph
        # exact sums of exact products, wrapped once: equal to NumPy's wrapping accumulation
        items = [self._np_cast(self.op_tree("add", [g.op("mul", a.items[i * k + t], b.items[t * cols + j])
                                                 for t in range(k)]), r)
                 for i in range(rows) for j in range(cols)]
        shape = a.shape[:-1] + b.shape[1:]
        return self._np_make(shape, r, items)

    def _np_call_dot(self, e, env, self_value):
        name = "np.matmul" if getattr(e.func, "attr", getattr(e.func, "id", "")) == "matmul" else "np.dot"
        _, v = self._np_args(e, env, name, ["a", "b"], 2, self_value)
        return self._np_matmul(v["a"], v["b"], e, name)

    def _np_call_zeros(self, e, env, self_value):
        b = self._np_bind(e, "np.zeros", ["shape", "dtype"], 1)
        shape = self._np_const_ints([b["shape"]], env, e)
        dt = self._np_dtype_arg(b.get("dtype"), env, e, floats=True)  # an all-zero bit pattern is 0.0 too
        return NpArray(shape, dt, [self.graph.const(0)] * _size(shape))

    def _np_call_array(self, e, env, self_value):
        """np.array(nested lists, dtype=...): rectangular nesting, every element must fit the dtype."""
        from .frontend import Seq

        b = self._np_bind(e, "np.array", ["object", "dtype"], 2)
        seq, dt = self.lower_expr(b["object"], env), self._np_dtype_arg(b["dtype"], env, e, floats=True)

        def shape_of(v):
            if not isinstance(v, Seq):
                return ()
            shapes = {shape_of(x) for x in v.items}
            if not v.items or len(shapes) != 1:
                raise self.error("np.array() needs a non-empty, rectangular nesting of lists/tuples", e)
            return (len(v.items),) + shapes.pop()

        def flat(v):
            return [y for x in v.items for y in flat(x)] if isinstance(v, Seq) else [v]

        if not isinstance(seq, Seq):
            raise self.error("np.array() needs a list or tuple of values here", e)
        if dt.kind == "f":
            return NpArray(shape_of(seq), dt, [self.npf_store(x, dt, (), e)[0] for x in flat(seq)])
        return NpArray(shape_of(seq), dt, [self._np_store_scalar(x, dt, e) for x in flat(seq)])

    def _np_convert_call(self, cls, e, env):
        """np.int8(x): a NumPy value wraps (C cast); a Python int must fit (else OverflowError)."""
        try:
            dt = as_dtype(cls)
        except ValueError as exc:
            raise self.error(str(exc), e) from None
        b = self._np_bind(e, f"np.{dtype_name(dt)}", ["x"], 1)
        v = self.lower_expr(b["x"], env)
        if isinstance(v, NpArray):
            raise self.error(f"np.{dtype_name(dt)}(array) is not supported; use a.astype(np.{dtype_name(dt)})", e)
        node = self._np_parts(v, e)[0][0]
        if dt.kind != "b" and PY in self._np_tags(v, e):
            self._np_require_fit(node, dt, e)
        return NpScalar(self._np_cast(node, dt), [dt])

    # -- Python builtins applied to NumPy values ------------------------------------------------
    def np_builtin(self, name, args, where):
        """abs/min/max/int/bool/sum with NumPy arguments (NotImplemented otherwise)."""
        from .frontend import Seq

        if args and is_float_array(args[0]):  # Python's own loop over the elements: left to right, rounded each time
            if name == "abs":
                return self.npf_abs(args[0], where)
            if name in ("min", "max") and len(args) == 1 and len(args[0].shape) > 1:
                raise self.error(f"{name}() of a multi-dimensional NumPy array raises in Python (ambiguous truth value)", where)
            if name in ("sum", "min", "max") and len(args) == 1 or name == "sum":
                items = self.np_axis0_items(args[0], where)
                if name == "sum":
                    acc = args[1] if len(args) == 2 else self.graph.const(0)
                    for v in items:
                        acc = self.binop(ast.Add(), acc, v, where)
                    return acc
                return self.fl_minmax(name, items, where)
            raise self.error(f"{name}() of a NumPy float array is not supported here", where)
        if name == "sum" and args and isinstance(args[0], NpArray):
            items = self.np_axis0_items(args[0], where)
        else:
            items = args[0].items if len(args) == 1 and isinstance(args[0], Seq) else args
        if not any(is_np(a) for a in list(items) + list(args)):
            return NotImplemented
        if name in ("int", "bool", "abs"):
            if len(args) != 1 or isinstance(args[0], NpArray) and name != "abs":
                raise self.error(f"{name}() takes exactly one NumPy scalar here", where)
            if name == "int":
                return args[0].node  # a Python int with the same value
            return self.truthy(args[0], where) if name == "bool" else self.np_abs(args[0], where)
        if name == "sum":  # Python's sum: start + x0 + x1 + ... with NumPy's arithmetic
            acc = args[1] if len(args) == 2 else self.graph.const(0)
            for v in items:
                acc = self.binop(ast.Add(), acc, v, where)
            return acc
        if len(args) == 1 and isinstance(args[0], NpArray):
            raise self.error(f"{name}() of a NumPy array is not supported; use np.{name}(a)", where)
        result = items[0]  # min / max: Python's `v > result` keeps the first of equal values
        for v in items[1:]:
            better = self.truthy(self.np_compare("gt" if name == "max" else "lt", v, result, where), where)
            result = self.select(better, v, result, where)
        return result


class _Value:
    """An already-lowered argument (the object of a method call)."""

    def __init__(self, value):
        self.value = value
