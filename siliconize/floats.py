# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""IEEE-754 style binary floating-point types that behave identically in Python and in hardware.

``Float[E, M]`` has ``E`` exponent bits and ``M`` stored mantissa bits (bias ``2**(E-1) - 1``, subnormals,
+-infinity and NaN), ``1 + E + M`` bits in all.  Aliases: ``Float16 = Float[5, 10]``, ``BFloat16 = Float[8, 7]``,
``Float32 = Float[8, 23]``, ``Float64 = Float[11, 52]``, ``Float8E5M2 = Float[5, 2]``, and the OCP ``Float8E4M3FN``
(4 exponent bits, 3 mantissa bits, bias 7, no infinities, one NaN pattern, largest finite value 448; a result
beyond the range is NaN).  ``np.float16/32/64``
annotations name the same formats; there the values are NumPy scalars (NumPy rounds every operation too).

Semantics (the same in Python, in the IR and in the hardware)
-------------------------------------------------------------
* every operation rounds to the declared format, to nearest, ties to even;
* any NaN result is the canonical quiet NaN (sign 0, exponent all ones, mantissa MSB 1, the rest 0);
* comparisons are IEEE (a NaN compares false, except ``!=``; ``+0 == -0``);
* ``SInt[N](x)`` / ``UInt[N](x)`` convert to an integer truncating towards zero, NaN to 0, saturating at the
  type's range; ``int(x)`` is the same with ``SInt[32]`` (like the ``int`` annotation);
* integers and float literals mixed with a float adopt its format (rounded to nearest even); two float formats
  promote to the one with both the larger exponent and the larger mantissa field, and any other mix is an
  error that asks for an explicit conversion such as ``Float32(x)``.

The bit-exact algorithms (hardware and the Python reference) are in :mod:`siliconize.softfloat`; this module
holds the types, the Python-side values (:class:`FloatValue`), the IR operation ``fop`` and its lowering to
the integer IR.
"""

from __future__ import annotations

import functools
import hashlib
import math
import numbers
import re
import struct
import sys
import tempfile
import atexit
import shutil
from pathlib import Path

from . import ir, softfloat
from .types import HWType, type_for_range

NAMES = {(5, 10): "Float16", (8, 7): "BFloat16", (8, 23): "Float32", (11, 52): "Float64", (5, 2): "Float8E5M2"}
COMPARES = ("lt", "le", "gt", "ge", "eq", "ne")
ARITHMETIC = ("add", "sub", "mul", "div")
_NP_DTYPES = {16: "float16", 32: "float32", 64: "float64"}
_PYTHON_FLOAT = (11, 52)


class FloatType:
    """A floating-point format: ``Float[E, M]``.  ``np`` names the NumPy dtype of an ``np.float32``-style annotation
    (the golden model then computes with NumPy scalars instead of :class:`FloatValue`)."""

    __slots__ = ("e", "m", "np", "fn")

    def __init__(self, e: int, m: int, np: str | None = None, fn: bool = False):
        for v in (e, m):
            if not isinstance(v, int) or isinstance(v, bool):
                raise ValueError(f"float format sizes must be integers, got {v!r}")
        if e < 2 or m < 1:
            raise ValueError(f"Float[E, M] needs at least 2 exponent bits and 1 mantissa bit, got [{e}, {m}]")
        self.e, self.m, self.np, self.fn = e, m, np, fn

    # -- the format -----------------------------------------------------------
    @property
    def width(self) -> int:
        return 1 + self.e + self.m

    @property
    def raw_type(self) -> HWType:
        """The unsigned integer type of the bit pattern (what a hardware port carries)."""
        return HWType(self.width, False)

    @property
    def fmt(self) -> softfloat.Format:
        return softfloat.Format(self.e, self.m, self.fn)

    @property
    def canonical_nan(self) -> int:
        return self.fmt.qnan

    def plain(self) -> FloatType:
        """The same format without the NumPy marker (what the IR records)."""
        return FloatType(self.e, self.m, fn=self.fn) if self.np else self

    def same_format(self, other: FloatType) -> bool:
        return (self.e, self.m, self.fn) == (other.e, other.m, other.fn)

    def holds(self, other: FloatType) -> bool:
        """True if every finite value of `other` is a value of this format (so `other` converts to it exactly)."""
        if self.fn != other.fn:   # an IEEE format holds a `fn` one only with a wider exponent (the top binade is finite there)
            return not self.fn and self.e > other.e and self.m >= other.m
        return self.e >= other.e and self.m >= other.m

    def is_nan(self, bits: int) -> bool:
        return bits & (self.fmt.sign_mask - 1) > self.fmt.nan_limit

    def canonical(self, bits: int) -> int:
        """`bits` with any NaN replaced by the canonical quiet NaN."""
        bits &= (1 << self.width) - 1
        return self.canonical_nan if self.is_nan(bits) else bits

    # -- values ---------------------------------------------------------------
    def from_raw(self, bits: int):
        """The Python value of a bit pattern: a :class:`FloatValue`, or a NumPy scalar for an ``np.float32``-style type."""
        bits = self.canonical(int(bits))
        if self.np is None:
            return FloatValue(self, bits)
        import numpy as np

        return np.array(bits, dtype=f"uint{self.width}").view(self.np)[()]

    def raw_of(self, value) -> int:
        """The bit pattern of ``self(value)``: any float value, Python float or integer, rounded to this format."""
        return self.bits_of(value)

    def __call__(self, value):
        """``Float32(x)``: convert a float value, a float literal or an integer to this format (nearest even)."""
        return self.from_raw(self.bits_of(value))

    def bits_of(self, value) -> int:
        if isinstance(value, FloatValue):
            return self.convert_bits(value.ftype, value.bits)
        if isinstance(value, numbers.Integral):
            return self.from_int(int(value))
        if isinstance(value, float) or getattr(getattr(value, "dtype", None), "kind", "") == "f":
            src, bits = scalar_bits(value)
            return self.convert_bits(src, bits)
        raise TypeError(f"cannot convert {type(value).__name__} to {self}")

    def convert_bits(self, src: FloatType, bits: int) -> int:
        """The pattern `bits` of the format `src` converted to this format."""
        if self.same_format(src):
            return self.canonical(bits)
        return softfloat.python_op(src.fmt, "convert", bits, to=self.fmt)

    def from_int(self, value: int) -> int:
        return softfloat.python_op(self.fmt, "from_int", int(value), int_type=repr(type_for_range(value, value)))

    def to_int(self, bits: int, t: HWType) -> int:
        """Truncate towards zero, NaN to 0, saturate at the range of `t`."""
        return softfloat.python_op(self.fmt, "to_int", bits, int_type=repr(t))

    def exact(self, value) -> bool:
        """True if the literal `value` (an int or a Python float) is exactly representable in this format."""
        bits = self.bits_of(value)
        if isinstance(value, float):
            if value != value:
                return True
            back = float(FloatValue(self, bits))
            return struct.pack("<d", back) == struct.pack("<d", value)
        return float(FloatValue(self, bits)) == value

    # -- identity ---------------------------------------------------------------
    def __eq__(self, other):
        return isinstance(other, FloatType) and (self.e, self.m, self.np, self.fn) == (other.e, other.m, other.np, other.fn)

    def __hash__(self):
        return hash(("float", self.e, self.m, self.np, self.fn))

    def __str__(self):
        if self.np:
            return f"np.{self.np}"
        if self.fn:
            return "Float8E4M3FN" if (self.e, self.m) == (4, 3) else f"FloatFN[{self.e}, {self.m}]"
        return NAMES.get((self.e, self.m)) or f"Float[{self.e}, {self.m}]"

    __repr__ = __str__


class _FloatFactory:
    def __getitem__(self, key) -> FloatType:
        if not (isinstance(key, tuple) and len(key) == 2):
            raise TypeError("use Float[exponent_bits, mantissa_bits], e.g. Float[8, 23] (Float32)")
        return FloatType(*key)

    def __repr__(self):
        return "Float"


Float = _FloatFactory()
Float16, BFloat16, Float32, Float64, Float8E5M2 = (Float[k] for k in NAMES)
Float8E4M3FN = FloatType(4, 3, fn=True)


_NP_FORMATS = {"float16": (5, 10), "float32": (8, 23), "float64": (11, 52)}


def np_float_type(dtype) -> FloatType | None:
    """The FloatType of a NumPy floating dtype (float16/32/64), else None (a ValueError for other float types)."""
    if dtype.kind != "f":
        return None
    if dtype.name not in _NP_FORMATS:
        raise ValueError(f"NumPy type {dtype} is not supported in hardware: only np.float16, np.float32 and "
                         "np.float64 are")
    return FloatType(*_NP_FORMATS[dtype.name], np=dtype.name)


def float_annotation(ann) -> FloatType | None:
    """The FloatType an annotation names (``Float32``, ``Float[5, 2]``, ``np.float32``), else None."""
    if isinstance(ann, FloatType):
        return ann
    np = sys.modules.get("numpy")
    if np is not None and isinstance(ann, type) and issubclass(ann, np.floating):
        return np_float_type(np.dtype(ann))
    return None


def scalar_bits(value) -> tuple[FloatType, int]:
    """(format, bit pattern) of a Python float or a NumPy floating scalar."""
    dtype = getattr(value, "dtype", None)
    if dtype is None:
        return FloatType(*_NP_FORMATS["float64"]), struct.unpack("<Q", struct.pack("<d", float(value)))[0]
    import numpy as np

    t = np_float_type(dtype).plain()
    return t, int(np.array(value).view(f"uint{t.width}")[()])


def is_float_value(v) -> bool:
    """A value of a float type in the golden model: a FloatValue or a NumPy floating scalar."""
    return isinstance(v, FloatValue) or getattr(getattr(v, "dtype", None), "kind", "") == "f"


def to_int_saturating(value, t: HWType) -> int:
    """``t(value)`` for a float value: truncate towards zero, NaN to 0, saturate (HWType.__call__ uses it)."""
    ft, bits = (value.ftype, value.bits) if isinstance(value, FloatValue) else scalar_bits(value)
    return ft.to_int(bits, t)


def promote(a: FloatType, b: FloatType) -> FloatType:
    """The format of ``a op b``: the one that holds every value of the other (the larger exponent and the larger
    mantissa field; Float8E4M3FN needs an IEEE partner with more exponent bits)."""
    if bool(a.np) != bool(b.np):
        raise TypeError(f"cannot mix {a} and {b}: NumPy floats and siliconize Float types do not combine; "
                        f"convert one explicitly (e.g. {a.plain()}(x) / np.float32(x))")
    if a.holds(b):
        return a
    if b.holds(a):
        return b
    raise TypeError(f"{a} and {b} have no common format (neither holds every value of the other); convert one "
                    f"operand explicitly, e.g. Float[{max(a.e, b.e) + (a.fn or b.fn)}, {max(a.m, b.m)}](x)")


class FloatValue:
    """A value of ``Float[E, M]`` in Python: every operation rounds to the format (nearest even), exactly like the
    hardware (it calls the same algorithms, :func:`siliconize.softfloat.python_op`)."""

    __slots__ = ("ftype", "bits")

    def __init__(self, ftype: FloatType, bits: int):
        self.ftype = ftype
        self.bits = bits

    # -- arithmetic -------------------------------------------------------------
    def _pair(self, other):
        if isinstance(other, FloatValue):
            t = promote(self.ftype, other.ftype)
            return t, t.convert_bits(self.ftype, self.bits), t.convert_bits(other.ftype, other.bits)
        if isinstance(other, (numbers.Integral, float)) and not hasattr(other, "dtype"):
            return self.ftype, self.bits, self.ftype.bits_of(other)
        return None

    def _op(self, kind, other, reflected=False):
        p = self._pair(other)
        if p is None:
            return NotImplemented
        t, a, b = p
        a, b = (b, a) if reflected else (a, b)
        return FloatValue(t, softfloat.python_op(t.fmt, kind, a, b))

    def _cmp(self, kind, other):
        p = self._pair(other)
        if p is None:
            return NotImplemented
        t, a, b = p
        return bool(softfloat.python_op(t.fmt, kind, a, b))

    def __add__(self, o):
        return self._op("add", o)

    def __radd__(self, o):
        return self._op("add", o, True)

    def __sub__(self, o):
        return self._op("sub", o)

    def __rsub__(self, o):
        return self._op("sub", o, True)

    def __mul__(self, o):
        return self._op("mul", o)

    def __rmul__(self, o):
        return self._op("mul", o, True)

    def __truediv__(self, o):
        return self._op("div", o)

    def __rtruediv__(self, o):
        return self._op("div", o, True)

    def __neg__(self):
        return FloatValue(self.ftype, softfloat.python_op(self.ftype.fmt, "neg", self.bits))

    def __pos__(self):
        return self

    def __abs__(self):
        return FloatValue(self.ftype, softfloat.python_op(self.ftype.fmt, "abs", self.bits))

    def __pow__(self, o):
        """``x ** 0.5`` is the correctly rounded square root (NaN for a negative x, where Python's float gives a
        complex number); no other power is available."""
        if isinstance(o, float) and not hasattr(o, "dtype") and o == 0.5:
            return FloatValue(self.ftype, softfloat.python_op(self.ftype.fmt, "sqrt", self.bits))
        return NotImplemented

    def __lt__(self, o):
        return self._cmp("lt", o)

    def __le__(self, o):
        return self._cmp("le", o)

    def __gt__(self, o):
        return self._cmp("gt", o)

    def __ge__(self, o):
        return self._cmp("ge", o)

    def __eq__(self, o):
        return self._cmp("eq", o)

    def __ne__(self, o):
        return self._cmp("ne", o)

    def __hash__(self):
        return hash(float(self))

    def __bool__(self):
        return self._cmp("ne", 0)

    def __int__(self):
        """Truncates towards zero, NaN to 0, saturating at SInt[32] (siliconize's ``int``)."""
        return self.ftype.to_int(self.bits, HWType(32, True))

    def __float__(self):
        """The exact value as a Python float (exact for every format up to Float64)."""
        t = self.ftype
        sign = -1.0 if self.bits >> (t.width - 1) else 1.0
        exp = (self.bits >> t.m) & ((1 << t.e) - 1)
        frac = self.bits & ((1 << t.m) - 1)
        if t.is_nan(self.bits):
            return math.nan
        if exp == (1 << t.e) - 1 and not t.fn:
            return sign * math.inf
        bias = (1 << (t.e - 1)) - 1
        if exp == 0:
            return sign * math.ldexp(frac, 1 - bias - t.m)
        return sign * math.ldexp((1 << t.m) | frac, exp - bias - t.m)

    # -- text -------------------------------------------------------------------
    def __str__(self):
        x = float(self)
        if x != x or x in (math.inf, -math.inf):
            return "nan" if x != x else "inf" if x > 0 else "-inf"
        for digits in range(1, 18):  # the shortest decimal that reads back as the same value
            s = f"{x:.{digits}g}"
            if self.ftype.bits_of(float(s)) == self.bits:
                return s
        return repr(x)

    def __repr__(self):
        return f"{self.ftype}({self})"


def exp(x: FloatValue) -> FloatValue:
    """e**x of a float in its own format: `softfloat`'s exponential (within 0.52 ulp of the exact value, exactly the algorithm
    the hardware runs; docs/FLOAT.md). Not ``math.exp``, which is a double-precision Python float."""
    if not isinstance(x, FloatValue):
        raise TypeError("siliconize.exp takes a Float value (Float16, BFloat16, Float32, ...)")
    return FloatValue(x.ftype, softfloat.python_op(x.ftype.fmt, "exp", x.bits))


# -- the IR operation `fop` ---------------------------------------------------------------------------------------

def result_type(attrs: dict) -> FloatType | None:
    """The float format an ``fop`` node produces (None: it produces a comparison or an integer)."""
    kind = attrs["kind"]
    if kind in COMPARES or kind == "to_int":
        return None
    return attrs["dst"] if kind == "convert" else attrs["ftype"]


def fop_range(attrs: dict) -> tuple[int, int]:
    """The value range of an ``fop`` result: a float is an opaque bit pattern (no range reasoning across floats)."""
    kind = attrs["kind"]
    if kind in COMPARES:
        return 0, 1
    if kind == "to_int":
        return attrs["int_type"].min, attrs["int_type"].max
    return 0, (1 << result_type(attrs).width) - 1


def _extra(attrs: dict) -> dict:
    """The format-specific keyword arguments of the soft-float API: `to` (a convert's destination format),
    `int_type` (from_int / to_int)."""
    if attrs["kind"] == "convert":
        return {"to": attrs["dst"].fmt}
    return {} if attrs.get("int_type") is None else {"int_type": repr(attrs["int_type"])}


def evaluate_fop(vals: list[int], attrs: dict) -> int:
    """Reference value of an ``fop`` node (bit patterns in, bit pattern / comparison / integer out)."""
    return softfloat.python_op(attrs["ftype"].fmt, attrs["kind"], *vals, **_extra(attrs))


def describe_fop(attrs: dict) -> str:
    kind, t = attrs["kind"], attrs["ftype"]
    if kind == "convert":
        return f"fop.convert<{t} -> {attrs['dst']}>"
    if kind in ("from_int", "to_int"):
        return f"fop.{kind}<{t}, {attrs['int_type']}>"
    return f"fop.{kind}<{t}>"


# -- lowering of fop nodes to the integer IR ----------------------------------------------------------------------

_SOURCE_DIR: list = []


def _source_dir() -> Path:
    if not _SOURCE_DIR:
        d = Path(tempfile.mkdtemp(prefix="siliconize_softfloat_"))
        atexit.register(shutil.rmtree, d, True)
        _SOURCE_DIR.append(d)
    return _SOURCE_DIR[0]


@functools.lru_cache(maxsize=None)
def _callee(ftype: FloatType, kind: str, int_type, dst):
    """The integer graph of one soft-float operation (the compiled ``softfloat.function_source``)."""
    from .frontend import Compiler

    attrs = {"kind": kind, "ftype": ftype, "int_type": int_type, "dst": dst}
    text, name = softfloat.function_source(ftype.fmt, kind, **_extra(attrs))
    path = _source_dir() / f"sf_{hashlib.sha1(text.encode()).hexdigest()[:16]}.py"
    path.write_text(text)
    return Compiler(path)._compile(name)


def unit_graph(ftype, kind: str, int_type=None, dst=None):
    """The integer graph of one operation: its compiled soft-float function (inputs: the operands' bit patterns)."""
    return _callee(ftype, kind, int_type, dst)


def splice(g, sub, args: list):
    """The result of the integer graph `sub` applied to the nodes `args`, built in `g`."""
    env = dict(zip((n.id for n in sub.inputs), args))
    for n in sub.live_nodes():
        if n.op != "input":
            env[n.id] = g.op(n.op, *[env[a.id] for a in n.args], **n.attrs)
    _, out, t = sub.outputs[0]
    return g.op("cast", env[out.id], type=t)


# The operations that run on another operation's unit (siliconize.scheduling shares float units): a subtraction is an
# addition of the operand with its sign bit flipped (softfloat's `sub` is exactly that), `a > b` is `b < a`, `a >= b`
# is `b <= a` and `a != b` is `not (a == b)` (a NaN makes all of them false but `!=`, which is the inverse of `==`).
_UNIT_OP = {"sub": "add", "gt": "lt", "ge": "le", "ne": "eq"}


def unit_kind(attrs: dict) -> str:
    """The soft-float operation of the unit that runs an ``fop`` (``add`` for a ``sub``)."""
    return _UNIT_OP.get(attrs["kind"], attrs["kind"])


def unit_class(attrs: dict) -> str:
    """The name of the shared-unit class of an ``fop`` (operation and format: ``fop_add_Float32``): the
    operations of one class run on the same hardware unit (siliconize.scheduling)."""
    unit = {**attrs, "kind": unit_kind(attrs)}
    return "fop_" + re.sub(r"\W+", "_", describe_fop(unit)[4:]).strip("_")


def unit_op(g, n, args: list):
    """The node of graph `g` that runs the ``fop`` `n` (operands `args`, already in `g`) on its unit's operation."""
    kind, a = n.attrs["kind"], n.attrs
    if kind == "sub":
        args = [args[0], g.op("xor", args[1], g.const(1 << (a["ftype"].width - 1)))]
    elif kind in ("gt", "ge"):
        args = args[::-1]
    r = g._new("fop", args, n.lo, n.hi, {**a, "kind": _UNIT_OP.get(kind, kind)}, src=n.src)
    r.name = n.name
    return g.op("eq", r, g.const(0)) if kind == "ne" else r


def lower_graph(graph, keep=frozenset()):
    """`graph` with every ``fop`` node replaced by the integer logic of its soft-float algorithm, except the
    operations whose :func:`unit_class` is in `keep` (they stay opaque; the scheduler runs them on shared units).  A
    graph without float operations is returned unchanged.  The result keeps the float-level graph as ``float_ir``.
    Dataflow graphs, multi-cycle (FSM) graphs, stream designs and cycle-level designs are lowered (the scheduler or
    the pipeliner then splits the integer logic to the clock)."""
    import copy

    from .sequential import SeqGraph
    from .stream import StreamGraph

    streamlike = isinstance(graph, StreamGraph) and getattr(graph, "processes", None) is None
    if not streamlike and type(graph) not in (ir.Graph, SeqGraph):  # (system graphs lower their own operations)
        return graph
    fops = [n for n in graph.live_nodes() if n.op == "fop"]
    if not fops:
        return graph
    if streamlike:      # cycle-level designs are stream designs too
        step = copy.copy(graph.step)
        new = graph.with_step(step, _rebuild(graph.step, graph.live_nodes(), step, keep))
    else:
        new = copy.copy(graph)
        env = _rebuild(graph, graph.live_nodes(), new, keep)
        new.outputs = [(name, env[node.id], t) for name, node, t in graph.outputs]
        if type(graph) is SeqGraph:
            _remap_fsm(graph, new, env)
    new.float_ir = graph
    new.float_ops = {}
    for n in fops:
        key = describe_fop(n.attrs)
        new.float_ops[key] = new.float_ops.get(key, 0) + 1
    return new


def _rebuild(old, live, new, keep=frozenset()):
    """Copy the `live` nodes of the graph `old` (every input port too) into the empty graph `new`, splicing the integer
    logic of each ``fop`` not in `keep`; returns the map from old node ids to new nodes."""
    env = {}
    new.nodes, new.inputs, new._cse, new.const_products = [], [], {}, {}
    for n in old.inputs:  # every port stays, used or not
        c = new._new("input", [], n.lo, n.hi, dict(n.attrs), src=n.src)
        c.name = n.name
        new.inputs.append(c)
        env[n.id] = c
    for n in live:
        if n.op == "input":
            continue
        args = [env[a.id] for a in n.args]
        if n.op == "const":
            env[n.id] = new.const(n.attrs["value"])
        elif n.op == "fop":
            a = n.attrs
            with ir.source(n.src):
                if unit_class(a) in keep:
                    env[n.id] = unit_op(new, n, args)
                else:
                    env[n.id] = splice(new, _callee(a["ftype"], a["kind"], a.get("int_type"), a.get("dst")), args)
        else:
            env[n.id] = c = new._new(n.op, args, n.lo, n.hi, dict(n.attrs), src=n.src)
            c.name = n.name
            if n.id in old.const_products:
                x, k = old.const_products[n.id]
                new.const_products[c.id] = (env[x.id], k)
    return env


def _remap_fsm(old, new, env):
    """The FSM structure (loop states and transitions) of `old`, over the lowered nodes `env` of `new`."""
    import copy

    def m(n):
        return None if n is None else env[n.id]

    new.stages, new.transitions = [], []
    for s in old.stages:
        c = copy.copy(s)
        c.regs, c.next, c.writes, c.stay = [m(n) for n in s.regs], [m(n) for n in s.next], \
            [m(n) for n in s.writes], m(s.stay)
        new.stages.append(c)
    for t in old.transitions:
        new.transitions.append(type(t)(m(t.ret), None if t.outputs is None else [m(n) for n in t.outputs],
                                       None if t.init is None else [m(n) for n in t.init]))
    new._live = new._cone_cache = None


# -- golden vectors -----------------------------------------------------------------------------------------------

def domain_size(t: FloatType) -> int:
    """Number of valid input patterns: every pattern but the non-canonical NaNs."""
    return (1 << t.width) - 2 * ((1 << (t.width - 1)) - 1 - t.fmt.nan_limit) + 1


def domain(t: FloatType) -> list[int]:
    """Every valid input pattern (only sensible for small formats)."""
    return [p for p in range(1 << t.width) if not t.is_nan(p) or p == t.canonical_nan]


def corner_patterns(t: FloatType) -> list[int]:
    """Corner values: +-0, subnormals, min normal, max finite, +-inf, NaN, +-1, powers of two, values around
    1 and around the rounding ties of 1 (1 + ulp, just below 1, 2**-(M+1), 2**M)."""
    top, bias, ones = (1 << t.e) - 1, (1 << (t.e - 1)) - 1, (1 << t.m) - 1
    exp_frac = [(0, 0), (0, 1), (0, ones), (0, 1 << (t.m - 1)), (1, 0), (1, 1), (top - 1, ones), (top - 1, 0), (top, 0),
                (bias, 0), (bias, 1), (bias, ones), (bias - 1, ones), (bias - 1, 0), (bias + 1, 0), (bias + 1, 1),
                (bias + t.m, 0), (bias + t.m + 1, 0), (max(bias - t.m - 1, 0), 0), (max(bias - t.m, 0), 0)]
    sign = 1 << (t.width - 1)
    if t.fn:
        exp_frac.append((top, ones - 1))   # the largest finite value
    out = {t.canonical_nan}
    for ex, fr in exp_frac:
        if 0 <= ex <= top:
            out.add(t.canonical((ex << t.m) | fr))
            out.add(t.canonical(sign | (ex << t.m) | fr))
    return sorted(out)


def random_pattern(t: FloatType, rng) -> int:
    """A random input: a uniformly random bit pattern, or an ordinary value (exponent near the bias)."""
    if rng.random() < 0.4:
        return t.canonical(rng.getrandbits(t.width))
    bias, top = (1 << (t.e - 1)) - 1, (1 << t.e) - 1
    ex = min(max(bias + rng.randint(-8, 8), 1), top - 1)
    return (rng.getrandbits(1) << (t.width - 1)) | (ex << t.m) | rng.getrandbits(t.m)
