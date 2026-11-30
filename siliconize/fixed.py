# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""Binary fixed-point numbers that behave identically in Python and in hardware.

Formats
-------
``SFixed[I, F]`` is a signed (two's complement) number with ``I`` integer bits
*including the sign bit* and ``F`` fractional bits: ``I + F`` bits in total,
range ``[-2**(I-1), 2**(I-1) - 2**-F]``, step ``2**-F``.  ``UFixed[I, F]`` is
unsigned with range ``[0, 2**I - 2**-F]``.  (This is the ``ap_fixed<I+F, I>``
convention.)  ``Fixed`` is an alias of ``SFixed``.  On a hardware port a fixed
value is just its raw two's-complement integer ``value * 2**F``.

Values
------
A :class:`FixedPoint` is an exact binary fraction ``raw * 2**-frac``.  It does
not carry a width: exactly like the compiler, the *range* of every
intermediate value is unbounded and the hardware width comes from range
analysis.  Arithmetic never rounds and never overflows:

* ``a + b``, ``a - b``: ``frac = max(a.frac, b.frac)``
* ``a * b``: ``frac = a.frac + b.frac``
* ``-a``, ``abs(a)``, ``min``, ``max``, comparisons: exact
* ``a >> k`` / ``a << k`` (constant ``k``): exact scaling by ``2**-k`` /
  ``2**k`` (``>>`` adds fractional bits, it does not drop any)
* ints mix in as ``frac = 0``; float operands are converted *exactly* (every
  float is a binary fraction) and must need at most ``MAX_FLOAT_FRAC``
  fractional bits, otherwise a ``ValueError`` asks for an explicit
  quantization such as ``SFixed[1, 8](0.1)``.  Comparisons with any float are
  exact.

Conversions (the only place where precision or range is lost)
------------------------------------------------------------
``T(x, rounding=..., overflow=...)`` converts a fixed value, int or float to
format ``T``: first round to ``T``'s fractional bits, then handle overflow.

* ``rounding="nearest_even"`` (default): round to nearest, ties to even -
  identical to Python's ``round()`` and IEEE-754; unbiased, which matters
  when quantized values are accumulated.
* ``"half_up"`` (ties towards +inf, one adder), ``"floor"`` (drop bits, free
  in hardware), ``"trunc"`` (towards zero).
* ``overflow="wrap"`` (default, like ``UInt[N](x)``) or ``"saturate"``.

``saturate(x, T)`` and ``wrap(x, T)`` are shorthands.  ``T.from_raw(n)``
reinterprets an integer (wrapping it to ``T``'s width) and ``x.raw`` gives the
raw integer.  ``int(x)`` truncates towards zero, like ``int()`` of a float.
"""

from __future__ import annotations

import math
from fractions import Fraction

from .types import HWType

ROUND_NEAREST_EVEN = "nearest_even"
ROUND_HALF_UP = "half_up"
ROUND_FLOOR = "floor"
ROUND_TRUNC = "trunc"
ROUNDING_MODES = (ROUND_NEAREST_EVEN, ROUND_HALF_UP, ROUND_FLOOR, ROUND_TRUNC)
DEFAULT_ROUNDING = ROUND_NEAREST_EVEN

OVERFLOW_WRAP = "wrap"
OVERFLOW_SATURATE = "saturate"
OVERFLOW_MODES = (OVERFLOW_WRAP, OVERFLOW_SATURATE)
DEFAULT_OVERFLOW = OVERFLOW_WRAP

# A float mixed into fixed-point arithmetic is used exactly; this bounds how
# many fractional bits that may take (0.1 would need 55).
MAX_FLOAT_FRAC = 32


def round_shift(raw: int, k: int, rounding: str = DEFAULT_ROUNDING) -> int:
    """``raw * 2**-k`` rounded to an integer (``k >= 0``) - the reference for the hardware."""
    if rounding not in ROUNDING_MODES:
        raise ValueError(f"unknown rounding mode {rounding!r}; use one of {', '.join(ROUNDING_MODES)}")
    if k <= 0:
        return raw << -k
    q = raw >> k
    if rounding == ROUND_FLOOR:
        return q
    if rounding == ROUND_TRUNC:
        return q + 1 if raw < 0 and raw & ((1 << k) - 1) else q
    r = raw & ((1 << k) - 1)
    half = 1 << (k - 1)
    if rounding == ROUND_HALF_UP:
        return q + (r >= half)
    return q + (r > half or (r == half and q & 1))


def float_to_dyadic(value: float, limit: int | None = MAX_FLOAT_FRAC) -> tuple[int, int]:
    """Exact ``(raw, frac)`` of a float; ValueError if it needs more than ``limit`` fractional bits."""
    try:
        num, den = float(value).as_integer_ratio()
    except (OverflowError, ValueError):
        raise ValueError(f"{value!r} cannot be used as a fixed-point number") from None
    frac = den.bit_length() - 1
    if limit is not None and frac > limit:
        raise ValueError(
            f"{value!r} is not exactly a binary fraction with at most {limit} fractional bits "
            f"(it needs {frac}); quantize it explicitly, e.g. SFixed[2, 8]({value!r})"
        )
    return num, frac


def _operand(x) -> tuple[int, int] | None:
    if isinstance(x, FixedPoint):
        return x.raw, x.frac
    if isinstance(x, (bool, int)):
        return int(x), 0
    if isinstance(x, float):
        return float_to_dyadic(x)
    return None


def _exact(x) -> Fraction | None:
    if isinstance(x, FixedPoint):
        return Fraction(x.raw, 1 << x.frac)
    if isinstance(x, (bool, int)):
        return Fraction(int(x))
    if isinstance(x, Fraction):
        return x
    if isinstance(x, float):
        try:
            return Fraction(x)
        except (OverflowError, ValueError):
            return None
    return None


class FixedPoint:
    """An exact binary fraction ``raw * 2**-frac`` (immutable)."""

    __slots__ = ("_raw", "_frac")

    def __init__(self, raw: int, frac: int):
        if not isinstance(raw, int) or not isinstance(frac, int) or frac < 0:
            raise TypeError("FixedPoint(raw, frac) needs an integer raw value and frac >= 0")
        self._raw = int(raw)
        self._frac = frac

    @property
    def raw(self) -> int:
        """The integer ``value * 2**frac`` (what travels on a hardware port)."""
        return self._raw

    @property
    def frac(self) -> int:
        """Number of fractional bits."""
        return self._frac

    # -- arithmetic (exact) ----------------------------------------------
    @staticmethod
    def _align(a, b):
        (ra, fa), (rb, fb) = a, b
        f = max(fa, fb)
        return ra << (f - fa), rb << (f - fb), f

    def _binary(self, other, op, reflected=False):
        o = _operand(other)
        if o is None:
            return NotImplemented
        a, b = ((self._raw, self._frac), o) if not reflected else (o, (self._raw, self._frac))
        if op == "mul":
            return FixedPoint(a[0] * b[0], a[1] + b[1])
        ra, rb, f = self._align(a, b)
        return FixedPoint(ra + rb if op == "add" else ra - rb, f)

    def __add__(self, other):
        return self._binary(other, "add")

    def __radd__(self, other):
        return self._binary(other, "add", True)

    def __sub__(self, other):
        return self._binary(other, "sub")

    def __rsub__(self, other):
        return self._binary(other, "sub", True)

    def __mul__(self, other):
        return self._binary(other, "mul")

    def __rmul__(self, other):
        return self._binary(other, "mul", True)

    def __neg__(self):
        return FixedPoint(-self._raw, self._frac)

    def __pos__(self):
        return self

    def __abs__(self):
        return FixedPoint(abs(self._raw), self._frac)

    def __rshift__(self, k):
        if not isinstance(k, int) or k < 0:
            return NotImplemented
        return FixedPoint(self._raw, self._frac + k)

    def __lshift__(self, k):
        if not isinstance(k, int) or k < 0:
            return NotImplemented
        if k <= self._frac:
            return FixedPoint(self._raw, self._frac - k)
        return FixedPoint(self._raw << (k - self._frac), 0)

    def __truediv__(self, other):
        raise TypeError("fixed-point division is not supported; multiply by a quantized reciprocal instead")

    __rtruediv__ = __floordiv__ = __rfloordiv__ = __mod__ = __rmod__ = __truediv__

    # -- comparisons (exact) ---------------------------------------------
    def _cmp(self, other):
        """``self - other`` exactly (a float for +-inf / nan, so every comparison works)."""
        if isinstance(other, float) and not math.isfinite(other):
            return 0.0 - other
        o = _exact(other)
        if o is None:
            return None
        return Fraction(self._raw, 1 << self._frac) - o

    def __eq__(self, other):
        d = self._cmp(other)
        return NotImplemented if d is None else d == 0

    def __ne__(self, other):
        d = self._cmp(other)
        return NotImplemented if d is None else d != 0

    def __lt__(self, other):
        d = self._cmp(other)
        return NotImplemented if d is None else d < 0

    def __le__(self, other):
        d = self._cmp(other)
        return NotImplemented if d is None else d <= 0

    def __gt__(self, other):
        d = self._cmp(other)
        return NotImplemented if d is None else d > 0

    def __ge__(self, other):
        d = self._cmp(other)
        return NotImplemented if d is None else d >= 0

    def __hash__(self):
        return hash(Fraction(self._raw, 1 << self._frac))

    def __bool__(self):
        return self._raw != 0

    # -- conversions ------------------------------------------------------
    def __int__(self):
        """Truncates towards zero, like ``int()`` of a float."""
        return round_shift(self._raw, self._frac, ROUND_TRUNC)

    def __float__(self):
        return self._raw / (1 << self._frac)

    def as_fraction(self) -> Fraction:
        return Fraction(self._raw, 1 << self._frac)

    def __str__(self):
        # every binary fraction has a finite decimal expansion: print it exactly
        f = self._frac
        sign = "-" if self._raw < 0 else ""
        digits = abs(self._raw) * 5 ** f
        whole, part = divmod(digits, 10 ** f)
        if f == 0 or part == 0:
            return f"{sign}{whole}"
        return f"{sign}{whole}." + f"{part:0{f}d}".rstrip("0")

    def __repr__(self):
        return f"FixedPoint({self}, frac={self._frac})"


class FixedType:
    """A fixed-point format: ``SFixed[I, F]`` / ``UFixed[I, F]`` (``I`` includes the sign bit)."""

    __slots__ = ("int_bits", "frac_bits", "signed")

    def __init__(self, int_bits: int, frac_bits: int, signed: bool):
        for v in (int_bits, frac_bits):
            if not isinstance(v, int) or isinstance(v, bool):
                raise ValueError(f"fixed-point bit counts must be integers, got {v!r}")
        if frac_bits < 0:
            raise ValueError(f"fractional bits must be >= 0, got {frac_bits}")
        if int_bits + frac_bits < 1:
            raise ValueError(f"a fixed-point format needs at least one bit, got [{int_bits}, {frac_bits}]")
        self.int_bits = int_bits
        self.frac_bits = frac_bits
        self.signed = signed

    @property
    def width(self) -> int:
        return self.int_bits + self.frac_bits

    @property
    def raw_type(self) -> HWType:
        """The integer type of the raw value (what a hardware port carries)."""
        return HWType(self.width, self.signed)

    @property
    def min(self) -> FixedPoint:
        return FixedPoint(self.raw_type.min, self.frac_bits)

    @property
    def max(self) -> FixedPoint:
        return FixedPoint(self.raw_type.max, self.frac_bits)

    @property
    def eps(self) -> FixedPoint:
        """The step between neighbouring values, ``2**-F``."""
        return FixedPoint(1, self.frac_bits)

    def fits(self, value) -> bool:
        """True if ``value`` is exactly representable (no rounding, no overflow)."""
        x = _exact(value)
        if x is None:
            return False
        scaled = x * (1 << self.frac_bits)
        return scaled.denominator == 1 and self.raw_type.fits(int(scaled))

    def from_raw(self, raw: int) -> FixedPoint:
        """Reinterpret an integer as this format (wrapped to the width, like ``UInt[N](x)``)."""
        if not isinstance(raw, int):
            raise TypeError(f"{self}.from_raw() needs an integer, got {type(raw).__name__}")
        return FixedPoint(self.raw_type.wrap(raw), self.frac_bits)

    def raw_of(self, value, rounding: str = DEFAULT_ROUNDING, overflow: str = DEFAULT_OVERFLOW) -> int:
        """Raw integer of ``self(value)`` - the bits a hardware port carries."""
        return self(value, rounding, overflow).raw

    def __call__(self, value, rounding: str = DEFAULT_ROUNDING, overflow: str = DEFAULT_OVERFLOW) -> FixedPoint:
        """Convert to this format: round to ``F`` fractional bits, then wrap or saturate."""
        if overflow not in OVERFLOW_MODES:
            raise ValueError(f"unknown overflow mode {overflow!r}; use 'wrap' or 'saturate'")
        if isinstance(value, float):
            raw, frac = float_to_dyadic(value, limit=None)
        else:
            o = _operand(value)
            if o is None:
                raise TypeError(f"cannot convert {type(value).__name__} to {self}")
            raw, frac = o
        r = round_shift(raw, frac - self.frac_bits, rounding)
        t = self.raw_type
        if overflow == OVERFLOW_SATURATE:
            r = min(max(r, t.min), t.max)
        else:
            r = t.wrap(r)
        return FixedPoint(r, self.frac_bits)

    def __eq__(self, other):
        return isinstance(other, FixedType) and \
            (self.int_bits, self.frac_bits, self.signed) == (other.int_bits, other.frac_bits, other.signed)

    def __hash__(self):
        return hash(("fixed", self.int_bits, self.frac_bits, self.signed))

    def __repr__(self):
        return f"{'SFixed' if self.signed else 'UFixed'}[{self.int_bits}, {self.frac_bits}]"


class _FixedFactory:
    def __init__(self, signed: bool, name: str):
        self._signed = signed
        self._name = name

    def __getitem__(self, bits) -> FixedType:
        if not (isinstance(bits, tuple) and len(bits) == 2):
            raise TypeError(f"use {self._name}[int_bits, frac_bits]")
        return FixedType(bits[0], bits[1], self._signed)

    def __repr__(self):
        return self._name


SFixed = _FixedFactory(True, "SFixed")
UFixed = _FixedFactory(False, "UFixed")
Fixed = SFixed


def saturate(value, t: FixedType, rounding: str = DEFAULT_ROUNDING) -> FixedPoint:
    """``t(value)`` clamped to ``t``'s range instead of wrapping."""
    return t(value, rounding, OVERFLOW_SATURATE)


def wrap(value, t: FixedType, rounding: str = DEFAULT_ROUNDING) -> FixedPoint:
    """``t(value)`` with two's-complement wrap-around (the default)."""
    return t(value, rounding, OVERFLOW_WRAP)


def fixed_annotation(ann) -> FixedType | None:
    return ann if isinstance(ann, FixedType) else None


# -- port conversions (used by the golden model, testbench and host tool) --
def port_formats(graph) -> tuple[list, list]:
    """(input formats, output formats) of a compiled graph; None for integer ports."""
    ins = getattr(graph, "in_formats", None) or [None] * len(graph.inputs)
    outs = getattr(graph, "out_formats", None) or [None] * len(graph.outputs)
    return list(ins), list(outs)


def to_python_args(graph, raw_args) -> tuple:
    """Raw port integers -> the values the Python function is called with."""
    ins, _ = port_formats(graph)
    return tuple(v if f is None else f.from_raw(v) for v, f in zip(raw_args, ins))
