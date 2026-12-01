# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""Hardware integer types usable as ordinary Python annotations.

A program written for siliconize stays a normal, runnable Python program: the
annotations below are only read by the compiler. ``UInt[8]`` means "an
unsigned 8-bit integer input", ``SInt[16]`` "a signed (two's complement)
16-bit integer".
"""

from __future__ import annotations


class HWType:
    """A fixed-width two's complement or unsigned integer type."""

    __slots__ = ("width", "signed")

    def __init__(self, width: int, signed: bool):
        if not isinstance(width, int) or isinstance(width, bool) or width < 1:
            raise ValueError(f"bit width must be a positive integer, got {width!r}")
        self.width = width
        self.signed = signed

    @property
    def min(self) -> int:
        return -(1 << (self.width - 1)) if self.signed else 0

    @property
    def max(self) -> int:
        return (1 << (self.width - 1)) - 1 if self.signed else (1 << self.width) - 1

    @property
    def mask(self) -> int:
        return (1 << self.width) - 1

    def fits(self, value: int) -> bool:
        return self.min <= value <= self.max

    def wrap(self, value: int) -> int:
        """Reduce ``value`` to this type exactly as the hardware would."""
        value &= self.mask
        if self.signed and value > self.max:
            value -= 1 << self.width
        return value

    def __call__(self, value: int) -> int:
        """``UInt[4](x)``: explicit truncation/wrap - works in Python *and* hardware.  A float value (siliconize
        ``Float[E, M]`` or NumPy float) is truncated towards zero and saturated instead (NaN is 0)."""
        if not isinstance(value, int):
            from .floats import is_float_value, to_int_saturating

            if is_float_value(value):
                return to_int_saturating(value, self)
        return self.wrap(int(value))

    def __eq__(self, other):
        return isinstance(other, HWType) and (self.width, self.signed) == (other.width, other.signed)

    def __hash__(self):
        return hash((self.width, self.signed))

    def __repr__(self):
        return f"{'SInt' if self.signed else 'UInt'}[{self.width}]"


class _TypeFactory:
    def __init__(self, signed: bool, name: str):
        self._signed = signed
        self._name = name

    def __getitem__(self, width: int) -> HWType:
        return HWType(width, self._signed)

    def __repr__(self):
        return self._name


UInt = _TypeFactory(False, "UInt")
SInt = _TypeFactory(True, "SInt")
Bool = HWType(1, False)


def type_for_range(lo: int, hi: int) -> HWType:
    """Smallest type able to hold every integer in ``[lo, hi]``."""
    if lo > hi:
        raise ValueError(f"empty range [{lo}, {hi}]")
    if lo >= 0:
        return HWType(max(1, hi.bit_length()), False)
    width = max((-lo - 1).bit_length(), max(hi, 0).bit_length()) + 1
    return HWType(width, True)


def signed_width(lo: int, hi: int) -> int:
    """Width of the smallest signed type holding every integer in [lo, hi] (a signed operand expression)."""
    t = type_for_range(lo, hi)
    return t.width if t.signed else t.width + 1


def ceil_div(a: int, b: int) -> int:
    return -(-a // b)


def field_slices(widths, msb: int) -> list[tuple[int, int]]:
    """(hi, lo) bit positions of consecutive fields of a packed vector, the first field starting at bit `msb`."""
    out = []
    for w in widths:
        out.append((msb, msb - w + 1))
        msb -= w
    return out


def pack_fields(values, types, word: int = 0) -> int:
    """Concatenate `values` (two's complement, as `types`), first value most significant, below `word`."""
    for v, t in zip(values, types):
        word = (word << t.width) | (v & t.mask)
    return word


def from_annotation(ann) -> HWType | None:
    """Translate a runtime annotation object into a HWType (None if unknown)."""
    if isinstance(ann, HWType):
        return ann
    if ann is bool:
        return Bool
    if ann is int:
        return HWType(32, True)
    return None


def is_float_type(t) -> bool:
    """Is `t` a float format (siliconize.floats.FloatType)?  (A duck check: floats imports this module.)"""
    return type(t).__name__ == "FloatType"


class ArrayType:
    """A fixed-length array of hardware integers or floats: ``Array[SInt[8], 4]``, ``Array[Float32, 4]``.

    Usable as a parameter or return annotation.  At run time the values are
    plain Python lists/tuples, so the function still runs as ordinary Python.
    In hardware every element is its own port, named ``<name>_<index>``.
    Calling it wraps every element, like ``UInt[N](x)`` does for scalars.
    """

    __slots__ = ("elem", "length")

    def __init__(self, elem, length: int):
        if not isinstance(elem, HWType) and not is_float_type(elem):
            raise ValueError(f"array elements must be a hardware type such as SInt[8] or a float format such as "
                             f"Float32, got {elem!r}")
        if not isinstance(length, int) or isinstance(length, bool) or length < 1:
            raise ValueError(f"array length must be a positive integer, got {length!r}")
        self.elem = elem
        self.length = length

    def __call__(self, values) -> list:
        values = list(values)
        if len(values) != self.length:
            raise ValueError(f"{self!r} needs {self.length} values, got {len(values)}")
        if is_float_type(self.elem):  # every element converted to the float format, like Float32(x)
            return [self.elem(v) for v in values]
        return [self.elem.wrap(int(v)) for v in values]

    def __eq__(self, other):
        return isinstance(other, ArrayType) and (self.elem, self.length) == (other.elem, other.length)

    def __hash__(self):
        return hash((self.elem, self.length))

    def __repr__(self):
        return f"Array[{self.elem!r}, {self.length}]"


class _ArrayFactory:
    def __getitem__(self, key) -> ArrayType:
        if not (isinstance(key, tuple) and len(key) == 2):
            raise TypeError("use Array[element_type, length], e.g. Array[SInt[8], 4]")
        elem, length = key
        if not is_float_type(elem):
            elem = from_annotation(elem) if not isinstance(elem, HWType) else elem
        return ArrayType(elem, length)

    def __repr__(self):
        return "Array"


Array = _ArrayFactory()
