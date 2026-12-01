# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""Bit-exact IEEE-754-style binary floating point for any format, as siliconize-compilable Python.

A format `Format(e, m)` has a sign bit, `e` exponent bits and `m` stored mantissa bits (width
1 + e + m, bias 2**(e-1) - 1, subnormals, infinities, NaN).  Every operation rounds to nearest,
ties to even, and any NaN result is the canonical quiet NaN (sign 0, exponent all ones, mantissa MSB
1, the rest 0).  Subnormals are supported on input and output (no flush to zero).

The arithmetic is plain Python over the unsigned bit patterns, written in the subset the compiler
accepts (constant-bound loops, integer operators, run-time shifts and divisions, helper calls), so the
pipeliner, the scheduler, the timing model and the whole verification chain apply unchanged.  There
is ONE implementation: `function_source` generates the source text, the compiler turns it into
hardware, and `python_op` executes the very same text as Python (the golden model).

API
---
    FLOAT16, BFLOAT16, FLOAT32, FLOAT64, FLOAT8_E5M2        named formats (Format instances)
    Format(e, m)         .width .bias .sign_mask .inf .qnan .tag, .unpack(bits) -> (sign, exp, frac)
    OPS                  the operation names
    function_source(fmt, op, int_type=None, to=None) -> (source, function_name)
    python_op(fmt, op, *args, int_type=None, to=None) -> int

`op` is one of
    add sub mul div            (a, b)  -> bits               UInt[W] x UInt[W] -> UInt[W]
    neg abs                    (a)     -> bits               (NaN stays the canonical NaN)
    lt le eq ne gt ge          (a, b)  -> 0 or 1             UInt[1]   (NaN: false, except ne)
    min max                    (a, b)  -> bits               (NaN if either is NaN; min(-0, +0) = -0)
    from_int                   (x)     -> bits               `int_type` = "SInt[n]" or "UInt[n]"; x is the
                                                             integer value (signed for SInt)
    to_int                     (a)     -> integer            `int_type` as above; truncates toward zero,
                                                             NaN -> 0, saturates (inf, out of range)
    convert                    (a)     -> bits of `to`       `to` = the destination Format; rounds, overflow
                                                             to inf
The generated source is self-contained: it imports `UInt` and `SInt` from siliconize, defines the
helpers and a top function `function_name`; write it to a file and compile it like any user function.
Arguments and results of `python_op` are plain ints (bit patterns; for `from_int` / `to_int` the
integer itself).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from decimal import Decimal, getcontext
from functools import lru_cache
from string import Template


@dataclass(frozen=True)
class Format:
    """Binary floating-point format: `e` exponent bits, `m` stored mantissa bits."""

    e: int
    m: int
    fn: bool = False   # "finite + NaN" variant (OCP E4M3FN): no infinities, only exponent-all-ones/mantissa-all-ones is NaN

    def __post_init__(self):
        if self.e < 2 or self.m < 1:
            raise ValueError(f"Float[{self.e}, {self.m}]: need at least 2 exponent bits and 1 mantissa bit")

    @property
    def width(self) -> int:
        return 1 + self.e + self.m

    @property
    def bias(self) -> int:
        return (1 << (self.e - 1)) - 1

    @property
    def sign_mask(self) -> int:
        return 1 << (self.e + self.m)

    @property
    def inf(self) -> int:
        """Bit pattern of +infinity (also the exponent-field mask; a `fn` format has no infinity)."""
        return ((1 << self.e) - 1) << self.m

    @property
    def qnan(self) -> int:
        return self.inf | ((1 << self.m) - 1 if self.fn else 1 << (self.m - 1))

    @property
    def nan_limit(self) -> int:
        """Magnitude patterns above this are NaN: the infinity pattern, or the largest finite one for `fn`."""
        return self.qnan - 1 if self.fn else self.inf

    @property
    def tag(self) -> str:
        return f"e{self.e}m{self.m}" + ("fn" if self.fn else "")

    def unpack(self, bits: int) -> tuple[int, int, int]:
        return bits >> (self.e + self.m), (bits >> self.m) & ((1 << self.e) - 1), bits & ((1 << self.m) - 1)


FLOAT16 = Format(5, 10)
BFLOAT16 = Format(8, 7)
FLOAT32 = Format(8, 23)
FLOAT64 = Format(11, 52)
FLOAT8_E5M2 = Format(5, 2)
FLOAT8_E4M3FN = Format(4, 3, fn=True)

ARITH = ("add", "sub", "mul", "div", "min", "max")
COMPARE = ("lt", "le", "eq", "ne", "gt", "ge")
UNARY = ("neg", "abs")
OPS = ARITH + COMPARE + UNARY + ("sqrt", "exp", "from_int", "to_int", "convert")


def _steps(width: int) -> list[int]:
    """Powers of two, descending, whose sum is at least width - 1 (leading-zero normalisation)."""
    k = 1
    while 2 * k < width:
        k *= 2
    out = []
    while k:
        out.append(k)
        k //= 2
    return out


def _consts(fmt: Format) -> dict:
    return dict(W=fmt.width, E=fmt.e, M=fmt.m, BIAS=fmt.bias, SIGN=fmt.sign_mask, INF=fmt.inf, QNAN=fmt.qnan, NANLIM=fmt.nan_limit,
                EMAXF=(1 << fmt.e) - 1, MMASK=(1 << fmt.m) - 1, ABSMASK=fmt.sign_mask - 1, HID=1 << fmt.m,
                WM1=fmt.width - 1, TAG=fmt.tag)


def _normalize(var: str, width: int, count: str) -> str:
    """Shift `var` (below 2**width) left until its top bit is set, adding the shift to `count`: log2 steps
    of `if v < c: v = v << k` (the compiler narrows `v` to `v < c` inside the branch, so every width is exact)."""
    return "".join(f"    if {var} < {1 << (width - k)}:\n        {var} = {var} << {k}\n        {count} += {k}\n"
                   for k in _steps(width)).rstrip("\n")


def _round_pack(fmt: Format, wn: int) -> str:
    """`rp_<tag>_<wn>(sign, m, q)`: the value m * 2**q (0 <= m < 2**wn, wn >= fmt.m + 3, the lowest bit of m may
    be a sticky bit) rounded to the format, to nearest even, subnormals and overflow included, packed with `sign`."""
    c = _consts(fmt) | {"WN": wn, "SH0": wn - fmt.m - 1, "MAXS": fmt.m + 2}
    if fmt.fn:  # overflow has no infinity to go to: it is the NaN
        bits = (f"    bits = min((eb << {fmt.m}) + kept + up, {fmt.qnan})\n"
                f"    if bits == {fmt.qnan}:\n        return {fmt.qnan}")
    else:
        bits = f"    bits = min((eb << {fmt.m}) + kept + up, {fmt.inf})"
    return Template("""\
def rp_${TAG}_${WN}(sign, m, q):
    lz = 0
$norm
    be = q - lz + ($WN - 1) + $BIAS
    s = max(min(1 - be, $MAXS), 0)
    sh = $SH0 + s
    kept = m >> sh
    guard = (m >> (sh - 1)) & 1
    low = m & ((1 << (sh - 1)) - 1)
    up = 1 if (guard == 1 and (low != 0 or (kept & 1) == 1)) else 0
    eb = min(max(be, 1) - 1, $EMAXF)
$bits
    return (sign << $WM1) | bits if m != 0 else sign << $WM1
""").substitute(c, norm=_normalize("m", wn, "lz"), bits=bits)


def _unpack(fmt: Format) -> str:
    """`sig_exp_<tag>(x)`: (significand with the hidden bit, effective exponent field) of a finite pattern."""
    return Template("""\
def sig_exp_$TAG(x):
    e = (x >> $M) & $EMAXF
    return (x & $MMASK) | ($HID if e != 0 else 0), max(e, 1)
""").substitute(_consts(fmt))


# Infinity handling of each operation, inserted only for formats that have infinities (not `fn` ones).
_INF = dict(
    add="""\
    if aa == $INF:
        if ab == $INF and sa != sb:
            return $QNAN
        return a
    if ab == $INF:
        return b
""",
    mul="""\
    if aa == $INF or ab == $INF:
        if aa == 0 or ab == 0:
            return $QNAN
        return (sign << $WM1) | $INF
""",
    div="""\
    if aa == $INF:
        if ab == $INF:
            return $QNAN
        return (sign << $WM1) | $INF
    if ab == $INF:
        return sign << $WM1
""",
    sqrt="""\
    if aa == $INF:
        return a
""",
    exp="""\
    if aa == $INF:
        return 0 if (a >> $WM1) == 1 else a
""",
    to_int="""\
    if aa == $INF:
        return $inf_result
""",
    convert="""\
    if aa == $INF:
        return $DINFRES
""",
)


def _inf(fmt: Format, op: str, c: dict) -> str:
    """The infinity cases of `op` (empty for a format without infinities)."""
    return "" if fmt.fn else Template(_INF[op]).substitute(c)


_HEADER = "from siliconize import SInt, UInt\n\n\n"

_ADD = """\
def $name(a: UInt[$W], b: UInt[$W]) -> UInt[$W]:
$flip    sa = a >> $WM1
    sb = b >> $WM1
    aa = a & $ABSMASK
    ab = b & $ABSMASK
    if aa > $NANLIM or ab > $NANLIM:
        return $QNAN
$inf    big = aa if aa >= ab else ab
    small = ab if aa >= ab else aa
    sg = sa if aa >= ab else sb
    ss = sb if aa >= ab else sa
    sigb, eb = sig_exp_$TAG(big)
    sigs, es = sig_exp_$TAG(small)
    d = min(max(eb - es, 0), $MP5)
    sx = sigs << 3
    smx = (sx >> d) | (1 if (sx & ((1 << d) - 1)) != 0 else 0)
    tot = UInt[$WN]((sigb << 3) + smx if sg == ss else (sigb << 3) - smx)
    return rp_${TAG}_${WN}(sg if tot != 0 else sa & sb, tot, eb - $BIAS - $M - 3)
"""

_MUL = """\
def $name(a: UInt[$W], b: UInt[$W]) -> UInt[$W]:
    sign = (a ^ b) >> $WM1
    aa = a & $ABSMASK
    ab = b & $ABSMASK
    if aa > $NANLIM or ab > $NANLIM:
        return $QNAN
$inf    siga, ea = sig_exp_$TAG(aa)
    sigb, eb = sig_exp_$TAG(ab)
    return rp_${TAG}_${WN}(sign, siga * sigb, ea + eb - 2 * $BIAS - 2 * $M)
"""

_DIV = """\
def $name(a: UInt[$W], b: UInt[$W]) -> UInt[$W]:
    sign = (a ^ b) >> $WM1
    aa = a & $ABSMASK
    ab = b & $ABSMASK
    if aa > $NANLIM or ab > $NANLIM:
        return $QNAN
$inf    if ab == 0:
        if aa == 0:
            return $QNAN
        return $DIV0
    if aa == 0:
        return sign << $WM1
    na, ea = sig_exp_$TAG(aa)
    nb, eb = sig_exp_$TAG(ab)
    la = 0
$norm_a
    lb = 0
$norm_b
    nb = UInt[$M + 1](nb) | $HID
    num = UInt[$M + 1](na) << ($M + 3)
    qt = num // nb
    rem = num - qt * nb
    return rp_${TAG}_${WN}(sign, (qt << 1) | (1 if rem != 0 else 0), (ea - la) - (eb - lb) - ($M + 4))
"""

_SQRT = """\
def $name(a: UInt[$W]) -> UInt[$W]:
    aa = a & $ABSMASK
    if aa > $NANLIM:
        return $QNAN
    if aa == 0:
        return a
    if (a >> $WM1) == 1:
        return $QNAN
$inf    na, ea = sig_exp_$TAG(aa)
    la = 0
$norm_a
    odd = (ea - la + $BIAS + $M) & 1
    h = (ea - la + $BIAS + $M - odd) >> 1
    x = (na << odd) << $SHIFT
    root = 0
    rem = 0
    for i in range($N):
        rem = UInt[$N + 2]((rem << 2) | ((x >> ($TOP - 2 * i)) & 3))
        t = (root << 2) | 1
        if rem >= t:
            rem = rem - t
            root = (root << 1) | 1
        else:
            root = root << 1
    return rp_${TAG}_${WN}(0, (root << 1) | (1 if rem != 0 else 0), h - $BIAS - $M - $K - 1)
"""

_EXP = """\
def $name(a: UInt[$W]) -> UInt[$W]:
    aa = a & $ABSMASK
    if aa > $NANLIM:
        return $QNAN
$inf    sign = a >> $WM1
    sig, e = sig_exp_$TAG(aa)
    if e - $BIAS >= $IB:
        return 0 if sign == 1 else $OVERFLOW
    t = e - $BIAS - $M + $P
    xf = (sig << min(max(t, 0), $SHL)) >> min(max(-t, 0), $M + 1)
    prod = xf * $LOG2E
    kabs = prod >> $FQ
    frac = prod & $FMASK
    neg = 1 if (sign == 1 and frac != 0) else 0
    k = (-kabs - neg) if sign == 1 else kabs
    fq = ($FQONE - frac) if neg == 1 else frac
    fr = fq >> $FQSH
    i = min(fr >> $RB, $IMAX)
    r = fr & $RMASK
    tab = $table
    p = $c_top
$horner    val = (tab[i] * p) >> $P
    return rp_${TAG}_${WN}(0, val, k - $P)
"""

_COMPARE = """\
def $name(a: UInt[$W], b: UInt[$W]) -> $ret:
    aa = a & $ABSMASK
    ab = b & $ABSMASK
    if aa > $NANLIM or ab > $NANLIM:
        return $nan
    ka = -aa if (a >> $WM1) == 1 else aa
    kb = -ab if (b >> $WM1) == 1 else ab
    $final
"""

_FROM_INT = """\
def $name(x: $kind[$n]) -> UInt[$W]:
    sign = $sign
    mag = $mag
    return rp_${TAG}_${WN}(sign, mag << $pad, -$pad)
"""

_TO_INT = """\
def $name(a: UInt[$W]) -> $kind[$n]:
    sign = a >> $WM1
    aa = a & $ABSMASK
    if aa > $NANLIM:
        return 0
$inf    sig, e = sig_exp_$TAG(aa)
    t = e - $BIAS - $M
    mag = (sig << min(max(t, 0), $n + 1)) >> min(max(-t, 0), $M + 1)
$tail"""

_CONVERT = """\
def $name(a: UInt[$W]) -> UInt[$DW]:
    sign = a >> $WM1
    aa = a & $ABSMASK
    if aa > $NANLIM:
        return $DQNAN
$inf    sig, e = sig_exp_$TAG(aa)
    return rp_${DTAG}_${WN}(sign, sig << $pad, e - $BIAS - $M - $pad)
"""


EXP_INDEX_BITS = 4      # 2**(i/16) table of the exponential: the residual argument is below 2**-4


def _exp_params(fmt: Format) -> dict:
    """The constants of `exp`. x is converted to fixed point with P = m + 8 fraction bits, multiplied by log2(e) (Q bits) and
    split into an integer k and a fraction f of P bits; 2**f = 2**(i/16) * 2**r (i the top 4 bits of f) with 2**r from a
    Horner polynomial of the Taylor series of e**(r ln 2), all unsigned fixed point with P fraction bits."""
    getcontext().prec = 120
    ln2 = Decimal(2).ln()
    p = fmt.m + 8
    limit = ln2 * (fmt.bias + fmt.m + 2)               # |x| above this overflows / underflows to the last bit
    ib = (int(limit) + 1).bit_length()
    q = p + ib + 2
    rb = p - EXP_INDEX_BITS
    step = ln2 / (1 << EXP_INDEX_BITS)
    degree, term, fact = 1, step, Decimal(1)
    while term * step / (degree + 1) >= Decimal(2) ** -(p + 1):     # the first omitted Taylor term is below 2**-(P + 1)
        degree += 1
        term = term * step / degree
    coeffs = [int((ln2 ** n / Decimal(_factorial(n)) * (1 << p)).to_integral_value()) for n in range(degree + 1)]
    table = [int((Decimal(2) ** (Decimal(i) / (1 << EXP_INDEX_BITS)) * (1 << p)).to_integral_value()) for i in range(1 << EXP_INDEX_BITS)]
    return dict(P=p, IB=ib, Q=q, RB=rb, FQ=p + q, FQSH=q, FQONE=1 << (p + q), FMASK=(1 << (p + q)) - 1, RMASK=(1 << rb) - 1, IMAX=(1 << EXP_INDEX_BITS) - 1,
                SHL=max(ib - 1 - fmt.m + p, 0), LOG2E=int((1 / ln2 * (1 << q)).to_integral_value()), WN=p + 2, table=table,
                c_top=coeffs[-1], coeffs=coeffs)


def _factorial(n: int) -> int:
    return 1 if n < 2 else n * _factorial(n - 1)


def _parse_int_type(int_type: str | None) -> tuple[str, int]:
    mt = re.fullmatch(r"(SInt|UInt)\[(\d+)\]", (int_type or "").replace(" ", ""))
    if not mt:
        raise ValueError(f"int_type must look like 'SInt[16]' or 'UInt[8]', not {int_type!r}")
    return mt.group(1), int(mt.group(2))


def _body(fmt: Format, op: str, int_type: str | None, to: Format | None) -> tuple[str, str]:
    """(helper source, top function source) of `op`; the top function is named `fp_<tag>_<op>...`."""
    c = _consts(fmt) | {"name": f"fp_{fmt.tag}_{op}"}
    helpers = [_unpack(fmt)]
    if op in ("add", "sub"):
        wn = fmt.m + 5
        helpers.append(_round_pack(fmt, wn))
        flip = f"    b = b ^ {fmt.sign_mask}\n" if op == "sub" else ""
        top = Template(_ADD).substitute(c, flip=flip, MP5=fmt.m + 5, WN=wn, inf=_inf(fmt, "add", c))
    elif op == "mul":
        wn = 2 * fmt.m + 2
        helpers.append(_round_pack(fmt, wn))
        top = Template(_MUL).substitute(c, WN=wn, inf=_inf(fmt, "mul", c))
    elif op == "div":
        wn = fmt.m + 5
        helpers.append(_round_pack(fmt, wn))
        top = Template(_DIV).substitute(c, WN=wn, inf=_inf(fmt, "div", c),
                                        DIV0=fmt.qnan if fmt.fn else f"(sign << {fmt.width - 1}) | {fmt.inf}",
                                        norm_a=_normalize("na", fmt.m + 1, "la"),
                                        norm_b=_normalize("nb", fmt.m + 1, "lb"))
    elif op == "sqrt":
        # r = floor(sqrt(S * 4**k)) by digit recurrence, S = the significand with an even exponent; the root has
        # at least m + 2 bits, so root plus a sticky bit (remainder != 0) rounds correctly in rp_
        k = (fmt.m + 1) // 2 + 1
        n = k + (fmt.m + 3) // 2
        wn = n + 1
        helpers.append(_round_pack(fmt, wn))
        top = Template(_SQRT).substitute(c, WN=wn, K=k, N=n, SHIFT=2 * k, TOP=2 * n - 2, inf=_inf(fmt, "sqrt", c),
                                         norm_a=_normalize("na", fmt.m + 1, "la"))
    elif op == "exp":
        ep = _exp_params(fmt)
        helpers.append(_round_pack(fmt, ep["WN"]))
        horner = "".join(f"    p = {ep['coeffs'][n]} + ((p * r) >> {ep['P']})\n" for n in range(len(ep["coeffs"]) - 2, -1, -1))
        top = Template(_EXP).substitute(c | ep, horner=horner, inf=_inf(fmt, "exp", c), OVERFLOW=fmt.qnan if fmt.fn else fmt.inf)
    elif op in ("neg", "abs"):
        expr = f"a ^ {fmt.sign_mask}" if op == "neg" else f"a & {fmt.sign_mask - 1}"
        top = (f"def {c['name']}(a: UInt[{fmt.width}]) -> UInt[{fmt.width}]:\n"
               f"    if (a & {fmt.sign_mask - 1}) > {fmt.nan_limit}:\n        return {fmt.qnan}\n    return {expr}\n")
    elif op in COMPARE or op in ("min", "max"):
        if op in COMPARE:
            cmp = {"lt": "<", "le": "<=", "eq": "==", "ne": "!=", "gt": ">", "ge": ">="}[op]
            ret, nan, final = "UInt[1]", "1" if op == "ne" else "0", f"return 1 if ka {cmp} kb else 0"
        else:
            combine = "a | b" if op == "min" else "a & b"
            pick = "a if ka < kb else b" if op == "min" else "a if ka > kb else b"
            ret, nan, final = f"UInt[{fmt.width}]", str(fmt.qnan), f"return ({combine}) if ka == kb else ({pick})"
        top = Template(_COMPARE).substitute(c, ret=ret, nan=nan, final=final)
    elif op == "from_int":
        kind, n = _parse_int_type(int_type)
        wn = max(n, fmt.m + 3)
        helpers.append(_round_pack(fmt, wn))
        c["name"] = f"fp_{fmt.tag}_from_{kind.lower()}{n}"
        top = Template(_FROM_INT).substitute(c, kind=kind, n=n, WN=wn, pad=wn - n,
                                             sign="1 if x < 0 else 0" if kind == "SInt" else "0",
                                             mag="-x if x < 0 else x" if kind == "SInt" else "x")
    elif op == "to_int":
        kind, n = _parse_int_type(int_type)
        c["name"] = f"fp_{fmt.tag}_to_{kind.lower()}{n}"
        if kind == "SInt":
            hi = (1 << (n - 1)) - 1
            inf_result = f"{-hi - 1} if sign == 1 else {hi}"
            tail = f"    return -min(mag, {hi + 1}) if sign == 1 else min(mag, {hi})\n"
        else:
            hi = (1 << n) - 1
            inf_result = f"0 if sign == 1 else {hi}"
            tail = f"    return 0 if sign == 1 else min(mag, {hi})\n"
        top = Template(_TO_INT).substitute(c, kind=kind, n=n, tail=tail, inf=_inf(fmt, "to_int", c | {"inf_result": inf_result}))
    elif op == "convert":
        if to is None:
            raise ValueError("convert needs the destination format (to=)")
        wn = max(fmt.m + 1, to.m + 3)
        helpers.append(_round_pack(to, wn))
        c["name"] = f"fp_{fmt.tag}_to_{to.tag}"
        dinf = to.qnan if to.fn else f"(sign << {to.width - 1}) | {to.inf}"  # infinity into a format without one: NaN
        top = Template(_CONVERT).substitute(c, DW=to.width, DQNAN=to.qnan, DTAG=to.tag, WN=wn, pad=wn - (fmt.m + 1),
                                            inf=_inf(fmt, "convert", c | {"DINFRES": dinf}))
    else:
        raise ValueError(f"unknown operation {op!r}; expected one of {OPS}")
    return "\n\n".join(helpers), top


@lru_cache(maxsize=None)
def function_source(fmt: Format, op: str, int_type: str | None = None, to: Format | None = None) -> tuple[str, str]:
    """(source text, function name) of `op` for `fmt`; see the module docstring."""
    helpers, top = _body(fmt, op, int_type, to)
    return _HEADER + helpers + "\n\n" + top, re.search(r"^def (\w+)\(", top, re.M).group(1)


@lru_cache(maxsize=None)
def _compiled(fmt: Format, op: str, int_type: str | None, to: Format | None):
    source, name = function_source(fmt, op, int_type, to)
    namespace: dict = {}
    exec(compile(source, f"<softfloat {name}>", "exec"), namespace)  # noqa: S102 (our own generated source)
    return namespace[name]


def python_op(fmt: Format, op: str, *args: int, int_type: str | None = None, to: Format | None = None) -> int:
    """Evaluate `op` on bit patterns in plain Python: the same source the hardware is built from."""
    return _compiled(fmt, op, int_type, to)(*args)
