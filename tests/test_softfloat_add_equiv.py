# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""The float add / sub is the near / far path adder of `softfloat._ADD` (M14.16).  It must return the very same bit
pattern as the previous swap-align-add-normalise-round algorithm (kept below as the reference) for every input:
exhaustively on the 8-bit formats, and on every pair of special and boundary patterns plus large random samples
(operands near each other in exponent, far apart, subnormal, cancelling) on Float16, BFloat16 and Float32."""

import random
from string import Template

import pytest

from siliconize import softfloat as sf

OLD_ADD = """\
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

INF_ADD = """\
    if aa == $INF:
        if ab == $INF and sa != sb:
            return $QNAN
        return a
    if ab == $INF:
        return b
"""


_cache: dict = {}


def reference(fmt, op):
    """The previous add / sub as a Python function (same helpers as the compiled source, old top function)."""
    if (fmt, op) not in _cache:
        c = sf._consts(fmt) | {"name": f"old_{fmt.tag}_{op}"}
        wn = fmt.m + 5
        flip = f"    b = b ^ {fmt.sign_mask}\n" if op == "sub" else ""
        inf = "" if fmt.fn else Template(INF_ADD).substitute(c)
        top = Template(OLD_ADD).substitute(c, flip=flip, MP5=fmt.m + 5, WN=wn, inf=inf)
        src = sf._HEADER + sf._unpack(fmt) + "\n\n" + sf._round_pack(fmt, wn) + "\n\n" + top
        ns: dict = {}
        exec(compile(src, "<old add>", "exec"), ns)  # noqa: S102 (our own generated source)
        _cache[fmt, op] = ns[c["name"]]
    return _cache[fmt, op]


def specials(fmt):
    """Zeros, subnormal and normal limits, ones, half-way mantissas, infinity and NaN patterns, both signs."""
    m, e = fmt.m, fmt.e
    emax = (1 << e) - 1
    mants = {0, 1, 2, (1 << m) - 1, (1 << m) - 2, 1 << (m - 1), (1 << (m - 1)) - 1, (1 << (m - 1)) + 1}
    exps = {0, 1, 2, 3, fmt.bias - 1, fmt.bias, fmt.bias + 1, emax - 2, emax - 1, emax}
    exps = {x for x in exps if 0 <= x <= emax}
    pats = {(x << m) | f for x in exps for f in mants}
    return sorted(pats | {p | fmt.sign_mask for p in pats})


def near_pair(rnd, fmt):
    """Operands whose exponents differ by little (alignment 0..4, cancellation, subnormals) or a lot."""
    w, m = fmt.width, fmt.m
    emax = (1 << fmt.e) - 1
    a = rnd.getrandbits(w)
    kind = rnd.random()
    if kind < 0.15:
        return a, rnd.getrandbits(w)
    e = (a >> m) & emax
    if kind < 0.3:                       # the same operand up to a few ulps and a sign: deep cancellation
        return a, a ^ (rnd.getrandbits(3) & rnd.getrandbits(3)) ^ (fmt.sign_mask if rnd.random() < 0.7 else 0)
    if kind < 0.4:                       # small exponents (subnormal results)
        e = rnd.randrange(0, 4)
        a = (a & fmt.sign_mask) | (e << m) | (a & ((1 << m) - 1))
    e2 = max(0, min(emax, e + rnd.randrange(-4, 5)))
    return a, (rnd.getrandbits(1) << (w - 1)) | (e2 << m) | rnd.getrandbits(m)


@pytest.fixture(params=["add", "sub"])
def op(request):
    return request.param


def _old_new(fmt, op):
    return reference(fmt, op), sf._compiled(fmt, op, None, None)


@pytest.mark.parametrize("fmt", [sf.FLOAT8_E5M2, sf.FLOAT8_E4M3FN], ids=lambda f: f.tag)
def test_exhaustive_8_bit_formats(fmt, op):
    old, new = _old_new(fmt, op)
    n = 1 << fmt.width
    bad = [(a, b) for a in range(n) for b in range(n) if old(a, b) != new(a, b)]
    assert not bad, bad[:5]


@pytest.mark.parametrize("fmt", [sf.FLOAT16, sf.BFLOAT16, sf.FLOAT32], ids=lambda f: f.tag)
def test_special_pairs_and_random_samples(fmt, op):
    old, new = _old_new(fmt, op)
    pats = specials(fmt)
    bad = [(a, b) for a in pats for b in pats if old(a, b) != new(a, b)]
    rnd = random.Random(fmt.width * 31 + (op == "sub"))
    for _ in range(60000):
        a, b = near_pair(rnd, fmt)
        if old(a, b) != new(a, b):
            bad.append((a, b))
    assert not bad, [(hex(a), hex(b)) for a, b in bad[:5]]
