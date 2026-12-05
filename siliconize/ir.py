# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""Dataflow intermediate representation.

Every value in a compiled function is a :class:`Node` in a :class:`Graph`.
Nodes are in SSA form (each one is computed once) and carry an exact integer
*value range* ``[lo, hi]``.  Bit widths are derived from that range, so the
hardware never overflows where Python would not: ``UInt[8] + UInt[8]`` is
9 bits wide, ``UInt[8] - UInt[8]`` is a 9-bit signed value, and so on.

The graph performs constant folding, common-subexpression elimination and a
few algebraic simplifications as nodes are built.
"""

from __future__ import annotations

import contextlib
import contextvars

from .types import HWType, type_for_range

COMPARE_OPS = ("lt", "le", "gt", "ge", "eq", "ne")
BINARY_OPS = ("add", "sub", "mul", "and", "or", "xor") + COMPARE_OPS
UNARY_OPS = ("neg", "inv", "shl", "shr", "cast")
# Operations (see the rules at the end of this file):
#   floordiv(a, b) / mod(a, b)  Python `//` and `%`; attrs blo/bhi: the divisor range proven on
#                               the path that uses the result (0 is never a divisor there)
#   shlv(a, b) / shrv(a, b)     shifts by a run-time amount; attrs blo/bhi: proven amount range
#   pow(a)                      a ** k, attrs k >= 2
#   sel(i, e0, e1, ...)         e[i - lo] (run-time sequence index); attrs lo
#   tblrd(i)                    word i of a run-time table (attrs table; becomes a RAM read, siliconize.memory)
#   fop(a, ...)                 a floating-point operation on bit patterns (siliconize.floats): attrs kind, ftype
#                               (and dst / int_type), lo, hi; replaced by integer logic before scheduling
M2_OPS = ("floordiv", "mod", "shlv", "shrv", "pow", "sel", "fop")


# Source references: every node carries `src`, the sorted tuple of distinct (file basename, line) pairs of the
# Python code it implements (several after CSE, helper inlining, unrolling, if-conversion, folding). A node
# takes the references current when it is built (`source`: set by the front ends per statement / expression,
# by the passes to the references of the node they replace); a node that CSE or a simplification hands out
# again gains the current references. The emitters print them as `// file.py:line` (siliconize.srcmap).
_SOURCE: contextvars.ContextVar[tuple] = contextvars.ContextVar("siliconize_source", default=())


def merge_src(*srcs) -> tuple:
    """The union of source-reference tuples, sorted and deduplicated."""
    out = set()
    for s in srcs:
        out.update(s)
    return tuple(sorted(out))


@contextlib.contextmanager
def source(src):
    """Nodes built inside take the references `src` (replacing the current ones)."""
    token = _SOURCE.set(tuple(src))
    try:
        yield
    finally:
        _SOURCE.reset(token)


def current_source() -> tuple:
    return _SOURCE.get()


class Node:
    __slots__ = ("id", "op", "args", "lo", "hi", "attrs", "name", "src")

    def __init__(self, id, op, args, lo, hi, attrs, name=None, src=()):
        self.id = id
        self.op = op
        self.args = args
        self.lo = lo
        self.hi = hi
        self.attrs = attrs
        self.name = name
        self.src = src

    def cite(self, src=None):
        """Add the references `src` (default: the current ones) to this node; constants and inputs keep theirs."""
        src = _SOURCE.get() if src is None else src
        if src and self.op not in ("const", "input") and not set(src) <= set(self.src):
            self.src = merge_src(self.src, src)
        return self

    @property
    def type(self) -> HWType:
        return type_for_range(self.lo, self.hi)

    @property
    def width(self) -> int:
        return self.type.width

    @property
    def is_const(self) -> bool:
        return self.op == "const"

    @property
    def is_bool(self) -> bool:
        return self.lo >= 0 and self.hi <= 1

    def __repr__(self):
        args = ", ".join(f"n{a.id}" for a in self.args)
        if self.op == "fop":
            from .floats import describe_fop

            return f"n{self.id} = {describe_fop(self.attrs)}({args}) : {self.type} in [{self.lo}, {self.hi}]"
        extra = f" {self.attrs}" if self.attrs else ""
        return f"n{self.id} = {self.op}({args}){extra} : {self.type} in [{self.lo}, {self.hi}]"


def csd_digits(k: int) -> list[tuple[int, int]]:
    """k in canonical signed-digit form: [(shift, +1 or -1)], fewest non-zero digits, none adjacent."""
    digits, i = [], 0
    while k:
        if k & 1:
            d = 2 - (k & 3)  # +1 if k = 1 mod 4, else -1
            digits.append((i, d))
            k -= d
        k >>= 1
        i += 1
    return digits


def evaluate(op: str, vals: list[int], attrs: dict) -> int:
    """Reference semantics of every IR operation (identical to Python's)."""
    if op == "const":
        return attrs["value"]
    a = vals[0] if vals else None
    b = vals[1] if len(vals) > 1 else None
    if op == "add":
        return a + b
    if op == "sub":
        return a - b
    if op == "mul":
        return a * b
    if op == "and":
        return a & b
    if op == "or":
        return a | b
    if op == "xor":
        return a ^ b
    if op == "lt":
        return int(a < b)
    if op == "le":
        return int(a <= b)
    if op == "gt":
        return int(a > b)
    if op == "ge":
        return int(a >= b)
    if op == "eq":
        return int(a == b)
    if op == "ne":
        return int(a != b)
    if op == "neg":
        return -a
    if op == "inv":
        return ~a
    if op == "shl":
        return a << attrs["k"]
    if op == "shr":
        return a >> attrs["k"]
    if op == "cast":
        return attrs["type"].wrap(a)
    if op == "mux":
        return vals[1] if vals[0] else vals[2]
    # Values computed outside the proven operand range (division by zero, out-of-range index or
    # shift amount) only arise on paths whose result is discarded by a mux; any defined value works.
    if op == "floordiv":
        return a // b if b != 0 else 0
    if op == "mod":
        return a % b if b != 0 else a
    if op in ("shlv", "shrv"):
        if not attrs["blo"] <= b <= attrs["bhi"]:
            return 0
        return a << b if op == "shlv" else a >> b
    if op == "pow":
        return a ** attrs["k"]
    if op == "sel":
        k = a - attrs["lo"]
        return vals[1 + k] if 0 <= k < len(vals) - 1 else 0
    if op == "fop":
        from .floats import evaluate_fop

        return evaluate_fop(vals, attrs)
    raise ValueError(f"cannot evaluate op {op!r}")


def _bitwise_range(op, a: Node, b: Node):
    if a.lo >= 0 and b.lo >= 0:
        if op == "and":
            return 0, min(a.hi, b.hi)
        # x | y >= max(x, y) for non-negative values
        return (max(a.lo, b.lo) if op == "or" else 0), (1 << max(a.hi.bit_length(), b.hi.bit_length())) - 1
    if op == "and" and a.lo >= 0:
        return 0, a.hi
    if op == "and" and b.lo >= 0:
        return 0, b.hi
    # Both values fit in a common signed type; any bitwise combination of two
    # sign-extended values of that width also fits in it.
    t = type_for_range(min(a.lo, b.lo), max(a.hi, b.hi))
    return t.min, t.max


def infer_range(op: str, args: list[Node], attrs: dict):
    if op in COMPARE_OPS:
        return 0, 1
    a = args[0]
    if op == "add":
        b = args[1]
        return a.lo + b.lo, a.hi + b.hi
    if op == "sub":
        b = args[1]
        return a.lo - b.hi, a.hi - b.lo
    if op == "mul":
        b = args[1]
        if b is a:  # a square is never negative
            return pow_range(a.lo, a.hi, 2)
        corners = [a.lo * b.lo, a.lo * b.hi, a.hi * b.lo, a.hi * b.hi]
        return min(corners), max(corners)
    if op in ("and", "or", "xor"):
        return _bitwise_range(op, a, args[1])
    if op == "neg":
        return -a.hi, -a.lo
    if op == "inv":
        return -a.hi - 1, -a.lo - 1
    if op == "shl":
        return a.lo << attrs["k"], a.hi << attrs["k"]
    if op == "shr":
        return a.lo >> attrs["k"], a.hi >> attrs["k"]
    if op == "cast":
        t = attrs["type"]
        if t.min <= a.lo and a.hi <= t.max:
            return a.lo, a.hi
        return t.min, t.max
    if op == "mux":
        c, x, y = args
        ranges = [r for r in (_refine(c, x, True), _refine(c, y, False)) if r is not None]
        if not ranges:  # cannot happen for a consistent condition; stay conservative
            ranges = [(x.lo, x.hi), (y.lo, y.hi)]
        return min(r[0] for r in ranges), max(r[1] for r in ranges)
    if op == "floordiv":
        return div_range(a.lo, a.hi, attrs["blo"], attrs["bhi"])
    if op == "mod":
        return mod_range(a.lo, a.hi, attrs["blo"], attrs["bhi"])
    if op in ("shlv", "shrv"):
        corners = [x << k if op == "shlv" else x >> k for x in (a.lo, a.hi) for k in (attrs["blo"], attrs["bhi"])]
        return min(corners), max(corners)
    if op == "pow":
        return pow_range(a.lo, a.hi, attrs["k"])
    if op == "sel":
        return min(x.lo for x in args[1:]), max(x.hi for x in args[1:])
    if op == "fop":
        from .floats import fop_range

        return fop_range(attrs)
    raise ValueError(f"no range rule for op {op!r}")


_FLIP = {"lt": "gt", "le": "ge", "gt": "lt", "ge": "le", "eq": "eq", "ne": "ne"}
_NEGATE = {"lt": "ge", "le": "gt", "gt": "le", "ge": "lt", "eq": "ne", "ne": "eq"}


def _refine(cond: Node, value: Node, taken: bool):
    """Range of `value` on the mux path where `cond == taken`; None if that path is impossible.

    Understands conditions of the form `x OP const` where `value` is `x` or `-x`,
    which makes ReLU, abs() and clamping produce exact (narrower) widths.
    """
    lo, hi = value.lo, value.hi
    if cond.op not in COMPARE_OPS:
        return lo, hi
    a, b = cond.args
    op = cond.op
    if a.is_const and not b.is_const:
        a, b, op = b, a, _FLIP[op]
    if not b.is_const:
        return lo, hi
    if not taken:
        op = _NEGATE[op]
    k = b.attrs["value"]
    if value is a:
        negate = False
    elif value.op == "neg" and value.args[0] is a:
        negate = True
    else:
        return lo, hi
    xlo, xhi = a.lo, a.hi
    if op == "lt":
        xhi = min(xhi, k - 1)
    elif op == "le":
        xhi = min(xhi, k)
    elif op == "gt":
        xlo = max(xlo, k + 1)
    elif op == "ge":
        xlo = max(xlo, k)
    elif op == "eq":
        xlo, xhi = max(xlo, k), min(xhi, k)
    if xlo > xhi:
        return None
    return (-xhi, -xlo) if negate else (xlo, xhi)


class Graph:
    """A compiled function: inputs, outputs and the nodes between them."""

    def __init__(self, name: str):
        self.name = name
        self.nodes: list[Node] = []
        self.inputs: list[Node] = []
        self.outputs: list[tuple[str, Node, HWType]] = []
        self.warnings: list[str] = []
        self._cse: dict = {}
        self.const_products: dict[int, tuple[Node, int]] = {}  # node id -> (x, k) for x * k lowered to shift-add
        # Python-level signature: array length per parameter / returned value (None = scalar).
        # Ports are always flat (one per scalar or array element); see testbench.call_python.
        self.arg_shapes: list | None = None
        self.out_shapes: list | None = None
        self.out_is_tuple: bool = False

    @property
    def module(self) -> str:
        """The Verilog module name of the top level (the Python function name unless it is a reserved word)."""
        from .verilog import verilog_name

        return verilog_name(self.name)

    # -- construction -----------------------------------------------------
    def _new(self, op, args, lo, hi, attrs, src=None):
        """A new node; `src`: its source references (default: the current ones, see `source`)."""
        node = Node(len(self.nodes), op, list(args), lo, hi, attrs, src=_SOURCE.get() if src is None else tuple(src))
        self.nodes.append(node)
        return node

    def const(self, value: int) -> Node:
        value = int(value)
        key = ("const", value)
        if key not in self._cse:
            self._cse[key] = self._new("const", [], value, value, {"value": value}, src=())
        return self._cse[key]

    def input(self, name: str, t: HWType) -> Node:
        node = self._new("input", [], t.min, t.max, {"type": t})
        node.name = name
        self.inputs.append(node)
        return node

    def op(self, op: str, *args: Node, **attrs) -> Node:
        if all(a.is_const for a in args):
            return self.const(evaluate(op, [a.attrs["value"] for a in args], attrs))
        if op in ("shlv", "shrv") and args[1].is_const:      # a shift by a known amount is a plain shift
            return self.op("shl" if op == "shlv" else "shr", args[0], k=args[1].attrs["value"])
        simplified = self._simplify(op, args, attrs)
        if simplified is not None:  # an existing node now also implements the current source
            return simplified.cite()
        lo, hi = infer_range(op, list(args), attrs)
        if lo == hi:  # the range analysis proved the value is constant
            return self.const(lo)
        key = (op, tuple(a.id for a in args), tuple(sorted(attrs.items(), key=lambda kv: kv[0])))
        if key not in self._cse:
            self._cse[key] = self._new(op, args, lo, hi, attrs)
        return self._cse[key].cite()

    def table_read(self, index: Node, table) -> Node:
        """A read of a run-time table (siliconize.memory.Table) at `index`: any word of the table's type, whatever the
        program holds now (the words are loaded later), so never folded to a constant."""
        key = ("tblrd", index.id, table.name)
        if key not in self._cse:
            self._cse[key] = self._new("tblrd", [index], table.type.min, table.type.max, {"table": table})
        return self._cse[key].cite()

    def _simplify(self, op, args, attrs):
        def is_c(n, v):
            return n.is_const and n.attrs["value"] == v

        if op == "add":
            a, b = args
            if is_c(a, 0):
                return b
            if is_c(b, 0):
                return a
        if op == "sub" and is_c(args[1], 0):
            return args[0]
        if op == "mul":
            a, b = args
            if is_c(a, 0) or is_c(b, 0):
                return self.const(0)
            if is_c(a, 1):
                return b
            if is_c(b, 1):
                return a
            if a.is_const != b.is_const:
                return self._const_mul(b if a.is_const else a, (a if a.is_const else b).attrs["value"])
        if op in ("shl", "shr") and attrs["k"] == 0:
            return args[0]
        if op == "cast":
            t = attrs["type"]
            if t.min <= args[0].lo and args[0].hi <= t.max:
                return args[0]
        if op == "mux":
            c, x, y = args
            if c.is_const:
                return x if c.attrs["value"] else y
            if x is y:
                return x
        if op in ("floordiv", "mod") and args[1].is_const and abs(args[1].attrs["value"]) == 1:
            if op == "mod":
                return self.const(0)
            return args[0] if args[1].attrs["value"] == 1 else self.op("neg", args[0])
        if op == "pow" and attrs["k"] == 1:
            return args[0]
        if op == "sel" and all(x is args[1] for x in args[2:]):
            return args[1]
        return None

    def _const_mul(self, x: Node, k: int):
        """x * k (k a compile-time constant) as shifts and adds of x in canonical signed digits, when
        `timing.const_mul_in_fabric` says that beats a DSP multiplier (the rule is documented there);
        None keeps the `mul` node. A multiplication by +-2**n is just a shift (wiring). The result
        node carries the exact range of x * k, as the `mul` would, though the partial sums are wider."""
        from . import timing

        digits = csd_digits(k)
        if not timing.const_mul_in_fabric(x.width, k):
            return None
        shifted = lambda i: x if i == 0 else self.op("shl", x, k=i)  # noqa: E731
        pos = [shifted(i) for i, d in digits if d > 0]
        neg = [shifted(i) for i, d in digits if d < 0]
        if not pos:  # all terms negative: -(sum), so that only the last node is a negation
            pos, neg, negate = neg, [], True
        else:
            negate = False
        acc = pos[0]
        for t in pos[1:]:
            acc = self.op("add", acc, t)
        for t in neg:
            acc = self.op("sub", acc, t)
        if negate:
            acc = self.op("neg", acc)
        corners = (x.lo * k, x.hi * k)
        lo, hi = min(corners), max(corners)
        if (acc.lo, acc.hi) != (lo, hi):  # tighter than the interval arithmetic of the tree
            key = ("constmul", x.id, k)
            if key not in self._cse:
                self._cse[key] = self._new(acc.op, acc.args, lo, hi, dict(acc.attrs))
            acc = self._cse[key].cite()
        self.const_products[acc.id] = (x, k)
        return acc

    def add_output(self, name: str, node: Node, t: HWType):
        self.outputs.append((name, node, t))

    # -- analysis ---------------------------------------------------------
    def live_nodes(self) -> list[Node]:
        """Nodes reachable from the outputs, in topological order."""
        live: set[int] = set()
        stack = [node for _, node, _ in self.outputs]
        while stack:
            n = stack.pop()
            if n.id in live:
                continue
            live.add(n.id)
            stack.extend(n.args)
        return [n for n in self.nodes if n.id in live]

    def interpret(self, *args: int):
        """Run the graph in Python (bit-exact model of the generated hardware)."""
        if len(args) != len(self.inputs):
            raise TypeError(f"{self.name} expects {len(self.inputs)} arguments")
        values: dict[int, int] = {}
        for node, v in zip(self.inputs, args):
            t = node.attrs["type"]
            if not t.fits(v):
                raise ValueError(f"{v} does not fit input {node.name}: {t}")
            values[node.id] = v
        for n in self.live_nodes():
            if n.op != "input":
                values[n.id] = evaluate(n.op, [values[a.id] for a in n.args], n.attrs)
        results = [t.wrap(values[node.id]) for _, node, t in self.outputs]
        return results[0] if len(results) == 1 else tuple(results)

    def dump(self) -> str:
        float_ir = getattr(self, "float_ir", None)
        if float_ir is not None:  # floating point: the float-level graph, then what it became
            ops = sum(1 for n in self.live_nodes() if n.op not in ("input", "const"))
            return float_ir.dump() + f"\n  (soft-float lowering: {ops} integer operations)"
        lines = [f"graph {self.name}"]
        lines += [f"  {n!r}" for n in self.live_nodes()]
        lines += [f"  output {name} = n{node.id} : {t}" for name, node, t in self.outputs]
        return "\n".join(lines)


# -- exact range rules and path facts --------------------------------------------------------

def _divisor_parts(blo: int, bhi: int):
    """The divisor range split into its negative and positive parts (0 is never a divisor)."""
    parts = []
    if bhi >= 1:
        parts.append((max(blo, 1), bhi))
    if blo <= -1:
        parts.append((blo, min(bhi, -1)))
    return parts


def div_range(alo: int, ahi: int, blo: int, bhi: int):
    """Exact range of Python's a // b. On each sign part of b, a / b is monotone in a and in b,
    so the extremes are at the corners."""
    qs = [x // y for p in _divisor_parts(blo, bhi) for x in (alo, ahi) for y in p]
    return (min(qs), max(qs)) if qs else (0, 0)


def mod_range(alo: int, ahi: int, blo: int, bhi: int):
    """Sound (exact for constant divisors) range of Python's a % b, which has the sign of b."""
    ranges = []
    for p, q in _divisor_parts(blo, bhi):
        if p == q and alo // p == ahi // p:  # constant divisor, one quotient: r = a - p*q is monotone
            k = alo // p
            ranges.append((alo - p * k, ahi - p * k))
        elif p > 0:
            if 0 <= alo and ahi < p:  # |a| < b: a % b == a
                ranges.append((alo, ahi))
            else:
                ranges.append((0, min(q - 1, ahi) if alo >= 0 else q - 1))
        else:
            if q < alo and ahi <= 0:
                ranges.append((alo, ahi))
            else:
                ranges.append((max(p + 1, alo) if ahi <= 0 else p + 1, 0))
    if not ranges:
        return alo, ahi
    return min(r[0] for r in ranges), max(r[1] for r in ranges)


def pow_range(lo: int, hi: int, k: int):
    """Exact range of x ** k for x in [lo, hi], k >= 0."""
    if k == 0:
        return 1, 1
    if k % 2:
        return lo ** k, hi ** k
    top = max(lo ** k, hi ** k)
    bottom = 0 if lo <= 0 <= hi else min(lo ** k, hi ** k)
    return bottom, top


def implied_facts(cond: Node, taken: bool, target: Node, depth: int = 0):
    """Facts `(op, k)` meaning `target OP k` that hold whenever `cond` is `taken` (True/False).

    Understands comparisons of `target` with constants, `not`/truthiness tests, `and` (chained
    comparisons) and the mux forms built for Python's `and`/`or` on conditions.
    """
    if depth > 16:
        return
    if cond.op in COMPARE_OPS:
        a, b = cond.args
        op = cond.op
        if a.is_const and not b.is_const:
            a, b, op = b, a, _FLIP[op]
        if not b.is_const:
            return
        k = b.attrs["value"]
        if a is target:
            yield (op if taken else _NEGATE[op]), k
        elif a.is_bool and op in ("eq", "ne") and k in (0, 1) and a.op in COMPARE_OPS + ("and", "or", "mux"):
            truth = bool(k) if op == "eq" else not k
            yield from implied_facts(a, truth if taken else not truth, target, depth + 1)
    elif cond.op in ("and", "or") and all(x.is_bool for x in cond.args):
        if (cond.op == "and") == taken:  # and taken: both hold; or not taken: neither holds
            for x in cond.args:
                yield from implied_facts(x, taken, target, depth + 1)
    elif cond.op == "mux" and cond.is_bool:
        c, x, y = cond.args
        if y is c and taken:  # `c and x`
            yield from implied_facts(c, True, target, depth + 1)
            yield from implied_facts(x, True, target, depth + 1)
        elif x is c and not taken:  # `c or y`
            yield from implied_facts(c, False, target, depth + 1)
            yield from implied_facts(y, False, target, depth + 1)


def apply_fact(lo: int, hi: int, excluded: set, op: str, k: int):
    if op == "lt":
        hi = min(hi, k - 1)
    elif op == "le":
        hi = min(hi, k)
    elif op == "gt":
        lo = max(lo, k + 1)
    elif op == "ge":
        lo = max(lo, k)
    elif op == "eq":
        lo, hi = max(lo, k), min(hi, k)
    elif op == "ne":
        excluded.add(k)
    return lo, hi
