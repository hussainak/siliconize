# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""Delay model: how long each IR operation takes on a device family.

This is the shared interface for everything that schedules hardware (automatic pipelining,
loop scheduling, resource sharing). Every consumer should only call the functions here, never
hard-code delays.

All delays are in nanoseconds and *include routing*: every operation's delay contains the net
that brings its operands (one typical net per logic level), so a path's delay is the sum of its
operations plus ``reg_overhead`` (clock-to-out + setup + clock uncertainty) for the registers at
its ends.

Calibration (``spartan6``): against Xilinx ISE 14.7 post-place-and-route static timing (``trce``,
XC6SLX9-2, slow corner) of ~60 probe designs; method, table and residuals in docs/TIMING.md
(reproduce with ``scripts/timing_probes.py``). The model is deliberately on the *safe* side
(it over-estimates more often than it under-estimates); the pipeliner adds a margin on top.
The other families are scaled first estimates, not yet calibrated against their tools.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .ir import COMPARE_OPS, Graph, Node, csd_digits
from .types import ceil_div


@dataclass(frozen=True)
class Family:
    name: str
    lut: float           # one LUT level, including the net into it
    carry_per_bit: float  # carry chain, per bit
    dsp_mul: float       # one DSP multiplier (combinational A*B, nets in and out included)
    dsp_width: int       # max signed operand width of one DSP multiplier
    reg_overhead: float  # clock-to-out + setup + clock uncertainty of a register stage
    carry_base: float = 0.0   # an adder/comparator besides its per-bit chain: LUT, carry in/out, net
    dsp_add: float = 0.0      # an adder fed by a product, built as the DSP's post-adder / cascade
    dsp_step: float = 0.0     # per extra DSP row or column of a multiplier wider than one DSP
    dsp_preadd: float = 0.0   # extra when an operand is an add/sub the vendor tool may fold into the DSP's pre-adder
    input_delay: float = 0.0  # input ports arrive this late after the clock (board wrapper's FIFO read)
    carry_chained: float = 0.0  # an adder fed by another adder in the same stage (ripples overlap)
    div_base: float = 0.0     # one restoring-divider step (subtract + select) ...
    div_per_bit: float = 0.0  # ... plus this per divisor bit
    fanout_ns: float = 0.0    # extra net delay per doubling of a signal's fanout beyond FANOUT_FREE loads
    ram_read: float = 2.0     # clock-to-out of a block RAM's read data register (estimate), net out included
    calibrated: bool = False

    def carry(self, width: int) -> float:
        return self.carry_base + self.carry_per_bit * width

    def chained(self, width: int) -> float:
        """An adder whose operand comes from another adder in the same stage: both carry chains
        ripple from the LSB at once, so it adds about one LUT level, not a second full chain."""
        return self.carry_chained + 0.25 * self.carry_per_bit * width

    def div_step(self, m: int) -> float:
        return self.div_base + self.div_per_bit * m


FAMILIES = {
    # Spartan-6 -2: calibrated against ISE 14.7 trce, see docs/TIMING.md.
    "spartan6": Family("spartan6", lut=1.15, carry_per_bit=0.025, dsp_mul=5.2, dsp_width=18, reg_overhead=1.15,
                       carry_base=1.25, dsp_add=2.75, dsp_step=3.1, input_delay=1.8, carry_chained=1.35,
                       div_base=2.3, div_per_bit=0.09, calibrated=True,
                       dsp_preadd=2.2, fanout_ns=0.4),   # ISE trce: Tdspdo_D_P 7.38 ns vs Tdspdo_A_P / _B_P 5.15-5.22 ns
    # Artix-7 -1: roughly 1.5x faster fabric (estimate).
    "xilinx7": Family("xilinx7", lut=0.75, carry_per_bit=0.015, dsp_mul=3.2, dsp_width=25, reg_overhead=0.75,
                      carry_base=0.85, dsp_add=1.8, dsp_step=2.0, input_delay=1.2, carry_chained=0.55,
                      dsp_preadd=0.8,  # DSP48E1 pre-adder (estimate from the data sheet, not measured)
                      div_base=1.1, div_per_bit=0.05),
    # iCE40 HX/UP: slow fabric, no general DSPs on HX (estimate).
    "ice40": Family("ice40", lut=1.6, carry_per_bit=0.25, dsp_mul=9.0, dsp_width=16, reg_overhead=1.5,
                    carry_base=1.6, dsp_add=3.0, dsp_step=5.0, input_delay=2.0, carry_chained=1.6,
                    div_base=2.4, div_per_bit=0.3),
    # ECP5 -6 (estimate).
    "ecp5": Family("ecp5", lut=1.0, carry_per_bit=0.06, dsp_mul=5.5, dsp_width=18, reg_overhead=1.0,
                   carry_base=1.3, dsp_add=3.0, dsp_step=3.0, input_delay=1.8, carry_chained=1.0,
                   div_base=1.8, div_per_bit=0.12),
}


def family(name: str | Family) -> Family:
    if isinstance(name, Family):
        return name
    try:
        return FAMILIES[name]
    except KeyError:
        raise ValueError(f"unknown device family {name!r}; known: {', '.join(FAMILIES)}") from None


# Smallest loop-carried list (bits: elements x word width) that is held in a RAM instead of registers
# (siliconize.memory). As registers it costs a flip-flop and about one LUT (load / hold select) per bit, plus
# a read multiplexer of about one LUT per three bits for every run-time index; as a RAM it costs the
# loader's multiplexer of about one LUT per three bits and no flip-flop per bit. Below ~512 bits the
# whole difference is under ~350 LUTs (6% of the smallest supported device, 5720 LUTs), not worth
# the serialised accesses and the load cycles. Estimate, the same for all families.
RAM_MIN_BITS = 512
# A list that the loop updates by a few indexed stores (``xs[i] = v``: the statistics a loop collects for a later
# loop, the results of a row loop) is worth a RAM from half that size: in registers every element needs its own write
# decode and the reads a multiplexer, and in a RAM the few accesses serialise at little cost. A list rewritten
# as a whole every iteration (a shifted or swapped list) keeps the bigger limit: its accesses would all serialise.
RAM_MIN_BITS_STORED = 256
STORED_LIST_WRITES = 2          # indexed stores per iteration up to which the smaller limit applies


# -- primitives ------------------------------------------------------------------------------

def _levels(n: int, k: int = 6) -> int:
    """LUT levels of a k-input tree over n inputs."""
    return max(1, math.ceil(math.log(max(n, 2), k)))


def mul_delay(wa: int, wb: int, fam: str | Family = "spartan6") -> float:
    """Run-time multiplier with signed operand widths wa, wb (unsigned operands count one extra bit)."""
    f = family(fam)
    d = f.dsp_width - 1  # data bits per DSP operand besides the sign
    rows, cols = max(1, ceil_div(wa - 1, d)), max(1, ceil_div(wb - 1, d))
    if rows == 1 and cols == 1:
        return f.dsp_mul
    # several DSPs whose partial products are summed through the cascade and fabric adders
    return f.dsp_mul + f.dsp_step * (rows + cols - 1)


def const_mul_delay(w: int, k: int, fam: str | Family = "spartan6") -> float:
    """x * k (k constant): a shift-and-add tree of the canonical-signed-digit terms, or one DSP;
    the vendor tool picks either, so the slower of the two is assumed."""
    f = family(fam)
    k = abs(int(k))
    if k == 0 or k & (k - 1) == 0:
        return 0.0  # a shift: wiring
    terms = _csd_terms(k)
    width = w + k.bit_length()
    if terms <= 2:  # one adder of two shifted copies: always LUTs
        return f.carry(width) + 0.5 * f.lut
    lut_tree = math.ceil(math.log2(terms)) * f.carry(width)
    return max(lut_tree, mul_delay(w + 1, k.bit_length() + 1, f))


def _csd_terms(k: int) -> int:
    """Number of nonzero digits of k in canonical signed-digit form."""
    return len(csd_digits(k))


# A DSP block costs about as much fabric as this many adders of a typical operand width, so a
# constant needing more adders than this goes to a DSP.
MAX_SHIFT_ADD_ADDERS = 3


def const_mul_in_fabric(w: int, k: int, fam: str | Family = "spartan6") -> bool:
    """Compiler rule for `x * k` (x a w-bit signed value, k a compile-time constant): shifts and
    adds (LUTs, canonical signed digits) when it needs at most MAX_SHIFT_ADD_ADDERS adders and the
    adder tree is no slower than one DSP multiplier; otherwise a DSP multiplier. +-2**n is always a
    shift. Constants in the fabric also take no DSP from a `@share` multiplier budget."""
    f = family(fam)
    terms = _csd_terms(abs(int(k)))
    if terms <= 1:
        return True
    tree = math.ceil(math.log2(terms)) * f.carry(w + abs(int(k)).bit_length())
    return terms - 1 <= MAX_SHIFT_ADD_ADDERS and tree <= mul_delay(w + 1, abs(int(k)).bit_length() + 1, f)


def wire_delay(cost, fam: str | Family = "spartan6") -> float:
    """Delay of one emitted signal described by the emitter's `cost` hint (see verilog._wire):
    None (wiring), ("lut", levels), ("carry", width), ("negmux", width): a conditional negate,
    ("or", width): a reduction, ("mul", wa, wb), ("cmul", w, k), ("cmulsub", wq, k, wr): a - q*k."""
    if cost is None:
        return 0.0
    f = family(fam)
    kind = cost[0]
    if kind == "lut":
        return f.lut * cost[1]
    if kind == "carry":
        return f.carry(cost[1])
    if kind == "negmux":
        return f.carry(cost[1]) + f.lut
    if kind == "or":
        return f.lut * _levels(cost[1])
    if kind == "divstep":
        return f.div_step(cost[1])
    if kind == "mul":
        return mul_delay(cost[1], cost[2], f)
    if kind == "cmul":
        return const_mul_delay(cost[1], cost[2], f)
    if kind == "cmulsub":
        return const_mul_delay(cost[1], cost[2], f) + f.carry(cost[3])
    raise ValueError(f"unknown cost kind {kind!r}")


def _is_product(n: Node) -> bool:
    """A product the vendor tool puts in a DSP (every `mul` left in the IR: the compiler already
    turned constant multiplications cheaper than a DSP into shifts and adds): an adder it feeds
    may become the DSP's post-adder, and a sum of products a DSP cascade (~dsp_add per add)."""
    return through_wiring(n).op == "mul"


def through_wiring(n: Node) -> Node:
    while n.op in ("cast", "shl", "shr"):
        n = n.args[0]
    return n


def is_carry_source(n: Node) -> bool:
    """Is `n` computed by a fabric carry chain whose LSBs settle first (adder, subtractor, negation)?
    An adder fed by one in the same stage overlaps with it."""
    return through_wiring(n).op in ("add", "sub", "neg")


def _pow2(v: int) -> bool:
    v = abs(v)
    return v != 0 and v & (v - 1) == 0


def div_steps(node: Node) -> tuple[int, int]:
    """(quotient bits, divisor magnitude bits) of a run-time `floordiv`/`mod` node's array divider."""
    a = node.args[0]
    blo, bhi = node.attrs["blo"], node.attrs["bhi"]
    wa = max(1, max(abs(a.lo), abs(a.hi)).bit_length())
    m = max(1, max(abs(blo), abs(bhi)).bit_length())
    return wa, m


# Loads one signal bit drives before its net is slower than the "one typical net" every delay includes.
FANOUT_FREE = 8


def fanout_delay(fanout: int, fam: str | Family = "spartan6") -> float:
    """Extra net delay (ns) of a signal bit driving `fanout` loads: `Family.fanout_ns` per doubling beyond
    FANOUT_FREE. ISE, bitonic16 on a Spartan-6: a 16-bit compare whose result selects 32-64 mux bits has a
    1.0-2.3 ns net next to the ~0.6 ns of a typical one, four times per path."""
    return family(fam).fanout_ns * math.log2(fanout / FANOUT_FREE) if fanout > FANOUT_FREE else 0.0


def fanouts(graph: Graph) -> dict[int, int]:
    """Loads driven by each live node's output bit: one per consumer, and a mux's select drives every bit of it."""
    fan: dict[int, int] = {}
    for n in graph.live_nodes():
        for i, a in enumerate(n.args):
            if not a.is_const:
                fan[a.id] = fan.get(a.id, 0) + (n.width if n.op == "mux" and i == 0 else 1)
    return fan


def op_delay(node: Node, fam: str | Family = "spartan6", chained: bool = True, fanout: int = 1) -> float:
    """Estimated combinational delay of one IR node (ns). Inputs and constants are free.

    `chained`: whether operands that are themselves carry chains (`is_carry_source`) are computed
    in the same pipeline stage (the default, for an unpipelined path); with False the operands
    come from registers and an adder pays its full carry chain. `fanout`: loads the result drives
    (`fanouts`), which slows its net (`fanout_delay`)."""
    d = _op_delay(node, fam, chained)
    return d + fanout_delay(fanout, fam) if d > 0 else d


def _op_delay(node: Node, fam: str | Family, chained: bool) -> float:
    f = family(fam)
    op, w = node.op, node.width
    if op in ("input", "const", "cast", "shl", "shr"):  # wiring only
        return 0.0
    if op in ("add", "sub"):
        a, b = node.args
        if _is_product(a) or _is_product(b):  # multiply-accumulate: DSP post-adder / cascade
            return max(f.carry(w), f.dsp_add)
        if chained and (is_carry_source(a) or is_carry_source(b)):
            return f.chained(w)
        # a shifted operand (shift-add products) is routed through the adder's input LUT (calibrated on
        # the constant-multiply probes of docs/TIMING.md)
        return f.carry(w) + (0.5 * f.lut if "shl" in (a.op, b.op) else 0.0)
    if op == "neg":
        return f.chained(w) if chained and is_carry_source(node.args[0]) else f.carry(w)
    if op in COMPARE_OPS:
        a, b = node.args
        if op in ("eq", "ne"):
            return f.lut * _levels(max(a.width, b.width) * 2 // 3 + 1)
        return f.carry(max(a.width, b.width))
    if op in ("and", "or", "xor", "inv", "mux"):
        return f.lut
    if op == "mul":
        a, b = node.args
        # A product in a DSP whose operand is an add/sub: the vendor tool may fold the add into the DSP's
        # pre-adder, whose path to the product is slower (Spartan-6: +2.2 ns, measured; the iris classifiers'
        # requantization `acc * M0` missed 50 MHz by this when it was not counted).
        preadd = f.dsp_preadd if any(through_wiring(x).op in ("add", "sub") for x in (a, b)) else 0.0
        if a.is_const or b.is_const:
            k, x = (a, b) if a.is_const else (b, a)
            in_dsp = not const_mul_in_fabric(x.width, k.attrs["value"], f)
            return const_mul_delay(x.width, k.attrs["value"], f) + (preadd if in_dsp else 0.0)
        wa = a.width + (0 if a.type.signed else 1)
        wb = b.width + (0 if b.type.signed else 1)
        return mul_delay(wa, wb, f) + preadd
    if op in ("floordiv", "mod"):
        a, b = node.args
        if b.is_const:  # multiply by the reciprocal, correct, remainder
            d = abs(b.attrs["value"])
            if _pow2(d):
                return f.lut * (2 if a.lo < 0 else 0) + (f.carry(w) if op == "mod" else 0.0)
            q = const_mul_delay(a.width, d, f) + 2 * f.lut  # reciprocal multiply, sign correction
            return q if op == "floordiv" else q + const_mul_delay(w, d, f) + f.carry(a.width)  # a - q*d
        wa, m = div_steps(node)  # restoring array divider: one subtract + select per quotient bit
        return (wa * f.div_step(m)
                + (f.carry(a.width) + f.lut if a.lo < 0 else 0.0)
                + (f.carry(w) + f.lut if a.lo < 0 or node.attrs["blo"] < 0 else 0.0))
    if op in ("shlv", "shrv"):  # barrel shifter: a 4:1 mux (one LUT6) per two shift-amount bits,
        # plus the high-fanout nets of the amount bits
        return f.lut * (max(1, ceil_div(max(1, node.attrs["bhi"].bit_length()), 2)) + 0.7)
    if op == "sel":  # ROM / mux tree over the index bits
        return f.lut * max(1, ceil_div(node.args[0].width - 2, 4) + 1) if node.args[0].width > 6 else f.lut * 1.5
    if op == "pow":
        k = node.attrs.get("k", 2)
        return mul_delay(node.args[0].width, node.args[0].width, f) * max(1, k.bit_length() - 1 + bin(k).count("1") - 1)
    return 2 * f.lut  # unknown op: conservative default


def arrival_times(graph: Graph, fam: str | Family = "spartan6") -> dict[int, float]:
    """Latest arrival time (ns) of every live node, from the inputs, with no registers."""
    t: dict[int, float] = {}
    fan = fanouts(graph)
    for n in graph.live_nodes():
        start = max((t[a.id] for a in n.args), default=0.0)
        t[n.id] = start + op_delay(n, fam, fanout=fan.get(n.id, 1))
    return t


def critical_path(graph: Graph, fam: str | Family = "spartan6") -> float:
    """Estimated longest input-to-output combinational delay (ns)."""
    t = arrival_times(graph, fam)
    return max((t[node.id] for _, node, _ in graph.outputs), default=0.0)


def min_period(graph: Graph, fam: str | Family = "spartan6") -> float:
    """Estimated minimum clock period (ns) of the unpipelined (latency-1) design."""
    return critical_path(graph, fam) + family(fam).reg_overhead
