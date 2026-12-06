# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""Scheduling of multi-cycle designs: timing-aware loop bodies, resource sharing, lanes.

The FSM backend (:mod:`siliconize.sequential`) evaluates every *block* of combinational logic in one
clock cycle: the idle block (code before the first loop, evaluated on the accepting cycle) and one
block per hardware loop (condition + body + the code that runs when the loop is left). This module
reschedules those blocks; it never changes what is computed, only *when*:

**Phases (multi-cycle blocks).**  A block is split into phases 0..X, one clock cycle each. Every
operation gets a phase by list scheduling over the dataflow graph, with delays from
:mod:`siliconize.timing` (never hard-coded here):

* timing: the operations chained inside one phase must fit the clock period minus the register
  overhead (``clock=`` in MHz); an operation that would not fit starts the next phase;
* resources: at most ``multipliers`` multiplications and ``dividers`` divisions per phase.

A value used in a later phase than the one that computes it is stored in a *phase register* at the
end of its phase (an input port used after the accepting cycle is latched the same way). The
registers a block reads (loop registers, earlier phase registers) do not change while it runs, so
every phase sees exactly the values the one-cycle block would have seen.  For a loop the iteration
part (condition and next-iteration values) is scheduled first: it ends at phase D, where the FSM
either starts the next iteration (phase 0) or continues with the exit-only phases D+1..X.  An
iteration takes D+1 cycles; with no clock and no sharing D = X = 0 and the design is exactly the
one-cycle FSM.

**Resource sharing.**  The multiplications (dividers) scheduled in one phase are bound to units
0..M-1. A unit is one multiplier (divider) whose operands are multiplexed by the FSM state, so a
design with K multiplications and a budget M < K uses M multipliers. To avoid structural
(false) combinational loops through the operand multiplexers, a shared operation never takes an
operand computed by a shared unit in the same phase. A purely combinational design with more
multiplications than the budget becomes a one-block FSM: ``in_ready`` is low while it is busy.

**Register sharing.**  Phase registers whose lifetimes within a block do not overlap share one
physical register (an accumulator chain ``s = s + x`` over many phases keeps one register), and
operations of different phases that compute the same function of the same physical signals (the
same registers, the same shared unit's output) are emitted once. The reference model stores values
by physical register, so a wrong allocation shows up as a mismatch against Python.

**Multi-cycle units.**  With a clock, a multiplication or run-time division whose delay alone
exceeds the per-cycle budget becomes a unit that takes L cycles: an iterative restoring divider
(k quotient bits per cycle, the floor correction last or in a cycle of its own) or a chunked
multiplier (MSB-first chunks of one operand, the chunk products accumulated one cycle behind).
The unit takes its operands in its first cycle (the model latches them too) and the scheduler
reserves it for all L cycles; k, L and the chunk size come from siliconize.timing. A phase whose
estimate still exceeds the period is reported in ``graph.warnings`` (``--strict``: an error).

**RAM accesses** (:mod:`siliconize.memory` decides which loop-carried lists become RAMs; the schedule treats their
reads and writes like operations with a port budget).  Each RAM has one read port and one write port, so at most
one ``memrd`` and one ``memwr`` per phase. A read takes its address in phase p and its data is in the RAM's
read register in phase p+1 (the node's phase is p+1: consumers go there, later consumers use a phase register, and
every read of a RAM is the same signal for register sharing). A RAM updated in place gets its writes after every read
of the iteration and in program order (extra dependencies the list scheduler honours); a double-buffered RAM
needs no order. Reads are ordered by their first consumer so that the operands of one operation arrive together,
and in a block that accesses a RAM a function of registers and constants only (a ROM indexed by the loop counter) is
computed again in each phase that uses it rather than held in a phase register for the whole long schedule.
The model reads at the address phase and applies writes at the end of theirs (read-first), like the Verilog.

**Pipelined loops (modulo scheduling).**  A loop whose iteration takes D+1 > 1 cycles is also scheduled with
iterations overlapping: iteration k+1 starts II < D+1 cycles after iteration k (_modulo_schedule has the legality
rule: the exit decided within the first II cycles, loop registers and RAMs read and written in an order the next
iteration cannot disturb, units and RAM ports reserved modulo II). The FSM gets II kernel states (phase t of an
iteration runs in state t % II, for the iteration in stage t // II), one valid bit per stage, and the exit phases
after the last iteration; a value needed longer than II cycles moves along a chain of phase registers. It is used
when it shortens the loop's worst case; nothing is set per design and there is no option.

**Lanes.**  ``lanes=N`` instantiates N copies of the FSM (``<name>_core``) behind a dispatcher
that hands inputs to the lanes round robin and a collector that takes results in the same round
robin order, so results always come out in input order. A lane whose result is not collected yet
takes no new input. Throughput grows up to N times; latency grows by one cycle.

The schedule has a cycle-accurate reference model (:meth:`ScheduledGraph.run` for one input,
:meth:`ScheduledGraph.stream` for the handshake with back-to-back inputs) that also checks every
register value against its proven range and never lets a phase read a value of another phase.

Options come from the ``@siliconize.schedule(...)`` / ``@siliconize.share(...)`` decorators (no-ops in
Python) and from the command line (``--clock``, ``--lanes``, ``--max-multipliers``,
``--max-dividers``; with ``--board`` the device is the board's), which override the decorator.
"""

from __future__ import annotations

import copy
import functools
import heapq
import math
from dataclasses import dataclass, replace

from . import floats as fl
from . import memory, srcmap, timing
from .ir import M2_OPS, Graph, Node, div_range, evaluate, merge_src, mod_range
from .sequential import SeqGraph, Transition, ready_function
from .types import ceil_div, signed_width, type_for_range
from .verilog import _SYMBOL, RESERVED_PORTS, Namer, VerilogEmitter, decl, is_mac_sum, literal

# Devices with a known budget for `fit=`: DSP blocks (the multiplier limit; for ECP5 the MULT18X18D count that
# nextpnr reports for the die, which is also the data sheet's "18x18 multipliers": 28 / 28 / 72 / 156), 6-input LUTs (the siliconize.fit
# check of the whole design; 4-input LUTs for iCE40 and ECP5) and block RAM (`ram_blocks` of `ram_block_bits`
# usable bits each, as 8-bit words: siliconize.ml.layout puts the weights of large models there).
DEVICES = {
    "xc6slx9": {"family": "spartan6", "dsp": 16, "luts": 5720,       # e.g. the Mojo V3 board
                "ram_blocks": 32, "ram_block_bits": 16384},          # RAMB16BWER: 2048 x 9
    "xc6slx16": {"family": "spartan6", "dsp": 32, "luts": 9112, "ram_blocks": 32, "ram_block_bits": 16384},
    "xc6slx25": {"family": "spartan6", "dsp": 38, "luts": 15032, "ram_blocks": 52, "ram_block_bits": 16384},
    "xc7a35t": {"family": "xilinx7", "dsp": 90, "luts": 20800,
                "ram_blocks": 50, "ram_block_bits": 32768},          # RAMB36E1: 4096 x 9
    "ice40up5k": {"family": "ice40", "dsp": 8, "luts": 5280,         # iCEBreaker (the 1 Mbit SPRAM is not inferred)
                  "ram_blocks": 30, "ram_block_bits": 4096},         # SB_RAM40_4K: 512 x 8
    "lfe5u-25f": {"family": "ecp5", "dsp": 28, "luts": 24288,        # ULX3S-25F, ECP5-EVN ...
                  "ram_blocks": 56, "ram_block_bits": 16384},        # DP16KD: 2048 x 9
    # ULX3S 12F / 45F / 85F and the MAX1000 (Intel MAX 10, M9K: 1024 x 8 usable): resources from the vendors' family
    # data sheets, so that the board catalog needs no RAM figure of its own (ml.layout.board_ram_bits)
    "lfe5u-12f": {"family": "ecp5", "dsp": 28, "luts": 12144, "ram_blocks": 32, "ram_block_bits": 16384},
    "lfe5u-45f": {"family": "ecp5", "dsp": 72, "luts": 43848, "ram_blocks": 108, "ram_block_bits": 16384},
    "lfe5u-85f": {"family": "ecp5", "dsp": 156, "luts": 83640, "ram_blocks": 208, "ram_block_bits": 16384},
    "10m08": {"family": "max10", "dsp": 24, "luts": 8064, "ram_blocks": 42, "ram_block_bits": 8192},
}

MAX_TRACE_TRIPS = 1 << 16   # loops with more iterations get no RAM address analysis (_address_traces)
NEVER = 1 << 30             # an iteration distance that does not occur
SELECT_CHAIN = 128      # the longest `?:` chain, or `||` chain of state tests, written as one expression (_select, _in_states)


def _in_states(states: list) -> str:
    """`(state == a) || (state == b) || ...`; more than SELECT_CHAIN of them in groups, because Yosys' Verilog front end
    recurses once per operator of a chain (see ScheduleEmitter._select)."""
    tests = [f"(state == {s})" for s in states]
    if len(tests) <= SELECT_CHAIN:
        return " || ".join(tests)
    return " || ".join("(" + " || ".join(tests[i:i + SELECT_CHAIN]) + ")" for i in range(0, len(tests), SELECT_CHAIN))

_SOURCES = ("input", "const", "reg")
_WIRING = ("input", "const", "reg", "assume", "cast")


# ---------------------------------------------------------------------------
# Options and decorators
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Options:
    clock: float | None = None        # target clock in MHz (None: no timing constraint)
    family: str | None = None         # device family for the delay model (default spartan6)
    multipliers: int | None = None    # at most this many multiplier units (None: no sharing)
    dividers: int | None = None       # at most this many divider units
    lanes: int = 1                    # FSM copies for throughput
    fit: str | None = None            # device: derive the multiplier budget from its DSP blocks
    modulo: bool = True               # software-pipeline loops; False only from board_design.fit_pipelining (not a user option)
    link: float | None = None         # bytes per second the board's link carries each way (None: no link known)
    crowding: float = 1.0             # >1: the device is crowded, nets are slower; the phase budget shrinks by this factor (board_design.fit_crowding)
    auto_lanes: bool = True           # no lanes given: choose the count from the design and the link (:func:`auto_lanes`)

    @property
    def active(self) -> bool:
        return (self.clock is not None or self.multipliers is not None or self.dividers is not None
                or self.lanes > 1 or self.fit is not None)

    def merged(self, **override) -> "Options":
        return replace(self, **{k: v for k, v in override.items() if v is not None})


def _check_count(name, v, minimum=1):
    if v is not None and (not isinstance(v, int) or isinstance(v, bool) or v < minimum):
        raise ValueError(f"{name} must be an integer >= {minimum}, got {v!r}")


def _make_options(clock=None, lanes=None, multipliers=None, dividers=None, family=None, fit=None) -> dict:
    _check_count("multipliers", multipliers)
    _check_count("dividers", dividers)
    _check_count("lanes", lanes)
    if clock is not None and not (isinstance(clock, (int, float)) and clock > 0):
        raise ValueError(f"clock must be a positive frequency in MHz, got {clock!r}")
    if family is not None:
        timing.family(family)
    if fit is not None and fit not in DEVICES:
        raise ValueError(f"unknown device {fit!r}; known: {', '.join(DEVICES)}")
    opts = dict(clock=clock, lanes=lanes, multipliers=multipliers, dividers=dividers, family=family, fit=fit)
    return {k: v for k, v in opts.items() if v is not None}


def schedule(fn=None, *, clock=None, lanes=None, multipliers=None, dividers=None, family=None, fit=None):
    """Decorator: hardware scheduling options for a top-level function. A no-op in Python (the
    function is returned unchanged, so it stays the golden model).

    ``clock``: target frequency in MHz; loop bodies longer than one period take several cycles.
    ``lanes``: copies of the FSM working on consecutive inputs (results stay in input order).
    ``multipliers`` / ``dividers``: time-multiplex at most this many units.  ``fit``: a device
    name (e.g. ``"xc6slx9"``) whose DSP blocks bound the multipliers.
    """
    opts = _make_options(clock, lanes, multipliers, dividers, family, fit)

    def mark(f):
        merged = dict(getattr(f, "__siliconize_options__", {}))
        merged.update(opts)
        f.__siliconize_options__ = merged
        return f

    return mark(fn) if fn is not None else mark


def share(fn=None, *, multipliers=None, dividers=None):
    """Decorator: share at most ``multipliers`` multipliers / ``dividers`` dividers (no-op in Python)."""
    if multipliers is None and dividers is None:
        raise ValueError("share() needs multipliers=N and/or dividers=N")
    return schedule(fn, multipliers=multipliers, dividers=dividers)


DECORATORS = ("schedule", "share", "hardware")


def options_for(fn, override: dict | None = None, defaults: dict | None = None) -> Options:
    """Scheduling options: `defaults` (from the target board: its clock and device) < the function's
    ``@schedule``/``@share`` decorator < `override` (the command line)."""
    own, override = getattr(fn, "__siliconize_options__", {}), override or {}
    opts = Options(**{**(defaults or {}), **own}).merged(**override)
    if "lanes" in own or override.get("lanes") is not None:      # an explicit count wins over the automatic choice
        opts = replace(opts, auto_lanes=False)
    return opts


# ---------------------------------------------------------------------------
# Scheduled graph
# ---------------------------------------------------------------------------
def resource_class(n: Node) -> str | None:
    if n.op == "fop":      # a float operation kept opaque (float_units): one class per operation and format
        return fl.unit_class(n.attrs)
    if n.op == "mul":
        return "mul"
    if n.op in ("floordiv", "mod") and not n.args[1].is_const:
        return "div"
    return None


def mem_class(n: Node) -> str | None:
    """Port class of a RAM access: one read port and one write port per RAM."""
    if n.op in ("memrd", "memwr"):
        return ("rd:" if n.op == "memrd" else "wr:") + n.attrs["mem"].name
    return None


def _slot_key(n: Node):
    if n.op in ("mul", "fop"):
        return (n.op, n.id)
    if n.op == "memrd":
        return ("rd", *(a.id for a in n.args))     # the same address in the same cycle is one read
    if n.op == "memwr":
        return ("wr", n.id)
    return ("div", n.args[0].id, n.args[1].id)  # // and % of the same operands share one divider


def _registered_mul(u) -> bool:
    """A multi-cycle multiplier whose first cycle only registers its operands (`mc_geometry` `reg`)."""
    return bool(u.mc) and u.kind == "mul" and bool(u.mc.get("reg"))


def occupancy(g, cls: str, cycles: int) -> int:
    """Cycles a unit of class `cls` is busy per operation of `cycles` cycles: a pipelined float unit takes a new
    operation every cycle."""
    return g.mc[cls].get("II", cycles) if cls in g.mc else cycles


def dsp_count(n: Node, fam: timing.Family) -> int:
    """DSP blocks of one multiplication (as the delay model splits wide products)."""
    a, b = n.args
    w = max(signed_width(a.lo, a.hi), signed_width(b.lo, b.hi))
    return max(1, ceil_div(w, fam.dsp_width)) ** 2


class Block:
    """One combinational block of the FSM, split into phases 0..X (one clock cycle each)."""

    def __init__(self, kind: str, stage: int | None):
        self.kind = kind              # "idle" or "loop"
        self.stage = stage            # loop index (None for the idle block)
        self.D = -1                   # last phase of a loop iteration (-1: idle block)
        self.X = 0                    # last phase
        self.phase_nodes: list[list[Node]] = [[]]
        self.writes: list[list[tuple[Node, Node]]] = [[]]   # phase registers written at the end of a phase
        self.delays: list[float] = [0.0]                     # estimated critical path per phase (ns)
        self.orig_delay = 0.0                                # ... of the unscheduled one-cycle block
        self.stay: Node | None = None
        self.next: list[Node] = []
        self.commit: list[tuple[int, Node]] = []   # (loop register, condition): also load `next` when leaving on it
        self.ret: Node | None = None
        self.outputs: list[Node] | None = None
        self.init: list[Node] | None = None
        self.states: list[str] = []
        self.long_ops: list[tuple[Node, float]] = []
        self.mc_latch: list[list[Node]] = [[]]   # multi-cycle operations whose operands are taken in a phase
        self.mem_ops: list[tuple[Node, int]] = []   # RAM reads / writes with the phase that takes their operands
        self.mem_writes: list[Node] = []             # RAM writes of one iteration
        # Pipelined loop (modulo schedule, see _modulo_schedule): a new iteration every II cycles. Phases are then
        # times 0..D of one iteration (D + 1 = its latency) and D+1..X after the last one; the FSM has II kernel
        # states (time t runs in state t % II for the iteration in stage t // II) and one state per exit phase.
        self.II: int | None = None
        self.loop_writes: list[tuple[int, int, Node, Node, Node | None]] = []   # (time, register, value, stay, commit)

    @property
    def n_stages(self) -> int:
        """Pipeline stages of a pipelined loop: iterations in flight at once."""
        return self.D // self.II + 1

    def state_at(self, t: int) -> str:
        """FSM state in which phase (time) t runs."""
        if self.II is None:
            return self.states[t]
        return self.states[t % self.II] if t <= self.D else self.states[self.II + t - self.D - 1]

    @property
    def cycles_per_iteration(self) -> int:
        return self.D + 1 if self.II is None else self.II

    @property
    def exit_cycles(self) -> int:
        return self.X - self.D


class Unit:
    def __init__(self, cls: str, index: int, mc: dict | None = None):
        self.cls, self.index = cls, index
        self.mc = mc                                  # multi-cycle geometry (None: one cycle)
        self.bindings: list[tuple[str, Node]] = []   # (FSM state where the operands are taken, operation)
        self.spans: list[tuple[list[str], Node]] = []  # (every FSM state the operation occupies, operation)

    @property
    def kind(self) -> str:
        return self.cls.split("_")[0]   # "mul", "div" or "fop"


class ScheduledGraph(SeqGraph):
    """A multi-cycle design with an explicit schedule (phases, shared units, lanes)."""

    scheduled = True

    def __init__(self, name):  # pragma: no cover - built by schedule_graph()
        super().__init__(name)

    # -- structure ---------------------------------------------------------
    def roots(self) -> list[Node]:
        out = []
        for b in self.blocks:
            if b.stay is not None:
                out.append(b.stay)
            out += b.next
            out += [c for _, c in b.commit]
            out.append(b.ret)
            out += b.outputs or []
            out += b.init or []
            out += b.mem_writes
            out += [x for w in b.loop_writes for x in w[2:] if x is not None]
            for ws in b.writes:
                out += [v for _, v in ws]
        return out

    def live_nodes(self) -> list[Node]:
        if self._live is None:
            live: set[int] = set()
            stack = list(self.roots())
            while stack:
                n = stack.pop()
                if n.id in live:
                    continue
                live.add(n.id)
                stack.extend(n.args)
            self._live = [n for n in self.nodes if n.id in live]
        return self._live

    @property
    def phase_regs(self) -> list[Node]:
        return [r for b in self.blocks for ws in b.writes for r, _ in ws]

    @property
    def core_max_latency(self) -> int:
        idle = self.blocks[0]
        total = idle.X + 1
        for s, b in zip(self.stages, self.blocks[1:]):   # max_trips + 1 evaluations, the last one exits
            total += s.max_trips * b.cycles_per_iteration + b.D + 1 + b.exit_cycles
        return total

    @property
    def max_latency(self) -> int:
        """Proven bound on the cycles from an accepted input to its result (lanes: +1 for the collector)."""
        return self.core_max_latency + (1 if self.lanes > 1 else 0)

    # -- reference model ------------------------------------------------------
    def _core_run(self, args, max_cycles=None):
        if len(args) != len(self.inputs):
            raise TypeError(f"{self.name} expects {len(self.inputs)} arguments")
        for node, v in zip(self.inputs, args):
            if not node.attrs["type"].fits(v):
                raise ValueError(f"{v} does not fit input {node.name}: {node.attrs['type']}")
        limit = max_cycles if max_cycles is not None else min(self.core_max_latency, 50_000_000)
        regs: dict[int, int] = {}
        latched: dict[int, list[int]] = {}   # operands a multi-cycle unit took in an earlier phase
        rams = {m.name: list(m.init) + [0] * (m.words - len(m.init)) if m.is_table else [0] * m.words for m in self.memories}
        cycles = 0

        def phase(block, p, wires, pend=None, own=latched):
            """Evaluate phase p into `wires`. Its RAM and register writes go to `pend` (applied by commit() at the
            end of the cycle, after every phase that runs in it: the iterations of a pipelined loop); without
            `pend` they are applied at once. `own`: the operands this iteration's multi-cycle operations took."""
            now = pend is None
            pend = ([], [], []) if now else pend       # RAM writes, phase registers, loop registers
            for n in block.phase_nodes[p]:
                if n.op == "input":
                    continue
                if n.op == "memwr":
                    a, d, en, *bank = [val(x, wires) for x in n.args]
                    if en:
                        if not n.attrs["mem"].lo <= d <= n.attrs["mem"].hi:
                            raise AssertionError(f"internal error: {n.attrs['mem'].name} word {d} outside its proven range")
                        pend[0].append((n.attrs["mem"].name, ram_address(n, [a, *bank]), d))
                    continue
                vals = own.pop(n.id) if n.id in own else [val(a, wires) for a in n.args]
                if n.op == "memrd":     # the data the RAM register took at the end of the address phase
                    wires[n.id] = vals[0]
                    continue
                wires[n.id] = vals[0] if n.op == "assume" else evaluate(n.op, vals, n.attrs)
            for n in block.mc_latch[p]:
                if n.op == "memrd":     # the address is taken now; reads see the RAM before this cycle's writes
                    own[n.id] = [rams[n.attrs["mem"].name][ram_address(n, [val(a, wires) for a in n.args])]]
                else:
                    own[n.id] = [val(a, wires) for a in n.args]
            pend[1].extend((r, val(v, wires)) for r, v in block.writes[p])
            if now:
                commit(pend)

        def commit(pend):
            for name, address, d in pend[0]:
                rams[name][address] = d
            for r, v in pend[1]:
                if r.attrs["strict"]:
                    _check(r, v)
                else:  # may hold a discarded value, truncated by the register exactly like the wire would be
                    v = r.type.wrap(v)
                regs[phys(r).id] = v
            for r, v in pend[2]:
                _check(r, v)
                regs[r.id] = v

        def pipelined(block, stage):
            """A pipelined loop: iteration k+1 starts II cycles after iteration k when k's exit condition says
            stay (it is known by then); the iterations in flight run their phases in the same cycle and every
            write happens at its end. Returns (operands taken, wires) of the last iteration at its last phase D."""
            nonlocal cycles
            flight = [[0, {}, None, None]]      # per iteration: start cycle, operands taken, stay, wires
            c = 0
            while True:
                pend = ([], [], [])
                for it in flight:
                    t = c - it[0]
                    it[3] = wires = {}
                    phase(block, t, wires, pend, it[1])
                    for w, i, nx, stay, cm in block.loop_writes:
                        if w == t and (val(stay, wires) or (cm is not None and val(cm, wires))):
                            pend[2].append((stage.regs[i], val(nx, wires)))
                    if t == block.II - 1:
                        it[2] = val(block.stay, wires)
                commit(pend)
                cycles += 1
                if c - flight[-1][0] == block.II - 1 and flight[-1][2]:
                    flight.append([c + 1, {}, None, None])
                if c - flight[0][0] == block.D:
                    done = flight.pop(0)
                    if not flight:
                        return done[1], done[3]
                if cycles > limit:
                    raise RuntimeError(f"{self.name}{args}: loop at line {stage.line} did not finish within {limit} cycles")
                c += 1

        def val(a, wires):
            if a.op == "const":
                return a.attrs["value"]
            if a.op == "reg":
                return regs[phys(a).id]   # KeyError: read before written (a scheduling bug)
            return wires[a.id]          # KeyError: value of another phase (a scheduling bug)

        def load(stage_regs, values, wires):
            new = [val(v, wires) for v in values]
            for r, v in zip(stage_regs, new):
                _check(r, v)
                regs[r.id] = v

        idle = self.blocks[0]
        wires = {}
        for p in range(idle.X + 1):
            wires = {n.id: v for n, v in zip(self.inputs, args)} if p == 0 else {}
            phase(idle, p, wires)
            cycles += 1
        block = idle
        k = -1
        while True:
            if val(block.ret, wires):
                results = [ty.wrap(val(n, wires)) for n, (_, _, ty) in zip(block.outputs, self.outputs)]
                return (results[0] if len(results) == 1 else tuple(results)), cycles
            k += 1
            stage, nxt = self.stages[k], self.blocks[k + 1]
            load(stage.regs, block.init, wires)
            block = nxt
            own = latched
            if block.II is not None:
                own, wires = pipelined(block, stage)
            while block.II is None:
                for p in range(block.D + 1):
                    wires = {}
                    phase(block, p, wires)
                    cycles += 1
                if not val(block.stay, wires):
                    load([stage.regs[i] for i, c in block.commit if val(c, wires)],
                         [block.next[i] for i, c in block.commit if val(c, wires)], wires)
                    break
                if cycles > limit:
                    raise RuntimeError(f"{self.name}{args}: loop at line {stage.line} did not finish within {limit} cycles")
                load(stage.regs, block.next, wires)
            for p in range(block.D + 1, block.X + 1):
                wires = {}
                phase(block, p, wires, None, own)
                cycles += 1

    def run(self, *args: int, max_cycles: int | None = None):
        """Cycle-accurate model: (results, cycles from the accepting edge to out_valid)."""
        result, cycles = self._core_run(args, max_cycles)
        return result, cycles + (1 if self.lanes > 1 else 0)

    def interpret(self, *args: int):
        return self._core_run(args)[0]

    def stream(self, inputs, out_ready=None) -> list[tuple[int, int, object]]:
        """Cycle-accurate model of the top-level handshake with an input offered on every cycle
        (``in_valid`` always high, like the testbench driver). ``out_ready`` is the consumer's
        ready line per cycle: None (always 1), a function of the cycle number, or a sequence
        (1 after its end). Returns ``(accept cycle, transfer cycle, result)`` for every input,
        in input order; the transfer cycle is the one at whose end ``out_valid && out_ready``
        takes the result (with ``out_ready`` always 1: the cycle in which out_valid rises)."""
        ready = ready_function(out_ready)
        inputs = [tuple(a) for a in inputs]
        n_l = self.lanes
        out: list = []
        if n_l == 1:
            c = 0
            for a in inputs:
                res, lat = self._core_run(a)
                t = c + lat       # out_valid rises; held until out_ready
                while not ready(t):
                    t += 1
                out.append((c, t, res))
                c = t             # idle with the result taken: the next input is accepted in that cycle
            return out
        jobs: list = [None] * n_l          # (input index, out_valid cycle of the core, result)
        pending: list = [None] * n_l       # (input index, result) captured by the collector
        accepted: dict[int, int] = {}
        in_sel = out_sel = 0
        shown = None                       # (input index, result) in the output register (out_valid)
        nxt = 0
        c = 0
        while len(out) < len(inputs):
            cov = [j is not None and j[1] == c for j in jobs]
            idle = [j is None or c >= j[1] for j in jobs]
            free = idle[in_sel] and pending[in_sel] is None and not cov[in_sel]
            adv = shown is None or ready(c)
            if shown is not None and ready(c):
                out.append((accepted[shown[0]], c, shown[1]))
            new_pending = list(pending)
            new_shown = None if adv else shown
            direct = None
            if adv and pending[out_sel] is not None:
                new_shown = pending[out_sel]
                new_pending[out_sel] = None
                out_sel = (out_sel + 1) % n_l
            elif adv and cov[out_sel]:
                i, _, res = jobs[out_sel]
                new_shown = (i, res)
                direct = out_sel
                out_sel = (out_sel + 1) % n_l
            for lane in range(n_l):
                if cov[lane] and direct is not lane:
                    i, _, res = jobs[lane]
                    new_pending[lane] = (i, res)
            if nxt < len(inputs) and free:
                res, lat = self._core_run(inputs[nxt])
                jobs[in_sel] = (nxt, c + lat, res)
                accepted[nxt] = c
                nxt += 1
                in_sel = (in_sel + 1) % n_l
            pending, shown = new_pending, new_shown
            c += 1
        return out

    # -- reports -------------------------------------------------------------
    def describe(self) -> list[str]:
        """Human-readable schedule summary (one line per block, plus units and notes)."""
        o = self.options
        lines = []
        what = []
        if o.clock:
            what.append(f"clock {o.clock:g} MHz ({1000 / o.clock:.2f} ns, {self.fam.name})")
        if self.limits:
            shared = {k: v for k, v in self.limits.items() if not k.endswith("_mc")}
            if shared:
                what.append("shared " + ", ".join(f"{v} {k}" for k, v in sorted(shared.items())))
            if any(k.endswith("_mc") for k in self.limits):
                what.append("multi-cycle units for operations longer than one cycle")
        if self.lanes > 1:
            what.append(f"{self.lanes} lanes")
        lines.append("schedule: " + (", ".join(what) or "one cycle per block"))
        for b in self.blocks:
            where = "accept/entry block" if b.kind == "idle" else f"loop {b.stage + 1} (line {self.stages[b.stage].line})"
            est = "/".join(f"{d:.1f}" for d in b.delays)
            if b.kind == "idle":
                lines.append(f"  {where}: {b.X + 1} cycle(s); est. path {b.orig_delay:.1f} ns -> {est} ns per phase")
            else:
                extra = f" + {b.exit_cycles} on exit" if b.exit_cycles else ""
                piped = "" if b.II is None else f" (pipelined: {b.D + 1} cycles each, {b.n_stages} in flight)"
                lines.append(f"  {where}: {b.cycles_per_iteration} cycle(s) per iteration{piped}{extra}; "
                             f"est. path {b.orig_delay:.1f} ns -> {est} ns per phase")
            for n, d in b.long_ops:
                lines.append(f"    note: {n.op} n{n.id} alone takes ~{d:.1f} ns, more than one clock period")
        for cls in ("mul", "div"):
            units = [u for u in self.units if u.kind == cls]
            if units:
                ops = sum(len(u.bindings) for u in units)
                kind = "multiplier" if cls == "mul" else "divider"
                lines.append(f"  {len(units)} shared {kind} unit(s) for {ops} operation(s) "
                             f"(was {self.unshared[cls]} {kind}s)")
                for u in units:
                    if u.mc:
                        lines.append(f"    {u.cls[:3]}{u.index}: multi-cycle, {u.mc['L']} cycles per operation "
                                     f"({u.mc['what']}; est. {'/'.join(f'{d:.1f}' for d in u.mc['delays'])} ns)")
        for cls in sorted({u.cls for u in self.units if u.kind == "fop"}):
            units = [u for u in self.units if u.cls == cls]
            geo = units[0].mc
            lines.append(f"  shared float unit {cls[4:]}: {len(units)} unit(s) for {sum(len(u.bindings) for u in units)} "
                         f"operation(s) (was {self.unshared[cls]} copies), {geo['L']} cycles, {geo['what']}; "
                         f"est. {'/'.join(f'{d:.1f}' for d in geo['delays'])} ns")
        for b in self.blocks:
            worst = max(b.delays, default=0.0)
            if self.options.clock and worst + self.fam.reg_overhead > 1000.0 / self.options.clock:
                lines.append(f"  WARNING: estimated {worst + self.fam.reg_overhead:.1f} ns per cycle exceeds the "
                             f"{1000.0 / self.options.clock:.2f} ns clock period")
                break
        for m in self.memories:
            ports = self.mem_ports[m]
            lines.append(f"  RAM {m.name}: {m.depth} x {m.type}" + (", double-buffered" if m.banks == 2 else ", updated in place" if not m.is_table else ", loaded at run time")
                         + f"; {len(ports['rd'])} read(s) and {len(ports['wr'])} write(s) per pass, one port each")
        if self.phase_regs:
            regs = list({phys(r).id: phys(r) for r in self.phase_regs}.values())
            shared = f" in {len(regs)} register(s)" if len(regs) < len(self.phase_regs) else ""
            lines.append(f"  {len(self.phase_regs)} phase register value(s){shared}, {sum(r.width for r in regs)} bits")
        lines += [f"  note: {n}" for n in self.notes]
        return lines

    def dump(self) -> str:
        lines = [f"scheduled fsm {self.name}: latency <= {self.max_latency} cycles"]
        lines += self.describe()
        lines += [f"  {n!r}" for n in self.live_nodes()]
        for b in self.blocks:
            lines.append(f"  block {b.kind}{'' if b.stage is None else b.stage + 1}: phases 0..{b.X}, "
                         f"iteration ends at phase {b.D}, states {', '.join(b.states)}")
            for p in range(b.X + 1):
                ws = ", ".join(f"{r.name} <= n{v.id}" for r, v in b.writes[p])
                lines.append(f"    phase {p}: {len(b.phase_nodes[p])} ops" + (f"; registers {ws}" if ws else ""))
        for u in self.units:
            lines.append(f"  unit {u.cls}{u.index}: " + ", ".join(f"{s}: n{n.id}" for s, n in u.bindings))
        return "\n".join(lines)


def _may_be_discarded(n: Node, memo: dict) -> bool:
    """True if n's proven range relies on a path condition (assume / guarded operand ranges)."""
    stack, order = [n], []
    while stack:
        x = stack.pop()
        if x.id in memo or x.op in _SOURCES:
            continue
        memo[x.id] = None
        order.append(x)
        stack.extend(x.args)
    for x in sorted(order, key=lambda x: x.id):
        memo[x.id] = (x.op == "assume" or x.op in M2_OPS or (x.op == "memrd" and x.attrs["var"])
                      or any(memo.get(a.id) for a in x.args))
    return bool(memo.get(n.id))


def _check(r: Node, v: int):
    if not r.lo <= v <= r.hi:
        raise AssertionError(f"internal error: register {r.name} = {v} outside its proven range [{r.lo}, {r.hi}]")


# ---------------------------------------------------------------------------
# Scheduling
# ---------------------------------------------------------------------------
def is_multicycle(graph) -> bool:
    return bool(getattr(graph, "stages", None)) or bool(getattr(graph, "scheduled", False))


def _family(opts: Options) -> timing.Family:
    return timing.family(opts.family or (DEVICES[opts.fit]["family"] if opts.fit else "spartan6"))


class DspShortage(ValueError):
    """The device has too few DSP blocks left for one multiplier of the design (after the float units')."""


def _has_tables(graph) -> bool:
    """Does the program read a run-time table (RUNTIME_TABLES)? (a system of concurrent processes has no nodes of its own)"""
    return any(n.op == "tblrd" for n in getattr(graph, "nodes", ()))


def apply(graph: Graph, opts: Options) -> Graph:
    """Schedule `graph` with `opts` (:func:`_schedule`); with a link and a clock known and no lanes given, a multi-cycle
    design gets the number of lanes :func:`auto_lanes` finds (the DSP blocks of the device are divided among them; the
    LUTs are checked by siliconize.steps, which lowers the count when the copies do not fit)."""
    if not (opts.auto_lanes and opts.link and opts.clock and opts.lanes == 1) or _has_tables(graph):
        return _schedule(graph, opts)       # (a design with run-time tables is one core: its tables have one write port)
    pristine = copy.deepcopy(graph)
    g = _schedule(graph, opts)
    n = auto_lanes(g, opts)
    while n > 1:
        try:
            g = _schedule(copy.deepcopy(pristine), replace(opts, lanes=n))
        except DspShortage:           # a multiplier of the design needs more DSP blocks than a lane's share
            n -= 1
            continue
        g.lanes_auto = True       # (board_design.compile_for_board checks that the copies fit the device)
        g.notes.append(f"lanes: {n} chosen automatically, the link feeds more calls than one lane finishes "
                       "(--no-auto-lanes or lanes=1 for one)")
        return g
    return g


AUTO_LANES_SAMPLE = 16     # random inputs whose cycle counts give the mean cycles per call (the model is slow)


def auto_lanes(g, opts: Options) -> int:
    """How many lanes of the scheduled design `g` the link can keep busy: the calls per second the link carries
    (frame bytes: the payload, the tag byte and the CRC) times the cycles one call takes, over the clock.  The cycles
    are the mean of the cycle model over a sample of random inputs (the proven bound is no estimate: gcd's is 65 538
    cycles, its mean 22), taken only when the bound alone does not already show that one lane keeps up.  One for a design
    that is not a multi-cycle FSM."""
    from .boards import protocol
    from .boards.bridge import port_fields
    from .testbench import generate_inputs

    if not hasattr(g, "core_max_latency"):
        return 1
    _, _, in_bits, out_bits = port_fields(g)
    frame = (max(in_bits, out_bits) + 7) // 8 + 1 + protocol.CRC_BYTES
    calls_per_cycle = opts.link / frame / (opts.clock * 1e6)         # what the link feeds, per clock cycle
    if g.core_max_latency <= 1 / calls_per_cycle:       # (not a product: a while loop's proven bound can be a 2000-digit integer)
        return 1
    inputs, exhaustive = generate_inputs(g, AUTO_LANES_SAMPLE, 1)
    # a small input space comes whole: thin it out evenly; else the random vectors (they follow the corner cases)
    sample = inputs[::max(1, len(inputs) // AUTO_LANES_SAMPLE)] if exhaustive else inputs[-AUTO_LANES_SAMPLE:]
    cycles = [g.run(*a)[1] for a in sample]
    return max(1, math.ceil(calls_per_cycle * sum(cycles) / len(cycles)))


def _schedule(graph: Graph, opts: Options) -> Graph:
    """Schedule `graph` with `opts`; returns it unchanged when there is nothing to do (float operations are lowered
    to integer logic first, except those that run on shared units, see float_units).  When the float units leave
    too few DSP blocks for the design's own multipliers, the float operations are lowered after all: their
    multiplications then share the integer multiplier units (float_units, `dsp=False`)."""
    units = float_units(graph, opts)
    try:
        return _apply(graph, opts, units)
    except DspShortage:
        fabric = float_units(graph, opts, dsp=False)
        if fabric == units:
            raise
        return _apply(graph, opts, fabric)


def _apply(graph: Graph, opts: Options, units: frozenset) -> Graph:
    graph = fl.lower_graph(graph, units)
    if getattr(graph, "is_stream", False):  # stream designs: --clock pipelines their yield datapath
        # (`fit`, e.g. the board's device by default, is a budget, not a request: streams do not share units, and
        # the vendor tool reports a design that needs more DSP blocks than the device has)
        if opts.lanes > 1 or opts.multipliers is not None or opts.dividers is not None:
            raise ValueError("lanes and resource sharing are not supported for stream designs (only clock=)")
        graph.clock = opts.clock
        graph.family = opts.family or "spartan6"
        return graph
    tables = _has_tables(graph)
    if tables and not opts.active:
        raise ValueError("a design with run-time tables (RUNTIME_TABLES) is scheduled: give a --clock or a --board")
    if not opts.active:
        return graph
    seq = bool(getattr(graph, "stages", None))
    fam = _family(opts)
    if tables:
        if not seq:
            raise ValueError("a run-time table (RUNTIME_TABLES) can only be read inside a hardware loop")
        if opts.lanes > 1:
            raise ValueError("a design with run-time tables has one table write port: lanes are not supported")
    if seq:
        graph = memory.apply(graph, fam)    # lists carried by a loop move into RAM where that is cheaper
    blocks = _block_roots(graph)
    counts = _resource_counts(graph, blocks)
    limits = {}
    if opts.multipliers is not None and counts["mul"] > opts.multipliers:
        limits["mul"] = opts.multipliers
    if opts.dividers is not None and counts["div"] > opts.dividers:
        limits["div"] = opts.dividers
    limits.update({c: 1 for c in counts if c not in ("mul", "div")})   # float units (float_units): one each
    notes = []
    dsp_free = None       # DSP blocks the device leaves per lane after the float units and the multipliers
    floats: dict[str, Node] = {}
    fdsp = 0
    if opts.fit is not None:
        dsp_free = DEVICES[opts.fit]["dsp"] // opts.lanes
        floats = _float_examples(graph, blocks)
        fdsp = sum(_float_dsps(n, fam) for n in floats.values())
        if fdsp:
            notes.append(f"{opts.fit}: {fdsp} DSP blocks in the float units (one unit per class)")
        dsp_free -= fdsp
    if opts.fit is not None and "mul" not in limits:
        budget = dsp_free
        muls = _resource_nodes(graph, blocks)["mul"]
        need = sum(dsp_count(n, fam) for n in muls)
        left = f" ({fdsp} used by float units)" if fdsp else ""
        if need > budget:
            costs = sorted((dsp_count(n, fam) for n in muls), reverse=True)
            if budget < costs[0]:
                raise DspShortage(f"{graph.name}: one multiplier needs {costs[0]} DSP blocks, more than the "
                                  f"{budget} available per lane on {opts.fit}{left}")
            # Units are as wide as the widest operation bound to them, so n units cost at most the n most
            # expensive operations: take the most units whose worst case fits (one wide operation among
            # many narrow ones must not shrink every unit to the wide one's size).
            limits["mul"] = max(n for n in range(1, len(costs) + 1) if sum(costs[:n]) <= budget)
            dsp_free = budget - sum(costs[:limits["mul"]])
            notes.append(f"{opts.fit}: {need} DSP blocks needed, {DEVICES[opts.fit]['dsp']} available"
                         f"{f' ({budget} per lane)' if opts.lanes > 1 else ''}{left}: sharing {limits['mul']} multipliers")
        else:
            dsp_free = budget - need
            notes.append(f"{opts.fit}: {need} of {DEVICES[opts.fit]['dsp']} DSP blocks needed, no sharing required")
    elif dsp_free is not None:      # multipliers= given: the units are as wide as the widest operations
        dsp_free -= sum(sorted((dsp_count(n, fam) for n in _resource_nodes(graph, blocks)["mul"]),
                               reverse=True)[:limits["mul"]])
    if not seq and not limits:
        # A combinational design is already fully pipelined (one input per cycle); timing-driven
        # pipelining of datapaths is the job of the pipelining pass, not of this scheduler.
        return graph
    budget = math.inf if not opts.clock else phase_budget(opts.clock, fam, opts.crowding)
    # The select decode depends on the width of the state register, which the schedule itself decides: schedule
    # on a copy, read the number of states, and schedule again for that width (a few rounds at most).
    bits = _state_bits(graph, opts, fam, limits, budget, counts)
    if floats and budget < math.inf and opts.fit is not None:
        _add_float_units(graph, opts, fam, limits, budget, counts, floats, notes, dsp_free, bits)
        bits = _state_bits(graph, opts, fam, limits, budget, counts)
    return _build(graph, opts, fam, limits, budget, blocks, counts, notes, bits)


def _state_bits(graph, opts, fam, limits, budget, counts) -> int:
    """Width of the FSM state register of the schedule: it decides the select decode the schedule is priced for, so
    schedule on a copy, read the number of states, and schedule again for that width (a few rounds at most)."""
    bits = 1
    if limits and budget < math.inf:
        for _ in range(3):
            trial = copy.deepcopy(graph)
            states = sum(len(b.states) for b in _build(trial, opts, fam, limits, budget, _block_roots(trial), counts,
                                                         [], bits).blocks)
            need = max(1, (states - 1).bit_length())
            if need <= bits:
                break
            bits = need
    return bits


def _float_examples(graph, blocks) -> dict[str, Node]:
    """One ``fop`` node of every float unit class of the (lowered) graph."""
    return {c: ns[0] for c, ns in _resource_nodes(graph, blocks).items() if c not in ("mul", "div")}


LUTS_PER_BIT = 0.3


@functools.lru_cache(maxsize=None)
def _unit_cost(ftype, kind, int_type, dst, family) -> tuple[int, int]:
    """(DSP blocks, estimated LUTs) of one unit of a float class: the multipliers of its soft-float function (as the
    delay model splits them), and LUTS_PER_BIT LUTs per result bit of its other operations (the vendor tool packs
    several into one LUT; the factor is from the Yosys counts of docs/FLOAT.md: Float16 add 0.31, Float32 add 0.34,
    Float16 / Float32 multiplier 0.20 / 0.26 of the result bits; a rough estimate, siliconize.fit has the real one)."""
    fam = timing.family(family)
    dsps = luts = 0
    for m in fl.unit_graph(ftype, kind, int_type, dst).live_nodes():
        if m.op == "mul":
            dsps += dsp_count(m, fam)
        elif m.op not in ("input", "const", "cast", "slice", "concat"):
            luts += m.width
    return dsps, round(luts * LUTS_PER_BIT)


def _unit_cost_of(n: Node, fam) -> tuple[int, int]:
    a = n.attrs
    return _unit_cost(a["ftype"], fl.unit_kind(a), a.get("int_type"), a.get("dst"), fam.name)


def _float_dsps(n: Node, fam) -> int:
    return _unit_cost_of(n, fam)[0]


# The share of a device's LUTs the float units may take: the rest is for the FSM, its operand multiplexers and
# registers, the integer logic of the program and the board wrapper.
FLOAT_LUT_SHARE = 0.5


def _cycles(g) -> int:
    """Cycles of one iteration of every loop (the entry block runs once)."""
    return sum(b.cycles_per_iteration for b in g.blocks if b.kind == "loop")


def _add_float_units(graph, opts, fam, limits, budget, counts, floats, notes, dsp_free, bits) -> None:
    """Give a float class a further unit while that shortens the schedule and fits the device (limits is updated).

    A pipelined unit takes an operation every cycle, so a second unit only helps where operations of the class are
    ready in the same cycle (independent work in one loop body), and it costs the unit's LUTs and DSP blocks again.
    Greedy: try one more unit for every class with more operations than units and keep the one that improves cycles x
    estimated unit LUTs the most (a unit must pay for its area: 2 units that halve the cycles do, 2 units that save
    one cycle in nine do not; a tie counts, the rest of the design is the same), repeating while one improves it, the
    units' estimated LUTs stay within FLOAT_LUT_SHARE of the device's (per lane) and their DSP blocks within what the
    multipliers leave."""
    cost = {c: _unit_cost_of(n, fam) for c, n in floats.items()}
    luts_free = DEVICES[opts.fit]["luts"] // opts.lanes * FLOAT_LUT_SHARE - sum(cost[c][1] for c in floats)

    def cycles(lim):
        trial = copy.deepcopy(graph)
        return _cycles(_build(trial, opts, fam, lim, budget, _block_roots(trial), counts, [], bits))

    first = best = cycles(limits)
    area = sum(cost[c][1] * limits[c] for c in floats)
    while True:
        tries = []
        for c in floats:
            if limits[c] < counts[c] and cost[c][0] <= dsp_free and cost[c][1] <= luts_free:
                t = cycles({**limits, c: limits[c] + 1})
                if t * (area + cost[c][1]) <= best * area and t < best:
                    tries.append((t * (area + cost[c][1]), t, c))
        if not tries:
            break
        _, t, c = min(tries)
        limits[c] += 1
        best, dsp_free, luts_free, area = t, dsp_free - cost[c][0], luts_free - cost[c][1], area + cost[c][1]
    extra = {c[4:]: limits[c] for c in floats if limits[c] > 1}
    if extra:
        notes.append(f"{opts.fit}: more float units, {', '.join(f'{k} x {c}' for c, k in sorted(extra.items()))} "
                     f"(a loop iteration takes {best} cycles instead of {first}; "
                     f"{round(luts_free)} estimated LUTs and {dsp_free} DSP blocks left for them)")


# -- shared float units -------------------------------------------------------------------------------
def _unit_input_delay(n: Node, sources: float, state_bits: int, fam) -> float:
    """When (ns after the clock edge) the operands of a shared unit are ready at its first stage: the operand
    multiplexer behind the state's select lines, as _delay prices a shared operation."""
    return round(_select_levels(sources, state_bits) * fam.lut
                 + timing.fanout_delay(sum(a.width for a in n.args if not a.is_const), fam), 2)


@functools.lru_cache(maxsize=None)
def _float_pipeline(ftype, kind, int_type, dst, clock, family, input_delay):
    from .pipeline import pipeline

    return pipeline(fl.unit_graph(ftype, kind, int_type, dst), clock, family, input_delay=input_delay)


def float_plan(n: Node, opts: Options, fam, sources: float, state_bits: int):
    """The pipelined integer logic of the float operation `n` for the clock: one stage per phase, the operand
    multiplexer (`sources` operations on the unit) counted into the first one (siliconize.pipeline.Plan)."""
    a = n.attrs
    return _float_pipeline(a["ftype"], fl.unit_kind(a), a.get("int_type"), a.get("dst"), opts.clock, fam.name,
                           _unit_input_delay(n, sources, state_bits, fam))


def float_units(graph, opts: Options, dsp: bool = True) -> frozenset:
    """The unit classes (floats.unit_class: operation and format) of the float operations that run on a shared unit.

    In a design with hardware loops and a clock, the operations of one class are the same logic many times over (a
    float adder is hundreds of LUTs); they are bound to one unit, as multipliers are: the operands are multiplexed by
    the FSM state, and the unit is the soft-float function pipelined for the clock (siliconize.pipeline), so it takes
    a new operation every cycle and one unit serves them all.  A class is shared when it has two or more operations and
    does not fit one clock cycle (the unit has two or more stages); an operation that fits one phase (a compare in a
    small format) stays inline logic, as does everything without loops or without a clock.  A division stays lowered
    too: its array divider would be the whole unit (2,400 LUTs for a Float32), while lowered, its divisions run on the
    shared iterative divider (one unit, a few LUTs, see mc_geometry) and only the small rest is repeated.

    The multipliers inside a unit are DSP blocks of the device (`fit`, per lane): the classes with the most are left
    out (lowered) while the units need more blocks than the device has; `dsp=False` leaves out every class with
    multipliers (apply falls back to that when the design's own multipliers find no block left)."""
    if not (opts.clock and getattr(graph, "stages", None)) or getattr(graph, "is_stream", False):
        return frozenset()
    fam = _family(opts)
    groups: dict[str, list[Node]] = {}
    for n in graph.live_nodes():
        if n.op == "fop":
            groups.setdefault(fl.unit_class(n.attrs), []).append(n)
    shared = {c: ns[0] for c, ns in groups.items()
              if len(ns) > 1 and not _divides(ns[0]) and float_plan(ns[0], opts, fam, len(ns), 1).latency > 1}
    if not dsp:
        shared = {c: n for c, n in shared.items() if not _float_dsps(n, fam)}
    elif opts.fit is not None:
        # a unit's multipliers are DSP blocks of the device: while the units need more than it has, drop the class with
        # the most of them (its operations are lowered, and their multiplications share the integer multipliers)
        free = DEVICES[opts.fit]["dsp"] // opts.lanes
        for c in sorted(shared, key=lambda c: -_float_dsps(shared[c], fam)):
            if sum(_float_dsps(n, fam) for n in shared.values()) <= free:
                break
            del shared[c]
    return frozenset(shared)


def _divides(n: Node) -> bool:
    """Does the soft-float function of the ``fop`` `n` contain a run-time integer division?"""
    a = n.attrs
    return any(resource_class(x) == "div" for x in fl.unit_graph(a["ftype"], fl.unit_kind(a), a.get("int_type"),
                                                                  a.get("dst")).live_nodes())


def _float_geometry(plan) -> dict:
    """The multi-cycle geometry (see mc_geometry) of a unit running `plan`; it is pipelined, so `II` = 1: the next
    operation may start in the cycle after the previous one."""
    d = plan.stage_delays
    return dict(L=plan.latency, II=1, delays=(d[0], max(d[1:-1], default=0.0), d[-1]), plan=plan,
                what=f"{plan.latency} pipeline stage(s), one operation per cycle")


def phase_budget(clock_mhz: float, fam, crowding: float = 1.0) -> float:
    """ns of logic per cycle: the period minus the same safety margin the datapath pipeliner keeps
    (`Family.safety`) and the register overhead; `crowding` (Options.crowding) divides the period first: in a crowded
    device the nets are longer than the model's typical ones."""
    return 1000.0 / clock_mhz * (1.0 - fam.safety()) / crowding - fam.reg_overhead


def _block_roots(graph):
    """[(kind, stage, iteration roots, exit transition)] for every block of the (unscheduled) FSM."""
    if getattr(graph, "stages", None):
        out = [("idle", None, [], graph.transitions[0])]
        for k, s in enumerate(graph.stages):
            out.append(("loop", k, [s.stay] + list(s.next) + list(s.writes), graph.transitions[k + 1]))
        return out
    t = Transition(graph.const(1), [n for _, n, _ in graph.outputs], None)
    return [("idle", None, [], t)]


def _exit_roots(t: Transition) -> list[Node]:
    return [t.ret] + list(t.outputs or []) + list(t.init or [])


def _cone(roots, stop=()) -> list[Node]:
    seen: dict[int, Node] = {}
    stack = list(roots)
    while stack:
        n = stack.pop()
        if n.id in seen or n.op in _SOURCES or n.id in stop:
            continue
        seen[n.id] = n
        stack.extend(n.args)
    return sorted(seen.values(), key=lambda n: n.id)


def _resource_nodes(graph, blocks) -> dict[str, list[Node]]:
    found: dict[str, dict[int, Node]] = {"mul": {}, "div": {}}
    for _, _, it, t in blocks:
        for n in _cone(it + _exit_roots(t)):
            c = resource_class(n)
            if c:
                found.setdefault(c, {})[n.id] = n
    return {c: list(v.values()) for c, v in found.items()}


def _resource_counts(graph, blocks) -> dict[str, int]:
    nodes = _resource_nodes(graph, blocks)
    counts = {c: len(ns) for c, ns in nodes.items()}      # (float classes: one operation each)
    counts["div"] = len({_slot_key(n) for n in nodes["div"]})   # // and % of the same operands share a divider
    return counts


def _levels(n: float, k: int) -> int:
    """LUT levels of a k-input tree over n inputs (0 for one input)."""
    return math.ceil(math.log(max(n, 1), k) - 1e-9)


def _select_levels(sources: float, state_bits: int) -> int:
    """LUT levels from the FSM state register to the data of a shared unit's operand, `sources` places per unit:
    the multiplexer itself (a LUT6 selects among 4: one level per factor of 4), the select of a source (a compare
    of the `state_bits`-bit state register, LUT6: one level per factor of 6 bits) and the OR of the phases that
    route the source (one level per factor of 6). ISE, ocr8_cnn: a 8-bit state and ~3 sources per unit, the path
    from the state register to the DSP48 has 7 levels with the weight ROM; the model gives 1 + 2 + 1."""
    return max(1, _levels(sources, 4)) + _levels(state_bits, 6) + _levels(sources, 6)


@functools.lru_cache(maxsize=None)
def _float_path(ftype, kind, int_type, dst, family) -> float:
    return timing.critical_path(fl.unit_graph(ftype, kind, int_type, dst), family)


def _delay(n: Node, fam, shared) -> float:
    """Delay of one node. `shared`: False, or True / the LUT levels of the operand multiplexer of the shared unit
    it runs on. The state's select lines drive every bit of both operand multiplexers, so a shared operation also
    pays the fanout delay of that net (`timing.fanout_delay`, calibrated on bitonic16)."""
    if n.op in _WIRING:
        return 0.0
    if n.op == "fop":     # the unpipelined soft-float logic (the unit's stages cut it to the clock)
        return _float_path(n.attrs["ftype"], fl.unit_kind(n.attrs), n.attrs.get("int_type"), n.attrs.get("dst"), fam.name)
    d = timing.op_delay(n, fam)
    if shared:
        d += int(shared) * fam.lut + timing.fanout_delay(sum(a.width for a in n.args if not a.is_const), fam)
    return d


def _path(nodes, fam, input_delay=0.0) -> float:
    t: dict[int, float] = {}
    best = 0.0
    for n in nodes:
        start = max((t.get(a.id, input_delay if a.op == "input" else 0.0) for a in n.args), default=0.0)
        t[n.id] = start + _delay(n, fam, False)
        best = max(best, t[n.id])
    return best


# -- multi-cycle units -------------------------------------------------------------------------------
def mc_geometry(kind: str, nodes: list[Node], fam, budget: float, levels: int = 1) -> dict:
    """Shape of a multi-cycle unit serving `nodes` (all of one kind): cycles per operation L, work per
    cycle, and the estimated delay of its first / middle / last cycle (ns), from siliconize.timing. `levels`: the LUT
    levels of the operand multiplexer in front of the unit (`_select_levels`; 1 for an unshared unit): the first cycle
    starts at the FSM state, so it pays them, the later cycles start at registers.

    div: iterative restoring divider on the magnitudes, k quotient bits per cycle (the same
         subtract + select steps as the one-cycle array divider), floor correction in the last cycle.
    mul: the operand `arg` is cut into L chunks of c bits, most significant first;
         acc = (acc << c) + chunk * other, one chunk-sized multiply + add per cycle."""
    f = fam
    if kind == "div":
        alo, ahi = min(n.args[0].lo for n in nodes), max(n.args[0].hi for n in nodes)
        dlo, dhi = min(n.attrs["blo"] for n in nodes), max(n.attrs["bhi"] for n in nodes)
        blo, bhi = min(n.args[1].lo for n in nodes), max(n.args[1].hi for n in nodes)
        wa = max(1, max(abs(alo), abs(ahi)).bit_length())
        m = max(1, max(abs(dlo), abs(dhi)).bit_length())
        first = levels * f.lut + (f.carry(wa) + f.lut if alo < 0 else 0.0) + (f.carry(m) + f.lut if dlo < 0 and dhi > 0 else 0.0)
        signed = alo < 0 or dlo < 0
        last = (f.lut * 2 + f.carry(wa) + f.carry(m) + f.lut) if signed else 0.0

        options = []   # (total cycles, max delay, steps, k, fix, reg, delays)
        for k in range(1, wa + 1):
            steps = ceil_div(wa, k)
            step = f.lut + k * f.div_step(m)
            for fix in ((False, True) if last else (False,)):
                # fix: the floor correction gets a cycle of its own, from the registered quotient/remainder
                # reg: the operands are registered in the first cycle, the steps start from registers
                for reg in (False, True):
                    f0 = first if reg else first + step
                    d = (f0, step, f.lut + last) if fix else (f0, step, step + last)
                    if steps == 1 and not fix:
                        d = (first, step + last, step + last) if reg else (first + step + last,) * 3
                    total = steps + fix + reg
                    if total >= 2:
                        options.append((total, max(d), steps, k, fix, reg, d))
        # (an operand register cycle only where no shape fits without it)
        fits = [o for o in options if o[1] <= budget and not o[5]] or [o for o in options if o[1] <= budget]
        total, _, steps, k, fix, reg, d = min(fits) if fits else min(options, key=lambda o: (o[1], o[0]))
        return dict(L=total, steps=steps, k=k, W=steps * k, fix=fix, reg=reg, wa=wa, m=m, alo=alo, ahi=ahi, blo=blo,
                    bhi=bhi, dlo=dlo, dhi=dhi, delays=d,
                    what=f"{k} quotient bit(s) per cycle" + (", floor correction in a cycle of its own" if fix else "")
                    + (", operands registered first" if reg else ""))
    # mul: chunk the wider operand
    w0 = max(signed_width(n.args[0].lo, n.args[0].hi) for n in nodes)
    w1 = max(signed_width(n.args[1].lo, n.args[1].hi) for n in nodes)
    arg = 0 if w0 >= w1 else 1
    other = 1 - arg
    alo, ahi = min(n.args[arg].lo for n in nodes), max(n.args[arg].hi for n in nodes)
    olo, ohi = min(n.args[other].lo for n in nodes), max(n.args[other].hi for n in nodes)
    wa, wo = signed_width(alo, ahi), signed_width(olo, ohi)
    corners = [x * y for x in (alo, ahi) for y in (olo, ohi)]
    wp = signed_width(min(corners), max(corners))

    def cyc(c, reg):
        mul = f.lut + timing.mul_delay(c + 1, wo, f)    # chunk select + chunk multiply
        acc = f.lut + f.carry(wp)                       # accumulate the previous chunk's product
        # the first cycle starts at the FSM state: the operand multiplexer, then the multiply; with `reg` it only
        # registers the operands (the multiplier then starts from registers, one cycle later)
        return (levels * f.lut + (0.0 if reg else mul), max(mul, acc), acc)

    def pick(reg):     # the fewest chunks whose cycles fit the budget, else the shortest worst cycle: (shape, fits)
        best = None
        for n in range(2, max(2, wa) + 1):
            c = ceil_div(wa, n)
            n = ceil_div(wa, c)
            if n < 2:
                continue
            d = cyc(c, reg)
            if best is None or max(d) < max(best[2]):
                best = (n, c, d, reg)
            if max(d) <= budget:
                return (n, c, d, reg), True
        return best, False

    best, fits = pick(False)
    if not fits:      # the first cycle (operand multiplexer + multiplier) is too long: register the operands first
        other, fits = pick(True)
        if fits or best is None or other and max(other[2]) < max(best[2]):
            best = other
    n, c, d, reg = best if best else (2, ceil_div(wa, 2), cyc(ceil_div(wa, 2), False), False)
    # with `reg` the last cycle only adds the registered last chunk product: the next operation may register its operands
    # in it (the unit takes a new operation every L - 1 cycles, `occupancy`)
    return dict(L=n + 1 + reg, **({"II": n + reg} if reg else {}), chunks=n, c=c, W=n * c, arg=arg, reg=reg, wa=wa, wo=wo, wp=wp, alo=alo, ahi=ahi, olo=olo,
                ohi=ohi, delays=d, what=f"{n} chunks of {c} bits, multiply and accumulate overlapped" + (", operands registered first" if reg else ""))


def _build(graph, opts, fam, limits, budget, block_roots, counts, notes, state_bits=1) -> ScheduledGraph:
    g = ScheduledGraph.__new__(ScheduledGraph)
    # The width of the FSM state register the select decode is priced for: a design without a shared multiplier or
    # divider prices them (not shared) for a one-bit state, as before float units; a float unit takes the real width.
    g.state_bits = state_bits if {"mul", "div"} & set(limits) else 1
    g.float_state_bits = state_bits
    g.modulo = opts.modulo
    g.__dict__.update(graph.__dict__)
    g.warnings = list(getattr(graph, "warnings", []))
    if not getattr(graph, "stages", None):
        g.stages, g.transitions = [], [block_roots[0][3]]
    g._live = None
    g._cone_cache = None
    g.options, g.fam, g.limits, g.lanes = opts, fam, dict(limits), opts.lanes
    g.unshared = counts
    g.notes = notes
    g.blocks = []
    g.units = []
    g.memories = list(getattr(graph, "memories", []))
    # Operations that alone do not fit one cycle become multi-cycle units ("<kind>_mc"); they keep
    # the kind's unit budget (or one unit each if the kind is not shared; units are still reused
    # wherever their busy cycles do not overlap).
    g.mc = {}
    mc_nodes: dict[int, str] = {}
    if budget < math.inf:
        found = _resource_nodes(graph, block_roots)
        for kind in ("mul", "div"):
            nodes = found[kind]
            levels = _select_levels(g.unshared.get(kind, 1) / limits.get(kind, 1), g.state_bits)
            longs = [n for n in nodes if _delay(n, fam, levels) > budget]
            if not longs:
                continue
            geo = mc_geometry(kind, longs, fam, budget, levels if kind in limits else 1)
            # only where a multi-cycle unit is actually faster per cycle than the operation itself
            longs = [n for n in longs if max(geo["delays"]) < _delay(n, fam, kind in limits and levels)]
            if not longs:
                continue
            cls = kind + "_mc"
            g.mc[cls] = geo = mc_geometry(kind, longs, fam, budget, levels if kind in limits else 1)
            g.limits[cls] = limits.get(kind, len({_slot_key(n) for n in longs}))
            for n in longs:
                mc_nodes[n.id] = cls
        for cls, nodes in found.items():      # float units: the pipelined soft-float function
            if cls not in ("mul", "div"):
                g.mc[cls] = _float_geometry(float_plan(nodes[0], opts, fam, g.unshared[cls] / limits[cls],
                                                       g.float_state_bits))
                for n in nodes:
                    mc_nodes[n.id] = cls
    unit_map: dict[tuple[str, int], Unit] = {}
    for kind, stage, it_roots, t in block_roots:
        b = Block(kind, stage)
        _schedule_block(g, b, it_roots, t, fam, g.limits, budget, mc_nodes)
        g.blocks.append(b)
    # FSM state names, one per (block, phase)
    for b in g.blocks:
        base = "S_IDLE" if b.kind == "idle" else f"S_LOOP{b.stage + 1}"
        n = b.X + 1 if b.II is None else b.II + b.X - b.D     # a pipelined loop: II kernel states + the exit
        b.states = [base] if n == 1 else [base if (p == 0 and b.kind == "idle") else f"{base}_{p}" for p in range(n)]
    for b in g.blocks:
        if b.II is None:     # (the lifetimes of a pipelined loop's values overlap across iterations)
            _share_registers(g, b)
    g.mem_ports = {m: {"rd": [], "wr": []} for m in g.memories}     # (FSM state, access) per RAM port
    for b in g.blocks:
        for node, p0 in b.mem_ops:
            g.mem_ports[node.attrs["mem"]]["rd" if node.op == "memrd" else "wr"].append((b.state_at(p0), node))
    for b in g.blocks:
        for cls, slot, node, p0, p1 in b.bound:
            u = unit_map.get((cls, slot))
            if u is None:
                u = unit_map[(cls, slot)] = Unit(cls, slot, g.mc.get(cls))
                g.units.append(u)
            u.bindings.append((b.state_at(p0), node))
            u.spans.append(([b.state_at(q) for q in range(p0, p0 + occupancy(g, cls, p1 - p0 + 1))], node))
    g.units.sort(key=lambda u: (u.cls, u.index))
    # a unit serves at most one operation (one operand pair) per state
    for u in g.units:
        seen: dict[str, tuple] = {}
        for states, n in u.spans:
            key = tuple(a.id for a in n.args)
            for st in states:
                if seen.setdefault(st, key) != key:
                    raise AssertionError(f"internal error: unit {u.cls}{u.index} used twice in state {st}")
    # no silent timing failures
    if opts.clock:
        period = 1000.0 / opts.clock
        for b in g.blocks:
            for p, d in enumerate(b.delays):
                if d + fam.reg_overhead > period:
                    where = "accept/entry block" if b.kind == "idle" else f"loop {b.stage + 1}"
                    g.warnings.append(
                        f"timing: {where}, phase {p}: estimated {d + fam.reg_overhead:.1f} ns exceeds the "
                        f"{period:.2f} ns period of {opts.clock:g} MHz ({fam.name} model); the design will "
                        "probably not meet --clock")
                    break
    return g


MERGE_OPS = ("add", "sub", "mul")


def merge_key(n: Node, units: dict, reg_key, memo: dict | None = None) -> tuple:
    """Structural key of the hardware computing `n`: equal keys are the same function of the same signals.

    An operand is a constant, a plain shared multiplier's output (`units`: node id -> (class, index)), a phase
    register (`reg_key` gives its physical register), or an add/sub/mul with a key of its own; anything else is
    only equal to itself. Used both to merge operations of different phases (ScheduleEmitter) and to let phase
    registers share a physical register only when every write has the same source (_share_registers): a shared
    register then needs no write multiplexer, so sharing never costs logic on any synthesis tool."""
    memo = {} if memo is None else memo
    if n.id in memo:
        return memo[n.id]
    u = units.get(n.id)
    if n.is_const:
        k = ("c", n.attrs["value"])
    elif u is not None:
        k = ("u", *u) if u[0] == "mul" else ("n", n.id)
    elif n.op == "reg" and n.attrs.get("phase_reg"):
        k = ("r", reg_key(n))
    elif n.op == "memrd":      # every read of a RAM is its one read-data register, in the phase after the address
        k = ("ram", n.attrs["mem"].name)
    elif n.op in MERGE_OPS:
        k = (n.op, *(merge_key(a, units, reg_key, memo) for a in n.args))
    else:
        k = ("n", n.id)
    memo[n.id] = k
    return k


def _reads_register(key: tuple) -> bool:
    """Does an operation with this merge key read a phase register (directly or through merged operands)?"""
    return any(isinstance(x, tuple) and (x[0] == "r" or (x[0] in MERGE_OPS and _reads_register(x))) for x in key[1:])


def phys(r: Node) -> Node:
    """The register that holds phase register `r` (several phase registers may share one, see _share_registers)."""
    return r.attrs.get("phys", r)


def _share_registers(g, b: Block) -> None:
    """Phase registers whose lifetimes do not overlap share one physical register (left-edge allocation).

    A phase register written at the end of phase w and last read in phase e is live in phases w+1..e of one
    pass through the block (a loop iteration runs phases 0..D, the last one 0..X, always in order, and every
    value is written and read in the same pass), so another one written at the end of a phase >= e can reuse
    it. A value joins a physical register only if that costs no logic: its source has the same
    structural key (merge_key) as the register's other writes, or it is an accumulator reading that register
    (one 2:1 multiplexer: its first value, then the rest). The physical register covers the union of
    its members' ranges; each member is still read with its own type, which is exact because a member is only
    read while it holds its own value. A non-strict register (it may hold a wrapped, discarded value) shares only
    with non-strict registers of its own type and source: the physical register then has that type and truncates
    every value exactly as the reference model wraps it (fft64_loop: a multiplier's products of RAM words, held
    for one phase each, 3500 flip-flops in separate registers)."""
    written = {r.id: w for w, ws in enumerate(b.writes) for r, _ in ws}
    if len(written) < 2:
        return
    last = dict(written)

    def read(a, p):
        if a.id in written:
            last[a.id] = max(last[a.id], p)

    for p, ns in enumerate(b.phase_nodes):
        for n in ns:
            for a in n.args:
                read(a, p)
        for _, v in b.writes[p]:
            read(v, p)
    # The loop condition, next-iteration values and results are taken after the last phase's register writes
    # (in the reference model; in Verilog they read the old value): no register they read is reused there.
    for r in [b.stay, *b.next, *(c for _, c in b.commit)]:
        if r is not None:
            read(r, b.D + 1)
    for r in [b.ret, *(b.outputs or []), *(b.init or [])]:
        if r is not None:
            read(r, b.X + 1)
    units = {n.id: (cls, s) for cls, s, n, _, _ in b.bound}
    where: dict[int, int] = {}                  # phase register -> index of its physical register (so far)
    free: list[list] = []   # [free from phase, physical register's members, keys of the sources written to it]

    def joins(f, i, k, v):
        if k in f[2]:
            return True                    # the same source: no multiplexer
        if k[0] == "ns" or any(x[0] == "ns" for x in f[2]):   # a non-strict value: only its own source
            return False
        # an accumulator `s = s + x` reading this very register: one 2:1 multiplexer (its first value, the rest)
        return len(f[2]) == 1 and any(where.get(a.id) == i for a in v.args)

    for w, ws in enumerate(b.writes):
        for r, v in ws:
            k = merge_key(v, units, lambda a: where.get(a.id, ("own", a.id)))
            if not r.attrs["strict"]:
                k = ("ns", str(r.type), k)
            i = next((i for i, f in enumerate(free) if f[0] <= w and joins(f, i, k, v)), None)
            if i is None:
                i = len(free)
                free.append([0, [], set()])
            f = free[i]
            f[0] = last[r.id]
            f[1].append(r)
            f[2].add(k)
            where[r.id] = i
    for _, members, _ in free:
        if len(members) < 2:
            continue
        lo, hi = min(m.lo for m in members), max(m.hi for m in members)
        r0 = members[0]
        reg = g.reg(r0.name, lo, hi, r0.attrs.get("stage", -1))
        reg.src = merge_src(*(m.src for m in members))
        reg.attrs.update(phase_reg=True, strict=all(m.attrs["strict"] for m in members), members=members)
        for m in members:
            m.attrs["phys"] = reg


def _exit_reads(g, b: Block, it_roots, t: Transition) -> tuple[dict[int, Node], list[tuple[int, Node]]]:
    """Exit values that read a loop register instead of the accumulator sum it is about to receive.

    A loop's exit value for an accumulator `acc = acc + a * b` that a `break` leaves behind is
    `mux(sel, acc + a * b, acc)`: the sum has a second user besides the register. XST 14.7 builds a DSP48A1
    multiply-accumulate from the multiplier, the sum and the register and gives the other user a stale
    value (docs/PORTABILITY.md); `use_dsp48="no"` avoids that but moves the multiplier to the fabric. So the
    register also loads the sum when `sel` holds on leaving (`Block.commit`), and the exit reads the register
    in a phase after the iteration (the multiplexer disappears, the sum has one user).

    Returns ({multiplexer id: register}, [(register index, sel)]). Applies when the multiplexer is not needed
    by the iteration, and no other exit logic reads the register (it would see the loaded value)."""
    stage = g.stages[b.stage]
    ex_roots = _exit_roots(t)
    ex_cone = _cone(ex_roots)
    it_ids = {n.id for n in _cone(it_roots)}
    repl: dict[int, Node] = {}
    commit: list[tuple[int, Node]] = []
    for i, (r, nx, is_state) in enumerate(zip(stage.regs, stage.next, stage.is_state)):
        total = nx
        while total.op == "cast":
            total = total.args[0]
        if not (is_state and is_mac_sum(total)):
            continue
        muxes = [m for m in ex_cone if m.op == "mux" and m.id not in it_ids and m.args[2] is r
                 and m.args[1] in (nx, total)]
        if not muxes:
            continue
        sel = muxes[0].args[0]
        muxes = [m for m in muxes if m.args[0] is sel]
        gone = {m.id for m in muxes}
        if any(a is r for n in ex_cone if n.id not in it_ids and n.id not in gone for a in n.args) or any(
                x is r for x in ex_roots):
            continue
        repl.update({m.id: r for m in muxes})
        commit.append((i, sel))
    return repl, commit


def _schedule_block(g, b: Block, it_roots, t: Transition, fam, limits, budget, mc_nodes):
    ex_roots = _exit_roots(t)
    repl, commit = _exit_reads(g, b, it_roots, t) if b.kind == "loop" else ({}, [])
    sels = [c for _, c in commit]
    cone = _cone(it_roots + sels + ex_roots, repl)
    in_delay = fam.input_delay if b.kind == "idle" else 0.0
    if b.kind == "loop":
        for n in cone:
            if any(a.op == "input" for a in n.args):
                raise AssertionError("internal error: a loop block reads an input port directly")
    b.orig_delay = _path(cone, fam, in_delay)
    in_cone = {n.id for n in cone}
    it_cone = {n.id for n in _cone(it_roots + sels)}
    n_next = len(g.stages[b.stage].next) if b.kind == "loop" else 0
    write_roots = it_roots[1 + n_next:]
    # A RAM updated in place: its writes come after every read of the iteration (a read takes its address in a
    # phase and its data one phase later, so a write after the read's data is strictly later) and in program order.
    after: dict[int, list[Node]] = {}
    reads_of: dict[str, list[Node]] = {}
    for n in cone:
        if n.op == "memrd" and n.id in it_cone and n.attrs["mem"].in_place:
            reads_of.setdefault(n.attrs["mem"].name, []).append(n)
    prev_write: dict[str, Node] = {}
    for n in sorted((n for n in cone if n.op == "memwr" and n.attrs["mem"].in_place), key=lambda n: n.attrs["seq"]):
        name = n.attrs["mem"].name
        after[n.id] = reads_of.get(name, []) + ([prev_write[name]] if name in prev_write else [])
        prev_write[name] = n
    # In a block that accesses a RAM (a long schedule: one access per cycle) a function of registers and constants
    # alone (a ROM indexed by the loop counter, say) is not computed in the first phase and kept in a phase
    # register until it is used: every phase that needs it computes it again (rematerialisation; it costs a few
    # LUTs, the register costs flip-flops for the whole schedule). A value that feeds a shared unit is only
    # recomputed while the unit's own delay (operand select, fanout, the operation) still fits after it: a longer
    # chain would put the weight ROM, the select and the multiplier into one cycle, so it gets a register instead.
    remat: set[int] = set()
    lazy_fin: dict[int, float] = {}
    if any(n.op in ("memrd", "memwr") for n in cone):
        shared_ops = [(n, c) for n in cone if (c := resource_class(n)) in limits]
        worst_shared = max((g.mc[c]["delays"][0] if n.op == "fop" else
                            _delay(n, fam, _select_levels(g.unshared.get(c, 1) / limits[c], g.state_bits))
                            for n, c in shared_ops), default=0.0)
        for n in cone:
            if (n.op not in ("memrd", "memwr", "input") and resource_class(n) is None and n.id not in mc_nodes
                    and all(a.op in ("const", "reg") or a.id in remat for a in n.args)):
                fin = max((lazy_fin.get(a.id, 0.0) for a in n.args), default=0.0) + _delay(n, fam, False)
                if fin + worst_shared <= budget:
                    remat.add(n.id)
                    lazy_fin[n.id] = fin
    def shared(n):
        if n.id in mc_nodes:
            return mc_nodes[n.id]
        c = mem_class(n) or resource_class(n)
        return c if c in limits or mem_class(n) else None

    def units_of(cls):
        return 1 if cls[:3] in ("rd:", "wr:") else limits[cls]

    def cost(n, cls):
        """(delay of the first cycle, of the last cycle, cycles)."""
        if n.op == "memrd":   # address through the state multiplexer; data from the RAM's output register
            return fam.lut, fam.ram_read, 2
        if n.op == "memwr":
            return fam.lut, fam.lut, 1
        if cls in g.mc:
            geo = g.mc[cls]
            return geo["delays"][0], geo["delays"][2], geo["L"]
        d = _delay(n, fam, cls is not None and _select_levels(g.unshared.get(cls, 1) / units_of(cls), g.state_bits))
        return d, d, 1

    def dependencies(rm):
        """(users, dependencies, priority height) of the operations not in `rm` (the recomputed ones)."""
        users: dict[int, list[Node]] = {n.id: [] for n in cone}
        deps: dict[int, set[int]] = {}
        for n in cone:
            if n.id in rm:
                continue
            deps[n.id] = {a.id for a in n.args if a.id in in_cone and a.id not in rm} | {a.id for a in after.get(n.id, ())}
            for d in deps[n.id]:
                users[d].append(n)
        # priority: iteration logic first, then the longest remaining path to a root
        height: dict[int, float] = {}
        for n in reversed(cone):
            c = shared(n)
            f0, f1, L = cost(n, c)
            own = f0 + f1 if n.op == "memrd" else f0 if L == 1 else budget * (L - 1) + f1
            height[n.id] = own + max((height[u.id] for u in users[n.id]), default=0.0)
        return users, deps, height

    def place(todo, p, dep, s: _Placement, rm, ii=None, cap=None, release=None) -> bool:
        """List scheduling of the operations `todo` from phase p on, into `s`. With `ii` (a pipelined loop) a unit
        is busy in phase q for every iteration in flight: its reservations are kept modulo ii. `release`: the
        earliest phase of some operations. False when an operation could not be placed by phase `cap`."""
        users, deps, height = dep
        phase, fin, taint, busy, worst = s.phase, s.fin, s.taint, s.busy, s.worst
        ids = {n.id for n in todo}
        indeg = {n.id: sum(1 for d in deps[n.id] if d in ids) for n in todo}

        def prio(n):
            # a RAM read is ordered by its first consumer, so the reads that feed one operation come together
            # (reading all the first operands first would keep them in phase registers until the others arrive)
            order = min((u.id for u in users[n.id]), default=n.id) if n.op == "memrd" else n.id
            return (0 if n.id in it_cone else 1, -height[n.id], order, n.id)

        ready = [(prio(n), n) for n in todo if indeg[n.id] == 0]
        heapq.heapify(ready)
        # A value that reads a loop register loaded on leaving (`repl`) belongs to the phases after the iteration.
        it_left = sum(1 for n in todo if n.id in it_cone)
        it_last = max((phase[i] for i in it_cone if i in phase), default=0)
        left = len(todo)
        while left:
            if cap is not None and p > cap:
                return False
            deferred = []
            while ready:
                _, n = heapq.heappop(ready)
                if any(phase.get(a.id, -1) > p for a in [*n.args, *after.get(n.id, ())]):   # an operand is still being computed
                    deferred.append(n)
                    continue
                if repl and any(a.id in repl for a in n.args) and (it_left or p <= it_last):
                    deferred.append(n)
                    continue
                if release and p < release.get(n.id, 0):
                    deferred.append(n)
                    continue
                start, dep_ = 0.0, False
                movable = 0.0          # the part of `start` that a later phase would not have (not a recomputed register value)
                for a in n.args:
                    if a.op == "input" and p == 0:
                        start = max(start, in_delay)
                        movable = max(movable, in_delay)
                    elif phase.get(a.id) == p:
                        start = max(start, fin[a.id])
                        movable = max(movable, fin[a.id])
                        dep_ = dep_ or taint[a.id]
                    elif a.id in rm:
                        start = max(start, lazy_fin[a.id])
                cls = shared(n)
                d0, d1, L = cost(n, cls)
                ram = mem_class(n) is not None   # a RAM port holds its operand for one cycle only; the result is registered
                ok = not (movable > 0 and start + d0 > budget)   # else no later phase is better: place it (a long op)
                if cls and ok:
                    key = _slot_key(n)
                    span = range(p, p + (1 if ram else occupancy(g, cls, L)))
                    choice = None
                    # a unit's operand may come from another unit in this phase only where it is just registered (a
                    # multi-cycle multiplier with `reg`: no combinational path from its operand to its result)
                    if (ram or not dep_ or (cls.startswith("mul") and g.mc.get(cls, {}).get("reg"))) and (ii is None or len(span) <= ii):
                        for i in range(units_of(cls)):
                            occ = busy.get((cls, i), {})
                            if all(occ.get(q if ii is None else q % ii, (key, p)) == (key, p) for q in span):
                                choice = i
                                break
                    ok = choice is not None
                if not ok:
                    deferred.append(n)
                    continue
                end = p + L - 1
                if cls:
                    occ = busy.setdefault((cls, choice), {})
                    for q in span:
                        occ[q if ii is None else q % ii] = (key, p)
                    if not ram:
                        s.slot[n.id] = (cls, choice)
                    for q in range(p + 1, end):  # the middle cycles of a multi-cycle unit
                        worst[q] = max(worst.get(q, 0.0), g.mc[cls]["delays"][1])
                if L == 1 and d0 > budget:
                    s.long_ops.append((n, d0))
                s.first[n.id] = p
                phase[n.id] = end
                fin[n.id] = start + d0 if L == 1 else d1
                worst[p] = max(worst.get(p, 0.0), start + d0)
                worst[end] = max(worst.get(end, 0.0), fin[n.id])
                taint[n.id] = dep_ or (cls is not None and not ram)
                left -= 1
                if n.id in it_cone:
                    it_left -= 1
                    it_last = max(it_last, end)
                for u in users[n.id]:
                    if u.id in ids:
                        indeg[u.id] -= 1
                        if indeg[u.id] == 0:
                            heapq.heappush(ready, (prio(u), u))
            if not left:
                break
            p += 1
            ready = [(prio(n), n) for n in deferred]
            heapq.heapify(ready)
        return True

    def ends(s):
        """(D, X): the phase that ends an iteration and the last phase."""
        def root_phase(r):
            return s.phase.get(r.id, 0)

        D = max((root_phase(r) for r in it_roots + sels), default=0) if b.kind == "loop" else -1
        return D, max([D, 0] + [D + 1 if r.id in repl else root_phase(r) for r in ex_roots])

    plain = _Placement()
    place([n for n in cone if n.id not in remat], 0, dependencies(remat), plain, remat)
    piped = _modulo_schedule(g, b, cone, it_cone, it_roots, sels, commit, ends, plain, place, dependencies,
                             shared, units_of, cost) if b.kind == "loop" else None
    s, ii, w, rm = piped or (plain, None, {}, remat)

    b.D, b.X = ends(s)
    D = b.D
    X = b.X
    b.long_ops = s.long_ops
    phase, first, slot = s.phase, s.first, s.slot
    b.delays = [s.worst.get(q, 0.0) for q in range(X + 1)]
    b.phase_nodes = [[] for _ in range(X + 1)]
    b.writes = [[] for _ in range(X + 1)]
    b.mc_latch = [[] for _ in range(X + 1)]
    b.bound = []
    built: dict[int, Node] = {}
    creg: dict[int, list[Node]] = {}
    memo: dict[int, bool] = {}
    loop_regs = {r.id: i for i, r in enumerate(g.stages[b.stage].regs)} if ii else {}

    def crossing(a, t0, hops=1):
        """The phase register(s) holding value `a`, computed (or, a loop register, read) in phase t0. In a pipelined
        loop the next iteration writes the same register ii cycles later, so a value needed longer moves along a
        chain: register m holds it in phases t0 + (m-1)*ii + 1 .. t0 + m*ii (and, the last iteration's, after D)."""
        chain = creg.setdefault(a.id, [])
        while len(chain) < hops:
            m = len(chain)
            base = a.name or f"n{a.id}"
            r = g.reg(f"{base}_p{t0}" + (f"_{m}" if m else ""), a.lo, a.hi, -1 if b.stage is None else b.stage)
            r.src = a.src                   # holds the value: implements its source
            r.attrs["phase_reg"] = True
            # A value whose range is only proven where it is used (inside a loop body under the loop
            # condition, or a table, divider or shift operation outside its proven operand range on a discarded path) may be
            # out of range on the cycles that discard it; every other phase register is range-checked.
            r.attrs["strict"] = a.op == "input" or not _may_be_discarded(a, memo)
            if m:
                b.writes[t0 + m * ii].append((r, chain[-1]))
            else:
                b.writes[t0].append((r, a if a.op in ("input", "reg") else built[a.id]))
            chain.append(r)
        return chain[hops - 1]

    def hops(t0, p):
        """Chain register of a value of phase t0 that is read in phase p (always the first without pipelining)."""
        return 1 if ii is None or t0 > D else -(-(min(p, D + 1) - t0) // ii)

    clones: dict[tuple[int, int], Node] = {}

    def ref(a, p):
        if a.op == "const":
            return a
        if a.op == "reg":
            # a pipelined loop's register read after its iteration wrote the next value: a copy taken before
            i = loop_regs.get(a.id)
            return a if i not in w or p <= w[i] or p > D else crossing(a, w[i], hops(w[i], p))
        if a.id in repl:
            return repl[a.id]
        if a.id in rm:
            if (a.id, p) not in clones:
                new = g._new(a.op, [ref(x, p) for x in a.args], a.lo, a.hi, dict(a.attrs), src=a.src)
                new.name = a.name
                b.phase_nodes[p].append(new)
                clones[a.id, p] = new
            return clones[a.id, p]
        if a.op == "input":
            return a if p == 0 else crossing(a, 0)
        if phase[a.id] < p:
            return crossing(a, phase[a.id], hops(phase[a.id], p))
        return built[a.id]

    for n in sorted((n for n in cone if n.id not in rm), key=lambda n: (phase[n.id], n.id)):
        p, p0 = phase[n.id], first[n.id]
        args = [ref(a, p0) for a in n.args]
        if n.id in slot or any(x is not y for x, y in zip(args, n.args)):
            new = g._new(n.op, args, n.lo, n.hi, dict(n.attrs), src=n.src)
            new.name = n.name
        else:
            new = n
        built[n.id] = new
        b.phase_nodes[p].append(new)
        if p0 != p:
            b.mc_latch[p0].append(new)
        if n.op in ("memrd", "memwr"):
            b.mem_ops.append((new, p0))
        if n.id in slot:
            cls, s_ = slot[n.id]
            b.bound.append((cls, s_, new, p0, p))
    for ns in b.phase_nodes:
        ns.sort(key=lambda n: n.id)
    if b.kind == "loop" and ii is None:
        b.stay = ref(it_roots[0], b.D)
        b.next = [ref(r, b.D) for r in it_roots[1:1 + n_next]]
        b.commit = [(i, ref(c, b.D)) for i, c in commit]
        b.mem_writes = [built[r.id] for r in write_roots]
    elif b.kind == "loop":
        b.II = ii
        stay, sel = it_roots[0], dict(commit)
        b.stay = ref(stay, ii - 1)          # starts the next iteration (or not) at the end of the first ii phases
        for i, nx in enumerate(it_roots[1:1 + n_next]):
            if i in w:
                b.loop_writes.append((w[i], i, ref(nx, w[i]), ref(stay, w[i]),
                                      ref(sel[i], w[i]) if i in sel else None))
        b.mem_writes = [built[r.id] for r in write_roots]
    b.ret = ref(t.ret, X)
    b.outputs = None if t.outputs is None else [ref(r, X) for r in t.outputs]
    b.init = None if t.init is None else [ref(r, X) for r in t.init]


class _Placement:
    """The result of list scheduling a block's operations (see _schedule_block)."""

    def __init__(self):
        self.phase: dict[int, int] = {}       # phase in which an operation's result is ready
        self.first: dict[int, int] = {}       # phase in which a multi-cycle operation takes its operands
        self.fin: dict[int, float] = {}
        self.taint: dict[int, bool] = {}      # depends on a shared unit's output within its phase
        self.slot: dict[int, tuple[str, int]] = {}
        self.busy: dict[tuple[str, int], dict[int, tuple]] = {}   # unit -> {phase: operation key}
        self.worst: dict[int, float] = {}
        self.long_ops: list[tuple[Node, float]] = []


def ram_address(n: Node, addrs: list[int]) -> int:
    """The word a RAM access touches: `addrs` = its address operand and (a double-buffered RAM) the bank."""
    m = n.attrs["mem"]
    bank = addrs[1] if m.banks == 2 else 0
    if n.op == "memwr" and n.attrs["invert"]:
        bank = 1 - bank
    return ((bank << m.aw) | (addrs[0] & ((1 << m.aw) - 1))) & (m.words - 1)


def _address_traces(g, b: Block, accesses: list[Node], trips: int) -> dict[int, list[int]]:
    """The word each RAM access touches in iterations 0..trips-1 of loop `b`, for the accesses whose address is a
    function of constants and of loop registers that themselves follow constants (a counter, a stride, a modulo;
    anything data-dependent is left out). Found by running the iteration's address logic. An iteration that does
    not run (a `break`) or a disabled write only removes accesses, so the trace is a superset."""
    if trips > MAX_TRACE_TRIPS:
        return {}
    stage = g.stages[b.stage]
    init = g.transitions[b.stage].init or [None] * len(stage.regs)
    env: dict[int, int] = {}

    def ev(n, memo):
        if n.id in memo:
            return memo[n.id]
        if n.op == "const":
            v = n.attrs["value"]
        elif n.op == "reg":
            v = env.get(n.id)
        elif n.op in ("input", "memrd", "fop"):
            v = None
        else:
            vals = [ev(a, memo) for a in n.args]
            v = None if None in vals else vals[0] if n.op == "assume" else evaluate(n.op, vals, n.attrs)
        memo[n.id] = v
        return v

    for r, i in zip(stage.regs, init):
        v = ev(i, {}) if i is not None else None
        if v is not None:
            env[r.id] = r.type.wrap(v)
    traces: dict[int, list[int]] = {n.id: [] for n in accesses}
    for _ in range(trips):
        memo: dict[int, int | None] = {}
        for n in accesses:
            if n.id in traces:
                addrs = [ev(a, memo) for a in (n.args[:1] + n.args[3:] if n.op == "memwr" else n.args)]
                if None in addrs:
                    del traces[n.id]
                else:
                    traces[n.id].append(ram_address(n, addrs))
        env = {r.id: r.type.wrap(v) for r, nx in zip(stage.regs, stage.next) if (v := ev(nx, memo)) is not None}
    return traces


def _disjoint(x: Node, y: Node) -> bool:
    """The range analysis proves that RAM accesses x and y never touch the same word (a single-buffered RAM,
    address ranges that do not overlap and need no masking)."""
    m = x.attrs["mem"]
    a, b = x.args[0], y.args[0]
    return (m.banks == 1 and 0 <= min(a.lo, b.lo) and max(a.hi, b.hi) < m.words
            and (a.hi < b.lo or b.hi < a.lo))


def _min_distance(first: list[int] | None, later: list[int] | None) -> int:
    """The smallest d >= 1 such that access `later` in iteration k+d touches a word `first` touched in iteration k
    (NEVER if there is none); 1 when a trace is unknown."""
    if first is None or later is None:
        return 1
    seen: dict[int, int] = {}
    best = NEVER
    for k, (a, w) in enumerate(zip(first, later)):
        if w in seen:
            best = min(best, k - seen[w])
        seen[a] = k
    return best


def _modulo_schedule(g, b: Block, cone, it_cone, it_roots, sels, commit, ends, plain, place, dependencies,
                     shared, units_of, cost):
    """Software pipelining of a loop (modulo scheduling): iteration k+1 starts II cycles after iteration k, while
    k is still running. Returns (placement, II, {loop register: write phase}, recomputed ops) or None when no II
    below the plain schedule's cycles per iteration is legal or it does not shorten the loop's worst case.

    The iteration's operations are list scheduled with every unit and RAM port reserved modulo II (phase q of
    any iteration in flight uses the unit in kernel state q % II); then the schedule is checked and the smallest
    II it needs is the next candidate (iterative modulo scheduling, starting at the resource bound). Legal when:
    * the loop condition (`stay`, every `break` included) is known within the first II phases, so an iteration
      starts only once the previous one decided to continue: nothing runs speculatively;
    * a loop register written in phase w (its next value, gated by `stay`) is read by the next iteration no
      earlier than phase w - II + 1 (the recurrence bound; a read after w of its own iteration takes a copy);
    * for every RAM, an iteration's accesses keep their order with a later iteration's that touches the same
      word (a read after the write, a write after the read and the write), at the smallest iteration distance d
      the address analysis cannot rule out (`_address_traces`: addresses that follow the loop counters; address
      ranges that do not overlap; otherwise d = 1, the next iteration);
    * a multi-cycle unit is busy at most II cycles per operation.
    Values held longer than II cycles move along a chain of phase registers. Operations only used after the
    loop run after the last iteration (exit phases). The rule is general: it depends only on the dataflow graph,
    the delay model (clock) and the unit budget (device), never on the design."""
    D0, X0 = ends(plain)
    if D0 < 1 or not g.modulo:
        return None
    stage = g.stages[b.stage]
    n_next = len(stage.next)
    trips = stage.max_trips
    best = trips * (D0 + 1) + X0 + 1          # cycles of the plain schedule (all iterations, the exit included)
    it_nodes = [n for n in cone if n.id in it_cone]
    dep = dependencies(set())
    # resource bound: the cycles each unit class (RAM port) is busy per iteration, over its units
    use: dict[str, dict] = {}
    longest = 1
    for n in it_nodes:
        cls = shared(n)
        if cls:
            L = 1 if mem_class(n) else occupancy(g, cls, cost(n, cls)[2])
            use.setdefault(cls, {})[_slot_key(n)] = L
            longest = max(longest, L)
    ii = max([longest] + [-(-sum(v.values()) // units_of(c)) for c, v in use.items()])
    accesses = [n for n in it_nodes if n.op in ("memrd", "memwr")]
    traces = _address_traces(g, b, accesses, trips) if accesses else {}
    words = {i: frozenset(t) for i, t in traces.items()}      # the words each access touches, over all iterations
    distances: dict[tuple[int, int], int] = {}      # (x, y) -> _min_distance: the same for every candidate II
    rams: dict[str, tuple[list[Node], list[Node]]] = {}   # per RAM: its reads and writes
    for n in accesses:
        rams.setdefault(n.attrs["mem"].name, ([], []))[n.op == "memwr"].append(n)
    reg_ix = {r.id: i for i, r in enumerate(stage.regs)}
    stay, sel = it_roots[0], dict(commit)
    release: dict[int, int] = {}    # earliest phase of an operation (a register read that came too early)
    rounds = 0
    while ii <= D0 and trips * ii < best:
        s = _Placement()
        if not place(it_nodes, 0, dep, s, set(), ii, cap=4 * (D0 + 1) + 16, release=release):
            ii, release, rounds = ii + 1, {}, 0
            continue
        D = ends(s)[0]
        need = s.phase.get(stay.id, 0) + 1
        reads: dict[int, list[int]] = {}
        readers: dict[int, list[Node]] = {}
        for n in it_nodes:
            for a in n.args:
                if a.id in reg_ix:
                    reads.setdefault(reg_ix[a.id], []).append(s.first[n.id])
                    readers.setdefault(reg_ix[a.id], []).append(n)
        if stay.id in reg_ix:
            reads.setdefault(reg_ix[stay.id], []).append(ii - 1)
        # The phase w in which each register takes its next value: once it is computed and `stay` is known, as late
        # as its own iteration reads it (later reads take a copy) but early enough for the next iteration's reads.
        w: dict[int, int] = {}
        for i, (r, nx) in enumerate(zip(stage.regs, it_roots[1:1 + n_next])):
            if nx is not r:
                lo = max(s.phase.get(x.id, 0) for x in (nx, stay, sel.get(i)) if x is not None)
                rd = reads.get(i)
                w[i] = max(lo, min(min(rd) + ii - 1, max(rd))) if rd else lo
        # The writes read registers too (`a, b = b, a`, a rotating window, a register as the condition): the next
        # iteration's write of register i reads register j no earlier than ii - 1 phases before j's write.
        src = {i: [reg_ix[x.id] for x in (it_roots[1 + i], stay, sel.get(i)) if x is not None and reg_ix.get(x.id) in w]
               for i in w}
        for _ in range(len(w)):
            moved = False
            for i in w:
                for j in src[i]:
                    if w[i] < w[j] - ii + 1:
                        w[i], moved = w[j] - ii + 1, True
            if not moved:
                break
        for i in w:
            if i in reads:
                need = max(need, w[i] - min(reads[i]) + 1)
            for j in src[i]:
                need = max(need, w[j] - w[i] + 1)
        for rd, wr in rams.values():
            # RAM order between iteration k's access x and iteration k+d's access y of one word (d: the smallest
            # such distance): a read after the write (the write's cycle ends first), a write not before the
            # read, a write after the write
            for x, y, gap in [(w, r, 1) for w in wr for r in rd] + [(r, w, 0) for r in rd for w in wr] + \
                             [(w, v, 1) for w in wr for v in wr]:
                if (x.id, y.id) not in distances:
                    never = _disjoint(x, y) or (x.id in words and y.id in words and words[x.id].isdisjoint(words[y.id]))
                    distances[x.id, y.id] = NEVER if never else _min_distance(traces.get(x.id), traces.get(y.id))
                d = distances[x.id, y.id]
                if d < NEVER:
                    need = max(need, -(-(s.first[x.id] + gap - s.first[y.id]) // d))
        if need > ii:
            # A register read too early for the next iteration's write (list scheduling places it as soon as it
            # can, e.g. a shift `out[i] = out[i + 1]` whose source takes a late value): place it later and try the
            # same II again. A true recurrence only moves the write later too; it then gives up and raises II.
            late = {n.id: w[i] - ii + 1 for i in w for n in readers.get(i, ())
                    if s.first[n.id] < w[i] - ii + 1 and release.get(n.id, -1) < w[i] - ii + 1}
            if late and rounds < 2 * len(w) + 2:
                release.update(late)
                rounds += 1
                continue
            ii, release, rounds = need, {}, 0
            continue
        if D < ii:     # no overlap: the plain schedule is as good
            return None
        exit_nodes = [n for n in cone if n.id not in it_cone]
        s.busy = {}    # the exit phases run after the last iteration: every unit is free
        place(exit_nodes, D + 1, dep, s, set())
        X = ends(s)[1]
        if trips * ii + X + 1 >= best:
            return None
        return s, ii, w, set()
    return None

# ---------------------------------------------------------------------------
# Verilog
# ---------------------------------------------------------------------------
@srcmap.emitter
def emit_verilog(g: ScheduledGraph, source: str = "") -> str:
    return ScheduleEmitter(g, source).emit()


class ScheduleEmitter(VerilogEmitter):
    """Verilog-2001 for a ScheduledGraph, following the emission rule of verilog.py: signed-typed
    wires and registers, signed operand expressions, widening only by context extension, no
    hand-replicated sign bits, synchronous active-high reset, no latches."""

    def __init__(self, graph: ScheduledGraph, source: str = ""):
        self.states = [s for b in graph.blocks for s in b.states]
        super().__init__(graph, source, {"state"} | set(self.states))
        self.core = graph.name + "_core" if graph.lanes > 1 else graph.module
        self.sw = max(1, (len(self.states) - 1).bit_length())
        for s in graph.stages:
            for r in s.regs:
                if r.id not in self.names:
                    self.names[r.id] = self.namer.fresh(r.name)
        for r in graph.phase_regs:          # a shared phase register: every member uses its name
            if "phys" in r.attrs:
                p = r.attrs["phys"]
                if p.id not in self.names:
                    self.names[p.id] = self.namer.fresh(p.name)
                self.names[r.id] = self.names[p.id]
        self.mem_names = {m: (self.namer.fresh(f"{m.name}_ram"), self.namer.fresh(f"{m.name}_rd"))
                          for m in graph.memories}
        self.unit_of: dict[int, Unit] = {}
        for u in graph.units:
            for _, n in u.bindings:
                self.unit_of[n.id] = u
        self.unit_out: dict[tuple[str, int], dict] = {}
        self.fop_modules: dict[str, list[str]] = {}      # the pipelined module of each float unit class
        # a pipelined loop: one valid bit per stage (an iteration is in it), which gates its RAM writes
        self.valid: dict[int, list[str]] = {}
        self.wr_gate: dict[int, str] = {}
        for b in graph.blocks:
            if b.II is not None:
                v = self.valid[b.stage] = [self.namer.fresh(f"loop{b.stage + 1}_stage{s}") for s in range(b.n_stages)]
                for n, p0 in b.mem_ops:
                    if n.op == "memwr":
                        self.wr_gate[n.id] = v[p0 // b.II]

    # -- module ----------------------------------------------------------------
    def emit(self) -> str:
        from . import __version__

        g = self.g
        L = [f"// Generated by siliconize {__version__} from {self.source or g.name}",
             "// Do not edit by hand: change the Python source and recompile.",
             "`default_nettype none", ""]
        L += [f"// {line}" for line in g.describe()]
        L += self.emit_core()
        for lines in self.fop_modules.values():
            L += [""] + lines
        if g.lanes > 1:
            L.append("")
            L += self.emit_lanes()
        L += ["", "`default_nettype wire"]
        return "\n".join(L) + "\n"

    def _ports(self, name, out_reg=True):
        g = self.g

        ports = ["    input  wire clk", "    input  wire rst", "    input  wire in_valid", "    output wire in_ready"]
        ports += [f"    input  wire {decl(n.attrs['type'])} {nm}" for n, nm in zip(g.inputs, self.in_names)]
        kind = "reg " if out_reg else "wire"
        ports += [f"    output {kind} out_valid", "    input  wire out_ready"]
        ports += [f"    output {kind} {decl(t)} {nm}" for (_, _, t), nm in zip(g.outputs, self.out_names)]
        tp = memory.table_port(g)
        if tp:      # the tables' write port (loaded at run time, siliconize.memory.runtime_tables)
            ports += ["    input  wire tw_valid", f"    input  wire [{tp['mem_bits'] - 1}:0] tw_mem",
                      f"    input  wire [{tp['addr_bits'] - 1}:0] tw_addr", f"    input  wire [{tp['data_bits'] - 1}:0] tw_data"]
        return [f"module {name} ("] + [p + ("," if i < len(ports) - 1 else "") for i, p in enumerate(ports)] + [");"]

    def emit_core(self) -> list[str]:
        g = self.g

        L = ["/* verilator lint_off UNUSEDSIGNAL */", "/* verilator lint_off WIDTHEXPAND */",
             "/* verilator lint_off WIDTHTRUNC */"]
        L += self._ports(self.core)
        for k, s in enumerate(self.states):
            L.append(f"    localparam [{self.sw - 1}:0] {s} = {self.sw}'d{k};")
        L.append(f"    reg [{self.sw - 1}:0] state;")
        L.append("")
        for k, s in enumerate(g.stages):
            for r, is_state in zip(s.regs, s.is_state):
                kind = "loop-carried" if is_state else "latched value"
                L.append(f"    reg {decl(r.type)} {self.names[r.id]};  // loop {k + 1} {kind}, {r.type} in [{r.lo}, {r.hi}]"
                         + self.note(self.names[r.id], r))
        declared = set()
        for b in g.blocks:
            for p, ws in enumerate(b.writes):
                for r, _ in ws:
                    reg = phys(r)
                    if reg.id in declared:
                        continue
                    declared.add(reg.id)
                    shared = f"shared by {len(reg.attrs['members'])} values" if reg is not r else f"({b.state_at(p)})"
                    L.append(f"    reg {decl(reg.type)} {self.names[reg.id]};  // phase register {shared}, "
                             f"{reg.type} in [{reg.lo}, {reg.hi}]" + self.note(self.names[reg.id], reg))
            for s, v in enumerate(self.valid.get(b.stage, []) if b.II is not None else []):
                L.append(f"    reg {v};  // loop {b.stage + 1} is pipelined: an iteration is in its stage {s}")
        for m, (arr, rd) in self.mem_names.items():
            L.append(f"    reg {decl(m.type)} {arr} [0:{m.words - 1}];  // RAM: {m.depth} x {m.type}"
                     f"{', double-buffered' if m.banks == 2 else ''}")
            L.append(f"    reg {decl(m.type)} {rd};  // its synchronous read data, valid one cycle after the address")
        L.append("")
        L += ["    " + x for x in self.emit_datapath()]
        L.append("")
        L += ["    " + x for x in self.emit_memories()]
        L.append("    assign in_ready = (state == S_IDLE) && (!out_valid || out_ready);  // idle, no result waiting")
        L.append("")
        L += self.emit_always()
        L.append("endmodule")
        L += ["/* verilator lint_on WIDTHTRUNC */", "/* verilator lint_on WIDTHEXPAND */",
              "/* verilator lint_on UNUSEDSIGNAL */"]
        return L

    # -- combinational logic, in dependency order --------------------------------
    def emit_datapath(self) -> list[str]:
        items = {}
        deps = {}
        for n in self.live:
            if n.op in _SOURCES or n.op == "memwr":
                continue
            key = ("n", n.id)
            items[key] = n
            u = self.unit_of.get(n.id)
            if n.op == "memrd":                  # a register's output: no combinational path from its address
                deps[key] = []
            elif u is not None:
                deps[key] = [("u", u.cls, u.index)]
            else:
                deps[key] = [("n", a.id) for a in n.args if a.op not in _SOURCES]
        for u in self.g.units:
            key = ("u", u.cls, u.index)
            items[key] = u
            deps[key] = [("n", a.id) for _, n in u.bindings for a in n.args if a.op not in _SOURCES]
            if _registered_mul(u):        # its result comes from its registers: the operand side is emitted later
                items[("ui",) + key[1:]], deps[("ui",) + key[1:]], deps[key] = u, deps[key], []
        order, state = [], {}
        for root in items:
            if root in state:
                continue
            stack = [(root, iter(deps[root]))]
            state[root] = 1
            while stack:
                key, it = stack[-1]
                for d in it:
                    if d not in items:
                        continue
                    if state.get(d) == 1:
                        raise AssertionError(f"internal error: combinational cycle through {d}")
                    if d not in state:
                        state[d] = 1
                        stack.append((d, iter(deps[d])))
                        break
                else:
                    state[key] = 2
                    order.append(key)
                    stack.pop()
        groups = self._merge_groups([items[k] for k in order if k[0] == "n"])
        out = []
        for key in order:
            item = items[key]
            if key[0] == "u":
                out += self.emit_unit(item)
            elif key[0] == "ui":
                out += self._mc_mul_inputs(item)
            elif item.op == "memrd":
                out.append(f"wire {self._decl(item)} {self.names[item.id]} = "
                           f"{self.mem_names[item.attrs['mem']][1]};  // {item.type} in [{item.lo}, {item.hi}], "
                           f"{item.attrs['mem'].name} read" + self.note(self.names[item.id], item))
            elif item.id in self.unit_of:
                out += self.emit_bound(item)
            elif item.op in M2_OPS:
                out += self.emit_m2(item)
            elif item.id in groups:
                out += self.emit_merged(item, groups[item.id])
            else:
                out.append(f"{self.mac_guard(item)}wire {self._decl(item)} {self.names[item.id]} = {self.expr(item)};  "
                           f"// {item.type} in [{item.lo}, {item.hi}]" + self.note(self.names[item.id], item))
        return out

    # -- RAMs ------------------------------------------------------------------------------
    def emit_memories(self) -> list[str]:
        """One RAM per list: a write port and a read port, each taking its address / data from the FSM state that
        uses it. The pattern every synthesis tool infers a block RAM from: a synchronous write, and the read data
        in a register (read-first: a read in the cycle of a write to the same word returns the old word)."""
        out = []
        for m, (arr, rd) in self.mem_names.items():
            ports = self.g.mem_ports[m]
            aw = m.aw

            def pick(binds, f, default=None, decl="[0:0]"):
                es = [(s, f(n)) for s, n in binds]
                expr, rest = (default, es) if default is not None else (es[-1][1], es[:-1])
                return self._select(out, f"{m.name}_{len(out)}", decl, [(f"(state == {s})", e) for s, e in rest], expr)

            def bit(n, i, invert):
                a = n.args[i]
                if a.is_const:
                    return f"1'b{(a.attrs['value'] ^ invert) & 1}"
                return f"~{self.names[a.id]}" if invert else self.names[a.id]

            out.append(f"// RAM {m.name}: {m.depth} x {m.type}" + (" (two halves, swapped by the loop)" if m.banks == 2 else ""))
            name = m.name
            i = self.namer.fresh(f"{arr}_i")
            if m.is_table:     # the words the program holds; the board writes others through the write port
                out += ["initial begin"] + [f"    {arr}[{k}] = {literal(m.type.width, v)};" for k, v in enumerate(m.init)] + ["end"]
            else:
                out += [f"integer {i};", f"initial for ({i} = 0; {i} < {m.words}; {i} = {i} + 1) {arr}[{i}] = 0;"]
            body = []
            if m.is_table:
                tp = memory.table_port(self.g)
                k = memory.tables(self.g).index(m)
                body.append(f"    if (tw_valid && tw_mem == {tp['mem_bits']}'d{k}) {arr}[tw_addr[{aw - 1}:0]] <= tw_data[{m.type.width - 1}:0];")
            if ports["wr"]:
                wr = ports["wr"]
                we = self._wire(out, f"{name}_we", 1, False, pick(wr, self._write_enable, "1'b0", "[0:0]"))
                wa = self._wire(out, f"{name}_wa", aw, False, pick(wr, lambda n: self.sop(n.args[0]), None, f"[{aw - 1}:0]"))
                wd = self._wire(out, f"{name}_wd", m.type.width, m.type.signed, pick(wr, lambda n: self.sop(n.args[1]), None,
                                                                                       f"{'signed ' if m.type.signed else ''}[{m.type.width - 1}:0]"))
                index = wa
                if m.banks == 2:
                    wb = self._wire(out, f"{name}_wb", 1, False, pick(wr, lambda n: bit(n, 3, n.attrs["invert"]), None, "[0:0]"))
                    index = f"{{{wb}, {wa}}}"
                body.append(f"    if ({we}) {arr}[{index}] <= {wd};"
                            + srcmap.note(arr, merge_src(*(n.src for _, n in wr))))
            if ports["rd"]:
                rds = ports["rd"]
                ra = self._wire(out, f"{name}_ra", aw, False, pick(rds, lambda n: self.sop(n.args[0]), None, f"[{aw - 1}:0]"))
                index = ra
                if m.banks == 2:
                    rb = self._wire(out, f"{name}_rb", 1, False, pick(rds, lambda n: bit(n, 1, False), None, "[0:0]"))
                    index = f"{{{rb}, {ra}}}"
                body.append(f"    {rd} <= {arr}[{index}];" + srcmap.note(rd, merge_src(*(n.src for _, n in rds))))
            out += ["always @(posedge clk) begin"] + body + ["end"]
        return out

    # -- operations that are the same hardware in different phases -------------------

    def _merge_groups(self, nodes) -> dict[int, dict]:
        """Operations of different phases that compute the same function of the same signals (the same physical
        phase registers, the same shared unit's output, the same constants) are one piece of hardware.

        Each node gets a structural key: its op and its operands' keys, where an operand is a constant, a
        physical register, a plain shared multiplier (its output wire) or an operation with a key. Nodes with
        equal keys are combinationally identical: their common wire (signed, wide enough for every member's
        range) holds each member's exact value in the member's own phase, because add/sub/mul of signed operands
        are exact in a wide enough result and each operand holds the member's operand value in that phase.
        The members keep their own (truncated) wires, so their consumers are unchanged."""
        units = {nid: (u.cls, u.index) for nid, u in self.unit_of.items() if not u.mc}
        memo: dict[int, tuple] = {}
        by_key: dict[tuple, list[Node]] = {}
        for n in nodes:
            if n.op in MERGE_OPS and n.id not in self.unit_of:
                by_key.setdefault(merge_key(n, units, lambda a: phys(a).id, memo), []).append(n)
        groups: dict[int, dict] = {}
        for k, members in by_key.items():
            # only what makes a shared register's writes one source: an operation reading a phase register
            # (merging the rest, e.g. `p0 - p1` of two shared multipliers, can cost logic: XST +7% on fft32_loop)
            if len(members) > 1 and _reads_register(k):
                g = {"key": k, "members": members, "name": None,
                     "lo": min(m.lo for m in members), "hi": max(m.hi for m in members)}
                for m in members:
                    groups[m.id] = g
        self.merged = groups
        return groups

    def _merged_operand(self, a) -> str:
        if a.is_const:
            return self.literal(a.attrs["value"])
        u = self.unit_of.get(a.id)
        if u is not None and u.kind == "mul" and not u.mc:
            return self.unit_out[(u.cls, u.index)]["p"]          # declared signed
        if a.op == "reg":
            r = phys(a)
            return self.names[r.id] if r.type.signed else f"$signed({{1'b0, {self.names[r.id]}}})"
        g = self.merged.get(a.id)
        return g["name"] if g is not None else self.sop(a)

    def emit_merged(self, n: Node, g: dict) -> list[str]:
        out = []
        if g["name"] is None:              # the first member declares the shared wire
            g["name"] = name = self.namer.fresh(f"{n.op}_shared")
            a, b = (self._merged_operand(x) for x in n.args)
            w = signed_width(g["lo"], g["hi"])
            guard = next((x for x in map(self.mac_guard, g["members"]) if x), "")
            out.append(f"{guard}wire signed [{w - 1}:0] {name} = {a} {_SYMBOL[n.op]} {b};  "
                       f"// shared by {len(g['members'])} phases, in [{g['lo']}, {g['hi']}]"
                       + srcmap.note(name, merge_src(*(m.src for m in g["members"]))))
        out.append(f"wire {self._decl(n)} {self.names[n.id]} = {g['name']};  // {n.type} in [{n.lo}, {n.hi}]"
                   + self.note(self.names[n.id], n))
        return out

    def wsrc(self, v: Node) -> str:
        """Signed expression for a value written to a register: a merged operation's shared wire (exact in the
        value's phase), so the writes of one physical register in different phases use one source."""
        g = getattr(self, "merged", {}).get(v.id)
        if g is not None:
            return g["name"]
        u = self.unit_of.get(v.id)
        if u is not None and u.kind == "mul" and not u.mc:
            return self.unit_out[(u.cls, u.index)]["p"]
        return self.sop(v)

    @staticmethod
    def _decl(n: Node) -> str:
        t = n.type
        return f"{'signed ' if t.signed else ''}[{t.width - 1}:0]"

    def _select(self, out, name, decl, terms, default):
        """The expression `c1 ? e1 : c2 ? e2 : ... : default` for the (condition, value) pairs `terms` (a value equal to the
        one after it is dropped). Yosys' Verilog front end recurses once per `?:`, and its stack overflows (the
        WebAssembly build) near 300 nested ones, which a long schedule's shared operand reaches: every
        SELECT_CHAIN terms the chain so far becomes a wire of its own (`decl` its type)."""
        expr, n = default, 0
        for cond, e in reversed(terms):
            if e == expr:
                continue
            expr = f"{cond} ? {e} : {expr}"
            n += 1
            if n == SELECT_CHAIN:
                seg = self.namer.fresh(f"{name}_c")
                out.append(f"wire {decl} {seg} = {expr};")
                expr, n = seg, 0
        return expr

    def _operand_mux(self, out, name, bindings, pick, lo, hi):
        """A signed operand wire selecting, by FSM state, the operand of the bound operation."""
        if self.g.memories:
            # long schedules (RAM accesses serialise the work): bind by distinct source, not by phase. Phases that
            # use the same signal (a shared register / merged operation) are one case of the multiplexer
            by_src: dict[str, list[str]] = {}
            for s, n in bindings:
                by_src.setdefault(self.wsrc(pick(n)), []).append(s)
            srcs = list(by_src.items())
            terms = [(f"({_in_states(states)})", e) for e, states in srcs[:-1]]
            default = srcs[-1][0]
        else:
            exprs = [(s, self.sop(pick(n))) for s, n in bindings]
            terms = [(f"(state == {s})", e) for s, e in exprs[:-1]]
            default = exprs[-1][1]
        w = signed_width(lo, hi)
        expr = self._select(out, name, f"signed [{w - 1}:0]", terms, default)
        out.append(f"wire signed [{w - 1}:0] {name} = {expr};")
        return name

    def emit_unit(self, u: Unit) -> list[str]:
        if u.mc:
            return self.emit_mc_unit(u)
        out = []
        base = self.namer.fresh(f"{u.cls}{u.index}")
        ns = [n for _, n in u.bindings]
        states = ", ".join(s for s, _ in u.bindings)
        out.append(f"// shared {'multiplier' if u.kind == 'mul' else 'divider'} {u.index}: used in {states}")
        alo, ahi = min(n.args[0].lo for n in ns), max(n.args[0].hi for n in ns)
        blo, bhi = min(n.args[1].lo for n in ns), max(n.args[1].hi for n in ns)
        a = self._operand_mux(out, base + "_a", u.bindings, lambda n: n.args[0], alo, ahi)
        bb = self._operand_mux(out, base + "_b", u.bindings, lambda n: n.args[1], blo, bhi)
        if u.kind == "mul":
            corners = [x * y for x in (alo, ahi) for y in (blo, bhi)]
            w = signed_width(min(corners), max(corners))
            p = self.namer.fresh(base + "_p")
            out.append(f"wire signed [{w - 1}:0] {p} = {a} * {bb};" + srcmap.note(p, merge_src(*(n.src for n in ns))))
            self.unit_out[(u.cls, u.index)] = {"p": p}
        else:
            fa = Node(-(2 * len(self.unit_out) + 2), "unit_operand", [], alo, ahi, {})
            fb = Node(-(2 * len(self.unit_out) + 3), "unit_operand", [], blo, bhi, {})
            self.names[fa.id], self.names[fb.id] = a, bb
            dlo = min(n.attrs["blo"] for n in ns)
            dhi = max(n.attrs["bhi"] for n in ns)
            fake = Node(-(2 * len(self.unit_out) + 1000001), "floordiv", [fa, fb], 0, 0, {"blo": dlo, "bhi": dhi})
            q, qt, r, rt = self._divider(fake, out)
            self.unit_out[(u.cls, u.index)] = {"q": (q, qt.signed), "r": (r, rt.signed)}
        return out

    # -- multi-cycle units ------------------------------------------------------------
    def _fake(self, name, lo, hi):
        """A pseudo node standing for a unit's operand wire (so the datapath helpers can use it)."""
        self._fake_id = getattr(self, "_fake_id", -10) - 1
        n = Node(self._fake_id, "unit_operand", [], lo, hi, {})
        self.names[n.id] = name
        return n

    def emit_mc_unit(self, u: Unit) -> list[str]:
        """A unit that takes several cycles per operation. In the first state of an operation it
        takes the (state-multiplexed) operands; its state registers carry the work from cycle to
        cycle; its result is valid in the operation's last state. Every operation of the unit
        lasts u.mc["L"] consecutive FSM states (the scheduler reserves them)."""
        if u.kind == "fop":
            return self._fop_unit(u)
        geo, out = u.mc, []
        base = self.namer.fresh(f"{u.cls}{u.index}")
        firsts = [s for s, _ in u.bindings]
        kind = "multiplier" if u.kind == "mul" else "divider"
        out.append(f"// multi-cycle {kind} {u.index} ({geo['L']} cycles, {geo['what']}): starts in "
                   + ", ".join(firsts))
        if _registered_mul(u):
            self._mc_mul_core(u, out, base)
            return out
        first = self._wire(out, base + "_first", 1, False, _in_states(firsts))
        if u.kind == "div":
            self._mc_div(u, out, base, first)
        else:
            self._mc_mul(u, out, base, first)
        return out

    def _fop_unit(self, u: Unit) -> list[str]:
        """A shared float unit: an instance of the operation's pipelined soft-float module (siliconize.pipeline), its
        operands multiplexed by the FSM state. It advances every cycle; the result of an operation that took its
        operands in state s is valid in the cycle L - 1 after s (the scheduler reads it there)."""
        from .pipeline import pipe_module

        geo, out = u.mc, []
        plan = geo["plan"]
        em = plan._emitter
        base = self.namer.fresh(f"{u.cls}{u.index}")
        out.append(f"// shared float unit {u.cls[4:]} {u.index} ({geo['L']} cycles, {geo['what']}): operands taken in "
                   + ", ".join(s for s, _ in u.bindings))
        lines, module, enable = pipe_module(plan, f"{self.g.name}_{u.cls}_pipe")
        self.fop_modules.setdefault(u.cls, lines)
        conns = [".clk(clk)", f".{enable}(1'b1)"]
        ns = [n for _, n in u.bindings]
        for i, port in enumerate(em.in_names):
            wire = self._operand_mux(out, f"{base}_a{i}", u.bindings, lambda n, i=i: n.args[i],
                                     min(n.args[i].lo for n in ns), max(n.args[i].hi for n in ns))
            conns.append(f".{port}({wire})")
        t = plan.graph.outputs[0][2]
        res = self.namer.fresh(base + "_r")
        out.append(f"wire {decl(t)} {res};")
        conns.append(f".{em.out_names[0]}({res})")
        out.append(f"{module} {base} ({', '.join(conns)});")
        self.unit_out[(u.cls, u.index)] = {"f": (res, t.signed)}
        return out

    def _reg(self, out, hint, width, signed):
        name = self.namer.fresh(hint)
        out.append(f"reg {'signed ' if signed else ''}[{width - 1}:0] {name};")
        return name

    def _mc_div(self, u, out, base, first):
        geo = u.mc
        k, W = geo["k"], geo["W"]
        a = self._operand_mux(out, base + "_a", u.bindings, lambda n: n.args[0], geo["alo"], geo["ahi"])
        b = self._operand_mux(out, base + "_b", u.bindings, lambda n: n.args[1], geo["blo"], geo["bhi"])
        asg, am, wa = self._magnitude(out, f"{base}_am", self._fake(a, geo["alo"], geo["ahi"]), geo["alo"], geo["ahi"])
        bsg, bm, m = self._magnitude(out, f"{base}_bm", self._fake(b, geo["blo"], geo["bhi"]), geo["dlo"], geo["dhi"])
        r_q = self._reg(out, base + "_r_q", m, False)
        aq_q = self._reg(out, base + "_aq_q", W, False)
        bm_q = self._reg(out, base + "_bm_q", m, False)
        pad = am if W == wa else self._wire(out, base + "_apad", W, False, f"{{{W - wa}'d0, {am}}}")
        if geo["reg"]:      # the first cycle only registers the operands; every step runs from registers
            src, prev, bmx = aq_q, r_q, bm_q
        else:
            src = self._wire(out, base + "_src", W, False, f"{first} ? {pad} : {aq_q}")
            prev = self._wire(out, base + "_rin", m, False, f"{first} ? {m}'d0 : {r_q}")
            bmx = self._wire(out, base + "_bmx", m, False, f"{first} ? {bm} : {bm_q}")
        qbits = []
        for j in range(k):
            bit = self._slice(src, W, W - 1 - j, W - 1 - j)
            prev, ge = self._div_step(out, base, j, "s", f"{{{prev}, {bit}}}", bmx, m)
            qbits.append(ge)
        rest = [self._slice(src, W, W - k - 1, 0)] if W > k else []
        aq_next = self._wire(out, base + "_aqn", W, False, "{" + ", ".join(rest + qbits) + "}")
        regs = [f"{r_q} <= {prev};", f"{aq_q} <= {aq_next};"]
        held = [f"{bm_q} <= {bm};"]
        signs = []
        for sg, hint in ((asg, "_sa_q"), (bsg, "_sb_q")):
            if sg in (None, "1'b1"):
                signs.append(sg)
            else:
                r = self._reg(out, base + hint, 1, False)
                held.append(f"{r} <= {sg};")
                signs.append(r)
        out.append("always @(posedge clk) begin")
        if geo["reg"]:
            regs = [f"{aq_q} <= {pad};", f"{r_q} <= {m}'d0;"]
            out.append(f"    if ({first}) begin")
            out += ["        " + x for x in regs + held]
            out.append("    end else begin")
            out += ["        " + x for x in [f"{r_q} <= {prev};", f"{aq_q} <= {aq_next};"]]
            out.append("    end")
        else:
            out += ["    " + x for x in regs]
            out.append(f"    if ({first}) begin")
            out += ["        " + x for x in held]
            out.append("    end")
        out.append("end")
        # floor correction (as the one-cycle array divider) on the final quotient / remainder
        sa, sb = signs
        if geo["fix"]:  # the last cycle corrects the quotient / remainder registered by the last step
            qu = self._wire(out, base + "_qu", wa, False, self._slice(aq_q, W, wa - 1, 0))
            ru = r_q
        else:
            qu = self._wire(out, base + "_qu", wa, False, self._slice(aq_next, W, wa - 1, 0))
            ru = prev
        qt = type_for_range(*div_range(geo["alo"], geo["ahi"], geo["dlo"], geo["dhi"]))
        rt = type_for_range(*mod_range(geo["alo"], geo["ahi"], geo["dlo"], geo["dhi"]))
        q, r = self._floor_correct(out, base, qu, ru, bm_q, m, sa, sb, qt, rt, "rem")
        self.unit_out[(u.cls, u.index)] = {"q": (q, qt.signed), "r": (r, rt.signed)}

    def _mc_mul_core(self, u, out, base):
        """A multiplier whose first cycle only registers its operands (`reg`): its registers, chunk products and result,
        all from registers (so another operation's result may be its operand in the same state); `_mc_mul_inputs` emits
        the operand multiplexers and the registers' updates after the values they read."""
        geo = u.mc
        c, W = geo["c"], geo["W"]
        wo, wp = geo["wo"], geo["wp"]
        r = {k: self._reg(out, f"{base}_{k}", w, sg) for k, w, sg in
             (("ar_q", W, False), ("b_q", wo, True), ("pp_q", c + 1 + wo, True), ("acc_q", wp, True), ("f1_q", 1, False),
              ("f0_q", 1, False))}
        # the chunk multiplies start from registers in the cycle after the first: `f0_q` marks that one (the signed top chunk)
        top = self._slice(r["ar_q"], W, W - 1, W - c)
        ch = self._wire(out, base + "_ch", c + 1, True, f"{r['f0_q']} ? $signed({top}) : $signed({{1'b0, {top}}})")
        r["pp"] = self._wire(out, base + "_pp", c + 1 + wo, True, f"{ch} * {r['b_q']}")
        r["p"] = self._wire(out, base + "_p", wp, True, f"{r['f1_q']} ? {r['pp_q']} : ({r['acc_q']} <<< {c}) + {r['pp_q']}")
        self.unit_out[(u.cls, u.index)] = {"p": r["p"], "base": base, "regs": r}

    def _mc_mul_inputs(self, u) -> list[str]:
        geo, out = u.mc, []
        c, W, i = geo["c"], geo["W"], geo["arg"]
        base, r = self.unit_out[(u.cls, u.index)]["base"], self.unit_out[(u.cls, u.index)]["regs"]
        first = self._wire(out, base + "_first", 1, False, _in_states([s for s, _ in u.bindings]))
        a = self._operand_mux(out, base + "_a", u.bindings, lambda n: n.args[i], geo["alo"], geo["ahi"])
        o = self._operand_mux(out, base + "_b", u.bindings, lambda n: n.args[1 - i], geo["olo"], geo["ohi"])
        apad = self._wire(out, base + "_apad", W, True, a)   # sign extension by assignment context
        out.append("always @(posedge clk) begin")
        out.append(f"    {r['pp_q']} <= {r['pp']};")
        out.append(f"    {r['acc_q']} <= {r['p']};")
        out.append(f"    {r['f0_q']} <= {first};")
        out.append(f"    {r['f1_q']} <= {r['f0_q']};")
        out.append(f"    {r['ar_q']} <= {first} ? {apad} : {{{self._slice(r['ar_q'], W, W - c - 1, 0)}, {c}'d0}};")
        out.append(f"    if ({first}) {r['b_q']} <= {o};")
        out.append("end")
        return out

    def _mc_mul(self, u, out, base, first):
        """a * b = sum over chunks of a (most significant first, the top chunk signed, the others
        unsigned) of chunk * b, accumulated as acc = (acc << c) + chunk * b. Cycle j multiplies chunk j
        (registered product) while the product of chunk j - 1 is accumulated; the result is the
        accumulator's next value in the operation's last cycle."""
        geo = u.mc
        c, W, i = geo["c"], geo["W"], geo["arg"]
        wo, wp = geo["wo"], geo["wp"]
        a = self._operand_mux(out, base + "_a", u.bindings, lambda n: n.args[i], geo["alo"], geo["ahi"])
        o = self._operand_mux(out, base + "_b", u.bindings, lambda n: n.args[1 - i], geo["olo"], geo["ohi"])
        apad = self._wire(out, base + "_apad", W, True, a)   # sign extension by assignment context
        ar_q = self._reg(out, base + "_ar_q", W, False)
        o_q = self._reg(out, base + "_b_q", wo, True)
        pp_q = self._reg(out, base + "_pp_q", c + 1 + wo, True)
        acc_q = self._reg(out, base + "_acc_q", wp, True)
        f1_q = self._reg(out, base + "_f1_q", 1, False)     # the previous cycle took the operands
        src = self._wire(out, base + "_src", W, False, f"{first} ? {apad} : {ar_q}")
        top = self._slice(src, W, W - 1, W - c)
        ch = self._wire(out, base + "_ch", c + 1, True, f"{first} ? $signed({top}) : $signed({{1'b0, {top}}})")
        ox = self._wire(out, base + "_bx", wo, True, f"{first} ? {o} : {o_q}")
        pp = self._wire(out, base + "_pp", c + 1 + wo, True, f"{ch} * {ox}")
        accn = self._wire(out, base + "_p", wp, True, f"{f1_q} ? {pp_q} : ({acc_q} <<< {c}) + {pp_q}")
        out.append("always @(posedge clk) begin")
        out.append(f"    {pp_q} <= {pp};")
        out.append(f"    {acc_q} <= {accn};")
        out.append(f"    {f1_q} <= {first};")
        out.append(f"    {ar_q} <= {{{self._slice(src, W, W - c - 1, 0)}, {c}'d0}};")
        out.append(f"    if ({first}) {o_q} <= {o};")
        out.append("end")
        self.unit_out[(u.cls, u.index)] = {"p": accn}

    def emit_bound(self, n: Node) -> list[str]:
        u = self.unit_of[n.id]
        o = self.unit_out[(u.cls, u.index)]
        if u.kind == "mul":
            src = o["p"]
        elif u.kind == "fop":
            src = self._wsop(*o["f"])
        else:
            name, signed = o["q"] if n.op == "floordiv" else o["r"]
            src = self._wsop(name, signed)
        return [f"wire {self._decl(n)} {self.names[n.id]} = {src};  // {n.type} in [{n.lo}, {n.hi}], unit {u.cls}{u.index}"
                + self.note(self.names[n.id], n)]

    # -- sequential logic -----------------------------------------------------------
    def _next_block(self, b: Block) -> Block | None:
        i = self.g.blocks.index(b)
        return self.g.blocks[i + 1] if i + 1 < len(self.g.blocks) else None

    def _write_enable(self, n: Node) -> str:
        """A RAM write's enable; in a pipelined loop only while an iteration is in the write's stage."""
        c = self.cond(n.args[2])
        v = self.wr_gate.get(n.id)
        return c if v is None else f"({v} && {c})"

    def _leave(self, b: Block, control: bool, ind: str) -> list[str]:
        """Leave block b: finish with a result, or enter the next loop."""
        nb = self._next_block(b)
        if control:
            finish = [f"{ind}state     <= S_IDLE;", f"{ind}out_valid <= 1'b1;"]
            go = [f"{ind}state <= {nb.states[0]};"] if b.init is not None else []
            if go and nb.II is not None:    # a pipelined loop starts with its first iteration in stage 0
                go += [f"{ind}{v} <= 1'b{int(s == 0)};" for s, v in enumerate(self.valid[nb.stage])]
        else:
            finish = [f"{ind}{name} <= {self.sop(n)};" + self.note(name, n)
                      for name, n in zip(self.out_names, b.outputs or [])]
            regs = self.g.stages[nb.stage].regs if b.init is not None else []
            go = [f"{ind}{self.names[r.id]} <= {self.sop(v)};" + self.note(self.names[r.id], v, r)
                  for r, v in zip(regs, b.init or [])]
        if b.ret.is_const:
            return finish if b.ret.attrs["value"] else go
        inner = "    "
        return ([f"{ind}if ({self.cond(b.ret)}) begin"] + [inner + x for x in finish] + [f"{ind}end else begin"]
                + [inner + x for x in go] + [f"{ind}end"])

    def _phase_body(self, b: Block, p: int, control: bool, ind: str) -> list[str]:
        out = []
        if not control:
            out += [f"{ind}{self.names[r.id]} <= {self.wsrc(v)};" + self.note(self.names[r.id], v, r)
                    for r, v in b.writes[p]]
        if p == b.D:  # end of a loop iteration
            stay = self.cond(b.stay)
            if control:
                again = [f"{ind}    state <= {b.states[0]};"] if len(b.states) > 1 else []
            else:
                regs = self.g.stages[b.stage].regs
                again = [f"{ind}    {self.names[r.id]} <= {self.sop(nx)};" + self.note(self.names[r.id], nx, r)
                         for r, nx in zip(regs, b.next) if nx is not r]
            if b.X > b.D:
                leave = [f"{ind}    state <= {b.state_at(p + 1)};"] if control else []
            else:
                leave = self._leave(b, control, ind + "    ")
            if not control:     # a register the exit reads loads its last value on leaving
                regs = self.g.stages[b.stage].regs
                leave = [f"{ind}    if ({self.cond(c)}) {self.names[regs[i].id]} <= {self.sop(b.next[i])};"
                         + self.note(self.names[regs[i].id], b.next[i], regs[i]) for i, c in b.commit] + leave
            if again or leave:
                out.append(f"{ind}if ({stay}) begin")
                out += again
                out.append(f"{ind}end else begin")
                out += leave
                out.append(f"{ind}end")
        elif p == b.X:
            out += self._leave(b, control, ind)
        elif control:
            out.append(f"{ind}state <= {b.state_at(p + 1)};")
        return out

    def _kernel_body(self, b: Block, q: int, control: bool, ind: str) -> list[str]:
        """Kernel state q of a pipelined loop: phase q + s * II of the iteration in each stage s. Phase registers
        are written in every pass (a stage without an iteration writes values nobody reads); loop registers only
        for an iteration in flight that continues (or loads its value on leaving). After phase II - 1 the
        iterations move one stage on and a new one enters stage 0 if the newest said `stay`. The loop is left
        when only the last stage holds an iteration (the last one: none came after it) and it ends its phase D."""
        II, D, v = b.II, b.D, self.valid[b.stage]
        done = f"{v[-1]} && !({' || '.join(v[:-1])})"
        exiting = q == D % II
        out = []
        if control:
            step = [f"state <= {b.states[(q + 1) % II]};"] if II > 1 else []
            if q == II - 1:
                step.append(f"{v[0]} <= {v[0]} && {self.cond(b.stay)};")
                step += [f"{v[s]} <= {v[s - 1]};" for s in range(1, len(v))]
            if not exiting:
                return [ind + x for x in step]
            leave = [f"{ind}    state <= {b.state_at(D + 1)};"] if b.X > D else self._leave(b, True, ind + "    ")
            return ([f"{ind}if ({done}) begin"] + leave + [f"{ind}end else begin"] + [f"{ind}    {x}" for x in step]
                    + [f"{ind}end"])
        for t in range(q, D + 1, II):
            out += [f"{ind}{self.names[r.id]} <= {self.wsrc(x)};" + self.note(self.names[r.id], x, r)
                    for r, x in b.writes[t]]
        regs = self.g.stages[b.stage].regs
        for w, i, nx, stay, cm in b.loop_writes:
            if w % II == q:
                gate = self.cond(stay) if cm is None else f"{self.cond(stay)} || {self.cond(cm)}"
                out.append(f"{ind}if ({v[w // II]} && ({gate})) {self.names[regs[i].id]} <= {self.sop(nx)};"
                           + self.note(self.names[regs[i].id], nx, regs[i]))
        if exiting and b.X == D:
            out += [f"{ind}if ({done}) begin"] + self._leave(b, False, ind + "    ") + [f"{ind}end"]
        return out

    def emit_always(self) -> list[str]:
        g = self.g
        L = ["    always @(posedge clk) begin", "        if (rst) begin", "            state     <= S_IDLE;",
             "            out_valid <= 1'b0;", "        end else begin",
             "            if (out_ready) out_valid <= 1'b0;  // the result is taken",
             "            case (state)"]
        for control in (True, False):
            ind = " " * (16 if control else 12)
            if not control:
                L += ["    always @(posedge clk) begin", "        case (state)"]
            for b in g.blocks:
                for p, s in enumerate(b.states):
                    if b.II is None:
                        body = self._phase_body(b, p, control, ind + "    ")
                    elif p < b.II:
                        body = self._kernel_body(b, p, control, ind + "    ")
                    else:    # the exit phases of a pipelined loop
                        body = self._phase_body(b, b.D + 1 + p - b.II, control, ind + "    ")
                    gate = "if (in_valid && in_ready) " if (b.kind == "idle" and p == 0) else ""
                    if not body:
                        continue
                    L.append(f"{ind}{s}: {gate}begin")
                    L += body
                    L.append(f"{ind}end")
            if control:
                L += [f"{ind}default: state <= S_IDLE;", "            endcase", "        end", "    end", ""]
            else:
                L += [f"{ind}default: begin end", "        endcase", "    end"]
        return L

    # -- lanes ---------------------------------------------------------------------
    def emit_lanes(self) -> list[str]:
        g = self.g
        n_l = g.lanes
        pw = max(1, (n_l - 1).bit_length())
        outs = list(zip(self.out_names, [t for _, _, t in g.outputs]))
        nm = Namer(set(self.in_names) | set(self.out_names) | RESERVED_PORTS)
        in_sel, out_sel, adv = nm.fresh("in_sel"), nm.fresh("out_sel"), nm.fresh("advance")
        L = [f"// {n_l} lanes of `{self.core}`: inputs go to the lanes round robin, results are collected in the",
             "// same order (so they leave in input order). A lane takes a new input only after its result was",
             "// collected. While a result waits for out_ready the collector stops, finished lanes keep their",
             "// results (pending) and take no new input, so back-pressure reaches in_ready.",
             "/* verilator lint_off UNUSEDSIGNAL */"]
        L += self._ports(g.module)
        L.append(f"    reg [{pw - 1}:0] {in_sel};")
        L.append(f"    reg [{pw - 1}:0] {out_sel};")
        L.append(f"    wire {adv} = !out_valid || out_ready;  // the output register is free (or freed now)")
        lane = []
        for i in range(n_l):
            d = {k: nm.fresh(f"lane{i}_{k}") for k in ("valid", "ready", "done", "pending", "free")}
            d["res"] = [nm.fresh(f"lane{i}_{o}") for o, _ in outs]
            d["hold"] = [nm.fresh(f"lane{i}_{o}_hold") for o, _ in outs]
            lane.append(d)
            L.append(f"    wire {d['ready']}, {d['done']};")
            L.append(f"    reg  {d['pending']};")
            for (o, t), r, h in zip(outs, d["res"], d["hold"]):
                L.append(f"    wire {decl(t)} {r};")
                L.append(f"    reg  {decl(t)} {h};")
            L.append(f"    wire {d['free']} = {d['ready']} && !{d['pending']} && !{d['done']};")
            # The lane's own in_ready is left out of its in_valid (the lane only takes an input when ready
            # anyway): XST 14.7 folds `in_valid && in_ready` inside the lane into a LUT whose output feeds its
            # own input (Xst:2170 "combinatorial loop" on lane<i>_valid) and the lanes never take an input
            # (chain, 2 lanes, a multi-cycle multiplier; docs/PORTABILITY.md).
            L.append(f"    wire {d['valid']} = in_valid && ({in_sel} == {pw}'d{i}) && !{d['pending']} && !{d['done']};")
            conns = [".clk(clk)", ".rst(rst)", f".in_valid({d['valid']})", f".in_ready({d['ready']})"]
            conns += [f".{a}({a})" for a in self.in_names] + [f".out_valid({d['done']})", ".out_ready(1'b1)"]
            conns += [f".{o}({r})" for (o, _), r in zip(outs, d["res"])]
            L.append(f"    {self.core} u_lane{i} ({', '.join(conns)});")
        ready = lane[-1]["free"]
        for i in reversed(range(n_l - 1)):
            ready = f"({in_sel} == {pw}'d{i}) ? {lane[i]['free']} : {ready}"
        L.append(f"    assign in_ready = {ready};")
        L.append("")

        def wrap(sel):
            return f"({sel} == {pw}'d{n_l - 1}) ? {pw}'d0 : {sel} + {pw}'d1"

        L.append("    always @(posedge clk) begin")
        L.append("        if (rst) begin")
        L.append(f"            {in_sel} <= {pw}'d0;")
        L.append(f"            {out_sel} <= {pw}'d0;")
        L.append("            out_valid <= 1'b0;")
        for d in lane:
            L.append(f"            {d['pending']} <= 1'b0;")
        L.append("        end else begin")
        L.append(f"            if ({adv}) out_valid <= 1'b0;")
        L.append(f"            if (in_valid && in_ready) {in_sel} <= {wrap(in_sel)};")
        for i, d in enumerate(lane):
            L.append(f"            if ({d['done']} && !({adv} && {out_sel} == {pw}'d{i} && !{d['pending']})) "
                     f"{d['pending']} <= 1'b1;")
        L.append(f"            if ({adv}) case (" + out_sel + ")")
        for i, d in enumerate(lane):
            L.append(f"                {pw}'d{i}: if ({d['pending']} || {d['done']}) begin")
            L.append("                    out_valid <= 1'b1;")
            L.append(f"                    {out_sel} <= {wrap(out_sel)};")
            L.append(f"                    if ({d['pending']}) {d['pending']} <= 1'b0;")
            L.append("                end")
        L.append("                default: begin end")
        L.append("            endcase")
        L.append("        end")
        L.append("    end")
        L.append("")
        L.append("    // result and hold registers (no reset needed: only read while valid)")
        L.append("    always @(posedge clk) begin")
        for d in lane:
            for r, h in zip(d["res"], d["hold"]):
                L.append(f"        if ({d['done']}) {h} <= {r};")
        L.append(f"        if ({adv}) case ({out_sel})")
        for i, d in enumerate(lane):
            L.append(f"            {pw}'d{i}: begin")
            for (o, _), r, h in zip(outs, d["res"], d["hold"]):
                L.append(f"                {o} <= {d['pending']} ? {h} : {r};")
            L.append("            end")
        L.append("            default: begin end")
        L.append("        endcase")
        L.append("    end")
        L.append("endmodule")
        L.append("/* verilator lint_on UNUSEDSIGNAL */")
        return L
