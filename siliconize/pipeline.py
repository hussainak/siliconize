# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""Automatic pipelining of combinational designs to a target clock.

``pipeline(graph, clock_mhz=50, family="spartan6")`` cuts the datapath into stages so that every
stage's estimated delay (siliconize.timing) plus the register overhead and a safety margin fits the
clock period, and emits Verilog with pipeline registers at the cuts.

What is scheduled.  Not IR nodes but the *signals the emitter writes*: one per IR operation, plus
the internal signals of the operations that the emitter expands into several wires. That is how
long operations are split internally:

* run-time division / modulo (``//``, ``%`` by a variable): the restoring array divider is one
  subtract + select per quotient bit, so registers can go between any two quotient bits;
* division by a constant: the reciprocal multiply, the quotient correction and the remainder;
* ``x ** k``: each multiply of the square-and-multiply chain;
* everything else (one adder, comparator, multiplier, mux, ROM ``sel``, barrel shifter) is a
  single signal: it can only be registered before or after. A multiplier wider than the device's
  DSP block is implemented by the vendor tool as several DSPs plus adders inside that one signal;
  it is *not* split (see docs/TIMING.md for its measured delay).

Scheduling.  As-soon-as-possible with the stage budget gives the minimum latency. Then a
retiming-style pass moves single signals one stage earlier or later wherever that keeps every
stage within budget and reduces the number of register bits (a wide value computed late, or a
narrow result registered instead of its wide operands).

Semantics.  Pipelining only inserts registers on wires: every output is the same function of the
inputs of the same transaction, delivered ``latency`` cycles after it is accepted. The top-level
contract (verilog.py) is unchanged: one result per cycle, in order, and ``out_valid`` is
``in_valid`` delayed by the latency.  Output back-pressure stalls the whole pipeline: every
pipeline register (and the valid bits that follow the data) has one global enable,
``!out_valid || out_ready``, which is also ``in_ready``. So while a result waits for
``out_ready`` nothing moves and nothing is lost or duplicated; with ``out_ready`` tied high the
enable is constant 1 (``in_ready`` = 1: the timing without back-pressure). A design that fits in
one stage is emitted exactly like the unpipelined design (latency 1).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from . import __version__, srcmap, timing
from .ir import M2_OPS, Graph, Node
from .types import ceil_div
from .verilog import Namer, VerilogEmitter, decl

DEFAULT_MARGIN = 0.10      # fraction of the period kept free for model error and routing variance (docs/TIMING.md)
_IDENT = re.compile(r"(?<![\w'$])([A-Za-z_][A-Za-z0-9_]*)")


def parse_clock(text: str | float | int) -> float:
    """'50MHz', '50 mhz', '50', '20ns', 50e6 -> MHz."""
    if isinstance(text, (int, float)):
        v = float(text)
        return v / 1e6 if v > 1e5 else v
    s = str(text).strip().lower().replace(" ", "")
    m = re.fullmatch(r"([\d.]+(?:e[+-]?\d+)?)(mhz|khz|ghz|hz|ns|us)?", s)
    if not m:
        raise ValueError(f"cannot parse clock {text!r} (examples: 50MHz, 100mhz, 20ns)")
    v, unit = float(m.group(1)), m.group(2) or "mhz"
    mhz = {"mhz": v, "khz": v / 1e3, "ghz": v * 1e3, "hz": v / 1e6, "ns": 1e3 / v, "us": 1.0 / v}[unit]
    if mhz <= 0:
        raise ValueError(f"clock must be positive, got {text!r}")
    return mhz


@dataclass
class _Sig:
    """One emitted signal (or an input port): its declaration, statement and delay."""
    name: str
    width: int
    signed: bool
    lines: list[str]          # Verilog statement(s) defining it ([] for input ports)
    delay: float
    deps: list[str] = field(default_factory=list)
    is_input: bool = False
    fresh: float | None = None    # delay when none of `chain` is in the same stage (adders: full carry)
    chain: list[str] = field(default_factory=list)  # operands whose carry chains overlap with ours
    merge: list[str] = field(default_factory=list)  # add/sub operands of a product, see `start`
    src: tuple = ()               # source references of the IR node it implements (siliconize.srcmap)

    def start(self, stage: dict, arr: dict, k: int) -> float:
        """When the operands are ready in stage `k`: the latest arrival of those computed in `k`. An add/sub
        feeding a product in the stage right after it is folded by the vendor tool into the DSP's pre-adder
        *together with the pipeline register between them* (XST: "registers also absorbed by the MAC with
        pre-adder"), so the adder's whole path continues into the product: ISE timed such a path at 20.1 ns on
        iris_keras where the stages were planned at 17.8 ns. (The register minimiser's partial table holds two
        stages: a merge operand two stages back counts as 0 there; `_arrivals` has every signal.)"""
        return max([arr[d] for d in self.deps if stage[d] == k] +
                   [arr.get(d, 0.0) for d in self.merge if stage.get(d) == k - 1], default=0.0)

    def delay_in(self, stage: dict, k: int) -> float:
        if self.fresh is None or any(stage[c] == k for c in self.chain):
            return self.delay
        return self.fresh


class _Collector(VerilogEmitter):
    """The ordinary emitter, recording every signal it writes with its delay."""

    def __init__(self, graph: Graph, source: str, fam: timing.Family, split_above: float | None = None):
        super().__init__(graph, source)
        self.fam = fam
        self.split_above = split_above
        self._sub: dict[str, _Sig] = {}
        self.split_notes: list[str] = []
        self._fan = timing.fanouts(graph)
        self._src = ()                # of the node being emitted (its internal signals implement it too)

    def _wire(self, out, hint, width, signed, expr, cost=None):
        name = super()._wire(out, hint, width, signed, expr, cost)
        self._sub[out[-1]] = _Sig(name, width, signed, [out[-1]], timing.wire_delay(cost, self.fam), src=self._src)
        return name

    # -- wide multipliers: DSP-sized partial products -----------------------------------------
    def _chunks(self, node: Node):
        """Split `node`'s value into DSP-operand-sized pieces: [(signed operand expr, lo, hi, shift)].
        x = sum(piece_i << shift_i), every piece but the top one an unsigned bit field, the top
        one signed if x is (two's complement); each piece is declared as its own exact-width wire."""
        k = self.fam.dsp_width - 1
        w, signed, name = node.width, node.type.signed, self.names[node.id]
        n = max(1, ceil_div(w, k))
        if n > 1 and w - (n - 1) * k == 1 and signed:  # avoid a 1-bit signed top piece
            n -= 1
        pieces, out = [], []
        for i in range(n):
            lsb, msb = i * k, (w - 1 if i == n - 1 else i * k + k - 1)
            top = i == n - 1
            pw = msb - lsb + 1
            psigned = signed and top
            if psigned:
                lo, hi = -(1 << (pw - 1)), (1 << (pw - 1)) - 1
            else:
                lo, hi = 0, (1 << pw) - 1
            if n == 1:
                return [(self.sop(node), node.lo, node.hi, 0)], []
            wname = self.namer.fresh(f"{name}_c{i}")
            out.append(_Sig(wname, pw, psigned,
                            [f"wire {'signed ' if psigned else ''}[{pw - 1}:0] {wname} = {self._slice(name, w, msb, lsb)};"],
                            0.0, src=self._src))
            pieces.append((self._wsop(wname, psigned), lo, hi, lsb))
        return pieces, out

    def _split_mul(self, n: Node) -> list[_Sig]:
        from .types import type_for_range

        a, b = n.args
        name = self.names[n.id]
        pa, sa = self._chunks(a)
        pb, sb = self._chunks(b) if b is not a else (pa, [])
        sigs = sa + sb
        terms = []  # (signed expr, lo, hi)
        for i, (ea, alo, ahi, ka) in enumerate(pa):
            for j, (eb, blo, bhi, kb) in enumerate(pb):
                corners = [x * y for x in (alo, ahi) for y in (blo, bhi)]
                lo, hi = min(corners), max(corners)
                t = type_for_range(lo, hi)
                pname = self.namer.fresh(f"{name}_pp{i}{j}")
                ta, tb = type_for_range(alo, ahi), type_for_range(blo, bhi)
                sigs.append(_Sig(pname, t.width, t.signed,
                                 [f"wire {decl(t)} {pname} = {ea} * {eb};  // partial product, << {ka + kb}"
                                  + self.note(pname, n)],
                                 timing.mul_delay(ta.width + (not ta.signed), tb.width + (not tb.signed), self.fam),
                                 src=n.src))
                sh = ka + kb
                terms.append((self._wsop(pname, t.signed) + (f" <<< {sh}" if sh else ""), lo << sh, hi << sh))
        level = 0
        while len(terms) > 1:  # balanced adder tree, one signal per adder
            nxt = []
            for i in range(0, len(terms) - 1, 2):
                (e1, l1, h1), (e2, l2, h2) = terms[i], terms[i + 1]
                t = type_for_range(l1 + l2, h1 + h2)
                sname = self.namer.fresh(f"{name}_ps{level}_{i // 2}")
                sigs.append(_Sig(sname, t.width, t.signed, [f"wire {decl(t)} {sname} = ({e1}) + ({e2});"
                                                            + self.note(sname, n)], self.fam.carry(t.width), src=n.src))
                nxt.append((self._wsop(sname, t.signed), l1 + l2, h1 + h2))
            if len(terms) % 2:
                nxt.append(terms[-1])
            terms, level = nxt, level + 1
        sigs.append(_Sig(name, n.width, n.type.signed,
                         [f"wire {decl(n.type)} {name} = {terms[0][0]};  // {n.type} in [{n.lo}, {n.hi}] "
                          f"({len(pa)}x{len(pb)} partial products)" + self.note(name, n)], 0.0, src=n.src))
        self.split_notes.append(f"`{name}` ({a.width}x{b.width}-bit multiply) split into {len(pa) * len(pb)} "
                                f"DSP-sized partial products")
        return sigs

    def signals(self) -> list[_Sig]:
        g = self.g
        sigs = [_Sig(name, n.attrs["type"].width, n.attrs["type"].signed, [], 0.0, is_input=True, src=n.src)
                for n, name in zip(g.inputs, self.in_names)]
        for n in self.live:
            if n.op in ("input", "const"):
                continue
            name = self.names[n.id]
            self._src = n.src
            if (n.op == "mul" and self.split_above is not None and not any(x.is_const for x in n.args)
                    and timing.op_delay(n, self.fam) > self.split_above):
                sigs += self._split_mul(n)
                continue
            if n.op in M2_OPS:
                own = []
                for line in self.emit_m2(n):
                    if line in self._sub:
                        sigs.append(self._sub.pop(line))
                    else:
                        own.append(line)
                # divider / power internals carry their own delays; the rest is one block
                d = 0.0 if n.op in ("floordiv", "mod", "pow") else timing.op_delay(n, self.fam, fanout=self._fan.get(n.id, 1))
                sigs.append(_Sig(name, n.width, n.type.signed, own, d, src=n.src))
            else:
                line = (f"wire {decl(n.type)} {name} = {self.expr(n)};  // {n.type} in [{n.lo}, {n.hi}]"
                        + self.note(name, n))
                sig = _Sig(name, n.width, n.type.signed, [line],
                           timing.op_delay(n, self.fam, fanout=self._fan.get(n.id, 1)), src=n.src)
                lut_net = timing.family(self.fam).lut_to_carry > 0     # (else a mux operand costs nothing extra)
                fresh = timing.op_delay(n, self.fam, chained=False, fanout=self._fan.get(n.id, 1))
                if fresh != sig.delay:
                    sig.fresh = fresh
                    sig.chain = [self.names[a.id] for a in n.args if not a.is_const and (timing.is_carry_source(a) or (lut_net and timing.is_lut_source(a)))]
                if n.op == "mul":
                    sig.merge = [self.names[timing.through_wiring(a).id] for a in n.args
                                 if timing.through_wiring(a).op in ("add", "sub")]
                sigs.append(sig)
        known = {s.name for s in sigs}
        for s in sigs:
            found = []
            for line in s.lines:
                for tok in _IDENT.findall(line.split("//")[0]):
                    if tok in known and tok != s.name and tok not in found:
                        found.append(tok)
            s.deps = found
        return sigs


@dataclass
class Plan:
    """A pipeline schedule for one design (see :func:`pipeline`)."""
    graph: Graph
    source: str
    family: str
    clock_mhz: float
    budget: float                  # ns of logic allowed per stage
    latency: int                   # cycles from accepted input to out_valid
    stage_delays: list[float]      # estimated logic delay per stage (ns)
    reg_bits: int                  # pipeline register bits added (excluding the output registers)
    notes: list[str] = field(default_factory=list)
    _sigs: list = field(default_factory=list, repr=False)
    _stage: dict = field(default_factory=dict, repr=False)
    _emitter: object = field(default=None, repr=False)

    @property
    def est_period(self) -> float:
        """Estimated minimum clock period (ns): slowest stage + register overhead."""
        return max(self.stage_delays, default=0.0) + timing.family(self.family).reg_overhead

    @property
    def fmax_mhz(self) -> float:
        return 1000.0 / self.est_period if self.est_period > 0 else float("inf")

    @property
    def meets(self) -> bool:
        return self.est_period <= 1000.0 / self.clock_mhz

    @property
    def warnings(self) -> list[str]:
        """A timing warning when the estimate misses the clock (the CLI prints it; --strict fails)."""
        if self.meets:
            return []
        return [f"timing: estimated {self.est_period:.1f} ns per stage exceeds the {1000.0 / self.clock_mhz:.2f} ns "
                f"period of {self.clock_mhz:g} MHz ({self.family} model, slowest stage "
                f"{max(self.stage_delays, default=0.0):.1f} ns of logic); the design will probably not meet the clock"]

    def summary(self) -> str:
        s = (f"pipelined for {self.clock_mhz:g} MHz ({self.family}): latency {self.latency} cycle(s), "
             f"{len(self.stage_delays)} stage(s), +{self.reg_bits} register bits, "
             f"estimated Fmax {self.fmax_mhz:.1f} MHz")
        return s

    @srcmap.emitter
    def verilog(self) -> str:
        if self.latency <= 1 or self._emitter is None:  # fits one stage, or an FSM design
            from .verilog import emit_verilog

            return emit_verilog(self.graph, self.source)
        return _emit(self)


def _arrivals(sigs, stage, input_delay):
    arr = {}
    for s in sigs:
        if s.is_input:
            arr[s.name] = input_delay
            continue
        st = stage[s.name]
        arr[s.name] = s.start(stage, arr, st) + s.delay_in(stage, st)
    return arr


def pipeline(graph: Graph, clock_mhz: float | str = 50.0, family: str = "spartan6", source: str = "",
             margin: float | None = None, input_delay: float | None = None, retime: bool = True,
             max_latency: int | None = None) -> Plan:
    """Schedule `graph` into pipeline stages for `clock_mhz` on `family`.

    `margin` is the fraction of the period kept free (default: the family's); `input_delay` (ns) is how late the input
    ports arrive after the clock edge (default: the family's `input_delay`, which covers the
    board wrapper's input FIFO read). `max_latency` caps the number of stages (then the clock may
    not be met; `Plan.meets` says so)."""
    clock_mhz = parse_clock(clock_mhz)
    fam = timing.family(family)
    if input_delay is None:
        input_delay = fam.input_delay
    period = 1000.0 / clock_mhz
    budget = period * (1.0 - fam.safety(margin)) - fam.reg_overhead
    notes: list[str] = []
    if getattr(graph, "stages", None):
        cp = timing.critical_path(graph, fam)
        notes.append("multi-cycle (FSM) design: not pipelined (use loop pipelining or lanes)")
        return Plan(graph, source, fam.name, clock_mhz, budget, getattr(graph, "max_latency", 1), [cp], 0, notes)
    if budget <= 0:
        raise ValueError(f"{clock_mhz:g} MHz leaves no time for logic on {fam.name} "
                         f"(register overhead {fam.reg_overhead} ns)")

    em = _Collector(graph, source, fam, split_above=budget)
    sigs = em.signals()
    notes += em.split_notes
    consumers: dict[str, list[str]] = {s.name: [] for s in sigs}
    for s in sigs:
        for d in s.deps:
            consumers[d].append(s.name)
    outs = [em.names[node.id] for _, node, _ in graph.outputs if not node.is_const]

    # 1. ASAP within the stage budget: minimum latency.
    stage, arr = {}, {}
    over = []
    for s in sigs:
        if s.is_input:
            stage[s.name], arr[s.name] = 0, input_delay
            continue
        st = max((stage[d] for d in s.deps), default=0)
        start = s.start(stage, arr, st)
        while start + s.delay_in(stage, st) > budget and start > 0:
            st += 1
            start = s.start(stage, arr, st)
        if max_latency is not None and st > max_latency - 1:
            st = max_latency - 1
            start = s.start(stage, arr, st)
        stage[s.name] = st
        arr[s.name] = start + s.delay_in(stage, st)
        if s.delay_in(stage, st) > budget:
            over.append(s)
    n_stages = max([stage[o] for o in outs] + [stage[s.name] for s in sigs] + [0]) + 1

    if n_stages > 1:
        # 2. Retiming-style register minimisation (single-signal moves that stay within budget).
        if retime:
            _minimise_registers(sigs, stage, consumers, outs, n_stages, budget, input_delay)
    arr = _arrivals(sigs, stage, input_delay)
    stage_delays = [0.0] * n_stages
    for s in sigs:
        k = stage[s.name]
        stage_delays[k] = max(stage_delays[k], arr[s.name])
    reg_bits = _reg_bits(sigs, stage, consumers, outs, n_stages) if n_stages > 1 else 0
    for s in over:
        notes.append(f"`{s.name}` alone takes ~{s.delay:.1f} ns (> {budget:.1f} ns per stage) and cannot be split")
    plan = Plan(graph, source, fam.name, clock_mhz, budget, n_stages, stage_delays, reg_bits, notes,
                sigs, stage, em)
    plan._consumers, plan._outs = consumers, outs
    return plan


def _maxuse(name, stage, consumers, outs, n_stages):
    m = max((stage[c] for c in consumers[name]), default=stage[name])
    return n_stages - 1 if name in outs else m


def _reg_bits(sigs, stage, consumers, outs, n_stages):
    return sum(s.width * (_maxuse(s.name, stage, consumers, outs, n_stages) - stage[s.name]) for s in sigs)


def _minimise_registers(sigs, stage, consumers, outs, n_stages, budget, input_delay, max_passes=20):
    order = [s for s in sigs if not s.is_input]
    by = {s.name: s for s in sigs}

    def stage_ok(k):
        arr = {}
        for s in sigs:
            sk = stage[s.name]
            if sk not in (k - 1, k):     # stage k-1 only for the arrivals that `_Sig.start` carries over
                continue
            if s.is_input:
                arr[s.name] = input_delay
                continue
            start = s.start(stage, arr, sk)
            arr[s.name] = start + s.delay_in(stage, sk)
            if sk == k and arr[s.name] > budget and start > 0:
                return False
        return True

    def stages_ok(*ks):      # a move changes its own stages and, through the carried-over arrivals, the next ones
        return all(stage_ok(j) for j in {x for k in ks for x in (k - 1, k, k + 1) if 0 <= x < n_stages})

    def cost_of(names):
        return sum(by[n].width * (_maxuse(n, stage, consumers, outs, n_stages) - stage[n]) for n in names)

    for _ in range(max_passes):
        improved = False
        for s in order:
            k = stage[s.name]
            for nk in (k + 1, k - 1):
                if not 0 <= nk < n_stages:
                    continue
                if any(stage[d] > nk for d in s.deps):
                    continue
                if any(stage[c] < nk for c in consumers[s.name]):
                    continue
                affected = [s.name] + [d for d in s.deps]
                before = cost_of(affected)
                stage[s.name] = nk
                after = cost_of(affected)
                if after < before and stages_ok(nk, k):
                    improved = True
                    break
                stage[s.name] = k
        if not improved:
            break


def pipe_module(plan: Plan, module: str | None = None) -> tuple[list[str], str, str]:
    """The pipelined datapath of `plan` as a module (`module`, default ``<graph name>_pipe``): (lines, module name,
    name of its enable port).  Ports: ``clk``, the enable (every register advances while it is 1), the graph's inputs
    and its outputs, which are valid ``plan.latency - 1`` clock edges after the inputs (the last stage's logic is
    combinational behind the registers).  The scheduler instantiates it as a shared float unit."""
    g, em, stage = plan.graph, plan._emitter, plan._stage
    module = module or f"{g.name}_pipe"
    cache = plan.__dict__.setdefault("_pipe", {})
    if module in cache:
        return cache[module]
    sigs, consumers, outs = plan._sigs, plan._consumers, plan._outs
    L = plan.latency
    # A plan is shared by every design that uses the same float unit (scheduling._float_pipeline is cached), so each
    # module takes its names from the emitter's names as they were after the datapath was emitted, not from a namer that
    # moved on with the modules of earlier designs (`advance_1`): the output must not depend on what was compiled before.
    namer = Namer(plan.__dict__.setdefault("_names", set(em.namer.used)))
    # copies[name][k] = the signal's name in stage k
    copies: dict[str, dict[int, str]] = {}
    for s in sigs:
        first, last = stage[s.name], _maxuse(s.name, stage, consumers, outs, L)
        copies[s.name] = {first: s.name}
        for k in range(first + 1, last + 1):
            copies[s.name][k] = namer.fresh(f"{s.name}_s{k}")

    def subst(text: str, k: int, own: str) -> str:
        code, sep, comment = text.partition("//")

        def rep(m):
            tok = m.group(1)
            if tok != own and tok in copies:
                return copies[tok][k]
            return tok
        return _IDENT.sub(rep, code) + sep + comment

    ce = namer.fresh("advance")
    ports = ["    input  wire clk", f"    input  wire {ce}"]
    ports += [f"    input  wire {decl(n.attrs['type'])} {name}" for n, name in zip(g.inputs, em.in_names)]
    ports += [f"    output wire {decl(t)} {name}" for (_, _, t), name in zip(g.outputs, em.out_names)]
    lines = [
        f"// Pipelined datapath of `{g.name}`: {L - 1} internal register stage(s) for {plan.clock_mhz:g} MHz "
        f"on {plan.family} (estimated Fmax {plan.fmax_mhz:.1f} MHz).",
        "// Widening is done by standard signed context extension on purpose (see VerilogEmitter).",
        "/* verilator lint_off UNUSEDSIGNAL */",
        "/* verilator lint_off WIDTHEXPAND */",
        "/* verilator lint_off WIDTHTRUNC */",
        f"module {module} (",
        *em._port_list(ports),
        ");",
    ]
    for k in range(L):
        body = [s for s in sigs if not s.is_input and stage[s.name] == k]
        lines.append(f"    // ---- stage {k}: ~{plan.stage_delays[k]:.1f} ns of logic ----")
        for s in body:
            for ln in s.lines:
                lines.append("    " + subst(ln, k, s.name))
        if k == L - 1:
            break
        regs = [(s, copies[s.name][k], copies[s.name][k + 1]) for s in sigs
                if k in copies[s.name] and k + 1 in copies[s.name]]
        if regs:
            lines.append(f"    // registers between stage {k} and stage {k + 1}")
            for s, _, dst in regs:
                lines.append(f"    reg  {'signed ' if s.signed else ''}[{s.width - 1}:0] {dst};")
            lines.append(f"    always @(posedge clk) if ({ce}) begin  // all stages stall together")
            for s, src, dst in regs:
                lines.append(f"        {dst} <= {src};" + srcmap.note(dst, s.src))
            lines.append("    end")
    for (_, node, _), name in zip(g.outputs, em.out_names):
        lines.append("    " + subst(f"assign {name} = {em.sop(node)};", L - 1, "") + em.note(name, node))
    lines += ["endmodule", "/* verilator lint_on WIDTHTRUNC */", "/* verilator lint_on WIDTHEXPAND */",
              "/* verilator lint_on UNUSEDSIGNAL */"]
    cache[module] = lines, module, ce
    return cache[module]


def _emit(plan: Plan) -> str:
    g, em = plan.graph, plan._emitter
    L = plan.latency
    lines, module, ce = pipe_module(plan, f"{g.name}_pipe")
    top = ["    input  wire clk", "    input  wire rst", "    input  wire in_valid", "    output wire in_ready"]
    top += [f"    input  wire {decl(n.attrs['type'])} {name}" for n, name in zip(g.inputs, em.in_names)]
    top += ["    output reg  out_valid", "    input  wire out_ready"]
    top += [f"    output reg  {decl(t)} {name}" for (_, _, t), name in zip(g.outputs, em.out_names)]
    t = [
        f"// Top level of `{g.name}`: pipelined, latency {L} cycles, throughput 1 result/cycle.",
        "// A result waiting for out_ready stalls every stage (one global enable) and the input.",
        f"module {g.module} (",
        *em._port_list(top),
        ");",
    ]
    for (_, _, ty), name in zip(g.outputs, em.out_names):
        t.append(f"    wire {decl(ty)} {name}_next;")
    conns = [".clk(clk)", f".{ce}({ce})"] + [f".{name}({name})" for name in em.in_names]
    conns += [f".{name}({name}_next)" for name in em.out_names]
    t.append(f"    wire {ce} = !out_valid || out_ready;  // global enable: stall while a result waits")
    t.append(f"    {module} u_pipe ({', '.join(conns)});")
    t.append("")
    t.append(f"    assign in_ready = {ce};  // an input every cycle unless stalled")
    t.append("")
    t.append(f"    reg [{L - 2}:0] valid_q;  // in_valid delayed through the {L - 1} internal stage(s)")
    t.append("    always @(posedge clk) begin")
    t.append("        if (rst) begin")
    t.append(f"            valid_q   <= {L - 1}'d0;")
    t.append("            out_valid <= 1'b0;")
    t.append(f"        end else if ({ce}) begin")
    t.append("            valid_q   <= " + ("in_valid;" if L == 2 else f"{{valid_q[{L - 3}:0], in_valid}};"))
    t.append(f"            out_valid <= valid_q[{L - 2}];")
    t.append("        end")
    t.append(f"        if ({ce}) begin")
    for name in em.out_names:
        t.append(f"            {name} <= {name}_next;")
    t.append("        end")
    t.append("    end")
    t.append("endmodule")

    head = [f"// Generated by siliconize {__version__} from {plan.source or g.name}",
            "// Do not edit by hand: change the Python source and recompile.",
            "`default_nettype none", ""]
    return "\n".join(head + lines + [""] + t + ["", "`default_nettype wire"]) + "\n"


__all__ = ["Plan", "pipeline", "parse_clock"]
