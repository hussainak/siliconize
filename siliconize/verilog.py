# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""IR -> synthesizable Verilog-2001.

Strategy: every internal wire is a plain (unsigned) bit vector whose width is
the node's exact width.  Signedness is handled *explicitly* when operands are
widened (sign- or zero-extension by concatenation), so the generated code
never depends on Verilog's notoriously subtle signed/unsigned expression
rules.  Arithmetic is then done at the result width, which by construction
holds the exact result.

Two modules are emitted:

* ``<name>_comb`` - the pure combinational datapath
* ``<name>``      - an FPGA-friendly top level with a clock, synchronous
  reset and valid handshake, registering the outputs (latency 1, one new
  input per clock cycle)

Top-level interface contract (shared by every backend, testbench and board
wrapper)::

    module <name> (input clk, input rst,              // rst: synchronous, active high
                   input in_valid, output in_ready,   // input accepted on a clock edge where both are 1
                   input <args...>,                   // sampled on the accepting edge
                   output out_valid, input out_ready, // result consumed on a clock edge where both are 1
                   output <results...>);              // valid while out_valid is 1

Rules (valid/ready, as in AXI-Stream):

* Results come out in input order, exactly one per accepted input.
* **Output back-pressure.** Once ``out_valid`` is 1 it stays 1, and the results stay unchanged,
  until the result is consumed (a rising edge with ``out_valid && out_ready``). No result is
  lost or duplicated, however long ``out_ready`` stays low: the design stalls instead, and drops
  ``in_ready`` when it cannot take more inputs.
* ``out_valid`` and the results are driven from registers and never depend combinationally on
  ``out_ready`` or ``in_valid``. ``in_ready`` may depend combinationally on ``out_ready`` (a
  stalled design frees up on the cycle its result is taken), so a consumer must not make
  ``out_ready`` depend combinationally on ``in_ready``.
* ``out_ready`` is a required port (Verilog-2001 has no optional ports). A consumer that never
  pushes back ties it to ``1'b1``; the design then behaves cycle for cycle exactly as before
  back-pressure existed (``out_valid`` high for one cycle per result, ``in_ready`` unchanged),
  and synthesis removes the hold logic. Designs that take an input every cycle have
  ``in_ready == !out_valid || out_ready``, which is constant 1 then.

Stream designs (generators over ``Stream[T]``, see :mod:`siliconize.stream`) use the same handshake
plus one flag in each direction: ``in_end`` (sampled with the element: 1 = the stream ends here;
the element's fields are ignored) and ``out_end`` (valid with ``out_valid``: 1 = all outputs of
the stream have been sent; the result fields are don't-care).
"""

from __future__ import annotations

import re

from . import __version__, srcmap
from .ir import COMPARE_OPS, M2_OPS, Graph, Node, div_range, mod_range, pow_range
from .types import HWType, ceil_div, signed_width, type_for_range

# Every reserved word of IEEE 1800-2017 (SystemVerilog) Annex B, which includes all of Verilog-2005:
# a Python variable named like any of them (`new`, `type`, `ref`, `final`, `string` ...) must not
# reach the generated Verilog unchanged, because some vendor front ends read it as SystemVerilog.
VERILOG_KEYWORDS = frozenset(
    """accept_on alias always always_comb always_ff always_latch and assert assign assume automatic before begin
    bind bins binsof bit break buf bufif0 bufif1 byte case casex casez cell chandle checker class clocking cmos
    config const constraint context continue cover covergroup coverpoint cross deassign default defparam design
    disable dist do edge else end endcase endchecker endclass endclocking endconfig endfunction endgenerate
    endgroup endinterface endmodule endpackage endprimitive endprogram endproperty endsequence endspecify
    endtable endtask enum event eventually expect export extends extern final first_match for force foreach
    forever fork forkjoin function generate genvar global highz0 highz1 if iff ifnone ignore_bins illegal_bins
    implements implies import incdir include initial inout input inside instance int integer interconnect
    interface intersect join join_any join_none large let liblist library local localparam logic longint
    macromodule matches medium modport module nand negedge nettype new nexttime nmos nor noshowcancelled not
    notif0 notif1 null or output package packed parameter pmos posedge primitive priority program property
    protected pull0 pull1 pulldown pullup pulsestyle_ondetect pulsestyle_onevent pure rand randc randcase
    randsequence rcmos real realtime ref reg reject_on release repeat restrict return rnmos rpmos rtran rtranif0
    rtranif1 s_always s_eventually s_nexttime s_until s_until_with scalared sequence shortint shortreal
    showcancelled signed small soft solve specify specparam static string strong strong0 strong1 struct super
    supply0 supply1 sync_accept_on sync_reject_on table tagged task this throughout time timeprecision timeunit
    tran tranif0 tranif1 tri tri0 tri1 triand trior trireg type typedef union unique unique0 unsigned until
    until_with untyped use uwire var vectored virtual void wait wait_order wand weak weak0 weak1 while wildcard
    wire with within wor xnor xor""".split()
)
# Keeps an XST multiply-accumulate sum out of the DSP48A1 (VerilogEmitter.mac_guard); siliconize.fit counts it.
MAC_GUARD = '(* use_dsp48 = "no" *) '
RESERVED_PORTS = {"clk", "rst", "in_valid", "in_ready", "out_valid", "out_ready", "in_end", "out_end",
                  "tw_valid", "tw_mem", "tw_addr", "tw_data"}

_SYMBOL = {"add": "+", "sub": "-", "mul": "*", "and": "&", "or": "|", "xor": "^",
           "lt": "<", "le": "<=", "gt": ">", "ge": ">=", "eq": "==", "ne": "!="}


def literal(width: int, value: int) -> str:
    value &= (1 << width) - 1
    return f"{width}'d{value}" if width <= 32 else f"{width}'h{value:x}"


def signed_literal(value: int) -> str:
    """A sized signed literal (two's complement bit pattern, so even the most negative value is exact)."""
    width = signed_width(value, value)
    return f"{width}'sh{value & ((1 << width) - 1):x}"


def decl(t: HWType) -> str:
    return f"{'signed ' if t.signed else ''}[{t.width - 1}:0]"


def verilog_name(name: str) -> str:
    """The Verilog identifier for a Python name: a reserved word gets a trailing underscore (module names, ports)."""
    return name + "_" if name in VERILOG_KEYWORDS else name


class Namer:
    def __init__(self, taken):
        self.used = set(taken)

    def fresh(self, hint: str) -> str:
        base = re.sub(r"[^A-Za-z0-9_]", "_", hint) or "n"
        if base[0].isdigit():
            base = "n_" + base
        if base in VERILOG_KEYWORDS:
            base += "_"
        name, i = base, 1
        while name in self.used:
            name = f"{base}_{i}"
            i += 1
        self.used.add(name)
        return name


def port_names(graph: Graph) -> tuple[list[str], list[str]]:
    """Verilog-safe names for the inputs and outputs (validated once, reused by the testbench)."""
    ins = []
    for node in graph.inputs:
        if node.name in RESERVED_PORTS:
            raise ValueError(f"input name {node.name!r} is reserved for the generated top level; rename it")
        ins.append(verilog_name(node.name))
    outs = []
    for name, _, _ in graph.outputs:
        while name in ins:
            name += "_o"
        outs.append(name)
    return ins, outs


def is_mac_sum(n: Node) -> bool:
    """An accumulator sum: `reg +/- product` (the shape XST turns into a DSP48A1 multiply-accumulate)."""
    from .timing import through_wiring

    return (n.op in ("add", "sub") and any(a.op == "reg" for a in n.args)
            and any(through_wiring(a).op == "mul" for a in n.args))


class VerilogEmitter:
    def __init__(self, graph: Graph, source: str = "", taken=()):
        """`taken`: further names the generated module declares itself (state names, ...)."""
        self.g = graph
        self.source = source
        self.in_names, self.out_names = port_names(graph)
        self.names: dict[int, str] = {}
        self.namer = namer = Namer(set(self.in_names) | set(self.out_names) | RESERVED_PORTS | set(taken))
        self._dividers: dict = {}
        for node, name in zip(graph.inputs, self.in_names):
            self.names[node.id] = name
        self.live = graph.live_nodes()
        self._uses: dict[int, int] | None = None   # consumers per node (mac_guard)
        for n in self.live:
            if n.op not in ("input", "const"):
                self.names[n.id] = namer.fresh(n.name or f"n{n.id}")

    # -- XST multiply-accumulate workaround ---------------------------------
    def mac_guard(self, n: Node) -> str:
        """`(* use_dsp48 = "no" *) ` for an accumulator sum `reg + product` that is also used elsewhere, else "".

        XST 14.7 merges such a sum, the multiplier and the register into one DSP48A1 multiply-accumulate and
        then hands the sum's other users a stale value (systolic4 at 50 MHz: the loop's exit read the sum
        one cycle late; RTL, Icarus and Verilator correct, XST netlist and the real board wrong). The attribute keeps
        the adder (and, as XST applies it to the whole expression, the multiplier) out of the DSP; other tools
        ignore it. The scheduler avoids most such sums (siliconize.scheduling `_exit_reads`: the exit reads the
        register); this guard stays as the backstop. docs/PORTABILITY.md."""
        if not is_mac_sum(n):
            return ""
        if self._uses is None:
            uses: dict[int, int] = {}
            for m in self.live:
                for a in m.args:
                    uses[a.id] = uses.get(a.id, 0) + 1
            for r in getattr(self.g, "roots", lambda: [])():
                uses[r.id] = uses.get(r.id, 0) + 1
            self._uses = uses
        return MAC_GUARD if self._uses.get(n.id, 0) > 1 else ""

    @staticmethod
    def note(name: str, *nodes: Node) -> str:
        """The source comment for a line driving `name` that implements the first of `nodes` with references
        (siliconize.srcmap; "" if none has any). It goes at the very end of the line."""
        return srcmap.note(name, srcmap.first_src(*nodes))

    # -- expression helpers ---------------------------------------------
    # Emission rule (portable across vendor synthesizers):
    #   * every wire is declared with the signedness of its value range;
    #   * every operand is a *signed* expression (`sop`), so the whole expression is signed and
    #     Verilog's standard context extension sign-extends each operand to the result width;
    #   * results are truncated only by assignment to a wire of the node's exact width.
    # We never build sign extension out of replicated bits ({{n{x[msb]}}, x}): Xilinx XST drops
    # such replicated sign bits when it merges a multiplier and an adder into a DSP48A1 (proven
    # by exhaustive netlist simulation), while the canonical signed form maps correctly.

    def sop(self, node: Node) -> str:
        """Signed operand expression holding exactly `node`'s value."""
        if node.is_const:
            return self.literal(node.attrs["value"])
        name = self.names[node.id]
        return name if node.type.signed else f"$signed({{1'b0, {name}}})"

    literal = staticmethod(signed_literal)

    @staticmethod
    def shift_right_op(a: Node) -> str:
        """A right shift of an unsigned wire is the logical shift ``x >> k`` (the same value as the arithmetic shift of its
        signed extension). Verilator 5.49 evaluates ``$signed({1'b0, x}) >>> k`` wrongly in some contexts: a 32-bit product
        above 2**31 keeps its bit 31 as a sign in the narrowed result (Icarus is right; a reproducer is in the M14.13 notes)."""
        return ">>" if not a.is_const and not a.type.signed else ">>>"

    def shift_operand(self, a: Node) -> str:
        return self.names[a.id] if self.shift_right_op(a) == ">>" else self.sop(a)

    def cond(self, n: Node) -> str:
        """A 1-bit condition holding `n != 0`."""
        if n.is_const:
            return "1'b1" if n.attrs["value"] else "1'b0"
        return self.names[n.id] if n.width == 1 and not n.type.signed else f"({self.sop(n)} != 0)"

    def expr(self, n: Node) -> str:
        op = n.op
        if op in ("add", "sub", "mul", "and", "or", "xor") or op in COMPARE_OPS:
            a, b = n.args
            return f"{self.sop(a)} {_SYMBOL[op]} {self.sop(b)}"
        if op == "neg":
            return f"-{self.sop(n.args[0])}"
        if op == "inv":
            return f"~{self.sop(n.args[0])}"
        if op in ("cast", "assume"):
            return self.sop(n.args[0])
        if op == "shl":
            return f"{self.sop(n.args[0])} <<< {n.attrs['k']}"
        if op == "shr":
            return f"{self.shift_operand(n.args[0])} {self.shift_right_op(n.args[0])} {n.attrs['k']}"
        if op == "mux":
            c, x, y = n.args
            return f"{self.cond(c)} ? {self.sop(x)} : {self.sop(y)}"
        raise ValueError(f"cannot emit op {op!r}")

    # -- modules ----------------------------------------------------------
    def emit(self) -> str:
        g = self.g
        out = []
        out.append(f"// Generated by siliconize {__version__} from {self.source or g.name}")
        out.append("// Do not edit by hand: change the Python source and recompile.")
        out.append("`default_nettype none")
        out.append("")
        out += self.emit_comb()
        out.append("")
        out += self.emit_top()
        out.append("")
        out.append("`default_nettype wire")
        return "\n".join(out) + "\n"

    def _port_list(self, items):
        return [line + ("," if i < len(items) - 1 else "") for i, line in enumerate(items)]

    def emit_comb(self):
        g = self.g
        ports = [f"    input  wire {decl(n.attrs['type'])} {name}" for n, name in zip(g.inputs, self.in_names)]
        ports += [f"    output wire {decl(t)} {name}" for (_, _, t), name in zip(g.outputs, self.out_names)]
        lines = [
            f"// Combinational datapath of `{g.name}`.",
            "// Widening is done by standard signed context extension on purpose (see VerilogEmitter).",
            "/* verilator lint_off UNUSEDSIGNAL */",
            "/* verilator lint_off WIDTHEXPAND */",
            "/* verilator lint_off WIDTHTRUNC */",
            f"module {g.name}_comb (",
            *self._port_list(ports),
            ");",
        ]
        for n in self.live:
            if n.op in ("input", "const"):
                continue
            if n.op in M2_OPS:
                lines += ["    " + line for line in self.emit_m2(n)]
                continue
            lines.append(f"    wire {decl(n.type)} {self.names[n.id]} = {self.expr(n)};  // {n.type} in [{n.lo}, {n.hi}]"
                         + self.note(self.names[n.id], n))
        for (_, node, t), name in zip(g.outputs, self.out_names):
            lines.append(f"    assign {name} = {self.sop(node)};" + self.note(name, node))
        lines.append("endmodule")
        lines.append("/* verilator lint_on WIDTHTRUNC */")
        lines.append("/* verilator lint_on WIDTHEXPAND */")
        lines.append("/* verilator lint_on UNUSEDSIGNAL */")
        return lines

    def emit_top(self):
        g = self.g
        ports = ["    input  wire clk", "    input  wire rst", "    input  wire in_valid", "    output wire in_ready"]
        ports += [f"    input  wire {decl(n.attrs['type'])} {name}" for n, name in zip(g.inputs, self.in_names)]
        ports += ["    output reg  out_valid", "    input  wire out_ready"]
        ports += [f"    output reg  {decl(t)} {name}" for (_, _, t), name in zip(g.outputs, self.out_names)]
        lines = [
            f"// Top level of `{g.name}`: registered outputs, latency 1 cycle, throughput 1 result/cycle.",
            "// A result waiting for out_ready keeps its value and stalls the input (in_ready low).",
            f"module {g.module} (",
            *self._port_list(ports),
            ");",
        ]
        for (_, _, t), name in zip(g.outputs, self.out_names):
            lines.append(f"    wire {decl(t)} {name}_next;")
        conns = [f".{name}({name})" for name in self.in_names]
        conns += [f".{name}({name}_next)" for name in self.out_names]
        lines.append(f"    {g.name}_comb u_comb ({', '.join(conns)});")
        lines.append("")
        adv = self.namer.fresh("advance")
        lines.append(f"    wire {adv} = !out_valid || out_ready;  // the output register is free (or freed now)")
        lines.append(f"    assign in_ready = {adv};  // an input every cycle unless a result is waiting")
        lines.append("")
        lines.append("    always @(posedge clk) begin")
        lines.append("        if (rst) out_valid <= 1'b0;")
        lines.append(f"        else if ({adv}) out_valid <= in_valid;")
        lines.append(f"        if ({adv}) begin")
        for name in self.out_names:
            lines.append(f"            {name} <= {name}_next;")
        lines.append("        end")
        lines.append("    end")
        lines.append("endmodule")
        return lines


    # -- operations ----------------------------------------------------
    #
    # Emission rule for this code (it avoids an XST bug that drops hand-replicated sign bits
    # when merging logic into DSP blocks): every wire is declared with its true signedness,
    # every arithmetic operand is a *signed operand expression* (`sop`), and widening is left
    # to Verilog's context extension. Bit slices (truncation) and bit assembly by concatenation
    # of exact-width unsigned fields are used, but never replicated sign bits.

    @staticmethod
    def _wsop(name: str, signed: bool) -> str:
        return name if signed else f"$signed({{1'b0, {name}}})"

    def _wire(self, out: list, hint: str, width: int, signed: bool, expr: str, cost=None) -> str:
        """Declare `wire name = expr`. `cost` describes the logic for the delay model (siliconize.timing
        .wire_delay; None = wiring only); this emitter ignores it, the pipeliner schedules with it."""
        name = self.namer.fresh(hint)
        out.append(f"wire {'signed ' if signed else ''}[{width - 1}:0] {name} = {expr};")
        return name

    @staticmethod
    def _slice(name: str, width: int, msb: int, lsb: int) -> str:
        if lsb == 0 and msb == width - 1:
            return name
        if msb == lsb:
            return f"{name}[{msb}]"
        return f"{name}[{msb}:{lsb}]"

    def emit_m2(self, n: Node) -> list[str]:
        out = []  # width warnings are off for the whole datapath module (see emit_comb)
        t = n.type
        name = self.names[n.id]
        if n.op in ("floordiv", "mod"):
            q, qt, r, rt = self._divider(n, out)
            expr = self._wsop(q, qt.signed) if n.op == "floordiv" else self._wsop(r, rt.signed)
        elif n.op in ("shlv", "shrv"):
            a, b = n.args
            # (the amount's wire can be narrower than its recorded bound `bhi`: the range analysis narrowed it later)
            amount = self._slice(self.names[b.id], b.width, min(max(1, n.attrs["bhi"].bit_length()), b.width) - 1, 0)
            expr = (f"{self.sop(a)} <<< {amount}" if n.op == "shlv" else
                    f"{self.shift_operand(a)} {self.shift_right_op(a)} {amount}")
        elif n.op == "pow":
            expr = self._power(n, out)
        elif n.op == "sel":
            idx, choices = n.args[0], n.args[1:]
            out.append(f"reg {'signed ' if t.signed else ''}[{t.width - 1}:0] {name};  // {t} in [{n.lo}, {n.hi}]"
                       + self.note(name, n))
            out.append("always @(*) begin")
            out.append(f"    case ({self.names[idx.id]})")
            for k, c in enumerate(choices):
                out.append(f"        {literal(idx.width, n.attrs['lo'] + k)}: {name} = {self.sop(c)};")
            out.append(f"        default: {name} = {literal(t.width, 0)};")
            out.append("    endcase")
            out.append("end")
            expr = None
        else:
            raise ValueError(f"cannot emit op {n.op!r}")
        if expr is not None:
            out.append(f"wire {'signed ' if t.signed else ''}[{t.width - 1}:0] {name} = {expr};  // {t} in [{n.lo}, {n.hi}]"
                       + self.note(name, n))
        return out

    def _power(self, n: Node, out: list) -> str:
        """x ** k by square-and-multiply; every intermediate power has its exact width."""
        x, k = n.args[0], n.attrs["k"]
        base = f"{self.names[n.id]}_p"

        def width(e):
            return x.width if e == 1 else type_for_range(*pow_range(x.lo, x.hi, e)).width

        def mul(p, q):
            e = p[1] + q[1]
            t = type_for_range(*pow_range(x.lo, x.hi, e))
            w = self._wire(out, f"{base}{e}", t.width, t.signed, f"{p[0]} * {q[0]}", ("mul", width(p[1]), width(q[1])))
            return self._wsop(w, t.signed), e

        cur, result = (self.sop(x), 1), None
        while True:
            if k & 1:
                result = cur if result is None else mul(result, cur)
            k >>= 1
            if not k:
                return result[0]
            cur = mul(cur, cur)

    def _magnitude(self, out, hint, node: Node, lo: int, hi: int):
        """(sign, |x| as an unsigned wire, its width) for the value of `node` known to lie in [lo, hi].

        `sign` is None (never negative), "1'b1" (always negative) or the sign bit of the wire."""
        wm = max(1, max(abs(lo), abs(hi)).bit_length())
        if lo >= 0:
            return None, self._wire(out, hint, wm, False, self.sop(node)), wm
        if hi < 0:
            sign, expr = "1'b1", f"-{self.sop(node)}"
        else:
            sign = f"{self.names[node.id]}[{node.width - 1}]"
            expr = f"{sign} ? -{self.sop(node)} : {self.sop(node)}"
        wide = self._wire(out, hint + "_s", wm + 1, True, expr, ("carry", wm + 1) if hi < 0 else ("negmux", wm + 1))
        return sign, self._wire(out, hint, wm, False, self._slice(wide, wm + 1, wm - 1, 0)), wm

    def _divider(self, n: Node, out: list):
        """Quotient and remainder wires (Python floor semantics) of n.args[0] by n.args[1]."""
        a, b = n.args
        blo, bhi = n.attrs["blo"], n.attrs["bhi"]
        key = (a.id, b.id, blo, bhi)
        if key not in self._dividers:
            qt = type_for_range(*div_range(a.lo, a.hi, blo, bhi))
            rt = type_for_range(*mod_range(a.lo, a.hi, blo, bhi))
            base = self.namer.fresh(f"div{n.id}")
            if b.is_const:
                q, r = self._const_divider(out, base, a, b.attrs["value"], qt, rt)
            else:
                q, r = self._array_divider(out, base, a, b, blo, bhi, qt, rt)
            self._dividers[key] = (q, qt, r, rt)
        return self._dividers[key]

    def _const_divider(self, out, base, a: Node, d: int, qt: HWType, rt: HWType):
        """Division by a constant: floor(x / d) = ~(~x // d) for x < 0, and the unsigned quotient
        is an exact multiply-by-reciprocal (x * M) >> s, with s chosen so that it is exact for every
        possible x. The remainder is a - q * d."""
        lo, hi = a.lo, a.hi
        xs, xname, xw = self.sop(a), self.names[a.id], a.width
        if d < 0:  # a // d == (-a) // (-d)
            nt = type_for_range(-hi, -lo)
            xname = self._wire(out, f"{base}_neg", nt.width, nt.signed, f"-{xs}", ("carry", nt.width))
            xs, xw, lo, hi = self._wsop(xname, nt.signed), nt.width, -hi, -lo
        dd = abs(d)
        sign = None
        if lo < 0:
            sign = f"{xname}[{xw - 1}]"
            umax = max(hi, -lo - 1)
            u = self._wire(out, f"{base}_u", max(1, umax.bit_length()), False, f"{sign} ? ~{xs} : {xs}", ("lut", 1))
        else:
            umax = hi
            u = self._wire(out, f"{base}_u", max(1, umax.bit_length()), False, xs)
        wu = max(1, umax.bit_length())
        qmax = umax // dd
        if qmax == 0:
            qexpr = f"{sign} ? -2'sd1 : 2'sd0" if sign else "2'sd0"
        else:
            wqu = qmax.bit_length()
            if not dd & (dd - 1):
                k = dd.bit_length() - 1
                qu = self._wire(out, f"{base}_qu", wqu, False, self._slice(u, wu, k + wqu - 1, k))
            else:
                m, s = reciprocal(umax, dd)
                wp = (umax * m).bit_length() + 1
                p = self._wire(out, f"{base}_p", wp, True, f"{self._wsop(u, False)} * {slit(m)}", ("cmul", wu, m))
                qu = self._wire(out, f"{base}_qu", wqu, False, self._slice(p, wp, s + wqu - 1, s))
            qs = self._wsop(qu, False)
            qexpr = f"{sign} ? ~{qs} : {qs}" if sign else qs
        q = self._wire(out, f"{base}_q", qt.width, qt.signed, qexpr, ("lut", 1) if sign else None)
        r = self._wire(out, f"{base}_r", rt.width, rt.signed, f"{self.sop(a)} - {self._wsop(q, qt.signed)} * {slit(d)}",
                       ("cmulsub", qt.width, d, rt.width))
        return q, r

    def _array_divider(self, out, base, a: Node, b: Node, blo: int, bhi: int, qt: HWType, rt: HWType):
        """Run-time divisor: restoring array divider on the magnitudes, then the floor correction:
        signs differ and remainder != 0  ->  q = -Q - 1 = ~Q, r = |b| - R;  r takes the sign of b.
        For b == 0 (only on discarded paths) it still yields defined bits."""
        asg, am, wa = self._magnitude(out, f"{base}_a", a, a.lo, a.hi)
        bsg, bm, m = self._magnitude(out, f"{base}_b", b, blo, bhi)
        prev, qbits = None, []
        for i in reversed(range(wa)):
            bit = self._slice(am, wa, i, i)
            prev, ge = self._div_step(out, base, i, "r", f"{{{prev}, {bit}}}" if prev else f"{{{m}'d0, {bit}}}", bm, m)
            qbits.append(ge)
        qu = self._wire(out, f"{base}_qu", wa, False, qbits[0] if wa == 1 else "{" + ", ".join(qbits) + "}")
        return self._floor_correct(out, base, qu, prev, bm, m, asg, bsg, qt, rt, "r")

    def _div_step(self, out, base, i: int, rname: str, shifted: str, bm: str, m: int):
        """One restoring-division step on magnitudes: (remainder wire, quotient-bit wire) of `shifted`
        (m + 1 bits) minus |b|.  Shared by the one-cycle array divider and the scheduler's multi-cycle one."""
        t = self._wire(out, f"{base}_t{i}", m + 1, False, shifted)
        dif = self._wire(out, f"{base}_d{i}", m + 2, True, f"{self._wsop(t, False)} - {self._wsop(bm, False)}",
                         ("divstep", m))
        ge = self._wire(out, f"{base}_g{i}", 1, False, f"~{dif}[{m + 1}]")
        rem = self._wire(out, f"{base}_{rname}{i}", m, False,
                         f"{ge} ? {self._slice(dif, m + 2, m - 1, 0)} : {self._slice(t, m + 1, m - 1, 0)}")
        return rem, ge

    def _floor_correct(self, out, base, qu, ru, bm, m, asg, bsg, qt, rt, rname):
        """Python floor semantics from a magnitude division (quotient `qu`, remainder `ru`, divisor
        magnitude `bm`): signs differ and remainder != 0  ->  q = -Q - 1 = ~Q, r = |b| - R;  r takes the
        sign of b.  Returns the (q, r) wires; the remainder wire is named `{base}_{rname}`."""
        differ = _xor_sign(asg, bsg)
        qs = self._wsop(qu, False)
        if differ is None:
            qexpr, rm = qs, ru
        else:
            rnz = self._wire(out, f"{base}_nz", 1, False, ru if m == 1 else f"|{ru}", ("or", m))
            inner = f"({rnz} ? ~{qs} : -{qs})"
            qexpr = inner if differ == "1'b1" else f"{differ} ? {inner} : {qs}"
            bmr = self._wire(out, f"{base}_bmr", m, False, f"{self._wsop(bm, False)} - {self._wsop(ru, False)}",
                             ("carry", m))
            cond = rnz if differ == "1'b1" else f"{differ} & {rnz}"
            rm = self._wire(out, f"{base}_rm", m, False, f"({cond}) ? {bmr} : {ru}", ("lut", 1))
        q = self._wire(out, f"{base}_q", qt.width, qt.signed, qexpr, None if differ is None else ("negmux", qt.width))
        rs = self._wsop(rm, False)
        rexpr = rs if bsg is None else f"-{rs}" if bsg == "1'b1" else f"{bsg} ? -{rs} : {rs}"
        r = self._wire(out, f"{base}_{rname}", rt.width, rt.signed, rexpr, None if bsg is None else
                       ("carry", rt.width) if bsg == "1'b1" else ("negmux", rt.width))
        return q, r


def slit(v: int) -> str:
    """Sized signed literal (wide enough that its own sign bit is right)."""
    w = abs(v).bit_length() + 1
    body = f"{w}'sd{abs(v)}" if w <= 32 else f"{w}'sh{abs(v):x}"
    return f"-{body}" if v < 0 else body


def _xor_sign(s1, s2):
    """XOR of two sign signals (None = 0, "1'b1" = 1, otherwise a 1-bit expression)."""
    if s1 is None:
        return s2
    if s2 is None:
        return s1
    if s1 == "1'b1" and s2 == "1'b1":
        return None
    if s1 == "1'b1":
        return f"~{s2}"
    if s2 == "1'b1":
        return f"~{s1}"
    return f"({s1} ^ {s2})"


def reciprocal(umax: int, d: int) -> tuple[int, int]:
    """(M, s) with floor(u * M / 2**s) == u // d for every 0 <= u <= umax (M = ceil(2**s / d)).

    With e = M*d - 2**s (0 <= e < d): u*M / 2**s = u/d + u*e / (d * 2**s), and the floor is
    unchanged iff u*e < 2**s, so the smallest s with umax*e < 2**s is exact."""
    s = 0
    while True:
        m = ceil_div(1 << s, d)
        if umax * (m * d - (1 << s)) < (1 << s):
            return m, s
        s += 1


@srcmap.emitter
def emit_verilog(graph: Graph, source: str = "") -> str:
    if getattr(graph, "is_stream", False):  # generator over a Stream[T]: siliconize.stream
        from .stream import emit_stream

        return emit_stream(graph, source)[0]
    if getattr(graph, "stages", None) or getattr(graph, "scheduled", False):  # multi-cycle design: FSM backend
        from .sequential import emit_verilog as emit_fsm

        return emit_fsm(graph, source)
    return VerilogEmitter(graph, source).emit()
