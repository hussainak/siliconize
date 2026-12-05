# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""Bundled designs: every hardware function of a program in ONE board design.

A board holds one design, but a program may have several ``@siliconize.hardware`` functions (also in several
modules).  A *bundle* compiles each of them as its own core and adds one small module, ``bundle``, around the
cores, so that the board wrapper and the link protocol see one ordinary dataflow design:

    in  : fn (which function, ``ceil(log2(n))`` bits), pay (that function's arguments, packed as its own
          single-function frame would, zero padded to the widest function's arguments)
    out : res (that function's results, packed the same way, zero padded to the widest function's results)

``bundle`` offers the call to the core ``fn`` selects and remembers ``fn`` in an order queue; the result is taken
from the core the oldest queued call went to.  Every core is in order, so the results leave in call order, as
the wrapper requires, whatever the cores' latencies.  The cores keep their own handshakes: a pipelined core takes
a call every cycle, a loop design (an FSM) one at a time, and a slow core never holds a call of another core
back unless that call is the older one (results leave in call order).

The call frame of the link protocol is therefore the single-function frame with the function select in front
(protocol 5, siliconize/boards/protocol.py), the identity record lists the functions (name and the design hash
each has when compiled alone), one design hash covers the bundle.  The host sends the select and the packed
arguments, and unpacks ``res`` with the selected function's own result fields (:class:`BundleLink`).

Streams.  A stream design (a generator over ``Stream[T]``) has frames with an end flag and results that do not pair
with calls, so a bundle with a stream among its functions is a *stream design* on the link (the wrapper's stream mode,
unchanged): every frame is one transfer, ``fn`` selects the function, an element of a stream has its function's
arguments in ``pay``, and the end frame goes to the function whose stream is open (its ``fn`` is ignored).  A bundle
runs one stream at a time (the next stream may start when the last end marker has come out, or at once if it is for
the same function); that is all the serialisation needed, because the host sends and reads one whole stream.  A
dataflow function in such a bundle is a stream of one element: its result, then an end marker that the bundle itself
makes (``bundle_stream``).  A bundle of dataflow functions only is unchanged.

What a bundle takes: dataflow functions (pipelined or loop/FSM designs, floats, fixed point, arrays) and stream
designs.  Refused, by name, with the reason: designs on pins (``In``/``Out`` ports: they own the pins).  At most
:data:`siliconize.boards.protocol.MAX_FUNCTIONS` functions, with distinct names.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

from . import boards, steps
from .boards import bridge, protocol
from .host import pack_word
from .testbench import generate_inputs, golden_outputs
from .types import UInt

ORDER_DEPTH = bridge.FIFO_DEPTH        # calls inside the cores at once (the wrapper never has more in flight)
BUNDLE_TOP = "bundle"
BOARD_STREAMS = 24                     # streams of the board-level testbench of a bundle with streams (UART simulation is slow)


class BundleError(ValueError):
    """The functions cannot share a board design (the message says which one and why)."""


@dataclass
class Member:
    """One function of a program: compiled, with its own core Verilog and its own design hash."""
    source: Path
    compiled: steps.Compiled
    built: steps.Built
    design_hash: str                                    # of the function compiled alone for the board
    in_fields: list = field(default_factory=list)       # port_fields of the core (offsets inside ``pay``)
    out_fields: list = field(default_factory=list)

    @property
    def name(self) -> str:
        return self.compiled.top

    @property
    def graph(self):
        return self.compiled.graph

    @property
    def is_stream(self) -> bool:
        return self.compiled.kind == "stream"

    @property
    def fn(self):
        """The user's Python function: the golden model."""
        return getattr(self.compiled.compiler.module, self.name)

    def layout_entry(self) -> dict:
        g = self.graph
        entry = {"name": self.name, "design_hash": self.design_hash, "inputs": self.in_fields, "outputs": self.out_fields}
        if self.is_stream:
            entry["stream"] = True
        if g.arg_shapes and any(n is not None for n in g.arg_shapes):
            entry["arg_shapes"] = g.arg_shapes
        if g.out_shapes and any(n is not None for n in g.out_shapes):
            entry.update(out_shapes=g.out_shapes, out_is_tuple=g.out_is_tuple)
        return entry


def compile_member(source, top: str, board: str, *, run_program: bool = True, auto_lanes: bool = True) -> Member:
    """Compile `top` of `source` for `board` exactly as ``siliconize SOURCE --top TOP --board B`` does.
    Raises :class:`BundleError` for a design that cannot be on a shared board design (on pins);
    ``run_program=False``: parameters without annotation get the default width instead of running the program to
    observe its calls."""
    c = steps.compile_design(source, top, board=board, run_program=run_program, auto_lanes=auto_lanes)
    if c.kind == "cycle":
        raise BundleError(f"{top}: a design on pins cannot go on the shared board design of a bundle or `siliconize run`: "
                          "it owns the pins; only functions of numbers and streams can")
    built = steps.build_stream(c) if c.kind == "stream" else steps.build_dataflow(c)
    ins, outs, _, _ = bridge.port_fields(c.graph)
    lay = bridge.layout(c.graph, boards.get(board), None, built.verilog)
    return Member(Path(source), c, built, lay["design_hash"], ins, outs)


def _modules(verilog: str) -> list[str]:
    return re.findall(r"^\s*module\s+(\w+)", verilog, flags=re.M)


def _pay_width(members: list[Member]) -> int:
    """Bits of ``pay``: the widest function's arguments (1 when no function takes parameters)."""
    return max(1, *(sum(f["width"] for f in m.in_fields) for m in members))


def _unused_pay(members: list[Member]) -> list[str]:
    """When no function takes parameters, ``pay`` (the frame's padding byte) drives nothing: the lint waiver."""
    return [] if any(m.in_fields for m in members) else ["    wire unused_pay = &{1'b1, pay};   // no function takes parameters\n"]


def emit_bundle(members: list[Member]) -> str:
    """The Verilog of the bundle: every core's design, then module ``bundle`` (see the module docstring)."""
    if any(m.is_stream for m in members):
        return "\n".join(m.built.verilog for m in members) + "\n" + _emit_stream_bundle(members)
    n = len(members)
    selw = max(1, (n - 1).bit_length())
    pw = _pay_width(members)
    rw = max(sum(f["width"] for f in m.out_fields) for m in members)
    aw = ORDER_DEPTH.bit_length() - 1
    decls, conns, in_ready, out_valid, res_mux = _unused_pay(members), [], [], [], []
    for k, m in enumerate(members):
        g = m.graph
        pins = [".clk(clk)", ".rst(rst)", f".in_valid(c{k}_in_valid)", f".in_ready(c{k}_in_ready)"]
        pins += [f".{f['name']}(pay[{f['offset'] + f['width'] - 1}:{f['offset']}])" for f in m.in_fields]
        pins += [f".out_valid(c{k}_out_valid)", f".out_ready(c{k}_out_ready)"]
        pins += [f".{f['name']}(c{k}_o{j})" for j, f in enumerate(m.out_fields)]
        bits = sum(f["width"] for f in m.out_fields)
        pad = f"{rw - bits}'d0, " if rw > bits else ""
        decls.append(f"""\
    // {m.name}: {', '.join(f"{f['name']}[{f['width']}]" for f in m.in_fields)} -> {', '.join(f"{f['name']}[{f['width']}]" for f in m.out_fields)}
    wire c{k}_in_valid = in_valid && !full && fn == {selw}'d{k};
    wire c{k}_in_ready;
    wire c{k}_out_valid;
    wire c{k}_out_ready = out_ready && !empty && head == {selw}'d{k};
{"".join(f"    wire [{f['width'] - 1}:0] c{k}_o{j};" + chr(10) for j, f in enumerate(m.out_fields))}\
    wire [{rw - 1}:0] c{k}_res = {{{pad}{", ".join(f"c{k}_o{j}" for j in reversed(range(len(m.out_fields))))}}};
    {g.module} u_{k} ({", ".join(pins)});
""")
        in_ready.append(f"fn == {selw}'d{k} ? c{k}_in_ready")
        out_valid.append(f"head == {selw}'d{k} ? c{k}_out_valid")
        res_mux.append(f"head == {selw}'d{k} ? c{k}_res")
    names = ", ".join(m.name for m in members)
    top = f"""\
// {BUNDLE_TOP}: {n} functions in one board design ({names}), generated by siliconize.
// A call is offered to the core `fn` selects; the results leave in call order (the order queue holds the
// selects of the calls inside the cores).  siliconize/bundle.py.
module {BUNDLE_TOP} (
    input  wire clk,
    input  wire rst,
    input  wire in_valid,
    output wire in_ready,
    input  wire [{selw - 1}:0] fn,
    input  wire [{pw - 1}:0] pay,
    output wire out_valid,
    input  wire out_ready,
    output wire [{rw - 1}:0] res
);
    // order queue: the select of every call inside the cores, oldest first
    reg  [{selw - 1}:0] order [0:{ORDER_DEPTH - 1}];
    reg  [{aw}:0] wr, rd;
    wire empty = wr == rd;
    wire full  = wr - rd == {aw + 1}'d{ORDER_DEPTH};
    wire [{selw - 1}:0] head = order[rd[{aw - 1}:0]];

{chr(10).join(decls)}
    assign in_ready  = !full && ({" : ".join(in_ready)} : 1'b0);
    assign out_valid = !empty && ({" : ".join(out_valid)} : 1'b0);
    assign res       = {" : ".join(res_mux)} : {rw}'d0;

    wire push = in_valid && in_ready;
    wire pop  = out_valid && out_ready;
    always @(posedge clk) begin
        if (push) order[wr[{aw - 1}:0]] <= fn;
        if (rst) begin
            wr <= {aw + 1}'d0;
            rd <= {aw + 1}'d0;
        end else begin
            if (push) wr <= wr + {aw + 1}'d1;
            if (pop)  rd <= rd + {aw + 1}'d1;
        end
    end
endmodule
"""
    return "\n".join(m.built.verilog for m in members) + "\n" + top


def _emit_stream_bundle(members: list[Member]) -> str:
    """Module ``bundle`` of a bundle with streams (see the module docstring, "Streams"): the wrapper's stream mode
    around the cores.  State: ``cur`` (the function of the stream in progress), ``open_s`` (its elements are being sent:
    the end frame has not come), ``owed`` (end markers still to come out), and for the dataflow cores ``pend`` (elements
    taken whose result has not left) and ``mk`` (end frames taken whose marker has not been made).  A frame is taken
    when the bundle is idle (not open, nothing owed) or it is for ``cur``."""
    n = len(members)
    selw = max(1, (n - 1).bit_length())
    pw = _pay_width(members)
    rw = max(1, *(sum(f["width"] for f in m.out_fields) for m in members))
    decls, tgt_ready, df_flags, v_mux, e_mux, r_mux = _unused_pay(members), [], [], [], [], []
    for k, m in enumerate(members):
        pins = [".clk(clk)", ".rst(rst)", f".in_valid(c{k}_in_valid)", f".in_ready(c{k}_in_ready)"]
        if m.is_stream:
            pins.append(".in_end(in_end)")
        pins += [f".{f['name']}(pay[{f['offset'] + f['width'] - 1}:{f['offset']}])" for f in m.in_fields]
        pins += [f".out_valid(c{k}_out_valid)", f".out_ready(c{k}_out_ready)"]
        if m.is_stream:
            pins.append(f".out_end(c{k}_out_end)")
        pins += [f".{f['name']}(c{k}_o{j})" for j, f in enumerate(m.out_fields)]
        bits = sum(f["width"] for f in m.out_fields)
        pad = f"{rw - bits}'d0, " if rw > bits else ""
        sel = f"{selw}'d{k}"
        outs = "".join(f"    wire [{f['width'] - 1}:0] c{k}_o{j};\n" for j, f in enumerate(m.out_fields))
        res = "{" + pad + ", ".join(f"c{k}_o{j}" for j in reversed(range(len(m.out_fields)))) + "}"
        ins_text = ", ".join(f"{f['name']}[{f['width']}]" for f in m.in_fields)
        outs_text = ", ".join(f"{f['name']}[{f['width']}]" for f in m.out_fields)
        inst = f"    {m.graph.module} u_{k} ({', '.join(pins)});\n"
        if m.is_stream:
            decls.append(f"""\
    // {m.name}: a stream of ({ins_text}) -> ({outs_text})
    wire c{k}_in_valid = in_valid && may && tgt == {sel};
    wire c{k}_in_ready;
    wire c{k}_out_valid;
    wire c{k}_out_end;
    wire c{k}_out_ready = out_ready && cur == {sel};
{outs}    wire [{rw - 1}:0] c{k}_res = {res};
{inst}""")
            tgt_ready.append(f"tgt == {sel} ? c{k}_in_ready")
            v_mux.append(f"cur == {sel} ? c{k}_out_valid")
            e_mux.append(f"cur == {sel} ? c{k}_out_end")
            r_mux.append(f"cur == {sel} ? c{k}_res")
        else:
            decls.append(f"""\
    // {m.name}: {ins_text} -> {outs_text}
    // (a stream of one element: the result, then the end marker the bundle makes; an element waits for the last marker)
    wire c{k}_in_valid = in_valid && may && tgt == {sel} && !in_end && mk == 16'd0;
    wire c{k}_in_ready;
    wire c{k}_out_valid;
    wire c{k}_out_ready = out_ready && cur == {sel} && pend != 16'd0;
{outs}    wire [{rw - 1}:0] c{k}_res = {res};
{inst}""")
            tgt_ready.append(f"tgt == {sel} ? (in_end || (c{k}_in_ready && mk == 16'd0))")
            df_flags.append(sel)
            v_mux.append(f"cur == {sel} ? (pend != 16'd0 ? c{k}_out_valid : mk != 16'd0)")
            e_mux.append(f"cur == {sel} ? (pend == 16'd0 && mk != 16'd0)")
            r_mux.append(f"cur == {sel} ? (pend != 16'd0 ? c{k}_res : {rw}'d0)")

    def is_df(sig):
        return " || ".join(f"{sig} == {x}" for x in df_flags) or "1'b0"

    names = ", ".join(m.name for m in members)
    nl = "\n"
    return f"""\
// {BUNDLE_TOP}: {n} functions in one board design ({names}), generated by siliconize.
// A bundle with streams is a stream design on the link: every frame is one transfer, `fn` selects the function (an
// end frame goes to the function whose stream is open), one stream at a time.  siliconize/bundle.py.
module {BUNDLE_TOP} (
    input  wire clk,
    input  wire rst,
    input  wire in_valid,
    output wire in_ready,
    input  wire in_end,
    input  wire [{selw - 1}:0] fn,
    input  wire [{pw - 1}:0] pay,
    output wire out_valid,
    input  wire out_ready,
    output wire out_end,
    output wire [{rw - 1}:0] res,
    output wire busy
);
    reg  [{selw - 1}:0] cur;        // the function of the stream in progress
    reg         open_s;             // its elements are being sent (its end frame has not come)
    reg  [15:0] owed;               // end markers still to come out
    reg  [15:0] pend;               // dataflow elements taken, result not yet out
    reg  [15:0] mk;                 // dataflow end frames taken, marker not yet out

    wire [{selw - 1}:0] tgt = (in_end && open_s) ? cur : fn;
    wire may = (!open_s && owed == 16'd0) || tgt == cur;

{nl.join(decls)}
    wire tgt_ready = {" : ".join(tgt_ready)} : 1'b0;
    assign in_ready  = may && tgt_ready;
    assign out_valid = {" : ".join(v_mux)} : 1'b0;
    assign out_end   = {" : ".join(e_mux)} : 1'b0;
    assign res       = {" : ".join(r_mux)} : {rw}'d0;
    assign busy      = pend != 16'd0 || mk != 16'd0;

    wire push = in_valid && in_ready;
    wire pop  = out_valid && out_ready;
    wire tgt_df = {is_df("tgt")};
    wire cur_df = {is_df("cur")};
    wire add_el = push && !in_end && tgt_df;
    wire add_mk = push && in_end && tgt_df;
    wire del_el = pop && !out_end && cur_df;
    wire del_mk = pop && out_end && cur_df;
    always @(posedge clk) begin
        if (rst) begin
            cur    <= {selw}'d0;
            open_s <= 1'b0;
            owed   <= 16'd0;
            pend   <= 16'd0;
            mk     <= 16'd0;
        end else begin
            if (push) begin
                cur    <= tgt;
                open_s <= !in_end;
            end
            owed <= owed + {{15'd0, push && in_end}} - {{15'd0, pop && out_end}};
            pend <= pend + {{15'd0, add_el}} - {{15'd0, del_el}};
            mk   <= mk + {{15'd0, add_mk}} - {{15'd0, del_mk}};
        end
    end
endmodule
"""


class BundleGraph:
    """What the board wrapper, the testbenches and the simulated board need of a design (the attributes of an
    :class:`siliconize.ir.Graph` they read), for the bundle's three ports."""

    is_stream = False
    is_cycle = False
    weight_memory = None
    arg_shapes = out_shapes = None
    out_is_tuple = False
    warnings: list = []

    def __init__(self, members: list[Member]):
        n = len(members)
        selw = max(1, (n - 1).bit_length())
        pw = _pay_width(members)
        rw = max(sum(f["width"] for f in m.out_fields) for m in members)
        self.name = self.module = BUNDLE_TOP
        self.inputs = [SimpleNamespace(name=nm, attrs={"type": UInt[w]}, lo=0, hi=(1 << w) - 1)
                       for nm, w in (("fn", selw), ("pay", pw))]
        self.outputs = [("res", None, UInt[rw])]
        self.functions = [m.layout_entry() for m in members]
        lat = [m.graph.max_latency if m.built.sequential else m.built.plan.latency if m.built.plan else 1
               for m in members if not m.is_stream]
        self.max_latency = max(lat, default=1)
        self.is_stream = any(m.is_stream for m in members)         # (the link's stream mode; see the module docstring)
        if self.is_stream:       # the wrapper's barrier: cycles of silence after which the stream cores are empty ...
            from .stream import yield_latency

            self.drain_cycles = max((yield_latency(m.graph) for m in members if m.is_stream), default=1) + 3
            self.has_busy = True       # ... and `busy`: a function of numbers has a call inside (its latency may be long)


@dataclass
class Bundle:
    """Several compiled functions as one board design for `board`."""
    members: list[Member]
    board: str
    graph: BundleGraph = None
    verilog: str = ""

    def __post_init__(self):
        names = [m.name for m in self.members]
        if len(self.members) < 2:
            raise BundleError("a bundle needs at least two functions")
        if len(self.members) > protocol.MAX_FUNCTIONS:
            raise BundleError(f"at most {protocol.MAX_FUNCTIONS} functions fit in one bundle, got {len(names)}")
        dup = sorted({n for n in names if names.count(n) > 1})
        if dup:
            raise BundleError(f"two hardware functions are called {dup[0]!r} ({', '.join(str(m.source) for m in self.members if m.name == dup[0])}); "
                              "give them different names to put them on one board")
        if any(len(n) > protocol.MAX_NAME or not n.isascii() for n in names):
            raise BundleError(f"function names must be ASCII and at most {protocol.MAX_NAME} characters: {names}")
        mods: dict[str, str] = {}
        for m in self.members:
            for mod in _modules(m.built.verilog):
                if mod in mods and mods[mod] != m.name:
                    raise BundleError(f"{m.name} and {mods[mod]} both define a Verilog module {mod!r}; rename one function")
                mods[mod] = m.name
        if BUNDLE_TOP in mods:
            raise BundleError(f"a function is called {BUNDLE_TOP!r}, which the bundle's top level uses; rename it")
        self.graph = BundleGraph(self.members)
        self.verilog = emit_bundle(self.members)

    @property
    def names(self) -> list[str]:
        return [m.name for m in self.members]

    def layout(self, fifo_depth: int | None = None) -> dict:
        return bridge.layout(self.graph, boards.get(self.board), fifo_depth, self.verilog)

    @staticmethod
    def _calls(m: Member, count: int, seed: int):
        """Golden calls of a dataflow function: (packed arguments, expected ``(res,)`` rows)."""
        vecs, _ = generate_inputs(m.graph, count, seed)
        if len(vecs) > count:
            step = len(vecs) / count
            vecs = [vecs[int(i * step)] for i in range(count)]
        return [pack_word(v, m.in_fields) for v in vecs], [(pack_word(e, m.out_fields),) for e in golden_outputs(m.fn, m.graph, vecs)]

    def vectors(self, count: int, seed: int):
        """Golden vectors of every function, interleaved: (rows ``(fn, pay)``, rows ``(res,)``)."""
        per = [self._calls(m, count, seed) for m in self.members]
        ins, outs = [], []
        for i in range(max(len(w) for w, _ in per)):
            for k, (words, exp) in enumerate(per):
                if i < len(words):
                    ins.append((k, words[i]))
                    outs.append(exp[i])
        return ins, outs

    def streams(self, count: int, seed: int):
        """Golden streams of a bundle with streams, those of the functions interleaved: (streams of frames
        ``(fn, pay)``, their expected output frames ``(res,)``).  A dataflow function's call is a stream of one element."""
        from .stream import python_stream, stream_inputs

        per = []
        for k, m in enumerate(self.members):
            if m.is_stream:
                sts = stream_inputs(m.graph, count, seed)
                exp = [python_stream(m.fn, m.graph, st) for st in sts]
                per.append([([(k, pack_word(e, m.in_fields)) for e in st], [(pack_word(o, m.out_fields),) for o in out])
                            for st, out in zip(sts, exp)])
            else:
                words, outs = self._calls(m, count, seed)
                per.append([([(k, w)], [o]) for w, o in zip(words, outs)])
        rows = [p[i] for i in range(max(len(p) for p in per)) for p in per if i < len(p)]
        return [r[0] for r in rows], [r[1] for r in rows]

    def _write_streams(self, out: Path, design: str, vectors: int, seed: int, board_options):
        """:meth:`write` of a bundle with streams: the stream testbench, then the board files (golden streams for the host)."""
        from .stream import emit_stream_testbench, stream_vectors

        sin, sout = self.streams(vectors, seed)
        fin, fout, tb = f"{BUNDLE_TOP}_in.hex", f"{BUNDLE_TOP}_out.hex", f"tb_{BUNDLE_TOP}.v"
        fi, fo, ni, no = stream_vectors(self.graph, sin, sout)
        (out / fin).write_text(fi)
        (out / fout).write_text(fo)
        (out / tb).write_text(emit_stream_testbench(self.graph, ni, no, fin, fout, seed=seed))
        board_in, board_out = sin[:BOARD_STREAMS], sout[:BOARD_STREAMS]
        sin, sout = ([[list(e) for e in st] for st in x] for x in (sin, sout))
        board, files = steps.write_board(self.board, out, self.graph, design, sin, sout, True,
                                         tb_streams=(board_in, board_out), **board_options)
        gen = steps.Generated(design, tb, fin, sin, sout, False, None)
        return gen, board, files

    def write(self, out: Path, vectors: int, seed: int, **board_options):
        """Write the design, its testbench and vectors, and the board files into `out`; returns
        (steps.Generated, board, files) like the single-function flow (steps.write_dataflow + steps.write_board;
        `board_options`: its toolchains= and leds=)."""
        from .testbench import emit_testbench, vector_file

        out = Path(out)
        design, tb, vec = f"{BUNDLE_TOP}.v", f"tb_{BUNDLE_TOP}.v", f"{BUNDLE_TOP}_vectors.hex"
        (out / design).write_text(self.verilog)
        if self.graph.is_stream:
            return self._write_streams(out, design, vectors, seed, board_options)
        ins, outs = self.vectors(vectors, seed)
        (out / vec).write_text(vector_file(self.graph, ins, outs))
        latency = self.graph.max_latency
        (out / tb).write_text(emit_testbench(self.graph, len(ins), vec, latency))
        gen = steps.Generated(design, tb, vec, ins, outs, False, latency)
        board, files = steps.write_board(self.board, out, self.graph, design, ins, outs, False, **board_options)
        return gen, board, files


@dataclass
class Single:
    """One function as a board design: the ordinary single-function design (the same Verilog, wrapper and wire format
    as ``siliconize FILE --board B``), with the interface of :class:`Bundle` that the run flow needs."""
    member: Member
    board: str

    @property
    def members(self) -> list[Member]:
        return [self.member]

    @property
    def names(self) -> list[str]:
        return [self.member.name]

    @property
    def graph(self):
        return self.member.graph

    @property
    def verilog(self) -> str:
        return self.member.built.verilog

    def layout(self, fifo_depth: int | None = None) -> dict:
        return bridge.layout(self.graph, boards.get(self.board), fifo_depth, self.verilog)

    def write(self, out: Path, vectors: int, seed: int, **board_options):
        if self.member.is_stream:
            return self._write_stream(Path(out), vectors, seed, board_options)
        gen = steps.write_dataflow(self.member.compiled, self.member.built, Path(out), vectors, seed)
        board, files = steps.write_board(self.board, Path(out), self.graph, gen.design, gen.inputs, gen.expected, False,
                                         **board_options)
        return gen, board, files

    def _write_stream(self, out: Path, vectors: int, seed: int, board_options):
        """:meth:`write` of a stream function: the stream flow of ``siliconize FILE --board B``."""
        c = self.member.compiled
        sd = steps.generate_stream(c, out, vectors, seed, c.clock_mhz or getattr(c.graph, "clock", None))
        tb_in, tb_out = steps.board_stream_inputs(c, sd, seed)
        board, files = steps.write_board(self.board, out, c.graph, sd.design, [list(map(list, st)) for st in sd.streams],
                                         [list(map(list, o)) for o in sd.expected], True, tb_streams=(tb_in, tb_out),
                                         **board_options)
        return steps.Generated(sd.design, sd.tb, sd.fin, sd.streams, sd.expected, False, None), board, files


def hardware_functions(source) -> list[str]:
    """The names of the ``@siliconize.hardware`` functions of the program at `source`, in definition order."""
    from .frontend import load_module

    mod = load_module(source)
    return [n for n, f in vars(mod).items() if getattr(f, "__siliconize_hardware__", False)]


def design_of(members: list[Member], board: str):
    """The board design of these functions: the plain single-function design for one, a :class:`Bundle` for more."""
    return Single(members[0], board) if len(members) == 1 else Bundle(members, board)
