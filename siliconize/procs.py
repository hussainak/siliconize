# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""Several concurrent processes on the pins of one design.

A cycle-level generator (siliconize/cycle.py) is one process.  A *system* is a function whose parameters are the
design's pins, like a cycle-level design, but that does not ``yield``: it creates the channels and returns its
processes, each a call of a cycle-level generator with the pins and channel ports it works on::

    def receiver(uart_rx: In[UInt[1], 1], data: Out[UInt[8]], push: Out[UInt[1]], full: In[UInt[1]]):
        while True:
            word = yield from receive_byte(uart_rx)
            yield from put(data, push, full, word & 255)

    def sender(head: In[UInt[8]], valid: In[UInt[1]], pop: Out[UInt[1]], uart_tx: Out[UInt[1], 1]):
        while True:
            byte = yield from get(head, valid, pop)
            yield from send_byte(uart_tx, byte)

    def echo(uart_rx: In[UInt[1], 1], uart_tx: Out[UInt[1], 1]):
        ch = Channel(UInt[8], 4)                       # a FIFO of four bytes
        return [receiver(uart_rx, ch.data, ch.push, ch.full), sender(ch.head, ch.valid, ch.pop, uart_tx)]

Semantics (the Python model, :class:`siliconize.cycle.CycleSim` / ``run_cycles`` on the system function, and the
hardware are the same, cycle by cycle):

* Every process is clocked every cycle: one ``next()`` per process per clock, in the order of the list.  Each is
  compiled by the cycle-level compiler as it is (its own state machine, range analysis, netlist checks).
* Everything between processes is registered, so the order does not matter: in cycle k a process sees the
  channels as the clock edge that ended cycle k-1 left them, and a channel takes ``data`` / ``push`` / ``pop`` as
  the processes' output registers hold them in cycle k (written in cycle k-1).
* A channel is a FIFO of ``depth`` words (default 2; 1 is a one-word mailbox).  At a clock edge ``pop`` removes the
  oldest word if there is one, and ``push`` appends ``data`` if the channel was not full (a push into a full
  channel is dropped, a pop of an empty one does nothing).  ``head`` is the oldest word (0 when empty), ``valid`` =
  not empty, ``full`` = ``depth`` words.  ``data`` / ``push`` belong to one producer, ``pop`` to one consumer
  (``Out`` pins of theirs, initial value 0); ``head`` / ``valid`` / ``full`` may be read by any process
  (``In`` pins, no synchroniser: the same clock).
* ``yield from put(data, push, full, v)`` waits for room and sends `v`; ``v = yield from get(head, valid, pop)``
  waits for a word and takes it: two cycles per word each.
* The design's pins: an ``In`` pin may go to any number of processes (each has its own synchroniser, so they all
  see the same values), an ``Out`` or ``OpenDrain`` pin to exactly one; a process's pin must have the same
  annotation (type and initial value) as the design's pin it is given.  The board binds the design's pins by name
  as for any cycle-level design.

Hardware: one Verilog module per process (`<top>_<process>`), one per channel (`<top>_ch<i>`), and the top level
`<top>` with the design's pins that instantiates them, all on one clock and reset.
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass, field
from pathlib import Path

from . import srcmap
from .cycle import Pin, PinType, clocked, emit_cycle, input_pins, output_pins, pin_ports, pin_specs, pname, \
    port_decls, top_ports
from .types import HWType, UInt
from .verilog import verilog_name

CHANNEL_INPUTS = ("data", "push", "pop")        # written by a process (its Out pins)
CHANNEL_OUTPUTS = ("head", "valid", "full")     # read by processes (their In pins)


class Channel:
    """A FIFO of `depth` words of type `typ` between processes (see the module docstring); its ports
    ``data``, ``push``, ``full`` (producer side), ``head``, ``valid``, ``pop`` (consumer side) are given to the
    processes as pins."""

    def __init__(self, typ: HWType, depth: int = 2):
        if not isinstance(typ, HWType):
            raise TypeError(f"a channel needs a hardware type such as UInt[8], got {typ!r}")
        if not isinstance(depth, int) or isinstance(depth, bool) or depth < 1:
            raise ValueError(f"the depth of a channel is a whole number of words, at least 1: got {depth!r}")
        self.typ, self.depth = typ, depth
        for n in CHANNEL_INPUTS + CHANNEL_OUTPUTS:
            t = typ if n in ("data", "head") else UInt[1]
            pin = Pin(n, PinType("out" if n in CHANNEL_INPUTS else "in", t))
            pin.channel = self
            setattr(self, n, pin)
        self.words: list[int] = []

    def __repr__(self):
        return f"Channel({self.typ!r}, {self.depth})"

    def clock(self):
        """The clock edge (Python model): take this cycle's pop / push / data, then show the new state."""
        n = len(self.words)
        if self.pop.drive == 1 and n > 0:
            self.words.pop(0)
        if self.push.drive == 1 and n < self.depth:
            self.words.append(self.data.drive)
        for p in (self.data, self.push, self.pop):
            p.drive = p.pending
        self.head.seen = self.words[0] if self.words else 0
        self.valid.seen = int(bool(self.words))
        self.full.seen = int(len(self.words) == self.depth)


def put(data, push, full, value):
    """Send `value` into a channel (its ``data``, ``push``, ``full`` ports): waits while it is full; two cycles."""
    while full.value == 1:
        yield
    data.value = value
    push.value = 1
    yield
    push.value = 0
    yield


def get(head, valid, pop):
    """Take the oldest word of a channel (its ``head``, ``valid``, ``pop`` ports): waits for one; two cycles."""
    while valid.value == 0:
        yield
    value = head.value
    pop.value = 1
    yield
    pop.value = 0
    yield
    return value


# ---------------------------------------------------------------------------------------------
# Elaboration: what the system function returned
# ---------------------------------------------------------------------------------------------
def elaborate(made, name: str) -> list:
    """[(generator, its function, {parameter: the pin or channel port passed})] of the processes a system
    function `name` returned."""
    try:
        items = list(made)
    except TypeError:
        raise TypeError(f"{name} must return the list of its processes, e.g. [rx(uart_rx, ch.data, ch.push, "
                        "ch.full), tx(ch.head, ch.valid, ch.pop, uart_tx)]") from None
    if not items:
        raise TypeError(f"{name} returns no processes")
    out = []
    for g in items:
        if not inspect.isgenerator(g) or inspect.getgeneratorstate(g) != inspect.GEN_CREATED:
            raise TypeError(f"{name}: every process is a call of a cycle-level generator function (not started), "
                            f"got {g!r}")
        fn = next((f for f in g.gi_frame.f_globals.values() if inspect.isfunction(f) and f.__code__ is g.gi_code), None)
        if fn is None:
            raise TypeError(f"{name}: process {g.gi_code.co_name} must be a generator function defined at module level")
        out.append((g, fn, dict(inspect.getgeneratorlocals(g))))
    return out


def channels_of(procs) -> list[Channel]:
    """The channels the processes use, in order of appearance."""
    found: list[Channel] = []
    for _, _, bound in procs:
        for obj in bound.values():
            ch = getattr(obj, "channel", None)
            if ch is not None and all(ch is not c for c in found):
                found.append(ch)
    return found


def core_row(fn, bound) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """(the input row the compiled core of process `fn` sees this cycle, its output registers this cycle)."""
    specs = pin_specs(fn)
    ins = tuple(bound[n].seen for n, _ in input_pins(specs)) or (0,)
    return ins, tuple(bound[n].drive for n, _ in output_pins(specs))


# ---------------------------------------------------------------------------------------------
# The compiled system
# ---------------------------------------------------------------------------------------------
@dataclass
class Process:
    name: str                   # its Verilog module
    fn: object                  # the generator function
    graph: object               # its compiled cycle-level design (siliconize.cycle.make_graph)
    conn: dict                  # parameter -> ("pin", design pin) | ("net", channel index, port)
    internal: frozenset = field(default_factory=frozenset)     # its input pins fed by a channel


class SystemGraph:
    """A compiled system: what the CLI, the testbenches and the board wrapper use of a cycle-level design
    (``top``, ``specs``, ``clock_hz``), plus the processes and channels."""

    is_cycle = is_stream = True          # (like a single process: never pipelined, see cycle.make_graph)
    family = "spartan6"

    @property
    def clock(self):
        return None

    @clock.setter
    def clock(self, _value):
        pass

    def __init__(self, top, specs, clock_hz_, processes, channels):
        self.top = self.name = top
        self.specs, self.clock_hz = specs, clock_hz_
        self.processes, self.channels = processes, channels
        self.warnings = [w for p in processes for w in p.graph.warnings]

    def describe(self) -> list[str]:
        lines = [f"{len(self.processes)} concurrent processes, {len(self.channels)} channel(s), one clock"]
        for p in self.processes:
            conn = ", ".join(f"{k}={v[1] if v[0] == 'pin' else f'ch{v[1]}.{v[2]}'}" for k, v in p.conn.items())
            lines.append(f"process {p.name} ({p.fn.__name__}: {conn})")
            lines += [f"  {line}" for line in p.graph.describe()]
        lines += [f"channel ch{i}: FIFO of {ch.depth} x {ch.typ!r}" for i, ch in enumerate(self.channels)]
        return lines

    def dump(self) -> str:
        return "\n".join(f"// process {p.name}\n{p.graph.dump()}" for p in self.processes)


def compile_system(c, fdef, top: str, specs, clock_mhz, hz: int) -> SystemGraph:
    """Elaborate the system function `top` (run it with the design's pins), check how the processes are connected
    and compile every process with the cycle-level compiler."""
    from .cycle import compile_cycle
    from .frontend import Compiler

    fn = getattr(c.module, top)
    pins = {n: Pin(n, t) for n, t in specs}
    try:
        with clocked(hz):
            procs = elaborate(fn(*pins.values()), top)
    except (TypeError, ValueError) as exc:
        raise c.error(str(exc), fdef) from None
    top_of = {id(p): n for n, p in pins.items()}
    spec_of = dict(specs)
    channels = channels_of(procs)
    driver: dict = {}                 # design pin / (channel, port) -> the process that drives it
    compilers = {Path(c.path).resolve(): c}
    names = [f.__name__ for _, f, _ in procs]
    processes = []

    def claim(key, who, what):
        if key in driver:
            raise c.error(f"{what} is driven by two processes ({driver[key]} and {who})", fdef)
        driver[key] = who

    for i, (_, pfn, bound) in enumerate(procs):
        name = f"{top}_{pfn.__name__}" + (str(names[:i].count(pfn.__name__)) if names.count(pfn.__name__) > 1 else "")
        try:
            pspecs = pin_specs(pfn)
        except TypeError as exc:
            raise c.error(str(exc), fdef) from None
        conn = {}
        for pn, pt in pspecs:
            obj, what = bound[pn], f"process {pfn.__name__}, pin {pn!r}"
            if id(obj) in top_of:
                tn = top_of[id(obj)]
                tt = spec_of[tn]
                if (pt.kind, pt.typ, pt.init) != (tt.kind, tt.typ, tt.init):
                    raise c.error(f"{what} is {pt!r} but is given the design's pin {tn}: {tt!r} (they must be the same)",
                                  fdef)
                if pt.kind != "in":
                    claim(tn, pfn.__name__, f"pin {tn}")
                conn[pn] = ("pin", tn)
            elif any(getattr(obj, "channel", None) is ch for ch in channels):
                k = next(j for j, ch in enumerate(channels) if obj.channel is ch)
                want = "out" if obj.name in CHANNEL_INPUTS else "in"
                if pt.kind != want or pt.typ != obj.spec.typ or (want == "out" and pt.init != 0):
                    need = f"Out[{obj.spec.typ!r}] (initial value 0)" if want == "out" else f"In[{obj.spec.typ!r}]"
                    raise c.error(f"{what} is {pt!r} but is given ch{k}.{obj.name}, which needs {need}", fdef)
                if want == "out":
                    claim((k, obj.name), pfn.__name__, f"ch{k}.{obj.name}")
                conn[pn] = ("net", k, obj.name)
            else:
                raise c.error(f"{what} is given {obj!r}: give it a pin of {top} or a channel port (ch.data, ch.push, "
                              "ch.full, ch.head, ch.valid, ch.pop)", fdef)
        path = Path(inspect.getsourcefile(pfn)).resolve()
        pc = compilers.get(path) or compilers.setdefault(path, Compiler(path))
        pfdef = pc.functions.get(pfn.__name__)
        if pfdef is None:
            raise c.error(f"process {pfn.__name__}: not found in {path}", fdef)
        pann = inspect.get_annotations(getattr(pc.module, pfn.__name__), eval_str=True)
        g = compile_cycle(pc, pfdef, name, pann, clock_mhz)
        if getattr(g, "processes", None) is not None:
            raise c.error(f"process {pfn.__name__} is itself a system: list its processes here instead", fdef)
        internal = frozenset(pn for pn, x in conn.items() if x[0] == "net")
        processes.append(Process(name, pfn, g, conn, internal & {n for n, _ in input_pins(pspecs)}))
    for n, t in specs:
        if t.kind != "in" and n not in driver:
            raise c.error(f"pin {n} is not given to any process", fdef)
    for k, ch in enumerate(channels):
        for port in CHANNEL_INPUTS:
            if (k, port) not in driver:
                raise c.error(f"ch{k}.{port} is not given to any process (a channel needs a producer for data and "
                              "push and a consumer for pop)", fdef)
    return SystemGraph(top, specs, hz, processes, channels)


def run_processes_ir(g: SystemGraph, fn, rows) -> list[tuple[list, list]]:
    """Every process's compiled core (IR) on what it saw in the Python model of the system for input `rows`:
    [(IR output rows, Python output rows)] per process; equal rows in every cycle mean IR = Python."""
    from .cycle import CycleSim

    sim = CycleSim(fn, g.clock_hz, trace=True)
    for row in rows:
        sim.step(row)
    out = []
    for i, p in enumerate(g.processes):
        ins = [cyc[i][0] for cyc in sim.trace]
        outs = [cyc[i][1] for cyc in sim.trace]
        out.append(([tuple(r) for r in p.graph.run_stream(ins)], outs))
    return out


# ---------------------------------------------------------------------------------------------
# Verilog
# ---------------------------------------------------------------------------------------------
def emit_channel(name: str, ch: Channel) -> str:
    """The FIFO of a channel: a ring buffer of `depth` registers, a read and a write pointer and a count."""
    from .verilog import decl

    d, t = ch.depth, ch.typ
    aw, cw = max(1, (d - 1).bit_length()), d.bit_length()

    def step(r):
        return f"{r} <= ({r} == {aw}'d{d - 1}) ? {aw}'d0 : {r} + {aw}'d1;"

    return f"""\
// Channel `{name}` (siliconize/procs.py): a FIFO of {d} x {t!r} between two processes.  At a clock edge `pop` removes
// the oldest word (if any) and `push` appends `data` (if the FIFO was not full); `head` is the oldest word, 0 when empty.
`default_nettype none
module {name} (
    input  wire clk,
    input  wire rst,
    input  wire {decl(t)} data,
    input  wire push,
    output wire full,
    output wire {decl(t)} head,
    output wire valid,
    input  wire pop
);
    reg  {decl(t)} mem [0:{d - 1}];
    reg  [{aw - 1}:0] rd, wr;
    reg  [{cw - 1}:0] count;
    wire do_pop = pop && count != {cw}'d0;
    wire do_push = push && count != {cw}'d{d};
    always @(posedge clk) begin
        if (do_push) mem[wr] <= data;
    end
    always @(posedge clk) begin
        if (rst) begin
            rd <= {aw}'d0;
            wr <= {aw}'d0;
            count <= {cw}'d0;
        end else begin
            if (do_push) {step("wr")}
            if (do_pop) {step("rd")}
            if (do_push && !do_pop) count <= count + {cw}'d1;
            else if (do_pop && !do_push) count <= count - {cw}'d1;
        end
    end
    assign valid = count != {cw}'d0;
    assign full = count == {cw}'d{d};
    assign head = valid ? mem[rd] : {t.width}'d0;
endmodule
`default_nettype wire
"""


@srcmap.emitter
def emit_system(g: SystemGraph, source: str = "") -> str:
    """Verilog of a system: every process (a cycle-level design, its channel inputs without a synchroniser),
    every channel, and the top level `<top>` with the design's pins."""
    from .verilog import Namer, decl

    src = source or g.top
    parts = [emit_cycle(p.graph, f"{src}, process {p.fn.__name__}", p.internal) for p in g.processes]
    parts += [emit_channel(f"{g.top}_ch{k}", ch) for k, ch in enumerate(g.channels)]
    ports = top_ports(g.specs)
    nm = Namer([n for n, _, _ in ports])
    wires = {(k, port): nm.fresh(f"ch{k}_{port}") for k in range(len(g.channels))
             for port in CHANNEL_INPUTS + CHANNEL_OUTPUTS}
    read = {x[1:] for p in g.processes for pn, x in p.conn.items() if x[0] == "net" and pn in p.internal}
    unread = any((k, port) not in read for k in range(len(g.channels)) for port in CHANNEL_OUTPUTS)
    L = [f"// Top level of `{g.top}` (siliconize/procs.py): {len(g.processes)} concurrent processes and "
         f"{len(g.channels)} channel(s) on one clock;",
         "// every process is the cycle-level design above, every channel a FIFO.",
         "`default_nettype none",
         f"module {verilog_name(g.top)} (", ",\n".join(port_decls(ports)), ");"]
    if unread:
        L.append("    /* verilator lint_off UNUSEDSIGNAL */      // a channel output no process reads")
    for k, ch in enumerate(g.channels):
        for port in CHANNEL_INPUTS + CHANNEL_OUTPUTS:
            t = ch.typ if port in ("data", "head") else UInt[1]
            L.append(f"    wire {decl(t)} {wires[(k, port)]};")
    if unread:
        L.append("    /* verilator lint_on UNUSEDSIGNAL */")
    for p in g.processes:
        conns = [".clk(clk)", ".rst(rst)"]
        for vname, _, _, sn in pin_ports(pin_specs(p.fn)):
            x = p.conn[sn]
            if x[0] == "net":
                conns.append(f".{vname}({wires[x[1:]]})")
            else:                                # the design's pin (an open-drain one: its _i / _low ports)
                conns.append(f".{vname}({pname(x[1]) if vname == pname(sn) else x[1] + vname[len(sn):]})")
        L.append(f"    {p.name} {nm.fresh('u_' + p.fn.__name__)} ({', '.join(conns)});")
    for k in range(len(g.channels)):
        conns = [".clk(clk)", ".rst(rst)"] + [f".{port}({wires[(k, port)]})" for port in CHANNEL_INPUTS + CHANNEL_OUTPUTS]
        L.append(f"    {g.top}_ch{k} {nm.fresh(f'u_ch{k}')} ({', '.join(conns)});")
    L += ["endmodule", "`default_nettype wire"]
    parts.append("\n".join(L) + "\n")
    return "\n".join(parts)


__all__ = ["Channel", "put", "get", "compile_system", "emit_system", "run_processes_ir", "SystemGraph"]
