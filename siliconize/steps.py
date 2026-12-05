# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""The steps of a compile, as functions that return data: compile, build the Verilog, write the files, check the
design with the tools. The command line (siliconize.cli) prints what they return; the editor service
(siliconize.serve) turns it into JSON. Nothing here prints."""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field
from pathlib import Path

from . import boards, timing
from .board_design import board_defaults, compile_for_board, delay_family, delay_model_label, design_verilog
from .boards import bridge
from .fixed import port_formats
from .frontend import compile_file
from .scheduling import is_multicycle
from .testbench import emit_testbench, generate_inputs, golden_outputs, vector_file, write_cycles
from .tools import ToolResult, lint, simulate, synthesize
from .vendors.yosys_netlist import FAMILIES as NETLIST_FAMILIES


# --- compile -----------------------------------------------------------------------------------------------


@dataclass
class Compiled:
    """A compiled design: the graph, the compiler that holds the user's module, and how it was asked for."""
    graph: object
    compiler: object
    source: Path
    board: str | None = None
    clock_mhz: float | None = None          # the explicit clock (None: the function's own, else the board's)

    @property
    def top(self) -> str:
        return self.graph.name

    @property
    def kind(self) -> str:
        g = self.graph
        return "cycle" if getattr(g, "is_cycle", False) else "stream" if getattr(g, "is_stream", False) else "dataflow"


def compile_design(source, top=None, *, clock_mhz=None, lanes=None, multipliers=None, dividers=None,
                   example_args=None, margin=0, examples=(), board=None, run_program=True,
                   auto_lanes=True) -> Compiled:
    """Front end, range analysis and scheduling of `top` in `source`. Raises :class:`CompileError`.
    With a board and no `lanes`, the compiler picks the lane count of a loop design unless `auto_lanes` is False."""
    options = {k: v for k, v in dict(clock=clock_mhz, lanes=lanes, multipliers=multipliers,
                                     dividers=dividers).items() if v is not None}
    if not auto_lanes:
        options["auto_lanes"] = False
    kw = dict(example_args=example_args, margin=margin, observe=True, examples_files=examples, run_program=run_program)
    graph, compiler = (compile_for_board(source, top, board, options, clock_mhz, **kw) if board
                       else compile_file(source, top, options, **kw))
    return Compiled(graph, compiler, Path(source), board, clock_mhz)


def ports(graph) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """The input and output ports as (name, type) pairs (fixed-point formats where there are any)."""
    in_formats, out_formats = port_formats(graph)
    return ([(n.name, str(f or n.attrs["type"])) for n, f in zip(graph.inputs, in_formats)],
            [(name, str(f or t)) for (name, _, t), f in zip(graph.outputs, out_formats)])


def signature(graph) -> tuple[str, str]:
    """The input and output ports as ``name: type`` lists."""
    ins, outs = ports(graph)
    return ", ".join(f"{n}: {t}" for n, t in ins), ", ".join(f"{n}: {t}" for n, t in outs)


def operation_count(graph) -> int:
    return sum(1 for n in graph.live_nodes() if n.op not in ("input", "const"))


# --- a dataflow design -------------------------------------------------------------------------------------


@dataclass
class Built:
    """The Verilog of a dataflow design and how it was pipelined."""
    verilog: str
    plan: object                 # pipeline.Plan or None
    clock_mhz: float | None
    family: str                  # the delay model it was scheduled with ...
    model: str                   # ... as an estimate made with it is described (board_design.delay_model_label)
    sequential: bool
    header: str                  # the prototyping-mode (UNPROVEN) header every file carries


def build_dataflow(c: Compiled) -> Built:
    from .api import unproven_header

    verilog, plan, clock_mhz = design_verilog(c.graph, c.compiler, c.source.name, c.clock_mhz, c.board)
    return Built(verilog, plan, clock_mhz, delay_family(c.board), delay_model_label(c.board), is_multicycle(c.graph),
                 unproven_header(c.graph))


def build_stream(c: Compiled) -> Built:
    """The Verilog of a stream design as the CLI builds it (only the design: no files, no vectors)."""
    verilog, plan, clock_mhz = design_verilog(c.graph, c.compiler, c.source.name, c.clock_mhz, c.board)
    return Built(verilog, plan, clock_mhz, delay_family(c.board), delay_model_label(c.board), False, "")


@dataclass
class Generated:
    """The files of a dataflow design (names inside the output directory) and what was written into them."""
    design: str
    tb: str
    vec: str
    inputs: list
    expected: list
    exhaustive: bool
    latency: int | None
    cycles: list[int] | None = None      # multi-cycle designs: latency of each vector
    span: float | None = None            # multi-cycle designs: cycles of the back-to-back sample
    sample: int = 0                      # ... and how many vectors it had


def write_dataflow(c: Compiled, built: Built, out: Path, vectors: int, seed: int) -> Generated:
    graph, top = c.graph, c.top
    design, tb, vec = f"{top}.v", f"tb_{top}.v", f"{top}_vectors.hex"
    (out / design).write_text(built.verilog)
    inputs, exhaustive = generate_inputs(graph, vectors, seed)
    expected = golden_outputs(getattr(c.compiler.module, top), graph, inputs)
    (out / vec).write_text(vector_file(graph, inputs, expected))
    plan = built.plan
    latency = graph.max_latency if built.sequential else (plan.latency if plan else None)
    (out / tb).write_text(built.header + emit_testbench(graph, len(inputs), vec, latency))
    gen = Generated(design, tb, vec, inputs, expected, exhaustive, latency)
    if built.sequential:
        sample, gen.cycles = write_cycles(out / tb, graph, inputs)
        trace = graph.stream(sample)
        gen.span, gen.sample = trace[-1][1] - trace[0][0], len(sample)
    return gen


def run_proof(c: Compiled, built: Built, gen: Generated):
    """Prove that the generated Verilog equals the IR for every input (siliconize.formal)."""
    from . import formal

    return formal.prove(c.graph, built.verilog, gen.latency)


def verification_line(gen: Generated, proof=None) -> str:
    """How far the design is checked against its IR: simulation (exhaustive, or corner cases plus random vectors)
    and the formal proof (proved for every input, or why not)."""
    sim = "exhaustive" if gen.exhaustive else "random"
    if proof is None:
        return f"verification: simulation {sim}; formal proof not run (--prove)"
    return f"verification: simulation {sim}; formal proof {proof.status}" + ("" if proof.proved else f" ({proof.detail})")


def timing_lines(graph, plan, built: Built, clock_mhz: float | None) -> list[str]:
    """One to three lines: latency, estimated Fmax, and (without a clock) a hint when it is too slow."""
    if plan is not None:
        lines = [f"  timing: {plan.summary()}"]
        if plan.latency > 1:
            lines.append("    stage delays (ns): " + ", ".join(f"{d:.1f}" for d in plan.stage_delays)
                         + f"  (budget {plan.budget:.1f} ns per stage)")
        lines += [f"    {note}" for note in plan.notes]
        if not plan.meets:
            lines.append(f"    warning: estimated Fmax {plan.fmax_mhz:.1f} MHz is below {plan.clock_mhz:g} MHz")
        return lines
    period = timing.min_period(graph, built.family)
    line = f"  timing: latency 1 cycle, estimated Fmax {1000.0 / period:.1f} MHz ({built.model}, {period:.1f} ns)"
    if clock_mhz and period > 1000.0 / clock_mhz:
        line += f"\n    warning: probably too slow for {clock_mhz:g} MHz: add --clock {clock_mhz:g}MHz to pipeline it"
    return [line]


# --- a stream design ---------------------------------------------------------------------------------------


@dataclass
class StreamDesign:
    design: str
    tb: str
    fin: str
    fout: str
    plan: object
    verilog: str
    streams: list
    examples: list
    expected: list
    n_in: int
    n_out: int
    yield_period: float | None       # without a plan: the yield datapath's estimated period (ns)
    update_ns: float | None          # estimated register update (one cycle per element), None: no state
    update_warning: str | None
    clock_mhz: float | None
    update_plan: object = None       # a multi-cycle design: the pipelined datapath (pipeline.Plan); II = its latency


def generate_stream(c: Compiled, out: Path, vectors: int, seed: int, clock_mhz: float | None) -> StreamDesign:
    from .stream import emit_stream_testbench, example_streams, next_state_delay, python_stream, \
        stream_inputs, stream_vectors

    graph, top = c.graph, c.top
    design, tb = f"{top}.v", f"tb_{top}.v"
    fam = delay_family(c.board)
    verilog, plan, _ = design_verilog(graph, c.compiler, c.source.name, clock_mhz, c.board)
    (out / design).write_text(verilog)
    fn = getattr(c.compiler.module, top)
    examples = example_streams(c.compiler.module, graph)           # the program's own streams (real frames)
    streams = examples + stream_inputs(graph, vectors, seed)
    expected = [python_stream(fn, graph, st) for st in streams]
    fi, fo, ni, no = stream_vectors(graph, streams, expected)
    fin, fout = f"{top}_in.hex", f"{top}_out.hex"
    (out / fin).write_text(fi)
    (out / fout).write_text(fo)
    (out / tb).write_text(emit_stream_testbench(graph, ni, no, fin, fout, seed=seed))
    period = 1000.0 / clock_mhz if clock_mhz else None
    nd = next_state_delay(graph, fam)
    yield_period = None if plan is not None else timing.min_period(graph.yield_graph, fam)
    update_ns = update_warning = None
    if plan is not None:
        graph.warnings.extend(plan.warnings)
    if graph.front_plan is not None:
        graph.warnings.extend(graph.front_plan.warnings)
    if graph.state:
        fam_o = timing.family(fam)
        update_ns = nd + fam_o.reg_overhead + fam_o.input_delay
        if graph.update_plan is not None:        # a recurrence longer than the clock: k cycles per element
            update_ns = None
        elif period and update_ns > period:
            update_warning = (f"timing: the register update of {top} takes ~{update_ns:.1f} ns, more than the "
                              f"{period:.2f} ns period; it cannot be pipelined (it is the loop-carried dependency); "
                              "simplify it or lower the clock")
            graph.warnings.append(update_warning)
    return StreamDesign(design, tb, fin, fout, plan, verilog, streams, examples, expected, ni, no, yield_period,
                        update_ns, update_warning, clock_mhz, graph.update_plan)


def board_stream_inputs(c: Compiled, sd: StreamDesign, seed: int):
    """(inputs, expected) of the stream testbench of the board wrapper: ~200 elements, several FIFO chunks."""
    from .stream import python_stream, stream_inputs

    wm = getattr(c.graph, "weight_memory", None)
    if wm:      # weights in the board's external memory: the host sends the elements, the memory adds the weights
        import random

        from .boards import sdram

        fn = getattr(c.compiler.module, c.top)
        rng = random.Random(seed + 1)
        tb_in = [[(rng.randint(-128, 127),) for _ in range(wm["inputs"] * k)] for k in (2, 1)]
        return tb_in, [python_stream(fn, c.graph, sdram.interleave(st, wm)) for st in tb_in]
    tb_in = stream_inputs(c.graph, 200, seed + 1)
    if sd.examples:                                       # ... and the start of the program's longest stream
        tb_in.insert(0, max(sd.examples, key=len)[:200])
    fn = getattr(c.compiler.module, c.top)
    return tb_in, [python_stream(fn, c.graph, st) for st in tb_in]


# --- a cycle-level design ----------------------------------------------------------------------------------


@dataclass
class CycleDesign:
    design: str
    tb: str
    rows: list
    expected: list
    stim: object
    est_ns: float
    period_ns: float


def generate_cycle(c: Compiled, out: Path, vectors: int, seed: int, simulator: str) -> CycleDesign:
    from . import cycle, stimulus
    from .stream import next_state_delay

    graph, top = c.graph, c.graph.top
    design, tb, fin, fout = f"{top}.v", f"tb_{top}.v", f"{top}_in.hex", f"{top}_out.hex"
    fn = getattr(c.compiler.module, top)
    (out / design).write_text(cycle.emit_cycle(graph, c.source.name + ":" + top))
    stim = stimulus.stimulus(fn, graph, vectors, seed, out / "stimulus", (out / design).read_text(), simulator)
    rows = stim.rows
    expected = cycle.run_cycles(fn, rows, graph.clock_hz)
    fi, fo = cycle.cycle_vectors(graph, rows, expected)
    (out / fin).write_text(fi)
    (out / fout).write_text(fo)
    (out / tb).write_text(cycle.emit_cycle_testbench(graph, len(rows), fin, fout))
    fam_o = timing.family(delay_family(c.board))
    parts = [p.graph for p in graph.processes] if hasattr(graph, "processes") else [graph]   # (concurrent processes)
    est = max(next_state_delay(p, delay_family(c.board)) for p in parts) + fam_o.reg_overhead + fam_o.input_delay
    return CycleDesign(design, tb, rows, expected, stim, est, 1e9 / graph.clock_hz)


def write_cycle_board(c: Compiled, out: Path, design: str, toolchains):
    """(board, files, exchanges) of the pin-level board wrapper of a cycle-level design. Raises ValueError."""
    from .boards import pins

    graph, top = c.graph, c.graph.top
    fn = getattr(c.compiler.module, top)
    board = boards.get(c.board)
    exchanges = []
    if {"uart_rx", "uart_tx"} <= {n for n, _ in graph.specs}:
        exchanges = pins.uart_exchanges(fn, graph.specs, pins.DEFAULT_SENDS, board.baud, board.clock_hz)
    return board, pins.write_files(out, graph, board, design, exchanges, toolchains), exchanges


# --- board files -------------------------------------------------------------------------------------------


def write_board(board_name: str, out: Path, graph, design: str, inputs, outputs, stream: bool, *, toolchains=None,
                leds: bool = False, **kw):
    """The board top level, constraints, build scripts, board testbench and host layout. Returns (board, files).
    Raises ValueError for an unknown toolchain."""
    from .vendors import flows

    board = boards.get(board_name)
    tcs = toolchains or list(board.toolchains)
    for tc in tcs:
        if tc not in flows.ALL:
            raise ValueError(f"unknown toolchain {tc!r} (known: {', '.join(flows.ALL)})")
    files = bridge.write_files(out, graph, board, design, inputs, outputs, leds=leds, toolchains=tcs, **kw)
    return board, files


# --- the checks --------------------------------------------------------------------------------------------


@dataclass
class FitReport:
    status: str                   # "skipped" (no device / cycle design), "unavailable" (no Yosys), "checked"
    device: str | None = None
    fit: object = None            # fit.Fit

    @property
    def refused(self) -> bool:
        return self.status == "checked" and self.fit.enforced and not self.fit.fits


def check_fit(out: Path, design: str, board_files, board) -> FitReport:
    """The LUT estimate of the whole board design against the board's device (see siliconize.fit)."""
    from . import fit

    device = board_defaults(board.name).get("fit")
    if device is None:
        return FitReport("skipped")
    layout = json.loads((out / board_files["layout"]).read_text())
    if layout.get("kind") == "pins":     # a cycle-level design has no bridge frames to size (not estimated yet)
        return FitReport("skipped", device)
    f = fit.check(out, design, board_files["wrapper"], board.top, device, board)
    return FitReport("unavailable", device) if f is None else FitReport("checked", device, f)


# The Yosys netlist family whose cell models simulate a board's FPGA (boards without one: no netlist step).
_NETLIST_FAMILY = {"spartan6": "xc6s", "artix7": "xc7", "ice40": "ice40", "ecp5": "ecp5", "gw1n": "gowin"}

ACTIONS = ("lint", "sim", "netlist", "portability", "timing", "synth", "build")


def netlist_family(board) -> str | None:
    """The Yosys netlist family whose cell models simulate the board's FPGA (None: there is none)."""
    family = "ice40up" if "UP5K" in board.part else _NETLIST_FAMILY.get(board.family)
    return family if family in NETLIST_FAMILIES else None


def default_chain(args, board):
    """`--board` with no action switch checks the design with the open-source tools: lint, RTL and board
    simulation and, unless --quick, the Yosys netlist simulation for the board's FPGA family. The vendor
    tools (--netlist ise, --timing ise) run only when asked. Returns a copy of the arguments with those
    switches set, and the note to print when the netlist step has no family (else None)."""
    args = copy.copy(args)
    args.lint = args.sim = True
    note = None
    if not args.quick:
        family = netlist_family(board)
        if family:
            args.netlist = f"yosys-{family}"
        else:
            note = f"netlist simulation: SKIPPED, no Yosys netlist check for {board.title} ({board.family})"
    return args, note


def run_lint(out: Path, design: str, top: str) -> ToolResult:
    return lint(out, design, top)


def run_simulation(out: Path, design: str, tb: str, top: str, simulator: str = "auto", vcd: bool = False) -> ToolResult:
    return simulate(out, design, tb, top, simulator, vcd)


def run_board_simulation(out: Path, design: str, board_files, board, simulator: str = "auto",
                         vcd: bool = False) -> ToolResult:
    return simulate(out, f"{design} {board_files['wrapper']}", board_files["tb"], board.top, simulator, vcd)


def vendor_module(name: str):
    """The module of the vendor flow `name` (``ise``, ``quartus``, ``vivado``): netlist_check, timing_check, *_LABEL, ..."""
    import importlib

    return importlib.import_module(f".vendors.{name}", __package__)


VENDORS = ("ise", "quartus", "vivado")


def run_netlist(out: Path, design: str, top: str, tb: str, netlist: str) -> ToolResult:
    """Synthesize with the vendor tool (``ise``, ``quartus``, ``vivado``) or Yosys (``yosys-<family>``) and simulate the netlist."""
    if netlist in VENDORS:
        return vendor_module(netlist).netlist_check(out, design, top, tb)
    from .vendors import yosys_netlist

    return yosys_netlist.netlist_check(out, design, top, tb, netlist.removeprefix("yosys-"))


def run_portability(out: Path, design: str, top: str):
    from .portability import check

    return check(out, design, top)


def run_synth(out: Path, design: str, top: str, target: str, board_files=None, board=None) -> ToolResult:
    """Yosys synthesis of the design (with the board wrapper, when there is one)."""
    if board_files:
        from .vendors import flows

        return synthesize(out, f"{design} {board_files['wrapper']}", board.top, target, command=flows.board_synth(board) if target == board.synth else None)
    return synthesize(out, design, top, target)


def build_flows(out: Path, board, board_files) -> tuple[list, list[str]]:
    """Run the board's tested build flows. Returns ([(toolchain, FlowResult)], the flows it cannot run)."""
    from .vendors import flows

    runnable = [tc for tc in board_files["flows"] if tc in flows.TESTED]
    return [(tc, flows.run_flow(out, board, tc)) for tc in runnable], list(board_files["flows"])


@dataclass
class VendorTiming:
    kind: str                     # "flow" (cycle design: the build's report), "skipped", "not-applicable", "harness"
    ok: bool
    result: object = None
    reason: str = ""


def vendor_timing(out: Path, design: str, graph, board_files, board, vendor: str, clock_mhz) -> VendorTiming:
    """The vendor's place and route and timing verdict. The register harness it uses wraps a dataflow design's
    ports; a cycle-level design has pins instead, so its timing is the board build's own report (the vendor flow
    of --board, when it has one) rather than a harness result."""
    from .vendors import flows

    tool = vendor_module(vendor)
    if getattr(graph, "is_cycle", False):
        if board_files and vendor in board_files["flows"]:
            reason = tool.timing_available()
            if reason:
                return VendorTiming("skipped", False, reason=reason)
            r = flows.run_flow(out, board, vendor)
            return VendorTiming("flow", r.ok and r.timing_met is not False, r)
        return VendorTiming("not-applicable", True)
    r = tool.timing_check(out, design, graph, clock_mhz or 50.0)
    return VendorTiming("harness", r.ok, r)
