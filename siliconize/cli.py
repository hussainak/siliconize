# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""Command line interface: python -m siliconize program.py [--top fn] [--sim] [--synth ice40]"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__, boards, formal, steps
from .board_design import delay_model_label
from .frontend import CompileError
from .tools import SYNTH_TARGETS
from .verilog import verilog_name
from .vendors.yosys_netlist import FAMILIES as NETLIST_FAMILIES


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="siliconize", description="Compile a Python function into Verilog for FPGAs.",
                                epilog="other commands: `siliconize run [--board B] [--port P] FILE [ARGS]` (run a whole program, its "
                                       "@siliconize.hardware functions on the board), "
                                       "`siliconize doctor [--json]` (which tools are installed, what "
                                       "each feature needs) and `siliconize serve` (the editor service, JSON-RPC on "
                                       "stdio; docs/SERVICE_PROTOCOL.md)")
    p.add_argument("source", type=Path, nargs="?", help="Python file containing the function")
    p.add_argument("--top", help="function to compile (default: the only public function with a fully annotated signature)")
    p.add_argument("-o", "--out", type=Path, default=Path("build"), help="output directory (default: build/)")
    p.add_argument("--sim", action="store_true", help="run the generated testbench (with --board, also the board-level one)")
    p.add_argument("--simulator", choices=["auto", "iverilog", "verilator"], default="auto")
    p.add_argument("--vcd", action="store_true",
                   help="with --sim: also write the waveforms of the testbench run to <top>.vcd in the output "
                        "directory (with --board, the board-level run to <board top>.vcd); view them in GTKWave "
                        "or Surfer. The design Verilog is unchanged (only a copy of the testbench dumps).")
    p.add_argument("--lint", action="store_true", help="lint the generated Verilog with verilator -Wall")
    p.add_argument("--netlist", choices=[*steps.VENDORS] + [f"yosys-{f}" for f in NETLIST_FAMILIES],
                   help="synthesize with the vendor tool (ise: Xilinx XST, quartus: Intel Quartus, vivado: AMD Vivado) or Yosys for one "
                        "family, and simulate "
                        "ITS netlist with the family's cell models against the Python vectors")
    p.add_argument("--prove", action="store_true",
                   help="prove with the Yosys SAT solver that the generated Verilog equals the IR for EVERY input "
                        "(combinational and pipelined designs; a timeout is reported as not proved)")
    p.add_argument("--portability", action="store_true",
                   help="check the design against the portable Verilog subset and parse it with every front end")
    p.add_argument("--synth", choices=sorted(SYNTH_TARGETS), help="synthesize with Yosys for an FPGA family")
    p.add_argument("--board", choices=boards.names(), metavar="BOARD",
                   help="also generate a board top level, constraints and build scripts (see --list-boards), "
                        "and check the design with the open-source tools: lint, RTL and board simulation and the "
                        "Yosys netlist simulation for the board's FPGA family (--quick skips the last; an "
                        "explicit action switch below runs just that action; the optional vendor flows "
                        "are --netlist ise|quartus|vivado / --timing ise|quartus|vivado / --build)")
    p.add_argument("--bundle", action="store_true",
                   help="with --board: build ALL the @siliconize.hardware functions of the file as one board design "
                        "(one core each, a function select in the call frame; siliconize/bundle.py)")
    p.add_argument("--list-boards", action="store_true", help="list the known boards and their build flows")
    p.add_argument("--toolchain", action="append", metavar="NAME",
                   help="with --board: generate only these build flows (repeatable; default: all of the board's)")
    p.add_argument("--quick", action="store_true",
                   help="with --board and no action switch: skip the Yosys netlist simulation (lint and the "
                        "RTL and board simulations still run)")
    p.add_argument("--build", action="store_true",
                   help="with --board: run the board's tested build flow(s) to a bitstream and report Fmax/resources")
    p.add_argument("--leds", action="store_true", help="with --board: show the low bits of each result on the LEDs")
    p.add_argument("--timing", choices=[*steps.VENDORS],
                   help="place and route with the vendor tool and report whether the clock "
                        "is met (the --clock, else the function's @schedule(clock=), else the board's clock; "
                        "50 MHz with no board), with the worst slack")
    p.add_argument("--strict", action="store_true", help="treat warnings (e.g. possible overflow) as errors")
    p.add_argument("--dump-ir", action="store_true", help="print the optimized dataflow graph")
    g = p.add_argument_group("advanced overrides (never required: inferred from the program and the board)")
    g.add_argument("--clock", help="target clock, e.g. 50MHz, 20ns or 50 (MHz) (default: the board's clock, else "
                                   "unchanged, latency 1); single-cycle designs are pipelined, loop designs scheduled "
                                   "to meet it")
    g.add_argument("--lanes", type=int, metavar="N",
                   help="N copies of a multi-cycle design working on consecutive inputs (results stay in order)")
    g.add_argument("--no-auto-lanes", dest="auto_lanes", action="store_false",
                   help="with --board and no --lanes, the compiler picks the lane count of a loop design (as many "
                        "copies as the link can feed and the device holds); this switch means one lane")
    g.add_argument("--max-multipliers", type=int, metavar="N",
                   help="time-multiplex at most N multipliers (default: the board device's DSP blocks)")
    g.add_argument("--max-dividers", type=int, metavar="N", help="time-multiplex at most N dividers")
    g.add_argument("--vectors", type=int, default=1000, help="random test vectors when not exhaustive (default 1000)")
    g.add_argument("--seed", type=int, default=1, help="random seed for test vectors")
    g.add_argument("--example-args", metavar="LIST",
                   help="UNPROVEN prototyping mode: infer the widths of `int` parameters from example calls, "
                        "a Python literal such as \"[(1, 2), (300, -5)]\" (annotations are the checked way)")
    g.add_argument("--examples", type=Path, action="append", default=[], metavar="FILE",
                   help="also run this file as __main__ to observe calls of the top function (repeatable); "
                        "unannotated parameters take their width from the calls seen in the program's own "
                        "__main__ block and these files (UNPROVEN), else a warned 32-bit signed default")
    g.add_argument("--example-margin", type=int, default=0, metavar="BITS",
                   help="with --example-args: extra bits for every inferred port (default 0)")
    p.add_argument("--version", action="version", version=f"siliconize {__version__}")
    return p


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv[:1] == ["serve"]:
        from .serve import main as serve_main

        return serve_main(argv[1:])
    if argv[:1] == ["run"]:
        from .run import main as run_main

        return run_main(argv[1:])
    if argv[:1] == ["doctor"]:
        from .doctor import main as doctor_main

        return doctor_main(argv[1:])
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.list_boards:
        for name in sorted(boards.names()):
            print(boards.describe(boards.get(name)))
        return 0
    if args.source is None:
        parser.error("the source file is required (unless --list-boards)")
    if args.bundle:
        return _main_bundle(args, parser)
    from .pipeline import parse_clock

    clock_mhz = None
    if args.clock:
        try:
            clock_mhz = parse_clock(args.clock)
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
    try:
        example_args = None
        if args.example_args is not None:
            import ast as _ast

            try:
                example_args = _ast.literal_eval(args.example_args)
            except (ValueError, SyntaxError) as exc:
                print(f"error: --example-args must be a Python literal list of tuples: {exc}", file=sys.stderr)
                return 1
        c = steps.compile_design(args.source, args.top, clock_mhz=clock_mhz, lanes=args.lanes,
                                 multipliers=args.max_multipliers, dividers=args.max_dividers,
                                 example_args=example_args, margin=args.example_margin, examples=args.examples,
                                 board=args.board, auto_lanes=args.auto_lanes)
    except CompileError as exc:
        print(exc, file=sys.stderr)
        return 1

    graph = c.graph
    for note in getattr(graph, "assert_notes", ()):
        print(f"note: {note}", file=sys.stderr)
    for w in graph.warnings:
        print(f"warning: {w}", file=sys.stderr)
    if args.strict and graph.warnings:
        return 1
    if args.dump_ir:
        print(graph.dump())

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    if args.prove and c.kind != "dataflow":
        print(f"proof: unsupported: {formal.unsupported_reason(graph)}")
    if c.kind == "cycle":
        return _main_cycle(args, c, out)
    if c.kind == "stream":
        return _main_stream(args, c, out, clock_mhz or getattr(graph, "clock", None))
    return _main_dataflow(args, c, out, clock_mhz)


def _main_dataflow(args, c, out, clock_mhz) -> int:
    graph, top = c.graph, c.top
    built = steps.build_dataflow(c)
    plan, clock_mhz = built.plan, built.clock_mhz
    if plan is not None and plan.warnings:  # no silent timing failures
        for w in plan.warnings:
            print(f"warning: {w}", file=sys.stderr)
        if args.strict:
            return 1
    gen = steps.write_dataflow(c, built, out, args.vectors, args.seed)
    design, tb, vec = gen.design, gen.tb, gen.vec

    ins, outs = steps.signature(graph)
    print(f"siliconize: compiled {args.source}:{top}({ins}) -> {outs}  [{steps.operation_count(graph)} operations]")
    if getattr(graph, "float_ops", None):
        ops = ", ".join(f"{n} x {k[4:]}" for k, n in graph.float_ops.items())
        print(f"  floating point (soft-float, lowered to integer logic; see docs/FLOAT.md): {ops}")
    if built.sequential:
        what = f"FSM with {len(graph.stages)} hardware loop(s)" if graph.stages else "multi-cycle FSM"
        lanes = getattr(graph, "lanes", 1)
        print(f"  {str(out / design):<34} design (`{top}`: {what}{f', {lanes} lanes' if lanes > 1 else ''})")
        lat = gen.cycles
        print(f"  latency {min(lat)}..{max(lat)} cycles (mean {sum(lat) / len(lat):.1f} over {len(lat)} vectors), "
              f"proven bound {graph.max_latency}")
        print(f"  throughput: one result per {gen.span / gen.sample:.2f} cycles with back-to-back inputs "
              f"(initiation interval, mean over {gen.sample} vectors)")
        for line in getattr(graph, "describe", lambda: [])():
            print(f"  {line}")
        for st in graph.stages:
            regs = ", ".join(f"{r.name}: {r.type}" for r in st.regs)
            print(f"  loop at line {st.line}: registers {regs}")
            for note in st.notes:
                print(f"    {note}")
    elif plan and plan.latency > 1:
        print(f"  {str(out / design):<34} design (`{top}` top level, `{top}_pipe` pipelined datapath)")
    else:
        print(f"  {str(out / design):<34} design (`{top}` top level, `{top}_comb` datapath)")
    print(f"  {str(out / tb):<34} self-checking testbench")
    kind = "exhaustive: every possible input" if gen.exhaustive else f"{len(gen.inputs)} corner + random"
    print(f"  {str(out / vec):<34} {len(gen.inputs)} golden vectors from Python ({kind})")

    if not built.sequential:
        for line in steps.timing_lines(graph, plan, built, clock_mhz):
            print(line)

    board_files = board = None
    if args.board:
        written = _write_board(args, out, graph, design, gen.inputs, gen.expected, False)
        if written is None:
            return 1
        board, board_files = written
        if not board.hardware_tested:
            print(f"  note: siliconize has not been run on a real {board.title} yet (pins from {board.sources[0]})")

    code = _run_tools(args, out, design, tb, graph.module, graph, board_files, board, clock_mhz)
    if args.prove:
        proof = steps.run_proof(c, built, gen)
        print(f"proof (Yosys SAT, IR = generated Verilog): {proof.summary}")
        for cycle, values in proof.counterexample.items():
            print(f"  cycle {cycle}: " + ", ".join(f"{k}={v}" for k, v in values.items()))
        code = code or (0 if proof.status in ("proved", "unsupported") else 1)
    print("  " + steps.verification_line(gen, proof if args.prove else None))
    return code


def _signature(graph) -> tuple[str, str]:
    return steps.signature(graph)


def _write_board(args, out, graph, design, inputs, outputs, stream, **kw):
    """--board: write and list the top level, constraints, build scripts, board testbench and host layout.
    Returns (board, files), or None after reporting an unknown toolchain."""
    try:
        board, files = steps.write_board(args.board, out, graph, design, inputs, outputs, stream,
                                         toolchains=args.toolchain, leds=args.leds, **kw)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return None
    _list_board_files(out, board, files, stream, args.leds)
    return board, files


def _list_board_files(out, board, files, stream, leds=False) -> None:
    from .vendors import flows

    note = ", stream frames" if stream else ", LEDs" if leds else ""
    print(f"  {str(out / files['wrapper']):<34} {board.title} top level `{board.top}` "
          f"(UART bridge, {board.baud} baud{note})")
    for tc, names in files["flows"].items():
        status = "" if tc in flows.TESTED else "  [UNTESTED: generated, never run]"
        print(f"  {str(out / names[-1]):<34} {tc} build ({', '.join(names[:-1])}){status}")
    print(f"  {str(out / files['tb']):<34} board-level UART testbench")
    golden = f", golden streams {files['streams']}" if stream else ""
    print(f"  {str(out / files['layout']):<34} host layout (design hash {files['design_hash']}{golden})")


def _main_bundle(args, parser) -> int:
    """--bundle: every @siliconize.hardware function of the file as ONE board design (siliconize/bundle.py), then the
    same tools as a single function."""
    from . import bundle

    if not args.board:
        parser.error("--bundle needs --board")
    try:
        names = bundle.hardware_functions(args.source)
        if len(names) < 2:
            print(f"error: {args.source} has {len(names)} @siliconize.hardware function(s); a bundle needs at least two",
                  file=sys.stderr)
            return 1
        design = bundle.design_of([bundle.compile_member(args.source, n, args.board, auto_lanes=args.auto_lanes) for n in names], args.board)
        out = args.out
        out.mkdir(parents=True, exist_ok=True)
        gen, board, files = design.write(out, args.vectors, args.seed, toolchains=args.toolchain, leds=args.leds)
    except (CompileError, bundle.BundleError, ValueError) as exc:
        print(exc, file=sys.stderr)
        return 1
    print(f"siliconize: bundled {args.source}: " + "; ".join(
        f"{m.name}({steps.signature(m.graph)[0]}) -> {steps.signature(m.graph)[1]}" for m in design.members))
    print(f"  {str(out / gen.design):<34} design ({len(names)} cores and `bundle`, function select in the call frame)")
    streams = design.graph.is_stream
    print(f"  {str(out / gen.tb):<34} self-checking testbench ({len(gen.inputs)} golden "
          f"{'streams (a call of a function of numbers is a stream of one element)' if streams else 'vectors'} of all functions, interleaved)")
    _list_board_files(out, board, files, streams, args.leds)
    if not board.hardware_tested:
        print(f"  note: siliconize has not been run on a real {board.title} yet (pins from {board.sources[0]})")
    return _run_tools(args, out, gen.design, gen.tb, design.graph.module, design.graph, files, board, None)


def _indented(text: str) -> str:
    return "\n".join("  " + ln for ln in text.splitlines())


def _report_simulation(what: str, r, detail: str = "") -> bool:
    """Print a simulation result (the tail of the log on failure); True if it passed."""
    print(f"{what} ({r.tool}{detail}): {r.summary}")
    if r.vcd:
        print(f"  waveforms: {r.vcd}")
    if not r.ok and r.output:
        print(r.output[-3000:], file=sys.stderr)
    return r.ok


def _report_fit(args, out, design, top, board_files, board) -> bool:
    """The LUT estimate of the whole board design against the board's device: an error
    when it does not fit, so that the vendor build is not started on a design the device cannot hold."""
    r = steps.check_fit(out, design, board_files, board)
    if r.status == "skipped":
        if r.device:
            print(f"fit: not estimated for {r.device}: a cycle-level (pin) design has no bridge frames to size")
        return True
    if r.status == "unavailable":
        print(f"fit: no estimate for {r.device} (needs Yosys, or the vendor tool for MAX 10)")
        return True
    f = r.fit
    print(f"fit: {f.summary()}")
    if r.refused:
        print(f"error: {top} {f.message()}. The Verilog is written; the vendor map would overmap it. Share more, "
              "shrink the design or choose a bigger device.", file=sys.stderr)
        return False
    if f.enforced and f.crowded:
        print(f"warning: {top} {f.message()}")
    return True


def _explicit_actions(args) -> bool:
    return any(getattr(args, a) for a in steps.ACTIONS)


def _default_chain(args, board):
    """`--board` with no action switch checks the design with the open-source tools (see steps.default_chain)."""
    args, note = steps.default_chain(args, board)
    if note:
        print(note)
    return args


def _run_tools(args, out, design, tb, top, graph, board_files, board, clock_mhz) -> int:
    """--lint, --sim, --netlist, --portability, --timing, --synth, --build on the written files."""
    ok = True
    if board_files and not _report_fit(args, out, design, top, board_files, board):
        return 1                  # the vendor tools would only overmap it: do not start them
    if board_files and not _explicit_actions(args):
        args = _default_chain(args, board)
    if args.lint:
        r = steps.run_lint(out, design, top)
        print(f"lint: {r.summary}")
        ok &= r.ok
    if args.sim:
        ok &= _report_simulation("simulation", steps.run_simulation(out, design, tb, top, args.simulator, args.vcd))
    if args.sim and board_files:
        r = steps.run_board_simulation(out, design, board_files, board, args.simulator, args.vcd)
        ok &= _report_simulation("board simulation", r, f", UART at {board.baud} baud")
    if args.netlist in steps.VENDORS:
        r = steps.run_netlist(out, design, top, tb, args.netlist)
        print(f"vendor netlist simulation ({steps.vendor_module(args.netlist).NETLIST_LABEL}): {r.summary}")
        ok &= r.ok
    elif args.netlist:
        family = args.netlist.removeprefix("yosys-")
        r = steps.run_netlist(out, design, top, tb, args.netlist)
        print(f"netlist simulation (Yosys synth for {family} + its cell models): {r.summary}")
        ok &= r.ok
    if args.portability:
        r = steps.run_portability(out, design, top)
        print("portability:\n" + _indented(r.summary))
        ok &= r.ok
    if args.timing:
        ok &= _vendor_timing(args, out, design, graph, board_files, board, clock_mhz)
    if args.synth:
        r = steps.run_synth(out, design, top, args.synth, board_files, board)
        if board_files:
            print(f"synthesis of the full board design (yosys, {args.synth}):")
        else:
            print(f"synthesis (yosys, {args.synth}):")
        print(_indented(r.summary))
        ok &= r.ok
    if args.build:
        if not board_files:
            print("error: --build needs --board", file=sys.stderr)
            return 1
        results, generated = steps.build_flows(out, board, board_files)
        if not results:
            print(f"build: no tested flow for {board.name} (generated: {', '.join(generated)}; "
                  "run those scripts with the vendor tools yourself)")
        for tc, r in results:
            print(f"build ({tc}): {r.summary}")
            ok &= r.ok
    return 0 if ok else 1


def _vendor_timing(args, out, design, graph, board_files, board, clock_mhz) -> bool:
    """--timing VENDOR: the vendor's place and route and timing verdict (see steps.vendor_timing)."""
    vt = steps.vendor_timing(out, design, graph, board_files, board, args.timing, clock_mhz)
    if vt.kind == "skipped":
        print(f"vendor timing: skipped: {vt.reason}")
    elif vt.kind == "flow":
        print(f"vendor timing: cycle-level designs have no register harness, timing is the {args.timing} "
              f"build's own report at the board clock:\n{_indented(vt.result.summary)}")
    elif vt.kind == "not-applicable":
        print("vendor timing: not applicable to cycle-level designs (timing comes from the build's own report: "
              "use --board with --build)")
    else:
        print(f"vendor timing ({steps.vendor_module(args.timing).TIMING_LABEL}):")
        print(_indented(vt.result.summary))
    return vt.ok


def _main_cycle(args, c, out) -> int:
    """A cycle-level design (generator with pin ports, siliconize.cycle): files, summary, then the tools."""
    graph, top = c.graph, c.graph.top
    design = f"{top}.v"
    cd = steps.generate_cycle(c, out, args.vectors, args.seed, args.simulator)
    tb, rows = cd.tb, cd.rows
    kinds = ", ".join(f"{n}: {t!r}" for n, t in graph.specs)
    print(f"siliconize: compiled {args.source}:{top}({kinds}) -> cycle-level design, clock {graph.clock_hz / 1e6:g} MHz")
    inside = "its processes and channels" if hasattr(graph, "processes") else f"`{top}_core_next_comb` register update"
    print(f"  {str(out / design):<34} design (`{top}` pin top level, {inside})")
    for line in graph.describe():
        print(f"  {line}")
    print(f"  {str(out / tb):<34} self-checking testbench: {len(rows)} cycles of the Python model, compared every cycle")
    for line in cd.stim.summary(graph, cd.expected):
        print(f"    stimulus: {line}")
    print(f"  timing: register update (one cycle) estimated {cd.est_ns:.1f} ns of a {cd.period_ns:.1f} ns clock period")
    if cd.est_ns > cd.period_ns:       # (conservative: i2c_probe is estimated at 28 ns and meets 20 ns in ISE with 12 ns to spare)
        print(f"  note: that is more than the {cd.period_ns:.1f} ns period; the estimate assumes the block activation flags "
              "chain, which synthesis shortens: check the vendor timing report (--board ... --build)")
    board_files = board = None
    if args.board:
        try:
            board, board_files, exchanges = steps.write_cycle_board(c, out, design, args.toolchain)
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        print(f"  {str(out / board_files['wrapper']):<34} {board.title} top level `{board.top}` (the design's pins)")
        for b in board_files["pins"]:
            where = ", ".join(f"{pin} ({pn}{'' if bit is None else f'[{bit}]'})" for pin, (pn, bit) in zip(b.pins, b.bits))
            print(f"    pin {b.name:<14} {b.kind:<3} {b.width} bit(s) on {where}")
        for tc, names in board_files["flows"].items():
            print(f"  {str(out / names[-1]):<34} {tc} build ({', '.join(names[:-1])})")
        print(f"  {str(out / board_files['tb']):<34} board-level testbench ({len(exchanges)} UART exchanges at {board.baud} baud)")
        print(f"  {str(out / board_files['layout']):<34} host layout: python -m siliconize.host {out / board_files['layout']} "
              "--port <port> --load <bitstream>")
    return _run_tools(args, out, design, tb, verilog_name(top), graph, board_files, board, graph.clock_hz / 1e6)


def _main_stream(args, c, out, clock_mhz) -> int:
    """A stream design (generator over Stream[T], siliconize.stream): files, summary, then the tools."""
    graph, top = c.graph, c.top
    sd = steps.generate_stream(c, out, args.vectors, args.seed, clock_mhz)
    design, tb = sd.design, sd.tb
    ins, outs = steps.signature(graph)
    elem = f"({ins})" if len(graph.inputs) > 1 else ins
    res = f"({outs})" if len(graph.outputs) > 1 else outs
    print(f"siliconize: compiled {args.source}:{top}(Stream[{elem}]) -> Stream[{res}]  "
          f"[stream, {steps.operation_count(graph)} operations]")
    print(f"  {str(out / design):<34} design (`{top}` stream top level, `{top}_yield` yield datapath"
          + (f", `{top}_next_comb` register update)" if graph.state and graph.update_plan is None else ")"))
    for line in graph.describe():
        print(f"  {line}")
    print(f"  {str(out / tb):<34} self-checking stream testbench (random in_valid gaps and out_ready stalls)")
    print(f"  {str(out / sd.fin):<34} {len(sd.streams)} test streams, {sd.n_in} input transfers (end markers included), "
          f"{sd.n_out} expected outputs from Python")
    if sd.plan is not None:
        print(f"  timing: yield datapath {sd.plan.summary()}")
        for w in sd.plan.warnings:
            print(f"warning: {w}", file=sys.stderr)
    else:
        print(f"  timing: latency 1 cycle, yield datapath estimated Fmax {1000.0 / sd.yield_period:.1f} MHz "
              f"({delay_model_label(c.board)})")
    if sd.update_plan is not None:
        print(f"  register update: does not fit one clock period (a loop-carried dependency): "
              f"{sd.update_plan.latency} cycles per element (initiation interval {sd.update_plan.latency}), "
              "back-pressure through in_ready")
        if graph.front_plan is not None:
            print(f"  front pipeline: the work that does not read the registers runs ahead at one element per cycle "
                  f"({graph.front_plan.latency} cycles), timing: {graph.front_plan.summary()}")
            for w in graph.front_plan.warnings:
                print(f"warning: {w}", file=sys.stderr)
    elif graph.state:
        print(f"  register update (one cycle per element): estimated {sd.update_ns:.1f} ns")
        if sd.update_warning:
            print(f"warning: {sd.update_warning}", file=sys.stderr)
    if args.strict and graph.warnings:
        return 1

    board_files = board = None
    if args.board:
        tb_in, tb_out = steps.board_stream_inputs(c, sd, args.seed)
        written = _write_board(args, out, graph, design, [list(map(list, st)) for st in sd.streams],
                               [list(map(list, o)) for o in sd.expected], True, tb_streams=(tb_in, tb_out))
        if written is None:
            return 1
        board, board_files = written
    return _run_tools(args, out, design, tb, graph.module, graph, board_files, board, clock_mhz)

