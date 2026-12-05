# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""The plumbing every benchmark's tests (and `python -m benchmarks.harness`) share.

`build()` compiles one design the way the CLI does (pipelining included) and writes the Verilog, the
golden vectors from the *Python* function and the self-checking testbench into `build/bench/<name>`.
The other functions run one verification or measurement step on such a build.
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
from dataclasses import dataclass
from pathlib import Path

from siliconize import timing
from siliconize.board_design import compile_for_board
from siliconize.frontend import compile_file
from siliconize.scheduling import is_multicycle
from siliconize.tools import ToolResult, cell_counts, lint, simulate, synthesize
from siliconize.vendors import ise

ROOT = Path(__file__).resolve().parent.parent
BUILD = Path(os.environ.get("BENCH_BUILD_DIR", ROOT / "build" / "bench"))   # inside the repo: Docker only mounts shared folders


@dataclass
class Build:
    name: str
    graph: object
    fn: object                 # the original Python function
    dir: Path
    design: str
    tb: str
    inputs: list
    expected: list
    latency: int | None
    plan: object = None

    @property
    def top(self) -> str:
        return self.graph.name


def build(source, top=None, name=None, options=None, clock=None, vectors=300, seed=1, out_dir=None, board=None) -> Build:
    """Compile `source:top` (options as on the command line, `clock` in MHz) and write a build directory
    (`out_dir`, default build/bench/<name>; tests pass a directory of their own to run in parallel).

    With a `board` the design is what ``--board`` builds for it, by the same code (siliconize.steps over
    board_design.compile_for_board): the board's clock, delay model and device, automatic lanes and pipelining only
    where the fit estimate accepts them. Without one, the design is compiled with `options` and `clock` alone."""
    from siliconize import steps

    options = {**(options or {}), **({"clock": clock} if clock else {})}
    if board:
        graph, compiler = compile_for_board(source, top, board, options, clock)
    else:
        graph, compiler = compile_file(source, top, options)
    c = steps.Compiled(graph, compiler, Path(source), board, clock)
    name = name or graph.name
    out = Path(out_dir) if out_dir else BUILD / name
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    built = steps.build_dataflow(c)
    gen = steps.write_dataflow(c, built, out, vectors, seed)
    return Build(name, graph, getattr(compiler.module, graph.name), out, gen.design, gen.tb, gen.inputs, gen.expected,
                 gen.latency, built.plan)


def rtl(b: Build) -> tuple[ToolResult, ToolResult]:
    """Verilator lint and RTL simulation against the Python golden vectors."""
    return lint(b.dir, b.design, b.top), simulate(b.dir, b.design, b.tb, b.top, "verilator")


def resources(b: Build) -> dict:
    """yosys `synth_xilinx -family xc6s` counts: LUT (all sizes), FF, DSP (DSP48A1), plus the raw cells."""
    r = synthesize(b.dir, b.design, b.top, "spartan6")
    assert r.ok, r.summary
    cells = cell_counts(r.summary)
    return {"LUT": sum(n for c, n in cells.items() if re.fullmatch(r"LUT\d", c)),
            "FF": sum(n for c, n in cells.items() if c.startswith("FD")),
            "DSP": cells.get("DSP48A1", 0), "cells": cells}


def fit_report(b: Build, board: str = None):
    """The :class:`siliconize.fit.Fit` of the whole board design of `b` (what ``--board`` reports as "does not fit ...
    needs about N of M LUTs"); None where there is no estimate (no Yosys, no calibrated device). Writes the board
    files into a directory of its own inside the build directory."""
    import tempfile

    from siliconize import steps

    board = board or BOARD
    with tempfile.TemporaryDirectory(dir=b.dir) as tmp:
        out = Path(tmp)
        shutil.copy(b.dir / b.design, out / b.design)
        spec, files = steps.write_board(board, out, b.graph, b.design, b.inputs, b.expected, False)
        report = steps.check_fit(out, b.design, files, spec)
    return report.fit if report.status == "checked" else None


def estimated_path(b: Build) -> float:
    """siliconize's own critical-path estimate in ns (the slowest stage, or phase of a scheduled FSM)."""
    if b.plan:
        return max(b.plan.stage_delays)
    if getattr(b.graph, "scheduled", False):
        return max(d for blk in b.graph.blocks for d in blk.delays)
    return timing.critical_path(b.graph)


def cycles_per_result(b: Build) -> float | None:
    """Initiation interval of a multi-cycle design with back-to-back inputs (None: one result per cycle)."""
    if not is_multicycle(b.graph):
        return None
    sample = b.inputs[:20]
    if hasattr(b.graph, "stream"):
        trace = b.graph.stream(sample)
        return (trace[-1][1] - trace[0][0]) / len(sample)
    return sum(b.graph.run(*v)[1] for v in sample) / len(sample)


def netlist(b: Build) -> ToolResult:
    """The Xilinx XST netlist simulated against the golden vectors."""
    return ise.netlist_check(b.dir, b.design, b.top, b.tb)


def ise_timing(b: Build, mhz: float = 50.0) -> ToolResult:
    """ISE place and route in a register harness on the XC6SLX9-2 (`.report` holds the numbers)."""
    return ise.timing_check(b.dir, b.design, b.graph, mhz)


def xst_utilization(b: Build) -> dict:
    """LUT / FF / DSP48A1 from the XST report of the bare design (written by `netlist`)."""
    syr = (b.dir / "netlist_ise" / f"{b.top}.syr").read_text(errors="replace")
    pick = {"LUT": r"Number of Slice LUTs:\s+([\d,]+)", "FF": r"Number of Slice Registers:\s+([\d,]+)",
            "DSP": r"Number of DSP48A1s:\s+([\d,]+)"}
    out = {}
    for k, pat in pick.items():
        m = re.search(pat, syr)
        out[k] = int(m.group(1).replace(",", "")) if m else 0
    return out


needs_ise = ise.available()           # None, or the reason ISE is not usable
needs_ise_timing = ise.timing_available()


B = ROOT / "benchmarks"
MULTIPLIER_TOPS = [f"mul_{arch}_{sg}" for arch in ("plain", "shiftadd", "array", "booth", "wallace") for sg in "us"]

# name -> how to build it (through the board flow of BOARD: build_design).
DESIGNS = {
    "matmul4": dict(source=B / "matmul/matmul.py", top="matmul4"),
    "matmul8": dict(source=B / "matmul/matmul.py", top="matmul8"),
    "matmul8_loop": dict(source=B / "matmul/matmul.py", top="matmul8_loop"),
    "systolic2": dict(source=B / "systolic/systolic.py", top="systolic2"),
    "systolic4": dict(source=B / "systolic/systolic.py", top="systolic4"),
    # the time loop scheduled for 50 MHz (as --board builds it): the exit used to read the MAC sums,
    # which XST 14.7 mis-built; it reads the accumulator registers now (docs/PORTABILITY.md)
    "systolic4_50mhz": dict(source=B / "systolic/systolic.py", top="systolic4", clock=50),
    "sort16": dict(source=B / "bitonic/bitonic.py", top="sort16", clock=80),   # 43 ns unpipelined; 50 MHz pipelining leaves 0.01 ns slack
    "sort32": dict(source=B / "bitonic/bitonic.py", top="sort32"),
    "sort32_loop": dict(source=B / "bitonic/bitonic.py", top="sort32_loop"),
    **{t: dict(source=B / "multipliers/multipliers.py", top=t) for t in MULTIPLIER_TOPS},
    "fft32": dict(source=B / "fft/fft.py", top="fft32"),
    "fft32_loop": dict(source=B / "fft/fft.py", top="fft32_loop"),
    "fft64_loop": dict(source=B / "fft/fft.py", top="fft64_loop"),
}


BOARD = "mojo_v3"      # the board whose flow the benchmark designs are built for (the XC6SLX9 of the ISE checks)


def build_design(name: str, **kw) -> Build:
    spec = dict(DESIGNS[name])
    return build(spec.pop("source"), spec.pop("top"), name=name, **{"board": BOARD, **spec, **kw})


def report_row(name: str, ise: bool = True, **kw) -> str:
    """One markdown table row: yosys resources, estimates, XST resources and ISE timing for a design."""
    b = build_design(name, **kw)
    y = resources(b)
    row = [name, f"{y['LUT']} / {y['FF']} / {y['DSP']}", f"{estimated_path(b):.1f}", str(b.latency or 1),
           f"{cycles_per_result(b) or 1:.0f}"]
    if ise and not needs_ise:
        n = netlist(b)
        u = xst_utilization(b) if n.ok else {}
        row.append(("ok" if n.ok else "FAIL") + (f": {u['LUT']} / {u['FF']} / {u['DSP']}" if u else ""))
    if ise and not needs_ise_timing:
        r = ise_timing(b, kw.get("clock") or 50.0)
        rep = r.report
        row.append(f"{rep.min_period:.2f} ns, slack {rep.worst_slack:+.2f}" + ("" if r.ok else " MISSED")
                   if rep else "does not fit")
    return "| " + " | ".join(row) + " |"


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="resources, estimated path and (optionally) ISE timing of a design")
    p.add_argument("source", help="a source file, or the name of a registered design (DESIGNS)")
    p.add_argument("--top")
    p.add_argument("--clock", type=float)
    p.add_argument("--fit")
    p.add_argument("--max-multipliers", type=int)
    p.add_argument("--ise", action="store_true", help="also run ISE place and route at 50 MHz (or --clock)")
    a = p.parse_args(argv)
    opts = {k: v for k, v in dict(fit=a.fit, multipliers=a.max_multipliers).items() if v}
    if a.source in DESIGNS:
        print(report_row(a.source, ise=a.ise, clock=a.clock))
        return 0
    b = build(Path(a.source), a.top, options=opts, clock=a.clock)
    res = resources(b)
    print(f"{b.name}: {res['LUT']} LUT, {res['FF']} FF, {res['DSP']} DSP48A1; estimated path "
          f"{estimated_path(b):.1f} ns; latency {b.latency}, "
          f"cycles per result {cycles_per_result(b) or 1:.1f}")
    if a.ise:
        print(ise_timing(b, a.clock or 50.0).summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
