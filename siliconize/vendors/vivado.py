# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""AMD Vivado (Artix-7 and the other 7 series devices): build, timing and vendor-netlist verification.

Like :mod:`siliconize.vendors.quartus` for Intel, this answers "does the circuit the vendor tool really built
behave like the Python, and does it meet the clock?":

* the board build (`build_vivado.tcl`, :func:`flows.run_flow`) is run with ``vivado -mode batch``; :func:`read_reports`
  reads its utilization report (LUTs, flip-flops, DSP48E1, block RAM) and timing summary (worst slack, Fmax);
* :func:`timing_check` places and routes the design in the same register harness as ISE's and reads the timing summary;
* :func:`netlist_check` synthesizes the design, has ``write_verilog -mode funcsim`` write the post-synthesis netlist
  and simulates it with Icarus Verilog against the Python vectors, using the UNISIM models and ``glbl.v`` that
  come with the install (``data/verilog/src``).

Vivado is found through ``XILINX_VIVADO`` (set by its ``settings64.sh``) or ``vivado`` on ``PATH``.
"""

from __future__ import annotations

import math
import os
import re
import shutil
from pathlib import Path

from ..tools import ToolResult, _run, find_iverilog
from . import flows
from .ise import TimingReport, timing_harness
from .netlist_sim import simulate_netlist

PART = "xc7a35ticsg324-1L"
NETLIST_LABEL = "AMD Vivado synthesis (funcsim netlist) + its UNISIM models"
TIMING_LABEL = f"AMD Vivado place & route + timing summary, {PART}, design in a register harness"


def root() -> Path | None:
    """The Vivado install folder: ``XILINX_VIVADO`` if it holds the tool, else the one ``vivado`` on PATH belongs to."""
    env = os.environ.get("XILINX_VIVADO")
    if env and (Path(env) / "bin" / "vivado").exists():
        return Path(env)
    exe = shutil.which("vivado")
    return Path(exe).resolve().parent.parent if exe else None


def vivado() -> str | None:
    r = root()
    return str(r / "bin" / "vivado") if r else None


def version() -> str | None:
    r = root()
    m = re.search(r"Vivado v\.?(\d+(?:\.\d+)*)", (r / "data" / "version.txt").read_text()) if r and (
        r / "data" / "version.txt").exists() else None
    if m:
        return m.group(1)
    m = re.search(r"(\d{4}\.\d)", str(r)) if r else None     # the install folder is named after the release
    return m.group(1) if m else None


NOT_FOUND = ("AMD Vivado not found (install Vivado, source its settings64.sh or set XILINX_VIVADO to its folder, "
             "or put vivado on PATH)")


def timing_available() -> str | None:
    """None if the build and `timing_check` can run, else the reason they cannot."""
    return None if root() else NOT_FOUND


def available() -> str | None:
    """None if `netlist_check` can run, else the reason it cannot."""
    if find_iverilog() is None:
        return "Icarus Verilog not found (needed to simulate vendor netlists with Vivado's models)"
    reason = timing_available()
    if reason:
        return reason
    if not (root() / "data" / "verilog" / "src" / "glbl.v").exists():
        return f"Vivado simulation models not found: {root() / 'data' / 'verilog' / 'src'}"
    return None


def run_tcl(work: Path, name: str, script: str | None, timeout: int = 3600) -> tuple[int, str]:
    """Run the Tcl script `work/name` with ``vivado -mode batch`` there (first writing `script` to it, if given)."""
    if script is not None:
        (work / name).write_text(script)
    return _run([vivado(), "-mode", "batch", "-nojournal", "-nolog", "-source", name], work, timeout)


# -- reports ---------------------------------------------------------------------------------

# The rows of report_utilization (a table: | name | used | fixed | prohibited | available | util% |). Vivado names
# the LUT row "Slice LUTs" (or "CLB LUTs" on the UltraScale families).
_UTIL_ROWS = (("Slice LUTs", r"(?:Slice|CLB) LUTs"), ("Slice Registers", r"(?:Slice|CLB) Registers"),
              ("DSPs", "DSPs"), ("Block RAM Tile", "Block RAM Tile"))


def parse_utilization(text: str) -> dict:
    """{resource: (used, available)} from a Vivado utilization report; every resource it lists is kept."""
    util = {}
    for name, label in _UTIL_ROWS:
        m = re.search(rf"^\|\s*{label}\*?\s*\|\s*([\d.]+)\s*\|[^|]*\|[^|]*\|\s*([\d.]+)\s*\|", text, re.M)
        if m:
            util[name] = (math.ceil(float(m.group(1))), math.ceil(float(m.group(2))))
    return util


def parse_timing_summary(text: str) -> TimingReport:
    """Vivado's verdict as a :class:`~siliconize.vendors.ise.TimingReport`, from report_timing_summary: the worst
    setup slack (WNS), the clock's period, and the minimum period (period - WNS, so the Fmax of the worst path).
    A failing endpoint of any kind (setup, hold, pulse width) counts as an error."""
    r = TimingReport()
    clock = re.search(r"^Clock\s+Waveform\(ns\)\s+Period\(ns\).*\n-+.*\n(\S+)\s+\{[^}]*\}\s+([\d.]+)", text, re.M)
    if clock:
        r.constraint = f"create_clock {clock.group(1)}"
        r.period = float(clock.group(2))
    row = re.search(r"WNS\(ns\).*\n\s*-.*\n\s*(-?[\d.]+)\s+(-?[\d.]+)\s+(\d+)\s+\d+\s+(-?[\d.]+)\s+(-?[\d.]+)\s+(\d+)"
                    r"\s+\d+\s+(-?[\d.]+)\s+(-?[\d.]+)\s+(\d+)", text)
    if row:
        r.worst_slack = float(row.group(1))
        r.errors = int(row.group(3)) + int(row.group(6)) + int(row.group(9))
        if r.period is not None:
            r.min_period = r.period - r.worst_slack
    return r


def read_reports(folder: Path, top: str):
    """(Fmax in MHz, timing met, resources) of the build of `top` in `folder`, from its report files
    (None / None / empty where it left none)."""
    def text(suffix):
        p = Path(folder) / f"{top}{suffix}"
        return p.read_text(errors="replace") if p.exists() else ""

    summary = text(".timing.rpt")
    t = parse_timing_summary(summary)
    met = None if t.worst_slack is None else not t.errors
    return t.fmax_mhz, met, parse_utilization(text(".util.rpt"))


# -- timing: the register harness through place, route and the timing summary ------------------

def timing_check(build_dir: Path, design: str, graph, clock_mhz: float = 50.0,
                 workdir: str = "timing_vivado") -> ToolResult:
    """Place and route `design` (a file in build_dir whose top is `graph.name`) in the register harness on the
    Artix-7 and report Vivado's verdict for a `clock_mhz` clock.

    `result.summary` is human-readable; `result.report` is the parsed :class:`TimingReport`."""
    reason = timing_available()
    if reason:
        res = ToolResult(False, "vivado", "", f"skipped: {reason}")
        res.report = None
        return res
    build_dir = Path(build_dir).resolve()
    work = build_dir / workdir
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    shutil.copy(build_dir / design, work / design)
    (work / "timing_top.v").write_text(timing_harness(graph))
    (work / "timing.xdc").write_text(flows._clock_line("clk", 1000.0 / clock_mhz))
    top = "siliconize_timing_top"
    code, out = run_tcl(work, "timing.tcl", flows.vivado_project(
        top, PART, [design, "timing_top.v"], ["timing.xdc"],
        ["place_design", "route_design", f"report_timing_summary -file {top}.timing.rpt"]))
    rpt = work / f"{top}.timing.rpt"
    if code != 0 or not rpt.exists():
        res = ToolResult(False, "vivado", out,
                         "Vivado implementation failed:\n" + "\n".join(out.strip().splitlines()[-10:]))
        res.report = None
        return res
    report = parse_timing_summary(rpt.read_text(errors="replace"))
    res = ToolResult(report.met, "vivado", out, report.summary())
    res.report = report
    return res


# -- netlist: synthesis -> funcsim Verilog netlist -> Icarus with the UNISIM models ---------------

def unisim_args() -> list[str]:
    """Icarus arguments for the UNISIM cell models (found by module name in the install's folder) and ``glbl``."""
    src = root() / "data" / "verilog" / "src"
    return ["-y", str(src / "unisims"), "-Y", ".v", str(src / "glbl.v"), "-s", "glbl"]


def netlist_check(build_dir: Path, design: str, top: str, testbench: str) -> ToolResult:
    """Synthesize `design` (file in build_dir) with Vivado, write its funcsim netlist and run `testbench` on it."""
    reason = available()
    if reason:
        return ToolResult(False, "vivado", "", f"skipped: {reason}")
    build_dir = Path(build_dir).resolve()
    work = build_dir / "netlist_vivado"
    if work.exists():
        shutil.rmtree(work)
    work.mkdir()
    shutil.copy(build_dir / design, work / design)
    # out of context: the design's own ports, no I/O buffers (the testbench drives them directly)
    code, out = run_tcl(work, "netlist.tcl", flows.vivado_project(
        top, PART, [design], [], [f"write_verilog -mode funcsim -force {top}_netlist.v"],
        synth_options="-mode out_of_context"))
    if code != 0 or not (work / f"{top}_netlist.v").exists():
        return ToolResult(False, "vivado", out,
                          "Vivado synthesis failed:\n" + "\n".join(out.strip().splitlines()[-10:]))
    return simulate_netlist(build_dir, work, top, testbench, "vivado", f"{top}_netlist.v", unisim_args())
