# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""Simulate a vendor tool's netlist of a design against the Python vectors (shared by the vendor flows)."""

from __future__ import annotations

import shutil
from pathlib import Path

from ..testbench import limit_vectors
from ..tools import ToolResult, _run, find_iverilog


def simulate_netlist(build_dir: Path, work: Path, top: str, testbench: str, tool: str, netlist: str,
                     iverilog_args: list[str]) -> ToolResult:
    """Run `testbench` (a file of `build_dir`, with its golden-vector files) on the vendor `netlist` (a file of `work`,
    module name == `top`) with Icarus Verilog. `iverilog_args` name the vendor's cell models (and any extra top
    modules). ok is True only when the testbench printed PASS and no FAIL / MISMATCH."""
    for f in build_dir.glob("*.hex"):   # golden vectors (stream designs: inputs and expected outputs)
        shutil.copy(f, work / f.name)
    netlist_lines = (work / netlist).read_text().count("\n")
    cycles = (build_dir / testbench).with_suffix(".cycles")
    (work / testbench).write_text(limit_vectors((build_dir / testbench).read_text(),
                                                float(cycles.read_text()) if cycles.exists() else None, netlist_lines))
    iverilog, vvp = find_iverilog()
    code, out = _run([*iverilog, "-g2005", "-o", "netlist.vvp", "-s", f"tb_{top}", *iverilog_args, testbench, netlist],
                     work)
    if code != 0:
        return ToolResult(False, tool, out, "netlist compile failed:\n" + "\n".join(out.strip().splitlines()[-10:]))
    code, out = _run([*vvp, "-n", "netlist.vvp"], work)
    lines = [ln for ln in out.splitlines() if ln.startswith(("PASS", "FAIL", "MISMATCH"))]
    passed = code == 0 and any(ln.startswith("PASS") for ln in lines) and not any(
        ln.startswith(("FAIL", "MISMATCH")) for ln in lines)
    return ToolResult(passed, tool, out, "\n".join(lines[:11]) or out.strip()[-500:])
