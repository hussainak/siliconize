#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""Cost of float loop designs through the board flow (docs/FLOAT.md, "Floats in loops: shared units"): Yosys cell
counts of the bare design per board family, the cycles of one call (average over generated inputs, from the
cycle-accurate model) and the shared float units the scheduler built.

    python scripts/float_loop_cost.py [--boards mojo_v3 icebreaker ulx3s_25f] [--vectors 20] [--jobs 3]
        [--designs examples/float_newton.py:newton_sqrt tests/float_loop_programs.py:products ...]
Each Yosys run is single-threaded; the (design, board) runs go to separate processes."""

from __future__ import annotations

import argparse
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

DESIGNS = ["examples/float_newton.py:newton_sqrt", "tests/float_loop_programs.py:newton_recip",
           "tests/float_loop_programs.py:accumulate_until", "tests/float_loop_programs.py:products"]
BOARDS = {"mojo_v3": "spartan6", "icebreaker": "ice40", "ulx3s_25f": "ecp5"}


def measure(job):
    from siliconize import steps
    from siliconize.testbench import generate_inputs
    from siliconize.tools import cell_counts, synthesize
    from siliconize.verilog import emit_verilog

    spec, board, vectors = job
    path, top = spec.split(":")
    c = steps.compile_design(path, top, board=board)
    g = c.graph
    cycles = [g.run(*args)[1] for args in generate_inputs(g, vectors, seed=1)[0]]
    with tempfile.TemporaryDirectory(dir="build") as tmp:
        (Path(tmp) / "d.v").write_text(emit_verilog(g))
        r = synthesize(Path(tmp), "d.v", g.module, BOARDS[board])
    cells = cell_counts(r.summary) if r.ok else {}
    luts = sum(n for k, n in cells.items() if k.startswith("LUT") or k.endswith("_LUT4") or k == "INV")
    units = [f"{u.cls}x{u.index + 1}" for u in g.units if u.kind == "fop"]
    return spec, board, luts, cells.get("DSP48A1", 0), sum(cycles) / len(cycles), len(g.warnings), units


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boards", nargs="+", default=list(BOARDS), choices=list(BOARDS))
    ap.add_argument("--designs", nargs="+", default=DESIGNS)
    ap.add_argument("--vectors", type=int, default=20)
    ap.add_argument("--jobs", type=int, default=3)
    a = ap.parse_args()
    Path("build").mkdir(exist_ok=True)
    jobs = [(d, b, a.vectors) for d in a.designs for b in a.boards]
    with ProcessPoolExecutor(a.jobs) as pool:
        for spec, board, luts, dsp, cyc, warns, units in pool.map(measure, jobs):
            print(f"{spec:50} {board:11} {luts:6} LUT {dsp:3} DSP  {cyc:7.1f} cycles/call  "
                  f"{warns} warning(s)  {' '.join(units)}", flush=True)


if __name__ == "__main__":
    main()
