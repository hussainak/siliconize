#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""Hardware cost of the softfloat operations: Yosys cell counts per family and the timing model's
combinational Fmax estimate (the pipeliner cuts that path for a faster clock).

    python scripts/float_cost.py [--ops add mul div ...] [--formats f16 f32 f64] [--families xc6s ice40 ecp5]
Run one process at a time (each Yosys run is single-threaded and big designs take minutes)."""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

from siliconize import softfloat, timing
from siliconize.frontend import compile_file
from siliconize.vendors import yosys_netlist
from siliconize.verilog import emit_verilog

FORMATS = {"f16": softfloat.FLOAT16, "bf16": softfloat.BFLOAT16, "f32": softfloat.FLOAT32, "f64": softfloat.FLOAT64,
           "e4m3fn": softfloat.FLOAT8_E4M3FN}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ops", nargs="+", default=["add", "mul", "div"])
    ap.add_argument("--formats", nargs="+", default=["f16", "f32"], choices=list(FORMATS))
    ap.add_argument("--families", nargs="+", default=["xc6s", "ice40", "ecp5"])
    args = ap.parse_args()
    for fname in args.formats:
        for op in args.ops:
            source, name = softfloat.function_source(FORMATS[fname], op)
            with tempfile.TemporaryDirectory(dir="build") as tmp:
                root = Path(tmp)
                (root / f"{name}.py").write_text(source)
                graph, _ = compile_file(root / f"{name}.py", name)
                (root / f"{name}.v").write_text(emit_verilog(graph))
                period = timing.min_period(graph, "spartan6")
                print(f"{fname} {op}: combinational path {period:.1f} ns (spartan6 model, {1000 / period:.1f} MHz)", flush=True)
                for family in args.families:
                    work = root / family
                    work.mkdir()
                    r = yosys_netlist.synthesize_netlist(root, f"{name}.v", name, family, work)
                    print(f"    {family:6} {r.summary if r.ok else 'FAILED ' + r.summary}", flush=True)


if __name__ == "__main__":
    main()
