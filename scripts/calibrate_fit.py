#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""Regenerate the data the LUT estimate of siliconize/fit.py is fitted to (tests/data/ise_map_luts.json for the Mojo V3 and
Spartan-6, tests/data/vivado_map_luts.json for the Arty A7 and Artix-7), and fit it.

For every design of scripts/hw_regress.py: compile with `--board BOARD` alone, measure what the estimate uses
(Yosys counts of the board design: fit.measure) and read the vendor's utilization report (ISE map: LUTs, registers,
LUT-FF pairs, occupied slices; Vivado: slice LUTs and registers) from the build directories of hw_regress.py.  Run
`hw_regress.py --board BOARD` (no `--port`) first so they hold the current designs; a design the estimate refuses is
compiled but not built, and needs its vendor build by hand.  Then the coefficients of fit.py are fitted to the file.
A design that is not in the build directories is left out of a Vivado file (`--skip-unbuilt`; Vivado builds are slow).

    .venv/bin/python scripts/calibrate_fit.py [--board B] [--jobs N] [--no-compile]   # measure, write the file, fit
    .venv/bin/python scripts/calibrate_fit.py [--board B] --report                    # only fit the file as it is
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import re
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent)]
import hw_regress as hw                                          # noqa: E402
from siliconize import fit                                           # noqa: E402

BOARD = hw.BOARD = "mojo_v3"        # the board the estimate is fitted for (hw_regress.py generates its ML examples for it)
FEATURES = {"const": lambda d: 1, "yosys_luts": lambda d: d["yosys_luts"], "yosys_ffs": lambda d: d["yosys_ffs"],
            "yosys_carry": lambda d: d["yosys_carry"], "rom_credit": lambda d: -d["rom_bits"]}
OUTLIERS = ("aes128", "numpy_dot_wrapping")      # ROM-heavy (tables the `rom_bits` term does not see)


def number(mrp: str, label: str) -> int | None:
    m = re.search(rf"{label}:\s+([\d,]+)", mrp)
    return int(m.group(1).replace(",", "")) if m else None


def read_ise(out: Path) -> dict | None:
    mrp_file = out / "ise" / "mojo_top_map.mrp"
    if not mrp_file.exists():
        return None
    mrp = mrp_file.read_text(errors="replace")
    return {"ise_luts": number(mrp, "Number of Slice LUTs"), "ise_ffs": number(mrp, "Number of Slice Registers"),
            "ise_pairs": number(mrp, "Number of LUT Flip Flop pairs used"),
            "ise_slices": number(mrp, "Number of occupied Slices")}


def read_vivado(out: Path) -> dict | None:
    from siliconize.vendors import vivado

    util = vivado.read_reports(out / "vivado", "siliconize_top")[2]
    return {"vivado_luts": util["Slice LUTs"][0], "vivado_ffs": util["Slice Registers"][0]} if util else None


# per board: the data file, the top level and the family of its build, the key of the vendor's LUT count, how to read it
CONFIGS = {"mojo_v3": ("ise_map_luts.json", "mojo_top", "spartan6", "ise_luts", read_ise),
           "arty_a7_35": ("vivado_map_luts.json", "siliconize_top", "xilinx7", "vivado_luts", read_vivado)}
DATA, TOP, FAMILY, KEY, READ = (hw.ROOT / "tests" / "data" / CONFIGS[BOARD][0], *CONFIGS[BOARD][1:])


def configure(board: str) -> None:
    global BOARD, DATA, TOP, FAMILY, KEY, READ
    BOARD = hw.BOARD = board
    file, TOP, FAMILY, KEY, READ = CONFIGS[board]
    DATA = hw.ROOT / "tests" / "data" / file


def measure(name: str, source, top, flags, compile: bool) -> dict | None:
    out = hw.BUILD / name        # (the hash of hw_regress' sources contains this path)
    if callable(source):
        source = source()
    cmd = [hw.PY, "-m", "siliconize", str(source), "--board", BOARD, "-o", str(out), *flags]
    if top:
        cmd += ["--top", top]
    log = hw.run(cmd)[1] if compile else ""
    wrapper = next((f.name for f in out.glob(f"*_{BOARD}.v") if not f.name.startswith("tb_")), None)
    if wrapper is None:
        raise SystemExit(f"{name}: no build ({log[-500:]})")
    design = wrapper.removesuffix(f"_{BOARD}.v") + ".v"
    m = fit.measure(out, design, wrapper, TOP, FAMILY)
    vendor = READ(out)
    if vendor is None:
        print(f"{name}: no {KEY.split('_')[0]} result (run hw_regress.py --board {BOARD} {name} first): left out", file=sys.stderr)
        return None
    src = Path(str(source))
    return {"source": str(src.relative_to(hw.ROOT)) if src.is_relative_to(hw.ROOT) else "generated",
            "top": top, "flags": flags,
            "yosys_luts": m.luts, "yosys_ffs": m.ffs, "yosys_carry": m.carry, "rom_bits": m.rom_bits, **vendor}


def solve(rows: dict, features: dict):
    """vendor LUTs ~ sum(coef * feature), the estimates never below the vendor's numbers and the sum of vendor * estimate
    smallest (linear programme: the big designs, which decide whether a design fits, weigh most).
    Returns the coefficients and the estimate / ISE ratios of the designs that are not outliers."""
    import numpy as np
    from scipy.optimize import linprog

    names = list(rows)
    x = np.array([[f(rows[n]) for f in features.values()] for n in names], dtype=float)
    y = np.array([rows[n][KEY] for n in names], dtype=float)
    keep = np.array([n not in OUTLIERS for n in names])
    r = linprog(c=(x[keep] * y[keep, None]).sum(axis=0), A_ub=-x, b_ub=-y, bounds=[(0, None)] * x.shape[1])
    return dict(zip(features, r.x)), ((x @ r.x) / y)[keep]


def report(rows: dict) -> None:
    """Fit the model of fit.py and the variants without one term each: a term that does not earn its place
    has the coefficient 0 or a mean over-estimate that does not grow when it is dropped."""
    for drop in (None, *[k for k in FEATURES if k != "const"]):
        coef, ratio = solve(rows, {k: f for k, f in FEATURES.items() if k != drop})
        print(f"without {drop}: " + ", ".join(f"{k}={v:.3f}" for k, v in coef.items())
              + f"; estimate/ISE mean {ratio.mean():.3f} max {ratio.max():.3f}")
    if KEY != "ise_luts":
        return
    ratio = [d["ise_slices"] * 4 / d["ise_pairs"] for d in rows.values()]
    print(f"occupied slices * 4 / LUT-FF pairs: min {min(ratio):.2f}, mean {sum(ratio) / len(ratio):.2f}")
    for n, d in sorted(rows.items(), key=lambda t: -t[1]["ise_slices"])[:4]:
        print(f"  most slices: {n} {d['ise_slices']} of 1430 ({d['ise_luts']} LUT, {d['ise_ffs']} FF, {d['ise_pairs']} pairs)")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--board", choices=list(CONFIGS), default="mojo_v3", help="the board (and flow) to fit the estimate for")
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--no-compile", action="store_true", help="use the build directories as hw_regress.py left them")
    ap.add_argument("--report", action="store_true", help="only fit the file as it is")
    args = ap.parse_args()
    configure(args.board)
    data = json.loads(DATA.read_text()) if DATA.exists() else {"_about": f"{args.board} builds with --board {args.board} alone "
                                                                          "(scripts/hw_regress.py designs), measured by scripts/calibrate_fit.py", "designs": {}}
    if not args.report:
        names = list(hw.DESIGNS)
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            data["designs"] = dict(sorted((n, r) for n, r in zip(names, pool.map(
                lambda n: measure(n, *hw.DESIGNS[n], not args.no_compile), names)) if r))
        DATA.write_text(json.dumps(data, indent=1, sort_keys=True) + "\n")
        print(f"{len(data['designs'])} of {len(names)} designs measured")
    report(data["designs"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
