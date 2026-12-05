#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""Regenerate tests/data/quartus_les.json, the data the fit judge for MAX 10 without Quartus (siliconize/fit.py, PROXY) is
fitted to, and fit it.

For every design of scripts/hw_regress.py: compile it with `--board max1000` (the compile judges the fit with Quartus
Analysis & Synthesis, `siliconize.vendors.quartus.synthesize`, whose report it leaves in the build directory: the logic
elements it counts, the number the judge uses), count the same design with Yosys (`synth_ice40`, 4-input LUTs like the LEs:
fit.measure) and, with --fit, also run the Quartus Fitter (the logic elements it places: minutes per design). The coefficients
of fit.PROXY are fitted to the synthesis count as for Spartan-6 (scripts/calibrate_fit.py: linear programme, the estimate
never below the count, its overestimate smallest where the design is big). Needs Quartus (QUARTUS_ROOTDIR); two designs at a
time is the default.

    .venv/bin/python scripts/calibrate_fit_quartus.py [--jobs N] [--fit] [names...]   # measure (merging into the file), fit
    .venv/bin/python scripts/calibrate_fit_quartus.py --report                         # only fit the file as it is
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent)]
import hw_regress as hw                                          # noqa: E402
from siliconize import boards, fit                               # noqa: E402
from siliconize.vendors import quartus                           # noqa: E402

DATA = hw.ROOT / "tests" / "data" / "quartus_les.json"
BOARD = hw.BOARD = "max1000"
# (in the order of fit.estimate's coefficients)
FEATURES = {"const": lambda d: 1, "yosys_luts": lambda d: d["yosys_luts"], "yosys_ffs": lambda d: d["yosys_ffs"],
            "yosys_carry": lambda d: d["yosys_carry"], "rom_bits": lambda d: d["rom_bits"]}


def yosys_row(out: Path) -> dict | None:
    """The Yosys counts of the board design built in `out` (fit.PROXY's synthesis command)."""
    wrapper = next((f.name for f in out.glob("*_max1000.v") if not f.name.startswith("tb_")), None)
    if wrapper is None:
        return None
    m = fit.measure(out, wrapper.removesuffix("_max1000.v") + ".v", wrapper, "siliconize_top", "max10", fit.PROXY["max10"][0])
    return m and {"yosys_luts": m.luts, "yosys_ffs": m.ffs, "yosys_carry": m.carry, "rom_bits": m.rom_bits}


def measure(name: str, source, top, flags, run_fit: bool, recount: dict | None = None) -> dict | None:
    """The row of one design: compile, read the synthesis the compile's judge left, count with Yosys. `recount` (the design's
    row): keep its Quartus numbers and count again in the build directory a run left."""
    out = hw.BUILD / name
    if recount and run_fit:                       # the Fitter on the design a run left
        wrapper = next(f.name for f in out.glob("*_max1000.v") if not f.name.startswith("tb_"))
        full = quartus.synthesize(out, [wrapper.removesuffix("_max1000.v") + ".v", wrapper], "siliconize_top", boards.get(BOARD), fit=True)
        row = {**recount, "fit_les": full.get("Total logic elements"), "fit_registers": full.get("Dedicated logic registers")}
        print(f"{name}: {row}", flush=True)
        return row
    if recount:
        counts = yosys_row(out)
        print(f"{name}: {counts}", flush=True)
        return counts and {**recount, **counts}
    if callable(source):
        try:
            source = source()
        except RuntimeError as e:
            print(f"{name}: not generated: {str(e)[-200:]}")
            return None
    cmd = [hw.PY, "-m", "siliconize", str(source), "--board", BOARD, "-o", str(out), "--lint", *flags]
    if top:
        cmd += ["--top", top]
    code, log = hw.run(cmd)
    wrapper = next((f.name for f in out.glob("*_max1000.v") if not f.name.startswith("tb_")), None)
    if wrapper is None:
        print(f"{name}: no board design ({log[-300:]})")
        return None
    design = wrapper.removesuffix("_max1000.v") + ".v"
    counts = yosys_row(out)
    files = [design, wrapper]
    full = quartus.synthesize(out, files, "siliconize_top", boards.get(BOARD), fit=True) if run_fit else {}    # (map first: its summary stays)
    summary = out / "synth_quartus" / "siliconize_top.map.summary"
    mapped = quartus.parse_summary(summary.read_text()) if summary.exists() else {}
    if counts is None or not mapped or (run_fit and not full):
        print(f"{name}: no measurement (yosys {counts}, map {mapped}, fit {full})")
        return None
    row = {**counts, "map_les": mapped["Total logic elements"], "map_registers": mapped.get("Dedicated logic registers"),
           "map_multipliers": mapped.get("Embedded Multiplier 9-bit elements")}
    if run_fit:
        row.update(fit_les=full["Total logic elements"], fit_registers=full.get("Dedicated logic registers"))
    print(f"{name}: {row}", flush=True)
    return row


def safe(name: str, run_fit: bool, recount: dict | None = None) -> dict | None:
    try:
        return measure(name, *hw.DESIGNS[name], run_fit, recount)
    except Exception as e:           # (a Yosys run that times out on a loaded machine: measure that design again)
        print(f"{name}: {type(e).__name__}: {str(e)[:200]}")
        return None


def solve(rows: dict, features: dict, target: str):
    """`target` ~ sum(coef * feature), the estimates never below it and the sum of target * estimate smallest (so the big
    designs, which decide whether a design fits, weigh most)."""
    import numpy as np
    from scipy.optimize import linprog

    names = list(rows)
    x = np.array([[f(rows[n]) for f in features.values()] for n in names], dtype=float)
    y = np.array([rows[n][target] for n in names], dtype=float)
    r = linprog(c=(x * y[:, None]).sum(axis=0), A_ub=-x, b_ub=-y, bounds=[(0, None)] * x.shape[1])
    return dict(zip(features, r.x)), (x @ r.x) / y


def report(rows: dict) -> None:
    both = [d["fit_les"] / d["map_les"] for d in rows.values() if "fit_les" in d]
    print(f"{len(rows)} designs; the Fitter ran on {len(both)}" + (f": Fitter LEs / synthesis LEs min {min(both):.3f}, "
          f"mean {sum(both) / len(both):.3f}, max {max(both):.3f}" if both else ""))
    for drop in (None, *[k for k in FEATURES if k != "const"]):
        coef, r = solve(rows, {k: f for k, f in FEATURES.items() if k != drop}, "map_les")
        print(f"without {drop}: " + ", ".join(f"{k}={v:.3f}" for k, v in coef.items())
              + f"; estimate/Fitter mean {r.mean():.3f} max {r.max():.3f}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("names", nargs="*", help="designs to (re)measure; default all")
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--fit", action="store_true", help="also run the Quartus Fitter (minutes per design)")
    ap.add_argument("--recount", action="store_true", help="work on the designs of the file in the build directories a run left: "
                    "count with Yosys again, or with --fit run the Fitter on them (no compile)")
    ap.add_argument("--report", action="store_true", help="only fit the file as it is")
    args = ap.parse_args()
    data = json.loads(DATA.read_text()) if DATA.exists() else {"board": BOARD, "designs": {}}
    if not args.report:
        names = args.names or (list(data["designs"]) if args.recount else [n for n in hw.DESIGNS if n not in data["designs"]])
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            for n, row in zip(names, pool.map(lambda n: safe(n, args.fit, data["designs"].get(n) if args.recount else None), names)):
                if row:
                    data["designs"][n] = row
                    DATA.write_text(json.dumps(data, indent=1, sort_keys=True) + "\n")
    report(data["designs"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
