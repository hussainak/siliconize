#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""Regenerate tests/data/vivado_margin.json, the designs the safety margin of the `xilinx7` delay model is derived from.

For every ML design of scripts/hw_regress.py built for the Arty A7 (`hw_regress.py --board arty_a7_35 ...` leaves the
Vivado reports in build/hw_regress/<design>/vivado): the model's estimate of the design's longest per-cycle path
(the largest estimate of its schedule and pipelines, with the register overhead) and Vivado's post-route critical
path (clock period - worst setup slack). The margin follows by siliconize.timing.safe_margin from the ratios of these
and of the probe designs (tests/data/vivado_probes.json); tests/test_timing_vivado.py recomputes it.

    .venv/bin/python scripts/calibrate_margin.py [design ...]      # all designs with a Vivado build by default
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent)]
import hw_regress as hw                                          # noqa: E402
from siliconize import steps, timing                                 # noqa: E402
from siliconize.board_design import design_verilog                    # noqa: E402
from siliconize.vendors import vivado                                 # noqa: E402

BOARD = hw.BOARD = "arty_a7_35"
DATA = hw.ROOT / "tests" / "data" / "vivado_margin.json"


def model_path(source, family: str = "xilinx7") -> tuple[float, dict]:
    """The model's longest per-cycle path of a design compiled for the board: the largest of the pipeline stages
    (`plan`, the front and update plans) and the scheduled blocks and multi-cycle units, each plus the register overhead."""
    c = steps.compile_design(str(source), board=BOARD)
    g, fam = c.graph, timing.family(family)
    _, plan, _ = design_verilog(g, c.compiler, c.source.name, None, BOARD)
    parts = {}
    if plan is not None:
        parts["plan"] = plan.est_period
    for name in ("front_plan", "update_plan"):
        p = getattr(g, name, None)
        if p is not None and hasattr(p, "est_period"):
            parts[name] = p.est_period
    for b in getattr(g, "blocks", None) or []:
        if b.delays:
            parts["blocks"] = max(parts.get("blocks", 0.0), max(b.delays) + fam.reg_overhead)
    for u in getattr(g, "units", None) or []:
        if getattr(u, "mc", None):
            parts["units"] = max(parts.get("units", 0.0), max(u.mc["delays"]) + fam.reg_overhead)
    if not parts:
        parts["min_period"] = timing.min_period(g, family)
    return max(parts.values()), {k: round(v, 3) for k, v in parts.items()}


def main() -> int:
    data = json.loads(DATA.read_text()) if DATA.exists() else {"designs": {}}
    names = sys.argv[1:] or [n for n in hw.DESIGNS if (hw.BUILD / n / "vivado").is_dir()]
    for name in names:
        fmax, met, _ = vivado.read_reports(hw.BUILD / name / "vivado", "siliconize_top")
        if not fmax:
            print(f"{name}: no Vivado timing report (run hw_regress.py --board {BOARD} {name}): left out", file=sys.stderr)
            continue
        source = hw.DESIGNS[name][0]
        source = source() if callable(source) else hw.ROOT / source
        est, parts = model_path(source)
        data["designs"][name] = {"model_ns": round(est, 3), "vivado_ns": round(1000.0 / fmax, 3), "parts": parts}
        print(f"{name:<18} model {est:6.2f} ns  Vivado {1000.0 / fmax:6.2f} ns  ratio {1000.0 / fmax / est:.3f}  {parts}")
    data["_about"] = ("Per design built for the Arty A7: the model's longest per-cycle path and Vivado's post-route "
                      "critical path (ns), from scripts/calibrate_margin.py")
    DATA.write_text(json.dumps(data, indent=1, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
