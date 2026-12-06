#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""Regenerate tests/data/loop_cost.json, the data `layout.LOOP_COST` (the cost of one normalising loop and of one softmax
loop per device family) is fitted to, and fit it.

Per point (a LayerNorm / RMSNorm / Softmax of R rows of D values): a small model with the stage as a loop (the layout forced:
that stage only, its tensors in block RAM) and the same model without the stage (a Flatten instead). Both are compiled for the
board of each family and counted with the family's own tool, the stage's cost is the difference:

    spartan6 (mojo_v3)       Yosys `synth_xilinx` count of the board design, as the fit judge's calibrated estimate (fit.estimate)
    xilinx7  (arty_a7_35)    Vivado synthesis, slice LUTs
    max10    (max1000)       Quartus Analysis & Synthesis, logic elements (the number the fit judge uses)
    ice40    (icebreaker)    Yosys `synth_ice40` of the board's build flow, LUT4 cells (what nextpnr packs; a design the UP5K
                             cannot hold is not placed, but it is counted)
    ecp5     (ulx3s_25f)     Yosys `synth_ecp5` of the board's build flow, LUT4 cells

    .venv/bin/python scripts/calibrate_loop_cost.py [--family F ...] [--jobs N]    # measure (merging into the file), fit
    .venv/bin/python scripts/calibrate_loop_cost.py --report                       # only fit the file as it is
Needs the tool of each family (QUARTUS_ROOTDIR, XILINX_VIVADO); two builds at a time is the default, Vivado one."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
DATA = ROOT / "tests" / "data" / "loop_cost.json"
BOARDS = {"spartan6": "mojo_v3", "xilinx7": "arty_a7_35", "max10": "max1000", "ice40": "icebreaker", "ecp5": "ulx3s_25f"}
# (rows, row length): tensors of 256 values, which are block RAM (timing.RAM_MIN_BITS; Yosys keeps a smaller memory in logic) and so not in the stage's cost
SIZES = [(4, 64), (8, 32), (16, 16), (8, 64)]
RMS_SIZES = [(8, 32), (16, 16)]
FEATURES = 2


def points() -> list[tuple[str | None, int, int]]:
    """(stage kind, rows, row length) of every design measured: the models without the stage, then with it."""
    return ([(None, r, d) for r, d in SIZES] + [("layernorm", r, d) for r, d in SIZES] + [("rmsnorm", r, d) for r, d in RMS_SIZES]
            + [("softmax", r, d) for r, d in SIZES])


def key_of(kind, rows, d) -> str:
    return f"{kind or 'none'}_{rows}x{d}"


def model(kind: str | None, rows: int, d: int):
    """The quantized model: a Dense layer to rows x d values, the stage (none: left out), a Dense layer to 2 outputs. Both
    Dense layers are loops too (`source`), so the stage's tensors are RAMs read and written by loops, as in a real model."""
    import numpy as np
    import siliconize.ml as ml

    rng = np.random.RandomState(rows * 100 + d)
    stage = {"layernorm": lambda: ml.LayerNorm(0.5 + rng.rand(d), rng.randn(d) * 0.2, 1e-5),
             "rmsnorm": lambda: ml.RMSNorm(0.5 + rng.rand(d)), "softmax": lambda: ml.Softmax(-1), None: None}[kind]
    layers = [ml.Dense(rng.randn(rows * d, FEATURES) * 0.5, rng.randn(rows * d)), ml.Reshape((rows, d)),
              *([stage()] if stage else []), ml.Flatten(),
              ml.Dense(rng.randn(2, rows * d) * 0.5, rng.randn(2))]
    return ml.from_graph(ml.ModelGraph(layers, FEATURES), rng.randn(200, FEATURES) * 3)


def source(kind: str | None, rows: int, d: int) -> str:
    """The generated module with every stage as a loop: the tensors are block RAM."""
    import siliconize.ml.codegen as codegen
    from siliconize.ml.layout import Layout
    from siliconize.ml.quantize import QDense, QNorm, QSoftmax

    qm = model(kind, rows, d)
    ids = frozenset(id(s) for s in qm.stages if isinstance(s, (QDense, QNorm, QSoftmax)))
    saved, codegen.choose_layout = codegen.choose_layout, lambda q, dev, min_ram=0: Layout("ice40up5k", ids, 0, 0, True)
    try:
        return qm.to_siliconize_source("net", outputs="logits")
    finally:
        codegen.choose_layout = saved


def count(family: str, source_text: str) -> dict:
    """What the family's tool counts of the board design built from `source_text`."""
    from siliconize import boards, fit, steps
    from siliconize.testbench import generate_inputs
    from siliconize.vendors import flows, quartus, vivado

    board = boards.get(BOARDS[family])
    with tempfile.TemporaryDirectory(dir=ROOT / "build") as tmp:
        out = Path(tmp)
        path = out / "net.py"
        path.write_text(source_text)
        c = steps.compile_design(path, "net", board=board.name)
        built = steps.build_dataflow(c)
        design = f"{c.top}.v"                    # (only the design and the board wrapper are counted: no test vectors, whose
        (out / design).write_text(built.verilog)  # golden outputs would run the loops in Python)
        inputs, _ = generate_inputs(c.graph, 1, 1)
        _, files = steps.write_board(board.name, out, c.graph, design, inputs, [(0,) * len(c.graph.outputs)] * len(inputs), False)
        wrapper = files["wrapper"]
        if family == "spartan6":
            m = fit.measure(out, design, wrapper, board.top, "spartan6")
            return {"luts": fit.estimate(m), "yosys_luts": m.luts}
        if family == "max10":
            return {"luts": quartus.synthesize(out, [design, wrapper], board.top, board).get("Total logic elements")}
        if family == "xilinx7":
            work = out / "vivado"
            work.mkdir()
            vivado.run_tcl(work, "synth.tcl", flows.vivado_project(
                board.top, board.part, [f"../{design}", f"../{wrapper}"], [f"../{board.name}.xdc"],
                [f"report_utilization -file {board.top}.util.rpt"]))
            used = vivado.read_reports(work, board.top)[2]      # ("Slice LUTs*" when the design is over the device)
            return {"luts": next(v for k, v in used.items() if k.startswith("Slice LUTs"))[0]}
        m = fit.measure(out, design, wrapper, board.top, family, flows.board_synth(board))     # (the build flow's own synthesis)
        return {"luts": m.luts}


def job(args):
    family, kind, rows, d = args
    try:
        return family, key_of(kind, rows, d), count(family, source(kind, rows, d))
    except Exception as e:                                          # (a failed build leaves the point out)
        return family, key_of(kind, rows, d), {"error": f"{type(e).__name__}: {str(e)[:300]}"}


def stage_costs(rows: dict) -> dict:
    """{kind: [(point, LUTs of the stage = the model with it - the model without it)]} of one family's measurements."""
    out = {}
    for k, v in rows.items():
        kind, size = k.rsplit("_", 1)
        base = rows.get(f"none_{size}")
        if kind != "none" and base and "luts" in v and "luts" in base:
            out.setdefault(kind, []).append((k, v["luts"] - base["luts"]))
    return out


ROW_LENGTHS = (16, 32, 64)                  # the row lengths of the points (`layout.LOOP_ROWS`)


def fit_constants(data: dict) -> dict:
    """{family: ((norm at 16, 32, 64 values per row), (softmax at 16, 32, 64))}: the mean cost of the normalising stages
    (LayerNorm and RMSNorm) and of the Softmax over the points of the family with that row length, to 10 elements."""
    constants = {}
    for family, rows in data["designs"].items():
        costs = stage_costs(rows)

        def mean(kinds, d):
            found = [c for kind in kinds for k, c in costs.get(kind, []) if int(k.rsplit("x", 1)[1]) == d]
            return int(round(sum(found) / len(found), -1)) if found else None
        norm = tuple(mean(("layernorm", "rmsnorm"), d) for d in ROW_LENGTHS)
        soft = tuple(mean(("softmax",), d) for d in ROW_LENGTHS)
        if None not in norm + soft:
            constants[family] = (norm, soft)
    return constants


def report(data: dict) -> None:
    for family, rows in data["designs"].items():
        for kind, costs in stage_costs(rows).items():
            print(f"{family:9} {kind:10} " + "  ".join(f"{k.rsplit('_', 1)[1]}:{c}" for k, c in sorted(costs)))
    print("fitted LOOP_COST:", fit_constants(data))


def save(family: str, key: str, row: dict) -> None:
    """Merge one row into the file (runs for other families may write it at the same time)."""
    data = json.loads(DATA.read_text()) if DATA.exists() else {"designs": {}}
    data["designs"].setdefault(family, {})[key] = row
    DATA.write_text(json.dumps(data, indent=1, sort_keys=True) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--family", nargs="+", choices=list(BOARDS), default=list(BOARDS))
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--report", action="store_true", help="only fit the file as it is")
    args = ap.parse_args()
    data = json.loads(DATA.read_text()) if DATA.exists() else {"designs": {}}
    if not args.report:
        (ROOT / "build").mkdir(exist_ok=True)
        for family in args.family:
            rows = data["designs"].setdefault(family, {})
            todo = [(family, *p) for p in points() if "luts" not in rows.get(key_of(*p), {})]
            with ProcessPoolExecutor(1 if family == "xilinx7" else args.jobs) as pool:
                for fam, key, row in pool.map(job, todo):
                    print(f"{fam} {key}: {row}", flush=True)
                    save(family, key, row)
    report(data)
    return 0


if __name__ == "__main__":
    sys.exit(main())
