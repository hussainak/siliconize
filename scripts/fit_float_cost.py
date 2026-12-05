#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""Refit the float layout cost model (`siliconize.ml.floatmodel.FLOAT_COST`, docs/ML.md "Float layout cost model").

The layout rule (`layout.float_costs`) prices every stage of a float model as a sum of terms (`layout.float_terms`): the
stand-alone float operators (add, mul, cmp, div, sqrt, exp: scripts/float_cost.py) and four terms that only exist inside
generated designs, "loop" (control, counters and RAM ports of one hardware loop), "input" (an input port a loop reads), "norm"
and "softmax" (one LayerNorm / RMSNorm or Softmax loop with its shared units). The operator costs stay as measured; the four
design terms are fitted per format to Yosys `synth_xilinx` (Spartan-6, LUTs and inverters, as siliconize/fit.py counts them) of
every float model the repository builds, each with every stage a loop, stored in tests/data/float_cost.json.

    .venv/bin/python scripts/fit_float_cost.py --measure [--jobs 2] [--only NAME ...] [--formats float16 ...]
    .venv/bin/python scripts/fit_float_cost.py                     # fit the stored data, print the constants and the table

`fit` is a linear programme per format (the rule of siliconize/fit.py): minimise the total relative overestimate subject to
estimate >= measurement for every design and the four terms >= 0, then round the terms up to whole LUTs. The test
(tests/test_float_cost_fit.py) recomputes it from the data file and requires the constants of FLOAT_COST to equal it."""

from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "tests"), str(ROOT / "examples" / "ml"), str(ROOT)]
DATA = ROOT / "tests" / "data" / "float_cost.json"
FITTED = ("norm", "softmax")        # fitted; every other term of FLOAT_COST is a measured operator
FORMATS = ("float16", "bfloat16", "float32")
BOARD = "mojo_v3"                                      # the board the designs are compiled for (it decides the shared DSP blocks)
_trained: dict = {}


def corpus(weight_format: str) -> dict:
    """{name: FloatModel}: every float model the tests and the regression build, in the format."""
    import warnings

    import siliconize.ml as ml
    from hw_regress import float_ml_model
    from siliconize.ml.datasets import digits_split, iris_split
    from test_ml_float import _folded_cnn, _small_cnn
    from test_ml_float_norm import _model
    from test_ml_float_transformer import _block

    fmt = {"weight_format": weight_format}
    out = {f"hw_{n}": float_ml_model(n, weight_format) for n in ("float16", "float16_norm")}
    graphs = {"small_cnn": _small_cnn(), "folded_cnn": _folded_cnn(),
              **{f"norm_{k}": _model(k) for k in ("mlp", "conv", "mask", "tiny", "rows", "period")},
              "block_tiny": _block(seq=2, feats=2, d=2, ffn=2, classes=2, mask=True), "block_small": _block(seq=3, feats=2, d=4, ffn=8, mask=True),
              "block": _block(), "block_wide": _block(seq=6, feats=4, d=16, ffn=32),
              "block_d16": _block(seq=6, feats=4, d=16, ffn=16), "block_p2": _block(seq=8, feats=8, d=16, ffn=16),
              "block_example": _block(seq=8, feats=8, d=16, ffn=32)}      # the size of examples/ml/train_tiny_transformer.py
    out |= {name: ml.from_graph(g, x, **fmt) for name, (g, x) in graphs.items()}
    import train_ocr8_torch
    import train_sklearn
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pipe = _trained.setdefault("iris", train_sklearn.train())
    out["iris"] = ml.from_sklearn(pipe, iris_split()[0], **fmt)
    xt = digits_split()[0]
    out["digits_cnn"] = ml.from_torch(_trained.setdefault("digits", train_ocr8_torch.train()), xt, normalize=(0.0, 16.0), **fmt)
    return out


def loops_device(fm) -> dict:
    """A device (the board's, with the LUTs of the model with every stage a loop) on which the layout rule makes every stage with
    a loop form one. Unrolled, the float stages are 5 to 1000 times larger than any device (a 4 x 8 Dense layer is 17k LUTs
    in float16), so the designs of the data file are the loop layouts: that is also where the cost model decides."""
    from siliconize.ml import layout
    from siliconize.scheduling import DEVICES

    base = DEVICES[layout.board_device(BOARD)]
    return {**base, "luts": sum(layout.float_costs(fm, base)[2].values())}


def features(fm, device: str) -> dict:
    """{term of FLOAT_COST: count} of the layout `choose_layout` picks on `device`: the loop terms of its loops, the unrolled
    terms of the other stages."""
    from siliconize.ml import layout

    ram = layout.choose_layout(fm, device).ram_layers
    total: dict = {}
    for stage, unrolled, loop in layout.float_terms(fm):
        for k, n in (loop if id(stage) in ram else unrolled).items():
            total[k] = total.get(k, 0) + n
    return dict(sorted(total.items()))


def terms_of(fm) -> dict:
    """The terms of the layout with every stage a loop (`loops_device`)."""
    from siliconize.scheduling import DEVICES

    DEVICES["probe"] = loops_device(fm)
    return features(fm, "probe")


def rom_kbit(fm) -> float:
    """The constants of the model's stages (weights, biases, gains, an Add's constant) in kbit. The vendor flow puts them into
    block RAM, Yosys `synth_xilinx` for Spartan-6 maps no block RAM and leaves every ROM in LUTs (siliconize/fit.py): the fit
    needs them as a column that is not part of the estimate."""
    import numpy as np

    return sum(np.size(getattr(layer, a)) for layer, _ in fm.stage_uses() for a in ("weight", "bias", "const")
               if getattr(layer, a, None) is not None) * fm.weight_bits / 1024


def measure(job):
    """One design: write it for the probe device, compile for the board, count the LUTs, FFs and DSP blocks of the bare design
    with Yosys. Returns the record of the data file."""
    from siliconize import steps
    from siliconize.ml import layout
    from siliconize.tools import cell_counts, synthesize
    from siliconize.verilog import emit_verilog

    name, fmt = job
    fm = corpus(fmt)[name]
    record = {"model": name, "format": fmt, "terms": terms_of(fm), "rom_kbit": rom_kbit(fm)}
    record["loops"] = len(layout.choose_layout(fm, "probe").ram_layers)
    with tempfile.TemporaryDirectory(dir=ROOT / "build") as tmp:
        src = fm.write(Path(tmp) / "net.py", "net", device="probe")
        try:
            g = steps.compile_design(src, "net", board=BOARD, auto_lanes=False).graph
        except Exception as e:                  # a compiler failure is a finding, kept in the file (no fit data)
            return record | {"error": f"{type(e).__name__}: {str(e).splitlines()[0][-200:]}"}
        (Path(tmp) / "d.v").write_text(emit_verilog(g))
        r = synthesize(Path(tmp), "d.v", g.module, "spartan6")
    cells = cell_counts(r.summary) if r.ok else {}
    record |= {"yosys_luts": sum(n for k, n in cells.items() if k.startswith("LUT") or k == "INV"),
               "yosys_ffs": sum(n for k, n in cells.items() if k.startswith("FD")), "dsp": cells.get("DSP48A1", 0)}
    return record


def fit(rows: list, cost: dict) -> dict:
    """{format: {"norm", "softmax", "rom": LUTs}}: the fitted terms. `cost`: FLOAT_COST (its measured operator terms price the
    rest of every design). Per format a linear programme: the smallest total relative overestimate with estimate + ROM >=
    Yosys for every design, the three terms >= 0, rounded up to whole LUTs (so the inequality survives). "rom" is the LUTs per
    kbit of constants that Yosys leaves in LUTs (`rom_kbit`): a column of the fit, not a term of the estimate (the weights are
    block RAM in the vendor flow, `layout.float_costs` counts the RAM)."""
    import numpy as np
    from scipy.optimize import linprog

    out = {}
    columns = (*FITTED, "rom")
    for fmt in FORMATS:
        sub = [r for r in rows if r["format"] == fmt]
        if not sub:
            continue
        a = np.array([[r["terms"].get(k, 0) for k in FITTED] + [r["rom_kbit"]] for r in sub], dtype=float)
        y = np.array([r["yosys_luts"] - sum(n * cost[fmt][k] for k, n in r["terms"].items() if k not in FITTED) for r in sub], dtype=float)
        y_abs = np.array([r["yosys_luts"] for r in sub], dtype=float)
        res = linprog(c=(a / y_abs[:, None]).sum(axis=0), A_ub=-a, b_ub=-y, bounds=[(0, None)] * len(columns))
        assert res.success, f"{fmt}: no estimate stays above Yosys with the operator costs: {res.message}"
        out[fmt] = {k: math.ceil(v - 1e-6) for k, v in zip(columns, res.x)}
    return out


def table(rows: list, cost: dict, rom: dict) -> str:
    """The designs with Yosys, the estimate of `cost` and the same plus the ROM LUTs Yosys counts (`rom`: LUTs per kbit)."""
    lines = [f"{'model':18} {'format':9} {'loops':>5} {'Yosys':>7} {'estimate':>8} {'ROM':>6} {'est/Yosys':>9} {'(est+ROM)/Yosys':>16}"]
    for r in sorted(rows, key=lambda r: (r["format"], r["model"])):
        est = round(sum(n * cost[r["format"]][k] for k, n in r["terms"].items()))
        luts = round(r["rom_kbit"] * rom[r["format"]])
        lines.append(f"{r['model']:18} {r['format']:9} {r['loops']:5} {r['yosys_luts']:7} {est:8} {luts:6} "
                     f"{est / r['yosys_luts']:9.2f} {(est + luts) / r['yosys_luts']:16.2f}")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--measure", action="store_true", help="run Yosys on the designs not in the file")
    ap.add_argument("--jobs", type=int, default=2, help="Yosys runs at a time")
    ap.add_argument("--only", nargs="+", help="only these models")
    ap.add_argument("--redo", action="store_true", help="measure the designs that are in the file again")
    ap.add_argument("--refresh", action="store_true", help="recompute the terms of the designs in the file (no Yosys)")
    ap.add_argument("--formats", nargs="+", default=list(FORMATS))
    args = ap.parse_args()
    from siliconize.ml.floatmodel import FLOAT_COST

    rows = json.loads(DATA.read_text()) if DATA.exists() else []
    save = lambda: DATA.write_text(json.dumps(sorted(rows, key=lambda r: (r["format"], r["model"])), indent=1) + "\n")  # noqa: E731
    if args.measure:
        (ROOT / "build").mkdir(exist_ok=True)
        have = {(r["model"], r["format"]) for r in rows}
        jobs = [(name, fmt) for fmt in args.formats for name in corpus(fmt)
                if (not args.only or name in args.only) and (args.redo or (name, fmt) not in have)]
        with ProcessPoolExecutor(args.jobs) as pool:
            for rec in pool.map(measure, jobs):
                rows = [r for r in rows if (r["model"], r["format"]) != (rec["model"], rec["format"])] + [rec]
                save()
                print(rec, flush=True)
    if args.refresh:                          # the terms again from the models (the layout rule changed), no Yosys
        for fmt in FORMATS:
            for name, fm in corpus(fmt).items():
                for r in rows:
                    if (r["model"], r["format"]) == (name, fmt):
                        r["terms"], r["rom_kbit"] = terms_of(fm), rom_kbit(fm)
        save()
    rows = [r for r in rows if "error" not in r]
    fitted = fit(rows, FLOAT_COST)
    for fmt, terms in fitted.items():
        print(fmt, terms)
    print(table(rows, FLOAT_COST, {f: fitted[f]["rom"] for f in fitted}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
