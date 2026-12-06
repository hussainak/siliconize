#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""Regenerate tests/data/ram_cost.json, the data the RAM terms of `layout.FAMILY_COST` (the LUTs of a Dense layer whose weights
are in block RAM: a base, and a cost per element of a tensor that stays registers) are fitted to, and fit them.

Per point: a random MLP (ReLU between the layers) with every Dense layer forced to the RAM form, compiled for the board of each
family and counted with the family's own tool, exactly as scripts/calibrate_loop_cost.count (Quartus for MAX 10, Vivado for
Artix-7, the calibrated Yosys count for Spartan-6, the build flow's Yosys for iCE40 and ECP5). The model of the estimate is
`layers * base + per_unit * registered`, where `registered` is the number of tensor elements `layout.tensor_luts` keeps in
registers (the input ports, a tensor below `timing.RAM_MIN_BITS`). The fit is the linear programme of scripts/calibrate_fit.py:
the estimate never below a measured count, the sum of count * estimate smallest (the large designs weigh most).

    .venv/bin/python scripts/calibrate_ram_cost.py [--family F ...] [--jobs N]    # measure (merging into the file), fit
    .venv/bin/python scripts/calibrate_ram_cost.py --report                       # only fit the file as it is"""

from __future__ import annotations

import argparse
import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import calibrate_loop_cost as loops  # noqa: E402

DATA = ROOT / "tests" / "data" / "ram_cost.json"
BOARDS = loops.BOARDS
SIZES = [(8, 8), (16, 16), (32, 32), (64, 64), (8, 16, 8), (16, 32, 16), (32, 64, 2), (64, 64, 2)]


def key_of(sizes) -> str:
    return "x".join(map(str, sizes))


def model(sizes):
    """A random MLP ``sizes[0] -> ... -> sizes[-1]`` with ReLU between the layers, quantized."""
    import numpy as np
    import siliconize.ml as ml

    rng = np.random.RandomState(0)
    layers = []
    for k, (n_in, n_out) in enumerate(zip(sizes, sizes[1:])):
        layers += [ml.Dense(rng.randn(n_out, n_in) * 0.5, rng.randn(n_out))] + ([ml.ReLU()] if k < len(sizes) - 2 else [])
    return ml.from_graph(ml.ModelGraph(layers, sizes[0]), rng.randn(64, sizes[0]))


def source(sizes) -> str:
    """The generated module with every Dense layer in the RAM form."""
    import siliconize.ml.codegen as codegen
    from siliconize.ml.layout import Layout
    from siliconize.ml.quantize import QDense

    qm = model(sizes)
    ids = frozenset(id(s) for s in qm.stages if isinstance(s, QDense))
    saved, codegen.choose_layout = codegen.choose_layout, lambda q, dev, min_ram=0: Layout("ice40up5k", ids, 0, 0, True)
    try:
        return qm.to_siliconize_source("net", outputs="logits")
    finally:
        codegen.choose_layout = saved


def features(sizes) -> tuple[int, int]:
    """(Dense layers, tensor elements that stay registers) of the model: what `layout.ram_luts` charges `base` and `per_unit` for."""
    from siliconize.ml.layout import tensor_luts
    from siliconize.ml.quantize import QDense

    layers = [s for s in model(sizes).stages if isinstance(s, QDense)]
    registered = sum(tensor_luts(1, s.rows * s.in_features, s.src[0] == 0) + tensor_luts(1, s.rows * s.out_features) for s in layers)
    return len(layers), registered


def job(args):
    family, sizes = args
    try:
        return family, key_of(sizes), loops.count(family, source(sizes))
    except Exception as e:                                          # (a failed build leaves the point out)
        return family, key_of(sizes), {"error": f"{type(e).__name__}: {str(e)[:300]}"}


def fit_family(rows: dict) -> tuple[int, int]:
    """(base, per_unit) of one family's measurements, whole LUTs: the linear programme, then the per-unit term rounded up and
    the base the smallest that keeps the estimate at or above every point."""
    import numpy as np
    from scipy.optimize import linprog

    pts = [(tuple(map(int, k.split("x"))), v["luts"]) for k, v in sorted(rows.items()) if "luts" in v]
    x = np.array([features(s) for s, _ in pts], dtype=float)
    y = np.array([n for _, n in pts], dtype=float)
    r = linprog(c=(x * y[:, None]).sum(axis=0), A_ub=-x, b_ub=-y, bounds=[(0, None)] * 2)
    per_unit = math.ceil(r.x[1] - 1e-9)
    base = max(math.ceil(max((n - per_unit * reg) / layers for (layers, reg), n in zip(x, y))), 0)
    return base, per_unit


def fit_constants(data: dict) -> dict:
    """{family: (RAM base, RAM per input/output)} of the families that have all their points measured."""
    return {family: fit_family(rows) for family, rows in data["designs"].items()
            if all("luts" in rows.get(key_of(s), {}) for s in SIZES)}


def report(data: dict) -> None:
    for family, rows in data["designs"].items():
        print(f"{family:9} " + "  ".join(f"{k}:{v.get('luts')}" for k, v in sorted(rows.items())))
    print("fitted (RAM base, per unit):", fit_constants(data))


def save(family: str, key: str, row: dict) -> None:
    """Merge one row into the file (runs for other families write it at the same time: under a lock)."""
    import fcntl

    with open(DATA.with_suffix(".lock"), "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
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
            todo = [(family, s) for s in SIZES if "luts" not in rows.get(key_of(s), {})]
            with ProcessPoolExecutor(1 if family == "xilinx7" else args.jobs) as pool:
                for fam, key, row in pool.map(job, todo):
                    print(f"{fam} {key}: {row}", flush=True)
                    save(family, key, row)
    report(data)
    return 0


if __name__ == "__main__":
    sys.exit(main())
