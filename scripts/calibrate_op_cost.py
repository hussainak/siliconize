#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""Regenerate tests/data/op_cost.json, the data `layout.OP_COST` (the LUTs of one unrolled multiply-accumulate, LayerNorm element,
Softmax element and Add element per device family) is fitted to, and fit it. The loop forms' counterpart is
scripts/calibrate_loop_cost.py (`layout.LOOP_COST`), and the two are measured the same way: for the board of each family, the
model with the stage and the model without it are compiled by the board flow and counted with the family's own tool
(Quartus, Vivado, the Yosys of the build flow, the calibrated Yosys count for Spartan-6; see calibrate_loop_cost.count), and the
stage's cost is the difference. Here every stage is unrolled (the layout forced to no loops), and the stage's cost per element is
the difference over its elements (a LayerNorm / RMSNorm / Softmax tensor: its values; a MatMul: its multiply-accumulates M x K x N;
an Add: its values).

Both models end in the same Dense layer over the same number of values (the stage's output next to one tensor, against the two
tensors it reads next to each other), so that no dead logic is removed in the baseline and the consumer costs the same:

    norm / softmax   Dense -> Reshape -> [stage] -> Flatten -> Dense          (baseline: without the stage)
    matmul           A, B = Dense, Dense -> Concat(MatMul(A, B), A) -> Dense  (baseline: Concat(A, B) -> Dense)
    add              A, B = Dense, Dense -> Concat(Add(A, B), A) -> Dense     (baseline: Concat(A, B) -> Dense)

    .venv/bin/python scripts/calibrate_op_cost.py [--family F ...] [--jobs N]    # measure (merging into the file), fit
    .venv/bin/python scripts/calibrate_op_cost.py --report                       # only fit the file as it is"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import calibrate_loop_cost as loops  # noqa: E402

DATA = ROOT / "tests" / "data" / "op_cost.json"
BOARDS = loops.BOARDS
FEATURES = loops.FEATURES
ROW_SIZES = [(2, 16), (4, 16), (2, 32)]            # (rows, row length) of the norm and softmax tensors
RMS_SIZES = [(2, 16), (2, 32)]
MATMUL_SIZES = [4, 6, 8]                                 # M = K = N: 64 to 512 multiply-accumulates
# Vivado synthesis of the larger designs needs more than the 5 GB the runs are limited to (the OOM killer ended the baselines of
# 8 x 8 x 8 multiply-accumulates and of 64 Add values; the norm and Softmax points are smaller as well): its points have 4 to 125 elements
VIVADO_SIZES = {"row": [(1, 4), (1, 8), (1, 16)], "rms": [(1, 8), (1, 16)], "matmul": [3, 4, 5], "add": [8, 16, 32]}
ADD_SIZES = [16, 32, 64]
KINDS = ("layernorm", "rmsnorm", "softmax", "matmul", "add")    # the stages, and their baselines:
BASELINE = {"layernorm": "none", "rmsnorm": "none", "softmax": "none", "matmul": "concat", "add": "concat"}


def key_of(kind, *size) -> str:
    return f"{kind}_{'x'.join(map(str, size))}"


def points(family: str | None = None) -> list[tuple]:
    """(kind, *size) of every design measured for `family`: the baselines, then the stages."""
    v = VIVADO_SIZES if family == "xilinx7" else {"row": ROW_SIZES, "rms": RMS_SIZES, "matmul": MATMUL_SIZES, "add": ADD_SIZES}
    return ([("none", r, d) for r, d in v["row"]] + [("concat_mm", m) for m in v["matmul"]] + [("concat_add", n) for n in v["add"]]
            + [(k, r, d) for k in ("layernorm", "softmax") for r, d in v["row"]] + [("rmsnorm", r, d) for r, d in v["rms"]]
            + [("matmul", m) for m in v["matmul"]] + [("add", n) for n in v["add"]])


def elements(kind, *size) -> int:
    """How many elements of the stage the point has (the stage's cost is the difference over this)."""
    return {"matmul": lambda m: m ** 3, "add": lambda n: n}.get(kind, lambda r, d: r * d)(*size)


def model(kind, *size):
    import numpy as np
    import siliconize.ml as ml

    if kind not in ("matmul", "add", "concat_mm", "concat_add"):
        return loops.model(kind if kind != "none" else None, *size)
    n = size[0]
    values = n * n if kind in ("matmul", "concat_mm") else n
    rng = np.random.RandomState(values * 7 + n)

    def src(layer, *tensors):
        layer.src = tensors
        return layer

    dense = lambda: ml.Dense(rng.randn(values, FEATURES) * 0.5, rng.randn(values))
    a, b = (ml.Dense(rng.randn(values, FEATURES) * 0.5, rng.randn(values)), src(dense(), 0))
    out = ml.Dense(rng.randn(2, 2 * values) * 0.5, rng.randn(2))
    if kind == "matmul":        # tensors 1..: A, A (n, n), B, B (n, n); the MatMul reads (2, 4)
        layers = [a, ml.Reshape((n, n)), b, ml.Reshape((n, n)), src(ml.MatMul(), 2, 4), ml.Flatten(), src(ml.Flatten(), 2),
                  src(ml.Concat(axis=-1), 6, 7), out]
    elif kind == "add":
        layers = [a, b, src(ml.Add(), 1, 2), src(ml.Concat(axis=-1), 3, 1), out]
    elif kind == "concat_mm":
        layers = [a, ml.Reshape((n, n)), b, ml.Reshape((n, n)), src(ml.Flatten(), 2), src(ml.Flatten(), 4),
                  src(ml.Concat(axis=-1), 5, 6), out]
    else:
        layers = [a, b, src(ml.Concat(axis=-1), 1, 2), out]
    return ml.from_graph(ml.ModelGraph(layers, FEATURES), rng.randn(200, FEATURES) * 3)


def source(kind, *size) -> str:
    """The generated module with every stage unrolled."""
    import siliconize.ml.codegen as codegen
    from siliconize.ml.layout import Layout

    qm = model(kind, *size)
    saved, codegen.choose_layout = codegen.choose_layout, lambda q, dev, min_ram=0: Layout("ice40up5k", frozenset(), 0, 0, True)
    try:
        return qm.to_siliconize_source("net", outputs="logits")
    finally:
        codegen.choose_layout = saved


def job(args):
    family, kind, size = args
    try:
        return family, key_of(kind, *size), loops.count(family, source(kind, *size))
    except Exception as e:                                          # (a failed build leaves the point out)
        return family, key_of(kind, *size), {"error": f"{type(e).__name__}: {str(e)[:300]}"}


def stage_costs(rows: dict) -> dict:
    """{kind: [(key, LUTs per element)]} of one family's measurements: (the model with the stage - the model without it) /
    the stage's elements."""
    out = {}
    for k, v in rows.items():
        kind, size = k.rsplit("_", 1)
        if kind not in KINDS:
            continue
        base_kind = {"none": "none", "concat": "concat_mm" if kind == "matmul" else "concat_add"}[BASELINE[kind]]
        base = rows.get(f"{base_kind}_{size}")
        if base and "luts" in v and "luts" in base:
            out.setdefault(kind, []).append((k, (v["luts"] - base["luts"]) / elements(kind, *map(int, size.split("x")))))
    return out


def fit_constants(data: dict) -> dict:
    """{family: (multiply-accumulate, norm element, softmax element, add element)}: the mean cost per element over the points of
    the family (LayerNorm and RMSNorm together), rounded to LUTs."""
    constants = {}
    for family, rows in data["designs"].items():
        costs = stage_costs(rows)
        mean = lambda ks: round(sum(c for k in ks for _, c in costs.get(k, [])) / sum(len(costs.get(k, [])) for k in ks))
        if all(costs.get(k) for k in KINDS):
            constants[family] = (mean(["matmul"]), mean(["layernorm", "rmsnorm"]), mean(["softmax"]), mean(["add"]))
    return constants


def report(data: dict) -> None:
    for family, rows in data["designs"].items():
        for kind, costs in stage_costs(rows).items():
            print(f"{family:9} {kind:10} " + "  ".join(f"{k.rsplit('_', 1)[1]}:{c:.1f}" for k, c in sorted(costs)))
    print("fitted OP_COST (mac, norm, softmax, add):", fit_constants(data))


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
    ap.add_argument("--reverse", action="store_true", help="measure the points last to first (a second run for the same family)")
    ap.add_argument("--report", action="store_true", help="only fit the file as it is")
    args = ap.parse_args()
    data = json.loads(DATA.read_text()) if DATA.exists() else {"designs": {}}
    if not args.report:
        (ROOT / "build").mkdir(exist_ok=True)
        for family in args.family:
            rows = data["designs"].setdefault(family, {})
            todo = [(family, p[0], p[1:]) for p in points(family) if "luts" not in rows.get(key_of(*p), {})]
            todo = todo[::-1] if args.reverse else todo
            with ProcessPoolExecutor(1 if family == "xilinx7" else args.jobs) as pool:
                for fam, key, row in pool.map(job, todo):
                    print(f"{fam} {key}: {row}", flush=True)
                    save(family, key, row)
    report(data)
    return 0


if __name__ == "__main__":
    sys.exit(main())
