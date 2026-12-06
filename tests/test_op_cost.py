# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""`layout.OP_COST` (the LUTs of one unrolled multiply-accumulate, LayerNorm element, Softmax element and Add element per
device family, M16.25) is the fit of the data in tests/data/op_cost.json, which scripts/calibrate_op_cost.py measures with the
tool of each family (the unrolled counterpart of tests/test_loop_cost.py)."""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import calibrate_op_cost as cal  # noqa: E402

from siliconize.ml.layout import OP_COST  # noqa: E402

DATA = json.loads((ROOT / "tests" / "data" / "op_cost.json").read_text())


def test_op_cost_is_the_fit_of_the_measurements():
    # OP_COST order: (multiply-accumulate, norm, softmax, add); the fit's order is the same
    assert {f: tuple(c) for f, c in cal.fit_constants(DATA).items()} == {f: tuple(c) for f, c in OP_COST.items()}


@pytest.mark.parametrize("family", sorted(OP_COST))
def test_every_point_was_measured_for_every_family(family):
    rows = DATA["designs"][family]
    for point in cal.points(family):
        assert rows[cal.key_of(*point)].get("luts"), (family, point)


@pytest.mark.parametrize("family", sorted(OP_COST))
def test_the_constant_is_between_the_smallest_and_largest_measured_element(family):
    costs = cal.stage_costs(DATA["designs"][family])
    for kind, i in (("matmul", 0), ("softmax", 2), ("add", 3)):
        cs = [c for _, c in costs[kind]]
        assert min(cs) - 1 <= OP_COST[family][i] <= max(cs) + 1, (family, kind)
    norm = [c for kind in ("layernorm", "rmsnorm") for _, c in costs[kind]]
    assert min(norm) - 1 <= OP_COST[family][1] <= max(norm) + 1
