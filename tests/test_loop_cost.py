# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""`layout.LOOP_COST` (the cost of a normalising loop and of a softmax loop per device family, M16.21) is the fit of the
data in tests/data/loop_cost.json, which scripts/calibrate_loop_cost.py measures with the tool of each family."""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import calibrate_loop_cost as cal  # noqa: E402

from siliconize.ml.layout import LOOP_COST, LOOP_ROWS, loop_cost  # noqa: E402

DATA = json.loads((ROOT / "tests" / "data" / "loop_cost.json").read_text())


def test_loop_cost_is_the_fit_of_the_measurements():
    assert cal.fit_constants(DATA) == LOOP_COST
    assert cal.ROW_LENGTHS == LOOP_ROWS


@pytest.mark.parametrize("family", sorted(LOOP_COST))
def test_every_point_was_measured_for_every_family(family):
    rows = DATA["designs"][family]
    for point in cal.points():
        assert rows[cal.key_of(*point)].get("luts"), (family, point)


@pytest.mark.parametrize("family", sorted(LOOP_COST))
def test_the_constant_is_between_the_smallest_and_largest_measured_loop_of_its_row_length(family):
    costs = cal.stage_costs(DATA["designs"][family])
    for i, d in enumerate(LOOP_ROWS):
        for kinds, table in ((("layernorm", "rmsnorm"), LOOP_COST[family][0]), (("softmax",), LOOP_COST[family][1])):
            found = [c for kind in kinds for k, c in costs[kind] if k.endswith(f"x{d}")]
            assert found and min(found) - 5 <= table[i] <= max(found) + 5, (family, kinds, d)


def test_the_loop_cost_interpolates_between_the_measured_row_lengths():
    from siliconize.ml.quantize import QNorm, QSoftmax

    norm = lambda d: QNorm(True, 1.0, 1.0, [0] * d, [0] * d, 0, 0, 1, 0, 0, 0)
    soft = lambda d: QSoftmax(1.0, [], d, [])
    low, mid, high = LOOP_COST["spartan6"][0]
    assert [loop_cost(norm(d), "spartan6") for d in (8, 16, 32, 64, 128)] == [low, low, mid, high, high]
    assert loop_cost(norm(24), "spartan6") == round((low + mid) / 2)
    assert loop_cost(soft(64), "spartan6") == LOOP_COST["spartan6"][1][2]
