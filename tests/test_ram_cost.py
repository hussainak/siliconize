# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""The RAM terms of `layout.FAMILY_COST` (the LUTs of a Dense layer whose weights are in block RAM: a base and a cost per
register element, M16.27) are the fit of the data in tests/data/ram_cost.json, which scripts/calibrate_ram_cost.py measures
with the tool of each family (the counterpart of tests/test_op_cost.py for the loop forms of the Dense layers)."""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import calibrate_ram_cost as cal  # noqa: E402

from siliconize.ml.layout import FAMILY_COST  # noqa: E402

DATA = json.loads((ROOT / "tests" / "data" / "ram_cost.json").read_text())


def test_ram_cost_is_the_fit_of_the_measurements():
    pytest.importorskip("scipy")
    assert cal.fit_constants(DATA) == {f: tuple(c[1:]) for f, c in FAMILY_COST.items()}


@pytest.mark.parametrize("family", sorted(FAMILY_COST))
def test_every_point_was_measured_and_the_estimate_is_never_below_it(family):
    rows = DATA["designs"][family]
    base, per_unit = FAMILY_COST[family][1:]
    ratios = []
    for sizes in cal.SIZES:
        luts = rows[cal.key_of(sizes)]["luts"]
        layers, registered = cal.features(sizes)
        ratios.append((layers * base + per_unit * registered) / luts)
        assert ratios[-1] >= 1, (family, sizes)
    assert sum(ratios) / len(ratios) <= 3, (family, ratios)         # an upper bound, not a vacuous one
