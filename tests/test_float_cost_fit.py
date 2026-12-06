# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""The float layout cost model (`floatmodel.FLOAT_COST`) is the fit of tests/data/float_cost.json, not hand-picked numbers.

The file holds, for every float model the repository builds in every float format, the terms the layout rule prices
(`layout.float_terms`) and the LUTs Yosys `synth_xilinx` (Spartan-6) counts for the generated design with every stage a loop
(scripts/fit_float_cost.py --measure). The tests recompute the fit (scripts/fit_float_cost.py, no Yosys) and require the
constants to be equal, the estimate never below Yosys, and the terms of the file to be what the code derives from the models
today (a change of the terms or of the models needs a new measurement)."""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from siliconize.ml import floatmodel, layout  # noqa: E402
from siliconize.scheduling import DEVICES  # noqa: E402

ALL = json.loads((ROOT / "tests" / "data" / "float_cost.json").read_text())
ROWS = [r for r in ALL if "error" not in r]


def _price(row):
    return sum(n * floatmodel.FLOAT_COST[row["format"]][k] for k, n in row["terms"].items())


def test_the_constants_are_the_fit_of_the_measured_designs():
    pytest.importorskip("scipy")
    import fit_float_cost

    fitted = fit_float_cost.fit(ROWS, floatmodel.FLOAT_COST)
    assert set(fitted) == set(floatmodel.FORMATS)
    for fmt, terms in fitted.items():
        assert {k: floatmodel.FLOAT_COST[fmt][k] for k in terms if k != "rom"} == {k: v for k, v in terms.items() if k != "rom"}, fmt


def test_the_data_covers_every_model_in_every_format():
    models = {r["model"] for r in ALL}
    assert len(models) >= 18
    for fmt in floatmodel.FORMATS:
        assert {r["model"] for r in ALL if r["format"] == fmt} == models, fmt


def test_the_estimate_plus_the_rom_luts_yosys_counts_is_never_below_yosys():
    """Yosys leaves the weights in LUTs (no block RAM for Spartan-6), the vendor flow does not: the fitted ROM column is the
    difference. The model is the first term; both together are the safe side of every measured design."""
    pytest.importorskip("scipy")
    import fit_float_cost

    rom = fit_float_cost.fit(ROWS, floatmodel.FLOAT_COST)
    for r in ROWS:
        assert _price(r) + r["rom_kbit"] * rom[r["format"]]["rom"] >= r["yosys_luts"], (r["model"], r["format"])


def test_failed_compilations_are_recorded_as_findings():
    """block_wide and block_example (a 32-element bias list) do not compile in any format: an error row, no fit data."""
    failed = {r["model"] for r in ALL if "error" in r}
    assert failed <= {"block_wide", "block_example"}, failed


def test_the_terms_of_the_file_are_what_the_layout_rule_derives_from_the_models():
    pytest.importorskip("sklearn")
    pytest.importorskip("torch")
    import fit_float_cost

    for fmt in floatmodel.FORMATS:
        for name, fm in fit_float_cost.corpus(fmt).items():
            row = next(r for r in ALL if (r["model"], r["format"]) == (name, fmt))
            assert fit_float_cost.terms_of(fm) == row["terms"], (name, fmt)
            assert fit_float_cost.rom_kbit(fm) == row["rom_kbit"], (name, fmt)


def test_float_costs_are_the_priced_terms():
    """`float_costs` and `float_terms` agree: logic and loop LUTs are the terms times the constants."""
    import numpy as np

    import siliconize.ml as ml

    rng = np.random.RandomState(0)
    layers = [ml.Dense(rng.randn(4, 3), rng.randn(4)), ml.LayerNorm(rng.rand(4) + 0.5, rng.randn(4) * 0.1), ml.ReLU(),
              ml.Dense(rng.randn(2, 4)), ml.Softmax()]
    fm = ml.from_graph(ml.ModelGraph(layers, 3), rng.randn(20, 3), weight_format="float16")
    dev = DEVICES[layout.board_device("mojo_v3")]
    stages, logic, in_ram, _ = layout.float_costs(fm, dev)
    cost = floatmodel.FLOAT_COST["float16"]
    for (stage, unrolled, loop), s in zip(layout.float_terms(fm), stages):
        assert stage is s
        assert logic[id(s)] == round(sum(n * cost[k] for k, n in unrolled.items()))
        assert in_ram[id(s)] == round(sum(n * cost[k] for k, n in loop.items()))
