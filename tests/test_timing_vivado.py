# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""The Artix-7 delay model (`xilinx7`), calibrated against Vivado post-route timing like the open families against
nextpnr (docs/TIMING.md, "Calibration against Vivado"): the model against the recorded Vivado results of the 59 probe
designs (`scripts/timing_probes.py --flow vivado`, data in tests/data/vivado_probes.json) and the parameters' rules."""

import json

import pytest

from siliconize import timing
from siliconize.pipeline import pipeline

from .helpers import HERE
from .test_timing_open import _probe_graph

# Probes whose Vivado number is not a fabric path: Vivado moves the harness registers into the DSP48E1 (input, multiplier
# and output registers), so the report times only the DSP's inside paths (2.1-4.6 ns). The model stays pessimistic there.
DSP_ABSORBED = {"mul12", "mul16", "mul18", "mul32", "mul40", "mac16", "cmul16_12345", "cdiv16_10", "pipe_mul_wide",
                "cmul24_1234567"}


@pytest.fixture(scope="module")
def probe_ratios(tmp_path_factory):
    """model / Vivado for each of the 59 probes: the model's estimate of the register harness's path (no margin, no input
    delay) over the post-route period of Vivado."""
    tmp = tmp_path_factory.mktemp("probes")
    probes = json.loads((HERE / "data" / "vivado_probes.json").read_text())
    return {name: pipeline(_probe_graph(tmp, name, spec), 1.0, "xilinx7", margin=0.0, input_delay=0.0).est_period
            / spec["xilinx7_ns"] for name, spec in probes.items()}


def test_model_against_vivado_calibration(probe_ratios):
    """The model against the post-route period of Vivado on the register harness. Like the other calibrated models it
    stays on the safe side: no probe more than 10% optimistic, and the median is not much above the measurement."""
    ratios = probe_ratios
    assert len(ratios) == 59
    low = {k: round(v, 2) for k, v in ratios.items() if v < 0.9}
    assert not low, f"model under-estimates Vivado: {low}"
    fabric = sorted(v for k, v in ratios.items() if k not in DSP_ABSORBED)
    assert 1.0 <= fabric[len(fabric) // 2] <= 1.35, fabric[len(fabric) // 2]
    # not wildly pessimistic where the fabric decides (div8_4, 2.5, is the worst: Vivado builds the 4-bit divisor's 8 steps
    # in 7.7 ns, 1 ns a step against 2-2.6 ns a step on every other divider)
    assert max(fabric) < 2.6, max(fabric)


def test_margin_is_derived_from_the_measured_designs(probe_ratios):
    """The safety margin of `xilinx7` is not chosen: it is computed from the ratio of Vivado's post-route critical path
    to the model's estimate of it, for every measured design (the probes, where the model is above Vivado, and the
    Arty builds of tests/data/vivado_margin.json, scripts/calibrate_margin.py) by `timing.safe_margin`, 1 - 1 / the
    largest ratio rounded up (docs/TIMING.md, "Calibration against Vivado")."""
    designs = json.loads((HERE / "data" / "vivado_margin.json").read_text())["designs"]
    assert len(designs) >= 4
    ratios = [1.0 / r for r in probe_ratios.values()] + [d["vivado_ns"] / d["model_ns"] for d in designs.values()]
    assert timing.FAMILIES["xilinx7"].margin == timing.safe_margin(ratios)
    assert designs["ml_groupnorm"]["vivado_ns"] / designs["ml_groupnorm"]["model_ns"] > 1.4     # the largest: sets the margin
    assert timing.safe_margin([1.25]) == 0.2 and timing.safe_margin([1.0]) == 0.0
    assert timing.safe_margin([1.0 / 0.9]) == 0.1                                       # exact ratios are not rounded up


def test_xilinx7_is_calibrated_and_the_other_families_unchanged():
    assert timing.FAMILIES["xilinx7"].calibrated
    s6 = timing.FAMILIES["spartan6"]
    assert (s6.lut, s6.carry_per_bit, s6.reg_overhead, s6.lut_inputs) == (1.15, 0.025, 1.15, 6)


def test_xilinx7_parameters_follow_the_measurements():
    """The probes' slopes (the fit keeps the model 8-30% above the measurements): carry about 0.035 ns a bit (add4 1.86,
    add64 3.96 ns), registers plus the first net about 1.5 ns (xor32 2.39 ns with one LUT), no fanout term (Vivado
    replicates high-fanout nets)."""
    f = timing.FAMILIES["xilinx7"]
    assert 0.03 <= f.carry_per_bit <= 0.045
    assert 1.4 <= f.reg_overhead <= 1.9 and f.lut_inputs == 6 and f.fanout_ns == 0.0
    assert 1.0 <= (f.reg_overhead + f.lut) / 2.39 <= 1.3                      # xor32: 2.39 ns measured
    assert 1.0 <= (f.carry(64) + f.reg_overhead) / 3.96 <= 1.3                # add64: 3.96 ns measured
