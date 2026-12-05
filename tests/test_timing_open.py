# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""The delay models of the open flows (iCE40UP5K and ECP5-25F -6, Yosys + nextpnr), calibrated like the Spartan-6 one
(docs/TIMING.md, "Calibration against nextpnr"): the model against recorded nextpnr results, the parameters' rules,
and a few designs built end to end for the iCEBreaker and the ULX3S that meet the board clock in nextpnr."""

import dataclasses
import json
import shutil
import sys
from pathlib import Path

import pytest

from siliconize import boards, timing
from siliconize.cli import main as cli_main
from siliconize.frontend import compile_file
from siliconize.pipeline import pipeline
from siliconize.vendors import flows
from .helpers import EXAMPLES, HERE, ROOT

DATA = HERE / "data"
# Probes whose nextpnr number is a block RAM's clock-to-out (Yosys infers a RAM for a 256-entry ROM): not a LUT path.
BLOCK_RAM_ROMS = {"rom8"}


def _have(*names):
    bindir = Path(sys.executable).parent
    return all(shutil.which(n) or (bindir / n).exists() for n in names)


def _probe_graph(tmp_path, name, spec):
    if spec["source"].startswith("file:"):
        return compile_file(ROOT / spec["source"][5:], spec["top"])[0]
    p = tmp_path / f"{name}.py"
    p.write_text("from siliconize import SInt, UInt\n" + spec["source"])
    return compile_file(p, spec["top"])[0]


@pytest.mark.parametrize("flow", ["ice40", "ecp5"])
def test_model_against_nextpnr_calibration(flow, tmp_path):
    """The model against the post-route Fmax of Yosys + nextpnr on the register harness (scripts/timing_probes.py
    --flow, data in tests/data/nextpnr_probes.json). Like the Spartan-6 one it stays on the safe side: no probe
    more than 10% optimistic (a block-RAM ROM aside), and the median is not much above the measurement."""
    probes = json.loads((DATA / "nextpnr_probes.json").read_text())
    ratios = {}
    for name, spec in probes.items():
        if f"{flow}_ns" in spec and name not in BLOCK_RAM_ROMS:
            g = _probe_graph(tmp_path, name, spec)
            ratios[name] = pipeline(g, 1.0, flow, margin=0.0, input_delay=0.0).est_period / spec[f"{flow}_ns"]
    assert len(ratios) > 50
    low = {k: round(v, 2) for k, v in ratios.items() if v < 0.9}
    assert not low, f"model under-estimates nextpnr on {flow}: {low}"
    median = sorted(ratios.values())[len(ratios) // 2]
    assert 1.0 <= median <= 1.35, median


def test_open_families_are_calibrated_spartan_unchanged():
    assert timing.FAMILIES["ice40"].calibrated and timing.FAMILIES["ecp5"].calibrated
    s6 = timing.FAMILIES["spartan6"]       # the new fields keep their neutral values: Spartan-6 results do not move
    assert (s6.lut_inputs, s6.const_mul_dsp, s6.cmp_extra) == (6, False, 0.0)


def test_open_family_parameters_follow_the_measurements():
    """The probes' slopes (docs/TIMING.md): carry per bit, the register overhead (clock-to-out + setup), LUT size."""
    ice, ecp = timing.FAMILIES["ice40"], timing.FAMILIES["ecp5"]
    assert ice.lut_inputs == ecp.lut_inputs == 4
    assert 0.3 <= ice.carry_per_bit <= 0.4 and 0.03 <= ecp.carry_per_bit <= 0.05      # 0.35 and 0.036 ns a bit
    assert 2.4 <= ice.reg_overhead <= 2.8 and 0.9 <= ecp.reg_overhead <= 1.1          # 1.39 + 1.23 and ~1.0 ns
    assert ice.lut > 3 * ecp.lut and ice.dsp_mul > ecp.dsp_mul                         # the iCE40 fabric is far slower
    assert 2.0 < ice.div_step(8) / ecp.div_step(8) < 3.0                              # 9.1 and 3.2 ns a step


def test_lut_size_sets_the_reduction_depth():
    """A 36-input reduction is 3 levels of 4-input LUTs and 2 of 6-input ones."""
    assert timing._levels(36, 4) == 3 and timing._levels(36, 6) == 2 == timing._levels(36)
    assert timing.wire_delay(("or", 36), "ice40") == pytest.approx(3 * timing.FAMILIES["ice40"].lut)
    assert timing.wire_delay(("or", 36), "spartan6") == pytest.approx(2 * timing.FAMILIES["spartan6"].lut)


def test_constant_products_follow_the_flow():
    """On Yosys flows a constant product that is not a shift-add tree is a DSP (cmul16x12345: 6.9 ns on the ECP5
    against 28.8 ns for the LUT tree a Spartan-6 might use); the remainder's `q * d` is a DSP too."""
    ecp = timing.family("ecp5")
    assert timing.const_mul_delay(16, 12345, "ecp5") == pytest.approx(timing.mul_delay(17, 15, ecp))
    both = dataclasses.replace(ecp, const_mul_dsp=False)               # "the tool picks either": the slower is assumed
    assert timing.const_mul_delay(16, 12345, both) > timing.const_mul_delay(16, 12345, ecp)
    assert timing.const_star_delay(9, 6, "ecp5") == pytest.approx(timing.mul_delay(10, 4, ecp))
    assert timing.const_star_delay(9, 6, "spartan6") == timing.const_mul_delay(9, 6, "spartan6")
    assert timing.const_star_delay(9, 8, "ecp5") == 0.0                # a shift is wiring


def test_compare_pays_its_extra_level_where_measured(tmp_path):
    """ECP5: lt8 3.8 ns against add4 2.7 ns (the signed compare's result LUT); Spartan-6 has no such term."""
    (tmp_path / "c.py").write_text("from siliconize import SInt, UInt\n\n\n"
                                   "def f(a: SInt[8], b: SInt[8]) -> UInt[1]:\n    return a < b\n")
    lt = next(n for n in compile_file(tmp_path / "c.py", "f")[0].live_nodes() if n.op == "lt")
    ecp, s6 = timing.family("ecp5"), timing.family("spartan6")
    assert timing.op_delay(lt, "ecp5") == pytest.approx(ecp.carry(8) + ecp.cmp_extra)
    assert timing.op_delay(lt, "spartan6") == pytest.approx(s6.carry(8))


# --- designs built for the boards meet the board clock in nextpnr ---------------------------------------------------

OPEN = [
    pytest.param("icebreaker", marks=pytest.mark.skipif(
        not _have("yowasp-yosys", "yowasp-nextpnr-ice40", "yowasp-icepack"), reason="yowasp ice40 tools missing")),
    pytest.param("ulx3s_25f", marks=pytest.mark.skipif(
        not _have("yowasp-yosys", "yowasp-nextpnr-ecp5", "yowasp-ecppack"), reason="yowasp ecp5 tools missing")),
]
DESIGNS = [("examples/add.py", None), ("examples/neuron.py", None), ("tests/programs.py", "div_var")]


@pytest.mark.slow
@pytest.mark.parametrize("board", OPEN)
@pytest.mark.parametrize("source, top", DESIGNS, ids=["add", "neuron", "div_var"])
def test_designs_meet_the_board_clock_in_nextpnr(board, source, top, tmp_path):
    """`--board B` alone (the board's clock, the model's pipelining) builds to a bitstream whose nextpnr Fmax is at
    least the board clock, on the iCEBreaker (iCE40UP5K, 12 MHz) and the ULX3S (ECP5, 25 MHz)."""
    spec = boards.get(board)
    args = [str(ROOT / source), "--board", board, "--lint", "-o", str(tmp_path)] + (["--top", top] if top else [])
    assert cli_main(args) == 0
    r = flows.run_flow(tmp_path, spec, flows.tested_flow(spec))
    assert r.ok, r.log[-1500:]
    assert r.fmax_mhz is not None and r.fmax_mhz >= spec.clock_hz / 1e6, (r.fmax_mhz, spec.clock_hz)


def test_ecp5_model_terms_of_m16_14_are_neutral_elsewhere():
    """lut_to_carry (a compare or add after a mux) and crowd_slope (a device that fills up) are fitted on the ECP5 only:
    the other families keep their results."""
    from siliconize.scheduling import phase_budget

    for name in ("spartan6", "ice40", "xilinx7"):
        assert timing.FAMILIES[name].lut_to_carry == 0.0 and timing.FAMILIES[name].crowd_slope == 0.0
    ecp = timing.FAMILIES["ecp5"]
    assert ecp.lut_to_carry > 0 and ecp.crowd_slope > 0
    assert phase_budget(25, ecp, 1.0) == pytest.approx(40 * 0.9 - ecp.reg_overhead)
    assert phase_budget(25, ecp, 1.5) == pytest.approx(40 * 0.9 / 1.5 - ecp.reg_overhead)


def test_compare_after_a_mux_pays_the_net_into_the_carry_chain(tmp_path):
    """argmax4 (compare, select, compare ...) measured 18.9 ns on the ECP5; without the mux-to-carry net the model said 15.9."""
    probes = json.loads((DATA / "nextpnr_probes.json").read_text())
    g = _probe_graph(tmp_path, "argmax4", probes["argmax4"])
    ecp = pipeline(g, 1.0, "ecp5", margin=0.0, input_delay=0.0).est_period
    plain = pipeline(g, 1.0, dataclasses.replace(timing.FAMILIES["ecp5"], lut_to_carry=0.0), margin=0.0, input_delay=0.0).est_period
    assert ecp - plain >= 1.99 and 0.9 <= ecp / probes["argmax4"]["ecp5_ns"] <= 1.35


def test_crowding_constants_are_the_fit_of_the_measured_designs():
    """CROWD_FREE and the ECP5 crowd_slope are the fit of tests/data/crowding_points.json (every multi-cycle design built
    for the ULX3S-25F: Yosys' LUT4 share of the device against nextpnr's period over the model's slowest phase), and the
    line is on the safe side of every design that is not the wrapper's floor."""
    points = json.loads((DATA / "crowding_points.json").read_text())
    free, slope = timing.fit_crowd(points, timing.FAMILIES["ecp5"].reg_overhead)
    assert (free, slope) == (timing.CROWD_FREE, timing.FAMILIES["ecp5"].crowd_slope)
    for p in points:
        if p["nextpnr_ns"] >= timing.WRAPPER_NS:
            ratio = p["nextpnr_ns"] / (p["model_phase_ns"] + timing.FAMILIES["ecp5"].reg_overhead)
            use = p["yosys_lut4"] / p["device_lut4"]
            assert ratio <= 1.0 + slope * max(0.0, use - free) + 1e-9, p["design"]
