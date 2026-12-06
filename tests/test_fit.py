# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""The device-fit estimate (siliconize.fit): calibrated against ISE 14.7 map of Mojo V3 board builds.

tests/data/ise_map_luts.json records, for 42 designs built with ``--board mojo_v3`` alone, the real LUT count of
the ISE map and the numbers the estimate uses (Yosys counts of the whole board design: LUTs, flip-flops, CARRY4).
The estimate must never be below the ISE number (it would accept a design that overmaps) and must not reject a
design that fits.  Regenerate with scripts/calibrate_fit.py.  The same holds for Artix-7 against Vivado's synthesis of the
Arty A7 builds (tests/data/vivado_map_luts.json, from the same script with ``--board arty_a7_35``), and for the MAX 10 proxy against
Quartus (tests/data/quartus_les.json).
"""

import json
import re

import pytest

from siliconize import boards, fit
from siliconize.cli import main
from siliconize.scheduling import DEVICES
from siliconize.tools import find_yosys

from .helpers import EXAMPLES, HERE, ROOT

DATA = json.loads((HERE / "data" / "ise_map_luts.json").read_text())["designs"]
LIMIT = DEVICES["xc6slx9"]["luts"]


def _estimate(d):
    return fit.estimate(fit.Measure(d["yosys_luts"], d["yosys_ffs"], d["yosys_carry"], d["rom_bits"]))


@pytest.mark.parametrize("name", sorted(DATA))
def test_estimate_is_never_below_ise_map(name):
    d = DATA[name]
    assert _estimate(d) >= d["ise_luts"], (name, _estimate(d), d)


@pytest.mark.parametrize("name", sorted(DATA))
def test_fits_agrees_with_ise_map(name):
    d = DATA[name]
    assert (_estimate(d) <= LIMIT) == (d["ise_luts"] <= LIMIT), (name, _estimate(d), d["ise_luts"])


def test_estimate_is_not_wildly_pessimistic():
    """Over-estimating is safe, but a model that doubles every design would refuse designs that fit."""
    ratios = [_estimate(d) / d["ise_luts"] for n, d in DATA.items() if n not in ("aes128", "numpy_dot_wrapping")]
    # (those two are ROM-heavy: ISE needs a third of the LUTs Yosys counts)
    assert max(ratios) < 1.5 and sum(ratios) / len(ratios) < 1.25, ratios


def test_rom_tables_are_credited_and_the_tiny_transformer_fits():
    """XST puts a `case` ROM into block RAM where Yosys counts it as LUTs: without the credit the tiny transformer
    (49 kbit of tables, ISE map 4,900 of 5,720) is refused at about 5,900."""
    d = DATA["tiny_transformer"]
    assert d["ise_luts"] < LIMIT and _estimate(d) <= LIMIT < _estimate(d) - fit.PER_ROM_BIT * d["rom_bits"]


def test_rom_bits_counts_constant_case_tables():
    v = "\n".join(["reg [7:0] t;", "always @(*) begin", "case (a)", *[f"    4'd{i}: t = 8'sh{i};" for i in range(16)],
                   "endcase", "end", "reg [3:0] u;", "always @(*) begin", "case (b)", "    1'd0: u = 4'd1;", "    1'd1: u = 4'd2;",
                   "endcase", "end"])
    assert fit.rom_bits(v) == 16 * 8                       # (a table of two arms is a multiplexer, not a ROM)


def test_fft64_loop_fits_and_is_the_biggest():
    """fft64_loop was refused (ISE map 6819 of 5720); the exit of its stage loop no longer keeps every list
    element alive (a counted loop that always breaks in its last iteration), and the ISE map takes 4987."""
    d = DATA["fft64_loop"]
    assert d["ise_luts"] < LIMIT and _estimate(d) <= LIMIT          # fits, and the estimate says so
    assert max(DATA, key=lambda n: DATA[n]["ise_luts"]) == "fft64_loop"
    assert d["ise_slices"] <= 1430 and d["ise_pairs"] <= LIMIT      # (the slices: 98% of them)


@pytest.mark.parametrize("term", ["PER_YOSYS_FF", "PER_CARRY4"])
def test_each_term_earns_its_place(term, monkeypatch):
    """Without the flip-flop (or the carry) term, the other coefficients leave some design's ISE count uncovered."""
    monkeypatch.setattr(fit, term, 0)
    assert [n for n, d in DATA.items() if _estimate(d) < d["ise_luts"]]


def test_the_flip_flop_and_carry_terms_earn_their_place():
    """Without either, the estimate is bound by other designs and overestimates the big ones (fft64_loop)."""
    big = DATA["fft64_loop"]
    luts = big["yosys_luts"]
    assert fit.CONSTANT + fit.PER_YOSYS_LUT * luts + fit.PER_YOSYS_FF * big["yosys_ffs"] > LIMIT * 0.8
    assert fit.PER_YOSYS_FF > 0 and fit.PER_CARRY4 > 0


def test_devices_know_their_luts():
    assert DEVICES["xc6slx9"]["luts"] == 5720
    assert all(d["luts"] > 0 for d in DEVICES.values())


needs_yosys = pytest.mark.skipif(find_yosys() is None, reason="yosys not found")


@needs_yosys
def test_board_build_reports_the_fit(tmp_path, capsys):
    assert main([str(EXAMPLES / "add.py"), "--board", "mojo_v3", "--quick", "-o", str(tmp_path)]) == 0
    m = re.search(r"fit: mojo_v3 \(xc6slx9-2-tqg144\): about ([\d,]+) of 5,720 LUTs", capsys.readouterr().out)
    assert m and DATA["add"]["ise_luts"] <= int(m.group(1).replace(",", "")) < 1000


@needs_yosys
def test_board_build_of_an_unrolled_design_that_does_not_fit_is_refused(tmp_path, capsys):
    """The compiler says so instead of starting an ISE run that ends OVERMAPPED (sort32: 32 inputs unrolled)."""
    argv = [str(ROOT / "benchmarks/bitonic/bitonic.py"), "--top", "sort32", "--board", "mojo_v3", "--quick", "-o", str(tmp_path)]
    assert main(argv) == 1
    cap = capsys.readouterr()
    assert "does not fit mojo_v3 (xc6slx9-2-tqg144)" in cap.err and "fit: mojo_v3 (xc6slx9-2-tqg144): about" in cap.out
    assert re.search(r"needs about [\d,]+ of 5,720 LUTs \(\d+%\), \d+ flip-flops, \d+ carry cells", cap.err), cap.err
    assert "The Verilog is written" in cap.err and (tmp_path / "sort32.v").stat().st_size > 0     # refused to build, not to generate


@needs_yosys
@pytest.mark.heavy
def test_board_build_of_fft64_loop_is_accepted(tmp_path, capsys):
    argv = [str(ROOT / "benchmarks/fft/fft.py"), "--top", "fft64_loop", "--board", "mojo_v3", "--quick", "-o", str(tmp_path)]
    assert main(argv) == 0
    m = re.search(r"fit: mojo_v3 \(xc6slx9-2-tqg144\): about ([\d,]+) of 5,720 LUTs", capsys.readouterr().out)
    assert m and DATA["fft64_loop"]["ise_luts"] <= int(m.group(1).replace(",", "")) <= LIMIT


def _fit(luts, parts=()):
    m = fit.Measure(luts, 1000, 10)
    return fit.Fit("xc6slx9", luts, 5720, luts, True, m, parts)


def test_a_design_that_fits_comfortably_has_no_message():
    f = _fit(3000)
    assert f.fits and not f.crowded and f.message() == ""


def test_a_design_above_ninety_percent_of_the_luts_gets_a_routing_warning_not_a_refusal():
    """ml_conv_grouped mapped at 97% and did not route; fft64_loop is estimated at 99% and routes: a warning band."""
    f = _fit(5594, (("loop 3 (net.py:184)", 679),))
    assert f.fits and f.crowded and fit.CROWDED == 0.9
    assert "may not route on xc6slx9: needs about 5,594 of 5,720 LUTs (98%)" in f.message()
    assert "loop 3 (net.py:184) 679" in f.message() and "1000 flip-flops" in f.message()
    assert not _fit(int(5720 * fit.CROWDED)).crowded and _fit(int(5720 * fit.CROWDED) + 2).crowded


def test_a_design_above_the_device_gets_the_numbers():
    f = _fit(6100)
    assert not f.fits and not f.crowded and "does not fit xc6slx9: needs about 6,100 of 5,720 LUTs (107%)" in f.message()


def test_parts_lists_the_hardware_loops_by_register_bits():
    v = """    reg [6:0] a_q;  // loop 2 loop-carried, UInt[7] in [0, 127]  // net.py:100,183
    reg signed [7:0] x_in;  // loop 2 latched value, SInt[8] in [-128, 127]  // net.py:100,183
    reg [1:0] r_q;  // loop 5 loop-carried, UInt[2] in [0, 3]  // net.py:100,185
    reg [3:0] w;
"""
    assert fit.parts(v) == (("loop 2 (net.py:183)", 15), ("loop 5 (net.py:185)", 2))


def test_synth_xilinx_without_abc9_is_the_same_flow_with_the_classic_abc():
    from siliconize.tools import without_abc9

    script = "read_verilog d.v; synth_xilinx -family xc6s -top t -flatten; stat"
    fallback = without_abc9(script)
    assert "-run :map_luts; opt_expr" in fallback and "abc -luts 2:2,3,6:5" in fallback and "-run finalize:" in fallback
    assert fallback.count("synth_xilinx -family xc6s -top t -flatten") == 2


@needs_yosys
def test_the_classic_abc_fallback_runs_and_gives_a_measure(tmp_path):
    """YoWASP Yosys' abc9 dies with "call stack exhausted" on a large conv model (ml_conv_grouped: no estimate); the
    repeated run must be a valid script: here on a small design, where both flows work, both succeed."""
    from siliconize.tools import run_yosys, without_abc9

    (tmp_path / "d.v").write_text((EXAMPLES / "add.v").read_text() if (EXAMPLES / "add.v").exists() else
                                  "module t(input [15:0] a, b, output [16:0] y); assign y = a + b; endmodule\n")
    top = "t" if not (EXAMPLES / "add.v").exists() else "add"
    script = f"read_verilog d.v; synth_xilinx -family xc6s -top {top} -flatten; stat"
    for text in (script, without_abc9(script)):
        code, out = run_yosys(text, tmp_path, None)
        assert code == 0, out[-500:]


def test_min_ram_moves_more_stages_to_loops_than_the_formula_does():
    """The layout loop's next candidate (fitloop.py): the formula keeps everything unrolled that the device holds;
    min_ram asks for more loops."""
    np = pytest.importorskip("numpy")
    import siliconize.ml as ml
    from siliconize.ml.layout import choose_layout

    rng = np.random.RandomState(1)
    graph = ml.ModelGraph([ml.Dense(rng.randn(6, 4)), ml.ReLU(), ml.Dense(rng.randn(3, 6))], 4)
    q = ml.from_graph(graph, rng.randn(50, 4))
    base = choose_layout(q, "xc6slx9")
    more = choose_layout(q, "xc6slx9", min_ram=len(base.ram_layers) + 1)
    assert len(more.ram_layers) == len(base.ram_layers) + 1 and more.luts < base.luts


ECP5_DATA = json.loads((HERE / "data" / "nextpnr_comb.json").read_text())


def _ecp5_estimate(d):
    return fit.estimate(fit.Measure(d["yosys_lut4"], 0, d["yosys_ccu2c"]), fit.ECP5)


@pytest.mark.parametrize("d", ECP5_DATA, ids=[d["design"] for d in ECP5_DATA])
def test_ecp5_estimate_is_never_below_nextpnr(d):
    """The ECP5 estimate predicts nextpnr's TRELLIS_COMB of the 63 ULX3S-25F builds from Yosys' LUT4 and CCU2C counts."""
    assert _ecp5_estimate(d) >= d["nextpnr_comb"], (d, _ecp5_estimate(d))


def test_ecp5_estimate_is_not_wildly_pessimistic():
    ratios = sorted(_ecp5_estimate(d) / d["nextpnr_comb"] for d in ECP5_DATA)
    assert ratios[len(ratios) // 2] < 1.15 and fit.CALIBRATED == ("spartan6", "ecp5", "xilinx7")


# -- MAX 10: no Yosys estimate; Quartus' synthesis judges, else Yosys calibrated against it (M16.13) ------------------------

QUARTUS = json.loads((HERE / "data" / "quartus_les.json").read_text())["designs"]
MAX10_LIMIT = DEVICES["10m08"]["luts"]


def _proxy(d):
    return fit.estimate(fit.Measure(d["yosys_luts"], d["yosys_ffs"], d["yosys_carry"], d["rom_bits"]), fit.PROXY["max10"][1])


@pytest.mark.parametrize("name", sorted(QUARTUS))
def test_max10_proxy_is_never_below_the_synthesis(name):
    """What the proxy is fitted to (never below Quartus' synthesis count), so it accepts no design the device cannot hold."""
    d = QUARTUS[name]
    assert _proxy(d) >= d["map_les"], (name, _proxy(d), d)
    assert _proxy(d) > MAX10_LIMIT or d["map_les"] <= MAX10_LIMIT, (name, _proxy(d), d)


def test_max10_proxy_is_fitted_to_every_hw_regress_design():
    import sys

    sys.path.insert(0, str(ROOT / "scripts"))
    import hw_regress

    assert set(QUARTUS) >= set(hw_regress.DESIGNS) - {"uart_echo", "i2c_probe", "concurrent_echo", "concurrent_probe"}


def test_max10_proxy_is_not_wildly_pessimistic():
    big = [_proxy(d) / d["map_les"] for d in QUARTUS.values() if d["map_les"] > 3000]
    assert max(big) < 1.8 and sum(big) / len(big) < 1.3, big      # (the small designs, which are far from the limit, up to 2.8)


def test_the_fitter_places_fewer_elements_than_the_synthesis_estimates():
    """The judge runs the Fitter on a design the synthesis puts over the device by less than SYNTHESIS_OVERESTIMATE."""
    both = {n: d for n, d in QUARTUS.items() if d.get("fit_les") and d["fit_les"] <= MAX10_LIMIT}   # (placed: a design over the device is reported as synthesized)
    assert len(both) >= 12
    assert all(d["fit_les"] <= d["map_les"] and 1 - d["fit_les"] / d["map_les"] <= fit.SYNTHESIS_OVERESTIMATE for d in both.values())
    assert max(1 - d["fit_les"] / d["map_les"] for d in both.values()) > fit.SYNTHESIS_OVERESTIMATE - 0.02   # (not a loose bound)


def test_ml_groupnorm_fits_the_max1000_by_the_fitter_where_the_synthesis_says_it_does_not():
    d = QUARTUS["ml_groupnorm"]
    assert d["map_les"] > MAX10_LIMIT >= d["fit_les"] and d["map_les"] <= MAX10_LIMIT / (1 - fit.SYNTHESIS_OVERESTIMATE)


def test_quartus_summary_is_parsed():
    from siliconize.vendors import quartus

    text = "Total logic elements : 2,710\n    Total combinational functions : 2,644\nTotal pins : 11 / 130 ( 8 % )\nQuartus Prime Version : 25.1std.0 Build 1129\n"
    assert quartus.parse_summary(text) == {"Total logic elements": 2710, "Total combinational functions": 2644, "Total pins": 11}


@needs_yosys
def test_max10_without_quartus_is_judged_by_the_calibrated_count(tmp_path, capsys, monkeypatch):
    from siliconize.vendors import quartus

    monkeypatch.setattr(quartus, "timing_available", lambda: quartus.NOT_FOUND)
    assert main([str(EXAMPLES / "add.py"), "--board", "max1000", "--quick", "-o", str(tmp_path)]) == 0
    m = re.search(r"fit: max1000 \(10M08SAU169C8G\): about ([\d,]+) of 8,064 logic elements \(\d+%; Yosys count calibrated against Quartus", capsys.readouterr().out)
    assert m and QUARTUS["add"]["map_les"] <= int(m.group(1).replace(",", "")) < 2000       # (never below the synthesis count: conservative)


@pytest.mark.parametrize("synthesis, placed, calls, fits", [(5000, None, [False], True),          # fits by the synthesis: done
                                                              (8300, 7600, [False, True], True),    # over by 3%: the Fitter places it
                                                              (8300, None, [False, True], False),   # the Fitter fails: the synthesis count stands
                                                              (11000, None, [False], False)])       # over by 36%: no Fitter run
def test_max10_synthesis_over_the_device_is_placed_by_the_fitter(synthesis, placed, calls, fits, tmp_path, monkeypatch):
    from siliconize.vendors import quartus

    seen = []

    def fake(build_dir, files, top, board, fit=False, workdir="synth_quartus"):
        seen.append(fit)
        return {"Total logic elements": placed} if fit and placed else {} if fit else {"Total logic elements": synthesis}

    monkeypatch.setattr(quartus, "timing_available", lambda: None)
    monkeypatch.setattr(quartus, "synthesize", fake)
    (tmp_path / "d.v").write_text("module d; endmodule\n")
    f = fit.vendor_check(tmp_path, "d.v", "w.v", "top", "10m08", "max10", boards.get("max1000"))
    assert seen == calls and f.fits == fits and f.luts == (placed or synthesis) and f.enforced
    assert ("Fitter" in f.source) == (placed is not None)


# -- Artix-7: calibrated against Vivado's synthesis of every hw_regress design built for the Arty A7 (M16.24) -------------------

VIVADO = json.loads((HERE / "data" / "vivado_map_luts.json").read_text())["designs"]
ARTIX_LIMIT = DEVICES["xc7a35t"]["luts"]
NO_BOARD_DESIGN = {"i2c_probe", "concurrent_probe"}        # (cycle-level designs on the board's pins: no board wrapper, no fit)


def _artix(d, coefficients=None):
    m = fit.Measure(d["yosys_luts"], d["yosys_ffs"], d["yosys_carry"], d["rom_bits"], d["yosys_dsps"])
    return fit.estimate(m, coefficients or fit.XILINX7)


@pytest.mark.parametrize("name", sorted(VIVADO))
def test_artix7_estimate_is_never_below_vivado(name):
    """What the estimate is fitted to (never below Vivado's slice LUTs), so it accepts no design the device cannot hold."""
    d = VIVADO[name]
    assert _artix(d) >= d["vivado_luts"], (name, _artix(d), d)
    assert _artix(d) > ARTIX_LIMIT or d["vivado_luts"] <= ARTIX_LIMIT


def test_artix7_estimate_is_fitted_to_every_hw_regress_design():
    import sys

    sys.path.insert(0, str(ROOT / "scripts"))
    import hw_regress

    assert set(VIVADO) == set(hw_regress.DESIGNS) - NO_BOARD_DESIGN
    assert all(d["vivado_luts"] > 0 and d["vivado_ffs"] > 0 for d in VIVADO.values())


def test_artix7_coefficients_are_recomputed_from_the_data():
    """The constants of fit.XILINX7 are the linear programme of scripts/calibrate_fit.py over the file (rounded up to three decimals)."""
    import math
    import sys

    pytest.importorskip("scipy")
    sys.path.insert(0, str(ROOT / "scripts"))
    import calibrate_fit

    calibrate_fit.configure("arty_a7_35")
    c, _ = calibrate_fit.solve(VIVADO, calibrate_fit.FEATURES)
    # (the order of fit.estimate: constant, LUTs, flip-flops, carry cells, ROM bits (a credit: the feature is negated), DSP blocks)
    fitted = (c["const"], c["yosys_luts"], c["yosys_ffs"], c["yosys_carry"], -c["rom_credit"], c["yosys_dsps"])
    assert fit.XILINX7 == pytest.approx(tuple(math.ceil(x * 1000 - 1e-6) / 1000 for x in fitted), abs=0.0011)
    assert fit.COEFFICIENTS["xilinx7"] is fit.XILINX7 and "xilinx7" in fit.CALIBRATED


def test_artix7_estimate_is_not_wildly_pessimistic():
    big = [_artix(d) / d["vivado_luts"] for d in VIVADO.values() if d["vivado_luts"] > 5000]
    assert len(big) >= 5 and max(big) < 1.5 and sum(big) / len(big) < 1.15, big      # (the small designs, far from the limit: up to 19x)


@pytest.mark.parametrize("term", [3, 5])         # carry cells, DSP blocks
def test_artix7_carry_and_dsp_terms_earn_their_place(term):
    """Without the term (the others as fitted) some design's Vivado count is not covered."""
    without = list(fit.XILINX7)
    without[term] = 0.0
    assert fit.XILINX7[term] > 0
    assert any(_artix(d, tuple(without)) < d["vivado_luts"] for d in VIVADO.values())


def test_vivado_builds_the_multipliers_of_matmul4_fit_from_luts():
    """The reason for the DSP term: Yosys maps its 64 multipliers to DSP blocks and Vivado builds them from LUTs."""
    d = VIVADO["matmul4_fit"]
    assert d["yosys_dsps"] == 64 and d["vivado_dsps"] == 0 and d["vivado_luts"] > 5 * d["yosys_luts"]


@needs_yosys
def test_artix7_board_build_reports_the_enforced_fit(tmp_path, capsys):
    assert main([str(EXAMPLES / "add.py"), "--board", "arty_a7_35", "--quick", "-o", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    m = re.search(r"fit: arty_a7_35 \(xc7a35ticsg324-1L\): about ([\d,]+) of 20,800 LUTs", out)
    assert m and VIVADO["add"]["vivado_luts"] <= int(m.group(1).replace(",", "")) < 3000 and "not calibrated" not in out
