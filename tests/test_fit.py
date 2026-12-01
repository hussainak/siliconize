# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""The device-fit estimate (siliconize.fit): calibrated against ISE 14.7 map of Mojo V3 board builds.

tests/data/ise_map_luts.json records, for 42 designs built with ``--board mojo_v3`` alone, the real LUT count of
the ISE map and the numbers the estimate uses (Yosys counts of the whole board design: LUTs, flip-flops, CARRY4).
The estimate must never be below the ISE number (it would accept a design that overmaps) and must not reject a
design that fits.  Regenerate with scripts/calibrate_fit.py.
"""

import json
import re

import pytest

from siliconize import fit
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
    m = re.search(r"fit: xc6slx9: about (\d+) of 5720 LUTs", capsys.readouterr().out)
    assert m and DATA["add"]["ise_luts"] <= int(m.group(1)) < 1000


@needs_yosys
def test_board_build_of_an_unrolled_design_that_does_not_fit_is_refused(tmp_path, capsys):
    """The compiler says so instead of starting an ISE run that ends OVERMAPPED (sort32: 32 inputs unrolled)."""
    argv = [str(ROOT / "benchmarks/bitonic/bitonic.py"), "--top", "sort32", "--board", "mojo_v3", "--quick", "-o", str(tmp_path)]
    assert main(argv) == 1
    cap = capsys.readouterr()
    assert "does not fit xc6slx9" in cap.err and "fit: xc6slx9: about" in cap.out


@needs_yosys
@pytest.mark.heavy
def test_board_build_of_fft64_loop_is_accepted(tmp_path, capsys):
    argv = [str(ROOT / "benchmarks/fft/fft.py"), "--top", "fft64_loop", "--board", "mojo_v3", "--quick", "-o", str(tmp_path)]
    assert main(argv) == 0
    m = re.search(r"fit: xc6slx9: about (\d+) of 5720 LUTs", capsys.readouterr().out)
    assert m and DATA["fft64_loop"]["ise_luts"] <= int(m.group(1)) <= LIMIT
