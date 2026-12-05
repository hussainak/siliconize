# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""Intel Quartus Prime: the generated MAX1000 flow, run with the real tool.

The first half needs no Quartus (report parsers on saved report text, the generated files). The second half is the
vendor tier (`-m hardware`, deselected by default): for add, gcd (a loop), a pipelined multiplier and a small ML
model it simulates Quartus' functional netlist against the Python vectors, places and routes the design in the
register harness and checks TimeQuest's verdict, and builds the whole MAX1000 board design to a .sof. It is
skipped, with the reason, where Quartus is not found (set QUARTUS_ROOTDIR to the `quartus` folder of an install
or put `quartus_sh` on PATH). Run: `pytest -n 2 -m hardware tests/test_quartus.py`."""

import re
from pathlib import Path

import pytest

from benchmarks import harness
from siliconize import boards
from siliconize.cli import main
from siliconize.vendors import flows, quartus

from .helpers import EXAMPLES

DATA = Path(__file__).parent / "data"

# -- no Quartus needed -------------------------------------------------------------------


def test_fit_report_resources():
    util = quartus.parse_fit_report((DATA / "quartus_fit_rpt_excerpt.txt").read_text())
    assert util == {"Logic elements": (652, 8064), "Combinational functions": (573, 8064),
                    "Registers": (344, 8064), "9-bit multipliers": (0, 48), "M9K": (3, 42)}
    assert flows.generic_resources("quartus", util) == dict(luts=573, ffs=344, dsps=0, brams=3)
    assert quartus.parse_fit_report("") == {}


def test_timequest_report():
    t = quartus.parse_sta((DATA / "quartus_sta.summary").read_text(), (DATA / "quartus_sta_rpt_excerpt.txt").read_text())
    assert t.period == 83.333 and t.worst_slack == 73.637 and t.errors == 0 and t.met
    assert t.fmax_mhz == pytest.approx(103.14)
    assert "timing MET at 12.0 MHz" in t.summary()
    failed = (DATA / "quartus_sta.summary").read_text().replace("Slack : 0.289", "Slack : -0.250", 1)
    assert not quartus.parse_sta(failed, "").met
    assert quartus.parse_sta("", "").period is None


def test_quartus_is_found_from_quartus_rootdir(tmp_path, monkeypatch):
    (tmp_path / "bin").mkdir()
    (tmp_path / "bin" / "quartus_sh").write_text("")
    monkeypatch.setenv("QUARTUS_ROOTDIR", str(tmp_path))
    assert quartus.root() == tmp_path and quartus.quartus_sh() == str(tmp_path / "bin" / "quartus_sh")
    monkeypatch.setenv("QUARTUS_ROOTDIR", str(tmp_path / "nowhere"))
    monkeypatch.setenv("PATH", "")
    assert quartus.root() is None and "QUARTUS_ROOTDIR" in quartus.timing_available()


def test_generated_quartus_flow_is_a_tested_flow():
    b = boards.get("max1000")
    files = flows.flow_files(b, "quartus", ["d.v", "w.v"])
    assert "quartus" in flows.TESTED and flows.tested_flow(b) == "quartus"
    assert all("UNTESTED" not in text for text in files.values())
    assert "derive_clock_uncertainty" in files["max1000.sdc"] and "create_clock" in files["max1000.sdc"]
    assert "cd quartus" in files["build_quartus.tcl"] and "VERILOG_FILE ../w.v" in files["build_quartus.tcl"]


@pytest.mark.skipif(flows.find_tclsh() is None, reason="tclsh not installed")
def test_quartus_flow_parses_as_tcl(tmp_path):
    for name, text in flows.flow_files(boards.get("max1000"), "quartus", ["d.v", "w.v"]).items():
        if not name.endswith(".sdc"):
            (tmp_path / name).write_text(text)
            ok, msg = flows.tcl_check(tmp_path / name)
            assert ok, f"{name}: {msg}"


# -- the vendor tier ---------------------------------------------------------------------

MULT = '''
from siliconize import SInt


def mac(a: SInt[16], b: SInt[16], c: SInt[16]) -> SInt[33]:
    return a * b + c
'''


def _mlp_source(tmp_path):
    pytest.importorskip("numpy")
    from .test_ml import _generate
    from .test_ml_bram import mlp

    return _generate(tmp_path, mlp((8, 8, 4)), "net")[0]


def _source(name, tmp_path):
    """(file, function, clock in MHz of the harness build) of each test design. The multiplier is pipelined for 50 MHz."""
    if name == "add":
        return EXAMPLES / "add.py", "add", 50
    if name == "gcd":
        return EXAMPLES / "gcd.py", "gcd", 50
    if name == "mac":
        path = tmp_path / "mac.py"
        path.write_text(MULT)
        return path, "mac", 50
    return _mlp_source(tmp_path), "net", 50


DESIGNS = ["add", "gcd", "mac", "mlp"]


def _built(name, tmp_path):
    path, top, clock = _source(name, tmp_path)
    return harness.build(path, top, name=name, clock=clock, vectors=100, out_dir=tmp_path / "b")


@pytest.mark.hardware
@pytest.mark.parametrize("name", DESIGNS)
def test_quartus_netlist_matches_python(name, tmp_path, record_property):
    if quartus.available():
        pytest.skip(quartus.available())
    b = _built(name, tmp_path)
    r = quartus.netlist_check(b.dir, b.design, b.top, b.tb)
    assert r.ok, r.summary
    record_property("quartus", r.summary.splitlines()[-1])


@pytest.mark.hardware
@pytest.mark.parametrize("name", DESIGNS)
def test_quartus_timing_met_at_50mhz(name, tmp_path, record_property):
    if quartus.timing_available():
        pytest.skip(quartus.timing_available())
    b = _built(name, tmp_path)
    r = quartus.timing_check(b.dir, b.design, b.graph, 50.0)
    assert r.report is not None, r.summary
    assert r.ok, r.summary
    record_property("timing", r.summary)


@pytest.mark.hardware
@pytest.mark.parametrize("name", DESIGNS)
def test_quartus_builds_the_max1000_design(name, tmp_path, capsys, record_property):
    """`--board max1000 --build`: the generated build_quartus.tcl, run by Quartus, to a .sof with Fmax and resources."""
    if quartus.timing_available():
        pytest.skip(quartus.timing_available())
    path, top, _ = _source(name, tmp_path)
    out = tmp_path / "board"
    assert main([str(path), "--top", top, "--board", "max1000", "-o", str(out), "--build", "--vectors", "50"]) == 0
    text = capsys.readouterr().out
    line = next(ln for ln in text.splitlines() if ln.startswith("build (quartus)"))
    assert "timing met" in line and "Fmax" in line and "Logic elements" in line, line
    assert (out / "quartus" / "siliconize_top.sof").stat().st_size > 0
    record_property("build", line)
    # the fit judge (Quartus' synthesis of the same design with the board's constraints) is the build's count or a little above it
    judged = int(re.search(r"fit: max1000 \(10M08SAU169C8G\): about ([\d,]+) of 8,064 logic elements \(\d+%; Quartus synthesis", text)[1].replace(",", ""))
    built = quartus.parse_fit_report((out / "quartus" / "siliconize_top.fit.rpt").read_text(errors="replace"))["Logic elements"][0]
    assert built <= judged <= built * 1.2, (judged, built)


def test_max10_pin_file_selects_the_flash_mode_with_memory_initialisation():
    """A MAX 10 design with initialised block RAM (weights, RAM zeros) fails in the assembler (error 14703) in the
    default "Single Image" mode."""
    text = flows.qsf(boards.get("max1000"))
    assert 'INTERNAL_FLASH_UPDATE_MODE "SINGLE IMAGE WITH ERAM"' in text
