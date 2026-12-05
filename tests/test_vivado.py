# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""AMD Vivado: the generated Arty A7 / Basys 3 flow, run with the real tool.

The first half needs no Vivado (report parsers on saved report text, the generated files). The second half is the
vendor tier (`-m hardware`, deselected by default): for add, gcd (a loop), a pipelined multiplier and a small ML
model it simulates Vivado's funcsim netlist against the Python vectors (and shows that a netlist with one LUT
changed is caught), places and routes the design in the register harness and checks Vivado's timing verdict, and
builds the whole Arty A7 board design to a bitstream (and the Basys 3 one once). It is skipped, with the reason,
where Vivado is not found (source its settings64.sh, set XILINX_VIVADO to the install folder, or put `vivado` on
PATH; the licence and the libraries it needs: CONTRIBUTING.md). Run: `pytest -n 2 -m hardware tests/test_vivado.py`."""

import re
from pathlib import Path

import pytest

from benchmarks import harness
from siliconize import boards
from siliconize.cli import main
from siliconize.vendors import flows, vivado

DATA = Path(__file__).parent / "data"

# -- no Vivado needed -------------------------------------------------------------------


def test_utilization_report():
    util = vivado.parse_utilization((DATA / "vivado_utilization_excerpt.txt").read_text())
    assert util == {"Slice LUTs": (323, 20800), "Slice Registers": (245, 41600), "DSPs": (0, 90),
                    "Block RAM Tile": (1, 50)}
    assert flows.generic_resources("vivado", util) == dict(luts=323, ffs=245, dsps=0, brams=1)
    assert vivado.parse_utilization("") == {}
    assert vivado.parse_utilization("| CLB LUTs*  |  12 |     0 |          0 |    100 |  1.55 |")["Slice LUTs"] == (12, 100)
    assert vivado.parse_utilization("| Block RAM Tile    |  0.5 |     0 |          0 |        50 |  1.00 |") == {
        "Block RAM Tile": (1, 50)}


def test_timing_summary():
    text = (DATA / "vivado_timing_summary_excerpt.txt").read_text()
    t = vivado.parse_timing_summary(text)
    assert t.period == 10.0 and t.worst_slack == 3.449 and t.errors == 0 and t.met
    assert t.fmax_mhz == pytest.approx(1000 / 6.551)
    assert "timing MET at 100.0 MHz" in t.summary()
    failed = text.replace("3.449        0.000                      0", "-0.250       -3.100                     12", 1)
    f = vivado.parse_timing_summary(failed)
    assert f.worst_slack == -0.25 and f.errors == 12 and not f.met
    assert vivado.parse_timing_summary("").period is None


def test_vivado_is_found_from_xilinx_vivado(tmp_path, monkeypatch):
    (tmp_path / "bin").mkdir()
    (tmp_path / "bin" / "vivado").write_text("")
    monkeypatch.setenv("XILINX_VIVADO", str(tmp_path))
    assert vivado.root() == tmp_path and vivado.vivado() == str(tmp_path / "bin" / "vivado")
    monkeypatch.setenv("XILINX_VIVADO", str(tmp_path / "nowhere"))
    monkeypatch.setenv("PATH", "")
    assert vivado.root() is None and "XILINX_VIVADO" in vivado.timing_available()


def test_generated_vivado_flow_is_a_tested_flow():
    b = boards.get("arty_a7_35")
    files = flows.flow_files(b, "vivado", ["d.v", "w.v"])
    assert "vivado" in flows.TESTED and flows.tested_flow(b) == "vivado"
    assert all("UNTESTED" not in text for text in files.values())
    tcl = files["build_vivado.tcl"]
    assert "cd vivado" in tcl and "read_verilog {../d.v ../w.v}" in tcl and "read_xdc ../arty_a7_35.xdc" in tcl
    assert "write_bitstream -force siliconize_top.bit" in tcl and "report_utilization" in tcl
    assert "create_clock" in files["arty_a7_35.xdc"]


@pytest.mark.skipif(flows.find_tclsh() is None, reason="tclsh not installed")
def test_vivado_flow_parses_as_tcl(tmp_path):
    for name in ("arty_a7_35", "basys3"):
        for fname, text in flows.flow_files(boards.get(name), "vivado", ["d.v", "w.v"]).items():
            if fname.endswith(".tcl"):
                (tmp_path / fname).write_text(text)
                ok, msg = flows.tcl_check(tmp_path / fname)
                assert ok, f"{fname}: {msg}"


# -- the vendor tier ---------------------------------------------------------------------

# the designs, their sources and the harness build are those of the Quartus tier
from .test_quartus import DESIGNS, _built, _source  # noqa: E402


@pytest.mark.hardware
@pytest.mark.parametrize("name", DESIGNS)
def test_vivado_netlist_matches_python(name, tmp_path, record_property):
    if vivado.available():
        pytest.skip(vivado.available())
    b = _built(name, tmp_path)
    r = vivado.netlist_check(b.dir, b.design, b.top, b.tb)
    assert r.ok, r.summary
    record_property("vivado", r.summary.splitlines()[-1])


@pytest.mark.hardware
def test_vivado_netlist_check_catches_a_wrong_netlist(tmp_path):
    """One LUT's INIT changed in the funcsim netlist must make the simulation fail (the check is not vacuous)."""
    if vivado.available():
        pytest.skip(vivado.available())
    b = _built("add", tmp_path)
    assert vivado.netlist_check(b.dir, b.design, b.top, b.tb).ok
    work = b.dir / "netlist_vivado"
    net = work / f"{b.top}_netlist.v"
    text = net.read_text()
    m = next(re.finditer(r"\.INIT\((\d+)'h([0-9A-Fa-f]+)\)", text))
    bits, init = int(m.group(1)), int(m.group(2), 16)
    wrong = f".INIT({bits}'h{init ^ 1:0{bits // 4}X})"
    net.write_text(text[:m.start()] + wrong + text[m.end():])
    from siliconize.vendors.netlist_sim import simulate_netlist

    r = simulate_netlist(b.dir, work, b.top, b.tb, "vivado", net.name, vivado.unisim_args())
    assert not r.ok and "MISMATCH" in r.summary or "FAIL" in r.summary, r.summary


@pytest.mark.hardware
@pytest.mark.parametrize("name", DESIGNS)
def test_vivado_timing_met_at_50mhz(name, tmp_path, record_property):
    if vivado.timing_available():
        pytest.skip(vivado.timing_available())
    b = _built(name, tmp_path)
    r = vivado.timing_check(b.dir, b.design, b.graph, 50.0)
    assert r.report is not None, r.summary
    assert r.ok, r.summary
    record_property("timing", r.summary)


@pytest.mark.hardware
@pytest.mark.parametrize("name,board", [(n, "arty_a7_35") for n in DESIGNS] + [("add", "basys3")])
def test_vivado_builds_the_board_design(name, board, tmp_path, capsys, record_property):
    """`--board B --build`: the generated build_vivado.tcl, run by Vivado, to a bitstream with Fmax and resources."""
    if vivado.timing_available():
        pytest.skip(vivado.timing_available())
    path, top, _ = _source(name, tmp_path)
    out = tmp_path / "board"
    assert main([str(path), "--top", top, "--board", board, "-o", str(out), "--build", "--vectors", "50"]) == 0
    text = capsys.readouterr().out
    line = next(ln for ln in text.splitlines() if ln.startswith("build (vivado)"))
    assert "Fmax" in line and "Slice LUTs" in line, line
    assert (out / "vivado" / "siliconize_top.bit").stat().st_size > 0
    record_property("build", line)
    assert "timing met" in line, line
