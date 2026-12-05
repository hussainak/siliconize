# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""The board-agnostic hardware regression: loader dispatch, the flows' own reports, the build cache, the
cycle-level timing message and the results table. Needs no vendor tool and no board."""

import importlib.util
import subprocess
import types
from pathlib import Path

import pytest

import siliconize.vendors.ise as xilinx_ise
from siliconize import boards
from siliconize.boards import mojo_loader, openfpgaloader
from siliconize.cli import _vendor_timing
from siliconize.vendors import flows
from .helpers import HERE, ROOT

DATA = HERE / "data"

# --- loaders ----------------------------------------------------------------------------------

# board -> the openFPGALoader board name (-b). Not checked against an installed openFPGALoader: see catalog.py.
OPENFPGALOADER = {"icebreaker": "icebreaker", "ulx3s_12f": "ulx3s", "ulx3s_25f": "ulx3s", "ulx3s_45f": "ulx3s",
                  "ulx3s_85f": "ulx3s", "tangnano9k": "tangnano9k", "arty_a7_35": "arty_a7_35t",
                  "basys3": "basys3", "max1000": "max1000"}


def test_every_board_has_a_loader():
    assert {n: boards.get(n).loader for n in boards.names()} == \
        {"mojo_v3": "mojo", **{n: f"openfpgaloader:{v}" for n, v in OPENFPGALOADER.items()}}


@pytest.fixture
def fake_loader(monkeypatch):
    """openFPGALoader 'installed' at /opt/ofl; subprocess.run records the command line."""
    calls = []

    def run(cmd, **kw):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout="done")

    monkeypatch.setattr(openfpgaloader, "find", lambda: "/opt/ofl")
    monkeypatch.setattr(openfpgaloader.subprocess, "run", run)
    return calls


@pytest.mark.parametrize("board, name", sorted(OPENFPGALOADER.items()))
def test_openfpgaloader_command_line_is_sram_by_default(board, name, fake_loader, tmp_path):
    bit = tmp_path / "top.bit"
    bit.write_bytes(b"x" * 10)
    boards.load_bitstream(board, bit, "/dev/ttyUSB1")          # the serial port is not the programmer's business
    assert fake_loader == [["/opt/ofl", "-b", name, "-m", str(bit)]]
    boards.load_bitstream(board, bit, flash=True)
    assert fake_loader[-1] == ["/opt/ofl", "-b", name, "-f", str(bit)]


def test_openfpgaloader_failures_are_loader_errors(monkeypatch, tmp_path):
    bit = tmp_path / "top.bit"
    bit.write_bytes(b"x")
    monkeypatch.setattr(openfpgaloader, "find", lambda: None)
    with pytest.raises(mojo_loader.LoaderError, match="install openFPGALoader"):
        boards.load_bitstream("icebreaker", bit)
    monkeypatch.setattr(openfpgaloader, "find", lambda: "/opt/ofl")
    monkeypatch.setattr(openfpgaloader.subprocess, "run",
                        lambda cmd, **kw: subprocess.CompletedProcess(cmd, 1, stdout="no device found"))
    with pytest.raises(mojo_loader.LoaderError, match="no device found"):
        boards.load_bitstream("icebreaker", bit)
    with pytest.raises(mojo_loader.LoaderError, match="does not exist"):
        boards.load_bitstream("icebreaker", tmp_path / "missing.bit")


def test_openfpgaloader_is_found_as_system_binary_or_pip_package(monkeypatch):
    monkeypatch.setattr(openfpgaloader.sys, "executable", "/nonexistent/bin/python")
    monkeypatch.setattr(openfpgaloader.shutil, "which", lambda n: "/usr/bin/" + n if n == "openFPGALoader" else None)
    assert openfpgaloader.find() == "/usr/bin/openFPGALoader"
    monkeypatch.setattr(openfpgaloader.shutil, "which", lambda n: "/v/bin/" + n if n == "openfpgaloader-cli" else None)
    assert openfpgaloader.find() == "/v/bin/openfpgaloader-cli"
    monkeypatch.setattr(openfpgaloader.shutil, "which", lambda n: None)
    assert openfpgaloader.find() is None


def test_mojo_keeps_its_own_loader_and_loads_ram_unless_asked(monkeypatch):
    calls = []
    monkeypatch.setattr(mojo_loader, "load", lambda bit, port, flash=False, progress=None: calls.append((port, flash)))
    boards.load_bitstream("mojo_v3", "x.bin", "/dev/ttyACM9")
    boards.load_bitstream("mojo_v3", "x.bin", "/dev/ttyACM9", flash=True)
    assert calls == [("/dev/ttyACM9", False), ("/dev/ttyACM9", True)]


# --- the flows' own reports ---------------------------------------------------------------------

NEXTPNR = {   # flow -> (fixture, Fmax, target MHz, the generic resources)
    "icestorm": ("nextpnr_icestorm.log", 35.17, 12.0, dict(luts=687, ffs=None, dsps=0, brams=2)),
    "trellis": ("nextpnr_trellis.log", 92.03, 25.0, dict(luts=883, ffs=293, dsps=0, brams=2)),
    "apicula": ("nextpnr_apicula.log", 96.44, 27.0, dict(luts=931, ffs=341, dsps=0, brams=2)),
}


@pytest.mark.parametrize("flow", NEXTPNR)
def test_nextpnr_report_parsing(flow):
    fixture, fmax, target, generic = NEXTPNR[flow]
    got_fmax, got_target, util = flows.parse_nextpnr_log((DATA / fixture).read_text())
    assert (got_fmax, got_target) == (fmax, target)       # the last (post-route) report wins
    assert flows.generic_resources(flow, util) == generic


def test_flow_result_timing_and_summary():
    ok = flows.FlowResult(True, "icestorm", "", Path("top.bin"), 35.0, 12.0, {"ICESTORM_LC": (687, 5280)}, True)
    assert ok.timing == "met" and "timing met" in ok.summary and ok.generic_resources()["luts"] == 687
    assert flows.FlowResult(True, "icestorm", "", None, 5.0, 12.0, {}, False).timing == "FAILED"
    assert flows.FlowResult(True, "icestorm", "").timing == "unknown"


def test_ise_report_parsing():
    mrp = (DATA / "ise_map.mrp").read_text()
    fmax, met, util = flows.parse_ise_reports((DATA / "add16_100mhz_met.twr").read_text(), mrp)
    assert (fmax, met) == (375.094, True)
    assert util["Slice LUTs"] == (285, 5720) and util["Slice Registers"] == (165, 11440)
    assert flows.generic_resources("ise", util) == dict(luts=285, ffs=165, dsps=0, brams=0)
    fmax, met, _ = flows.parse_ise_reports((DATA / "div_wide_100mhz_failed.twr").read_text(), "")
    assert (fmax, met) == (13.751, False)
    assert flows.parse_ise_reports("", "")[1] is None


def test_every_board_with_a_tested_flow_names_it():
    assert flows.tested_flow(boards.get("mojo_v3")) == "ise"
    assert flows.tested_flow(boards.get("icebreaker")) == "icestorm"
    assert flows.tested_flow(boards.get("arty_a7_35")) == "vivado"
    assert flows.tested_flow(boards.get("tangnano9k")) == "apicula"
    assert all(flows.generic_resources(tc, {}) == dict(luts=None, ffs=None, dsps=None, brams=None)
               for tc in flows.TESTED)


# --- the build cache ----------------------------------------------------------------------------


def _inputs(d: Path, **files):
    d.mkdir(exist_ok=True)
    for name, text in files.items():
        (d / name).write_text(text)
    return d


def test_cache_key_depends_on_contents_not_names(tmp_path):
    b = boards.get("icebreaker")
    a = _inputs(tmp_path / "a", **{"design.v": "module m; endmodule", "pins.pcf": "set_io a 1"})
    renamed = _inputs(tmp_path / "b", **{"other_name.v": "module m; endmodule", "x.pcf": "set_io a 1"})
    assert flows.cache_key(a, b, "icestorm") == flows.cache_key(renamed, b, "icestorm")
    # (a flow other than ISE, with files ISE has no name for: still keyed by what the flow reads)
    changed = _inputs(tmp_path / "c", **{"design.v": "module m2; endmodule", "pins.pcf": "set_io a 1"})
    assert flows.cache_key(changed, b, "icestorm") != flows.cache_key(a, b, "icestorm")
    assert flows.cache_key(a, b, "icestorm") != flows.cache_key(a, b, "trellis")
    assert flows.cache_key(a, b, "icestorm") != flows.cache_key(a, boards.get("tangnano9k"), "icestorm")
    # vectors, layouts and earlier build products are not inputs of the build
    _inputs(a, **{"vectors.hex": "00", "layout.json": "{}", "pnr.log": "x"})
    assert flows.cache_key(a, b, "icestorm") == flows.cache_key(renamed, b, "icestorm")


def test_cached_build_restores_the_bitstream_and_the_report(tmp_path, monkeypatch):
    b = boards.get("icebreaker")
    out = _inputs(tmp_path / "out", **{"d.v": "module m; endmodule"})
    cache = tmp_path / "cache"
    runs = []

    def fake_run(o, board, toolchain, timeout=0):
        runs.append(toolchain)
        (o / toolchain).mkdir(exist_ok=True)
        (o / toolchain / "anything.fs").write_bytes(b"BITS")
        (o / toolchain / "report.rpt").write_text("not a report suffix")
        (o / toolchain / "pnr.log").write_text("Max frequency")
        return flows.FlowResult(True, toolchain, "log", o / toolchain / "anything.fs", 40.0, 12.0,
                                {"ICESTORM_LC": (10, 5280)}, True)

    monkeypatch.setattr(flows, "run_flow", fake_run)
    first, hit = flows.run_flow_cached(out, b, "icestorm", cache)
    assert not hit and runs == ["icestorm"]
    out2 = _inputs(tmp_path / "out2", **{"renamed.v": "module m; endmodule"})
    second, hit = flows.run_flow_cached(out2, b, "icestorm", cache)
    assert hit and runs == ["icestorm"]                                   # not rebuilt
    assert (second.bitstream.parent / "pnr.log").read_text() == "Max frequency"      # the reports come back too
    assert not (second.bitstream.parent / "report.rpt").exists()
    assert second.bitstream.read_bytes() == b"BITS" and second.bitstream.parent == out2.resolve() / "icestorm"
    assert (second.fmax_mhz, second.timing_met, second.resources) == (40.0, True, {"ICESTORM_LC": (10, 5280)})


def test_failed_builds_are_not_cached(tmp_path, monkeypatch):
    out = _inputs(tmp_path / "out", **{"d.v": "x"})
    monkeypatch.setattr(flows, "run_flow", lambda *a, **k: flows.FlowResult(False, "icestorm", "boom"))
    flows.run_flow_cached(out, boards.get("icebreaker"), "icestorm", tmp_path / "cache")
    assert not any((tmp_path / "cache").rglob("result.json"))


# --- --timing on cycle-level designs --------------------------------------------------------------


def test_vendor_timing_is_not_applicable_to_cycle_level_designs(capsys):
    cycle_graph = types.SimpleNamespace(is_cycle=True)
    args = types.SimpleNamespace(timing="ise")
    assert _vendor_timing(args, Path("."), "d.v", cycle_graph, None, None, 50.0) is True
    assert "not applicable to cycle-level designs (timing comes from the build's own report" in capsys.readouterr().out


def test_vendor_timing_of_a_cycle_design_uses_the_boards_build_report(capsys, monkeypatch):
    graph, args = types.SimpleNamespace(is_cycle=True), types.SimpleNamespace(timing="ise")
    board, files = boards.get("mojo_v3"), {"flows": {"ise": ["build_ise.sh"]}}
    res = flows.FlowResult(True, "ise", "", Path("mojo_top.bin"), 135.9, 50.0, {"Slice LUTs": (285, 5720)}, True)
    monkeypatch.setattr(xilinx_ise, "timing_available", lambda: None)
    monkeypatch.setattr(flows, "run_flow", lambda out, b, tc: res)
    assert _vendor_timing(args, Path("."), "d.v", graph, files, board, 50.0) is True
    assert "timing met" in capsys.readouterr().out
    monkeypatch.setattr(flows, "run_flow", lambda out, b, tc: flows.FlowResult(
        True, "ise", "", Path("mojo_top.bin"), 40.0, 50.0, {}, False))
    assert _vendor_timing(args, Path("."), "d.v", graph, files, board, 50.0) is False
    monkeypatch.setattr(xilinx_ise, "timing_available", lambda: "Xilinx ISE not found")
    assert _vendor_timing(args, Path("."), "d.v", graph, files, board, 50.0) is False
    assert "skipped: Xilinx ISE not found" in capsys.readouterr().out


# --- the script -----------------------------------------------------------------------------------


def _script():
    spec = importlib.util.spec_from_file_location("hw_regress", ROOT / "scripts" / "hw_regress.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_results_table_is_generic():
    mod = _script()
    mod.FLOW = "icestorm"
    rows = [dict(design="add", status="PASS", timing="met", fmax=35.2, luts=687, ffs=None, dsps=0, brams=2,
                 build="cached", retries="0", board="PASS: 256 results matched")]
    text = mod.table(boards.get("icebreaker"), rows, "abc1234", "2026-01-01 00:00")
    assert "| Design | Result | Timing met | Fmax (MHz) | LUTs | FFs | DSP/mult | BRAM | Build | Link retries |" in text
    assert "| add | PASS | met | 35.2 | 687 | - | 0 | 2 | cached | 0 | PASS: 256 results matched |" in text
    assert "iCEBreaker" in text and "`icestorm`" in text


def test_script_assumes_no_vendor_file_names():
    src = (ROOT / "scripts" / "hw_regress.py").read_text()
    for ise_only in (".twr", "_map.mrp", "mojo_top", "build_ise", "/dev/ttyACM"):
        assert ise_only not in src, ise_only
