# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""Boards as data: the registry, the generic UART-bridge wrapper on every board, constraint
and build-script generators, and the open-source flows run to a bitstream."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import siliconize.device
from siliconize import boards
from siliconize.boards import bridge, mojo_v3
from siliconize.boards.spec import Board, Port
from siliconize.device import check_against_python
from siliconize.frontend import compile_file
from siliconize.testbench import generate_inputs, golden_outputs
from siliconize.tools import find_verilator, simulate
from siliconize.vendors import flows
from siliconize.verilog import emit_verilog
from .helpers import EXAMPLES, HERE, ROOT, ise_unavailable, needs_sim, sim_cache  # noqa: F401  (autouse fixture)

GOLDEN = HERE / "golden"


# One of each distinct board (the ULX3S sizes differ only in the part number).
DISTINCT = ["mojo_v3", "icebreaker", "ulx3s_85f", "tangnano9k", "arty_a7_35", "basys3", "max1000"]


def test_registry():
    names = boards.names()
    assert names[0] == "mojo_v3" and set(DISTINCT) <= set(names)
    for n in names:
        b = boards.get(n)
        assert b.name == n and b.sources and b.toolchains
        assert b.baud_error < 0.01, f"{n}: baud error {b.baud_error:.2%}"
        assert all(tc in flows.ALL for tc in b.toolchains)
        assert n in boards.describe(b)
    assert boards.get("mojo_v3") is mojo_v3.BOARD and mojo_v3.BOARD.hardware_tested
    with pytest.raises(ValueError, match="unknown board"):
        boards.get("nope")


def test_board_spec_validation():
    clk, rx, tx = Port("clk", "clock", ("1",)), Port("rx", "uart_rx", ("2",)), Port("tx", "uart_tx", ("3",))
    Board("ok", "OK", "x", "f", "p", 12_000_000, (clk, rx, tx))
    with pytest.raises(ValueError, match="exactly one uart_tx"):
        Board("bad", "Bad", "x", "f", "p", 12_000_000, (clk, rx))
    with pytest.raises(ValueError, match="unknown role"):
        Port("x", "bogus", ("1",))
    with pytest.raises(ValueError, match="duplicate"):
        Board("bad", "Bad", "x", "f", "p", 12_000_000, (clk, rx, tx, Port("rx", "led", ("4",))))
    clash = Board("clash", "C", "x", "f", "p", 12_000_000, (clk, rx, tx, Port("ready", "unused", ("4",))))
    graph, _ = compile_file(EXAMPLES / "add.py")
    with pytest.raises(ValueError, match="clash"):
        bridge.emit_wrapper(graph, clash)


def test_mojo_wrapper_is_unchanged():
    """The Mojo V3, now a board description, still produces exactly the wrapper verified on hardware.

    If this fails because the wrapper was changed on purpose: bump protocol.WRAPPER_VERSION,
    re-simulate (test_board_simulation), and regenerate the golden file.
    """
    graph, _ = compile_file(EXAMPLES / "neuron.py")
    design = "module layer; endmodule"    # fixed, so the baked-in hash does not follow the compiler
    for leds in (False, True):
        got = bridge.emit_wrapper(graph, mojo_v3.BOARD, leds=leds, design_verilog=design)
        assert got == bridge.emit_wrapper(graph, boards.get("mojo_v3"), leds=leds, fifo_depth=64,
                                          design_verilog=design)
        assert got == (GOLDEN / f"layer_mojo_v3{'_leds' if leds else ''}.v").read_text()


def test_mojo_constraints_and_script():
    ucf = flows.ucf(mojo_v3.BOARD)
    for line in ('NET "clk" LOC = P56 | IOSTANDARD = LVTTL;', 'NET "led<7>" LOC = P123 | IOSTANDARD = LVTTL;',
                 'NET "avr_rx_busy" LOC = P39 | IOSTANDARD = LVTTL;', 'TIMESPEC TS_clk = PERIOD "clk" 50 MHz HIGH 50%;'):
        assert line in ucf
    assert len([ln for ln in ucf.splitlines() if ln.startswith('NET "') and "LOC" in ln]) == 22
    script = flows.ise_script(mojo_v3.BOARD, ["add.v", "add_mojo_v3.v"])
    assert "ngdbuild -uc ../mojo_v3.ucf -p $PART mojo_top.ngc" in script and "PART=xc6slx9-2-tqg144" in script


@pytest.mark.parametrize("name", DISTINCT)
def test_every_pin_is_constrained(name, tmp_path):
    b = boards.get(name)
    written = flows.write_flows(tmp_path, b, ["d.v", "w.v"])
    assert set(written) == set(b.toolchains)
    for tc, files in written.items():
        text = "".join((tmp_path / f).read_text() for f in files)
        for p in b.ports:
            for pin in p.pins:
                assert pin in text, f"{name}/{tc}: pin {pin} of {p.name} missing"
        untested = tc not in flows.TESTED
        assert ("UNTESTED" in text) == untested, f"{name}/{tc}: untested flows must say so"


@pytest.mark.skipif(flows.find_tclsh() is None, reason="tclsh not installed")
@pytest.mark.parametrize("toolchain", [t for t in flows.ALL if t not in flows.TESTED])
def test_untested_flows_parse_as_tcl(toolchain, tmp_path):
    """Syntax-level self-check of the flows we cannot run: every Tcl file evaluates in tclsh with
    the vendor commands stubbed (catches quoting/bracing errors and unbraced bus indices)."""
    lib = Board("libero_test", "Test board (made up, for the Libero generator only)", "microchip", "polarfire",
                "MPF100T-FCVG484", 50_000_000, (Port("clk", "clock", ("E1",)), Port("rx", "uart_rx", ("E2",)),
                                                  Port("tx", "uart_tx", ("E3",)), Port("led", "led", ("F1", "F2"))),
                iostandard="LVCMOS33", device={"libero": {"family": "PolarFire", "die": "MPF100T",
                                                          "package": "FCVG484", "speed": "-1"}})
    checked = 0
    for b in [boards.get(n) for n in DISTINCT] + [lib]:
        for name, text in flows.flow_files(b, toolchain, ["d.v", "w.v"]).items():
            path = tmp_path / f"{b.name}_{name}"
            path.write_text(text)
            assert text.lstrip("#/ ").startswith("UNTESTED")
            if name.endswith(".cst") or name.endswith(".lpf"):
                continue                       # not Tcl
            ok, msg = flows.tcl_check(path)
            assert ok, f"{path.name}: {msg}"
            checked += 1
    assert checked >= len(DISTINCT) + 1


def test_tcl_check_catches_errors(tmp_path):
    if flows.find_tclsh() is None:
        pytest.skip("tclsh not installed")
    for bad in ("set_property -dict { PACKAGE_PIN E3 [get_ports clk]\n", "set_location_assignment PIN_A8 -to led[0]\n"):
        (tmp_path / "bad.tcl").write_text(bad)
        assert not flows.tcl_check(tmp_path / "bad.tcl")[0]


@pytest.mark.parametrize("name", DISTINCT)
def test_open_build_scripts_parse(name, tmp_path):
    b = boards.get(name)
    for tc, files in flows.write_flows(tmp_path, b, ["d.v", "w.v"]).items():
        for f in files:
            if f.endswith(".sh"):
                ok, msg = flows.shell_check(tmp_path / f)
                assert ok, msg


def test_nextpnr_log_parsing():
    log = """Info: Max frequency for clock 'clk': 40.00 MHz (PASS at 12.00 MHz)
Info: Device utilisation:
Info: 	         ICESTORM_LC:   900/  5280    17%
Info: 	        ICESTORM_RAM:     0/    30     0%
Info: 	               SB_IO:     4/    96     4%

Info: Max frequency for clock 'clk': 52.31 MHz (PASS at 12.00 MHz)
"""
    fmax, target, util = flows.parse_nextpnr_log(log)
    assert (fmax, target) == (52.31, 12.0) and util == {"ICESTORM_LC": (900, 5280), "SB_IO": (4, 96)}


# --- the generic wrapper on every board, in simulation -----------------------------


@needs_sim
@pytest.mark.parametrize("name", DISTINCT)
@pytest.mark.parametrize("source", [EXAMPLES / "add.py", EXAMPLES / "gcd.py"], ids=["add", "gcd"])
def test_board_simulation(name, source, tmp_path):
    """The board-level UART testbench (identity, tags, pipelining, LEDs) passes on every board,
    for a one-cycle design and a multi-cycle FSM (in_ready low while busy)."""
    b = boards.get(name)
    graph, compiler = compile_file(source)
    inputs, _ = generate_inputs(graph, 200, seed=3)
    outputs = golden_outputs(getattr(compiler.module, graph.name), graph, inputs)
    (tmp_path / "d.v").write_text(emit_verilog(graph))
    files = bridge.write_files(tmp_path, graph, b, "d.v", inputs, outputs, leds=True)
    result = simulate(tmp_path, f"d.v {files['wrapper']}", files["tb"], b.top, "verilator")
    assert result.ok, result.output[-2000:]


@pytest.mark.skipif(not find_verilator(), reason="verilator not found")
@pytest.mark.parametrize("name", DISTINCT)
@pytest.mark.parametrize("source", [EXAMPLES / "add.py", EXAMPLES / "gcd.py", EXAMPLES / "fir.py", EXAMPLES / "neuron.py"],
                         ids=["add", "gcd", "stream_fir", "neuron"])
@pytest.mark.parametrize("leds", [False, True])
def test_wrapper_is_lint_clean(name, source, leds, tmp_path):
    """The board wrapper and the design pass `verilator --lint-only -Wall` with no warnings, on every board,
    for a one-cycle function, an FSM and a stream design (only a commented PROCASSINIT waiver: the wrapper
    registers power up from their declared values)."""
    b = boards.get(name)
    graph, _ = compile_file(source)
    design = emit_verilog(graph)
    (tmp_path / "d.v").write_text(design)
    (tmp_path / "w.v").write_text(bridge.emit_wrapper(graph, b, leds=leds, design_verilog=design))
    out = subprocess.run([find_verilator(), "--lint-only", "-Wall", "-Wno-DECLFILENAME", "--top-module", b.top,
                          "d.v", "w.v"], cwd=tmp_path, capture_output=True, text=True)
    assert out.returncode == 0 and not out.stderr.strip(), out.stderr[-3000:]


@needs_sim
@pytest.mark.parametrize("name", ["icebreaker", "arty_a7_35"])
def test_fpga_target_on_simulated_board(name):
    with siliconize.device.open(EXAMPLES / "neuron.py", target="fpga", port="sim", board=name) as dev:
        assert dev.board.window == boards.get(name).fifo_depth
        assert dev.board.identity["design_hash"] == dev.layout["design_hash"]
        assert dev.layout["board"] == name and dev.layout["baud"] == boards.get(name).baud
        check_against_python(dev, count=100)


def test_board_without_a_loader_says_so():
    import dataclasses

    with pytest.raises(NotImplementedError, match="openFPGALoader"):
        boards.load_bitstream(dataclasses.replace(boards.get("icebreaker"), loader=None), "x.bin", "/dev/null")


# --- CLI ------------------------------------------------------------------------------


def _cli(*args):
    return subprocess.run([sys.executable, "-m", "siliconize", *args], cwd=ROOT, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True)


def test_cli_list_boards():
    r = _cli("--list-boards")
    assert r.returncode == 0
    for n in boards.names():
        assert n in r.stdout
    assert "gowin (untested)" in r.stdout and "vivado (untested)" not in r.stdout and "run on real hardware" in r.stdout


def test_cli_board_files(tmp_path):
    r = _cli("examples/add.py", "-o", str(tmp_path), "--board", "arty_a7_35", "--quick")
    assert r.returncode == 0, r.stdout
    assert "UNTESTED" not in r.stdout and "build_vivado.tcl" in r.stdout and "not been run on a real" in r.stdout
    assert (tmp_path / "arty_a7_35.xdc").exists() and (tmp_path / "add_arty_a7_35.v").exists()
    r = _cli("examples/add.py", "-o", str(tmp_path / "t"), "--board", "tangnano9k", "--toolchain", "gowin", "--quick")
    assert r.returncode == 0 and not (tmp_path / "t" / "build_apicula.sh").exists()
    assert (tmp_path / "t" / "build_gowin.tcl").exists()
    r = _cli("examples/add.py", "-o", str(tmp_path / "u"), "--board", "tangnano9k", "--toolchain",
              "gowin", "--build")
    assert r.returncode == 0 and "no tested flow" in r.stdout


# --- open-source flows to a bitstream --------------------------------------------------


def _have(*names):
    bindir = Path(sys.executable).parent
    return all(shutil.which(n) or (bindir / n).exists() for n in names)


OPEN_FLOWS = [
    pytest.param("icebreaker", "icestorm", marks=pytest.mark.skipif(
        not _have("yowasp-yosys", "yowasp-nextpnr-ice40", "yowasp-icepack"), reason="yowasp ice40 tools missing")),
    pytest.param("ulx3s_85f", "trellis", marks=pytest.mark.skipif(
        not _have("yowasp-yosys", "yowasp-nextpnr-ecp5", "yowasp-ecppack"), reason="yowasp ecp5 tools missing")),
    pytest.param("tangnano9k", "apicula", marks=pytest.mark.skipif(
        not _have("yowasp-yosys", "yowasp-nextpnr-himbaechel-gowin", "gowin_pack"),
        reason="yowasp nextpnr-himbaechel-gowin / apycula missing")),
]


@pytest.mark.parametrize("name, toolchain", OPEN_FLOWS)
def test_open_flow_to_bitstream(name, toolchain, tmp_path):
    """Yosys + nextpnr + packer on the full board design: a bitstream, timing met at the board clock."""
    b = boards.get(name)
    graph, compiler = compile_file(EXAMPLES / "add.py")
    inputs, _ = generate_inputs(graph, 50, seed=1)
    outputs = golden_outputs(compiler.module.add, graph, inputs)
    (tmp_path / "add.v").write_text(emit_verilog(graph))
    bridge.write_files(tmp_path, graph, b, "add.v", inputs, outputs, toolchains=[toolchain])
    r = flows.run_flow(tmp_path, b, toolchain)
    assert r.ok, r.summary
    assert r.bitstream.stat().st_size > 1000
    assert r.fmax_mhz and r.fmax_mhz >= b.clock_hz / 1e6, r.summary
    assert r.resources


@pytest.mark.skipif(not _have("yowasp-yosys", "yowasp-nextpnr-ice40", "yowasp-icepack"),
                    reason="yowasp ice40 tools missing")
@pytest.mark.parametrize("script", [False, True], ids=["run_flow", "build_script"])
def test_icestorm_flow_retries_without_abc9(tmp_path, script):
    """A 512-bit adder (a 512-cell carry chain) kills YoWASP Yosys' abc9 pass with "call stack exhausted"; the board
    flow, and the generated build script run by hand, repeat the synthesis without abc9 and go on to nextpnr. (Such
    a chain cannot meet the board clock, so the flow itself ends at the timing check; the script, with timing
    failures allowed, ends in a bitstream.)"""
    b = next(boards.get(n) for n in boards.names() if "icestorm" in boards.get(n).toolchains)
    (tmp_path / "wide.py").write_text("from siliconize import UInt\n\n\n"
                                      "def wide(a: UInt[512], b: UInt[512]) -> UInt[513]:\n    return a + b\n")
    graph, compiler = compile_file(tmp_path / "wide.py")
    inputs, _ = generate_inputs(graph, 5, seed=1)
    (tmp_path / "wide.v").write_text(emit_verilog(graph))
    bridge.write_files(tmp_path, graph, b, "wide.v", inputs, golden_outputs(compiler.module.wide, graph, inputs),
                       toolchains=["icestorm"])
    out = tmp_path / "icestorm"
    if script:
        sh = tmp_path / "build_icestorm.sh"
        sh.write_text(sh.read_text().replace("--seed 1", "--seed 1 --timing-allow-fail"))
        path = f"{Path(sys.executable).parent}:{os.environ['PATH']}"
        r = subprocess.run(["bash", str(sh)], cwd=tmp_path, capture_output=True, text=True,
                           env={**os.environ, "PATH": path})
        assert r.returncode == 0, r.stdout + r.stderr
        assert (out / f"{b.top}.bin").stat().st_size > 1000
    else:
        r = flows.run_flow(tmp_path, b, "icestorm")
        assert not r.ok and r.timing_met is False, r.summary
    assert "-noabc" in (out / "synth.log").read_text() and "Max frequency" in (out / "pnr.log").read_text()


@pytest.mark.skipif(ise_unavailable() is not None, reason=str(ise_unavailable()))
def test_ise_flow_to_bitstream(ise_dir):
    """The Mojo V3 bitstream (protocol-3 wrapper + neuron) builds with XST/PAR and meets 50 MHz."""
    b = boards.get("mojo_v3")
    graph, compiler = compile_file(EXAMPLES / "neuron.py")
    out = ise_dir
    inputs, _ = generate_inputs(graph, 50, seed=1)
    (out / "layer.v").write_text(emit_verilog(graph))
    bridge.write_files(out, graph, b, "layer.v", inputs, golden_outputs(compiler.module.layer, graph, inputs),
                       leds=True)
    r = flows.run_flow(out, b, "ise")
    assert r.ok, r.log[-3000:]
    assert r.fmax_mhz and r.fmax_mhz >= 50, r.summary
    assert "Slice LUTs" in r.resources
