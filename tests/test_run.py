# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""M15.2: ``python -m siliconize run [--board B] [--port P] FILE [ARGS]``: the whole program runs, its
``@siliconize.hardware`` functions (bare, or with a board) on one board design that is compiled, verified, built and
loaded at the first call; cached by content; plain Python with a reason when that is not possible; a verification
mismatch stops the program. All on the simulated board (``--port sim``): no serial port is ever opened."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from siliconize import boards, run
from siliconize import hardware as hardware_function
from siliconize.hardware import HardwareFunction, set_session
from siliconize.host import DesignMismatch
from siliconize.tools import ToolResult

from .helpers import ROOT, ise_unavailable, needs_sim

PROGRAM = '''\
import sys

import siliconize
from siliconize import UInt


@siliconize.hardware
def add(a: UInt[8], b: UInt[8]) -> UInt[9]:
    return a + b


@siliconize.hardware()
def gcd(a: UInt[12], b: UInt[12]) -> UInt[12]:
    if a == 0:
        a = b
    if b == 0:
        b = a
    while a != b:
        if a > b:
            a -= b
        else:
            b -= a
    return a


n = int(input("n: "))                    # not guarded by __main__: the program is run once, not twice
print("args", sys.argv[1:])
print("add", add(n, 5), "gcd", gcd(n * 6, 9 * 6))
sys.exit(3)
'''


@pytest.fixture(autouse=True)
def no_vendor_tool(monkeypatch):
    """The open-source checks only, whatever ISE_IMAGE says (the vendor netlist has its own test, below)."""
    from siliconize.vendors import ise

    monkeypatch.setattr(ise, "available", lambda: "not used by this test")


def cli(prog: Path, *args, stdin="12\n", env=None, board=("--board", "mojo_v3", "--port", "sim"), vendor=False):
    full = {**os.environ, "PYTHONPATH": str(ROOT), **(env or {})}
    if not vendor:
        full["ISE_IMAGE"] = ""
    for k in ("SILICONIZE_BOARD", "SILICONIZE_PORT"):
        if k not in (env or {}):
            full.pop(k, None)
    return subprocess.run([sys.executable, "-m", "siliconize", "run", *board, str(prog), *args], input=stdin,
                          capture_output=True, text=True, cwd=prog.parent, env=full, timeout=300)


@pytest.fixture
def prog(tmp_path):
    p = tmp_path / "prog.py"
    p.write_text(PROGRAM)
    return p


@needs_sim
def test_a_program_with_two_hardware_functions_runs_on_the_simulated_board_and_keeps_its_exit_code(prog):
    r = cli(prog, "x", "--y")
    assert r.returncode == 3, r.stderr
    assert r.stdout == "n: args ['x', '--y']\nadd 17 gcd 18\n"                  # stdin and stdout are the program's
    lines = [ln for ln in r.stderr.splitlines() if ln.startswith("siliconize:")]
    assert lines[0] == "siliconize: compiling add, gcd for mojo_v3"
    assert any(ln.startswith("siliconize: verifying add, gcd") for ln in lines)
    assert lines[-1] == "siliconize: on the simulated board: add, gcd"
    assert r.stderr.count("siliconize: compiling") == 1                        # the program ran once; one build
    key = next((prog.parent / ".siliconize" / "build").iterdir())
    marker = json.loads((key / "verified.json").read_text())
    assert any(c.startswith("IR add") for c in marker["checks"]) and "board simulation" in marker["checks"]


@needs_sim
def test_an_unchanged_program_loads_from_the_cache(prog):
    first = cli(prog)
    second = cli(prog)
    assert first.stdout == second.stdout and second.returncode == 3
    assert "siliconize: verified (cached)" in second.stderr and "verifying" not in second.stderr
    assert "siliconize: verifying" in first.stderr
    assert len(list((prog.parent / ".siliconize" / "build").iterdir())) == 1
    prog.write_text(PROGRAM.replace("a + b", "a + b + 0 * a").replace("UInt[9]", "UInt[10]"))      # changed: new key
    third = cli(prog)
    assert "verifying" in third.stderr and len(list((prog.parent / ".siliconize" / "build").iterdir())) == 2


@pytest.mark.skipif(ise_unavailable() is not None, reason=str(ise_unavailable()))
def test_the_vendor_netlist_simulation_is_one_of_the_checks_when_ise_exists(prog):
    r = cli(prog, vendor=True)
    assert r.returncode == 3 and "vendor netlist simulation not run" not in r.stderr, r.stderr
    key = next((prog.parent / ".siliconize" / "build").iterdir())
    assert "vendor netlist simulation" in json.loads((key / "verified.json").read_text())["checks"]


def test_without_a_board_the_functions_run_as_plain_python_with_the_reason(prog):
    r = cli(prog, board=())
    assert r.returncode == 3 and r.stdout == "n: args []\nadd 17 gcd 18\n"
    assert r.stderr.count("running as plain Python (no board chosen:") == 2
    assert not (prog.parent / ".siliconize").exists()                           # nothing was built


@needs_sim
def test_board_and_port_come_from_the_environment_when_not_given(prog):
    r = cli(prog, board=(), env={"SILICONIZE_BOARD": "mojo_v3", "SILICONIZE_PORT": "sim"})
    assert r.returncode == 3 and "on the simulated board: add, gcd" in r.stderr
    assert r.stdout == "n: args []\nadd 17 gcd 18\n"


@needs_sim
def test_an_explicit_board_in_the_decorator_beats_run_board(tmp_path):
    p = tmp_path / "p.py"
    p.write_text(PROGRAM.replace("@siliconize.hardware\n", '@siliconize.hardware(board="mojo_v3")\n', 1)
                 .replace("sys.exit(3)", "print(add.board, gcd.board)"))
    r = cli(p, board=("--board", "icebreaker", "--port", "sim"))      # add: its own board; gcd: the run's board
    assert r.returncode == 0, r.stderr
    assert r.stdout.splitlines()[-1] == "mojo_v3 icebreaker"
    assert "siliconize: on the simulated board: add" in r.stderr and "siliconize: on the simulated board: gcd" in r.stderr   # one design per board


def test_a_missing_file_is_an_error():
    r = subprocess.run([sys.executable, "-m", "siliconize", "run", "nope.py"], capture_output=True, text=True,
                       env={**os.environ, "PYTHONPATH": str(ROOT)}, cwd=ROOT)
    assert r.returncode == 2 and "no such file" in r.stderr


# -- in process: what the run does when something goes wrong ------------------------------------------------------

@pytest.fixture
def session(tmp_path):
    s = run.Session("mojo_v3", "sim", tmp_path)
    set_session(s)
    yield s
    s.close()
    set_session(None)


def load(tmp_path, text, name):
    """The functions of `text` as the program's own module (decorated while the session is installed)."""
    import importlib.util

    path = tmp_path / f"{name}.py"
    path.write_text(text)
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@needs_sim
def test_a_function_registered_later_rebuilds_the_board_design_with_a_notice(tmp_path, session, capfd):
    first = load(tmp_path, PROGRAM.split("n = int")[0], "first")
    assert first.add(200, 100) == 300
    assert isinstance(first.add.device.link.bundle, run.bundle.Bundle) and first.add.device.link.bundle.names == ["add", "gcd"]
    late = load(tmp_path, "import siliconize\nfrom siliconize import UInt\n\n\n@siliconize.hardware\n"
                "def mul(a: UInt[6], b: UInt[6]) -> UInt[12]:\n    return a * b\n", "late")
    assert late.mul(7, 9) == 63
    err = capfd.readouterr().err
    assert "mul was registered after the board design was built: rebuilding with it" in err
    assert "on the simulated board: add, gcd, mul" in err
    assert first.add(1, 2) == 3 and first.gcd(12, 18) == 6                       # the earlier ones moved to the new design
    assert first.add.device.link.bundle.names == ["add", "gcd", "mul"]


@needs_sim
def test_one_hardware_function_is_the_ordinary_single_function_design(tmp_path, session):
    one = load(tmp_path, "import siliconize\nfrom siliconize import UInt\n\n\n@siliconize.hardware\n"
               "def add(a: UInt[8], b: UInt[8]) -> UInt[9]:\n    return a + b\n", "one")
    assert one.add(1, 2) == 3
    assert type(one.add.device).__name__ == "FpgaDevice" and "functions" not in one.add.device.layout


def test_functions_the_compiler_refuses_run_as_python_and_the_rest_go_to_the_board(tmp_path, session, capfd):
    mod = load(tmp_path, "import siliconize\nfrom siliconize import Stream, UInt\n\n\n@siliconize.hardware\n"
               "def s(xs: Stream[UInt[8]]) -> Stream[UInt[8]]:\n    for x in xs:\n        yield x\n\n\n@siliconize.hardware\n"
               "def five() -> UInt[4]:\n    return 5\n\n\n@siliconize.hardware\ndef fine(a: UInt[4]) -> UInt[5]:\n"
               "    return a + 1\n\n\n@siliconize.hardware\ndef weird(a: UInt[4]) -> UInt[4]:\n    return int(str(a))\n", "mixed")
    assert mod.five() == 5 and mod.fine(3) == 4 and mod.s([1, 2]) == [1, 2] and mod.weird(7) == 7
    err = capfd.readouterr().err
    assert "weird: running as plain Python" in err and "s: running as plain Python" not in err
    assert mod.weird.device is None
    # a stream and functions of numbers (one with no parameters) share one board design, in the link's stream mode
    assert mod.s.device is not None and mod.five.device is not None and mod.fine.device is not None
    assert mod.s.device.link.bundle.names == ["s", "five", "fine"] and mod.s.device.link.bundle.graph.is_stream


@needs_sim
def test_one_stream_function_is_the_ordinary_stream_design(tmp_path, session):
    one = load(tmp_path, "import siliconize\nfrom siliconize import Stream, UInt\n\n\n@siliconize.hardware\n"
               "def s(xs: Stream[UInt[8]]) -> Stream[UInt[8]]:\n    for x in xs:\n        yield x + 1\n", "onestream")
    assert one.s([1, 2, 254]) == [2, 3, 255] and type(one.s.device).__name__ == "FpgaDevice"
    assert one.s.device.layout["stream"] and "functions" not in one.s.device.layout


@needs_sim
def test_a_verification_mismatch_stops_the_program_instead_of_answering(tmp_path, session, monkeypatch):
    def broken(*a, **k):
        return ToolResult(False, "verilator", "MISMATCH #3 res: got 1 expected 2\nFAIL: 1 mismatches", "FAIL: 1 mismatches")

    monkeypatch.setattr(run.steps, "run_simulation", broken)
    mod = load(tmp_path, PROGRAM.split("n = int")[0], "broken")
    with pytest.raises(SystemExit) as exc:
        mod.add(1, 2)
    assert "RTL simulation disagrees with Python" in str(exc.value) and exc.value.code != 0
    assert not (tmp_path / ".siliconize" / "build").exists() or not list((tmp_path / ".siliconize/build").glob("*/verified.json"))


def test_a_missing_tool_is_a_reason_not_a_failure(tmp_path, session, monkeypatch, capfd):
    monkeypatch.setattr(run.steps, "run_simulation", lambda *a, **k: ToolResult(False, "none", "", "no simulator found"))
    mod = load(tmp_path, PROGRAM.split("n = int")[0], "nosim")
    assert mod.add(1, 2) == 3 and mod.add.device is None
    assert "RTL simulation not possible: no simulator found" in capfd.readouterr().err


def test_no_board_found_is_said_before_any_checking_and_the_functions_run_as_python(tmp_path, monkeypatch, capfd):
    monkeypatch.setattr(run, "find_port_list", lambda board, port: ([], "no serial port with USB id 03eb:2404 found"))
    s = run.Session("mojo_v3", None, tmp_path)
    set_session(s)
    try:
        mod = load(tmp_path, PROGRAM.split("n = int")[0], "noboard")
        assert mod.add(2, 3) == 5 and mod.gcd(12, 18) == 6 and mod.add.device is None
    finally:
        set_session(None)
    err = capfd.readouterr().err
    assert "add: running as plain Python (no serial port with USB id 03eb:2404 found)" in err and "verifying" not in err
    assert not (tmp_path / ".siliconize").exists()


@needs_sim
def test_a_board_that_already_holds_the_bundle_is_not_loaded_again(tmp_path, monkeypatch, capfd):
    """Real port path (faked): the board identifies as this very design: no build, no load."""
    calls = []
    real_open = run.device.open_design
    monkeypatch.setattr(run, "find_port_list", lambda board, port: (["/dev/ttyFAKE"], None))
    monkeypatch.setattr(run.device, "open_design", lambda design, port, **k: (calls.append(("open", port)), real_open(design, "sim"))[1])
    monkeypatch.setattr(boards, "load_bitstream", lambda *a, **k: calls.append(("load",)))
    monkeypatch.setattr(run.Session, "build_bitstream", lambda *a: calls.append(("build",)))
    s = run.Session("mojo_v3", None, tmp_path)
    set_session(s)
    try:
        mod = load(tmp_path, PROGRAM.split("n = int")[0], "held")
        assert mod.add(2, 3) == 5
        assert calls == [("open", "/dev/ttyFAKE")]
    finally:
        s.close()
        set_session(None)


@needs_sim
def test_a_board_holding_something_else_gets_the_bitstream_into_its_ram_never_the_flash(tmp_path, monkeypatch, capfd):
    calls = []
    real_open = run.device.open_design

    def opener(design, port, **k):
        calls.append(("open", port))
        if calls.count(("open", port)) == 1:
            raise DesignMismatch("the board holds another design")
        return real_open(design, "sim")

    monkeypatch.setattr(run, "find_port_list", lambda board, port: (["/dev/ttyFAKE"], None))
    monkeypatch.setattr(run.device, "open_design", opener)
    monkeypatch.setattr(boards, "load_bitstream", lambda board, bit, port, flash=False, **k: calls.append(("load", str(bit), port, flash)))
    monkeypatch.setattr(run.Session, "build_bitstream", lambda self, out, board, files: Path("built.bin"))
    s = run.Session("mojo_v3", None, tmp_path)
    set_session(s)
    try:
        mod = load(tmp_path, PROGRAM.split("n = int")[0], "other")
        assert mod.add(2, 3) == 5
        assert calls == [("open", "/dev/ttyFAKE"), ("load", "built.bin", "/dev/ttyFAKE", False), ("open", "/dev/ttyFAKE")]
        assert "loading into the RAM of the FPGA on /dev/ttyFAKE" in capfd.readouterr().err
    finally:
        s.close()
        set_session(None)


@needs_sim
def test_a_bitstream_built_elsewhere_is_loaded_instead_of_a_build(tmp_path, monkeypatch, capfd):
    """--bitstream: no build here (no vendor tools needed), the given file goes into RAM, the identity is checked."""
    calls = []
    real_open = run.device.open_design

    def opener(design, port, **k):
        calls.append(("open", port))
        if calls.count(("open", port)) == 1:
            raise DesignMismatch("the board holds another design")
        return real_open(design, "sim")

    bit = tmp_path / "elsewhere.bin"
    bit.write_bytes(b"\0")
    monkeypatch.setattr(run, "find_port_list", lambda board, port: (["/dev/ttyFAKE"], None))
    monkeypatch.setattr(run.device, "open_design", opener)
    monkeypatch.setattr(boards, "load_bitstream", lambda board, b, port, flash=False, **k: calls.append(("load", Path(b).name, flash)))
    monkeypatch.setattr(run.Session, "build_bitstream", lambda *a: calls.append(("build",)))
    s = run.Session("mojo_v3", None, tmp_path, bit)
    set_session(s)
    try:
        mod = load(tmp_path, PROGRAM.split("n = int")[0], "given")
        assert mod.add(2, 3) == 5
        assert calls == [("open", "/dev/ttyFAKE"), ("load", "elsewhere.bin", False), ("open", "/dev/ttyFAKE")]
        assert "loading the bitstream elsewhere.bin" in capfd.readouterr().err
    finally:
        s.close()
        set_session(None)


def test_a_missing_bitstream_file_is_an_error(tmp_path):
    prog = tmp_path / "p.py"
    prog.write_text("print('never')\n")
    assert run.main(["--board", "mojo_v3", "--bitstream", str(tmp_path / "nope.bin"), str(prog)]) == 2


def test_what_a_board_needs_to_run_a_program():
    from siliconize import doctor

    assert doctor.board_needs("mojo_v3") == ["boardLink", "vendor.ise"]
    assert doctor.board_needs("mojo_v3", build=False) == ["boardLink"]
    assert doctor.board_needs("icebreaker") == ["boardLink", "boardLoad", "bitstream.ice40"]
    ids = {f.id for f in doctor.FEATURES}
    assert all(set(doctor.board_needs(n)) <= ids for n in boards.names())


def test_the_decorator_works_bare_called_and_with_a_board(monkeypatch):
    def f(a: int) -> int:
        return a

    monkeypatch.delenv("SILICONIZE_BOARD", raising=False)
    assert isinstance(hardware_function(f), HardwareFunction) and hardware_function(f).board is None
    assert hardware_function()(f).board is None and hardware_function(board="mojo_v3")(f).board == "mojo_v3"
    assert hardware_function("mojo_v3")(f).board == "mojo_v3"
    monkeypatch.setenv("SILICONIZE_BOARD", "icebreaker")
    assert hardware_function(f).board == "icebreaker" and hardware_function(board="mojo_v3")(f).board == "mojo_v3"
    with pytest.raises(ValueError, match="unknown board"):
        hardware_function(board="nope")(f)
    assert "icebreaker" in boards.names()
