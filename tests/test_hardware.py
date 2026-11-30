# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""@siliconize.hardware (on the simulated board and with mocks: no serial port is ever opened) and the VCD dump."""

import importlib.util
import re
import sys
from types import SimpleNamespace

import pytest

import siliconize
import siliconize.device
from siliconize import boards, tools
from siliconize.host import DesignMismatch

from .helpers import EXAMPLES, HERE, needs_sim

ADD = '''
import siliconize
from siliconize import UInt

@siliconize.hardware(board="mojo_v3", port={port!r})
def add(a: UInt[8], b: UInt[8]) -> UInt[9]:
    return a + b
'''
STALL_ADD = (HERE / "stall_add.v").read_text()


def load(tmp_path, port="sim", text=ADD, name="hw_add"):
    path = tmp_path / f"{name}.py"
    path.write_text(text.format(port=port))
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod.add


def ports(*ids):
    return [SimpleNamespace(device=f"/dev/tty{i}", vid=v, pid=p) for i, (v, p) in enumerate(ids)]


@pytest.fixture
def usb(monkeypatch):
    """list_ports.comports() returns what the test sets: no real port is listed or opened."""
    from serial.tools import list_ports

    found = []
    monkeypatch.setattr(list_ports, "comports", lambda *a, **k: found)
    return found


# -- the decorator ---------------------------------------------------------------------

@needs_sim
def test_hardware_on_the_simulated_board(tmp_path, capsys):
    add = load(tmp_path)
    assert add.device is None                                   # lazy: nothing opened yet
    try:
        assert add(200, 100) == add.python(200, 100) == 300
        assert add.device is not None and add.device.target == "fpga"
        pairs = [(1, 2), (255, 255), (0, 0), (17, 200)]
        assert add.call_many(pairs) == [add.python(*p) for p in pairs]
        assert add.__name__ == "add"
        assert capsys.readouterr().err == ""                    # on the FPGA path: no notice
    finally:
        add.close()
    assert add.device is None


def test_fallback_notice_once_without_a_board(tmp_path, usb, capsys):
    usb.extend(ports((0x0403, 0x6010)))                         # an unrelated adapter: must not be tried
    add = load(tmp_path, port=None, name="hw_add_nobd")
    assert add(3, 4) == 7 and add(5, 6) == 11 and add.call_many([(1, 1)]) == [2]
    err = capsys.readouterr().err
    assert err.count("\n") == 1                                 # one line, once per function
    assert "add" in err and "plain Python" in err and "29dd:8001" in err and "no serial port" in err
    assert add.device is None and add.reason


def test_fallback_reason_for_a_foreign_design(tmp_path, usb, capsys, monkeypatch):
    """A board that answers with another design's hash: refused with the reason, Python runs."""
    usb.extend(ports((0x29DD, 0x8001)))

    def refuse(*a, **k):
        raise DesignMismatch("board holds another design (design_hash differs)")

    monkeypatch.setattr(siliconize.device, "open", refuse)
    add = load(tmp_path, port=None, name="hw_add_other")
    assert add(1, 2) == 3
    err = capsys.readouterr().err
    assert err.count("\n") == 1 and "holds another design" in err and "/dev/tty0" in err


@needs_sim
def test_foreign_design_on_the_simulated_board(tmp_path, capsys, monkeypatch):
    """The real identity check: the simulated board runs different logic than the source compiles to."""
    from siliconize import host

    real = host.open_board
    monkeypatch.setattr(host, "open_board", lambda port, lay, graph=None, verilog=None, **kw:
                        real(port, lay, graph=graph, verilog=STALL_ADD, **kw))
    add = load(tmp_path, name="hw_add_stale")
    assert add(200, 100) == 300 and add.device is None
    assert "holds another design" in capsys.readouterr().err


def test_tools_missing_reason(tmp_path, capsys, monkeypatch):
    def missing(*a, **k):
        raise RuntimeError("Verilator not found (`pip install verilator`)")

    monkeypatch.setattr(siliconize.device, "open", missing)
    add = load(tmp_path, name="hw_add_tools")
    assert add(1, 1) == 2
    assert "tool is missing" in capsys.readouterr().err


def test_discovery_is_filtered_by_usb_id(usb):
    usb.extend(ports((0x0403, 0x6010), (0x29DD, 0x8001), (0x1A86, 0x7523), (0x0403, 0x6015), (0x29DD, 0x8001)))
    assert boards.find_ports("mojo_v3") == ["/dev/tty1", "/dev/tty4"]
    assert boards.find_ports("icebreaker") == ["/dev/tty0"]
    assert boards.find_ports("ulx3s_25f") == ["/dev/tty3"]
    assert boards.find_ports("max1000") == ["/dev/tty0"]


def test_discovery_tries_each_candidate_port(tmp_path, usb, monkeypatch):
    usb.extend(ports((0x29DD, 0x8001), (0x0403, 0x6010), (0x29DD, 0x8001)))
    seen = []

    def fake_open(source, top, target, port, board, bitstream):
        seen.append(port)
        if port == "/dev/tty2":
            return SimpleNamespace(call=lambda *a: 42, call_many=lambda l: [42] * len(l), close=lambda: None)
        raise DesignMismatch("other design")

    monkeypatch.setattr(siliconize.device, "open", fake_open)
    add = load(tmp_path, port=None, name="hw_add_disc")
    assert add(1, 2) == 42 and seen == ["/dev/tty0", "/dev/tty2"]


def test_explicit_port_skips_discovery(tmp_path, usb, monkeypatch):
    seen = []
    monkeypatch.setattr(siliconize.device, "open", lambda *a, **k: seen.append(k["port"]) or (_ for _ in ()).throw(OSError("busy")))
    add = load(tmp_path, port="/dev/ttyX", name="hw_add_exp")
    assert add(1, 2) == 3 and seen == ["/dev/ttyX"]


def test_usb_ids_table():
    ids = {n: boards.get(n).usb_ids for n in boards.names()}
    assert ids["mojo_v3"] == ((0x29DD, 0x8001),)
    assert all(ids[n] for n in ids)                             # every catalog board has ids to search for


@needs_sim
def test_stream_design_on_the_simulated_board(tmp_path, capsys):
    text = (EXAMPLES / "fir.py").read_text().replace("def fir(", 'import siliconize\n\n\n@siliconize.hardware(board="mojo_v3", port="sim")\ndef fir(')
    path = tmp_path / "hw_fir.py"
    path.write_text(text)
    spec = importlib.util.spec_from_file_location("hw_fir", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["hw_fir"] = mod
    spec.loader.exec_module(mod)
    xs = [0.5, 0.25, -0.5, 0.0, 0.125]
    raw = [int(x * 2 ** 15) for x in xs]                        # raw Q1.15 integers, as the Device API takes them
    with siliconize.device.open(path, "fir", target="python") as py:
        want = py.stream(raw)
    try:
        assert mod.fir(raw) == want and mod.fir.device is not None
        assert capsys.readouterr().err == ""
    finally:
        mod.fir.close()


# -- VCD ---------------------------------------------------------------------------------

def parse_vcd(path):
    """(signal names, number of timestamps, last time) of a VCD file."""
    names, times = [], []
    for line in path.read_text().splitlines():
        m = re.match(r"\s*\$var\s+\S+\s+\d+\s+\S+\s+(\S+)", line)
        if m:
            names.append(m.group(1))
        elif line.startswith("#"):
            times.append(int(line[1:]))
    return names, len(times), (times[-1] if times else 0)


SIMULATORS = [pytest.param("verilator", marks=needs_sim),
              pytest.param("iverilog", marks=pytest.mark.skipif(tools.find_iverilog() is None, reason="no Icarus"))]


@pytest.mark.parametrize("simulator", SIMULATORS)
def test_vcd_from_both_simulators(tmp_path, simulator):
    from siliconize.api import CompiledFunction
    from siliconize.frontend import compile_file

    graph, compiler = compile_file(EXAMPLES / "add.py")
    cf = CompiledFunction(graph, compiler, EXAMPLES / "add.py")
    r = cf.simulate(tmp_path, simulator, vcd=True, vectors=100)
    assert r.ok and r.vcd == tmp_path / "add.vcd" and r.vcd.stat().st_size > 0
    names, n_times, last = parse_vcd(r.vcd)
    assert {"a", "b", "result", "clk", "out_valid"} <= set(names) and n_times > 100 and last > 0
    # the generated files are the plain ones: the dump lives in a copy of the testbench
    assert "$dump" not in (tmp_path / "tb_add.v").read_text() and "$dump" not in (tmp_path / "add.v").read_text()
    assert "$dumpvars" in (tmp_path / "tb_add_vcd.v").read_text()


@pytest.mark.parametrize("simulator", SIMULATORS)
def test_no_vcd_unless_asked(tmp_path, simulator):
    from siliconize.api import CompiledFunction
    from siliconize.frontend import compile_file

    graph, compiler = compile_file(EXAMPLES / "add.py")
    r = CompiledFunction(graph, compiler, EXAMPLES / "add.py").simulate(tmp_path, simulator, vectors=20)
    assert r.ok and r.vcd is None and not list(tmp_path.glob("*.vcd"))


@pytest.mark.parametrize("simulator", SIMULATORS)
def test_vcd_covers_the_failing_vector(tmp_path, simulator):
    """A design that is wrong for some inputs: the run fails and the dump holds the whole run, up to the end."""
    from siliconize.api import CompiledFunction
    from siliconize.frontend import compile_file

    graph, compiler = compile_file(EXAMPLES / "add.py")
    cf = CompiledFunction(graph, compiler, EXAMPLES / "add.py")
    files = cf.write(tmp_path, vectors=200)
    files["design"].write_text(files["design"].read_text().replace("+", "-", 1))
    r = tools.simulate(tmp_path, files["design"].name, files["testbench"].name, "add", simulator, vcd=True)
    assert not r.ok and "MISMATCH" in r.output and r.vcd
    names, n_times, _ = parse_vcd(r.vcd)
    assert "exp_result" in names and "result" in names
    first_bad = int(re.search(r"MISMATCH #(\d+)", r.output).group(1))
    assert n_times > first_bad                                  # the dump runs past the first failing vector


@pytest.mark.parametrize("simulator", SIMULATORS)
def test_vcd_size_is_bounded(tmp_path, simulator, monkeypatch):
    from siliconize.api import CompiledFunction
    from siliconize.frontend import compile_file

    monkeypatch.setattr(tools, "VCD_LIMIT", 50_000)
    graph, compiler = compile_file(EXAMPLES / "add.py")
    r = CompiledFunction(graph, compiler, EXAMPLES / "add.py").simulate(tmp_path, simulator, vcd=True, vectors=5000)
    assert r.vcd and r.vcd.stat().st_size <= 50_000 and "cut" in r.summary
    assert parse_vcd(r.vcd)[0] and parse_vcd(r.vcd)[1] > 0


def test_cli_vcd(tmp_path, capsys):
    from siliconize.cli import main

    assert main([str(EXAMPLES / "add.py"), "-o", str(tmp_path), "--sim", "--vcd", "--vectors", "50"]) == 0
    assert (tmp_path / "add.vcd").exists() and "waveforms:" in capsys.readouterr().out
