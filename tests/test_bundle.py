# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""M15.1: bundled designs. Several hardware functions in ONE board design: one core per function, the function
select in the call frame, one design hash, an identity record that lists the functions. Python = IR = RTL
simulation = the simulated board (UART wrapper included) for each function of the bundle."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from siliconize import boards, bundle, device, steps
from siliconize.boards import bridge, protocol
from siliconize.board_design import compile_board_design
from siliconize.host import Board, DesignMismatch

from .helpers import needs_sim

PROGRAM = '''
from siliconize import Array, SInt, UInt


def add(a: UInt[8], b: UInt[8]) -> UInt[9]:             # pipelined, narrow
    return a + b


def gcd(a: UInt[12], b: UInt[12]) -> UInt[12]:          # a loop: a small state machine, wider, slower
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


def dot(x: Array[SInt[6], 3], y: Array[SInt[6], 3]) -> SInt[14]:      # arrays: one field per element
    return x[0] * y[0] + x[1] * y[1] + x[2] * y[2]
'''
BOARD = "mojo_v3"


@pytest.fixture(scope="module")
def prog(tmp_path_factory):
    path = tmp_path_factory.mktemp("bundle") / "prog.py"
    path.write_text(PROGRAM)
    return path


def members(prog, *names):
    return [bundle.compile_member(prog, n, BOARD) for n in names]


def test_the_bundle_has_one_hash_and_lists_each_function_with_its_own(prog):
    ms = members(prog, "add", "gcd")
    b = bundle.design_of(ms, BOARD)
    assert isinstance(b, bundle.Bundle) and b.names == ["add", "gcd"]
    lay = b.layout()
    # the frame: the select, then the widest arguments; the result is padded to the widest result
    assert [f["name"] for f in lay["inputs"]] == ["fn", "pay"] and lay["inputs"][0]["width"] == 1
    assert lay["inputs"][1]["width"] == 24 and lay["outputs"][0]["width"] == 12
    assert [f["name"] for f in lay["functions"]] == ["add", "gcd"]
    for m, f in zip(ms, lay["functions"]):
        graph, _, built = compile_board_design(prog, m.name, BOARD)      # the function compiled alone, as the CLI does
        assert f["design_hash"] == m.design_hash == bridge.layout(graph, boards.get(BOARD), None, built)["design_hash"]
    assert lay["design_hash"] not in {f["design_hash"] for f in lay["functions"]}
    assert len({f["design_hash"] for f in lay["functions"]}) == 2


def test_the_identity_record_lists_the_functions_and_a_single_design_has_none(prog):
    b = bundle.design_of(members(prog, "add", "gcd", "dot"), BOARD)
    lay = b.layout()
    ident, end = protocol.parse_id(b"\x81" + protocol.id_record(lay, 0, 0) + b"P")
    assert ident["top"] == "bundle" and ident["design_hash"] == lay["design_hash"]
    assert [(f["name"], f["design_hash"]) for f in ident["functions"]] == [(f["name"], f["design_hash"]) for f in lay["functions"]]
    assert protocol.holds(ident, lay["functions"][2]["design_hash"]) and protocol.holds(ident, lay["design_hash"])
    assert not protocol.holds(ident, "0" * 16)
    for cut in range(1, len(protocol.id_record(lay))):                 # incomplete or damaged: never a record
        assert protocol.parse_id(protocol.id_record(lay)[:cut]) == (None, 0)
    single = bundle.design_of(members(prog, "add"), BOARD)
    assert isinstance(single, bundle.Single) and "functions" not in single.layout()
    ident, _ = protocol.parse_id(protocol.id_record(single.layout()))
    assert ident["functions"] == [] and ident["top"] == "add"


def test_refusals_name_the_function_and_the_reason(tmp_path):
    src = tmp_path / "bad.py"
    src.write_text("from siliconize import Stream, UInt\n\n\ndef run(xs: Stream[UInt[8]]) -> Stream[UInt[8]]:\n"
                   "    for x in xs:\n        yield x\n\n\ndef add(a: UInt[8], b: UInt[8]) -> UInt[9]:\n    return a + b\n\n\n"
                   "def five() -> UInt[4]:\n    return 5\n")
    with pytest.raises(bundle.BundleError, match="run: a stream design.*cannot go on the shared board design"):
        bundle.compile_member(src, "run", BOARD)
    with pytest.raises(bundle.BundleError, match="five: a hardware function needs inputs"):
        bundle.compile_member(src, "five", BOARD)
    other = tmp_path / "other.py"
    other.write_text("from siliconize import UInt\n\n\ndef add(a: UInt[4], b: UInt[4]) -> UInt[5]:\n    return a + b\n")
    with pytest.raises(bundle.BundleError, match="two hardware functions are called 'add'"):
        bundle.design_of([bundle.compile_member(src, "add", BOARD), bundle.compile_member(other, "add", BOARD)], BOARD)


@needs_sim
def test_rtl_and_board_level_simulation_of_the_bundle_pass(prog, tmp_path):
    b = bundle.design_of(members(prog, "add", "gcd", "dot"), BOARD)
    gen, board, files = b.write(tmp_path, 120, 1)
    assert steps.run_lint(tmp_path, gen.design, "bundle").ok                      # verilator -Wall: clean
    r = steps.run_simulation(tmp_path, gen.design, gen.tb, "bundle")             # calls of all three, interleaved
    assert r.ok, r.output[-800:]
    r = steps.run_board_simulation(tmp_path, gen.design, files, boards.get(BOARD))
    assert r.ok, r.output[-800:]


@needs_sim
def test_each_function_of_the_bundle_equals_python_on_the_simulated_board(prog):
    b = bundle.design_of(members(prog, "add", "gcd", "dot"), BOARD)
    devs = device.open_design(b, "sim")
    try:
        assert set(devs) == {"add", "gcd", "dot"}
        assert devs["add"].call(200, 100) == 300 and devs["gcd"].call(84, 36) == 12
        assert devs["dot"].call(1, -2, 3, 4, 5, -6) == 1 * 4 - 10 - 18
        for name in devs:                                    # Python = board, golden vectors of every function
            assert device.check_against_python(devs[name], 150) > 0
        # python = IR = RTL for the same functions on their own
        for m in b.members:
            assert device.check_against_python(device.IRDevice(m.graph, m.fn, m.source), 100) > 0
    finally:
        for d in devs.values():
            d.close()


@needs_sim
def test_results_leave_in_call_order_whatever_the_latency_of_each_core(prog):
    """A loop design (many cycles) between pipelined calls: the order of the calls is the order of the results."""
    b = bundle.design_of(members(prog, "add", "gcd"), BOARD)
    devs = device.open_design(b, "sim")
    try:
        link = devs["add"].link
        calls, want = [], []
        for i in range(40):
            if i % 3 == 1:
                a, c = 4000 - i * 37, 3 + i * 11
                calls.append((1, a | c << 12))
                from math import gcd
                want.append((gcd(a, c),))
            else:
                calls.append((0, (i * 5 % 256) | (255 - i) << 8))
                want.append((i * 5 % 256 + 255 - i,))
        assert link.board.call_many(calls) == want
    finally:
        for d in devs.values():
            d.close()


@needs_sim
def test_a_board_holding_a_bundle_is_not_a_single_function_design(prog):
    """The identity check says what the board holds: the bundle, and which functions are in it."""
    b = bundle.design_of(members(prog, "add", "gcd"), BOARD)
    devs = device.open_design(b, "sim")
    try:
        ident = devs["add"].link.board.identity
        assert [f["name"] for f in ident["functions"]] == ["add", "gcd"]
        assert protocol.holds(ident, b.members[1].design_hash)
        lay = bundle.design_of(members(prog, "add"), BOARD).layout()
        board = SimpleNamespace(lay=lay, protocol=protocol.PROTOCOL)       # what Board.check_identity reads
        with pytest.raises(DesignMismatch, match="the board holds the bundle `bundle`.*of add, gcd"):
            Board.check_identity(board, ident)
    finally:
        for d in devs.values():
            d.close()


@needs_sim
def test_the_command_line_builds_a_bundle_and_the_host_checks_it_on_the_simulated_board(tmp_path, capsys):
    from siliconize.cli import main
    from siliconize.host import main as host_main

    from .helpers import HERE

    out = tmp_path / "out"
    assert main([str(HERE / "bundle_programs.py"), "--bundle", "--board", BOARD, "-o", str(out), "--sim", "--quick"]) == 0
    text = capsys.readouterr().out
    assert "bundled" in text and "add(a: UInt[8], b: UInt[8])" in text and "gcd(a: UInt[12], b: UInt[12])" in text
    assert "PASS: all 2000 vectors" in text and "board simulation (verilator" in text and "PASS: all 256 UART" in text
    assert host_main([str(out / "bundle_board.json"), "--port", "sim", "--source", str(HERE / "bundle_programs.py"),
                      "--limit", "300"]) == 0
    text = capsys.readouterr().out
    assert "functions add, gcd" in text and "matches the layout" in text and "PASS: 300/300" in text
    assert main([str(HERE / "programs.py"), "--bundle", "--board", BOARD, "-o", str(out)]) == 1     # fewer than two


def test_the_vendor_netlist_of_the_bundle_computes_what_python_does(prog, ise_dir):
    """XST's circuit of the whole bundle (both cores and the order queue) matches Python."""
    from siliconize.vendors import ise

    if (reason := ise.available()) is not None:
        pytest.skip(reason)
    b = bundle.design_of(members(prog, "add", "gcd"), BOARD)
    gen, _, _ = b.write(ise_dir, 60, 1)
    result = ise.netlist_check(ise_dir, gen.design, "bundle", gen.tb)
    assert result.ok, result.summary
