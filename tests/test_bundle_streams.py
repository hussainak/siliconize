# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""M16.2: stream designs in a bundle.  A bundle with a stream is a stream design on the link (every frame one transfer,
the function select in the frame, one stream at a time); a call of a function of numbers is a stream of one element.
Python = RTL simulation = the simulated board (UART wrapper included) for every function; vendor netlist with
`-m hardware`.  Pin designs stay refused (tests/test_bundle.py)."""

from __future__ import annotations

import pytest

from siliconize import boards, bundle, device, steps
from siliconize.boards import protocol

from .helpers import HERE, ise_unavailable, needs_sim

SOURCE = HERE / "stream_bundle_programs.py"
BOARD = "mojo_v3"
ALL = ("running_sum", "rle_decode", "evens", "add", "gcd")


def members(*names):
    return [bundle.compile_member(SOURCE, n, BOARD) for n in names]


def test_the_layout_is_a_stream_design_with_the_functions_listed():
    b = bundle.design_of(members(*ALL), BOARD)
    lay = b.layout()
    assert lay["stream"] and [f["name"] for f in lay["functions"]] == list(ALL)
    assert [bool(f.get("stream")) for f in lay["functions"]] == [True, True, True, False, False]
    assert [f["name"] for f in lay["inputs"]] == ["fn", "pay"] and lay["inputs"][0]["width"] == 3
    assert lay["in_end"] == lay["inputs"][0]["width"] + lay["inputs"][1]["width"]
    ident, _ = protocol.parse_id(b"\x81" + protocol.id_record(lay, 0, 0) + b"P")
    assert [f["name"] for f in ident["functions"]] == list(ALL)
    for m, f in zip(b.members, lay["functions"]):         # each function's hash is what it has compiled alone for the board
        assert f["design_hash"] == m.design_hash


def test_a_bundle_of_numbers_only_is_not_in_stream_mode():
    b = bundle.design_of(members("add", "gcd"), BOARD)
    assert not b.graph.is_stream and "stream" not in b.layout() and "busy" not in b.verilog.split("module bundle")[1]


@needs_sim
@pytest.mark.parametrize("names", [("running_sum", "evens"), ("add", "gcd", "running_sum"), ALL])
def test_lint_rtl_and_board_simulation_equal_python(names, tmp_path):
    b = bundle.design_of(members(*names), BOARD)
    gen, board, files = b.write(tmp_path, 40, 1)
    assert steps.run_lint(tmp_path, gen.design, "bundle").ok
    r = steps.run_simulation(tmp_path, gen.design, gen.tb, "bundle")       # streams of every function, interleaved, random stalls
    assert r.ok, r.output[-800:]
    r = steps.run_board_simulation(tmp_path, gen.design, files, boards.get(BOARD))
    assert r.ok, r.output[-800:]


@needs_sim
def test_each_function_equals_python_on_the_simulated_board():
    b = bundle.design_of(members(*ALL), BOARD)
    devs = device.open_design(b, "sim")
    try:
        assert devs["running_sum"].stream([1, 2, 3, -4]) == [1, 3, 6, 2]
        assert devs["rle_decode"].stream([(7, 3), (9, 0), (1, 2)]) == [7, 7, 7, 1, 1]     # 5 outputs for 3 inputs
        assert devs["evens"].stream(list(range(10))) == [0, 2, 4, 6, 8] and devs["evens"].stream([]) == []
        assert devs["add"].call(200, 100) == 300 and devs["gcd"].call(84, 36) == 12
        assert devs["add"].call_many([(1, 2), (3, 4)]) == [3, 7]
        for name, d in devs.items():                      # Python = board, the golden vectors / streams of every function
            assert device.check_against_python(d, 50) > 0, name
        assert devs["add"].link.board.stats.retries == 0
    finally:
        for d in devs.values():
            d.close()


@needs_sim
def test_the_command_line_builds_the_bundle_and_the_host_checks_it_on_the_simulated_board(tmp_path, capsys):
    from siliconize.cli import main
    from siliconize.host import main as host_main

    out = tmp_path / "out"
    assert main([str(SOURCE), "--bundle", "--board", BOARD, "-o", str(out), "--sim", "--quick", "--vectors", "40"]) == 0
    text = capsys.readouterr().out
    assert "bundled" in text and "golden streams" in text and "stream frames" in text
    assert "simulation (verilator): PASS" in text and "board simulation (verilator" in text and "PASS: all" in text
    assert host_main([str(out / "bundle_board.json"), "--port", "sim", "--source", str(SOURCE)]) == 0
    text = capsys.readouterr().out
    assert "functions running_sum, rle_decode, evens, add, gcd" in text and "matches the layout" in text
    assert "streams from the FPGA matched Python" in text and "0 link retries" in text


@pytest.mark.skipif(ise_unavailable() is not None, reason=str(ise_unavailable()))
def test_the_vendor_netlist_of_the_bundle_with_streams_computes_what_python_does(ise_dir):
    """XST's circuit of both stream cores, a function of numbers with a loop and the bundle's own logic."""
    from siliconize.vendors import ise

    b = bundle.design_of(members("running_sum", "rle_decode", "add", "gcd"), BOARD)
    gen, _, _ = b.write(ise_dir, 30, 1)
    result = ise.netlist_check(ise_dir, gen.design, "bundle", gen.tb)
    assert result.ok, result.summary
