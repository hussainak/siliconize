# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""M16.2: functions without parameters.  The call frame carries no arguments (one padding byte on the link: the frame
format and protocol 5 are unchanged); the answer is computed on every call.  Python = IR = RTL simulation = the simulated
board (UART wrapper included), alone and in a bundle; the vendor netlist is checked with `-m hardware`."""

from __future__ import annotations

import pytest

from siliconize import boards, bundle, device, steps
from siliconize.boards import bridge
from siliconize.board_design import compile_board_design
from siliconize.frontend import compile_file

from .helpers import HERE, ise_unavailable, needs_sim

SOURCE = HERE / "noparam_programs.py"
BOARD = "mojo_v3"
ANSWERS = {"answer": 42, "collatz27": 111}


def test_the_frame_has_no_fields_and_one_padding_byte():
    graph, _, built = compile_board_design(SOURCE, "answer", BOARD)
    lay = bridge.layout(graph, boards.get(BOARD), None, built)
    assert lay["inputs"] == [] and lay["in_bytes"] == 1 and lay["outputs"][0]["width"] == 8
    assert "{8'd0, }" not in bridge.emit_wrapper(graph, boards.get(BOARD), design_verilog=built)


@pytest.mark.parametrize("top", ANSWERS)
def test_python_equals_ir(top):
    graph, compiler = compile_file(SOURCE, top)
    assert graph.interpret() == getattr(compiler.module, top)() == ANSWERS[top]


@needs_sim
@pytest.mark.parametrize("top", ANSWERS)
def test_rtl_and_the_simulated_board_equal_python(top, tmp_path, capsys):
    from siliconize.cli import main

    assert main([str(SOURCE), "--top", top, "--board", BOARD, "-o", str(tmp_path), "--sim", "--quick"]) == 0
    out = capsys.readouterr().out
    assert "PASS: all 1 vectors" in out and "board simulation (verilator" in out and "PASS: all 1 UART" in out
    dev = device.open(SOURCE, top, "fpga", port="sim", board=BOARD)
    try:
        assert dev.call() == ANSWERS[top] and device.check_against_python(dev, 10) == 1
        assert dev.board.call_many([()] * 20) == [(ANSWERS[top],)] * 20      # a pipelined run of empty frames
    finally:
        dev.close()


@needs_sim
@pytest.mark.parametrize("names", [("answer", "collatz27"), ("answer", "collatz27", "add")])
def test_in_a_bundle_with_and_without_functions_that_take_parameters(names, tmp_path):
    b = bundle.design_of([bundle.compile_member(SOURCE, n, BOARD) for n in names], BOARD)
    gen, _, files = b.write(tmp_path, 60, 1)
    assert steps.run_lint(tmp_path, gen.design, "bundle").ok                  # (also when no function has a parameter)
    r = steps.run_simulation(tmp_path, gen.design, gen.tb, "bundle")
    assert r.ok, r.output[-800:]
    r = steps.run_board_simulation(tmp_path, gen.design, files, boards.get(BOARD))
    assert r.ok, r.output[-800:]
    devs = device.open_design(b, "sim")
    try:
        assert devs["answer"].call() == 42 and devs["collatz27"].call() == 111
        if "add" in devs:
            assert devs["add"].call(200, 100) == 300
        for d in devs.values():
            assert device.check_against_python(d, 40) > 0
    finally:
        for d in devs.values():
            d.close()


@pytest.mark.skipif(ise_unavailable() is not None, reason=str(ise_unavailable()))
@pytest.mark.parametrize("top", ANSWERS)
def test_ise_netlist_of_the_design(top, ise_dir):
    """The circuit Xilinx XST builds from a design with no parameters matches Python."""
    from siliconize.vendors import ise

    c = steps.compile_design(SOURCE, top, board=BOARD)
    built = steps.build_dataflow(c)
    gen = steps.write_dataflow(c, built, ise_dir, 10, 1)
    r = ise.netlist_check(ise_dir, gen.design, top, gen.tb)
    assert r.ok, r.summary
