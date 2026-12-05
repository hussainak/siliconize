# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""Formal proof IR = generated Verilog (siliconize.formal): proofs pass on representative designs, a broken
design is caught with a counterexample, a solver timeout is "not proved", loops are "unsupported"."""

import pytest

from siliconize import formal
from siliconize.board_design import design_verilog
from siliconize.cli import main
from siliconize.frontend import compile_file
from siliconize.tools import find_yosys
from .helpers import HERE

pytestmark = pytest.mark.skipif(find_yosys() is None, reason="yosys not available")

PROGRAMS, PIPE, SEQ = HERE / "programs.py", HERE / "pipe_programs.py", HERE / "seq_programs.py"


def _design(path, top, clock=None):
    graph, compiler = compile_file(path, top)
    verilog, plan, _ = design_verilog(graph, compiler, path.name, clock)
    return graph, verilog, plan.latency if plan else None


def _prove(path, top, clock=None, timeout=60):
    graph, verilog, latency = _design(path, top, clock)
    return formal.prove(graph, verilog, latency, timeout)


@pytest.mark.parametrize("top", ["add", "mixed", "wraps", "bitwise", "early_return", "branches", "explicit_cast",
                                 "div_const", "div_var", "div_signs", "div_min", "shift_var", "shift_guard", "powers",
                                 "index_read", "table_2d", "sort4", "mut_network"])
def test_combinational_designs_are_proved(top):
    """Every operation the IR has (arithmetic, casts, floor division and modulo by constants and run-time divisors,
    shifts, powers, ROM and run-time indexing) in a combinational design, for every input."""
    r = _prove(PROGRAMS, top)
    assert r.status == "proved", r.summary


def test_pipelined_design_is_proved():
    """A pipelined design (latency > 1) with eight 8x8 multipliers: results equal the reference applied to the
    inputs of L cycles earlier, whatever the input pattern."""
    graph, verilog, latency = _design(PIPE, "dot8", 100)
    assert latency > 1
    r = formal.prove(graph, verilog, latency, 100)
    assert r.status == "proved", r.summary


@pytest.mark.slow
def test_pipelined_horner_polynomial_is_proved():
    """Four dependent multiplies by constants, eight stages (about 30 s)."""
    r = _prove(PIPE, "poly", 100, timeout=300)
    assert r.status == "proved" and r.seconds > 0, r.summary


def test_32_bit_arithmetic_is_proved(tmp_path):
    """32-bit operands: far beyond the 2^16 inputs the simulation can enumerate."""
    src = tmp_path / "p32.py"
    src.write_text("from siliconize import SInt, UInt\n"
                   "def p32(a: SInt[32], b: SInt[32], c: UInt[32]) -> SInt[34]:\n"
                   "    return (a + b) - (a & b) + (c >> 3) - (a ^ c)\n")
    r = _prove(src, "p32")
    assert r.status == "proved", r.summary


def test_multiplier_design_is_proved(tmp_path):
    src = tmp_path / "m16.py"
    src.write_text("from siliconize import SInt\n"
                   "def m16(a: SInt[16], b: SInt[16]) -> SInt[32]:\n"
                   "    return a * b\n")
    r = _prove(src, "m16")
    assert r.status == "proved", r.summary


def test_a_broken_operator_is_caught_with_a_counterexample():
    graph, verilog, latency = _design(PROGRAMS, "mixed")
    assert " * " in verilog
    broken = verilog.replace(" * ", " + ", 1)          # mutate one operator of the generated Verilog
    r = formal.prove(graph, broken, latency, 60)
    assert r.status == "counterexample", r.summary
    a, b = int(r.counterexample["a"]), int(r.counterexample["b"])
    assert 0 <= a < 64 and 0 <= b < 32          # bit patterns of SInt[6] a and UInt[5] b


def test_a_broken_pipelined_design_is_caught():
    graph, verilog, latency = _design(PIPE, "dot8", 100)
    broken = verilog.replace(" * ", " + ", 1)
    r = formal.prove(graph, broken, latency, 100)
    assert r.status == "counterexample", r.summary


def test_wrong_latency_is_not_a_proof():
    """The proof states the latency: the register count of every path must match it."""
    graph, verilog, latency = _design(PIPE, "dot8", 100)
    r = formal.prove(graph, verilog, latency + 1, 100)
    assert r.status == "not proved" and "feed-forward" in r.detail, r.summary


def test_a_timeout_is_not_proved():
    graph, verilog, latency = _design(PROGRAMS, "div_wide")
    r = formal.prove(graph, verilog, latency, timeout=1)
    assert r.status == "not proved" and "1 s" in r.detail and not r.proved


def test_loop_designs_are_unsupported():
    graph, verilog, latency = _design(SEQ, "gcd")
    r = formal.prove(graph, verilog, latency)
    assert r.status == "unsupported" and "multi-cycle" in r.detail


def test_reference_has_no_clock_and_one_wire_per_node():
    graph, _, _ = _design(PROGRAMS, "add")
    ref = formal.reference_verilog(graph)
    assert "clk" not in ref and "always" not in ref and "module ref_add" in ref


def test_cli_prove_reports_the_verification_status(tmp_path, capsys):
    code = main([str(PROGRAMS), "--top", "add", "-o", str(tmp_path), "--prove"])
    out = capsys.readouterr().out
    assert code == 0
    assert "proof (Yosys SAT, IR = generated Verilog): proved" in out
    assert "verification: simulation exhaustive; formal proof proved" in out


def test_cli_without_prove_says_it_was_not_run(tmp_path, capsys):
    assert main([str(PROGRAMS), "--top", "add", "-o", str(tmp_path)]) == 0
    assert "formal proof not run (--prove)" in capsys.readouterr().out
