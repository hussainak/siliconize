# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""Proven input widths from plain Python asserts at the top of a function body."""

from __future__ import annotations

import textwrap

import pytest

from siliconize.frontend import CompileError, compile_file
from siliconize.testbench import generate_inputs, golden_outputs
from siliconize.tools import find_yosys, synthesize
from siliconize.types import SInt, UInt
from siliconize.verilog import emit_verilog

from .helpers import check_rtl, ise_unavailable, needs_sim, write_design

PROGRAM = '''
from siliconize import SInt, UInt

LIMIT = 2**10
LOW = -50

def chained(a, b):
    assert 0 <= a < 1000
    assert -50 <= b <= 50
    return a * 3 + b

def and_form(a, b):
    assert 0 <= a and a <= 255 and b > -9 and b < 9
    return a - b

def both_bounds(a):
    assert a >= 0
    assert a < 100
    assert a <= 63
    return a * a

def constants(a, b):
    """Docstring first."""
    assert 0 <= a < LIMIT, "a out of range"
    assert LOW <= b <= -LOW
    return a + b

def reversed_sides(a):
    assert 5 <= a
    assert 200 > a
    return a + 1

def exact(a):
    assert a == 7
    return a * a

def one_sided(a, b):
    assert a >= 0
    assert -10 <= b <= 10
    return a + b

def annotated_wide(a: SInt[8]) -> SInt[9]:
    assert a < 200
    return a

def annotated_narrow(a: SInt[8], b: UInt[4]) -> SInt[12]:
    assert 0 <= a <= 10
    assert b < 5
    return a * b

def annotated_same(a: UInt[4]) -> UInt[5]:
    assert 0 <= a <= 15
    return a + 1

def contradictory(a):
    assert a > 10
    assert a < 5
    return a

def not_a_range(a, b):
    assert a != b
    return a + b

def late(a):
    b = a + 1
    assert 0 <= a < 10
    return b

def narrowed(a):
    assert 0 <= a < 1000
    return a // 7 + a % 7

def loop(a, b) -> UInt[8]:
    assert 1 <= a < 200
    assert 1 <= b < 200
    while b != 0:
        a, b = b, a % b
    return a
'''


@pytest.fixture(scope="module")
def prog(tmp_path_factory):
    p = tmp_path_factory.mktemp("asserts") / "prog.py"
    p.write_text(textwrap.dedent(PROGRAM))
    return p


def ports(prog, top, observe=False):
    g, _ = compile_file(prog, top, observe=observe)
    return [n.attrs["type"] for n in g.inputs], g


@pytest.mark.parametrize("top, expected", [
    ("chained", [UInt[10], SInt[7]]),
    ("and_form", [UInt[8], SInt[5]]),
    ("both_bounds", [UInt[6]]),
    ("constants", [UInt[10], SInt[7]]),
    ("reversed_sides", [UInt[8]]),
    ("exact", [UInt[3]]),
])
def test_widths_from_asserts(prog, top, expected):
    types, g = ports(prog, top)
    assert types == expected
    assert not g.warnings and not getattr(g, "unproven", None)  # proven: no UNPROVEN warning
    assert all(f"{n.name}: {n.attrs['type']} from assert at line" in "\n".join(g.assert_notes) for n in g.inputs)
    assert all("(proven)" in note for note in g.assert_notes)


def test_inputs_narrow_the_range_analysis(prog):
    _, g = ports(prog, "chained")
    assert g.outputs[0][1].lo == -50 and g.outputs[0][1].hi == 999 * 3 + 50   # not UInt[10]'s 1023


def test_one_sided_assert_falls_through(prog):
    types, g = ports(prog, "one_sided", observe=True)
    assert types[1] == SInt[6] or types[1] == SInt[5]      # b is proven by its own two-sided assert
    assert types[0] == SInt[32]                           # a: only a lower bound, so the 32-bit default
    assert any("a: the assert at line" in n and "only the lower side" in n for n in g.assert_notes)
    assert any("b:" in n and "(proven)" in n for n in g.assert_notes)


def test_annotation_wins_and_assert_must_fit(prog):
    with pytest.raises(CompileError, match=r"wider than its annotation SInt\[8\]") as exc:
        compile_file(prog, "annotated_wide")
    assert "line" in str(exc.value) or ":" in str(exc.value)
    types, g = ports(prog, "annotated_narrow")
    assert types == [SInt[8], UInt[4]]                    # the port keeps the annotated width
    assert g.outputs[0][1].hi == 10 * 4 and g.outputs[0][1].lo == 0   # internal range uses the asserts
    assert not g.assert_notes                                    # nothing was derived
    assert ports(prog, "annotated_same")[0] == [UInt[4]]


def test_contradiction_and_unsupported_asserts(prog):
    with pytest.raises(CompileError, match="allow no value"):
        compile_file(prog, "contradictory")
    with pytest.raises(CompileError, match="only range asserts on parameters"):
        compile_file(prog, "not_a_range", observe=True)
    with pytest.raises(CompileError, match="only range asserts on parameters"):
        compile_file(prog, "late", observe=True)


def test_vectors_stay_inside_the_asserted_ranges(prog):
    for top, bounds in [("chained", [(0, 999), (-50, 50)]), ("one_sided", [(0, None), (-10, 10)]),
                        ("annotated_narrow", [(0, 10), (0, 4)]), ("exact", [(7, 7)])]:
        _, g = ports(prog, top, observe=True)
        inputs, _ = generate_inputs(g, 400, seed=3)
        for col, (lo, hi) in enumerate(bounds):
            vals = [v[col] for v in inputs]
            assert lo <= min(vals) and (hi is None or max(vals) <= hi)
            if hi is not None and top != "one_sided":
                assert min(vals) == lo and max(vals) == hi, "corners are included"
        golden_outputs(getattr(compile_file(prog, top, observe=True)[1].module, top), g, inputs)   # Python never raises


def test_nonconstant_bound_is_not_a_range_assert(tmp_path):
    p = tmp_path / "p.py"
    p.write_text("def f(a, n):\n    assert a < n\n    return a\n")
    with pytest.raises(CompileError, match="only range asserts on parameters"):
        compile_file(p, "f", observe=True)


DESIGNS = ["chained", "and_form", "both_bounds", "constants", "reversed_sides", "annotated_narrow", "narrowed", "loop"]


@pytest.mark.parametrize("top", DESIGNS)
def test_ir_matches_python(prog, top):
    g, c = compile_file(prog, top)
    fn = getattr(c.module, top)
    inputs, _ = generate_inputs(g, 500, seed=5)
    for args, exp in zip(inputs, golden_outputs(fn, g, inputs)):
        got = g.interpret(*args)
        assert (got if isinstance(got, tuple) else (got,)) == exp, f"{top}{args}"


@needs_sim
@pytest.mark.parametrize("top", DESIGNS)
def test_rtl_simulation_and_lint(prog, top, tmp_path):
    g, c = compile_file(prog, top)
    inputs, _ = generate_inputs(g, 400, seed=3)
    write_design(tmp_path, g, getattr(c.module, top), inputs, latency=getattr(g, "max_latency", None))
    check_rtl(tmp_path, top)


@pytest.mark.skipif(find_yosys() is None, reason="yosys not installed")
def test_synthesizes(prog, tmp_path):
    g, _ = compile_file(prog, "narrowed")
    (tmp_path / "d.v").write_text(emit_verilog(g))
    assert synthesize(tmp_path, "d.v", "narrowed", "spartan6").ok


@pytest.mark.skipif(ise_unavailable() is not None, reason=str(ise_unavailable()))
@pytest.mark.parametrize("top", ["annotated_narrow", "narrowed"])
def test_ise_netlist_matches_python(prog, top, ise_dir):
    """XST's circuit matches Python for the asserted inputs (the narrowed range analysis is safe)."""
    from siliconize.testbench import emit_testbench, vector_file
    from siliconize.vendors import ise

    g, c = compile_file(prog, top)
    inputs, _ = generate_inputs(g, 300, seed=4)
    outputs = golden_outputs(getattr(c.module, top), g, inputs)
    (ise_dir / f"{top}.v").write_text(emit_verilog(g))
    (ise_dir / f"{top}_vectors.hex").write_text(vector_file(g, inputs, outputs))
    (ise_dir / f"tb_{top}.v").write_text(emit_testbench(g, len(inputs), f"{top}_vectors.hex"))
    result = ise.netlist_check(ise_dir, f"{top}.v", top, f"tb_{top}.v")
    assert result.ok, result.summary
