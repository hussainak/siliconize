# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""Multiplication by a compile-time constant (shift-add in the compiler, or a DSP by the cost rule)."""

import pytest

from siliconize import timing
from siliconize.frontend import compile_file
from siliconize.ir import csd_digits
from siliconize.testbench import emit_testbench, golden_outputs, vector_file
from siliconize.verilog import emit_verilog
from .helpers import check_rtl, ise_unavailable, needs_sim

# trivial, power-of-two, negative, two-/three-/four-term, and (5+ terms, so a DSP) constants
SMALL = [0, 1, -1, 2, -2, 3, -3, 5, 7, -7, 12, 15, 31, -45, 85, -85, 127, 170, 341, 1000, -1365, 21845]
WIDE = [2**40 + 1, -(2**33) + 3, 2**61 - 1, 0x5555555555, -0x5555555555555]


def _source(tmp_path, in_type, consts, out_type="SInt[80]"):
    outs = ", ".join(f"x * ({k})" if i % 2 else f"({k}) * x" for i, k in enumerate(consts))
    path = tmp_path / "cm.py"
    path.write_text(f"from siliconize import SInt, UInt\n\n\ndef cm(x: {in_type}) -> tuple[{', '.join([out_type] * len(consts))}]:\n"
                    f"    return {outs}\n")
    return path


def _domain(graph):
    t = graph.inputs[0].attrs["type"]
    return [(v,) for v in range(t.min, t.max + 1)]


def test_csd_digits():
    for k in range(-3000, 3000):
        d = csd_digits(k)
        assert sum(s << i for i, s in d) == k
        assert all(b[0] - a[0] >= 2 for a, b in zip(d, d[1:]))  # no adjacent non-zero digits


@pytest.mark.parametrize("in_type", ["SInt[6]", "UInt[6]", "SInt[1]", "UInt[3]"])
def test_ir_matches_python_exhaustive(in_type, tmp_path):
    consts = SMALL + WIDE
    graph, _ = compile_file(_source(tmp_path, in_type, consts), "cm")
    for (x,) in _domain(graph):
        assert graph.interpret(x) == tuple(x * k for k in consts), x


def test_choice_and_structure(tmp_path):
    """Shift-add trees contain no `mul`; constants that need many adders stay one; ranges are exact."""
    consts = [2, -4, 3, -45, 85, 21845, -1365]
    graph, _ = compile_file(_source(tmp_path, "SInt[8]", consts), "cm")
    live = graph.live_nodes()
    kept = sorted(abs(next(a for a in n.args if a.is_const).attrs["value"]) for n in live if n.op == "mul")
    assert kept == [1365, 21845]
    assert {"shl", "add"} <= {n.op for n in live}
    for (_, node, _), k in zip(graph.outputs, consts):
        assert (node.lo, node.hi) == tuple(sorted((-128 * k, 127 * k)))


def test_cost_rule():
    assert timing.const_mul_in_fabric(8, 8) and timing.const_mul_in_fabric(8, -7) and timing.const_mul_in_fabric(8, 85)
    assert not timing.const_mul_in_fabric(8, 21845)       # 8 terms: more adders than a DSP is worth
    assert not timing.const_mul_in_fabric(8, 85, "ice40")  # slow fabric carries: the tree is slower than a DSP


def test_delay_model_sees_the_tree(tmp_path):
    """A shift-add product costs its adders in the delay model (it is not free wiring)."""
    g2, _ = compile_file(_source(tmp_path, "SInt[16]", [2]), "cm")
    g3, _ = compile_file(_source(tmp_path, "SInt[16]", [3]), "cm")
    g85, _ = compile_file(_source(tmp_path, "SInt[16]", [85]), "cm")
    assert timing.critical_path(g2) == 0.0 < timing.critical_path(g3) < timing.critical_path(g85)


@needs_sim
@pytest.mark.parametrize("in_type, consts", [("SInt[6]", SMALL), ("UInt[6]", SMALL), ("SInt[5]", WIDE)])
def test_rtl_matches_python_exhaustive(in_type, consts, tmp_path):
    graph, compiler = compile_file(_source(tmp_path, in_type, consts), "cm")
    inputs = _domain(graph)
    outputs = golden_outputs(compiler.module.cm, graph, inputs)
    assert outputs == [tuple(x * k for k in consts) for (x,) in inputs]
    (tmp_path / "d.v").write_text(emit_verilog(graph))
    (tmp_path / "v.hex").write_text(vector_file(graph, inputs, outputs))
    (tmp_path / "tb.v").write_text(emit_testbench(graph, len(inputs), "v.hex"))
    check_rtl(tmp_path, "cm")


@pytest.mark.heavy
@pytest.mark.skipif(ise_unavailable() is not None, reason=str(ise_unavailable()))
def test_ise_netlist_const_mul(ise_dir):
    """XST's netlist of shift-add and DSP constant products matches Python (exhaustive, signed 7 bits)."""
    from siliconize.vendors import ise

    consts = [3, -3, 7, -45, 85, 127, -1365, 21845]
    graph, compiler = compile_file(_source(ise_dir, "SInt[7]", consts, "SInt[24]"), "cm")
    inputs = _domain(graph)
    outputs = golden_outputs(compiler.module.cm, graph, inputs)
    (ise_dir / "cm.v").write_text(emit_verilog(graph))
    (ise_dir / "cm_vectors.hex").write_text(vector_file(graph, inputs, outputs))
    (ise_dir / "tb_cm.v").write_text(emit_testbench(graph, len(inputs), "cm_vectors.hex"))
    result = ise.netlist_check(ise_dir, "cm.v", "cm", "tb_cm.v")
    assert result.ok, result.summary
