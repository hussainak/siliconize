# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""Portability of the generated Verilog.

Three layers, see docs/PORTABILITY.md:

1. every generated design follows the portable Verilog-2001 subset (static lint), and parses
   and elaborates cleanly in every available front end (Verilator, Icarus -g2001, Yosys
   read_verilog without -sv);
2. gate-level netlists built by Yosys for each FPGA family, simulated with that family's cell
   models, match the Python golden vectors;
3. netlists built by a real vendor tool (Xilinx ISE/XST, in Docker) match the Python too.

The whole netlist matrix (every representative design on every family) runs by default. For a quick
run restricted to a representative subset:

    SILICONIZE_FULL_MATRIX=0 pytest tests/test_portability.py
"""

from __future__ import annotations

import os
import random
import shutil
from pathlib import Path

import pytest

from siliconize.frontend import compile_file
from siliconize.portability import check_frontends, lint_portable
from siliconize.testbench import emit_testbench, generate_inputs, golden_outputs, vector_file
from siliconize.vendors import yosys_netlist
from siliconize.verilog import emit_verilog
from .helpers import EXAMPLES, HERE, ise_unavailable

# The whole matrix runs by default (the full suite takes ~47 min on 6 workers with it, ~38 without);
# SILICONIZE_FULL_MATRIX=0 restricts it to the DEFAULT_SUBSET for a quick run.
FULL = os.environ.get("SILICONIZE_FULL_MATRIX", "1") not in ("", "0")


def _all_designs():
    cases = [(EXAMPLES / f"{n}.py", None, n) for n in ("add", "neuron", "fixed_neuron", "gcd", "neuron_array")]
    for mod in ("programs", "seq_programs", "fixed_programs", "sched_programs"):
        m = __import__(f"tests.{mod}", fromlist=["ALL"])
        cases += [(HERE / f"{mod}.py", f.__name__, f"{mod}.{f.__name__}") for f in m.ALL]
    return cases


ALL_DESIGNS = _all_designs()

# Pipelined datapaths (--clock 50MHz) must obey the same portable subset.
PIPELINED = [(EXAMPLES / "neuron.py", None), (EXAMPLES / "fixed_neuron.py", None), (HERE / "programs.py", "div_var"),
             (HERE / "programs.py", "div_wide"), (HERE / "programs.py", "div_const"), (HERE / "programs.py", "sort4")]


@pytest.mark.parametrize("source, top", PIPELINED, ids=[f"{s.stem}.{t or 'top'}" for s, t in PIPELINED])
def test_pipelined_designs_are_portable(tmp_path, source, top):
    from siliconize.pipeline import pipeline

    graph, _ = compile_file(source, top)
    verilog = pipeline(graph, 50.0, "spartan6", graph.name).verilog()
    problems = lint_portable(verilog)
    assert not problems, "\n".join(problems)
    (tmp_path / "d.v").write_text(verilog)
    results = check_frontends(tmp_path, "d.v", graph.name)
    bad = {name: r.summary for name, r in results.items() if not r.ok}
    assert not bad, bad
ALL_IDS = [c[2] for c in ALL_DESIGNS]


# -- 1. portable subset and front ends ---------------------------------------------------------

@pytest.mark.parametrize("source, top, _id", ALL_DESIGNS, ids=ALL_IDS)
def test_portable_subset(source, top, _id):
    graph, _ = compile_file(source, top)
    problems = lint_portable(emit_verilog(graph))
    assert not problems, "\n".join(problems)


@pytest.mark.parametrize("source, top, _id", ALL_DESIGNS, ids=ALL_IDS)
def test_every_frontend_accepts(tmp_path, source, top, _id):
    graph, _ = compile_file(source, top)
    (tmp_path / "d.v").write_text(emit_verilog(graph))
    results = check_frontends(tmp_path, "d.v", graph.name)
    bad = {name: r.summary for name, r in results.items() if not r.ok}
    assert not bad, bad


_CORE = """`default_nettype none
module m_comb (input wire [3:0] a, output wire [4:0] y);
    assign y = $signed({1'b0, a}) + 5'sd1;
endmodule
module m (input wire clk, input wire rst, input wire [3:0] a, output reg [4:0] y);
    wire [4:0] y_next;
    m_comb u_comb (.a(a), .y(y_next));
    always @(posedge clk) begin
        if (rst) y <= 5'd0;
        else     y <= y_next;
    end
endmodule
`default_nettype wire
"""


@pytest.mark.parametrize("bad, message", [
    ("    initial y = 0;\n", "initial"),
    ("    reg [3:0] r = 4'd0;\n", "initial value"),
    ("    logic [3:0] q;\n", "SystemVerilog keyword `logic`"),
    ("    always_ff @(posedge clk) y <= 0;\n", "SystemVerilog keyword `always_ff`"),
    ("    wire [7:0] s = {{4{a[3]}}, a};\n", "hand-replicated sign bits"),
    ("    wire [3:0] t = 4'bzzzz;\n", "tri-state"),
    ("    always @(posedge clk or posedge rst) y <= 0;\n", "asynchronous reset"),
    ("    always @(negedge clk) y <= 0;\n", "negedge"),
    ("    always @(posedge clk) y = y_next;\n", "blocking assignment"),
    ("    reg [3:0] c;\n    always @(*) case (a) 4'd0: c = 1; endcase\n", "case without default"),
    ("    reg [3:0] c;\n    always @(a) c = a;\n", "without @(*)"),
    ("    LUT4 #(.INIT(16'h0)) u_lut (.I0(a[0]), .I1(a[1]), .I2(a[2]), .I3(a[3]), .O());\n", "vendor primitive"),
    ("    wire [3:0] u = '0;\n", "unbased unsized"),
    ("    always @(posedge clk) $display(\"x\");\n", "system task"),
    ("    wire [3:0] d; assign #1 d = a;\n", "delay"),
    ("    wire [3:0] d = a / 4'd3;\n", "`/` or `%`"),
    ("    wire [3:0] d = a % 4'd3;\n", "`/` or `%`"),
])
def test_lint_catches_violations(bad, message):
    """Sanity check of the checker itself: each forbidden construct is reported."""
    assert not lint_portable(_CORE)
    text = _CORE.replace("endmodule\n`default", bad + "endmodule\n`default")
    problems = lint_portable(text)
    assert any(message in p for p in problems), problems


def test_frontends_catch_latch(tmp_path):
    (tmp_path / "d.v").write_text("`default_nettype none\nmodule m (input wire e, input wire d, output reg q);\n"
                                  "    always @(*) if (e) q = d;\nendmodule\n")
    assert not check_frontends(tmp_path, "d.v", "m")["yosys"].ok


# -- 2. Yosys gate-level netlists per family ---------------------------------------------------

REPRESENTATIVE = [
    (EXAMPLES / "add.py", None, "add"),
    (EXAMPLES / "neuron.py", None, "neuron"),
    (EXAMPLES / "fixed_neuron.py", None, "fixed_neuron"),
    (EXAMPLES / "gcd.py", None, "gcd"),
    (EXAMPLES / "neuron_array.py", None, "neuron_array"),
    (EXAMPLES / "numpy_dot.py", "dot", "dot"),
] + [(HERE / "programs.py", n, n) for n in ("mixed", "early_return", "div_const", "div_var", "div_wide", "shift_var",
                                             "rom_big", "table_2d", "index_write", "sort4")]
# The quick run (SILICONIZE_FULL_MATRIX=0) keeps, on every family, a DSP datapath (dot: run-time int8
# products; neuron's constant weights are shift-add logic now) and an FSM (gcd); the default runs all.
DEFAULT_SUBSET = {"dot", "gcd"}

# Known failures: (design, family) -> reason. Each is a reproducible tool problem, documented in
# docs/PORTABILITY.md; the test is expected to fail until the tool (or siliconize) is fixed.
CYCLONEV_DSP_BUG = ("Yosys 0.71 synth_intel_alm bug: dsp_map.v drops A_SIGNED/B_SIGNED, so a multiply whose operand "
                    "Yosys narrowed to unsigned 9/18 bits runs on a signed MISTRAL_MUL9X9/18X18 (operands >= 2**8 "
                    "become negative). See test_cyclonev_unsigned_multiply_miscompile and docs/PORTABILITY.md")
POLARFIRE_ABC_CRASH = ("YoWASP Yosys 0.71 synth_microchip crashes inside ABC (wasm `unreachable` trap, also with "
                       "-noabc9) on the gcd FSM since it has output back-pressure; a tool crash, not a "
                       "miscompile: every other family, Verilator, Icarus and the XST netlist pass. See docs/PORTABILITY.md")
KNOWN_FAILURES: dict[tuple[str, str], str] = {
    ("div_const", "cyclonev"): CYCLONEV_DSP_BUG,  # constant division = multiply by the reciprocal
    ("gcd", "polarfire"): POLARFIRE_ABC_CRASH,
}


def _prepare(source, top, root: Path, vectors: int = 300) -> tuple[Path, str]:
    graph, compiler = compile_file(source, top)
    shutil.rmtree(root, ignore_errors=True)
    root.mkdir(parents=True)
    inputs, exhaustive = generate_inputs(graph, vectors, seed=4)
    if exhaustive and getattr(graph, "stages", None) and len(inputs) > 2000:
        # Multi-cycle designs take up to hundreds of cycles per vector, which is slow at gate
        # level: keep a fixed sample that includes both ends of the input space.
        inputs = [inputs[0], inputs[-1]] + random.Random(4).sample(inputs[1:-1], 2000)
    outputs = golden_outputs(getattr(compiler.module, graph.name), graph, inputs)
    name = graph.name
    (root / f"{name}.v").write_text(emit_verilog(graph))
    (root / f"{name}_vectors.hex").write_text(vector_file(graph, inputs, outputs))
    (root / f"tb_{name}.v").write_text(emit_testbench(graph, len(inputs), f"{name}_vectors.hex"))
    return root, name


def _matrix():
    params = []
    for source, top, ident in REPRESENTATIVE:
        for family in yosys_netlist.FAMILIES:
            marks = []
            if ident not in DEFAULT_SUBSET and not FULL:
                marks.append(pytest.mark.skip(reason="quick run (SILICONIZE_FULL_MATRIX=0): full netlist matrix skipped"))
            if (ident, family) in KNOWN_FAILURES:
                marks.append(pytest.mark.xfail(reason=KNOWN_FAILURES[(ident, family)], strict=True))
            params.append(pytest.param(source, top, family, marks=marks, id=f"{ident}-{family}"))
    return params


_YOSYS_UNAVAILABLE = yosys_netlist.available("xc7")


@pytest.mark.skipif(_YOSYS_UNAVAILABLE is not None, reason=str(_YOSYS_UNAVAILABLE))
@pytest.mark.parametrize("source, top, family", _matrix())
def test_yosys_netlist_matches_python(tmp_path, source, top, family):
    """The circuit Yosys maps onto `family`'s primitives, simulated with that family's cell
    models, matches the Python on every vector."""
    root, name = _prepare(source, top, tmp_path / "build")
    result = yosys_netlist.netlist_check(root, f"{name}.v", name, f"tb_{name}.v", family)
    assert result.ok, result.summary


@pytest.mark.skipif(_YOSYS_UNAVAILABLE is not None, reason=str(_YOSYS_UNAVAILABLE))
@pytest.mark.parametrize("family", ["xc7", "ice40up", "cyclonev"])
def test_yosys_netlist_check_catches_bugs(tmp_path, family):
    """Sanity check of the checker itself: a wrong golden value must FAIL on the netlist."""
    root, name = _prepare(EXAMPLES / "neuron.py", None, tmp_path / "build", vectors=50)
    vec = root / f"{name}_vectors.hex"
    lines = vec.read_text().splitlines()
    lines[7] = f"{int(lines[7], 16) ^ 1:0{len(lines[7])}x}"  # flip the lowest bit of one expected output
    vec.write_text("\n".join(lines) + "\n")
    result = yosys_netlist.netlist_check(root, f"{name}.v", name, f"tb_{name}.v", family)
    assert not result.ok and "MISMATCH" in result.summary, result.summary


@pytest.mark.skipif(_YOSYS_UNAVAILABLE is not None, reason=str(_YOSYS_UNAVAILABLE))
def test_dsp_families_really_use_dsp_blocks(tmp_path):
    """The families marked dsp=True must actually exercise their DSP primitives on the matrix's DSP
    datapath (dot; otherwise the matrix would claim DSP coverage it does not have)."""
    root, name = _prepare(EXAMPLES / "numpy_dot.py", "dot", tmp_path / "build", vectors=10)
    dsp_cells = {"xc7": "DSP48E1", "xc6s": "DSP48A1", "ice40up": "SB_MAC16", "cyclonev": "MISTRAL_MUL",
                 "nexus": "MULT", "gatemate": "CC_MULT", "quicklogic": "QL_DSP"}
    assert set(dsp_cells) == {f for f, fam in yosys_netlist.FAMILIES.items() if fam.dsp}
    for family, cell in dsp_cells.items():
        work = root / f"synth_{family}"
        work.mkdir()
        r = yosys_netlist.synthesize_netlist(root, f"{name}.v", name, family, work)
        assert r.ok and cell in r.summary, (family, r.summary)


@pytest.mark.skipif(_YOSYS_UNAVAILABLE is not None, reason=str(_YOSYS_UNAVAILABLE))
def test_cli_netlist_and_portability(tmp_path, capsys):
    from siliconize.cli import main

    assert main([str(EXAMPLES / "add.py"), "-o", str(tmp_path), "--netlist", "yosys-ice40", "--portability"]) == 0
    out = capsys.readouterr().out
    assert "PASS: all 65536 vectors" in out and "portable subset: clean" in out


# -- 3. vendor tool: Xilinx ISE / XST ------------------------------------------------------------

# Designs of the representative set that tests/test_compiler.py::test_ise_netlist_matches_python
# does not already cover, plus multi-cycle, fixed-point and wide designs beyond it.
ISE_EXTRA = [
    (EXAMPLES / "add.py", None, "add"),
    (HERE / "programs.py", "big", "big"),
    (HERE / "programs.py", "div_signs", "div_signs"),
    (HERE / "programs.py", "powers", "powers"),
    (HERE / "seq_programs.py", "isqrt", "isqrt"),
    (HERE / "seq_programs.py", "mac", "mac"),
    (HERE / "fixed_programs.py", "fx_round_modes", "fx_round_modes"),
]


@pytest.mark.skipif(ise_unavailable() is not None, reason=str(ise_unavailable()))
@pytest.mark.parametrize("source, top, _id", ISE_EXTRA, ids=[c[2] for c in ISE_EXTRA])
def test_ise_netlist_matches_python_extra(source, top, _id, ise_dir):
    from siliconize.vendors import ise

    root, name = _prepare(source, top, ise_dir)
    result = ise.netlist_check(root, f"{name}.v", name, f"tb_{name}.v")
    assert result.ok, result.summary


# -- the XST sign-extension miscompile: permanent evidence for the "no replicated sign bits" rule

_SIGN_REPRO_SRC = "from siliconize import SInt\n\ndef f(a: SInt[8], b: SInt[8]) -> SInt[12]:\n    return 3 * a - 2 * b\n"
_SIGN_REPRO_TOP = """`default_nettype none
module f (input wire clk, input wire rst, input wire in_valid, output wire in_ready,
          input wire signed [7:0] a, input wire signed [7:0] b,
          output reg out_valid, input wire out_ready, output reg signed [11:0] result);
{body}
    assign in_ready = 1'b1;
    always @(posedge clk) begin
        if (rst) out_valid <= 1'b0;
        else     out_valid <= in_valid;
        result <= y;
    end
endmodule
`default_nettype wire
"""
# Both compute 3*a - 2*b exactly in 12 bits (Verilog semantics: identical for every input).
SIGN_FORMS = {
    # what siliconize emitted before commit 3b535b2: hand-replicated sign bits, unsigned arithmetic
    "replicated": """    wire [9:0] p = 10'd3 * {{2{a[7]}}, a};
    wire [9:0] q = 10'd1022 * {{2{b[7]}}, b};
    wire [11:0] y = {{2{p[9]}}, p} + {{2{q[9]}}, q};""",
    # the canonical form siliconize emits now: signed wires, widening by signed context extension
    "signed": """    wire signed [9:0] p = 10'sd3 * a;
    wire signed [9:0] q = -10'sd2 * b;
    wire signed [11:0] y = p + q;""",
}


def _sign_repro(root: Path, form: str) -> Path:
    shutil.rmtree(root, ignore_errors=True)
    root.mkdir(parents=True)
    (root / "f.py").write_text(_SIGN_REPRO_SRC)
    graph, compiler = compile_file(root / "f.py", "f")
    inputs, exhaustive = generate_inputs(graph, 0, 1)
    assert exhaustive and len(inputs) == 65536
    (root / "f.v").write_text(_SIGN_REPRO_TOP.replace("{body}", SIGN_FORMS[form]))
    (root / "f_vectors.hex").write_text(vector_file(graph, inputs, golden_outputs(compiler.module.f, graph, inputs)))
    (root / "tb_f.v").write_text(emit_testbench(graph, len(inputs), "f_vectors.hex", stall=0, gap=0))
    return root


def test_lint_rejects_the_xst_form():
    bad = lint_portable(_SIGN_REPRO_TOP.replace("{body}", SIGN_FORMS["replicated"]))
    assert any("replicated sign bits" in p for p in bad), bad
    assert not lint_portable(_SIGN_REPRO_TOP.replace("{body}", SIGN_FORMS["signed"]))


@pytest.mark.parametrize("form", list(SIGN_FORMS))
def test_sign_forms_are_correct_rtl(tmp_path, form):
    """Both forms are correct Verilog: RTL simulation matches Python on all 65536 inputs."""
    from siliconize.tools import simulate

    root = _sign_repro(tmp_path / form, form)
    rtl = simulate(root, "f.v", "tb_f.v", "f", "verilator")
    assert rtl.ok, rtl.summary


YOSYS_XILINX_DSP_BUG = ("Yosys 0.71 synth_xilinx bug (map_dsp step): the DSP48 packer absorbs the sign-extended "
                        "use {{2{p[9]}}, p} of a truncated 10-bit product into the post-adder and uses the "
                        "DSP's full-width product bits instead of p's sign (32768 of 65536 inputs wrong) -- the "
                        "same failure as XST. siliconize never emits this form")
_SIGN_FAMILIES = ["xc7", "xc6s", "ice40up", "nexus", "gowin", "cyclonev", "gatemate", "quicklogic"]


def _sign_matrix():
    params = []
    for form in SIGN_FORMS:
        for family in (list(yosys_netlist.FAMILIES) if FULL else _SIGN_FAMILIES):
            marks = []
            if form == "replicated" and family in ("xc7", "xc6s"):
                marks.append(pytest.mark.xfail(strict=True, reason=YOSYS_XILINX_DSP_BUG))
            params.append(pytest.param(form, family, marks=marks, id=f"{form}-{family}"))
    return params


@pytest.mark.skipif(_YOSYS_UNAVAILABLE is not None, reason=str(_YOSYS_UNAVAILABLE))
@pytest.mark.parametrize("form, family", _sign_matrix())
def test_sign_forms_in_yosys(tmp_path, form, family):
    """The canonical signed form maps correctly for every family (with DSP blocks where the
    family has them); the replicated form is miscompiled by Yosys' Xilinx DSP packing."""
    root = _sign_repro(tmp_path / form, form)
    result = yosys_netlist.netlist_check(root, "f.v", "f", "tb_f.v", family)
    assert result.ok, result.summary
    if family == "xc6s":
        assert "DSP48A1" in result.summary


def _umul_root(root: Path) -> Path:
    shutil.rmtree(root, ignore_errors=True)
    root.mkdir(parents=True)
    (root / "f.py").write_text("from siliconize import UInt\n\ndef f(b: UInt[9]) -> UInt[17]:\n    return b * 171\n")
    graph, compiler = compile_file(root / "f.py", "f")
    inputs, exhaustive = generate_inputs(graph, 0, 1)
    assert exhaustive and len(inputs) == 512
    (root / "f.v").write_text(emit_verilog(graph))
    (root / "f_vectors.hex").write_text(vector_file(graph, inputs, golden_outputs(compiler.module.f, graph, inputs)))
    (root / "tb_f.v").write_text(emit_testbench(graph, len(inputs), "f_vectors.hex", stall=0, gap=0))
    return root


@pytest.mark.skipif(_YOSYS_UNAVAILABLE is not None, reason=str(_YOSYS_UNAVAILABLE))
@pytest.mark.parametrize("family", [pytest.param("cyclonev", marks=pytest.mark.xfail(strict=True, reason=CYCLONEV_DSP_BUG)),
                                    "xc7", "ice40up", "nexus", "gatemate", "quicklogic"])
def test_cyclonev_unsigned_multiply_miscompile(tmp_path, family):
    """Minimal exhaustive repro: y = b * 171, b unsigned 9 bits (all 512 inputs). Emitted as
    `$signed({1'b0, b}) * 9'shab`; on Cyclone V Yosys maps it to one MISTRAL_MUL9X9 with the
    9-bit unsigned b on a signed port, so every b >= 256 is wrong (256 of 512)."""
    root = _umul_root(tmp_path / "umul")
    result = yosys_netlist.netlist_check(root, "f.v", "f", "tb_f.v", family)
    assert result.ok, result.summary


@pytest.mark.skipif(ise_unavailable() is not None, reason=str(ise_unavailable()))
@pytest.mark.parametrize("form", [
    pytest.param("replicated", marks=pytest.mark.xfail(
        strict=True, reason="Xilinx XST 14.7 bug: drops hand-replicated sign bits when it merges the constant "
                            "multipliers and the adder into DSP48A1s (32768 of 65536 inputs wrong). siliconize never "
                            "emits this form; see docs/PORTABILITY.md")),
    "signed",
])
def test_xst_sign_extension_miscompile(form, ise_dir):
    """Exhaustive XST-netlist check of the two forms: the evidence behind the emission rule."""
    from siliconize.vendors import ise

    root = _sign_repro(ise_dir, form)
    result = ise.netlist_check(root, "f.v", "f", "tb_f.v")
    assert result.ok, result.summary
