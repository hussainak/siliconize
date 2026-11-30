# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""Python source references on IR nodes and in the generated Verilog (siliconize.srcmap).

The designs are in tests/srcmap_programs.py; a comment `#: tag` marks each line the tests look for."""

from __future__ import annotations

import re

import pytest

import siliconize
from siliconize import srcmap
from siliconize.frontend import compile_file
from siliconize.tools import lint

from .helpers import HERE, needs_sim

PROGRAMS = HERE / "srcmap_programs.py"
FILE = PROGRAMS.name
TAG = {m.group(1): i + 1 for i, line in enumerate(PROGRAMS.read_text().splitlines())
       for m in [re.search(r"#: (\S+)", line)] if m}
TOPS = ["cse", "helper", "unrolled", "branch", "gcd", "dot", "histogram", "running_sum", "blinker", "system"]


def at(*tags) -> set:
    return {(FILE, TAG[t]) for t in tags}


def design(top, clock=None):
    """(Verilog text as the command line writes it, its source map)."""
    g, c = compile_file(PROGRAMS, top)
    return srcmap.design_map(g, c, FILE, clock)


def refs_named(refs, name):
    return [r for r in refs if r.name == name]


def test_format_src():
    assert srcmap.format_src([("a.py", 3)]) == "a.py:3"
    assert srcmap.format_src([("a.py", 3), ("a.py", 4), ("a.py", 5), ("a.py", 9)]) == "a.py:3-5,9"
    assert srcmap.format_src([("a.py", 7), ("b.py", 2)]) == "a.py:7 b.py:2"
    many = [("a.py", n) for n in range(1, 40, 2)]
    assert srcmap.format_src(many) == "a.py:1,3,5,7,9,11,..."
    assert srcmap.note("x", ()) == ""


def test_cse_merges_the_lines():
    text, refs = design("cse")
    (s,) = refs_named(refs, "s")             # `s = a + b` and `t = a + b`: one adder
    assert set(s.src) == at("cse-1", "cse-2")
    assert text.splitlines()[s.line - 1].endswith(f"// {FILE}:{TAG['cse-1']}-{TAG['cse-2']}")
    assert set(refs_named(refs, "result")[0].src) == at("cse-ret")


def test_inlined_helper_has_its_line_and_the_call():
    g, _ = compile_file(PROGRAMS, "helper")
    mul = next(n for n in g.live_nodes() if n.op == "mul")
    assert set(mul.src) == at("sq-body", "sq-call")
    _, refs = design("helper")
    assert any(set(r.src) == at("sq-body", "sq-call") for r in refs)


def test_unrolled_loop():
    _, refs = design("unrolled")
    adds = [r for r in refs if r.name.startswith("acc")]
    assert len(adds) == 3 and all(set(r.src) == at("loop-body") for r in adds)


def test_if_conversion():
    text, refs = design("branch")
    lines = text.splitlines()
    mux = next(r for r in refs if " ? " in lines[r.line - 1])
    assert set(mux.src) == at("if-test")
    assert set(refs_named(refs, "r")[0].src) == at("if-then")
    assert set(refs_named(refs, "r_1")[0].src) == at("if-else")


def test_fsm_loop():
    text, refs = design("gcd")
    lines = text.splitlines()
    decl = next(r for r in refs if r.name == "b_q" and lines[r.line - 1].lstrip().startswith("reg"))
    assert set(decl.src) == at("gcd-while")               # the loop's register
    step = [r for r in refs if r.name == "b_q" and "<=" in lines[r.line - 1] and set(r.src) == at("gcd-step")]
    assert step                                          # its update in the loop state: `a, b = b, a % b`
    assert any(set(r.src) == at("gcd-while") and "!=" in lines[r.line - 1] for r in refs)


def test_shared_multiplier_and_phase_registers():
    text, refs = design("dot")
    lines = text.splitlines()
    unit = next(r for r in refs if " * " in lines[r.line - 1])
    assert set(unit.src) == at("dot-1", "dot-2")           # one multiplier for the four products of two lines
    assert any("phase register" in lines[r.line - 1] and set(r.src) == at("dot-1") for r in refs)


def test_ram_ports():
    text, refs = design("histogram")
    lines = text.splitlines()
    write = next(r for r in refs if "_ram[" in lines[r.line - 1] and "if (" in lines[r.line - 1])
    assert at("hist-store") <= set(write.src)
    assert any(at("hist-ret") <= set(r.src) for r in refs if "<=" in lines[r.line - 1] and "result" in r.name)


def test_stream_registers():
    text, refs = design("running_sum")
    lines = text.splitlines()
    regs = refs_named(refs, "total_q")
    assert any(lines[r.line - 1].lstrip().startswith("reg") and set(r.src) == at("stream-loop") for r in regs)
    assert any("<=" in lines[r.line - 1] and set(r.src) == at("stream-acc") for r in regs)
    assert any(set(r.src) == at("stream-acc") and "y0_result" in r.name for r in refs)


def test_cycle_level_helper():
    g, _ = compile_file(PROGRAMS, "blinker")
    srcs = [set(n.src) for n in g.step.nodes]
    assert at("pulse-clear", "blink-call") in srcs     # `yield from _pulse(led)`: the helper's line and the call
    _, refs = design("blinker")
    assert any(set(r.src) == at("blink-count") for r in refs)
    assert any(set(r.src) == at("blink-test") for r in refs)


def test_concurrent_processes():
    text, refs = design("system")
    files = {f for r in refs for f, _ in r.src}
    assert files == {FILE, "procs.py"}                 # put()/get() are library helpers (siliconize/procs.py)
    lines = {n for r in refs for f, n in r.src if f == FILE}
    assert {TAG["prod-step"], TAG["prod-put"], TAG["cons-and"]} <= lines


def test_pipeline_registers():
    text, refs = design("helper", clock=400)
    lines = text.splitlines()
    assert "Pipelined datapath" in text
    piped = [r for r in refs if "<=" in lines[r.line - 1] and "_s" in r.name]
    assert piped and all(r.src for r in piped)
    assert any(at("sq-body") <= set(r.src) for r in piped)


@pytest.mark.parametrize("top", TOPS)
def test_map_matches_the_text(top):
    """Every map entry points at a line that drives its name and ends with its comment; no marker, no path."""
    text, refs = design(top)
    assert refs
    lines = text.splitlines()
    for r in refs:
        line = lines[r.line - 1]
        assert re.search(rf"\b{re.escape(r.name)}\b", line), (r, line)
        assert line.endswith("// " + srcmap.format_src(r.src)), (r, line)
    assert not re.search("[\x1d\x1e\x1f]", text)
    assert str(PROGRAMS.parent) not in text            # file names only, never a directory
    assert ".py:" not in srcmap.strip_comments(text).replace(f"from {FILE}:", "")


def test_compiled_function_source_map():
    import importlib.util

    spec = importlib.util.spec_from_file_location("srcmap_programs", PROGRAMS)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    cf = siliconize.compile(mod.cse)
    refs = cf.source_map()
    lines = cf.verilog.splitlines()
    assert {r.name for r in refs} >= {"s", "result_w", "result"}
    assert all(r.name in lines[r.line - 1] for r in refs)


def test_python_scopes_and_source_json():
    text = ("def helper(x):\n    return x + 1\n\n\ndef top(a, n):\n    for i in range(n):\n        while a > 3:\n"
            "            a   =  helper(a) - 5\n    return a\n\n\ndef unused(z):\n    return z\n")
    scopes = srcmap.python_scopes(text, "top")
    assert scopes == [
        {"kind": "function", "name": "helper", "line": 1, "endLine": 2, "parent": -1, "depth": 1},
        {"kind": "function", "name": "top", "line": 5, "endLine": 9, "parent": -1, "depth": 0},
        {"kind": "for", "line": 6, "endLine": 8, "parent": 1},
        {"kind": "while", "line": 7, "endLine": 8, "parent": 2},
        {"kind": "function", "name": "unused", "line": 12, "endLine": 13, "parent": -1, "depth": 99}]
    assert srcmap.python_scopes("def broken(:\n", "broken") == []
    refs = [srcmap.SourceRef(4, "n1", (("p.py", 8),)), srcmap.SourceRef(9, "a_q", (("p.py", 2), ("p.py", 8), ("q.py", 3)))]
    out = srcmap.source_json("top.v", refs, {"p.py": text}, "top")
    assert out["verilog"] == {"top.v": [[4, "n1", [["p.py", 8]]], [9, "a_q", [["p.py", 2], ["p.py", 8], ["q.py", 3]]]]}
    assert out["top"] == "top" and out["python"]["q.py"] == {"lines": {}, "scopes": []}       # a file that was not given
    py = out["python"]["p.py"]
    assert py["scopes"] == scopes
    # the lines that became hardware and the first line of every scope; runs of blanks folded
    assert py["lines"] == {"1": "def helper(x):", "2": "return x + 1", "5": "def top(a, n):", "6": "for i in range(n):",
                           "7": "while a > 3:", "8": "a = helper(a) - 5", "12": "def unused(z):"}


@needs_sim
@pytest.mark.parametrize("top", TOPS)
def test_lint_clean(tmp_path, top):
    text, _ = design(top)
    (tmp_path / "d.v").write_text(text)
    r = lint(tmp_path, "d.v", top)
    assert r.ok, r.summary
