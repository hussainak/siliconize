# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""widths of unannotated parameters: annotation > the program's observed calls > one default."""

from __future__ import annotations

import subprocess
import sys
import textwrap
import warnings

import pytest

import siliconize
from siliconize.frontend import CompileError, compile_file
from siliconize.testbench import generate_inputs
from siliconize.types import SInt, UInt

from .helpers import ROOT, check_rtl, needs_sim, write_design

MAIN = '''
def f(a, b):
    return a * 3 - b

if __name__ == "__main__":
    for x, y in [(0, 0), (100, -20), (255, 50)]:
        print(f(x, y))
'''


def src(tmp_path, body, name="prog.py"):
    p = tmp_path / name
    p.write_text(textwrap.dedent(body))
    return p


def types(graph):
    return [n.attrs["type"] for n in graph.inputs]


def test_annotated_is_unchanged(tmp_path):
    p = src(tmp_path, '''
        from siliconize import UInt
        def f(a: UInt[8], b: UInt[8]) -> UInt[10]:
            return a + b
        if __name__ == "__main__":
            f(1, 2)
        ''')
    g, _ = compile_file(p, "f", observe=True)
    assert types(g) == [UInt[8], UInt[8]] and not g.warnings and not getattr(g, "unproven", None)


def test_unannotated_widths_from_main_block(tmp_path):
    g, _ = compile_file(src(tmp_path, MAIN), "f", observe=True)
    assert types(g) == [UInt[8], SInt[7]]
    assert any("3 observed call(s)" in n for n in g.unproven)
    assert g.warnings[0].startswith("UNPROVEN")


def test_margin_and_observed_calls_in_other_functions(tmp_path):
    p = src(tmp_path, '''
        def f(a, b):
            return a + b
        def run():
            return f(3, -4) + f(7, 1)
        run()
        ''')
    g, _ = compile_file(p, "f", observe=True, margin=1)
    assert types(g) == [UInt[3 + 1], SInt[3 + 1]]


def test_no_calls_gives_the_default_with_a_warning(tmp_path):
    p = src(tmp_path, '''
        def f(a, b) -> int:
            return a + b
        ''')
    g, _ = compile_file(p, "f", observe=True)
    assert types(g) == [SInt[32], SInt[32]]
    assert sum("never calls f()" in w for w in g.warnings) == 2
    assert "'a'" in g.warnings[0] and "annotate" in g.warnings[0]


def test_mixed_annotated_and_unannotated(tmp_path):
    p = src(tmp_path, '''
        from siliconize import UInt
        def f(a, s: UInt[2]):
            return (a << s) + 1
        if __name__ == "__main__":
            f(5, 3); f(-2, 0)
        ''')
    g, _ = compile_file(p, "f", observe=True)
    assert types(g) == [SInt[4], UInt[2]]


def test_examples_file_is_run_only_when_named(tmp_path):
    p = src(tmp_path, "def f(a, b):\n    return a - b\n")
    t = src(tmp_path, f'''
        import sys
        sys.path.insert(0, {str(tmp_path)!r})
        from prog import f
        f(200, 3)
        ''', "calls.py")
    g, _ = compile_file(p, "f", observe=True)
    assert types(g) == [SInt[32], SInt[32]]  # the test file was not run
    g, _ = compile_file(p, "f", observe=True, examples_files=[t])
    assert types(g) == [UInt[8], UInt[2]]


def test_array_argument_is_a_clear_error(tmp_path):
    p = src(tmp_path, '''
        def f(xs):
            return xs[0]
        f([1, 2])
        ''')
    with pytest.raises(CompileError, match="not a Python int"):
        compile_file(p, "f", observe=True)


def test_failing_main_keeps_calls_seen(tmp_path):
    p = src(tmp_path, MAIN + "    raise RuntimeError('boom')\n")
    g, _ = compile_file(p, "f", observe=True)
    assert types(g) == [UInt[8], SInt[7]]


def test_cli_infers_from_main_block_and_marks_files_unproven(tmp_path):
    p = src(tmp_path, MAIN)
    with pytest.raises(CompileError, match="needs a hardware type annotation"):
        compile_file(p, "f")  # the library call alone runs no program
    r = subprocess.run([sys.executable, "-m", "siliconize", str(p), "--top", "f", "-o", str(tmp_path / "o")],
                       capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stderr
    assert "UNPROVEN" in r.stderr
    assert (tmp_path / "o" / "f.v").read_text().startswith("// UNPROVEN PORT WIDTHS")


def test_api_compile_without_calls_warns_default(tmp_path):
    p = src(tmp_path, "def g(a) -> int:\n    return a + 1\n")
    import importlib.util
    spec = importlib.util.spec_from_file_location("m11d_g", p)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["m11d_g"] = mod
    spec.loader.exec_module(mod)
    with pytest.warns(UserWarning, match="never calls g"):
        design = siliconize.compile(mod.g)
    assert types(design.graph) == [SInt[32]]


@needs_sim
def test_inferred_design_rtl_matches_python(tmp_path):
    g, compiler = compile_file(src(tmp_path, MAIN), "f", observe=True)
    inputs, _ = generate_inputs(g, 300, 1)
    write_design(tmp_path, g, compiler.module.f, inputs)
    check_rtl(tmp_path, g.name)
