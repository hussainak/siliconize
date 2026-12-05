# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""NumPy types in siliconize programs: hardware == the function run with real NumPy.

* every operator at every integer width and every signed/unsigned/bool/Python-int mix, against
  NumPy itself (wrap-around, NEP 50 promotion, floor division and shifts of negatives, x // 0);
* a library of NumPy programs: IR == NumPy, Verilator RTL simulation == NumPy, portable Verilog;
* Xilinx XST netlists of NumPy designs == NumPy (ISE in Docker);
* everything NumPy would reject, or whose meaning is unclear, is a CompileError;
* prototyping mode: ``siliconize.compile(fn, example_args=...)`` is flagged UNPROVEN everywhere.
"""

from __future__ import annotations

import itertools
import operator
import random
import shutil
import subprocess
import sys
import warnings

import pytest

np = pytest.importorskip("numpy")

import siliconize  # noqa: E402
from siliconize import NDArray, SInt, UInt  # noqa: E402
from siliconize.api import UnprovenWidthWarning  # noqa: E402
from siliconize.frontend import CompileError, Compiler, compile_file  # noqa: E402
from siliconize.np_lower import NDArrayType, NpScalarType, np_annotation  # noqa: E402
from siliconize.portability import lint_portable  # noqa: E402
from siliconize.testbench import call_python, emit_testbench, generate_inputs, golden_outputs, vector_file  # noqa: E402
from siliconize.verilog import emit_verilog  # noqa: E402
from tests.helpers import EXAMPLES, HERE, ROOT, check_rtl, ise_unavailable, needs_sim, write_design  # noqa: E402  (absolute: siliconize.compile loads this file standalone)

PROGRAMS = HERE / "numpy_programs.py"
NAMES = [f.__name__ for f in __import__("tests.numpy_programs", fromlist=["ALL"]).ALL]



def _check_ir(graph, fn, inputs):
    expected = golden_outputs(fn, graph, inputs)
    for args, exp in zip(inputs, expected):
        got = graph.interpret(*args)
        got = got if isinstance(got, tuple) else (got,)
        assert got == exp, f"{graph.name}{args}: hardware model gives {got}, NumPy gives {exp}"
    return expected


# -- annotations and the golden-model plumbing -----------------------------------------------------

def test_annotations():
    assert isinstance(np_annotation(np.int8), NpScalarType) and np_annotation(np.uint64).hw == UInt[64]
    assert np_annotation(np.bool_).hw == UInt[1] and np_annotation(np.int16).hw == SInt[16]
    assert np_annotation(int) is None and np_annotation(UInt[8]) is None
    t = NDArray[np.int8, (2, 3)]
    assert isinstance(t, NDArrayType) and t.length == 6 and t.shape == (2, 3) and repr(t) == "NDArray[np.int8, (2, 3)]"
    assert NDArray[np.uint16, 4].shape == (4,) and repr(NDArray[np.uint16, 4]) == "NDArray[np.uint16, 4]"
    assert str(np_annotation(np.float32)) == "np.float32"   # a float port (siliconize.floats)
    assert repr(NDArray[np.float32, 4]) == "NDArray[np.float32, 4]" and NDArray[np.float32, 4].elem == UInt[32]
    with pytest.raises(ValueError, match="only np.float16"):
        NDArray[np.longdouble, 4]
    with pytest.raises(ValueError, match="fixed shape"):
        np_annotation(np.ndarray)
    with pytest.raises(ValueError):
        NDArray[np.int8, 0]


def test_golden_model_gets_numpy_values():
    """The function is called with NumPy scalars/arrays of the annotated dtype and shape."""
    graph, compiler = compile_file(PROGRAMS, "broadcast")
    seen = []

    def spy(m, v):
        seen.append((type(m), m.dtype, m.shape, type(v), v.dtype))
        return compiler.module.broadcast(m, v)

    out = call_python(spy, graph, (1, -2, 3, -4, 5, -128, 255, 0, 7))
    assert seen == [(np.ndarray, np.dtype(np.int8), (2, 3), np.ndarray, np.dtype(np.uint8))]
    assert out == tuple(int(x) for x in (np.array([[1, -2, 3], [-4, 5, -128]], np.int8)
                                          * np.array([255, 0, 7], np.uint8) + 1).ravel())
    graph, compiler = compile_file(PROGRAMS, "wrap_i8")
    assert call_python(lambda a, b: (type(a), type(b)) == (np.int8, np.int8) and a + b, graph, (127, 1)) == (-128,)


def test_ports_are_one_per_element():
    graph, _ = compile_file(PROGRAMS, "matmul_2d")
    assert [n.name for n in graph.inputs] == [f"a_{i}" for i in range(6)] + [f"b_{i}" for i in range(6)]
    assert [name for name, _, _ in graph.outputs] == [f"result_{i}" for i in range(4)]
    assert all(t == SInt[16] for _, _, t in graph.outputs) and graph.arg_shapes == [6, 6]


# -- operators x dtypes, against NumPy itself ------------------------------------------------------------

DTYPES = ["int8", "uint8", "int16", "uint16", "int32", "uint32", "int64", "uint64", "bool"]
INT_OPERANDS = [3, -3, 200]  # Python ints are "weak" (NEP 50)
BINOPS = {"+": operator.add, "-": operator.sub, "*": operator.mul, "//": operator.floordiv, "%": operator.mod,
          "&": operator.and_, "|": operator.or_, "^": operator.xor, "<<": operator.lshift, ">>": operator.rshift,
          "<": operator.lt, "==": operator.eq}


def _corners(dt) -> list:
    if dt.kind == "b":
        return [0, 1]
    info = np.iinfo(dt)
    vals = {info.min, info.max, 0, 1, 2, 7, info.max - 1, info.min + 1, info.max // 2}
    if dt.kind == "i":
        vals |= {-1, -2, -7, info.min // 2}
    return sorted(vals)


def _numpy_outcome(dl, right, sym):
    """(result dtype or None, NumPy raised?) for `left OP right`."""
    a = np.dtype(dl).type(1)
    b = right if isinstance(right, int) else np.dtype(right).type(1)
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")
        try:
            r = BINOPS[sym](a, b)
        except Exception:  # noqa: BLE001 - NumPy rejects it: so must the compiler
            return None, True
    dt = np.asarray(r).dtype
    return dt, dt.kind not in "iub"


def _matrix_cases():
    cases = []
    for dl in DTYPES:
        for right in DTYPES + INT_OPERANDS:
            for sym in BINOPS:
                cases.append((dl, right, sym))
    return cases


MATRIX = _matrix_cases()


@pytest.fixture(scope="module")
def matrix_compilers(tmp_path_factory):
    """One module per left dtype with a function per (right operand, operator)."""
    root = tmp_path_factory.mktemp("np_matrix")
    compilers = {}
    for dl in DTYPES:
        lines = ["import numpy as np", ""]
        for k, (l2, right, sym) in enumerate(MATRIX):
            if l2 != dl:
                continue
            dt, raises = _numpy_outcome(dl, right, sym)
            ret = f"np.{dt.name if dt is not None and dt.kind != 'b' else 'bool_'}" if not raises else "np.int64"
            ann_l = "np.bool_" if dl == "bool" else f"np.{dl}"
            if isinstance(right, int):
                lines += [f"def f{k}(a: {ann_l}) -> {ret}:", f"    return a {sym} {right}", ""]
            else:
                ann_r = "np.bool_" if right == "bool" else f"np.{right}"
                lines += [f"def f{k}(a: {ann_l}, b: {ann_r}) -> {ret}:", f"    return a {sym} b", ""]
        path = root / f"m_{dl}.py"
        path.write_text("\n".join(lines))
        compilers[dl] = Compiler(path)
    return compilers


@pytest.mark.parametrize("dl", DTYPES)
def test_operator_matrix(matrix_compilers, dl):
    """Every operator on every dtype pair (and weak Python ints) computes exactly what NumPy computes,
    including wrap-around at every width, mixed signedness, x // 0, negative and huge shift amounts;
    whatever NumPy rejects (or computes in float64) is a compile error."""
    compiler = matrix_compilers[dl]
    rng = random.Random(5)
    checked = rejected = 0
    for k, (l2, right, sym) in enumerate(MATRIX):
        if l2 != dl:
            continue
        name = f"f{k}"
        _, raises = _numpy_outcome(dl, right, sym)
        if raises:
            with pytest.raises(CompileError):
                compiler.compile(name)
            rejected += 1
            continue
        try:
            graph = compiler.compile(name)
        except CompileError as exc:
            # a Python int operand that does not fit the dtype: NumPy raises OverflowError for it
            assert isinstance(right, int) and "out of bounds" in str(exc), f"{dl} {sym} {right}: {exc}"
            with pytest.raises(OverflowError):
                BINOPS[sym](np.dtype(dl).type(1), right)
            rejected += 1
            continue
        types = [n.attrs["type"] for n in graph.inputs]
        corner_sets = [[v for v in _corners(np.dtype(dl if i == 0 else right)) if t.fits(v)]
                       for i, t in enumerate(types)]
        inputs = list(itertools.product(*corner_sets))
        inputs += [tuple(rng.randint(t.min, t.max) for t in types) for _ in range(150)]
        _check_ir(graph, getattr(compiler.module, name), inputs)
        checked += 1
    assert checked > 50 and rejected > 0


@pytest.mark.parametrize("dt", DTYPES)
def test_unary_matrix(tmp_path, dt):
    ann = "np.bool_" if dt == "bool" else f"np.{dt}"
    src = ["import numpy as np"]
    ops = {"u_neg": "-a", "u_inv": "~a", "u_abs": "abs(a)", "u_pos": "+a", "u_not": "not a", "u_sq": "a ** 2"}
    expect = {}
    for name, expr in ops.items():
        a = np.dtype(dt).type(1)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                r = eval(expr, {"a": a})  # noqa: S307
            expect[name] = "bool" if isinstance(r, bool) else ("bool_" if r.dtype.kind == "b" else r.dtype.name)
        except TypeError:
            expect[name] = None
        ret = {None: "np.int64", "bool": "bool"}.get(expect[name], f"np.{expect[name]}")
        src += [f"def {name}(a: {ann}) -> {ret}:", f"    return {expr}"]
    p = tmp_path / "u.py"
    p.write_text("\n".join(src) + "\n")
    compiler = Compiler(p)
    for name in ops:
        if expect[name] is None:
            with pytest.raises(CompileError):
                compiler.compile(name)
            continue
        graph = compiler.compile(name)
        inputs, _ = generate_inputs(graph, 300, seed=2)
        _check_ir(graph, getattr(compiler.module, name), inputs + [(v,) for v in _corners(np.dtype(dt))])


# -- a library of NumPy programs -------------------------------------------------------------------------

@pytest.mark.parametrize("name", NAMES)
def test_ir_matches_numpy(name):
    graph, compiler = compile_file(PROGRAMS, name)
    inputs, _ = generate_inputs(graph, 1500, seed=11)
    expected = _check_ir(graph, getattr(compiler.module, name), inputs)
    assert len(set(expected)) > 1 or name in ("powers",)  # the outputs actually vary
    assert not graph.warnings, graph.warnings


@pytest.mark.parametrize("name", NAMES)
def test_portable_verilog(name):
    graph, _ = compile_file(PROGRAMS, name)
    problems = lint_portable(emit_verilog(graph))
    assert not problems, "\n".join(problems)


def test_wrapping_hardware_is_narrow():
    """Wrapping in the dtype keeps hardware at the dtype's width (no wider than NumPy's)."""
    graph, _ = compile_file(PROGRAMS, "wrap_i8")
    assert max(n.width for n in graph.live_nodes()) <= 16  # the 8x8 product before it wraps
    assert graph.outputs[0][1].type == SInt[8]
    graph, _ = compile_file(PROGRAMS, "python_int_stays_python")
    assert graph.outputs[0][1].hi == 127 + 63 * 63 * 4  # Python ints never wrap


# a representative set (every program is checked against NumPy in the IR above; RTL simulation of
# each takes ~10 s, so the set covers every kind of lowering once)
SIM_NAMES = ["wrap_i8", "wrap_u16", "wrap_i64", "wrap_u64", "promote_i8_u8", "promote_u32_i32", "weak_python_ints",
             "floordiv_mod", "floordiv_mixed", "shifts", "shifts_unsigned", "powers", "unary", "compares",
             "bool_logic", "control", "accumulate", "broadcast", "matmul_2d", "reductions", "saturate",
             "runtime_index", "build_and_update", "any_all"]


@needs_sim
@pytest.mark.parametrize("name", SIM_NAMES)
def test_rtl_simulation_matches_numpy(tmp_path, name):
    graph, compiler = compile_file(PROGRAMS, name)
    inputs, _ = generate_inputs(graph, 400, seed=3)
    write_design(tmp_path, graph, getattr(compiler.module, name), inputs)
    check_rtl(tmp_path, name)


EXAMPLE_TOPS = [("numpy_dot", "dot"), ("numpy_dot", "dot_wrapping"), ("numpy_dot", "matvec"),
                ("numpy_saturate", "requantize")]


@pytest.mark.parametrize("example, top", EXAMPLE_TOPS)
def test_examples_match_numpy(example, top):
    graph, compiler = compile_file(EXAMPLES / f"{example}.py", top)
    inputs, _ = generate_inputs(graph, 3000, seed=9)
    expected = _check_ir(graph, getattr(compiler.module, top), inputs)
    assert not graph.warnings and len(set(expected)) > 100
    assert not lint_portable(emit_verilog(graph))


def test_saturate_example_saturates():
    graph, compiler = compile_file(EXAMPLES / "numpy_saturate.py")
    x = (-32768, -100, 50, 32767)
    assert graph.interpret(*x) == (-128, -121, 60, 127)
    assert tuple(int(v) for v in compiler.module.requantize(np.array(x, np.int16))) == (-128, -121, 60, 127)


def test_dot_wrapping_example_wraps_like_numpy():
    graph, compiler = compile_file(EXAMPLES / "numpy_dot.py", "dot_wrapping")
    x = (1, -2, 3, 127)
    want = int(compiler.module.dot_wrapping(np.array(x, np.int8), np.array(x, np.int8)))
    assert graph.interpret(*(x + x)) == want == (16143 + 128) % 256 - 128


@needs_sim
@pytest.mark.parametrize("example, top", EXAMPLE_TOPS)
def test_examples_rtl_simulation(tmp_path, example, top):
    graph, compiler = compile_file(EXAMPLES / f"{example}.py", top)
    inputs, _ = generate_inputs(graph, 2000, seed=4)
    write_design(tmp_path, graph, getattr(compiler.module, top), inputs)
    check_rtl(tmp_path, top, lint_first=False)


def test_cli_compiles_numpy_example(tmp_path):
    from siliconize.cli import main

    assert main([str(EXAMPLES / "numpy_saturate.py"), "-o", str(tmp_path)]) == 0
    assert (tmp_path / "requantize.v").exists() and "UNPROVEN" not in (tmp_path / "requantize.v").read_text()


# -- Xilinx XST netlists (ISE in Docker) ---------------------------------------------------------------

ISE_CASES = [(EXAMPLES / "numpy_dot.py", "matvec"), (EXAMPLES / "numpy_saturate.py", "requantize"),
             (PROGRAMS, "floordiv_mod"), (PROGRAMS, "shifts")]


@pytest.mark.skipif(ise_unavailable() is not None, reason=str(ise_unavailable()))
@pytest.mark.parametrize("source, top", ISE_CASES, ids=[t for _, t in ISE_CASES])
def test_ise_netlist_matches_numpy(source, top, ise_dir):
    """The circuit Xilinx XST builds from a NumPy design computes what NumPy computes."""
    from siliconize.vendors import ise

    graph, compiler = compile_file(source, top)
    d = ise_dir
    inputs, _ = generate_inputs(graph, 300, seed=6)
    outputs = golden_outputs(getattr(compiler.module, top), graph, inputs)
    (d / f"{top}.v").write_text(emit_verilog(graph))
    (d / f"{top}_vectors.hex").write_text(vector_file(graph, inputs, outputs))
    (d / "tb.v").write_text(emit_testbench(graph, len(inputs), f"{top}_vectors.hex"))
    r = ise.netlist_check(d, f"{top}.v", top, "tb.v")
    assert r.ok, r.summary


# -- what is rejected -------------------------------------------------------------------------------------

HEAD = "import numpy as np\nfrom siliconize import NDArray, UInt, SInt\nW = np.array([1, 2], dtype=np.int8)\n"
I8 = "a: np.int8"
A4 = "x: NDArray[np.int8, 4]"


@pytest.mark.parametrize("src, message", [
    # NEP 50: a Python int that does not fit the NumPy dtype raises OverflowError in NumPy
    (f"def f({I8}) -> np.int8:\n    return a + 200\n", "out of bounds for int8"),
    ("def f(a: np.uint8) -> np.uint8:\n    return a + (-1)\n", "out of bounds for uint8"),
    (f"def f({I8}, n: UInt[8]) -> np.int8:\n    return a * n\n", "may be out of bounds"),
    (f"def f(n: UInt[8]) -> np.int8:\n    return np.int8(n)\n", "may be out of bounds"),
    (f"def f({A4}) -> np.int8:\n    return np.maximum(x, 300)[0]\n", "out of bounds"),
    (f"def f({A4}, v: np.int16) -> NDArray[np.int8, 4]:\n    y = x.copy()\n    y[0] = v\n    return y\n",
     "out of bounds"),
    # NumPy computes in floating point or refuses
    ("def f(a: np.int64, b: np.uint64) -> np.int64:\n    return a + b\n", "float"),
    (f"def f({I8}, b: np.int8) -> np.int8:\n    return a / b\n", "float64"),
    (f"def f({I8}) -> np.int8:\n    return a + 1.5\n", "floats"),
    ("def f(p: np.bool_, q: np.bool_) -> np.bool_:\n    return p - q\n", "does not support"),
    ("def f(p: np.bool_) -> np.bool_:\n    return -p\n", "unary -"),
    (f"def f({I8}, b: np.int8) -> np.int8:\n    return a ** b\n", "constant exponent"),
    (f"def f({I8}) -> np.int8:\n    return a ** -1\n", "negative integer powers"),
    (f"def f({A4}) -> np.int8:\n    return x.mean()\n", "not supported"),
    (f"def f({A4}) -> np.int8:\n    return np.sin(x)[0]\n", "not supported in hardware"),
    # a value whose NumPy type depends on the branch taken, where the type matters
    (f"def f({I8}) -> np.int8:\n    r = a if a > 0 else 0\n    return r + 1\n", "depends on the branch"),
    (f"def f({I8}, b: np.int16) -> np.int16:\n    r = a if a > 0 else b\n    return r * 2\n", "depends on the branch"),
    # Python bools mixed with np.bool_ / used as array indexes
    ("def f(p: np.bool_, n: UInt[1]) -> np.int64:\n    return p + n\n", "Python bool/int"),
    (f"def f({A4}, i: UInt[2]) -> np.int8:\n    return x[i > 1]\n", "Python bool"),
    (f"def f({A4}) -> np.int8:\n    return x[True]\n", "mask"),
    # defaults NumPy would pick from Python values
    (f"def f({I8}) -> np.int8:\n    z = np.zeros(4)\n    return a\n", "dtype"),
    (f"def f({I8}) -> np.int8:\n    return np.array([a, 1])[0]\n", "dtype"),
    (f"def f({A4}) -> np.int64:\n    return np.dot(x, 3)\n", "needs NumPy arrays"),
    (f"def f({A4}) -> NDArray[np.int8, 4]:\n    return x + [1, 2, 3, 4]\n", "Python list"),
    (f"def f({I8}, n: UInt[1]) -> np.int64:\n    return np.where(a > 0, n, 2)\n", "bool or an int"),
    # arrays: truthiness, shapes, indexes
    (f"def f({A4}) -> np.int8:\n    if x > 0:\n        return x[0]\n    return x[1]\n", "ambiguous"),
    (f"def f({A4}, y: NDArray[np.int8, 3]) -> NDArray[np.int8, 4]:\n    return x + y\n", "broadcast"),
    (f"def f({A4}, y: NDArray[np.int8, 3]) -> np.int8:\n    return np.dot(x, y)\n", "not aligned"),
    (f"def f({A4}) -> np.int8:\n    return x.reshape(3, 2)[0, 0]\n", "NumPy raises"),
    (f"def f({A4}, i: UInt[3]) -> np.int8:\n    return x[i]\n", "IndexError"),
    (f"def f({A4}) -> np.int8:\n    return x[1, 2]\n", "too many indices"),
    # aliasing: views share memory in NumPy
    (f"def f({A4}) -> NDArray[np.int8, 4]:\n    y = x\n    y[0] = 1\n    return x\n", "another name"),
    (f"def f({A4}) -> NDArray[np.int8, 4]:\n    v = x[1:3]\n    v[0] = 1\n    return x\n", "another name"),
    (f"def f({A4}) -> NDArray[np.int8, 4]:\n    v = x.reshape(2, 2)\n    v += 1\n    return x\n", "another name"),
    (f"def f({A4}) -> np.int8:\n    W[0] = 1\n    return x[0]\n", "module-level"),
    (f"def f({A4}) -> NDArray[np.int8, 4]:\n    m = x.reshape(2, 2)\n    m[0][1] = 3\n    return x\n", "a[i, j]"),
    ("def f(u: NDArray[np.uint8, 2], s: NDArray[np.int8, 2]) -> NDArray[np.uint8, 2]:\n    u += s\n    return u\n",
     "same_kind"),
    # annotations
    ("def f(a: np.ndarray) -> np.int8:\n    return 0\n", "fixed shape"),
    # multi-cycle designs: the loop keeps the type its variables have before it (tests/test_numpy_loops.py)
    (f"def f({I8}) -> np.int8:\n    x = np.int8(1)\n    while a > 0:\n        x = x + np.int16(a)\n        a -= 1\n"
     "    return x\n", "NumPy would change its type"),
])
def test_errors(tmp_path, src, message):
    p = tmp_path / "prog.py"
    p.write_text(HEAD + src)
    with pytest.raises(CompileError, match=message) as exc:
        compile_file(p, "f")
    assert "prog.py:" in str(exc.value)  # points at the source line


def test_numpy_semantics_that_are_accepted(tmp_path):
    """Things NumPy defines that Python ints would not: x // 0 == 0, shifts by >= the width."""
    p = tmp_path / "prog.py"
    p.write_text(HEAD + "def f(a: np.int8, b: np.int8) -> np.int8:\n    return a // 0 + (a << 9) + (b >> 100)\n")
    graph, compiler = compile_file(p, "f")
    assert any("by zero gives 0" in w for w in graph.warnings)
    for a, b in [(5, -3), (-128, 127), (0, -1)]:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            want = int(compiler.module.f(np.int8(a), np.int8(b)))
        assert graph.interpret(a, b) == want == (-1 if b < 0 else 0)


def test_local_annotation_never_converts(tmp_path):
    p = tmp_path / "prog.py"
    p.write_text(HEAD + "def f(a: np.int8) -> np.int16:\n    x: np.int16 = a * 2\n    return x\n")
    graph, compiler = compile_file(p, "f")
    assert any("annotations do not convert" in w for w in graph.warnings)
    with np.errstate(over="ignore"):
        assert graph.interpret(100) == int(compiler.module.f(np.int8(100))) == -56


def test_copy_then_modify_is_fine(tmp_path):
    p = tmp_path / "prog.py"
    p.write_text(HEAD + "def f(x: NDArray[np.int8, 4]) -> NDArray[np.int8, 4]:\n"
                 "    y = x.copy()\n    y[1:3] += 1\n    y[-1] = W[1]\n    return y\n")
    graph, compiler = compile_file(p, "f")
    inputs, _ = generate_inputs(graph, 500, seed=1)
    _check_ir(graph, compiler.module.f, inputs)


# -- prototyping mode: widths from example inputs (UNPROVEN) ---------------------------------------------

def proto_scale(a: int, b: int):
    return a * 3 - b


def proto_divide(a: int, b: int):
    return a // b


def proto_annotated(a: int, s: UInt[2]) -> int:
    return (a << s) + 1


def test_compile_with_example_args_is_unproven():
    with pytest.warns(UnprovenWidthWarning, match="UNPROVEN"):
        design = siliconize.compile(proto_scale, example_args=[(0, 0), (100, -20), (255, 50)])
    g = design.graph
    assert design.unproven and [n.attrs["type"] for n in g.inputs] == [UInt[8], SInt[7]]
    assert g.outputs[0][2] == g.outputs[0][1].type  # exact result width for those ports
    assert design.verilog.startswith("// UNPROVEN PORT WIDTHS")
    inputs, _ = generate_inputs(g, 500, seed=1)
    _check_ir(g, proto_scale, inputs)  # still exact for every input that fits the ports


def test_compile_example_margin_and_annotations():
    with pytest.warns(UnprovenWidthWarning):
        design = siliconize.compile(proto_annotated, example_args=[(-5, 1), (9, 3)], margin=2)
    assert [n.attrs["type"] for n in design.graph.inputs] == [SInt[5 + 2], UInt[2]]
    assert any("+2 bit margin" in n for n in design.graph.unproven)


def test_compile_without_examples_is_the_normal_compiler(tmp_path):
    from tests.numpy_programs import dot_i8

    design = siliconize.compile(dot_i8)
    assert not design.unproven and "UNPROVEN" not in design.verilog
    files = design.write(tmp_path, vectors=50)
    assert "UNPROVEN" not in files["design"].read_text() and files["vectors"].exists()


@pytest.mark.parametrize("examples, message", [
    ([], "at least one"), ([(1,)], "argument"), ([(1.5, 2)], "not a Python int"), ([(1, 0)], None),
])
def test_compile_example_errors(examples, message):
    if message is None:  # the examples run as Python first: ZeroDivisionError here
        with pytest.raises(ValueError, match="ZeroDivisionError"):
            siliconize.compile(proto_divide, example_args=examples)
        return
    with pytest.raises(ValueError, match=message):
        siliconize.compile(proto_scale, example_args=examples)


def test_cli_example_args_marks_files(tmp_path):
    src = tmp_path / "proto.py"
    src.write_text("def scale(a: int, b: int):\n    return a * 3 - b\n")
    out = tmp_path / "out"
    r = subprocess.run([sys.executable, "-m", "siliconize", str(src), "-o", str(out), "--example-args",
                        "[(0, 0), (100, -20), (255, 50)]"], capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stderr
    assert "warning: UNPROVEN" in r.stderr
    assert (out / "scale.v").read_text().startswith("// UNPROVEN PORT WIDTHS")
    assert (out / "tb_scale.v").read_text().startswith("// UNPROVEN PORT WIDTHS")
    r = subprocess.run([sys.executable, "-m", "siliconize", str(src), "-o", str(out), "--strict", "--example-args",
                        "[(1, 2)]"], capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 1  # --strict refuses unproven widths


def test_siliconize_works_without_numpy(tmp_path):
    """NumPy is optional: blocking it must not break siliconize (or the NDArray import)."""
    code = ("import sys; sys.modules['numpy'] = None\n"
            "from siliconize import NDArray, compile\n"
            "from siliconize.frontend import compile_file\n"
            "from siliconize.testbench import generate_inputs, golden_outputs\n"
            f"g, c = compile_file({str(EXAMPLES / 'neuron.py')!r})\n"
            "ins, _ = generate_inputs(g, 50, 1)\n"
            "assert [g.interpret(*a) for a in ins] == golden_outputs(c.module.layer, g, ins)\n"
            "print('ok')\n")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0 and "ok" in r.stdout, r.stderr


# -- random expressions: whatever compiles must equal NumPy ---------------------------------------------

_FUZZ_PARAMS = "a: np.int8, b: np.uint8, c: np.int16, d: np.uint32, n: UInt[4], p: np.bool_"
_FUZZ_LEAVES = ["a", "b", "c", "d", "n", "p", "3", "-2", "1", "np.int16(-300)", "np.uint8(200)"]
_FUZZ_BIN = ["+", "-", "*", "//", "%", "&", "|", "^", "<<", ">>"]
_FUZZ_OK_ERRORS = ("out of bounds", "depends on the branch", "does not support", "floating point",
                   "Python bool", "not supported", "bool or an int",
                   "divisor may be zero", "divisor is zero", "shift amount may be negative", "negative shift")


def _fuzz_expr(rng, depth):
    if depth == 0 or rng.random() < 0.2:
        return rng.choice(_FUZZ_LEAVES)
    r = rng.random()
    if r < 0.12:
        return f"{rng.choice(['-', '~', 'abs'])}({_fuzz_expr(rng, depth - 1)})"
    if r < 0.22:
        cmp_ = rng.choice(["<", "==", ">="])
        x = _fuzz_expr(rng, depth - 1)
        return f"np.where({_fuzz_expr(rng, depth - 1)} {cmp_} {_fuzz_expr(rng, depth - 1)}, {x}, {x} + 1)"
    if r < 0.3:
        return f"np.{rng.choice(['int8', 'uint16', 'int32'])}({_fuzz_expr(rng, depth - 1)})"
    return f"({_fuzz_expr(rng, depth - 1)} {rng.choice(_FUZZ_BIN)} {_fuzz_expr(rng, depth - 1)})"


def test_random_expressions(tmp_path):
    """Random mixed-dtype expressions: whatever compiles computes exactly what NumPy computes, and
    everything else is a compile error of an expected kind."""
    rng = random.Random(2026)
    sample = dict(a=np.int8(-7), b=np.uint8(200), c=np.int16(1234), d=np.uint32(4000000000), n=5, p=np.True_)
    funcs = []
    while len(funcs) < 150:
        expr = _fuzz_expr(rng, 3)
        try:  # the declared result type is whatever NumPy computes for this expression
            with warnings.catch_warnings(), np.errstate(all="ignore"):
                warnings.simplefilter("ignore")
                r = eval(expr, {"np": np}, dict(sample))  # noqa: S307
        except (OverflowError, ValueError, TypeError, ZeroDivisionError):
            continue
        dt = np.asarray(r).dtype
        if dt.kind not in "iub" or isinstance(r, (int, bool)) or np.ndim(r) != 0:
            continue
        funcs.append((expr, "np.bool_" if dt.kind == "b" else f"np.{dt.name}"))
    src = ["import numpy as np", "from siliconize import UInt", ""]
    for k, (expr, ret) in enumerate(funcs):
        src += [f"def e{k}({_FUZZ_PARAMS}) -> {ret}:", f"    return {expr}", ""]
    path = tmp_path / "fuzz.py"
    path.write_text("\n".join(src))
    compiler = Compiler(path)
    compiled = 0
    for k, (expr, _) in enumerate(funcs):
        try:
            graph = compiler.compile(f"e{k}")
        except CompileError as exc:
            assert any(m in exc.message for m in _FUZZ_OK_ERRORS), f"{expr}: {exc}"
            continue
        inputs, _ = generate_inputs(graph, 150, seed=k)
        expected = golden_outputs(getattr(compiler.module, f"e{k}"), graph, inputs)
        for args, exp in zip(inputs, expected):
            got = graph.interpret(*args)
            assert (got,) == exp, f"{expr} at {args}: hardware model {got}, NumPy {exp}"
        compiled += 1
    assert compiled >= 75, compiled
