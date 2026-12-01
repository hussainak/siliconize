# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""Arrays of floats (M14.5): Array[Float32, n], NDArray[np.float32, shape], lists of floats.

Python (the golden model: per-operation rounding, NumPy's own float arithmetic for NDArray) == the float-level IR ==
the lowered integer IR == Verilator RTL == the board design over the UART.
"""

import json
import re

import numpy as np
import pytest

from siliconize import floats
from siliconize.boards import bridge
from siliconize.frontend import CompileError, Compiler, compile_file
from siliconize.testbench import generate_inputs, golden_outputs
from .helpers import HERE, check_rtl, needs_sim, write_design

PROGRAMS = HERE / "float_array_programs.py"
NAMES = re.findall(r"^def (\w+)", PROGRAMS.read_text(), re.M)


def float_ir(source, name):
    compiler = Compiler(source)
    return compiler._compile(name), getattr(compiler.module, name)


def write(tmp_path, text):
    path = tmp_path / "p.py"
    path.write_text("import numpy as np\nfrom siliconize import *\n" + text)
    return path


def same_as_python(graph, fn, count=200, seed=5):
    inputs, _ = generate_inputs(graph, count, seed=seed)
    for args, want in zip(inputs, golden_outputs(fn, graph, inputs)):
        got = graph.interpret(*args)
        assert (got if isinstance(got, tuple) else (got,)) == want, args
    return len(inputs)


@pytest.mark.parametrize("name", NAMES)
def test_float_ir_matches_python(name):
    graph, fn = float_ir(PROGRAMS, name)
    assert same_as_python(graph, fn) > 10


@pytest.mark.parametrize("name", NAMES)
def test_hardware_ir_matches_python(name):
    """After the soft-float lowering the graph is integer logic only; it computes the same bits."""
    graph, compiler = compile_file(PROGRAMS, name)
    assert not any(n.op == "fop" for n in graph.live_nodes())
    same_as_python(graph, getattr(compiler.module, name), 60, seed=7)


def test_ports_are_one_float_port_per_element():
    graph, _ = float_ir(PROGRAMS, "dot4")
    ins, outs, in_bits, out_bits = bridge.port_fields(graph)
    assert [f["float"] for f in ins + outs] == [[8, 23]] * 9 and (in_bits, out_bits) == (256, 32)
    assert [n.name for n in graph.inputs] == [f"a_{i}" for i in range(4)] + [f"b_{i}" for i in range(4)]
    graph, _ = float_ir(PROGRAMS, "np_half_2d")
    ins, outs, *_ = bridge.port_fields(graph)
    assert [f["float"] for f in ins + outs] == [[5, 10]] * 9      # 4 + 1 in, 4 out
    graph, _ = float_ir(PROGRAMS, "np_compare")
    assert [f.get("float") for f in bridge.port_fields(graph)[1]] == [None] * 3


def test_layout_and_host_arguments():
    from siliconize.host import parse_arg, show

    graph, _ = float_ir(PROGRAMS, "scale")
    ins, outs, *_ = bridge.port_fields(graph)
    assert [f["float"] for f in ins] == [[8, 7]] * 4 and [f["float"] for f in outs] == [[8, 7]] * 3
    assert parse_arg("1.5", ins[0]) == 0x3FC0 and show(0x3FC0, outs[0]) == "1.5"


def test_python_golden_of_numpy_arrays_is_numpy():
    """The golden model passes real np.float32 arrays: the arithmetic is NumPy's, element by element."""
    graph, fn = float_ir(PROGRAMS, "np_mul_add_div")
    t = floats.FloatType(8, 23)
    x, y = [t.raw_of(v) for v in (1.1, 2.2, 3.3, 4.4)], [t.raw_of(v) for v in (0.3, 0.7, 1.9, 5.0)]
    (want,) = [golden_outputs(fn, graph, [tuple(x + y)])[0]]
    xs, ys = np.array([1.1, 2.2, 3.3, 4.4], np.float32), np.array([0.3, 0.7, 1.9, 5.0], np.float32)
    ref = xs * ys + np.float32(1.5) - xs / ys
    assert want == tuple(int(b) for b in ref.view(np.uint32))


def test_numpy_reductions_are_refused_and_the_reason_holds():
    """np.sum / np.dot / @ differ from a left-to-right loop in NumPy itself (pairwise blocks of 8, BLAS), which is why
    the compiler refuses them: Python's sum() is the supported, exactly specified accumulation."""
    rng = np.random.default_rng(1)
    a = (rng.standard_normal((200, 16)) * np.exp(rng.uniform(-6, 6, (200, 16)))).astype(np.float32)
    differs = 0
    for row in a:
        s = np.float32(0)
        for v in row:
            s = np.float32(s + v)
        differs += bool(np.sum(row) != s)
    assert differs > 0


# -- Verilator and the board ---------------------------------------------------------------------------------------

@needs_sim
@pytest.mark.parametrize("name", ["dot4", "np_mul_add_div", "pick", "store_at", "prefix", "np_half_2d",
                                  "np_compare"])
def test_rtl_simulation_matches_python(tmp_path, name):
    graph, compiler = compile_file(PROGRAMS, name)
    inputs, _ = generate_inputs(graph, 300, seed=3)
    write_design(tmp_path, graph, getattr(compiler.module, name), inputs)
    check_rtl(tmp_path, name)


@needs_sim
def test_board_level_uart_simulation_of_an_array_design(tmp_path):
    from siliconize.boards import mojo_v3
    from siliconize.tools import simulate
    from siliconize.verilog import emit_verilog

    graph, compiler = compile_file(PROGRAMS, "dot4")
    inputs, _ = generate_inputs(graph, 60, seed=2)
    outputs = golden_outputs(compiler.module.dot4, graph, inputs)
    (tmp_path / "d.v").write_text(emit_verilog(graph))
    files = mojo_v3.write_files(tmp_path, graph, "d.v", inputs, outputs)
    result = simulate(tmp_path, f"d.v {files['wrapper']}", files["tb"], "mojo_top", "verilator")
    assert result.ok, result.output[-2000:]
    lay = json.loads((tmp_path / files["layout"]).read_text())
    assert [f["float"] for f in lay["inputs"] + lay["outputs"]] == [[8, 23]] * 9


def test_device_api_takes_and_returns_float_arrays():
    from siliconize import device

    for target in ("python", "ir", "sim"):
        with device.open(PROGRAMS, "dot4", target=target) as dev:
            r = dev.dot4(1.0, 2.0, 3.0, 4.0, 0.5, 0.25, 2.0, -1.0)
            assert r == 3.0 and float(r) == 3.0
            assert device.check_against_python(dev, 100) > 0
    with device.open(PROGRAMS, "scale", target="ir") as dev:
        assert [float(v) for v in dev.scale(1.0, 2.0, 3.0, 0.5)] == [0.5, 1.0, 1.5]
    with device.open(PROGRAMS, "np_read_runtime", target="python") as dev:
        r = dev.np_read_runtime(1.0, 2.0, 3.0, 4.0, 1)
        assert [type(v) for v in r] == [np.float32] * 2 and [float(v) for v in r] == [3.0, 4.0]


# -- errors ---------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("src, message", [
    ("def f(x: NDArray[np.float32, 4]) -> np.float32:\n    return np.sum(x)\n", "pairwise"),
    ("def f(x: NDArray[np.float32, 4]) -> np.float32:\n    return x.sum()\n", "pairwise"),
    ("def f(x: NDArray[np.float32, 4], w: NDArray[np.float32, 4]) -> np.float32:\n    return np.dot(x, w)\n", "BLAS"),
    ("def f(x: NDArray[np.float32, (2, 2)], w: NDArray[np.float32, (2, 2)]) -> NDArray[np.float32, (2, 2)]:\n"
     "    return x @ w\n", "BLAS"),
    ("def f(x: NDArray[np.float32, 4]) -> NDArray[np.float32, 4]:\n    return np.maximum(x, 0.0)\n", "not supported"),
    ("def f(x: NDArray[np.float32, 4], y: NDArray[np.int8, 4]) -> NDArray[np.float32, 4]:\n    return x + y\n",
     "NumPy integer values cannot be mixed"),
    ("def f(x: NDArray[np.float32, 4], y: NDArray[np.float64, 4]) -> NDArray[np.float32, 4]:\n    return x + y\n",
     "no result format|NDArray\\[np.float32"),
    ("def f(x: NDArray[np.float32, 4]) -> NDArray[np.int8, 4]:\n    return x.astype(np.int8)\n", "saturate"),
    ("def f(x: NDArray[np.float32, 4]) -> NDArray[np.float32, 4]:\n    return x // 2.0\n", "not defined"),
    ("def f(x: NDArray[np.float32, 4], i: UInt[3]) -> np.float32:\n    return x[i]\n", "out of range"),
    ("def f(x: Array[Float32, 4], y: Array[BFloat16, 4]) -> Float32:\n    return Float16(x[0]) + y[0]\n", "no common format"),
    ("def f(x: Array[Float32, 4]) -> Array[UInt[8], 4]:\n    return x\n", "cannot be used as an integer"),
    ("def f(x: Array[Float32, 4]) -> Array[Float32, 3]:\n    return x\n", "declares an array of 3"),
])
def test_compile_errors(tmp_path, src, message):
    path = write(tmp_path, src)
    with pytest.raises(CompileError, match=message):
        compile_file(path, "f")
