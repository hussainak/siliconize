# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""M16.2: NumPy integer scalars and fixed-shape arrays in hardware (`while`) loops.  They are loop-carried registers
of the dtype's width, wrapping as NumPy wraps (the golden model is the function run with real NumPy).  Python = the
cycle-accurate model = RTL simulation = the simulated board; the vendor netlist with `-m hardware`."""

from __future__ import annotations

import warnings

import pytest

np = pytest.importorskip("numpy")

from siliconize import device, steps  # noqa: E402
from siliconize.frontend import CompileError, compile_file  # noqa: E402
from siliconize.portability import lint_portable  # noqa: E402
from siliconize.sequential import SeqGraph  # noqa: E402
from siliconize.testbench import generate_inputs, golden_outputs  # noqa: E402
from siliconize.verilog import emit_verilog  # noqa: E402

from . import numpy_loop_programs  # noqa: E402
from .helpers import HERE, check_rtl, ise_unavailable, needs_sim, write_design  # noqa: E402

SOURCE = HERE / "numpy_loop_programs.py"
NAMES = [f.__name__ for f in numpy_loop_programs.ALL]


@pytest.mark.parametrize("name", NAMES)
def test_cycle_model_equals_numpy(name):
    graph, compiler = compile_file(SOURCE, name)
    assert isinstance(graph, SeqGraph) and graph.stages and not graph.warnings
    inputs, _ = generate_inputs(graph, 600, seed=11)
    fn = getattr(compiler.module, name)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        expected = golden_outputs(fn, graph, inputs)
    for args, want in zip(inputs, expected):
        got, cycles = graph.run(*args)
        assert (got if isinstance(got, tuple) else (got,)) == want, f"{name}{args}"
        assert 1 <= cycles <= graph.max_latency
    assert len(set(expected)) > 1                                  # the results vary


def test_registers_are_as_wide_as_the_dtype():
    def state(name):
        st = compile_file(SOURCE, name)[0].stages[0]
        return sorted(r.width for r, is_state in zip(st.regs, st.is_state) if is_state)

    assert state("wrap_sum") == [8, 8]                 # the int8 accumulator and the uint8 counter
    assert state("lfsr_block") == [8] * 5              # four array elements and the counter
    assert state("scale_rounds") == [8] + [16] * 3     # the counter and the int16 array


@pytest.mark.parametrize("name", NAMES)
def test_portable_verilog(name):
    graph, _ = compile_file(SOURCE, name)
    assert not lint_portable(emit_verilog(graph))


@needs_sim
@pytest.mark.parametrize("name", NAMES)
def test_rtl_simulation_matches_numpy(tmp_path, name):
    graph, compiler = compile_file(SOURCE, name)
    inputs, _ = generate_inputs(graph, 300, seed=3)
    write_design(tmp_path, graph, getattr(compiler.module, name), inputs, latency=graph.max_latency)
    check_rtl(tmp_path, name)


@needs_sim
@pytest.mark.parametrize("name", ["lfsr_block", "numpy_loop_mix"])
def test_the_simulated_board_matches_numpy(name, tmp_path, capsys):
    from siliconize.cli import main

    assert main([str(SOURCE), "--top", name, "--board", "mojo_v3", "-o", str(tmp_path), "--sim", "--quick"]) == 0
    assert "board simulation (verilator" in capsys.readouterr().out
    dev = device.open(SOURCE, name, "fpga", port="sim", board="mojo_v3")
    try:
        assert device.check_against_python(dev, 60) > 0
    finally:
        dev.close()


@pytest.mark.skipif(ise_unavailable() is not None, reason=str(ise_unavailable()))
@pytest.mark.parametrize("name", ["lfsr_block", "numpy_loop_mix", "writes"])
def test_ise_netlist_matches_numpy(name, ise_dir):
    from siliconize.vendors import ise

    c = steps.compile_design(SOURCE, name, board="mojo_v3")
    built = steps.build_dataflow(c)
    gen = steps.write_dataflow(c, built, ise_dir, 40, 1)
    r = ise.netlist_check(ise_dir, gen.design, name, gen.tb)
    assert r.ok, r.summary


HEAD = "import numpy as np\nfrom siliconize import NDArray\n"


@pytest.mark.parametrize("body, message", [
    ("def f(a: np.int8) -> np.int8:\n    x = np.int8(1)\n    n = 0\n    while n < 3:\n        x = x + np.int16(a)\n        n += 1\n"
     "    return x\n", "np.int8 before the loop but np.int16 in it"),
    ("def f(a: np.int8) -> np.int8:\n    x = np.int8(1)\n    n = 0\n    while n < 3:\n        x = n\n        n += 1\n    return x\n",
     "np.int8 before the loop but a Python number"),
    ("def f(a: np.int8) -> np.int8:\n    x = 1\n    n = 0\n    while n < 3:\n        x = np.int8(a)\n        n += 1\n"
     "    return np.int8(x)\n", "Python number before the loop but a NumPy value"),
    ("def f(a: NDArray[np.int8, 2]) -> NDArray[np.int8, 2]:\n    x = a.copy()\n    n = 0\n    while n < 3:\n"
     "        x = x.astype(np.int16)\n        n += 1\n    return x\n", "changes length, shape or type|np.int8"),
])
def test_what_is_refused(tmp_path, body, message):
    p = tmp_path / "prog.py"
    p.write_text(HEAD + body)
    with pytest.raises(CompileError, match=message):
        compile_file(p, "f")
