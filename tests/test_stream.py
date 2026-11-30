# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""Streams: generators over Stream[T] -> valid/ready stream processors with back-pressure.

Every stream design is checked against the Python generator four ways: the compiler's bit-exact
model (run_stream), Verilator RTL simulation with random input gaps and output stalls (the
generated testbench and the Device API's sim target), the whole board design over UART (the
board-level testbench and the simulated board behind the host's link protocol), and, where ISE
is available, the Xilinx XST netlist.
"""

import shutil
from pathlib import Path

import pytest

import siliconize.device
from siliconize import Stream, UInt
from siliconize.frontend import CompileError, compile_file
from siliconize.stream import (StreamType, emit_stream, emit_stream_testbench, python_stream, stream_inputs,
                           stream_vectors)
from siliconize.tools import simulate

from . import stream_programs
from .helpers import EXAMPLES, HERE, ROOT, check_rtl, ise_unavailable, needs_sim, sim_cache  # noqa: F401  (autouse fixture)

PROGS = HERE / "stream_programs.py"


CASES = [(EXAMPLES / "fir.py", None), (EXAMPLES / "rle.py", None), (EXAMPLES / "sobel.py", None)] + \
    [(PROGS, n) for n in ("running_max", "moving_average", "running_sum", "evens", "rle_decode", "pairs",
                          "diff_stats", "count_ends", "fixed_ema")]


def _id(case):
    return case[1] or case[0].stem


def _compile(src, top, opts=None):
    g, c = compile_file(src, top, opts)
    return g, getattr(c.module, g.name)


# -- Python side ------------------------------------------------------------------------------------
def test_stream_annotation_and_runtime():
    t = Stream[UInt[8]]
    assert isinstance(t, StreamType) and t == Stream[UInt[8]] and t.elem == UInt[8]
    assert list(stream_programs.running_max([3, -5, 7, 2])) == [3, 3, 7, 7]   # plain Python generators
    assert list(stream_programs.evens(range(7))) == [0, 2, 4, 6]
    assert list(stream_programs.rle_decode([(1, 2), (9, 0), (4, 1)])) == [1, 1, 4]
    assert list(stream_programs.count_ends([])) == [0, 0]


@pytest.mark.parametrize("case", CASES, ids=[_id(c) for c in CASES])
def test_model_matches_python(case):
    g, fn = _compile(*case)
    assert g.is_stream and g.slots[-1].kind == "end"
    for s in stream_inputs(g, 400, seed=3):
        assert g.run_stream(s) == python_stream(fn, g, s)


def test_register_widths_are_proven():
    g, _ = _compile(EXAMPLES / "rle.py", None)
    assert {r.name: str(r.type) for r in g.state} == {"value_q": "UInt[8]", "count_q": "UInt[8]"}
    g, _ = _compile(EXAMPLES / "sobel.py", None)
    regs = {r.name: (r.lo, r.hi) for r in g.state}
    assert regs["col_q"] == (0, 15) and regs["row_q"] == (0, 2) and regs["line2_15_q"] == (0, 255)
    g, _ = _compile(EXAMPLES / "fir.py", None)
    assert [r.frac for r in g.state] == [15] * 5      # `taps = [0] * 5` became Q1.15 registers


def test_slots_and_order():
    g, _ = _compile(PROGS, "rle_decode")
    assert [s.kind for s in g.slots] == ["body"] * 7 + ["end"] and not g.state
    g, _ = _compile(PROGS, "count_ends")
    assert [s.kind for s in g.slots] == ["flush", "flush", "end"]


ERRORS = {
    "two_params": ("def f(xs: Stream[UInt[8]], k: UInt[2]) -> Stream[UInt[8]]:\n    for x in xs:\n        yield x\n",
                   "exactly one parameter"),
    "yield_before": ("def f(xs: Stream[UInt[8]]) -> Stream[UInt[8]]:\n    yield 0\n    for x in xs:\n        yield x\n",
                     "yield before the stream loop"),
    "break": ("def f(xs: Stream[UInt[8]]) -> Stream[UInt[8]]:\n    for x in xs:\n        if x == 3:\n"
              "            break\n        yield x\n", "break is not supported in a stream loop"),
    "unbounded": ("def f(xs: Stream[UInt[8]]) -> Stream[UInt[8]]:\n    acc = 0\n    for x in xs:\n"
                  "        acc = acc + x\n        yield acc % 256\n", "no bound on its length"),
    "reuse": ("def f(xs: Stream[UInt[8]]) -> Stream[UInt[8]]:\n    n = len(xs)\n    for x in xs:\n        yield x\n",
              "can only be consumed by the loop"),
    "no_loop": ("def f(xs: Stream[UInt[8]]) -> Stream[UInt[8]]:\n    yield 1\n", "exactly one top-level loop"),
    "not_stream_result": ("def f(xs: Stream[UInt[8]]) -> UInt[8]:\n    for x in xs:\n        yield x\n",
                          "must be annotated Stream"),
    "array_elem": ("def f(xs: Stream[Array[UInt[8], 2]]) -> Stream[UInt[8]]:\n    for x in xs:\n        yield x[0]\n",
                   "may not contain arrays"),
    "return_in_loop": ("def f(xs: Stream[UInt[8]]) -> Stream[UInt[8]]:\n    for x in xs:\n        return\n",
                       "return"),
    "yield_in_function": ("def f(a: UInt[8]) -> UInt[8]:\n    x = 1\n    return a\n\ndef g(a: UInt[8]) -> UInt[8]:\n"
                          "    yield a\n", "Stream"),
}


@pytest.mark.parametrize("name", list(ERRORS))
def test_compile_errors(tmp_path, name):
    src, msg = ERRORS[name]
    p = tmp_path / "prog.py"
    p.write_text("from siliconize import Array, Stream, UInt\n\n" + src)
    top = "g" if name == "yield_in_function" else "f"
    with pytest.raises(CompileError, match=msg):
        compile_file(p, top)


def test_stream_options():
    with pytest.raises(CompileError, match="not supported for stream designs"):
        compile_file(PROGS, "running_max", dict(lanes=2))
    g, _ = _compile(PROGS, "running_max", dict(clock=100))
    assert g.clock == 100


# -- RTL ----------------------------------------------------------------------------------------------
def _write(d: Path, g, fn, n=300, seed=1, stall=None):
    streams = stream_inputs(g, n, seed)
    outs = [python_stream(fn, g, s) for s in streams]
    v, plan = emit_stream(g, g.name)
    (d / "d.v").write_text(v)
    fi, fo, ni, no = stream_vectors(g, streams, outs)
    (d / "i.hex").write_text(fi)
    (d / "o.hex").write_text(fo)
    (d / "tb.v").write_text(emit_stream_testbench(g, ni, no, "i.hex", "o.hex", stall=stall))
    return plan


@needs_sim
@pytest.mark.parametrize("clock", [None, 150], ids=["unpipelined", "clock150"])
@pytest.mark.parametrize("case", CASES, ids=[_id(c) for c in CASES])
def test_rtl_simulation_and_lint(tmp_path, case, clock):
    """Verilator vs the Python generator, with random input gaps and out_ready stalls; lint clean.
    At 150 MHz the yield datapath is pipelined (with back-pressure) for most designs."""
    g, fn = _compile(*case, dict(clock=clock) if clock else None)
    plan = _write(tmp_path, g, fn)
    check_rtl(tmp_path, g.name)
    if clock and case[1] in (None, "moving_average", "pairs", "fixed_ema"):
        assert plan is not None and plan.latency >= 2


@needs_sim
def test_testbench_catches_wrong_outputs(tmp_path):
    g, fn = _compile(EXAMPLES / "rle.py", None)
    _write(tmp_path, g, fn, 100)
    lines = (tmp_path / "o.hex").read_text().split()
    lines[3] = f"{int(lines[3], 16) ^ 1:0{len(lines[3])}x}"
    (tmp_path / "o.hex").write_text("\n".join(lines) + "\n")
    s = simulate(tmp_path, "d.v", "tb.v", g.name, "verilator")
    assert not s.ok and "MISMATCH output #3" in s.output


@needs_sim
def test_portable_verilog(tmp_path):
    from siliconize.portability import lint_portable

    for case in [(EXAMPLES / "fir.py", None), (EXAMPLES / "sobel.py", None), (PROGS, "rle_decode")]:
        g, _ = _compile(*case)
        assert not lint_portable(emit_stream(g)[0])


# -- Device API -------------------------------------------------------------------------------------------
TARGETS = ["python", "ir", pytest.param("sim", marks=needs_sim)]


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("case", [(EXAMPLES / "rle.py", None), (EXAMPLES / "fir.py", None), (PROGS, "rle_decode"),
                                  (PROGS, "pairs")], ids=["rle", "fir", "rle_decode", "pairs"])
def test_device_targets_match_python(target, case):
    with siliconize.device.open(case[0], case[1], target=target) as dev:
        assert siliconize.device.check_against_python(dev, count=300) > 0


@pytest.mark.parametrize("target", TARGETS)
def test_device_stream_api(target):
    with siliconize.device.open(EXAMPLES / "rle.py", target=target) as dev:
        assert dev.rle([7, 7, 7, 1, 2, 2]) == [(7, 3), (1, 1), (2, 2)]
        assert dev.stream([]) == [] and dev.stream([5] * 300) == [(5, 255), (5, 45)]
        with pytest.raises(ValueError):
            dev.stream([256])
        with pytest.raises(TypeError):
            dev.call(1)
    with siliconize.device.open(PROGS, "count_ends", target=target) as dev:
        assert dev.stream([]) == [0, 0] and dev.stream([1, 2, 3]) == [3, 6]


@needs_sim
def test_fpga_target_on_simulated_board():
    """The whole board design (UART bridge in stream mode) behind the host's stream protocol."""
    with siliconize.device.open(PROGS, "rle_decode", target="fpga", port="sim", board="mojo_v3") as dev:
        assert dev.stream([(5, 3), (6, 0), (7, 7)]) == [5, 5, 5] + [7] * 7
        assert siliconize.device.check_against_python(dev, count=250) > 0
        assert dev.stream([]) == []


# -- the board level ------------------------------------------------------------------------------------
@needs_sim
@pytest.mark.parametrize("case", [(EXAMPLES / "fir.py", None), (PROGS, "rle_decode"), (EXAMPLES / "sobel.py", None)],
                         ids=["fir", "rle_decode", "sobel"])
def test_mojo_board_level_testbench(tmp_path, case):
    """The generated Mojo V3 UART testbench: chunks with PING credit, a stalled bridge (the output
    FIFO fills and back-pressure reaches the design), running output tags, end markers."""
    from siliconize.cli import main

    src, top = case
    args = [str(src), "-o", str(tmp_path), "--board", "mojo_v3", "--sim", "--lint", "--vectors", "300"]
    assert main(args + (["--top", top] if top else [])) == 0


@needs_sim
def test_cli_and_host_on_simulated_board(tmp_path, capsys):
    from siliconize import host
    from siliconize.cli import main

    assert main([str(EXAMPLES / "rle.py"), "-o", str(tmp_path), "--board", "mojo_v3", "--quick", "--vectors", "200"]) == 0
    out = capsys.readouterr().out
    assert "stream top level" in out and "golden streams" in out
    lay = tmp_path / "rle_board.json"
    assert host.main([str(lay), "--port", "sim", "--source", str(EXAMPLES / "rle.py")]) == 0
    assert "PASS" in capsys.readouterr().out
    assert host.main([str(lay), "--port", "sim", "--source", str(EXAMPLES / "rle.py"), "--stream",
                      "7", "7", "1"]) == 0
    assert capsys.readouterr().out.strip().endswith("(7, 2) (1, 1)")


# -- vendor netlist ---------------------------------------------------------------------------------------
@pytest.mark.skipif(ise_unavailable() is not None, reason=str(ise_unavailable()))
@pytest.mark.parametrize("case", [(EXAMPLES / "fir.py", None, None), (EXAMPLES / "rle.py", None, None),
                                  (EXAMPLES / "sobel.py", None, None), (PROGS, "rle_decode", None),
                                  (EXAMPLES / "fir.py", None, 100)],
                         ids=["fir", "rle", "sobel", "rle_decode", "fir-clock100"])
def test_ise_netlist_matches_python(case, ise_dir):
    """XST's netlist of the stream designs matches the Python generator (UNISIM models)."""
    from siliconize.vendors import ise

    src, top, clock = case
    g, fn = _compile(src, top, dict(clock=clock) if clock else None)
    d = ise_dir
    streams = stream_inputs(g, 200, 2)
    outs = [python_stream(fn, g, s) for s in streams]
    (d / f"{g.name}.v").write_text(emit_stream(g, g.name)[0])
    fi, fo, ni, no = stream_vectors(g, streams, outs)
    (d / "i.hex").write_text(fi)
    (d / "o.hex").write_text(fo)
    (d / f"tb_{g.name}.v").write_text(emit_stream_testbench(g, ni, no, "i.hex", "o.hex"))
    result = ise.netlist_check(d, f"{g.name}.v", g.name, f"tb_{g.name}.v")
    assert result.ok, result.summary
