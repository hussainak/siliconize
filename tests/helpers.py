# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""Shared plumbing of the test modules: paths, skip markers, the simulation cache, and the
"compile, emit, write files, simulate" steps.  (tests/test_bench_*.py keep their own helpers.)"""

from __future__ import annotations

from pathlib import Path

import pytest

from siliconize.boards import bridge, mojo_v3
from siliconize.testbench import emit_testbench, golden_outputs, vector_file
from siliconize.tools import find_verilator, lint, simulate
from siliconize.verilog import emit_verilog

HERE = Path(__file__).parent
ROOT = HERE.parent
EXAMPLES = ROOT / "examples"

needs_sim = pytest.mark.skipif(find_verilator() is None, reason="verilator not installed")


@pytest.fixture(autouse=True, scope="module", name="_sim_cache")
def sim_cache(tmp_path_factory):
    """Import into a test module to give it its own compiled-simulation cache (SILICONIZE_CACHE_DIR)."""
    mp = pytest.MonkeyPatch()
    mp.setenv("SILICONIZE_CACHE_DIR", str(tmp_path_factory.getbasetemp() / "siliconize-cache"))
    yield
    mp.undo()


def ise_unavailable() -> str | None:
    """Why the Xilinx ISE netlist tests cannot run (None: they can)."""
    from siliconize.vendors import ise

    return ise.available()


def ise_timing_unavailable() -> str | None:
    from siliconize.vendors import ise

    return ise.timing_available()


def mojo_layout(graph, fifo_depth: int | None = None, design_verilog: str | None = None) -> dict:
    """The host layout of `graph` on the Mojo V3."""
    return bridge.layout(graph, mojo_v3.BOARD, fifo_depth, design_verilog)


def write_design(d: Path, graph, fn, inputs, verilog: str | None = None, latency: int | None = None) -> list:
    """Write d.v (the emitted Verilog unless `verilog` is given), v.hex (golden vectors from the Python
    function `fn`) and tb.v into `d`; returns the expected outputs."""
    outputs = golden_outputs(fn, graph, inputs)
    (d / "d.v").write_text(emit_verilog(graph) if verilog is None else verilog)
    (d / "v.hex").write_text(vector_file(graph, inputs, outputs))
    (d / "tb.v").write_text(emit_testbench(graph, len(inputs), "v.hex", latency))
    return outputs


def check_rtl(d: Path, top: str, lint_first: bool = True) -> None:
    """Lint (optionally) and Verilator-simulate the files `write_design` wrote; assert both pass."""
    if lint_first:
        r = lint(d, "d.v", top)
        assert r.ok, r.summary
    result = simulate(d, "d.v", "tb.v", top, "verilator")
    assert result.ok, result.output[-2000:]
