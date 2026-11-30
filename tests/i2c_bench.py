# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""A bus for I2C designs in simulation: one or more instances of siliconize/hdl/i2c_target_model.v (a 24C02-style register
file with ACK / NACK, a register pointer, auto-increment, write protect and clock stretching) on wired-AND SCL / SDA
lines, plus a runner for Icarus Verilog and Verilator.  Used by tests/test_i2c_target.py."""

import re
import shutil

from siliconize.stimulus import MODEL, bus  # noqa: F401  (the target model and its bus: shared with the CLI)
from siliconize.tools import find_iverilog, find_verilator, simulate

SIMULATORS = [s for s, found in (("iverilog", find_iverilog()), ("verilator", find_verilator())) if found]


def initial_memory(i):
    """The contents of every register of the model after reset (the model's `initial` block)."""
    return (i * 5 + 17) & 0xFF


def run(d, design_verilog, testbench, top, simulator):
    """Simulate `testbench` (module tb_<top>) with the design and the target model; returns the ToolResult."""
    shutil.copy(MODEL, d / MODEL.name)
    (d / "d.v").write_text(design_verilog)
    (d / "tb.v").write_text(testbench)
    return simulate(d, f"d.v {MODEL.name}", "tb.v", top, simulator)


def lines(output, tag):
    """The integers of every output line that starts with `tag`: [[...], ...]."""
    return [[int(x, 16) if x.startswith("0x") else int(x) for x in ln.split()[1:]]
            for ln in output.splitlines() if re.match(rf"{tag}\b", ln)]
