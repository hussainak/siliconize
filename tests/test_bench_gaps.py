# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""Compiler gaps found while writing the benchmarks: minimal programs siliconize should accept.

Each is a strict xfail: when the compiler learns the construct, the test starts passing, fails the
suite, and the test is removed (with a regression test next to the fix). Add a section per
benchmark group under your own marker, e.g. `# --- dataflow ---`.

Closed so far (regression tests live with the fixes): list comprehensions, SystemVerilog reserved
words as variable names, element stores inside hardware loops, a helper that modifies its
list argument in place, a hardware loop inside a helper function, and the shared 8x8 matmul fitting the
XC6SLX9 (register sharing in schedules; test_bench_dataflow checks the fit), and the 64-point FFT stage loop
fitting it (loop-carried lists in RAM; test_bench_dataflow checks the fit).
"""

import pytest  # noqa: F401  (used by the xfail markers of the sections below)

from siliconize.frontend import compile_file


def _compile(tmp_path, source):
    path = tmp_path / "gap.py"
    path.write_text("from siliconize import Array, UInt\n\n" + source)
    return compile_file(path)[0]


# --- dataflow ---
