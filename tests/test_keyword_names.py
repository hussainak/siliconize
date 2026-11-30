# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""A top function named like a Verilog / SystemVerilog reserved word (`intersect`, `final`, `wire` ...) gets a
legal module name (`<name>_`) in every design kind, while the Python-facing name stays unchanged."""

from __future__ import annotations

import re

import pytest

import siliconize.device
from siliconize.cli import main
from siliconize.device import check_against_python
from siliconize.verilog import VERILOG_KEYWORDS, verilog_name
from .helpers import HERE, needs_sim, sim_cache  # noqa: F401  (autouse fixture)

# (design kind, module with the program, original top, keyword name it is renamed to)
KINDS = [
    ("dataflow", "programs.py", "wraps", "intersect"),
    ("multicycle", "seq_programs.py", "gcd", "union"),
    ("stream", "stream_programs.py", "running_sum", "final"),
    ("cycle", "cycle_programs.py", "blink", "wire"),
    ("procs", "cycle_programs.py", "mailbox", "table"),
]


def _program(tmp_path, file, old, new):
    src = (HERE / file).read_text()
    src, n = re.subn(rf"\b{old}\b", new, src)       # every mention: module-level lists refer to the function
    assert n >= 1
    p = tmp_path / f"{new}_prog.py"
    p.write_text(src)
    return p


def test_helper():
    assert verilog_name("intersect") == "intersect_" and verilog_name("add") == "add"
    assert all(n in VERILOG_KEYWORDS for _, _, _, n in KINDS)


@needs_sim
@pytest.mark.parametrize("kind, file, old, new", KINDS, ids=[k[0] for k in KINDS])
def test_keyword_top_lint_sim_board(tmp_path, capsys, kind, file, old, new):
    p = _program(tmp_path, file, old, new)
    out = tmp_path / "out"
    rc = main([str(p), "--top", new, "--out", str(out), "--vectors", "100", "--lint", "--sim", "--board", "mojo_v3"])
    text = capsys.readouterr().out
    assert rc == 0, text
    assert "lint: clean" in text and "PASS" in text and "board simulation" in text and "FAIL" not in text
    verilog = (out / f"{new}.v").read_text()
    assert re.search(rf"^module {new}_ \(", verilog, re.M) and not re.search(rf"^module {new}\b", verilog, re.M)
    assert f"{new}_" in ((out / f"{new}_mojo_v3.v")).read_text()


@needs_sim
def test_keyword_top_device_path(tmp_path):
    """The Device finds the Python function by its own name and simulates the renamed module."""
    p = _program(tmp_path, "programs.py", "wraps", "intersect")
    for target in ("python", "ir", "sim"):
        with siliconize.device.open(p, "intersect", target=target) as dev:
            assert hasattr(dev, "intersect")
            assert check_against_python(dev, count=300) > 0


@needs_sim
def test_keyword_top_layout_keeps_python_name(tmp_path, capsys):
    import json

    p = _program(tmp_path, "programs.py", "wraps", "intersect")
    assert main([str(p), "--top", "intersect", "--out", str(tmp_path / "o"), "--board", "mojo_v3"]) == 0
    lay = json.loads((tmp_path / "o" / "intersect_board.json").read_text())
    assert lay["top"] == "intersect"
