# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""Fixtures shared by every test module."""

from __future__ import annotations

import hashlib
import inspect
import json
import os
import re
import shutil
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def pytest_configure(config):
    """Under pytest-xdist every worker gets its own benchmark build directory: the benchmark harness
    deletes and rebuilds `build/bench/<design>`, which would race between workers."""
    worker = os.environ.get("PYTEST_XDIST_WORKER")
    if worker:
        os.environ.setdefault("BENCH_BUILD_DIR", str(ROOT / "build" / f"bench-{worker}"))


def needs_vendor_tool(item) -> bool:
    """A test that runs Xilinx ISE (XST netlist, place and route; Docker) or the board: it uses the `ise_dir`
    fixture, or its source names the vendor module / the `needs_ise` skip conditions."""
    if "ise_dir" in getattr(item, "fixturenames", ()):
        return True
    try:
        src = inspect.getsource(item.function)
    except (AttributeError, OSError, TypeError):
        return False
    return bool(re.search(r"vendors import ise|needs_ise|ise_unavailable|ise_timing", src))


SLOW_SECONDS = 10          # a test measured above this is `slow`
DURATIONS = ROOT / "tests" / "data" / ".test_durations"      # node id -> seconds; refresh: see CONTRIBUTING.md
# Name rules: the vendor/Yosys netlist simulations and the board-level (UART) simulations are `slow`
# whatever their measured time, so a new test of that kind is classified without anyone touching a list.
SLOW_NAME = re.compile(r"netlist|board_simulation|simulated_board|on_the_simulated_board|mojo_v3_board")
SLOW_SOURCE = re.compile(r"yosys_netlist|netlist_sim|simulate_netlist|simulate_board|run_board_sim")


def slow_by_rule(item, durations: dict) -> bool:
    """`slow`: measured above SLOW_SECONDS in the stored durations, or matches a name/source rule."""
    if durations.get(item.nodeid, 0) > SLOW_SECONDS or SLOW_NAME.search(item.originalname or item.name):
        return True
    try:
        return bool(SLOW_SOURCE.search(inspect.getsource(item.function)))
    except (AttributeError, OSError, TypeError):
        return False


def pytest_collection_modifyitems(config, items):
    """Mark the vendor-tool tests `hardware` (deselected by default, `pytest -m hardware` runs them), mark
    the expensive ones `slow` (`pytest -m "not slow"` is the fast tier), then
    run the slow tests (`hardware`, and the ones marked `heavy`) first.
    pytest-xdist hands tests to workers in order, so a multi-minute test queued last would run alone
    at the end while the other workers sit idle."""
    for item in items:
        if needs_vendor_tool(item):
            item.add_marker(pytest.mark.hardware)
    if "hardware" not in (config.option.markexpr or ""):      # default: leave the vendor-tool tests out
        kept = [i for i in items if i.get_closest_marker("hardware") is None]
        config.hook.pytest_deselected(items=[i for i in items if i not in kept])
        items[:] = kept
    try:
        durations = json.loads(DURATIONS.read_text())
    except (OSError, ValueError):
        durations = {}
    for item in items:
        if slow_by_rule(item, durations):
            item.add_marker(pytest.mark.slow)

    def slow(item):
        return item.get_closest_marker("hardware") is not None or item.get_closest_marker("heavy") is not None

    items.sort(key=lambda item: not slow(item))      # stable: the order within each group is kept


@pytest.hookimpl(tryfirst=True, hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    setattr(item, "rep_" + call.when, outcome.get_result())      # lets fixtures see whether the test passed


@pytest.fixture
def ise_dir(request) -> Path:
    """A fresh directory, unique to this test, for tests that run Xilinx ISE in Docker.

    It lives inside the repo (Docker only mounts shared folders, so `tmp_path` does not work), and
    it is named after the test's full id, so tests that share a design name never collide: this is
    what lets the suite run in parallel (`pytest -n 6`). Removed when the test passes, kept to
    debug when it fails.
    """
    nodeid = request.node.nodeid
    name = re.sub(r"[^A-Za-z0-9_.-]+", "_", nodeid)[-90:].strip("_") + "-" + hashlib.sha1(nodeid.encode()).hexdigest()[:8]
    d = ROOT / "build" / "tests" / name
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    yield d
    rep = getattr(request.node, "rep_call", None)
    if rep is not None and (rep.passed or hasattr(rep, "wasxfail")):   # an expected failure is a success too
        shutil.rmtree(d, ignore_errors=True)
