# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""Weights loaded at run time (M16.6): one bitstream serves every network of one shape.

The module of ``runtime_weights=True`` keeps its weights, biases and requantization numbers in tables (``RUNTIME_TABLES``) that
become block RAMs written over the board link (table-write frames, docs/BOARDS.md).  The checks: the Python module of each
network equals the RTL (the real board wrapper and design in Verilator, ``--port sim``) after that network's tables were
written through the link, for two networks on the same bitstream, also with a damaged frame; designs without tables are
untouched; a table that cannot be loaded is refused before a byte is sent.
"""

from __future__ import annotations

import importlib.util

import numpy as np
import pytest

import siliconize.ml as ml
from siliconize import memory
from siliconize.board_design import compile_for_board
from siliconize.boards import board_sim, get
from siliconize.boards.bridge import emit_wrapper, layout
from siliconize.frontend import CompileError
from siliconize.host import Board

SIZES = (6, 8, 3)


def _mlp(seed, sizes=SIZES):
    rng = np.random.RandomState(seed)
    layers = []
    for i, (a, b) in enumerate(zip(sizes[:-1], sizes[1:])):
        layers.append(ml.Dense(rng.randn(b, a), rng.randn(b)))
        if i < len(sizes) - 2:
            layers.append(ml.ReLU())
    return ml.from_graph(ml.ModelGraph(layers, sizes[0]), rng.randn(80, sizes[0])), rng


def _load(path):
    spec = importlib.util.spec_from_file_location(f"_rt_{path.stem}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _flat(result):
    return tuple(int(v) for part in result for v in (part if hasattr(part, "__iter__") else (part,)))


@pytest.fixture(scope="module")
def rig(tmp_path_factory):
    """Two networks of one shape (their modules), the board design compiled from the first, and a simulated board."""
    tmp = tmp_path_factory.mktemp("runtime_weights")
    qa, rng = _mlp(1)
    qb, _ = _mlp(2)
    pa = qa.write(tmp / "net_a.py", "net", runtime_weights=True)
    pb = qb.write(tmp / "net_b.py", "net", runtime_weights=True)
    b = get("mojo_v3")
    graph, _ = compile_for_board(pa, "net", "mojo_v3")
    lay = layout(graph, b)
    link = board_sim.FaultyLink(board_sim.SimulatedBoard(graph, board=b))
    board = Board(None, lay, transport=link)
    xs = [tuple(int(v) for v in qa.quantize_input(rng.randn(SIZES[0]))) for _ in range(12)]
    yield {"qa": qa, "qb": qb, "ma": _load(pa), "mb": _load(pb), "board": board, "link": link, "xs": xs, "lay": lay,
           "graph": graph}
    board.close()


def _check(rig, q, module):
    q.load_weights(rig["board"])
    got = rig["board"].call_many(rig["xs"])
    assert got == [_flat(module.net(list(x))) for x in rig["xs"]]                       # the Python module of this network
    assert [g[:SIZES[-1]] for g in got] == [tuple(int(v) for v in q.forward_int(np.array(x))) for x in rig["xs"]]   # NumPy model


def test_two_weight_sets_on_one_bitstream(rig):
    """The same bitstream runs network A, then B (different weights, biases, multipliers and shifts), then A again, each equal
    to its own Python module and to the integer NumPy model: the tables are what the host wrote through the link."""
    assert rig["qa"].runtime_tables() != rig["qb"].runtime_tables()
    _check(rig, rig["qa"], rig["ma"])
    _check(rig, rig["qb"], rig["mb"])
    _check(rig, rig["qa"], rig["ma"])
    assert rig["board"].stats.retries == 0


def test_a_damaged_table_frame_is_caught_and_the_load_repeated(rig):
    """A flipped bit in a table-write frame fails its CRC (the board counts it and drops the frame); the host sees the
    counter move and loads everything again."""
    board, link = rig["board"], rig["link"]
    link.rearm(to_board=board_sim.flip(60))
    _check(rig, rig["qb"], rig["mb"])
    link.rearm()
    assert board.stats.retries >= 1 and board.stats.crc_errors >= 1
    _check(rig, rig["qa"], rig["ma"])


def test_tables_that_do_not_fit_are_refused_before_anything_is_sent(rig):
    board = rig["board"]
    words = rig["qa"].runtime_tables()
    with pytest.raises(ValueError, match="unknown table"):
        board.load_tables({"NOPE": [0]})
    with pytest.raises(ValueError, match="words, the design has"):
        board.load_tables({"L0_BIASES": words["L0_BIASES"][:-1]})
    with pytest.raises(ValueError, match="does not fit"):
        board.load_tables({"L0_WEIGHTS": [1000] * len(words["L0_WEIGHTS"])})
    other, _ = _mlp(3, (6, 8, 4))                           # another shape: other table depths
    with pytest.raises(ValueError, match="words, the design has"):
        other.load_weights(board)
    wider, _ = _mlp(4, (6, 9, 3))
    with pytest.raises(ValueError):
        wider.load_weights(board)
    _check(rig, rig["qa"], rig["ma"])                       # and the board still holds a working network


def test_the_layout_and_wrapper_carry_the_write_frame(rig):
    lay = rig["lay"]
    t = lay["tables"]
    assert t["ld_bit"] >= sum(p["width"] for p in lay["inputs"]) and lay["in_bytes"] * 8 > t["ld_bit"]
    assert [e["name"] for e in t["list"]] == [m.name for m in memory.tables(rig["graph"])]
    text = emit_wrapper(rig["graph"], get("mojo_v3"))
    assert "tw_take" in text and ".tw_valid(tw_take)" in text


def test_designs_without_tables_are_unchanged(tmp_path):
    """A design with no run-time table has no write port, no table flag in its frame and no `tw_` signal in its wrapper."""
    src = tmp_path / "plain.py"
    src.write_text("from siliconize import UInt\n\ndef plain(a: UInt[8], b: UInt[8]) -> UInt[9]:\n    return a + b\n")
    graph, _ = compile_for_board(src, "plain", "mojo_v3")
    lay = layout(graph, get("mojo_v3"))
    assert "tables" not in lay and lay["in_bytes"] == 2
    assert "tw_" not in emit_wrapper(graph, get("mojo_v3"))


def test_runtime_weights_need_dense_layers_only():
    rng = np.random.RandomState(0)
    graph = ml.ModelGraph([ml.Dense(rng.randn(8, 6), rng.randn(8)), ml.Activation("tanh"), ml.Dense(rng.randn(3, 8), rng.randn(3))], 6)
    q = ml.from_graph(graph, rng.randn(40, 6))
    with pytest.raises(ValueError, match="only models of Dense layers"):
        q.to_siliconize_source("net", runtime_weights=True)


def test_a_run_time_table_is_read_in_a_loop_on_a_clock(tmp_path):
    src = tmp_path / "t.py"
    src.write_text("from siliconize import SInt\n\nT = [1, 2, 3, 4]\nRUNTIME_TABLES = {'T': SInt[8]}\n\n"
                   "def t(i: SInt[3]) -> SInt[8]:\n    return T[max(min(i, 3), 0)]\n")
    with pytest.raises(CompileError, match="inside a hardware loop"):
        compile_for_board(src, "t", "mojo_v3")
