# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""The vendor-netlist leg of the verification chain for the 0.2.0 ML operators.

Each model is a small instance of one feature, built exactly as the feature's own test builds it (the helpers are
imported from those test files), compiled the way the board flow builds an ML design (`harness.build(board=)`: the fit-judged layout, the board's clock,
golden vectors from the generated Python), synthesized by Xilinx XST for the Mojo's XC6SLX9, and the XST netlist is
simulated with the UNISIM models against the Python vectors. A second test places and routes it for the board's clock.
Deselected by default (needs ISE: `ISE_IMAGE`); run with `pytest -n 3 -m hardware tests/test_ml_ise.py`.
"""

import pytest

from benchmarks import harness
from siliconize import boards

np = pytest.importorskip("numpy")
pytest.importorskip("onnx")

import siliconize.ml as ml  # noqa: E402

from . import test_ml_attention as A  # noqa: E402
from . import test_ml_conv_variants as V  # noqa: E402
from . import test_ml_graph_ops as G  # noqa: E402
from . import test_ml_norm as N  # noqa: E402
from . import test_ml_nonlinear as L  # noqa: E402
from . import test_ml_recurrent as R  # noqa: E402
from .test_ml import _generate  # noqa: E402
from .test_ml_attention import board_transformer  # noqa: E402,F401  (a fixture)
from .test_ml_bram import mlp  # noqa: E402


def _activation(op):
    graph = ml.ModelGraph([ml.Dense(L.W1, L.B1), ml.Activation(op), ml.Dense(L.W2, L.B2)], L.N_IN)
    return ml.from_graph(graph, L.X), {}


def _norm(op):
    return ml.from_graph(N._numpy_graph(op, N._params(3)), N._data(300, 5)), {}


def _program(name):
    return ml.from_onnx(G._onnx_model(name), G._data(name)), {}


def _embedding():
    """4 token ids -> a 10 x 4 embedding table (ROM) -> Dense: small, because every id combination is a netlist vector."""
    rng = np.random.RandomState(5)
    graph = ml.ModelGraph([ml.Gather(rng.randn(10, 4)), ml.Flatten(), ml.Dense(rng.randn(3, 16), rng.randn(3))], 4)
    return ml.from_graph(graph, rng.randint(0, 10, (64, 4))), {}


def _conv_variant(kind):
    g, rng = V.graph(kind, seed=7)
    return ml.from_graph(g, rng.randn(100, g.in_features)), {}


def _groupnorm():
    from . import test_ml_groupnorm as GN

    return ml.from_graph(GN._numpy_graph(GN._params()), GN.X), {}


def _bilstm():
    """A bidirectional LSTM over 4 steps of 2 features (small: every input combination is a netlist vector)."""
    rng = np.random.RandomState(8)
    cell = lambda: ml.LSTM(rng.randn(12, 2) * 0.8, rng.randn(12, 3) * 0.8, rng.randn(12) * 0.4, rng.randn(12) * 0.4, steps=4)  # noqa: E731
    graph = ml.ModelGraph([ml.Bidirectional(cell(), cell()), ml.Dense(rng.randn(3, 6), rng.randn(3))], 8)
    return ml.from_graph(graph, rng.randn(100, 8)), {}


def _recurrent(cell):
    w = R._weights(cell, False)
    return ml.from_graph(R._numpy_graph(cell, False, w), R.X), {}


def _resampling(kind):
    model, _, x = R._image_onnx(kind, R._image_weights())
    return ml.from_onnx(model, x), {}


# name: (builder, test vectors). A scheduled (looping) design costs cycles per vector in the netlist simulation.
CASES = {
    "lut_gelu": (lambda: _activation("gelu"), 100),
    "lut_sigmoid": (lambda: _activation("sigmoid"), 100),
    "softmax": (lambda: _norm("softmax"), 100),
    "layernorm": (lambda: _norm("layernorm"), 100),
    "rmsnorm": (lambda: _norm("rmsnorm"), 100),
    "residual_add": (lambda: _program("residual"), 100),
    "gating_mul": (lambda: _program("gating"), 100),
    "matmul_attention": (lambda: _program("attention"), 60),
    "gather_embedding": (lambda: _embedding(), 100),
    # the attention softmax: over the rows of a (T, D) score matrix with an upper-triangular mask. The whole block (projections,
    # heads, softmax, LayerNorm, head) unrolled is 1,650% of an XC6SLX9 in XST: it needs the RAM layout of M13.9.
    "attention_softmax": (lambda: (ml.from_graph(A._softmax_graph(-1, np.triu(np.ones((A.T, A.D), bool), 1)),
                                                 A._data()), {}), 60),
    "groupnorm": (lambda: _groupnorm(), 30),
    "bilstm": (lambda: _bilstm(), 10),
    "lstm": (lambda: _recurrent("lstm"), 20),
    "gru": (lambda: _recurrent("gru"), 20),
    "conv_grouped": (lambda: _conv_variant("grouped"), 20),
    "conv_depthwise": (lambda: _conv_variant("depthwise"), 20),
    "conv_dilated": (lambda: _conv_variant("dilated"), 20),
    "conv_transpose": (lambda: _resampling("decoder"), 30),
    "upsample_bilinear": (lambda: _resampling("bilinear"), 30),
    "int4_weights": (lambda: (mlp((8, 12, 4), weight_bits=4), {}), 100),
    "bram_dense": (lambda: (mlp((8, 8, 4)), {"device": "ice40up5k"}), 60),
    "int4_bram_dense": (lambda: (mlp((24, 40, 5), weight_bits=4), {"device": "ice40up5k"}), 20),
}


def _built(name, tmp_path, ise_dir):
    """The model as the board flow builds it for the ISE board: the layout the fit estimate accepts
    (`QuantizedModel.write(board=)`), then `board_design.compile_for_board` at the board's clock (`harness.build(board=)`)."""
    board = A._ise_board()
    qm, kwargs = CASES[name][0]()
    path, _ = _generate(tmp_path, qm, board=boards.get(board), **kwargs)
    return harness.build(path, "net", name=name, board=board, vectors=CASES[name][1], out_dir=ise_dir / "b")


@pytest.mark.skipif(harness.needs_ise is not None, reason=str(harness.needs_ise))
@pytest.mark.parametrize("name", CASES)
def test_ise_netlist_matches_python(name, tmp_path, ise_dir, record_property):
    b = _built(name, tmp_path, ise_dir)
    r = harness.netlist(b)
    assert r.ok, r.summary
    record_property("xst", f"{harness.xst_utilization(b)} {r.summary.splitlines()[-1]}")      # --junitxml shows it


@pytest.mark.skipif(harness.needs_ise_timing is not None, reason=str(harness.needs_ise_timing))
@pytest.mark.parametrize("name", CASES)
def test_ise_timing_met_at_the_board_clock(name, tmp_path, ise_dir, record_property):
    b = _built(name, tmp_path, ise_dir)
    r = harness.ise_timing(b, boards.get(A._ise_board()).clock_hz / 1e6)
    if r.report is None:
        # the board flow refuses a design over the fit estimate and hands over the Verilog (groupnorm: about 6,076 of
        # 5,720 LUTs, ISE runs out of slices); ISE failing to place it is then what the estimate said first
        f = harness.fit_report(b, A._ise_board())
        assert f is not None and f.enforced and not f.fits, r.summary
        record_property("fit", f.message())
        return
    assert r.report is not None, r.summary
    assert r.ok, r.summary
    record_property("timing", r.summary)


def _built_transformer(board_transformer, ise_dir):
    """The tiny transformer generated for the ISE board's device and compiled with that board's own options (clock, device)."""
    board, path = board_transformer
    return harness.build(path, "tiny_transformer", name="tiny_transformer", board=board, vectors=3, out_dir=ise_dir / "b")


@pytest.mark.skipif(harness.needs_ise is not None, reason=str(harness.needs_ise))
def test_ise_netlist_matches_python_tiny_transformer(board_transformer, ise_dir, record_property):
    """Python = XST netlist (UNISIM) on the full transformer: the loops over RAM tensors, the shared multipliers, the
    multi-cycle divider and the block-RAM ROMs, on the ISE board's device."""
    b = _built_transformer(board_transformer, ise_dir)
    r = harness.netlist(b)
    assert r.ok, r.summary
    record_property("xst", f"{harness.xst_utilization(b)} {r.summary.splitlines()[-1]}")


@pytest.mark.skipif(harness.needs_ise_timing is not None, reason=str(harness.needs_ise_timing))
def test_ise_timing_met_at_the_board_clock_tiny_transformer(board_transformer, ise_dir, record_property):
    """The transformer places and routes in the board's device at the board's clock (`scripts/hw_regress.py` builds the
    whole board design, `tiny_transformer`)."""
    r = harness.ise_timing(_built_transformer(board_transformer, ise_dir), boards.get(board_transformer[0]).clock_hz / 1e6)
    assert r.report is not None, r.summary
    assert r.ok, r.summary
    record_property("timing", r.summary)
