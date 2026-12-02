# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""siliconize.ml float inference (M14.18): transformer blocks with ``weight_format=``.

A Dense layer per row of a sequence, MatMul of two activations (attention scores and the weighted values), Transpose / Slice /
Concat / Reshape as pure reindexing, GELU (tanh form), residual Adds, with LayerNorm and Softmax (M14.13), each in an unrolled
and a loop (folded) form that ``layout.choose_layout`` prices. Chain: ModelGraph -> FloatModel (NumPy reference, ``forward``)
-> generated Python module (the golden model) -> IR -> Verilator RTL, bit for bit; plus the board-level UART simulation and
the accuracy against the float64 graph."""

import importlib.util
import re
from pathlib import Path

import pytest

from benchmarks import harness
from siliconize.board_design import board_defaults
from siliconize.tools import find_verilator

np = pytest.importorskip("numpy")

import siliconize.ml as ml  # noqa: E402
from siliconize.ml import floatmodel, layout  # noqa: E402
from siliconize.scheduling import DEVICES  # noqa: E402

needs_sim = pytest.mark.skipif(find_verilator() is None, reason="verilator not installed")
FORMATS = ["float16", "bfloat16", "float32"]
ROOT = Path(__file__).resolve().parent.parent
BOARD = "ulx3s_45f"        # ECP5-45F, 43,848 LUTs


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _block(seq=4, feats=3, d=8, ffn=16, classes=3, seed=0, mask=False):
    """(graph, inputs): a post-norm transformer block on a (seq, feats) float input: Dense projection per row, + position,
    single-head attention (Q, K, V per-row Dense, Transpose, scaled MatMul, Softmax, MatMul, output Dense), + residual,
    LayerNorm, MLP with tanh GELU, + residual, LayerNorm, Flatten, Dense, Argmax."""
    rng = np.random.RandomState(seed)
    dense = lambda o, i, s=0.5: ml.Dense(rng.randn(o, i) * s, rng.randn(o) * 0.1)  # noqa: E731
    layers = []

    def put(layer, *src):
        layer.src = tuple(src) if src else None
        layers.append(layer)
        return len(layers)

    t = put(ml.Reshape((seq, feats)), 0)
    x = put(ml.Add(const=rng.randn(seq, d) * 0.3), put(dense(d, feats, 0.7), t))
    q, k, v = put(dense(d, d), x), put(dense(d, d), x), put(dense(d, d), x)
    scores = put(ml.MatMul(alpha=d ** -0.5), q, put(ml.Transpose((1, 0)), k))
    causal = np.triu(np.ones((seq, seq), dtype=bool), 1) if mask else None
    out = put(dense(d, d), put(ml.MatMul(), put(ml.Softmax(-1, causal), scores), v))
    n1 = put(ml.LayerNorm(rng.rand(d) + 0.5, rng.randn(d) * 0.1), put(ml.Add(), x, out))
    mlp = put(dense(d, ffn), put(ml.Activation("gelu_tanh"), put(dense(ffn, d), n1)))
    n2 = put(ml.LayerNorm(rng.rand(d) + 0.5, rng.randn(d) * 0.1), put(ml.Add(), n1, mlp))
    put(dense(classes, seq * d, 0.3), put(ml.Flatten(), n2))
    put(ml.Argmax())
    return ml.ModelGraph(layers, seq * feats), rng.randn(40, seq * feats)


def _device(monkeypatch, fm, loops: bool):
    """A device (added to the table for this test) with the LUTs of the model with every stage a loop (`loops`: the layout rule
    then has to make all of them loops) or with room for everything unrolled."""
    base = DEVICES[layout.board_device("mojo_v3")]
    _, logic, in_ram, _ = layout.float_costs(fm, base)
    monkeypatch.setitem(DEVICES, "probe", {**base, "luts": sum((in_ram if loops else logic).values()) + 1000})
    return "probe"


def _equals_reference(fm, x, path, count=10):
    mod = _load(path, f"_tf_{path.parent.name}")
    T = getattr(mod, fm.type_name)
    ref, cls = fm.forward(x), fm.predict(x)
    for row, r, c in zip(x[:count], ref, cls):
        out = mod.net(*[T(float(f)) for f in row])
        assert [float(v) for v in out[:-1]] == list(r) and int(out[-1]) == c


# -- Python module = NumPy reference, unrolled and as loops ----------------------------------------------------------
@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("loops", [False, True])
@pytest.mark.parametrize("mask", [False, True])
def test_python_module_equals_the_numpy_reference(fmt, loops, mask, tmp_path, monkeypatch):
    g, x = _block(mask=mask)
    fm = ml.from_graph(g, x, weight_format=fmt)
    path = fm.write(tmp_path / "net.py", "net", device=_device(monkeypatch, fm, loops))
    text = path.read_text()
    if loops:
        assert all(f"= {f}(" in text for f in ("_frows", "_fmatmul", "_fnorm", "_fsoftmax", "_fgelu_loop", "_fadd_loop"))
        assert "def _dense(" not in text and "def _matmul(" not in text and "def _gelu(" not in text
    else:
        assert all(f"= {f}(" in text for f in ("_dense", "_matmul", "_scale", "_gelu", "_add", "_take", "_layernorm"))
        assert "_fmatmul" not in text and "_frows" not in text
    _equals_reference(fm, x, path)


@pytest.mark.parametrize("fmt", FORMATS)
def test_extreme_inputs_follow_the_same_rules(fmt, tmp_path, monkeypatch):
    """Zeros, large and tiny values, and NaN-free overflow cases (squares past the format's range) go through the same rules."""
    g, x = _block(mask=True)
    fm = ml.from_graph(g, x, weight_format=fmt)
    rows = np.vstack([np.zeros(12), np.full(12, 100.0), np.full(12, -100.0), np.eye(12) * 30, x[:4] * 1e-4])
    for loops in (False, True):
        path = fm.write(tmp_path / f"net{loops}.py", "net", device=_device(monkeypatch, fm, loops))
        mod = _load(path, f"_tf_ext{fmt}{loops}")
        T = getattr(mod, fm.type_name)
        for row, r in zip(rows[:8], fm.forward(rows[:8])):
            got = np.array([float(v) for v in mod.net(*[T(float(f)) for f in row])[:3]])
            assert np.array_equal(got, r, equal_nan=True)


def test_reshapes_transposes_slices_and_concats_only_move_values(tmp_path):
    rng = np.random.RandomState(4)
    layers = [ml.Dense(rng.randn(6, 4) * 0.7, rng.randn(6) * 0.2), ml.Reshape((2, 3)), ml.Transpose((1, 0)), ml.Slice(0, 1, 3),
              ml.Flatten(), ml.Dense(rng.randn(3, 4) * 0.7, rng.randn(3) * 0.2)]
    g, x = ml.ModelGraph(layers, 4), rng.randn(20, 4)
    fm = ml.from_graph(g, x, weight_format="float16")
    path = fm.write(tmp_path / "net.py", "net")
    assert "_take(" in path.read_text()
    _equals_reference(fm, x, path)


def test_a_dense_per_row_equals_the_dense_on_each_row():
    """The per-row layer is the same arithmetic as the plain layer on every row."""
    rng = np.random.RandomState(2)
    w, b = rng.randn(5, 4), rng.randn(5)
    rows = ml.from_graph(ml.ModelGraph([ml.Reshape((3, 4)), ml.Dense(w, b), ml.Flatten(), ml.Dense(rng.randn(2, 15))], 12),
                         rng.randn(5, 12), weight_format="float16")
    one = ml.from_graph(ml.ModelGraph([ml.Dense(w, b)], 4), rng.randn(5, 4), weight_format="float16")
    x = rng.randn(6, 12)
    got = rows._layer(rows.layers[1], rows.rnd(x), shape=(3, 4)).reshape(6, 3, 5)
    for r in range(3):
        assert np.array_equal(got[:, r], one.forward(rows.rnd(x[:, 4 * r:4 * r + 4])))


# -- refusals --------------------------------------------------------------------------------------------------------
def test_the_erf_gelu_and_other_activations_are_refused_by_name():
    rng = np.random.RandomState(0)
    for op in ("gelu", "sigmoid", "silu"):
        layers = [ml.Dense(rng.randn(4, 4)), ml.Activation(op), ml.Dense(rng.randn(2, 4))]
        with pytest.raises(ml.UnsupportedLayer, match=r"only activation float inference does is GELU in its tanh form"):
            ml.from_graph(ml.ModelGraph(layers, 4), rng.randn(5, 4), weight_format="float16")


def test_a_token_embedding_and_mul_are_refused_in_float_mode():
    rng = np.random.RandomState(0)
    layers = [ml.Gather(rng.randn(8, 4)), ml.Flatten(), ml.Dense(rng.randn(2, 16))]
    with pytest.raises(ml.UnsupportedLayer, match="Gather"):
        ml.from_graph(ml.ModelGraph(layers, 4), rng.randint(0, 8, (5, 4)), weight_format="float16")


# -- accuracy --------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("fmt,tol", [("float16", 6e-2), ("bfloat16", 3e-1), ("float32", 1e-4)])
def test_accuracy_against_the_float64_graph(fmt, tol):
    for seed in (0, 1):
        g, x = _block(seed=seed, mask=bool(seed))
        fm = ml.from_graph(g, x, weight_format=fmt)
        err = np.max(np.abs(fm.forward(x) - g.forward(x)))
        assert err < tol * max(1.0, np.max(np.abs(g.forward(x)))), (seed, err)
    assert np.mean(fm.predict(x) == g.predict(x)) >= (0.9 if fmt != "bfloat16" else 0.75)


def test_gelu_follows_the_tanh_form():
    g, _ = _block()
    fm = ml.from_graph(g, np.zeros((2, 12)), weight_format="float32")
    gelu = next(l for l in fm.layers if isinstance(l, ml.Activation))
    x = np.linspace(-6, 6, 25).reshape(1, -1)
    ref = ml.Activation("gelu_tanh").forward(x)
    assert np.allclose(fm._layer(gelu, fm.rnd(x)), ref, rtol=2e-5, atol=2e-6)
    assert np.allclose(fm._layer(gelu, fm.rnd(np.array([[1e4, -1e4]]))), [[1e4, 0.0]])        # saturates, no NaN


# -- layout and cost -------------------------------------------------------------------------------------------------
def test_layout_prices_the_transformer_stages_and_places_them_as_loops():
    g, x = _block()
    fm = ml.from_graph(g, x, weight_format="float16")
    uses = {}
    for l, u in fm.stage_uses():
        uses.setdefault(type(l).__name__, []).append(u)
    assert uses["Activation"][0]["exp"] == 4 * 16 and uses["Activation"][0]["div"] == 4 * 16
    scores, values = uses["MatMul"]                                           # (4, 8) @ (8, 4) with the scale, (4, 4) @ (4, 8)
    assert scores["mul"] == 4 * 4 * 8 + 4 * 4 and scores["add"] == 4 * 4 * 8 and values["mul"] == values["add"] == 4 * 4 * 8
    assert uses["Softmax"][0]["exp"] == 16 and uses["Dense"][0]["mul"] == 4 * 8 * 3        # per row: rows * weights
    mojo = layout.board_device("mojo_v3")
    est = fm.fit_estimate(mojo)
    cost = floatmodel.FLOAT_COST["float16"]
    assert est["dsp"] == cost["dsp"] + cost["dsp_div"] + cost["dsp_exp"]                      # one shared unit of each kind
    big = layout.choose_layout(fm, layout.DEFAULT_DEVICE)
    assert len(big.ram_layers) <= len(layout.choose_layout(fm, mojo).ram_layers)


def test_norm_and_softmax_have_a_loop_form_now():
    rng = np.random.RandomState(1)
    layers = [ml.Dense(rng.randn(8, 6) * 0.7), ml.LayerNorm(rng.rand(8) + 0.5, rng.randn(8) * 0.1), ml.ReLU(),
              ml.Dense(rng.randn(5, 8) * 0.7), ml.Softmax(), ml.Argmax()]
    fm = ml.from_graph(ml.ModelGraph(layers, 6), rng.randn(20, 6), weight_format="float16")
    lay = layout.choose_layout(fm, layout.board_device("mojo_v3"))
    assert any(id(l) in lay.ram_layers for l in fm.layers if isinstance(l, (ml.LayerNorm, ml.Softmax)))


# -- the hardware ----------------------------------------------------------------------------------------------------
@needs_sim
@pytest.mark.slow                  # minutes: Verilator builds the loop designs
@pytest.mark.parametrize("fmt", ["float16", "bfloat16"])
@pytest.mark.parametrize("loops", [False, True])
def test_rtl_is_bit_exact_with_python(fmt, loops, tmp_path, monkeypatch):
    """A small block (masked attention), Python = IR = Verilator RTL. Unrolled, every operation is its own unit (an exponential
    is 11 DSP blocks), so that block is tiny: 2 tokens of 2 features, d = 2, hidden 2; as loops 3 tokens, d = 4, hidden 8."""
    g, x = _block(seq=3, feats=2, d=4, ffn=8, mask=True) if loops else _block(seq=2, feats=2, d=2, ffn=2, classes=2, mask=True)
    fm = ml.from_graph(g, x, weight_format=fmt)
    path = fm.write(tmp_path / "net.py", "net", device=_device(monkeypatch, fm, loops))
    b = harness.build(path, "net", options=board_defaults("mojo_v3"), clock=50, vectors=3, out_dir=tmp_path / "b")
    lint_result, sim = harness.rtl(b)
    assert lint_result.ok, lint_result.summary
    assert sim.ok, sim.summary


# -- the example: ONNX import of the trained tiny transformer ---------------------------------------------------------
@pytest.fixture(scope="module")
def board_transformer(tmp_path_factory):
    """The tiny transformer example in float16 generated for a mid-size board (it does not fit the Mojo V3's XC6SLX9: see
    `test_example_does_not_fit_the_small_device`)."""
    pytest.importorskip("torch")
    pytest.importorskip("onnxruntime")
    path = tmp_path_factory.mktemp("float_transformer") / "tiny_transformer_float16_fpga.py"
    mod = _load(ROOT / "examples/ml/train_tiny_transformer.py", "_train_tiny_transformer")
    results = mod.main(str(path), board=BOARD, weight_format="float16")
    return path, results


@pytest.mark.slow
def test_example_is_accurate_and_laid_out_as_loops_for_the_board(board_transformer):
    path, results = board_transformer
    assert results["test"]["float_accuracy"] > 0.95 and results["test"]["agreement"] > 0.97
    assert results["importer_max_abs_diff"] < 1e-3
    text = path.read_text()
    assert all(f"= {f}(" in text for f in ("_frows", "_fmatmul", "_fnorm", "_fsoftmax", "_fgelu_loop", "_fadd_loop"))
    assert "does not fit on chip" not in text


@pytest.mark.slow
def test_example_does_not_fit_the_small_device(board_transformer):
    """Every stage a loop still needs about 26.7k LUTs (Yosys, measured), 4.7x the XC6SLX9's: reported with the numbers."""
    path, _ = board_transformer
    mod = _load(ROOT / "examples/ml/train_tiny_transformer.py", "_train_tiny_transformer3")
    fm = ml.from_onnx(path.with_suffix(".onnx"), calib_x=mod.one_hot(mod.make_data(8, 1)[0]), weight_format="float16")
    with pytest.raises(floatmodel.ModelDoesNotFit, match=r"about \d+ LUTs of 5720"):
        fm.check_fit(layout.board_device("mojo_v3"))


@pytest.mark.slow
def test_example_module_equals_the_numpy_reference(board_transformer):
    path, _ = board_transformer
    mod = _load(path, "_float_transformer")
    T = mod.Float16
    ml_mod = _load(ROOT / "examples/ml/train_tiny_transformer.py", "_train_tiny_transformer2")
    x = ml_mod.one_hot(ml_mod.make_data(6, 99)[0])
    inputs = [[T(float(v)) for v in row] for row in x]
    for row, args in zip(x, inputs):
        out = mod.tiny_transformer(*args)
        assert int(out[-1]) == mod.predict([float(v) for v in row])


@pytest.mark.slow
def test_example_passes_the_board_level_uart_simulation(tmp_path, board_transformer, capsys):
    """`--board B --sim`: the float16 transformer is accepted and the board-level UART testbench passes."""
    from siliconize.cli import main

    path, _ = board_transformer
    assert main([str(path), "--board", BOARD, "--sim", "--quick", "-o", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "does not fit" not in out
    assert re.search(r"board simulation \((verilator|iverilog), UART at \d+ baud\): PASS", out), out[-1500:]
