# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""siliconize.ml float inference (M14.13): LayerNorm, RMSNorm and Softmax with ``weight_format=``.

Chain: ModelGraph -> FloatModel (NumPy reference, ``forward``) -> generated Python module (the golden model) -> IR ->
Verilator RTL, on small models with a LayerNorm and a final Softmax before the Argmax, an RMSNorm over the rows of a
feature map, and a masked (causal) Softmax; plus the accuracy against the float64 graph."""

import importlib.util
from pathlib import Path

import pytest

from benchmarks import harness
from siliconize.board_design import board_defaults
from siliconize.tools import find_verilator

np = pytest.importorskip("numpy")

import siliconize.ml as ml  # noqa: E402
from siliconize.ml import floatmodel, layout  # noqa: E402
from tests.test_ml_float import SMALL, _device_for_all_loops  # noqa: E402

needs_sim = pytest.mark.skipif(find_verilator() is None, reason="verilator not installed")
FORMATS = ["float16", "bfloat16", "float32"]


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _model(kind, seed=1):
    """(graph, calibration / test inputs). mlp: Dense, LayerNorm, ReLU, Dense, Softmax, Argmax. conv: a convolution, an RMSNorm
    over the rows of its feature map (last axis), ReLU, Dense. mask: a causal Softmax on a (3, 3) tensor. tiny / rows: the
    same on very small tensors for the RTL runs."""
    rng = np.random.RandomState(seed)
    if kind == "mlp":
        layers = [ml.Dense(rng.randn(8, 6) * 0.7, rng.randn(8) * 0.2), ml.LayerNorm(rng.rand(8) + 0.5, rng.randn(8) * 0.1),
                  ml.ReLU(), ml.Dense(rng.randn(5, 8) * 0.7, rng.randn(5) * 0.2), ml.Softmax(), ml.Argmax()]
        return ml.ModelGraph(layers, 6), rng.randn(40, 6)
    if kind == "conv":
        layers = [ml.Conv2D(rng.randn(2, 1, 3, 3) * 0.6, rng.randn(2) * 0.3, padding=1), ml.RMSNorm(rng.rand(4) + 0.5),
                  ml.ReLU(), ml.Flatten(), ml.Dense(rng.randn(3, 32) * 0.4, rng.randn(3) * 0.2)]
        return ml.ModelGraph(layers, 16, in_shape=(1, 4, 4)), rng.randn(40, 16) * 2
    if kind == "mask":
        mask = np.triu(np.ones((3, 3), dtype=bool), 1)
        layers = [ml.Dense(rng.randn(9, 6) * 0.7, rng.randn(9) * 0.2), ml.Reshape((3, 3)), ml.Softmax(-1, mask), ml.Flatten(),
                  ml.Dense(rng.randn(3, 9) * 0.7, rng.randn(3) * 0.2)]
        return ml.ModelGraph(layers, 6), rng.randn(40, 6)
    if kind == "tiny":
        layers = [ml.Dense(rng.randn(4, 4) * 0.7, rng.randn(4) * 0.2), ml.LayerNorm(rng.rand(4) + 0.5, rng.randn(4) * 0.1),
                  ml.ReLU(), ml.Dense(rng.randn(3, 4) * 0.7, rng.randn(3) * 0.2), ml.Softmax(), ml.Argmax()]
        return ml.ModelGraph(layers, 4), rng.randn(30, 4)
    if kind == "rows":
        mask = np.array([[False, False, True], [False, False, False]])
        layers = [ml.Dense(rng.randn(6, 4) * 0.7, rng.randn(6) * 0.2), ml.Reshape((2, 3)), ml.RMSNorm(rng.rand(3) + 0.5),
                  ml.Softmax(-1, mask), ml.Flatten(), ml.Dense(rng.randn(3, 6) * 0.7, rng.randn(3) * 0.2)]
        return ml.ModelGraph(layers, 4), rng.randn(30, 4)
    if kind == "period":                  # one mask row that repeats down four rows (the loop's `period`)
        mask = np.array([[False, True, False]])
        layers = [ml.Dense(rng.randn(12, 3) * 0.7, rng.randn(12) * 0.2), ml.Reshape((4, 3)), ml.Softmax(-1, mask), ml.Flatten(),
                  ml.Dense(rng.randn(2, 12) * 0.7, rng.randn(2) * 0.2)]
        return ml.ModelGraph(layers, 3), rng.randn(30, 3)
    raise ValueError(kind)


def _module_equals_reference(fm, x, path, outputs="both", count=25):
    mod = _load(path, f"_norm_{path.parent.name}")
    T = getattr(mod, fm.type_name)
    ref, cls = fm.forward(x), fm.predict(x)
    for row, r, c in zip(x[:count], ref, cls):
        out = mod.net(*[T(float(f)) for f in row])
        if outputs != "class":
            assert [float(v) for v in out[:fm.out_features]] == list(r)
        if outputs != "logits":
            assert int(out[-1] if isinstance(out, tuple) else out) == c


# -- Python module = NumPy reference ------------------------------------------------------------------------------
@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("kind", ["mlp", "conv", "mask"])
def test_python_module_equals_the_numpy_reference(kind, fmt, tmp_path):
    g, x = _model(kind)
    fm = ml.from_graph(g, x, weight_format=fmt)
    text = fm.write(tmp_path / "net.py", "net").read_text()
    unrolled, loop = {"mlp": ("_layernorm(", "_fnorm("), "conv": ("_rmsnorm(", "_fnorm("), "mask": ("_softmax(", "_fsoftmax(")}[kind]
    assert unrolled in text or loop in text            # the layout decides (a model too big for the largest device is loops)
    _module_equals_reference(fm, x, tmp_path / "net.py")


@pytest.mark.parametrize("fmt", FORMATS)
def test_extreme_inputs_follow_the_same_rules(fmt, tmp_path):
    g, x = _model("mlp")
    fm = ml.from_graph(g, x, weight_format=fmt)
    path = fm.write(tmp_path / "net.py", "net")
    rows = np.vstack([np.zeros(6), np.full(6, 100.0), np.full(6, -100.0), np.eye(6) * 30])
    mod = _load(path, "_norm_extreme")
    T = getattr(mod, fm.type_name)
    for row, r in zip(rows, fm.forward(rows)):
        got = np.array([float(v) for v in mod.net(*[T(float(f)) for f in row])[:5]])
        assert np.array_equal(got, r, equal_nan=True)


def test_a_model_that_outputs_the_class_only_has_no_softmax(tmp_path):
    g, x = _model("mlp")
    fm = ml.from_graph(g, x, weight_format="float16")
    text = fm.write(tmp_path / "net.py", "net", outputs="class").read_text()
    assert "_softmax" not in text and "exp" not in text.split('"""')[2] and "_layernorm(" in text
    mod = _load(tmp_path / "net.py", "_norm_class")
    T = mod.Float16
    for row, c in zip(x, fm.predict(x)):
        assert int(mod.net(*[T(float(f)) for f in row])) == c == mod.predict(list(row))


def test_the_class_is_the_first_largest_score_not_probability(tmp_path):
    """Two scores can round to the same probability; the class is still the first largest score, in the module and in
    ``predict`` (the int8 models do the same)."""
    g, x = _model("mlp")
    fm = ml.from_graph(g, x, weight_format="float16")
    mod = _load(fm.write(tmp_path / "net.py", "net"), "_norm_scores")
    T = mod.Float16
    scores = fm.forward(x, scores=True)
    assert np.array_equal(fm.predict(x), np.argmax(scores, axis=-1))
    for row, c in zip(x[:10], fm.predict(x)):
        assert int(mod.net(*[T(float(f)) for f in row])[-1]) == c
    probs = fm.forward(x)
    assert np.allclose(probs.sum(axis=-1), 1.0, atol=5e-3) and probs.min() >= 0


# -- semantics and accuracy ------------------------------------------------------------------------------------
@pytest.mark.parametrize("fmt,tol", [("float16", 6e-3), ("bfloat16", 4e-2), ("float32", 2e-6)])
def test_accuracy_against_the_float64_graph(fmt, tol):
    for kind in ("mlp", "conv", "mask"):
        g, x = _model(kind)
        fm = ml.from_graph(g, x, weight_format=fmt)
        err = np.max(np.abs(fm.forward(x) - g.forward(x)))
        assert err < tol * max(1.0, np.max(np.abs(g.forward(x)))), (kind, err)


def test_masked_entries_get_probability_zero_and_rows_sum_to_one():
    g, x = _model("mask")
    fm = ml.from_graph(g, x, weight_format="float32")
    y = fm._softmax(fm.layers[2], np.random.RandomState(0).randn(5, 9), (3, 3)).reshape(5, 3, 3)
    assert np.all(y[:, np.triu_indices(3, 1)[0], np.triu_indices(3, 1)[1]] == 0)
    assert np.allclose(y.sum(axis=-1), 1.0, atol=1e-6) and y[:, 0, 0].min() == 1.0          # row 0 keeps one entry


def test_norm_formulas_in_float32_equal_the_textbook_values():
    rng = np.random.RandomState(3)
    x = rng.randn(6, 8)
    ln, rms = ml.LayerNorm(rng.rand(8) + 0.5, rng.randn(8), 1e-5), ml.RMSNorm(rng.rand(8) + 0.5, 1e-6)
    g = ml.ModelGraph([ml.Dense(np.eye(8)), ln, ml.Dense(np.eye(8)), rms], 8)
    fm = ml.from_graph(g, x, weight_format="float32")
    got = fm.forward(x)
    assert np.allclose(got, g.forward(x), rtol=5e-6, atol=5e-6)


# -- layout and cost -------------------------------------------------------------------------------------------
def test_costs_count_the_units_unrolled():
    g, x = _model("mlp")
    fm = ml.from_graph(g, x, weight_format="float16")
    ops = fm.op_counts()
    assert (ops["exp"], ops["sqrt"], ops["div"]) == (5, 1, 4)                          # 5 exponentials; 3 + 1 divisions
    uses = {type(l).__name__: u for l, u in fm.stage_uses()}
    assert uses["LayerNorm"]["add"] == 4 * 8 - 1 and uses["Softmax"]["cmp"] == 4 and uses["Softmax"]["exp"] == 5
    cost = floatmodel.FLOAT_COST["float16"]
    _, logic, _, _ = layout.float_costs(fm, layout.DEVICES[SMALL])
    unrolled = sum(sum(n * cost[k] for k, n in u.items()) for l, u in fm.stage_uses() if isinstance(l, (ml.LayerNorm, ml.Softmax)))
    assert sum(logic.values()) >= unrolled
    assert fm.fit_estimate(layout.DEFAULT_DEVICE)["exp"] == 5


@pytest.mark.parametrize("fmt", FORMATS)
def test_layout_makes_norm_and_softmax_loops_when_the_model_does_not_fit(fmt):
    """M14.15: on the Mojo's device the LayerNorm and Softmax become loops (one shared unit per operation kind), costing a small
    fraction of the unrolled units; where the unrolled model fits (the largest device) they stay unrolled."""
    g, x = _model("mlp")
    fm = ml.from_graph(g, x, weight_format=fmt)
    small = layout.board_device("mojo_v3")
    assert small == SMALL
    lay = layout.choose_layout(fm, small)
    assert {type(l).__name__ for l in fm.layers if id(l) in lay.ram_layers} == {"Dense", "LayerNorm", "Softmax"}
    _, logic, in_ram, _ = layout.float_costs(fm, layout.DEVICES[small])
    for l, _u in fm.stage_uses():
        if isinstance(l, (ml.LayerNorm, ml.Softmax)):
            assert in_ram[id(l)] < logic[id(l)]
    assert (fmt == "float32") == bool(layout.choose_layout(fm, layout.DEFAULT_DEVICE).ram_layers)     # float32 does not fit unrolled
    est = fm.fit_estimate(small)
    assert est["layout"] == lay and est["dsp"] >= 1
    if fmt == "float16":
        assert est["fits"] and est["luts"] < layout.DEVICES[small]["luts"]       # fits the XC6SLX9 (it needs 44k LUTs unrolled)


def test_norm_weights_and_eps_are_rounded_to_the_format():
    g, x = _model("mlp")
    fm = ml.from_graph(g, x, weight_format="float16")
    ln = next(l for l in fm.layers if isinstance(l, ml.LayerNorm))
    e, m, _ = floatmodel.FORMATS["float16"]
    assert np.array_equal(ln.weight, floatmodel.round_to(ln.weight, e, m)) and ln.eps == float(floatmodel.round_to(1e-5, e, m))


# -- the hardware ----------------------------------------------------------------------------------------------
@needs_sim
@pytest.mark.parametrize("kind", ["tiny", "rows"])
def test_rtl_is_bit_exact_with_python_float16(kind, tmp_path):
    g, x = _model(kind)
    path = ml.from_graph(g, x, weight_format="float16").write(tmp_path / "net.py", "net")
    b = harness.build(path, "net", options=board_defaults("mojo_v3"), clock=50, vectors=6, out_dir=tmp_path / "b")
    lint_result, sim = harness.rtl(b)
    assert lint_result.ok, lint_result.summary
    assert sim.ok, sim.summary


# -- the loop forms (folded._fnorm, _fsoftmax), M14.15 ------------------------------------------------------------
@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("kind", ["mlp", "conv", "mask", "period"])
def test_loop_python_module_equals_the_numpy_reference(kind, fmt, tmp_path, monkeypatch):
    g, x = _model(kind)
    fm = ml.from_graph(g, x, weight_format=fmt)
    path = fm.write(tmp_path / "net.py", "net", device=_device_for_all_loops(monkeypatch, fm))
    text = path.read_text()
    assert {"mlp": "_fnorm(", "conv": "_fnorm(", "mask": "_fsoftmax(", "period": "_fsoftmax("}[kind] in text
    assert "_layernorm(" not in text and "_rmsnorm(" not in text and "def _softmax(" not in text
    _module_equals_reference(fm, x, path, count=12)


@pytest.mark.parametrize("fmt", ["float16", "bfloat16"])
def test_loop_forms_follow_the_same_rules_on_extreme_inputs(fmt, tmp_path, monkeypatch):
    g, x = _model("mlp")
    fm = ml.from_graph(g, x, weight_format=fmt)
    path = fm.write(tmp_path / "net.py", "net", device=_device_for_all_loops(monkeypatch, fm))
    assert "_fnorm(" in path.read_text() and "_fsoftmax(" in path.read_text()
    rows = np.vstack([np.zeros(6), np.full(6, 100.0), np.full(6, -100.0), np.eye(6) * 30])
    mod = _load(path, "_norm_loop_extreme")
    T = getattr(mod, fm.type_name)
    for row, r in zip(rows, fm.forward(rows)):
        got = np.array([float(v) for v in mod.net(*[T(float(f)) for f in row])[:5]])
        assert np.array_equal(got, r, equal_nan=True)


def test_softmax_mask_period_is_the_shortest_repeat():
    g, _ = _model("rows")
    fm = ml.from_graph(g, np.zeros((2, 4)), weight_format="float16")
    soft = next(l for l in fm.layers if isinstance(l, ml.Softmax))
    assert fm.softmax_mask(soft, (2, 3)).tolist() == [[0, 0, 1], [0, 0, 0]]
    g, _ = _model("period")
    fm = ml.from_graph(g, np.zeros((2, 3)), weight_format="float16")
    soft = next(l for l in fm.layers if isinstance(l, ml.Softmax))
    assert fm.softmax_mask(soft, (4, 3)).tolist() == [[0, 1, 0]]


@needs_sim
@pytest.mark.parametrize("fmt", ["float16", "bfloat16"])
@pytest.mark.parametrize("kind", ["tiny", "rows", "period"])
def test_loop_rtl_is_bit_exact_with_python(kind, fmt, tmp_path, monkeypatch):
    """LayerNorm + ReLU + Softmax, an RMSNorm over rows with a masked Softmax, and a mask that repeats down the rows, as loops:
    Python = IR = Verilator RTL."""
    g, x = _model(kind)
    fm = ml.from_graph(g, x, weight_format=fmt)
    path = fm.write(tmp_path / "net.py", "net", device=_device_for_all_loops(monkeypatch, fm))
    assert "_fnorm(" in path.read_text() or "_fsoftmax(" in path.read_text()
    b = harness.build(path, "net", options=board_defaults("mojo_v3"), clock=50, vectors=6, out_dir=tmp_path / "b")
    lint_result, sim = harness.rtl(b)
    assert lint_result.ok, lint_result.summary
    assert sim.ok, sim.summary
